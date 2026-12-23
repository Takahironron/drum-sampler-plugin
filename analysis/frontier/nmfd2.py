"""NMFD の改良の試し（実験用。製品の `drumeval/nmfd.py` は変えない）。

製品の NMFD は、1 つの種類に 1 つのひな形しか持たない（クローズとオープンのハイハット、クラッシュとライド、ゴーストノートとバックビートが、
同じ形で説明される）。ここでは、次を足せるようにする。

- `clusters`   打を、その曲の中で音色ごとの組に分け、組ごとにひな形を持つ（組は、1 回目の NMFD で分けた音から k-means で作る）
- `adapt`      打ごと・帯域ごとの倍率（同じ太鼓でも、打つたびに帯域の強さが違う）。1 に引き戻す強さが `adapt`（擬似的な観測の数。小さいほど自由）
- `ring`       シンバルの窓を、同じ組の次の打まで伸ばす（クラッシュの余韻が、次のライドで切られない）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from drumeval.labels import Hit, to_coarse
from drumeval.nmfd import NMFDConfig, _approx, _istft, _stft, spectral_prior, update

from .percept import EarConfig, band_centers, erb_number


@dataclass(frozen=True)
class Options:
    cfg: NMFDConfig
    max_clusters: tuple[tuple[str, int], ...] = ()  # 種類 → 組の数の上限（無い種類は 1）
    hits_per_cluster: int = 8
    ring: bool = False
    adapt: float = 0.0  # 0 なら使わない
    adapt_iterations: int = 10
    adapt_width_erb: float = 2.0


def _level_free_shape(a: np.ndarray, sr: int, head_sec: float = 0.2) -> np.ndarray:
    """一打の音色（音量を除く）: ERB 帯域の強さ（dB）を、頭の 30 ms と、その後 `head_sec` までの 2 つ。"""
    cfg = EarConfig()
    fc = band_centers(cfg, sr)
    out = []
    for lo, hi in ((0.0, 0.03), (0.03, head_sec)):
        seg = a[int(lo * sr) : int(hi * sr)]
        n = 8192
        seg = np.pad(seg, (0, max(n - seg.size, 0)))[:n]
        P = np.abs(np.fft.rfft(seg)) ** 2
        f = np.fft.rfftfreq(n, 1.0 / sr)
        idx = np.clip(np.round(erb_number(np.maximum(f, 1.0)) - erb_number(fc[0])).astype(int), 0, fc.size - 1)
        out.append(np.bincount(idx, weights=P, minlength=fc.size))
    E = np.stack(out)
    ref = E.sum() + 1e-20
    return np.maximum(10.0 * np.log10(E / ref + 1e-12), -50.0).ravel()


def kmeans(x: np.ndarray, k: int, seed: int = 0, iters: int = 50) -> np.ndarray:
    rng = np.random.default_rng(seed)
    best, best_cost = np.zeros(len(x), int), np.inf
    for _ in range(4):
        c = [x[rng.integers(len(x))]]
        for _ in range(1, k):
            d = np.min([np.sum((x - q) ** 2, axis=1) for q in c], axis=0)
            c.append(x[rng.choice(len(x), p=d / d.sum())] if d.sum() > 0 else x[rng.integers(len(x))])
        c = np.array(c)
        for _ in range(iters):
            lab = np.argmin(((x[:, None] - c[None]) ** 2).sum(-1), axis=1)
            new = np.array([x[lab == j].mean(axis=0) if np.any(lab == j) else c[j] for j in range(k)])
            if np.allclose(new, c):
                break
            c = new
        cost = float(((x - c[lab]) ** 2).sum())
        if cost < best_cost:
            best, best_cost = lab, cost
    return best


def cluster_hits(parts: dict[str, np.ndarray], sr: int, hits: list[Hit], opt: Options) -> list[int]:
    """各打の、種類の中での組の番号（0 から）。音色は、分けた音の、打点から次の同じ種類の打の手前までから取る。"""
    limit = dict(opt.max_clusters)
    out = [0] * len(hits)
    for cls in {to_coarse(h.cls) for h in hits}:
        idx = sorted((i for i, h in enumerate(hits) if to_coarse(h.cls) == cls), key=lambda i: hits[i].time)
        k = min(limit.get(cls, 1), len(idx) // opt.hits_per_cluster)
        if k < 2 or cls not in parts:
            continue
        X = []
        for j, i in enumerate(idx):
            a = max(int((hits[i].time - 0.002) * sr), 0)
            b = a + int(0.25 * sr)
            if j + 1 < len(idx):
                b = min(b, max(int((hits[idx[j + 1]].time - 0.003) * sr), a + int(0.03 * sr)))
            X.append(_level_free_shape(parts[cls][a:b], sr))
        lab = kmeans(np.array(X), k)
        _, lab = np.unique(lab, return_inverse=True)
        for i, l in zip(idx, lab):
            out[i] = int(l)
    return out


def factorize(x: np.ndarray, sr: int, hits: list[Hit], opt: Options, parts: tuple[str, ...], clusters: list[int]):
    cfg = opt.cfg
    freqs, _, X = _stft(x, cfg)
    freqs = freqs * sr
    V = np.abs(X) ** cfg.power + 1e-8
    F, T = V.shape
    fr_rate, L = sr / cfg.hop, cfg.template_frames
    units = sorted({(parts.index(to_coarse(h.cls)), c) for h, c in zip(hits, clusters) if to_coarse(h.cls) in parts})
    units += [(k, 0) for k in range(len(parts)) if not any(u[0] == k for u in units)]
    units.sort()
    K = len(units) + 1
    H = np.full((K, T), cfg.off_onset)
    H_mask = np.full((K, T), cfg.off_onset)
    H_mask[-1] = 1.0
    W = np.full((K, F, L), 1e-3)
    longest = dict(cfg.max_window_sec)
    times = sorted((h.time, to_coarse(h.cls)) for h in hits)
    spans: list[tuple[int, int, int, int]] = []  # (打の番号, 組, 始まり, 終わり)
    for u, (k, c) in enumerate(units):
        cls = parts[k]
        same_cls = sorted((h.time, i) for i, h in enumerate(hits) if to_coarse(h.cls) == cls)
        own = [(t, i) for t, i in same_cls if clusters[i] == c]
        stop = own if (opt.ring and cls == "cymbal") else same_cls
        for t, i in own:
            fr = int(round(t * fr_rate))
            if not 0 <= fr < T:
                continue
            lo = max(fr - cfg.onset_halfwidth, 0)
            hi = min(fr + max(int(longest.get(cls, 1.0) * fr_rate), cfg.onset_halfwidth) + 1, T)
            nxt = [int(round(t2 * fr_rate)) for t2, _ in stop if int(round(t2 * fr_rate)) > fr]
            if nxt:
                hi = min(hi, max(nxt[0] - cfg.onset_halfwidth, fr + 1))
            n = hi - lo
            H[u, lo:hi] = np.maximum(H[u, lo:hi], np.exp(-3.0 * np.maximum(np.arange(n) - (fr - lo) - 3, 0) / max(n, 1)))
            H_mask[u, lo:hi] = 1.0
            spans.append((i, u, lo, hi))
        iso = [t for t, _ in own if not any(c2 != cls and abs(t2 - t) <= 0.03 for t2, c2 in times)]
        use = iso if len(iso) >= 3 else [t for t, _ in own]
        P = [V[:, f0 : f0 + L] for f0 in (int(round(t * fr_rate)) for t in use) if 0 <= f0 and f0 + L <= T]
        W[u] = np.median(np.stack(P), axis=0) + 1e-6 if P else V.mean(axis=1, keepdims=True) * np.linspace(1.0, 0.2, L)[None] * 0.1 + 1e-6
        W[u] *= spectral_prior(cls, freqs)[:, None]
    H[-1] = 0.1 * np.random.default_rng(0).uniform(0.5, 1.5, T)
    W[-1] = V.mean(axis=1, keepdims=True) * np.ones((1, L)) / L + 1e-6
    low = dict(cfg.template_low_cut_hz)
    W_mask = np.ones((K, F, 1))
    for u, (k, _) in enumerate(units):
        if parts[k] in low:
            W_mask[u, freqs < low[parts[k]], 0] = 0.0
    W = W * W_mask
    W /= W.sum(axis=(1, 2), keepdims=True) + 1e-12
    H *= V.sum() / (K * max(T, 1))
    for _ in range(cfg.iterations):
        W, H = update(V, W, H, cfg, H_mask, len(units), W_mask)
    comps = np.stack([_approx(W[u : u + 1], H[u : u + 1]) for u in range(K)])
    if opt.adapt > 0:
        comps = _adapt(V, comps, spans, freqs, opt)
    lam = np.zeros((len(parts) + 1, F, T))
    for u, (k, _) in enumerate(units):
        lam[k] += comps[u]
    lam[-1] = comps[-1]
    return X, lam


def _adapt(V: np.ndarray, comps: np.ndarray, spans, freqs: np.ndarray, opt: Options) -> np.ndarray:
    """打ごと・帯域ごとの倍率を、KL の乗法更新（ガンマの事前分布で 1 に引き戻す）で合わせる。"""
    e = erb_number(np.maximum(freqs, 1.0))
    c = np.arange(e.min(), e.max() + opt.adapt_width_erb, opt.adapt_width_erb)
    B = np.maximum(1.0 - np.abs(e[:, None] - c[None]) / opt.adapt_width_erb, 0.0)  # [F, 帯域] 三角（和は 1）
    G = {s: np.ones(c.size) for s in range(len(spans))}
    cur = comps.copy()
    for _ in range(opt.adapt_iterations):
        R = V / (cur.sum(axis=0) + 1e-10)
        for s, (_, u, lo, hi) in enumerate(spans):
            base = comps[u, :, lo:hi]
            num = B.T @ np.sum(base * R[:, lo:hi], axis=1) * G[s]
            den = B.T @ np.sum(base, axis=1)
            prior = opt.adapt * (den.mean() + 1e-12)
            G[s] = np.clip((num + prior) / (den + prior), 0.05, 20.0)
        cur = comps.copy()
        for s, (_, u, lo, hi) in enumerate(spans):
            cur[u, :, lo:hi] = comps[u, :, lo:hi] * (B @ G[s])[:, None]
    return cur


def separate2(x: np.ndarray, sr: int, hits: list[Hit], opt: Options, parts: tuple[str, ...], clusters: list[int] | None = None) -> dict[str, np.ndarray]:
    clusters = clusters if clusters is not None else [0] * len(hits)
    X, lam = factorize(np.asarray(x, dtype=np.float64), sr, hits, opt, parts, clusters)
    P = lam**opt.cfg.mask_exponent
    M = P / (P.sum(axis=0) + 1e-20)
    names = list(parts) + ["residual"]
    return {n: _istft(X * m, opt.cfg, x.size) for n, m in zip(names, M)}
