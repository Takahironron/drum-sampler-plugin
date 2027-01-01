"""パート分けのひな形を、曲の区切りごとに合わせ直す（実験用。製品の `drumeval/nmfd.py` は変えない）。

製品のパート分けは、種類ごとに 1 つのひな形を、曲の全体に当てる。途中で音の変わる曲（イントロだけこもっている、サビで響きが伸びる）では、ひな形が間の形になり、
どちらの音も、うまく説明できない（区分 A の a04 で、キックの当たる音が、ほかのパートへ行く）。ここでは、まず曲の全体で今まで通り分解し、その答えから始めて、
区切りごとに、ひな形と活性を、もう少しだけ更新する。区切りのつなぎ目は、マスクを重み付きで足す（マスクの和は 1 のまま ＝ パートの和は元に等しい）。
"""
from __future__ import annotations

import numpy as np

from drumeval.labels import COARSE_CLASSES, Hit, to_coarse
from drumeval.nmfd import (_component_powers, _istft, _stft, config_for, initialize, onset_windows, parts_for_hits, update)


def factorize(V, sr, hits, cfg, parts, freqs, start=None, iterations=None):
    """`nmfd._factorize` の、更新の部分（縛りは同じ）。`start` ＝ (W, H) があれば、そこから始める。"""
    rate = sr / cfg.hop
    if start is None:
        W, H, windows = initialize(V, hits, rate, cfg, parts, freqs)
    else:
        (W, H), windows = start, onset_windows(hits, rate, V.shape[1], cfg, parts)
    n = len(parts)
    hm = np.ones_like(H)
    hm[:n] = cfg.off_onset
    for k, wins in enumerate(windows):
        for lo, _, hi in wins:
            hm[k, lo:hi] = 1.0
    low = dict(cfg.template_low_cut_hz)
    wm = np.ones((W.shape[0], W.shape[1], 1))
    for k, cls in enumerate(parts):
        if cls in low:
            wm[k, freqs < low[cls], 0] = 0.0
    if start is None:
        W = W * wm
        W /= W.sum(axis=(1, 2), keepdims=True) + 1e-12
    for _ in range(cfg.iterations if iterations is None else iterations):
        W, H = update(V, W, H, cfg, hm, n, wm)
    return W, H


def masks_of(W, H, cfg) -> np.ndarray:
    comps = np.stack(list(_component_powers(W, H, cfg)))
    total = comps.sum(axis=0)
    tiny = total < 1e-20
    m = comps / np.where(tiny, 1.0, total)[None]
    m[:, tiny] = 1.0 / comps.shape[0]
    return m


def separate_by_sections(x: np.ndarray, sr: int, hits: list[Hit], sec: float = 30.0, iterations: int = 20, fade_sec: float = 1.0) -> tuple[dict[str, np.ndarray], dict]:
    """(パートの音, 確からしさの材料) を返す（`analyzer.analyze` の `parts` と `sep_stats` と同じ形）。"""
    x = np.asarray(x, dtype=np.float64).ravel()
    hits = sorted((Hit(h.time, to_coarse(h.cls), None) for h in hits if 0.0 <= h.time < x.size / sr and to_coarse(h.cls) in COARSE_CLASSES), key=lambda h: h.time)
    parts, cfg = parts_for_hits(hits), config_for(sr)
    freqs, _, X = _stft(x, cfg)
    freqs = freqs * sr
    V = np.abs(X) ** cfg.power + 1e-8
    W, H = factorize(V, sr, hits, cfg, parts, freqs)
    T, rate = V.shape[1], sr / cfg.hop
    n = max(int(round(T / (sec * rate))), 1)
    edges = np.round(np.linspace(0, T, n + 1)).astype(int)
    fade, pad = max(int(fade_sec * rate), 1), cfg.template_frames * 2
    names = [*parts, "residual"]
    M = np.zeros((len(names), *V.shape), np.float32)
    for a, b in zip(edges[:-1], edges[1:]):
        lo, hi = max(a - fade - pad, 0), min(b + fade + pad, T)
        local = [Hit(h.time - lo / rate, h.cls, None) for h in hits if lo <= h.time * rate < hi]
        w, h = factorize(V[:, lo:hi], sr, local, cfg, parts, freqs, (W.copy(), H[:, lo:hi].copy()), iterations)
        up = np.ones(hi - lo) if a == 0 else np.clip((np.arange(lo, hi) - (a - fade)) / (2.0 * fade), 0.0, 1.0)
        down = np.ones(hi - lo) if b == T else np.clip(((b + fade) - np.arange(lo, hi)) / (2.0 * fade), 0.0, 1.0)
        M[:, :, lo:hi] += (masks_of(w, h, cfg) * np.minimum(up, down)).astype(np.float32)
    M /= M.sum(axis=0, keepdims=True)
    power = np.abs(X) ** 2
    stats = {"hop": cfg.hop, "kept": {}, "claimed": {}}
    out = {}
    for name, m in zip(names, M):
        claimed = m * power
        stats["claimed"][name], stats["kept"][name] = claimed.sum(axis=0), (claimed * m).sum(axis=0)
        out[name] = _istft(X * m, cfg, x.size)
    return out, stats
