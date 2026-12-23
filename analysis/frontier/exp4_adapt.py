#!/usr/bin/env python3
"""実験 4-2: 採譜を、その曲の音に合わせる（正解は使わない）。

1 回目の採譜（v6）とパート分けでキットができれば、その曲の音で「正解つきの演奏」をいくらでも作れる。それで、モデルの最後の層（5 種類 × 321 個の数）
だけを合わせ直し、しきい値も選び直してから、元の曲をもう一度採譜する。

- 作る演奏: 人の叩いたパターン（Groove MIDI の学習用の分割。評価の演奏とは重ならない）と、その曲自身の打点（強さを振り直す）を、その曲のキットで鳴らす。
  小さい打（見逃しやすい）も入るように、強さは、その曲で見つかった打の範囲より下まで広げる。残差（どのパートでもない音）も、同じ大きさで混ぜる。
- 最後の層: 重みつきのロジスティック回帰（学習と同じ重み）を、v6 の値から離れるほど罰を掛けて解く（ニュートン法。1 秒かからない）。
- しきい値: 作った演奏の、回帰に使わなかった後ろの 1/3 で、F が最も高い値（同じくらいなら、いまの値に近い方）。
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import DATA, WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp4_threshold import match  # noqa: E402
from frontier.kits import measure  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze, preview  # noqa: E402
from drumeval.extract import render_midi, velocity_for_level  # noqa: E402
from drumeval.features import FeatureConfig, frame_targets, log_mel, pick_hits  # noqa: E402
from drumeval.infer import resample_to  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit, load_hits_midi, to_coarse  # noqa: E402

POS_WEIGHT = np.array([6.0, 8.0, 8.0, 8.0, 4.0])
GRID = np.array([0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95])
_net = None


def network():
    """v6（チェックポイント）と、設定、しきい値（.json の、検証の分割で選び直した値）。"""
    global _net
    if _net is None:
        import torch

        from drumeval.model import DrumCRNN

        torch.set_num_threads(1)
        onnx = Path(os.environ["FRONTIER_MODEL"])
        ck = torch.load(onnx.with_suffix("").with_suffix(".best.pt") if onnx.suffix == ".onnx" else onnx, map_location="cpu", weights_only=True)
        m = DrumCRNN(ck["features"]["n_mels"], len(ck["classes"]), ck["hidden"], ck["pools"], ck["delta"], ck["layers"])
        m.load_state_dict(ck["state_dict"])
        m.eval()
        _net = (m, FeatureConfig(**ck["features"]), tuple(ck["classes"]), json.loads(onnx.with_suffix(".json").read_text(encoding="utf-8"))["thresholds"])
    return _net


def hidden(x: np.ndarray, sr: int, level: float | None = None) -> np.ndarray:
    """最後の層の手前の値 [コマ, 320]。`level` を渡すと、最大値をその dBFS にそろえてから入れる。"""
    import torch

    m, cfg, _, _ = network()
    y = resample_to(x, sr, cfg.sr) if sr != cfg.sr else x
    if level is not None:
        y = y * 10 ** (level / 20) / (np.max(np.abs(y)) + 1e-9)
    f = torch.from_numpy(log_mel(y, cfg))[None]
    keep = {}
    h = m.out.register_forward_pre_hook(lambda _m, a: keep.__setitem__("h", a[0]))
    with torch.no_grad():
        m(f)
    h.remove()
    return keep["h"][0].numpy().astype(np.float64)


def last_layer() -> np.ndarray:
    m, _, _, _ = network()
    return np.concatenate([m.out.weight.detach().numpy(), m.out.bias.detach().numpy()[:, None]], axis=1).astype(np.float64)  # [5, 321]


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40, 40)))


def fit(H: np.ndarray, Y: np.ndarray, W0: np.ndarray, lam: float, scale: np.ndarray, skip: set[int], iters: int = 12) -> np.ndarray:
    """重みつきのロジスティック回帰。罰は lam · Σ (scale · (w − w0))²（切片には 1/100）。`skip` の種類は動かさない。"""
    X = np.concatenate([H, np.ones((H.shape[0], 1))], axis=1)
    reg = lam * np.concatenate([scale**2, [0.01]])
    W = W0.copy()
    for c in range(W.shape[0]):
        if c in skip:
            continue
        w, y = W0[c].copy(), Y[:, c]
        s = 1.0 + (POS_WEIGHT[c] - 1.0) * y

        def loss(v):
            z = X @ v
            return float(np.sum(s * (np.logaddexp(0, z) - y * z)) + 0.5 * np.sum(reg * (v - W0[c]) ** 2))

        cur = loss(w)
        for _ in range(iters):
            p = sigmoid(X @ w)
            g = X.T @ (s * (p - y)) + reg * (w - W0[c])
            A = (X * (s * p * (1 - p))[:, None]).T @ X + np.diag(reg + 1e-9)
            step = np.linalg.solve(A, g)
            t = 1.0
            while t > 1e-3 and loss(w - t * step) > cur:
                t *= 0.5
            w = w - t * step
            new = loss(w)
            if cur - new < 1e-4 * abs(cur):
                break
            cur = new
        W[c] = w
    return W


def train_midis() -> list[Path]:
    import csv

    root = DATA / "groove_midi" / "groove"
    with open(root / "info.csv", encoding="utf-8") as f:
        return [root / r["midi_filename"] for r in csv.DictReader(f) if r["split"] == "train" and r["beat_type"] == "beat" and float(r["duration"]) > 20]


def practice(a, sr: int, rng: np.random.Generator, seconds: float) -> tuple[np.ndarray, list[Hit]]:
    """その曲のキットで、正解つきの演奏を作る。半分は人の叩いたパターン、半分はその曲自身の打点。"""
    kit, levels = a.kit, {}
    for c in kit.parts:
        v = np.array([lv for lv, h in zip(a.levels_db, a.hits) if h.cls == c and lv is not None])
        levels[c] = v
    if not levels:
        return np.zeros(int(seconds * sr)), []
    files = train_midis()
    out: list[Hit] = []
    t0, half = 0.0, seconds / 2

    def velocity(cls, rank):
        """強さの順位（0〜1）→ その曲の打の分布。3 割は、範囲の下（最大から −30 dB まで）を含む一様な分布から。"""
        v = levels[cls]
        db = float(np.quantile(v, rank)) if rng.random() > 0.3 else float(rng.uniform(v.max() - 30.0, v.max()))
        return velocity_for_level(db + rng.normal(0, 1.0), kit.level_range[cls])

    while t0 < half - 4.0:
        hs = load_hits_midi(files[int(rng.integers(len(files)))])
        end = max(h.time for h in hs)
        L = min(half - t0, 12.0)
        s0 = rng.uniform(0, max(end - L, 0.0))
        for h in hs:
            c = to_coarse(h.cls)
            if s0 <= h.time < s0 + L and c in levels:
                out.append(Hit(t0 + h.time - s0, c, velocity(c, min((h.velocity or 80) / 127, 1.0))))
        t0 += L
    t1, dur = t0, a.duration
    shift = rng.uniform(0, max(dur - half, 0.0))
    for h in a.hits:
        if shift <= h.time < shift + half and rng.random() > 0.1:
            out.append(Hit(t1 + h.time - shift, h.cls, velocity(h.cls, float(rng.random()))))
    n = int((t1 + half) * sr)
    out = sorted((h for h in out if 0.01 < h.time < n / sr - 0.1), key=lambda h: h.time)
    y = render_midi(out, kit, duration=n / sr)
    r = a.parts.get("residual")
    if r is not None and r.size:
        r = np.roll(r, int(rng.integers(r.size)))
        y = y + np.tile(r, n // r.size + 1)[:n]
    return y, out


def f_by_class(prob, truth, cfg, classes, c, thr):
    est = [h for h in pick_hits(prob[:, [c]], cfg, (classes[c],), float(thr))]
    ref = [h for h in truth if h.cls == classes[c]]
    if not ref:
        return np.nan
    hr, _ = match(ref, est)
    return 2 * len(hr) / max(len(ref) + len(est), 1)


def adapt(a, sr: int, lam: float, seconds: float = 90.0, seed: int = 0, level: float | None = None):
    """返り値: (合わせた最後の層, 今の層のままのしきい値, 合わせた層のしきい値)。"""
    _, cfg, classes, thr = network()
    rng = np.random.default_rng(seed)
    y, hits = practice(a, sr, rng, seconds)
    H, W0 = hidden(y, sr, level), last_layer()
    Y = frame_targets(hits, H.shape[0], cfg, classes)
    count = Y.sum(axis=0)
    skip = {c for c in range(len(classes)) if count[c] < 16}
    cut = int(H.shape[0] * 2 / 3)
    # 前 2/3 で合わせ、後ろ 1/3 でしきい値を選ぶ。順番に偏りがあるので、10 秒ごとの塊を混ぜてから分ける
    block = np.arange(H.shape[0]) // int(10 * cfg.frame_rate)
    order = rng.permutation(block.max() + 1)
    is_fit = np.isin(block, order[: max(int(round(len(order) * 2 / 3)), 1)])
    del cut
    W = fit(H[is_fit], Y[is_fit], W0, lam, H.std(axis=0), skip)
    one = np.ones((H.shape[0], 1))
    out = [W]
    val = [h for h in hits if not is_fit[min(int(round(h.time * cfg.frame_rate)), is_fit.size - 1)]]
    for w in (W0, W):
        P = sigmoid(np.concatenate([H, one], axis=1) @ w.T) * (~is_fit)[:, None]
        t = dict(thr)
        for c, name in enumerate(classes):
            if c in skip:
                continue
            z0 = np.log(thr[name] / (1 - thr[name]))
            s = [f_by_class(P, val, cfg, classes, c, g) - 0.01 * abs(np.log(g / (1 - g)) - z0) for g in GRID]
            if np.any(np.isfinite(s)):
                t[name] = float(GRID[int(np.nanargmax(s))])
        out.append(t)
    return tuple(out)


def one(arg):
    corpus, d, methods = arg
    s = load_song(corpus, d)
    _, cfg, classes, thr = network()
    a = base_analysis(s, "v6")
    H = hidden(s.x, s.sr)
    Xs, W0 = np.concatenate([H, np.ones((H.shape[0], 1))], axis=1), last_layer()
    rows, cache = {}, {}
    for m in methods:
        t0 = time.time()
        W, t, X = W0, dict(thr), Xs
        if m == "v6n":
            Hn = hidden(s.x, s.sr, -15.0)
            X = np.concatenate([Hn, np.ones((Hn.shape[0], 1))], axis=1)
        elif m != "v6":
            kind, lam = m.split(":")
            if lam not in cache:
                cache[lam] = adapt(a, s.sr, float(lam))
            Wl, t_old, t_new = cache[lam]
            if kind == "thr":
                t = t_old
            elif kind == "last":
                W = Wl
            elif kind == "both":
                W, t = Wl, t_new
        est = pick_hits(sigmoid(X @ W.T), cfg, classes, t)
        dt = time.time() - t0
        b = a if m == "v6" else analyze(s.x, s.sr, hits=est)
        r = measure(s.x, preview(b), s.sr)
        for name, hits in (("採譜", [Hit(h.time, h.cls, None) for h in est]), ("MIDI", b.hits)):  # 採譜そのまま／音の無い打を除いた後
            hr, _ = match(s.truth, hits)
            r[name] = {c: [sum(h.cls == c for h in s.truth), sum(h.cls == c for h in hits), sum(s.truth[i].cls == c for i in hr)] for c in COARSE_CLASSES}
        r["しきい値"], r["秒"] = t, dt
        rows[m] = r
    return corpus, s.id, rows


def f_scores(rs, m, key):
    out = {}
    for c in COARSE_CLASSES:
        n = np.sum([r[m][key][c] for r in rs], axis=0)
        if n[0] >= 20:
            out[c] = (2 * n[2] / max(n[0] + n[1], 1), n[2] / max(n[1], 1), n[2] / n[0])
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("methods", nargs="*", default=["v6", "v6n", "thr:100", "last:100", "both:100", "both:1000"])
    ap.add_argument("--corpora", default="stemgmd,egmdci")
    ap.add_argument("--out", default="exp4_adapt.json")
    a = ap.parse_args()
    t0 = time.time()
    corpora = tuple(a.corpora.split(","))
    res = pmap(one, [(c, d, a.methods) for c, d in list_song_dirs(corpora)])
    (WORK / "results" / a.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    for c in corpora:
        rs = [r[2] for r in res if r[0] == c]
        print(f"== {c}（{len(rs)} 曲、{time.time() - t0:.0f} 秒）")
        for m in a.methods:
            f = f_scores(rs, m, "採譜")
            dd = np.array([r[m]["聞こえ"] - r[a.methods[0]]["聞こえ"] for r in rs])
            print(f"{m:10s} F {np.mean([v[0] for v in f.values()]):.3f}  " + " ".join(f"{k[:2]} {v[0]:.3f}({v[1]:.2f}/{v[2]:.2f})" for k, v in f.items())
                  + "  | " + " ".join(f"{k} {np.mean([r[m][k] for r in rs]):.4f}" for k in ("聞こえ", "足りない", "多い", "抜け", "余分", "stft"))
                  + f"  良い曲 {int(np.sum(dd < 0))}/{len(dd)}  {np.mean([r[m]['秒'] for r in rs]):.1f} 秒", flush=True)
