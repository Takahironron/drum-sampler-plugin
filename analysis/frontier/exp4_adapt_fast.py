#!/usr/bin/env python3
"""実験 4-2 の下調べ: 曲ごとの適応の決め方を、採譜の F だけで比べる（パート分けとキット作りは、1 回目の分だけ。40 曲で数分）。

比べるもの（名前 → 決め方）: 罰の強さ λ、しきい値も選び直すか、種類を動かす条件（`gate`）、作る演奏の長さ、残差を混ぜるか。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp4_adapt import GRID, f_by_class, fit, frame_targets, hidden, last_layer, network, practice, sigmoid  # noqa: E402
from frontier.exp4_threshold import match  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.features import pick_hits  # noqa: E402
from drumeval.labels import COARSE_CLASSES  # noqa: E402

LAMS = (30.0, 100.0, 300.0, 1000.0, 3000.0)


def add_one(H):
    return np.concatenate([H, np.ones((H.shape[0], 1))], axis=1)


def evidence(a, prob, cfg, classes):
    """種類ごとの、1 回目の打の数と、確率の中央値（誤検出の多い種類は、しきい値すれすれの打が多い）。"""
    out = {}
    for c, name in enumerate(classes):
        t = [int(round(h.time * cfg.frame_rate)) for h in a.hits if h.cls == name]
        p = [float(prob[max(i - 3, 0) : i + 4, c].max()) for i in t if i < len(prob)]
        cf = [q for h, q in zip(a.hits, a.confidence) if h.cls == name and q is not None]
        out[name] = (len(t), float(np.median(p)) if p else 0.0, float(np.median(cf)) if cf else 0.0)
    return out


def one(arg):
    corpus, d = arg
    s = load_song(corpus, d)
    _, cfg, classes, thr = network()
    a = base_analysis(s, "v6")
    X, W0 = add_one(hidden(s.x, s.sr)), last_layer()
    P0 = sigmoid(X @ W0.T)
    ev = evidence(a, P0, cfg, classes)
    out = {"証拠": ev}

    def score(W, t):
        est = pick_hits(sigmoid(X @ W.T), cfg, classes, t)
        hr, _ = match(s.truth, est)
        return {c: [sum(h.cls == c for h in s.truth), sum(h.cls == c for h in est), sum(s.truth[i].cls == c for i in hr)] for c in COARSE_CLASSES}

    out["v6"] = score(W0, thr)
    out["v6n"] = score_n(s, W0, thr, cfg, classes)
    for tag, sec, noise in (("", 90.0, True), ("長", 180.0, True), ("残差なし", 90.0, False)):
        rng = np.random.default_rng(0)
        if noise:
            y, hits = practice(a, s.sr, rng, sec)
        else:
            r = a.parts.pop("residual")
            y, hits = practice(a, s.sr, rng, sec)
            a.parts["residual"] = r
        H = hidden(y, s.sr)
        Y = frame_targets(hits, H.shape[0], cfg, classes)
        block = np.arange(H.shape[0]) // int(10 * cfg.frame_rate)
        order = rng.permutation(block.max() + 1)
        is_fit = np.isin(block, order[: max(int(round(len(order) * 2 / 3)), 1)])
        val = [h for h in hits if not is_fit[min(int(round(h.time * cfg.frame_rate)), is_fit.size - 1)]]
        few = {c for c in range(len(classes)) if Y[:, c].sum() < 16}
        weak = few | {c for c, n in enumerate(classes) if ev[n][0] < 16 or ev[n][1] < 0.97}
        Hv = add_one(H)

        def pick_thr(W, skip):
            Q = sigmoid(Hv @ W.T) * (~is_fit)[:, None]
            t = dict(thr)
            for c, name in enumerate(classes):
                if c in skip:
                    continue
                z0 = np.log(thr[name] / (1 - thr[name]))
                f = [f_by_class(Q, val, cfg, classes, c, g) - 0.01 * abs(np.log(g / (1 - g)) - z0) for g in GRID]
                if np.any(np.isfinite(f)):
                    t[name] = float(GRID[int(np.nanargmax(f))])
            return t

        out[f"thr{tag}"] = score(W0, pick_thr(W0, few))
        out[f"thr+gate{tag}"] = score(W0, pick_thr(W0, weak))
        for lam in LAMS if tag == "" else (300.0,):
            W = fit(H[is_fit], Y[is_fit], W0, lam, H.std(axis=0), few)
            Wg = W.copy()
            for c in weak:
                Wg[c] = W0[c]
            out[f"last:{lam:g}{tag}"] = score(W, thr)
            out[f"last+gate:{lam:g}{tag}"] = score(Wg, thr)
            out[f"both:{lam:g}{tag}"] = score(W, pick_thr(W, few))
            out[f"both+gate:{lam:g}{tag}"] = score(Wg, pick_thr(Wg, weak))
    return corpus, s.id, out


def score_n(s, W0, thr, cfg, classes):
    est = pick_hits(sigmoid(add_one(hidden(s.x, s.sr, -15.0)) @ W0.T), cfg, classes, thr)
    hr, _ = match(s.truth, est)
    return {c: [sum(h.cls == c for h in s.truth), sum(h.cls == c for h in est), sum(s.truth[i].cls == c for i in hr)] for c in COARSE_CLASSES}


def table(res, corpora):
    keys = [k for k in res[0][2] if k != "証拠"]
    for c in corpora:
        rs = [r[2] for r in res if r[0] == c]
        if not rs:
            continue
        print(f"== {c}（{len(rs)} 曲）F（適合率/再現率）")
        for k in keys:
            row, fs = [], []
            for cls in COARSE_CLASSES:
                n = np.sum([r[k][cls] for r in rs], axis=0)
                if n[0] < 20:
                    row.append(f"{cls[:2]} 余分{n[1]:3d}")
                    continue
                f = 2 * n[2] / max(n[0] + n[1], 1)
                fs.append(f)
                row.append(f"{cls[:2]} {f:.3f}({n[2] / max(n[1], 1):.2f}/{n[2] / n[0]:.2f})")
            tot = np.sum([[r[k][q][j] for q in COARSE_CLASSES for r in rs] for j in range(3)], axis=1)
            print(f"{k:22s} 平均 {np.mean(fs):.3f}  全打 {2 * tot[2] / (tot[0] + tot[1]):.3f}  " + "  ".join(row))


if __name__ == "__main__":
    t0 = time.time()
    corpora = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("stemgmd", "egmdci", "egmd")
    res = pmap(one, list_song_dirs(corpora))
    (WORK / "results" / "exp4_adapt_fast.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    table(res, corpora)
    print(f"{time.time() - t0:.0f} 秒")
