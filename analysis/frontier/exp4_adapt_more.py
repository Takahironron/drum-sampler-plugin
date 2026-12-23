#!/usr/bin/env python3
"""実験 4-3: 曲ごとの適応の、弱点（小さい打の取りこぼしが増える、無い種類の誤検出が増える）への手当て。

適応は「見つかった音」に合わせるので、1 回目に見つからなかった叩き方（ゴーストノート、リム）には、かえって鈍くなる。
- `残`: 適応した採譜に、1 回目の打のうち確かなもの（確率 0.97 以上）を足し戻す
- `n`: 入力の音量をそろえた値（peak −15 dBFS）で、作る演奏も元の曲も見る（キットも、その採譜から作り直す）
- `2周`: 適応した採譜でもう一度分けてキットを作り、もう一度合わせる
どれも、最後の層の適応（λ）としきい値の選び直し、`+gate`（証拠の弱い種類は動かさない）。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp4_adapt import GRID, f_by_class, fit, frame_targets, hidden, last_layer, network, practice, sigmoid  # noqa: E402
from frontier.exp4_adapt_fast import add_one, evidence, table  # noqa: E402
from frontier.exp4_threshold import match  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.features import pick_hits  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit  # noqa: E402

LAMS = (300.0, 3000.0)


def learn(a, sr, level, lams, ev, cfg, classes, thr, W0, seed=0):
    """{決め方: (層, しきい値)}。証拠の弱い種類は動かさない。"""
    rng = np.random.default_rng(seed)
    y, hits = practice(a, sr, rng, 90.0)
    H = hidden(y, sr, level)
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

    out = {"thr": (W0, pick_thr(W0, weak))}
    for lam in lams:
        W = fit(H[is_fit], Y[is_fit], W0, lam, H.std(axis=0), weak)
        out[f"last:{lam:g}"] = (W, thr)
        out[f"both:{lam:g}"] = (W, pick_thr(W, weak))
    return out


def with_confidence(hits, P, cfg, classes):
    """[(打, その時刻の確率)]"""
    return [(h, float(P[int(round(h.time * cfg.frame_rate)), classes.index(h.cls)])) for h in hits]


def one(arg):
    corpus, d = arg
    s = load_song(corpus, d)
    _, cfg, classes, thr = network()
    a = base_analysis(s, "v6")
    W0 = last_layer()
    X = {None: add_one(hidden(s.x, s.sr)), -15.0: add_one(hidden(s.x, s.sr, -15.0))}
    out = {}

    def count(est):
        hr, _ = match(s.truth, est)
        return {c: [sum(h.cls == c for h in s.truth), sum(h.cls == c for h in est), sum(s.truth[i].cls == c for i in hr)] for c in COARSE_CLASSES}

    def add_back(est, first):
        """適応した答えに、1 回目の確かな打（確率 0.97 以上）で、近く（45 ms）に同じ種類の打が無いものを足す。"""
        have = {c: np.array([h.time for h in est if h.cls == c]) for c in classes}
        return est + [h for h, p in first if p >= 0.97 and not (have[h.cls].size and np.min(np.abs(have[h.cls] - h.time)) < 0.045)]

    P0 = {lv: sigmoid(Z @ W0.T) for lv, Z in X.items()}
    first = {lv: with_confidence(pick_hits(P, cfg, classes, thr), P, cfg, classes) for lv, P in P0.items()}
    out["v6"], out["v6n"] = count([h for h, _ in first[None]]), count([h for h, _ in first[-15.0]])
    base = {"": (a, None), "n": (analyze(s.x, s.sr, hits=[Hit(h.time, h.cls, None) for h, _ in first[-15.0]]), -15.0)}
    second = {}
    for tag, (b, level) in base.items():
        for k, (W, t) in learn(b, s.sr, level, LAMS, evidence(b, P0[level], cfg, classes), cfg, classes, thr, W0).items():
            est = pick_hits(sigmoid(X[level] @ W.T), cfg, classes, t)
            out[f"{k} {tag}"], out[f"{k} {tag}残"] = count(est), count(add_back(est, first[level]))
            second[k, tag] = add_back(est, first[level])
    b = analyze(s.x, s.sr, hits=[Hit(h.time, h.cls, None) for h in sorted(second["both:300", "n"], key=lambda h: h.time)])
    for k, (W, t) in learn(b, s.sr, -15.0, LAMS, evidence(b, P0[-15.0], cfg, classes), cfg, classes, thr, W0).items():
        est = pick_hits(sigmoid(X[-15.0] @ W.T), cfg, classes, t)
        out[f"{k} n2周"], out[f"{k} n2周残"] = count(est), count(add_back(est, first[-15.0]))
    return corpus, s.id, out


if __name__ == "__main__":
    t0 = time.time()
    corpora = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("stemgmd", "egmdci", "egmd")
    res = pmap(one, list_song_dirs(corpora))
    (WORK / "results" / "exp4_adapt_more.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    table(res, corpora)
    print(f"{time.time() - t0:.0f} 秒")
