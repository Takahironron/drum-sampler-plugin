#!/usr/bin/env python3
"""実験 25: 採譜の答えは、刻み（約 10 ms）の位置で揺れる。位置をずらして 4 回走らせて、まとめると、良くなるか。

目隠しの聞き比べ（2026-12-25）で「打が抜けている」と答えのあった所の 1 つは、モデルの出力が 0.82 で、しきい値の 0.85 にわずかに届かなかった。
音の頭を 2.5 ms 落とすだけで、0.97 まで動く。正解のある 40 曲で、まとめ方を比べる（打をまとめた値。キック・スネア・ハイハット）。

    python frontier/exp25_shift.py       # 30 秒ほど
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import list_song_dirs, load_song, pmap  # noqa: E402

import numpy as np  # noqa: E402
from scipy.ndimage import maximum_filter1d  # noqa: E402

from drumeval.features import log_mel, pick_hits  # noqa: E402
from drumeval.infer import import_onnxruntime, load_meta, resample_to  # noqa: E402

SHIFTS = (0, 55, 110, 165)  # サンプル（22,050 Hz）。0、2.5、5、7.5 ms
MAIN = ("kick", "snare", "hihat")
GRID = (0.3, 0.4, 0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95)


def near(p: np.ndarray) -> np.ndarray:
    return maximum_filter1d(p, size=3, axis=0, mode="nearest")


FORMS = {  # まとめ方と、時刻のずれ（秒）
    "いま（1 回）": (lambda P: P[0], 0.0),
    "2.5 ms ずらした 1 回": (lambda P: P[1], 0.0025),
    "5 ms ずらした 1 回": (lambda P: P[2], 0.005),
    "7.5 ms ずらした 1 回": (lambda P: P[3], 0.0075),
    "4 回の平均": (lambda P: P.mean(0), 0.00375),
    "4 回の平均（隣の刻みの山も同じ打）": (lambda P: np.mean([near(p) for p in P], 0) + 1e-3 * P.mean(0), 0.00375),
    "4 回の、一番高い値": (lambda P: P.max(0), 0.00375),
}


def one(arg):
    from mir_eval.util import match_events

    model = os.environ["FRONTIER_MODEL"]
    s, (cfg, classes, _) = load_song(*arg, 60.0), load_meta(model)
    ort = import_onnxruntime()
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    sess = ort.InferenceSession(model, opt, providers=["CPUExecutionProvider"])
    y = resample_to(s.x, s.sr, cfg.sr)
    P = [sess.run(None, {sess.get_inputs()[0].name: log_mel(y[k:], cfg)[None]})[0][0] for k in SHIFTS]
    P = np.stack([p[: min(map(len, P))] for p in P])
    out = {}
    for f, (merge, off) in FORMS.items():
        Q = merge(P)
        for g in GRID:
            H = pick_hits(Q, cfg, classes, g)
            for c in classes:
                e, r = np.array([h.time + off for h in H if h.cls == c]), np.array([h.time for h in s.truth if h.cls == c])
                out[f, g, c] = (len(match_events(r, e, 0.05)) if e.size and r.size else 0, e.size, r.size)
    return s.corpus, out


def f1(t) -> float:
    return 2 * t[0] / max(t[1] + t[2], 1)


def main() -> int:
    _, classes, thr = load_meta(os.environ["FRONTIER_MODEL"])
    res = pmap(one, list_song_dirs(("stemgmd", "egmdci", "egmd")))
    for name, use in (("StemGMD", ("stemgmd",)), ("E-GMD", ("egmdci", "egmd")), ("全部", ("stemgmd", "egmdci", "egmd"))):
        R = [o for c, o in res if c in use]
        print(f"== {name}（{len(R)} 曲）")
        base = None
        for f in FORMS:
            total = {c: np.sum([o[f, thr[c], c] for o in R], axis=0) for c in classes}
            m = sum(total[c] for c in MAIN)
            song = np.array([f1(sum(np.array(o[f, thr[c], c]) for c in MAIN)) for o in R])
            base = song if base is None else base
            best = {c: max(f1(np.sum([o[f, g, c] for o in R], axis=0)) for g in GRID) for c in MAIN}
            print(f"{f:22s} F {f1(m):.3f}、当たり {m[0]}、余分 {m[1] - m[0]}、取りこぼし {m[2] - m[0]} | " + "・".join(f"{c} {f1(total[c]):.3f}" for c in MAIN)
                  + f" | 良い曲 {(song > base + 1e-9).sum()}、悪い曲 {(song < base - 1e-9).sum()} | しきい値を選び直した最良 " + "・".join(f"{c} {best[c]:.3f}" for c in MAIN))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
