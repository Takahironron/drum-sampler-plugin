#!/usr/bin/env python3
"""実験 11: 本物の曲から分離したドラムのステムで、製品の経路と、直しの積み上げを測る（正解の打点は無い）。

材料は、実験 1-4 と同じ公開データ（2025 Metrics Bake-off）の、htdemucs_ft で分離したドラム（MUSDB18 の test の 50 曲、30 秒ずつ）。
仕上げまで済んだ曲を分離した音なので、区分 A（CD 曲のステム）に一番近い。評価にだけ使い、リポジトリには入れない（README は CC BY-NC-SA 4.0）。

比べる相手は、入力のステムそのもの（製品の「元のステム」）。採譜は v6 と、入力の音量をそろえた v6n（区分 A の聞き比べと同じ組）。
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, pmap  # noqa: E402
from frontier.exp1_bakeoff import files, read  # noqa: E402
from frontier.exp3_graft import graft  # noqa: E402
from frontier.exp7_all import refit  # noqa: E402
from frontier.exp9_notes import fit_notes  # noqa: E402
from frontier.kits import build, measure  # noqa: E402
from frontier.notes import render_notes  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit  # noqa: E402

METHOD = "htdemucs_ft"
MEASURES = ("耳", "聞こえ", "足りない", "多い", "抜け", "余分", "stft")


def one(arg):
    track, path = arg
    X, sr = read(Path(path))
    x = X.mean(axis=1)
    if np.sqrt(np.mean(x**2)) < 10 ** (-50 / 20):
        return track, None
    rows, count = {}, {}
    for name, level in (("v6", "none"), ("v6n", "peak:-15")):
        raw = transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"], input_level=level)
        if len(raw) < 20:
            return track, None
        dur = x.size / sr
        a = analyze(x, sr, hits=raw)
        b = build(a.parts, a.sep_stats, raw, sr)
        count[name] = {c: sum(h.cls == c for h in b.hits) for c in COARSE_CLASSES}

        def put(label, y):
            r = measure(x, y, sr)
            rows[f"{name}:{label}"] = {**r, "耳": r["聞こえ"] + r["抜け"] + r["余分"]}

        put("今", render_midi(b.hits, b.kit, duration=dur))
        if name == "v6":
            put("強さ", render_midi(*refit(x, sr, b.hits, b.kit), duration=dur))
            kit, _ = graft(b.kit, b.segments, sr, np.random.default_rng(0))
            put("継ぐ＋強さ", render_midi(*refit(x, sr, b.hits, kit), duration=dur))
        t0 = time.time()
        hs, k, info = fit_notes(x, sr, b)
        put("奏法＋音", render_notes(hs, k, dur))
        rows[f"{name}:奏法＋音"]["秒"] = time.time() - t0
        count[name + ":ノート"] = {c: v["ノート"] for c, v in info.items()}
    return track, rows, count


if __name__ == "__main__":
    t0 = time.time()
    F = [(t, str(p)) for (t, m), p in sorted(files().items()) if m == METHOD]
    if len(sys.argv) > 1:
        F = F[: int(sys.argv[1])]
    res = [r for r in pmap(one, F) if r[1] is not None]
    (WORK / "results" / "exp11_real.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"{len(res)} 曲（全部で {len(F)} 曲。打が 20 に満たない曲と、ほぼ無音の曲は除く）、{time.time() - t0:.0f} 秒")
    for k in res[0][1]:
        ref = "v6:今"
        print(f"{k:14s} " + " ".join(f"{m} {np.mean([r[1][k][m] for r in res]):.4f}" for m in MEASURES)
              + f" | v6:今 より良い曲 耳 {sum(r[1][k]['耳'] < r[1][ref]['耳'] - 1e-6 for r in res)}・聞こえ {sum(r[1][k]['聞こえ'] < r[1][ref]['聞こえ'] - 1e-6 for r in res)}"
              f"・STFT {sum(r[1][k]['stft'] < r[1][ref]['stft'] - 1e-6 for r in res)}/{len(res)}", flush=True)
    for n in ("v6", "v6n"):
        print(f"{n} の打の数（合計）: " + "  ".join(f"{c} {sum(r[2][n][c] for r in res)}" for c in COARSE_CLASSES))
    print("v6n が v6 より良い曲（いまの鳴らし方）: " + "  ".join(f"{m} {sum(r[1]['v6n:今'][m] < r[1]['v6:今'][m] - 1e-6 for r in res)}/{len(res)}" for m in MEASURES))
