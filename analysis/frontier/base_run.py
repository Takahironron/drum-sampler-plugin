#!/usr/bin/env python3
"""いまの解析を標本に掛けて作り置き、基準の数字（`regression_baseline.json` の stft_midi など）が再現するかを見る。"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import base_analysis, list_song_dirs, load_song, match_rms, pmap  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import preview  # noqa: E402
from drumeval.metrics import multi_resolution_stft_distance  # noqa: E402


def one(arg):
    (corpus, d), mode = arg
    t0 = time.time()
    s = load_song(corpus, d)
    a = base_analysis(s, mode)
    y = match_rms(preview(a), s.x)
    return s.id, corpus, mode, multi_resolution_stft_distance(s.x, y)["total"], len(a.hits), len(s.truth), time.time() - t0


if __name__ == "__main__":
    corpora = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("stemgmd", "egmd")
    modes = sys.argv[2].split(",") if len(sys.argv) > 2 else ["oracle", "v6"]
    rows = pmap(one, [(sd, m) for m in modes for sd in list_song_dirs(corpora)])
    for r in rows:
        print(f"{r[0]:32s} {r[2]:7s} midi {r[3]:.4f}  打 {r[4]:4d}（正解 {r[5]:4d}） {r[6]:.0f} 秒")
    for m in modes:
        for c in corpora:
            v = [r[3] for r in rows if r[1] == c and r[2] == m]
            if v:
                print(f"平均 {c} {m}: {np.mean(v):.4f}（{len(v)} 曲）")
