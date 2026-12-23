#!/usr/bin/env python3
"""実験 10: パート分けが完全なら、どこまで下がるか（StemGMD。種類ごとの単独の録音がある 12 曲、正解の打点）。

いまの NMFD のパートと、本当のパートのそれぞれで、同じ積み上げ（いま → 強さ → 強さ＋音 → 奏法＋音）を測る。
差が、これから分離を良くして得られる分の上限になる。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp7_all import refit  # noqa: E402
from frontier.exp8_select import fit  # noqa: E402
from frontier.exp9_notes import fit_notes  # noqa: E402
from frontier.kits import build, measure  # noqa: E402
from frontier.notes import render_notes  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.extract import render_midi  # noqa: E402


def one(arg):
    s = load_song(*arg)
    a = base_analysis(s, "oracle")
    rows = {}
    for name, (parts, stats) in {"NMFD": (a.parts, a.sep_stats), "本当": (s.parts, None)}.items():
        b = build(parts, stats, s.truth, s.sr)
        rows[f"{name}:今"] = measure(s.x, render_midi(b.hits, b.kit, duration=s.duration), s.sr)
        rows[f"{name}:強さ"] = measure(s.x, render_midi(*refit(s.x, s.sr, b.hits, b.kit), duration=s.duration), s.sr)
        hs, k, _ = fit(s.x, s.sr, b.hits, b.kit, b.segments)
        rows[f"{name}:強さ＋音"] = measure(s.x, render_midi(hs, k, duration=s.duration), s.sr)
        hs, k, _ = fit_notes(s.x, s.sr, b)
        rows[f"{name}:奏法＋音"] = measure(s.x, render_notes(hs, k, s.duration), s.sr)
    return s.id, rows


if __name__ == "__main__":
    t0 = time.time()
    res = pmap(one, list_song_dirs(("stemgmd",)))
    (WORK / "results" / "exp10_bound.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"{len(res)} 曲、{time.time() - t0:.0f} 秒")
    for k in res[0][1]:
        ref = "NMFD:" + k.split(":")[1]
        print(f"{k:14s} " + " ".join(f"{m} {np.mean([r[k][m] for _, r in res]):.4f}" for m in ("聞こえ", "足りない", "多い", "抜け", "余分", "stft"))
              + f" | 同じ直しの NMFD より良い曲 {sum(r[k]['聞こえ'] < r[ref]['聞こえ'] - 1e-6 for _, r in res)}/{len(res)}", flush=True)
