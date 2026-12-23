#!/usr/bin/env python3
"""実験 1-2: 製品の経路の音は、どの段で元から離れるか（いまの物差しと、聞こえの物差しの両方で）。

段（下へ行くほど、製品に近い）:
  A 自己再現・本当のパート   正解の打点、本当のパート別録音の、その打自身の音（区間の切り方だけの損失）
  B 自己再現・NMFD           正解の打点、いまのパート分けの、その打自身の音
  C 別の打・本当のパート     正解の打点、本当のパートから作ったキットを、MIDI だけで鳴らす（パート分けが完璧なら）
  D 別の打・NMFD             正解の打点、いまのパート分けのキットを、MIDI だけで鳴らす
  E 製品（v6）               採譜も v6
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, base_path, list_song_dirs, load_song, match_rms, pmap  # noqa: E402
from frontier.percept import compare  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import preview  # noqa: E402
from drumeval.extract import (  # noqa: E402
    aligned_segments, build_kit_by_level, cut_segments_from_parts, hit_segments_from_parts, level_range_for, refine_onsets, render_midi,
    self_render_from_parts, silent_hits, velocity_for_level,
)
from drumeval.labels import Hit  # noqa: E402
from drumeval.metrics import multi_resolution_stft_distance  # noqa: E402


def kit_from_parts(parts, hits, sr, kit_size=24):
    """本当のパートから、`analyzer.analyze` の後半と同じ手順で、キットと MIDI を作る。"""
    pa = {c: (p, sr) for c, p in parts.items() if np.sqrt(np.mean(p**2)) > 1e-5}
    st = {}
    hs = [Hit(h.time, h.cls, None) for h in hits if h.cls in pa]
    hs = refine_onsets(pa, hs, stats=st)
    order = sorted(range(len(hs)), key=lambda i: hs[i].time)
    hs, corr = [hs[i] for i in order], [st["corr"][i] for i in order]
    lev = lambda q: [20 * np.log10(np.max(np.abs(a)) + 1e-9) if a is not None else None for a in hit_segments_from_parts(pa, q)]  # noqa: E731
    levels = lev(hs)
    drop = silent_hits(hs, levels)
    hs, corr = [h for h, d in zip(hs, drop) if not d], [c for c, d in zip(corr, drop) if not d]
    levels = lev(hs)
    segs = aligned_segments(cut_segments_from_parts(pa, hs), hs, corr)
    kit = build_kit_by_level(segs, sr, n_per_class=kit_size)
    for c in kit.parts:
        kit.level_range[c] = level_range_for([lv for lv, h in zip(levels, hs) if lv is not None and h.cls == c])
    out = [Hit(h.time, h.cls, velocity_for_level(lv, kit.level_range[h.cls]) if lv is not None and h.cls in kit.level_range else 100)
           for h, lv in zip(hs, levels)]
    return out, kit, pa


def one(arg):
    corpus, d = arg
    s = load_song(corpus, d)
    a = base_analysis(s, "oracle")
    ys = {}
    if s.parts:
        hs, kit, pa = kit_from_parts(s.parts, s.truth, s.sr)
        ys["A 自己・本当"] = self_render_from_parts(pa, hs, s.duration)
        ys["C 別の打・本当"] = render_midi(hs, kit, duration=s.duration)
    ys["B 自己・NMFD"] = self_render_from_parts({c: (p, s.sr) for c, p in a.parts.items() if c != "residual"}, a.hits, s.duration)
    ys["D 別の打・NMFD"] = preview(a)
    if base_path("v6", s.id).exists():
        ys["E 製品（v6）"] = preview(base_analysis(s, "v6"))
    rows = {}
    for k, y in sorted(ys.items()):
        m = multi_resolution_stft_distance(s.x, match_rms(y, s.x))
        c = compare(s.x, y, s.sr)
        rows[k] = {"stft": m["total"], "聞こえ": c["loudness"], "足りない": c["less"], "多い": c["more"], "抜け": c["missing"], "余分": c["extra"]}
    return corpus, s.id, rows


if __name__ == "__main__":
    t0 = time.time()
    corpora = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("stemgmd", "egmd")
    res = pmap(one, list_song_dirs(corpora))
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    (WORK / "results" / f"exp1_budget_{'_'.join(corpora)}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for c in corpora:
        rs = [r[2] for r in res if r[0] == c]
        print(f"== {c}（{len(rs)} 曲、{time.time() - t0:.0f} 秒）")
        for k in sorted({k for r in rs for k in r}):
            v = [r[k] for r in rs if k in r]
            print(f"{k:16s}" + "  ".join(f"{m} {np.mean([x[m] for x in v]):.3f}" for m in v[0]))
