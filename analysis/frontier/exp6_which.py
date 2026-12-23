#!/usr/bin/env python3
"""実験 6-4: 強さの選び直しは、どの種類で効いているか。強さの測定がもともと正確な種類（キック・スネア）は、動かさない方が良いか。

- `全部`: 今の形（どの種類も、同じ弱い罰）
- `ハイハット・シンバルだけ`、`キック・スネアだけ`: その種類だけ選び直す
- `種類で罰を変える`: キック・スネア・タムは、測った強さから離れる罰を 10 倍（`FIRM`）に
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.earrender import EarRenderer, Item  # noqa: E402
from frontier.exp6_refit import FIRM, STAY, agreement, pairs, refit_levels  # noqa: E402
from frontier.kits import measure  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.extract import level_for_velocity, render_midi  # noqa: E402
from drumeval.labels import COARSE_CLASSES  # noqa: E402

ALL = set(COARSE_CLASSES)
VARIANTS = {"全部": dict(stay=STAY), "ハイハット・シンバルだけ": dict(stay=STAY, only={"hihat", "cymbal"}), "キック・スネアだけ": dict(stay=STAY, only={"kick", "snare"}),
            "種類で罰を変える（10 倍）": dict(stay=FIRM), "種類で罰を変える（100 倍）": dict(stay={c: v * (10 if v > STAY else 1) for c, v in FIRM.items()})}


def one(arg):
    corpus, d = arg
    s = load_song(corpus, d)
    rows = {}
    for mode in ("oracle", "v6"):
        a = base_analysis(s, mode)

        def put(name, hs, kit):
            r = measure(s.x, render_midi(hs, kit, duration=s.duration), s.sr)
            r["強さ"] = {q: pairs([h for h in s.truth if h.cls == q], [h for h in hs if h.cls == q]) for q in COARSE_CLASSES}
            rows[f"{mode}:{name}"] = r

        put("今", a.hits, a.kit)
        R = EarRenderer(s.x, a.kit, s.sr)
        for name, kw in VARIANTS.items():
            R.load([Item(h.cls, h.time, level_for_velocity(h.velocity, a.kit.level_range[h.cls])) for h in a.hits if h.cls in a.kit.parts])
            refit_levels(R, **kw)
            put(name, *R.result())
    return corpus, s.id, rows


if __name__ == "__main__":
    t0 = time.time()
    corpora = ("stemgmd", "egmdci")
    res = pmap(one, [(c, d) for c, d in list_song_dirs(corpora)])
    (WORK / "results" / "exp6_which.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    for c in corpora:
        rs = [r[2] for r in res if r[0] == c]
        print(f"== {c}（{len(rs)} 曲、{time.time() - t0:.0f} 秒）")
        for k in rs[0]:
            print(f"{k:30s} " + " ".join(f"{m} {np.mean([r[k][m] for r in rs]):.4f}" for m in ("聞こえ", "足りない", "多い", "抜け", "余分", "stft"))
                  + f" | 強さの順位相関 {agreement(rs, k)}", flush=True)
