#!/usr/bin/env python3
"""実験 1-3: パート分けの損失は、どの種類・どの帯域から来るか（StemGMD。本当のパートがある 12 曲）。

正解の打点で、いまのパート分けから作ったキット（D）と、本当のパートから作ったキット（C）を、種類ごとに入れ替えて、聞こえの距離の動きを見る。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp1_budget import kit_from_parts  # noqa: E402
from frontier.percept import compare  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.extract import render_midi  # noqa: E402
from drumeval.labels import COARSE_CLASSES  # noqa: E402


def by_class(hits, kit, dur):
    return {c: render_midi([h for h in hits if h.cls == c], kit, duration=dur) for c in kit.parts}


def one(arg):
    s = load_song(*arg)
    a = base_analysis(s, "oracle")
    hs, kit, _ = kit_from_parts(s.parts, s.truth, s.sr)
    C, D = by_class(hs, kit, s.duration), by_class(a.hits, a.kit, s.duration)
    zero = np.zeros(int(s.duration * s.sr))
    tot = lambda P: sum(P.values(), zero)  # noqa: E731
    r = {"D": compare(s.x, tot(D), s.sr, gain="none", per_band=True), "C": compare(s.x, tot(C), s.sr, gain="none", per_band=True)}
    for c in COARSE_CLASSES:
        if c in C and c in D:
            r[f"D→C:{c}"] = compare(s.x, tot({**D, c: C[c]}), s.sr, gain="none")
            r[f"C→D:{c}"] = compare(s.x, tot({**C, c: D[c]}), s.sr, gain="none")
            r[f"単独:{c}"] = compare(s.parts[c], D[c], s.sr, gain="none", per_band=True)
            r[f"単独（本当のパート）:{c}"] = compare(s.parts[c], C[c], s.sr, gain="none", per_band=True)
    return s.id, r


if __name__ == "__main__":
    res = pmap(one, list_song_dirs(("stemgmd",)))
    clean = lambda v: v.tolist() if isinstance(v, np.ndarray) else v  # noqa: E731
    (WORK / "results" / "exp1_classes.json").write_text(json.dumps([(i, {k: {m: clean(v) for m, v in d.items()} for k, d in r.items()}) for i, r in res],
                                                                   ensure_ascii=False), encoding="utf-8")
    keys = ["D", "C"] + [f"{a}:{c}" for a in ("D→C", "C→D", "単独", "単独（本当のパート）") for c in COARSE_CLASSES]
    for k in keys:
        v = [r[k] for _, r in res if k in r]
        if not v:
            continue
        print(f"{k:28s}（{len(v):2d}）" + "  ".join(f"{n} {np.mean([x[m] for x in v]):.4f}" for m, n in
                                                 (("loudness", "聞こえ"), ("less", "足りない"), ("more", "多い"), ("missing", "抜け"), ("extra", "余分"))))
    print("帯域ごとの過不足（全体の大きさに対する %。負 ＝ 再現が足りない）")
    f = res[0][1]["D"]["bands_hz"]
    edges = [0, 100, 250, 600, 1500, 4000, 8000, 20000]
    print(f"{'':28s}" + "".join(f"{f'{a}-{b}':>12s}" for a, b in zip(edges[:-1], edges[1:])))
    for k in ["D", "C"] + [f"単独:{c}" for c in COARSE_CLASSES]:
        if not any(k in r for _, r in res):
            continue
        v = np.mean([r[k]["band_signed"] for _, r in res if k in r], axis=0)
        w = np.mean([r[k]["band_loudness"] for _, r in res if k in r], axis=0)
        print(f"{k:28s}" + "".join(f"{100 * v[(f >= a) & (f < b)].sum():6.1f}/{100 * w[(f >= a) & (f < b)].sum():4.1f} " for a, b in zip(edges[:-1], edges[1:])))
