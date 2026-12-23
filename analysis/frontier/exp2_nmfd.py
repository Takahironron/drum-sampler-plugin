#!/usr/bin/env python3
"""実験 2-1: NMFD の改良を、StemGMD の本当のパートで比べる（12 曲、正解の打点）。

物差し: 曲全体の SN 比、打ごとの SN 比（打点から 100 ms。中央値）、他の打と重なった打の SN 比。
使い方: python frontier/exp2_nmfd.py base tpl40 multi ...（名前は VARIANTS）
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.nmfd2 import Options, cluster_hits, separate2  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.labels import COARSE_CLASSES, to_coarse  # noqa: E402
from drumeval.nmfd import config_for, parts_for_hits  # noqa: E402

M3 = (("kick", 2), ("snare", 3), ("hihat", 3), ("tom", 3), ("cymbal", 3))
VARIANTS = {
    "base": ({}, {}),
    "it20": ({"iterations": 20}, {}),
    "it80": ({"iterations": 80}, {}),
    "tpl40": ({"template_frames": 40}, {}),
    "win1024": ({"n_fft": 1024, "hop": 256, "template_frames": 40}, {}),
    "win4096": ({"n_fft": 4096, "hop": 1024, "template_frames": 10}, {}),
    "hop256": ({"n_fft": 2048, "hop": 256, "template_frames": 40}, {}),
    "multi": ({}, {"max_clusters": M3}),
    "multi_ring": ({}, {"max_clusters": M3, "ring": True}),
    "multi_hh_cy": ({}, {"max_clusters": (("hihat", 3), ("cymbal", 3)), "ring": True}),
    "multi6": ({}, {"max_clusters": tuple((c, 6) for c in COARSE_CLASSES), "hits_per_cluster": 6, "ring": True}),
    "adapt1": ({}, {"adapt": 1.0}),
    "adapt.3": ({}, {"adapt": 0.3}),
    "adapt.1": ({}, {"adapt": 0.1}),
    "multi_adapt": ({}, {"max_clusters": M3, "ring": True, "adapt": 0.3}),
}


def options(name, sr):
    c, o = VARIANTS[name]
    return Options(cfg=config_for(sr, **c), **o)


def snr(ref, est):
    return 10 * np.log10((np.sum(ref**2) + 1e-12) / (np.sum((ref - est) ** 2) + 1e-12))


def hit_snrs(s, sep, hits):
    """打ごとの SN 比（打点から 100 ms）と、他の種類の打が ±30 ms にあるか。"""
    out = []
    for h in hits:
        c = to_coarse(h.cls)
        if c not in s.parts or c not in sep:
            continue
        a, b = int(h.time * s.sr), int((h.time + 0.1) * s.sr)
        r, e = s.parts[c][a:b], sep[c][a:b]
        if r.size < 100 or np.max(np.abs(r)) < 1e-4:
            continue
        out.append((c, any(to_coarse(g.cls) != c and abs(g.time - h.time) < 0.03 for g in hits), snr(r, e)))
    return out


def one(arg):
    name, corpus, d = arg
    s = load_song(corpus, d)
    a = base_analysis(s, "oracle")
    opt = options(name, s.sr)
    t0 = time.time()
    cl = cluster_hits(a.parts, s.sr, a.hits, opt) if opt.max_clusters else None
    sep = separate2(s.x, s.sr, a.hits, opt, parts_for_hits(a.hits), cl)
    dt = time.time() - t0
    return name, s.id, {c: snr(p, sep[c]) for c, p in s.parts.items() if c in sep and np.sqrt(np.mean(p**2)) > 1e-4}, hit_snrs(s, sep, a.hits), dt


if __name__ == "__main__":
    names = sys.argv[1:] or list(VARIANTS)
    res = pmap(one, [(n, c, d) for n in names for c, d in list_song_dirs(("stemgmd",))])
    path = WORK / "results" / "exp2_nmfd.json"
    old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    print(f"{'':12s}" + " 曲の SN 比 " + "".join(f"{c:>8s}" for c in COARSE_CLASSES) + " | 単独の打" + "".join(f"{c:>8s}" for c in COARSE_CLASSES)
          + " | 重なった打" + "".join(f"{c:>8s}" for c in COARSE_CLASSES) + " | 秒/曲")
    for n in names:
        rs = [r for r in res if r[0] == n]
        old[n] = [[r[1], r[2], r[3], r[4]] for r in rs]
        hs = [h for r in rs for h in r[3]]
        g = lambda c, o: np.median([v for cc, oo, v in hs if cc == c and oo == o]) if any(cc == c and oo == o for cc, oo, _ in hs) else np.nan  # noqa: E731
        print(f"{n:12s}{'':11s}" + "".join(f"{np.mean([r[2][c] for r in rs if c in r[2]]):8.2f}" for c in COARSE_CLASSES) + " |" + " " * 8
              + "".join(f"{g(c, False):8.2f}" for c in COARSE_CLASSES) + " |" + " " * 10 + "".join(f"{g(c, True):8.2f}" for c in COARSE_CLASSES)
              + f" | {np.mean([r[4] for r in rs]):.1f}", flush=True)
    path.write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
