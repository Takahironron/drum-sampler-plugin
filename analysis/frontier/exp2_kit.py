#!/usr/bin/env python3
"""実験 2-2: パート分けの改良を、キットまで作って「MIDI だけで鳴らした音」で比べる（正解の打点）。

- `share`: 残差の成分に入った音（いまは捨てている）を、そこにいるパートへ配り直す割合。
- 名前は `exp2_nmfd.VARIANTS` のもの（`base`、`multi_ring` など）に `+share1` のように足せる。`true` は本当のパート（StemGMD だけ）。
- `--bleed -15` で、他の楽器のにじみ（合成。ドラムとの比 dB）を混ぜた音で同じことをする（実際のステムに近い条件）。測るのは、にじみの無い元との差。
使い方: python frontier/exp2_kit.py base base+share1 multi_ring --corpora stemgmd,egmdci
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp2_nmfd import VARIANTS, options  # noqa: E402
from frontier.kits import build, masks_to_parts, measure, play, snr  # noqa: E402
from frontier.nmfd2 import cluster_hits, factorize  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.labels import COARSE_CLASSES  # noqa: E402
from drumeval.nmfd import parts_for_hits  # noqa: E402


def add_bleed(x, sr, db, seed):
    from drumeval.bleed import render_bleed

    b = np.asarray(render_bleed(x.size / sr, sr, np.random.default_rng(seed)), dtype=float)
    b = np.pad(b, (0, max(x.size - b.size, 0)))[: x.size]
    return x + b * np.sqrt(np.mean(x**2) / (np.mean(b**2) + 1e-20)) * 10 ** (db / 20)


def split(x, sr, hits, name, parts0):
    """名前の版でパートに分ける。返り値: (パート, 確からしさの材料)。"""
    var, _, share = name.partition("+share")
    opt = options(var, sr)
    names = parts_for_hits(hits)
    cl = cluster_hits(parts0, sr, hits, opt) if opt.max_clusters else [0] * len(hits)
    X, lam = factorize(x, sr, hits, opt, names, cl)
    P = lam**opt.cfg.mask_exponent
    return masks_to_parts(X, P / (P.sum(axis=0) + 1e-20), [*names, "residual"], opt.cfg, x.size, float(share or 0.0))


def one(arg):
    name, bleed, corpus, d = arg
    s = load_song(corpus, d)
    x = s.x if bleed is None else add_bleed(s.x, s.sr, bleed, sum(s.id.encode()))
    t0 = time.time()
    if name == "true":
        if not s.parts:
            return None
        sep, stats = dict(s.parts), None
    else:
        sep, stats = split(x, s.sr, s.truth, name, base_analysis(s, "oracle").parts)
    dt = time.time() - t0
    b = build(sep, stats, s.truth, s.sr)
    r = measure(s.x, play(b, s.duration), s.sr)
    q = {c: snr(p, sep[c]) for c, p in s.parts.items() if c in sep and np.sqrt(np.mean(p**2)) > 1e-4} if name != "true" else {}
    return name, corpus, s.id, r, q, dt


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--corpora", default="stemgmd,egmdci")
    ap.add_argument("--bleed", type=float, default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    corpora = tuple(a.corpora.split(","))
    songs = list_song_dirs(corpora)
    res = [r for r in pmap(one, [(n, a.bleed, c, d) for n in a.names for c, d in songs]) if r]
    if a.out:
        p = WORK / "results" / a.out
        old = json.loads(p.read_text(encoding="utf-8")) if p.exists() else []
        p.write_text(json.dumps(old + [[a.bleed, *r] for r in res], ensure_ascii=False), encoding="utf-8")
    for c in corpora:
        base = {r[2]: r[3]["聞こえ"] for r in res if r[1] == c and r[0] == a.names[0]}
        print(f"== {c}（{len(base)} 曲）" + (f"、にじみ {a.bleed:g} dB" if a.bleed is not None else ""))
        for n in a.names:
            v = [r for r in res if r[1] == c and r[0] == n]
            if not v:
                continue
            d = np.array([r[3]["聞こえ"] - base[r[2]] for r in v])
            sn = "  ".join(f"{k} {np.mean([r[4][k] for r in v if k in r[4]]):.1f}" for k in COARSE_CLASSES if any(k in r[4] for r in v))
            print(f"{n:20s}" + "  ".join(f"{m} {np.mean([r[3][m] for r in v]):.4f}" for m in v[0][3]) + f"  良い曲 {int(np.sum(d < 0))}/{len(d)}" + (f"  SN 比 {sn}" if sn else "")
                  + f"  {np.mean([r[5] for r in v]):.1f} 秒", flush=True)
