#!/usr/bin/env python3
"""実験 5（3/3）: 網で仕上げたパート分けを、学習に使っていないキットの曲で測る（StemGMD の 12 曲。正解の打点）。

fold 0 の網は bluebird・detroit・heavy・portland・roots の音で学習したので、残りの 5 キットの曲に使う。fold 1 は、その逆。
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp2_nmfd import hit_snrs, snr  # noqa: E402
from frontier.kits import build, measure, play  # noqa: E402
from frontier.masknet_data import FOLDS  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.labels import COARSE_CLASSES  # noqa: E402


def fold_for(song_id: str) -> int:
    """その曲のキットを、学習に使っていない方の網。"""
    name = song_id.split("_")[1]
    trained = [any(k.replace("_", "")[:12] == name for k in f) for f in FOLDS]
    return 1 if trained[0] else 0


def one(arg):
    import torch

    from frontier.masknet import load_net, refine

    torch.set_num_threads(1)
    tag, corpus, d = arg
    s = load_song(corpus, d)
    a = base_analysis(s, "oracle")
    t0 = time.time()
    if tag == "base":
        sep, stats = dict(a.parts), a.sep_stats
    else:
        name, fine = tag.removesuffix("+fine"), tag.endswith("+fine")
        sep, stats = refine(s.x, s.sr, a.hits, load_net(WORK / "masknet" / f"{name}_fold{fold_for(s.id)}.pt"), fine)
    dt = time.time() - t0
    b = build(sep, stats, s.truth, s.sr)  # 分けた音からキットまで作り、MIDI だけで鳴らして比べる
    kit = measure(s.x, play(b, s.duration), s.sr)
    return tag, s.id, {c: snr(p, sep[c]) for c, p in s.parts.items() if c in sep and np.sqrt(np.mean(p**2)) > 1e-4}, hit_snrs(s, sep, a.hits), dt, kit


if __name__ == "__main__":
    tags = sys.argv[1:] or ["base", "net", "net+fine"]
    res = pmap(one, [(t, c, d) for t in tags for c, d in list_song_dirs(("stemgmd",))])
    print(f"{'':12s}" + " 曲の SN 比 " + "".join(f"{c:>8s}" for c in COARSE_CLASSES) + " | 単独の打" + "".join(f"{c:>8s}" for c in COARSE_CLASSES)
          + " | 重なった打" + "".join(f"{c:>8s}" for c in COARSE_CLASSES) + " | 秒/曲")
    for n in tags:
        rs = [r for r in res if r[0] == n]
        hs = [h for r in rs for h in r[3]]
        g = lambda c, o: np.median([v for cc, oo, v in hs if cc == c and oo == o]) if any(cc == c and oo == o for cc, oo, _ in hs) else np.nan  # noqa: E731
        print(f"{n:12s}{'':11s}" + "".join(f"{np.mean([r[2][c] for r in rs if c in r[2]]):8.2f}" for c in COARSE_CLASSES) + " |" + " " * 8
              + "".join(f"{g(c, False):8.2f}" for c in COARSE_CLASSES) + " |" + " " * 10 + "".join(f"{g(c, True):8.2f}" for c in COARSE_CLASSES)
              + f" | {np.mean([r[4] for r in rs]):.1f}", flush=True)
    print("キットを作って MIDI だけで鳴らした音")
    first = {r[1]: r[5]["聞こえ"] for r in res if r[0] == tags[0]}
    for n in tags:
        rs = [r for r in res if r[0] == n]
        print(f"{n:12s} " + "  ".join(f"{m} {np.mean([r[5][m] for r in rs]):.4f}" for m in rs[0][5])
              + f"  {tags[0]} より良い曲 {sum(r[5]['聞こえ'] < first[r[1]] - 1e-9 for r in rs)}/{len(rs)}")
