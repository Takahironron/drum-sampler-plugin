#!/usr/bin/env python3
"""実験 5（3/3）: 網で仕上げたパート分けを、学習に使っていないキットの曲で測る（StemGMD の 12 曲。正解の打点）。

    python frontier/exp5_masknet.py base net net+fine            # StemGMD（分けた音の SN 比と、鳴らした音の距離）
    python frontier/exp5_masknet.py --real 25 base net           # 本物の曲を分離したドラム（打点は採譜 v6。網は fold 0 のもの。数は、間を空けて選ぶ曲の数）

「直した後」は、どの分け方でも、同じ直し（`final.fit` の、いまの形式のままの全部の段）を掛けた後の距離。
fold 0 の網は bluebird・detroit・heavy・portland・roots の音で学習したので、残りの 5 キットの曲に使う。fold 1 は、その逆。
片方の網しか無ければ、その網で測れる曲だけを測る。
"""
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp2_nmfd import hit_snrs, snr  # noqa: E402
from frontier.final import fit  # noqa: E402
from frontier.kits import build, measure, play  # noqa: E402
from frontier.masknet_data import FOLDS  # noqa: E402
from frontier.notes import render_notes  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.labels import COARSE_CLASSES  # noqa: E402


def fold_for(song_id: str) -> int:
    """その曲のキットを、学習に使っていない方の網。"""
    name = song_id.split("_")[1]
    trained = [any(k.replace("_", "")[:12] == name for k in f) for f in FOLDS]
    return 1 if trained[0] else 0


def after(x, sr, b, dur) -> dict:
    """鳴らした音で直した後の距離。"""
    hs, kit, _ = fit(x, sr, b, steps=("音", "継ぐ", "磨く"))
    return measure(x, render_notes(hs, kit, dur), sr)


def one_real(arg):
    """本物の曲（正解は無い）。返り値の形は `one` と同じ（SN 比の欄は空）。"""
    import torch

    from frontier.exp1_bakeoff import read
    from frontier.masknet import load_net, refine

    torch.set_num_threads(1)
    tag, _, path = arg
    X, sr = read(Path(path))
    x = X.mean(axis=1)
    hits = transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"])
    t0 = time.time()
    if tag == "base":
        a = analyze(x, sr, hits=hits)
        sep, stats = a.parts, a.sep_stats
    else:
        sep, stats = refine(x, sr, hits, load_net(WORK / "masknet" / f"{tag.removesuffix('+fine')}_fold0.pt"), tag.endswith("+fine"))
    dt = time.time() - t0
    b = build(sep, stats, hits, sr)
    return tag, Path(path).parent.name, {}, [], dt, measure(x, play(b, x.size / sr), sr), after(x, sr, b, x.size / sr)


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
    return tag, s.id, {c: snr(p, sep[c]) for c, p in s.parts.items() if c in sep and np.sqrt(np.mean(p**2)) > 1e-4}, hit_snrs(s, sep, a.hits), dt, kit, after(s.x, s.sr, b, s.duration)


if __name__ == "__main__":
    args = sys.argv[1:]
    real = "--real" in args
    n_real = next((int(t) for t in args if t.isdigit()), 50)
    tags = [t for t in args if t != "--real" and not t.isdigit()] or ["base", "net", "net+fine"]
    if real:
        from frontier.exp1_bakeoff import files

        F = [str(p) for (_, m), p in sorted(files().items()) if m == "htdemucs_ft"]
        F = F[:: max(len(F) // n_real, 1)][:n_real]
        res = pmap(one_real, [(t, "real", p) for t in tags for p in F])
        print(f"本物の曲 {len(F)} 曲")
    else:
        nets = {t.removesuffix("+fine") for t in tags} - {"base"}
        songs = [(c, d) for c, d in list_song_dirs(("stemgmd",)) if all((WORK / "masknet" / f"{n}_fold{fold_for(load_song(c, d, 1.0).id)}.pt").exists() for n in nets)]
        res = pmap(one, [(t, c, d) for t in tags for c, d in songs])
        print(f"{len(songs)} 曲: {'、'.join(sorted({r[1] for r in res}))}")
        print(f"{'':12s}" + " 曲の SN 比 " + "".join(f"{c:>8s}" for c in COARSE_CLASSES) + " | 単独の打" + "".join(f"{c:>8s}" for c in COARSE_CLASSES)
              + " | 重なった打" + "".join(f"{c:>8s}" for c in COARSE_CLASSES) + " | 秒/曲")
        for n in tags:
            rs = [r for r in res if r[0] == n]
            hs = [h for r in rs for h in r[3]]
            g = lambda c, o: np.median([v for cc, oo, v in hs if cc == c and oo == o]) if any(cc == c and oo == o for cc, oo, _ in hs) else np.nan  # noqa: E731
            print(f"{n:12s}{'':11s}" + "".join(f"{np.mean([r[2][c] for r in rs if c in r[2]]):8.2f}" for c in COARSE_CLASSES) + " |" + " " * 8
                  + "".join(f"{g(c, False):8.2f}" for c in COARSE_CLASSES) + " |" + " " * 10 + "".join(f"{g(c, True):8.2f}" for c in COARSE_CLASSES)
                  + f" | {np.mean([r[4] for r in rs]):.1f}", flush=True)
    ear = lambda m: m["聞こえ"] + m["抜け"] + m["余分"]  # noqa: E731
    for col, label in ((5, "キットを作って、いまの鳴らし方で"), (6, "鳴らした音で直した後")):
        print(label)
        first = {r[1]: ear(r[col]) for r in res if r[0] == tags[0]}
        for n in tags:
            rs = [r for r in res if r[0] == n]
            print(f"{n:12s} 耳 {np.mean([ear(r[col]) for r in rs]):.4f}  " + "  ".join(f"{m} {np.mean([r[col][m] for r in rs]):.4f}" for m in rs[0][col])
                  + f"  {tags[0]} より良い曲（耳） {sum(ear(r[col]) < first[r[1]] - 1e-9 for r in rs)}/{len(rs)}")
