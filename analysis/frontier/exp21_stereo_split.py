#!/usr/bin/env python3
"""実験 21: 左右の違いを、パート分けの手がかりに使う。

いまのパート分け（NMFD）は、左右の平均だけを見る。ドラムの録音では、ハイハットは脇、キックとスネアは真ん中に置かれることが多く、左右の違いは、
同じ時刻・同じ帯域に重なった音を分ける手がかりになる。

- いま: 左右の平均で作ったマスクを、左と右に同じように掛ける
- 左と右／中央と差: 2 枚のスペクトログラムを縦に並べて、1 つの活性で一緒に分解する（打点と反復の数は同じ。計算は 2 倍）
- Wiener: その結果から、種類ごと・帯域ごとの左右の混ざり方を見積もり、左右の違いで、もう一度分ける
- 本当のパート: 分け方が完全なとき（標本だけ）

    python frontier/exp21_stereo_split.py --sets stemgmd          # 本当のパート（ステレオ）との差。`fetch_stemgmd_stereo.py` の標本
    python frontier/exp21_stereo_split.py --sets real --limit 24   # 本物の曲。鳴らした音と元の差だけ
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import DATA, WORK, pmap  # noqa: E402
from frontier.compare_renders import measure  # noqa: E402
from frontier.exp1_bakeoff import ROOT, read  # noqa: E402
from frontier.final import fit  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.notes import render_notes  # noqa: E402
from frontier.percept import compare  # noqa: E402
from frontier.stereo import joined, separate_stereo, stereo_kits  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.labels import COARSE_CLASSES, load_hits_midi, to_coarse  # noqa: E402

WAYS = {"いま": {}, "左と右": {"views": "LR"}, "中央と差": {"views": "MS"}, "中央と差＋Wiener": {"views": "MS", "wiener": 1}}


def one(job):
    corpus, path, ways = job
    t0 = time.time()
    if corpus == "stemgmd":
        X, sr = read(Path(path) / "drums.wav")
        n = min(len(X), 30 * sr)
        X = X[:n]
        true = {c: read(Path(path) / f"{c}.wav")[0][:n] for c in COARSE_CLASSES}
        raw = [h for h in load_hits_midi(Path(path) / "hits.mid") if h.time < n / sr and to_coarse(h.cls) in COARSE_CLASSES]
    else:
        X, sr = read(Path(path))
        X, true = X[:, :2], {}
        raw = transcribe_onnx(X.mean(axis=1), sr, os.environ["FRONTIER_MODEL"])
    dur, x2, m = len(X) / sr, joined(X, sr), X.mean(axis=1)
    out = {}
    for name in [w for w in WAYS if w in ways] + (["本当のパート"] if true else []):
        t1 = time.time()
        if name == "本当のパート":
            stats, sides = None, [{c: y[:, k] for c, y in true.items()} for k in range(2)]
            parts = {c: y.mean(axis=1) for c, y in true.items()}
        else:
            parts, stats, sides = separate_stereo(X, sr, raw, **WAYS[name])
        sec = time.time() - t1
        r = {"秒": sec, "分け": {}}
        for c, y in parts.items():
            if c in true and np.sum(true[c] ** 2) > 1e-6 * np.sum(X**2):
                est = np.stack([s[c] for s in sides], axis=1)
                r["分け"][c] = (float(10 * np.log10(np.sum(true[c] ** 2) / (np.sum((true[c] - est) ** 2) + 1e-12))),
                               compare(joined(true[c], sr), joined(est, sr), sr)["loudness"], float(10 * np.log10(np.sum(est**2) / np.sum(true[c] ** 2) + 1e-12)))
        b = build(parts, stats, raw, sr)
        play = lambda hs, kit: np.stack([render_notes(hs, k, dur) for k in stereo_kits(kit, sides, b.hits, sr)], axis=1)  # noqa: B023, E731
        r["今の強さ"] = measure(x2, joined(play(b.hits, b.kit), sr), sr)
        st: dict = {}
        fit(m, sr, b, steps=(), stages=st)
        r["強さの直し"] = measure(x2, joined(play(*st["強さ"][:2]), sr), sr)
        out[name] = r
    return corpus, Path(path).stem, out, time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="stemgmd")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ways", default=",".join(WAYS))
    ap.add_argument("--out", default="exp21_stereo_split")
    a = ap.parse_args()
    jobs = []
    for s in a.sets.split(","):
        F = sorted(str(d) for d in (DATA / "stemgmd_stereo").iterdir() if (d / "drums.wav").exists()) if s == "stemgmd" else sorted(str(p) for p in (ROOT / "ref").glob("*.wav"))
        F = F[:: max(len(F) // a.limit, 1)][: a.limit] if a.limit else F
        jobs += [(s, f, a.ways.split(",")) for f in F]
    res = pmap(one, jobs)
    (WORK / "results" / f"{a.out}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    for s in a.sets.split(","):
        R = [r for r in res if r[0] == s]
        names = list(R[0][2])
        print(f"\n== {s}（{len(R)} 曲。1 曲 {np.mean([r[3] for r in R]):.0f} 秒）")
        if s == "stemgmd":
            print("分けたパートと、本当のパート（左右の 2 本）: SN 比 dB／聞こえの差／音量のずれ dB")
            for w in names:
                print(f"  {w:14s}", "  ".join(f"{c} {np.mean([r[2][w]['分け'][c][0] for r in q]):.1f}／{np.mean([r[2][w]['分け'][c][1] for r in q]):.3f}／{np.mean([r[2][w]['分け'][c][2] for r in q]):+.1f}（{len(q)}）"
                                         for c in COARSE_CLASSES if (q := [r for r in R if c in r[2][w]["分け"]])))
        for form in ("今の強さ", "強さの直し"):
            for w in names:
                v = lambda k, n=w: np.array([r[2][n][form][k] for r in R])  # noqa: B023, E731
                print(f"  {form} {w:14s} 耳 {v('ear').mean():.4f} 聞こえ {v('loudness').mean():.4f} STFT {v('stft').mean():.4f} | いまより良い曲 耳 {(v('ear') < v('ear', 'いま')).sum()}・STFT {(v('stft') < v('stft', 'いま')).sum()}／{len(R)} | 分ける時間 {np.mean([r[2][w]['秒'] for r in R]):.0f} 秒")
