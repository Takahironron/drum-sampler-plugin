#!/usr/bin/env python3
"""実験 31: 曲の途中で音が変わる曲での、区切りごとのパート分け（`sections.py`）。

StemGMD の標本（パートごとの本当の録音がある）から、キットの違う 2 曲をつないで、「前半と後半で、音の違う曲」を作る。1 つのひな形を全体に当てる、いまのパート分けが
どれだけ損をするか、区切りごとに合わせ直すと、どれだけ戻るかを、(1) 分けた音と本当のパートの近さ、(2) MIDI だけで鳴らした音の近さ、の両方で見る。

    FRONTIER_MODEL=…/crnn_egmd_v7.onnx python frontier/exp31_change.py [--seconds 40] [--sec 20] [--same]

`--same` は、同じ曲をそのまま（つながずに）使う ＝ 音の変わらない曲で、悪くならないかの確かめ。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from frontier.common import WORK, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.compare_renders import measure  # noqa: E402
from frontier.exp6_refit import KEEP  # noqa: E402
from frontier.final import fit, ordered  # noqa: E402
from frontier.kits import build, snr  # noqa: E402
from frontier.percept import compare  # noqa: E402
from frontier.sections import separate_by_sections  # noqa: E402
from frontier.spread import fit_spread, items_of  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402

CLASSES = ("kick", "snare", "hihat", "cymbal")
HIGH_HZ = 4000.0


def joined(a, b, sec: float):
    """2 曲の頭の `sec` 秒ずつをつないだ (音, 本当のパート, サンプリング周波数)。後ろの曲の音量は、前の曲にそろえる。"""
    n = int(sec * a.sr)
    g = np.sqrt(np.mean(a.x[:n] ** 2)) / (np.sqrt(np.mean(b.x[:n] ** 2)) + 1e-12)
    zero = lambda s: np.zeros(min(n, s.x.size))  # noqa: E731
    parts = {c: np.concatenate([a.parts.get(c, zero(a))[:n], g * b.parts.get(c, zero(b))[:n]]) for c in sorted({*a.parts, *b.parts})}
    return np.concatenate([a.x[:n], g * b.x[:n]]), parts, a.sr


def one(arg):
    da, db, seconds, sec, iterations = arg
    a = load_song("stemgmd", Path(da), 60.0)
    if db is None:
        x, truth, sr, name = a.x, a.parts, a.sr, a.id
    else:
        b = load_song("stemgmd", Path(db), 60.0)
        x, truth, sr = joined(a, b, seconds)
        name = f"{a.id}+{b.id}"
    dur, raw, rows = x.size / sr, transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"]), {}
    an = analyze(x, sr, hits=raw)
    for label, (parts, stats) in {"全体で 1 つ": (an.parts, an.sep_stats), "区切りごと": separate_by_sections(x, sr, raw, sec, iterations)}.items():
        r = {}
        for c in CLASSES:
            if c in parts and c in truth and np.sqrt(np.mean(truth[c] ** 2)) > 1e-5:
                v = compare(truth[c], parts[c], sr)
                r[c] = [snr(truth[c], parts[c]), v["loudness"] + v["missing"] + v["extra"]]
        b24 = build(parts, stats, raw, sr)
        r["いま"] = measure(x, render_midi(b24.hits, b24.kit, duration=dur)[: x.size], sr)
        hs, kit, _ = fit(x, sr, b24, steps=(), stay=KEEP)
        r["①"] = measure(x, render_midi(hs, kit, duration=dur)[: x.size], sr)
        k = ordered(build(parts, stats, raw, sr, kit_size=48).kit)
        R = fit_spread(x, sr, k, items_of(b24.hits, k), stay=KEEP)
        r["①②③"] = measure(x, render_midi(R.result()[0], R.expanded(), duration=dur)[: x.size], sr)
        rows[label] = r
    return name, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--sec", type=float, default=20.0)
    ap.add_argument("--iterations", type=int, default=20)
    ap.add_argument("--same", action="store_true")
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    D = [str(d) for _, d in list_song_dirs(("stemgmd",))]
    n = len(D)
    pairs = [(d, None if a.same else D[(i + n // 2 - 1) % n], a.seconds, a.sec, a.iterations) for i, d in enumerate(D)][: a.limit]
    res = pmap(one, pairs, workers=a.workers)
    (WORK / "results" / f"exp31{'_same' if a.same else ''}_{a.sec:g}_{a.iterations}.json").write_text(json.dumps(res, ensure_ascii=False, default=float), encoding="utf-8")
    labels = list(res[0][1])
    print(f"{len(res)} 本（{'音の変わらない曲' if a.same else f'キットの違う 2 曲を {a.seconds:g} 秒ずつつないだもの'}、区切り {a.sec:g} 秒、更新 {a.iterations} 回）")
    print("\n| 分けた音と、本当のパートの差 | " + " | ".join(CLASSES) + " |\n" + "|---" * (len(CLASSES) + 1) + "|")
    for lb in labels:
        cells = []
        for c in CLASSES:
            v = np.array([[r[lb][c], r[labels[0]][c]] for _, r in res if c in r[lb]])
            cells.append(f"{v[:, 0, 0].mean():.1f} dB／耳 {v[:, 0, 1].mean():.3f}（{int((v[:, 0, 1] < v[:, 1, 1] - 1e-9).sum())}/{len(v)}）" if len(v) else "-")
        print(f"| {lb} | " + " | ".join(cells) + " |")
    print("\n| MIDI だけで鳴らした音と、元の差（耳／STFT） | いま | ① | ①②③ |\n|---|---|---|---|")
    for lb in labels:
        cells = []
        for f in ("いま", "①", "①②③"):
            e, s = (np.array([r[lb][f][k] for _, r in res]) for k in ("ear", "stft"))
            e0 = np.array([r[labels[0]][f]["ear"] for _, r in res])
            cells.append(f"{e.mean():.3f}／{s.mean():.3f}（{int((e < e0 - 1e-9).sum())}/{len(res)}）")
        print(f"| {lb} | " + " | ".join(cells) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
