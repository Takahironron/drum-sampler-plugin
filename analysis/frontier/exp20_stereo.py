#!/usr/bin/env python3
"""実験 20: ステレオ。いまの再現は、どれだけ損をしていて、どこまで直せるか。

いまの解析は、ステムを左右の平均（モノラル）にしてから始まり、キットの音もモノラルで、真ん中から鳴る。物差しも聞き比べの WAV もモノラルなので、
この違いは、どこにも数字で出てこない。ところが、プラグインの「元のステム」はステレオのまま鳴る。

測り方: 左の音の後ろに右の音をつないで 1 本にし、いままでと同じ物差しで測る（音量は、左右に共通の 1 つの倍率でそろえる）。
材料は、本物の曲のドラムのトラック（ステレオ。評価にだけ使う）。採譜（v6）とパート分けは製品と同じで、左右の平均から計算する。

比べるもの:
- 元をモノラルに: 元の左右の平均を、両方から鳴らす。モノラルのキットを真ん中から鳴らす形の、いちばん良い場合
- 真ん中: モノラルのキットを真ん中から鳴らす（いまの製品）
- 定位: ミキサーの定位と音量だけを、鳴らした音が元に近づくように合わせる（種類ごと。いまの `mix.json` に、そのまま書ける）
- ステレオの音: 同じマスクを左右の音に掛けて、キットの同じ席の音を、左右の 2 本で切り出す
それぞれ、いまの強さ、強さの直し（実験 5）の後、ノートを General MIDI の数まで分けた形で。

    python frontier/exp20_stereo.py --limit 25
    python frontier/exp20_stereo.py --limit 16 --src sisec/IRM1 --quick --out exp20_irm   # 理想のマスクで分離したドラム（にじみがある）
    python frontier/exp20_stereo.py --limit 25 --table --out exp20_table                 # 強さの段ごとの表（実験 22）と重ねる
    python frontier/exp20_stereo.py --limit 25 --table --size 48 --out exp20_table48     # 「強さと表」の形だけを、種類ごとに 48 音で
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, pmap  # noqa: E402
from frontier.compare_renders import measure  # noqa: E402
from frontier.earrender import base_class  # noqa: E402
from frontier.exp1_bakeoff import ROOT, read  # noqa: E402
from frontier.final import fit, ordered  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.notes import GM_NOTES, render_notes  # noqa: E402
from frontier.spread import fit_spread, improve_sounds, items_of  # noqa: E402
from frontier.stereo import fit_gains, joined, note_sounds, pan_and_gain, split, stereo_kits  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.labels import COARSE_CLASSES  # noqa: E402


def one(job):
    path, quick, table, size = job
    t0 = time.time()
    X, sr = read(Path(path))
    X = X[:, :2]
    m, dur = X.mean(axis=1), len(X) / sr
    raw = transcribe_onnx(m, sr, os.environ["FRONTIER_MODEL"])
    parts, stats, sides = split(X, sr, raw)
    b = build(parts, stats, raw, sr)
    x2 = joined(X, sr)
    rows, pans = {}, {}

    def put(name, left, right):
        rows[name] = measure(x2, joined(np.stack([left, right], axis=1), sr), sr)

    put("元をモノラルに", m, m)
    if table:
        hs, kit, _ = fit(m, sr, b, steps=()) if not size else (None, None, None)
        k0 = ordered(build(parts, stats, raw, sr, kit_size=size).kit if size else b.kit)
        R = fit_spread(m, sr, k0, items_of(b.hits, k0))
        for form in (("強さと表",) if size else ("今の強さ", "強さの直し", "強さと表", "強さと表と音")):
            if form == "強さと表と音":
                improve_sounds(R, b.segments, polish=False)  # 別の打の音との入れ替えまで（磨きは、左右に掛ける形を作っていない）
            if form in ("今の強さ", "強さの直し"):
                h, k = (b.hits, b.kit) if form == "今の強さ" else (hs, kit)
                mono, pair = k, stereo_kits(k, sides, b.hits, sr)
            else:
                h, mono, pair = R.result()[0], R.expanded(), [R.expanded(k) for k in stereo_kits(R.kit, sides, b.hits, sr)]
            y = render_notes(h, mono, dur)
            put(f"{form}・真ん中", y, y)
            z = [render_notes(h, k, dur) for k in pair]
            put(f"{form}・ステレオの音", *z)
            pans[form] = float(np.max(np.abs(0.5 * (z[0] + z[1]) - y)))  # 左右の平均が、モノラルの形と同じか
        return Path(path).stem, rows, pans, 0.0, time.time() - t0
    forms = {"今の強さ": (b.hits, b.kit)}
    st: dict = {}
    fit(m, sr, b, steps=(), stages=st)
    forms["強さの直し"] = st["強さ"][:2]
    if not quick:
        st = {}
        fit(m, sr, b, steps=("奏法",), stages=st, notes=GM_NOTES)
        forms["ノートを GM の数まで"] = st["奏法"][:2]
    for form, (hs, kit) in forms.items():
        s = note_sounds(hs, kit, dur)
        y = sum(s.values())
        put(f"{form}・真ん中", y, y)
        g = fit_gains(X, s, sr)
        put(f"{form}・種類ごとの定位", *(sum(g[base_class(n)][k] * v for n, v in s.items()) for k in range(2)))
        pans[form] = {c: pan_and_gain(*v) for c, v in g.items()}
        if any("~" in n for n in kit.parts):
            g = fit_gains(X, s, sr, group=lambda n: n)
            put(f"{form}・ノートごとの定位", *(sum(g[n][k] * v for n, v in s.items()) for k in range(2)))
        put(f"{form}・ステレオの音", *(render_notes(hs, k, dur) for k in stereo_kits(kit, sides, b.hits, sr)))
    side = 0.5 * (X[:, 0] - X[:, 1])
    return Path(path).stem, rows, pans, float(10 * np.log10(np.sum(side**2) / (np.sum(m**2) + 1e-12) + 1e-12)), time.time() - t0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=25)
    ap.add_argument("--src", default="ref", help="Bake-off のデータの中のフォルダ")
    ap.add_argument("--quick", action="store_true", help="ノートを増やす形は測らない")
    ap.add_argument("--table", action="store_true", help="強さの段ごとの表と重ねる（定位は測らない）")
    ap.add_argument("--size", type=int, default=0, help="種類ごとの音の数を替えて、「強さと表」の形だけを測る")
    ap.add_argument("--out", default="exp20_stereo")
    a = ap.parse_args()
    F = sorted(str(p) for p in (ROOT / a.src).glob("*.wav"))
    F = F[:: max(len(F) // a.limit, 1)][: a.limit]
    res = pmap(one, [(f, a.quick, a.table, a.size) for f in F])
    (WORK / "results" / f"{a.out}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"{len(res)} 曲。左右の差の大きさ（中央に対して）: 中央値 {np.median([r[3] for r in res]):.1f} dB。1 曲 {np.mean([r[4] for r in res]):.0f} 秒\n")
    v = lambda k, q: np.array([r[1][k][q] for r in res])  # noqa: E731
    now = "強さと表・真ん中" if a.size else "今の強さ・真ん中"
    print(f"| | 耳（左右） | 聞こえ | 抜け | 余分 | STFT（左右） | 「{now}」より良い曲（耳／STFT） |\n|---|---|---|---|---|---|---|")
    for k in res[0][1]:
        print(f"| {k} | " + " | ".join(f"{v(k, q).mean():.3f}" for q in ("ear", "loudness", "missing", "extra", "stft"))
              + f" | {(v(k, 'ear') < v(now, 'ear')).sum()}／{(v(k, 'stft') < v(now, 'stft')).sum()} |")
    if a.table:
        print("\n左右の音の平均と、モノラルの形との差の最大:", max(max(r[2].values()) for r in res))
        raise SystemExit
    print("\n種類ごとの定位（強さの直しの後。−1 ＝ 左、1 ＝ 右）と音量:")
    for c in COARSE_CLASSES:
        p = np.array([r[2]["強さの直し"][c] for r in res if c in r[2]["強さの直し"]])
        if len(p):
            print(f"  {c:7s} {len(p)} 曲  定位の大きさ 中央 {np.median(abs(p[:, 0])):.2f}、9 割 {np.percentile(abs(p[:, 0]), 90):.2f}  音量 中央 {np.median(p[:, 1]):+.1f} dB（{np.percentile(p[:, 1], 10):+.1f}〜{np.percentile(p[:, 1], 90):+.1f}）")
