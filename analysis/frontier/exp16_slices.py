#!/usr/bin/env python3
"""実験 16: 「どの音を鳴らすか」を MIDI で選べるようにすると、どこまで近づくか（形式の比べ）。

いまの約束は、1 つの種類に 1 つのノートで、鳴る音は強さで決まる。ここでは、同じ 24 音のまま、ノートの分け方だけを変える:
- 1 ノート（いま）: 強さ → ピークが一番近い音
- 奏法: 音色で 2〜4 のノートに分け（数は、音のまとまりで自動）、ノートの中は、いまと同じ
- 奏法（GM の数まで）: General MIDI の打楽器の表にあるノートの数（キック 2、スネア 3、ハイハット 3、タム 6、シンバル 7）まで、必ず分ける
- 奏法（8 つ）: どの種類も 8 つに分ける
- 1 音 1 ノート（スライス形式）: ノート ＝ 音、強さ ＝ 大きさ。強さの範囲は種類で共通
どれも、強さ（とノート）を 1 打ずつ選び直し、その後に音を磨く。
`real` は、本物の曲を分離したドラム（実験 11 と同じ）。正解のある材料（stemgmd など）では、直した強さ（dB）と、正解の MIDI の強さの順位相関も出す
（どの音を鳴らすかを、強さで無理に選んでいないか）。

    python frontier/exp16_slices.py --sets real --limit 25
    python frontier/exp16_slices.py --sets egmdci,egmd
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.earrender import EarRenderer, Item, base_class  # noqa: E402
from frontier.exp1_bakeoff import files, read  # noqa: E402
from frontier.exp6_refit import agreement, pairs, refit_levels  # noqa: E402
from frontier.exp11_real import METHOD  # noqa: E402
from frontier.exp12_final import MEASURES, ear  # noqa: E402
from frontier.final import adopt, fit, polished  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.notes import GM_NOTES as GM, render_notes  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import Kit, Layer, level_for_velocity, render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit  # noqa: E402


EIGHT = dict.fromkeys(GM, 8)


def slices(kit: Kit) -> Kit:
    """音 1 つに 1 つのノートを割り当てたキット（ノートの名前は、音量の順に "kick~0"、"kick~1"、…）。"""
    parts, norm, ranges = {}, {}, {}
    for c in kit.parts:
        for j, (a, p, f) in enumerate(sorted(kit.all_samples(c), key=lambda t: t[1])):
            n = f"{c}~{j}"
            parts[n] = [Layer(0, 127, [a], [0.0], [p], [f or []], [None])]
            norm[n], ranges[n] = kit.feat_norm.get(c), kit.level_range[c]
    return Kit(kit.sr, parts, norm, ranges)


def fit_slices(x, sr, b, stages: dict) -> None:
    t0 = time.time()
    kit = slices(b.kit)
    R = EarRenderer(x, kit, sr, onset=1.0, common=True)
    pk = {c: np.array([layers[0].peaks_db[0] for n, layers in kit.parts.items() if n.split("~")[0] == c]) for c in b.kit.parts}
    items = []
    for h in b.hits:
        if h.cls in b.kit.level_range:
            lv = level_for_velocity(h.velocity, b.kit.level_range[h.cls])
            items.append(Item(f"{h.cls}~{int(np.argmin(np.abs(pk[h.cls] - lv)))}", h.time, lv))
    R.load(items)
    for w in (0.0, 1.0):
        R.onset = w
        refit_levels(R, notes=True)
    stages["強さ"] = (*R.result(), time.time() - t0)
    for _ in range(2):
        kit, _ = adopt(R, kit, polished(R, kit))
        refit_levels(R, passes=1, notes=True)
    R.kit = kit
    stages["磨く"] = (*R.result(), time.time() - t0)


def against(truth, hs, kit) -> dict:
    """種類ごとの、当たった打の [正解の強さ, 直した強さ（dB）]。"""
    out = {}
    for c in COARSE_CLASSES:
        ref, est = [h for h in truth if h.cls == c], [h for h in hs if base_class(h.cls) == c]
        lv = [level_for_velocity(h.velocity, kit.level_range[h.cls]) for h in est]
        idx = pairs(ref, [Hit(h.time, h.cls, i) for i, h in enumerate(est)])  # 強さの欄に番号を入れて、組を受け取る
        out[c] = [[v, float(lv[i])] for v, i in idx]
    return out


def one(arg):
    corpus, path = arg
    truth = None
    if corpus == "real":
        X, sr = read(Path(path))
        x, name = X.mean(axis=1), Path(path).parent.name
    else:
        s = load_song(corpus, Path(path))
        x, sr, name, truth = s.x, s.sr, s.id, s.truth
    dur = x.size / sr
    a = analyze(x, sr, hits=transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"]))
    b = build(a.parts, a.sep_stats, a.hits, sr)
    rows = {"今": {**ear(x, render_midi(b.hits, b.kit, duration=dur), sr), "秒": 0.0, "ノート": len(b.kit.parts)}}
    if truth is not None:
        rows["今"]["強さ"] = against(truth, b.hits, b.kit)
    for form, steps, notes in (("1 ノート", ("磨く",), None), ("奏法", ("奏法", "磨く"), None), ("奏法（GM の数まで）", ("奏法", "磨く"), GM),
                               ("奏法（8 つ）", ("奏法",), EIGHT), ("1 音 1 ノート", None, None)):
        st: dict = {}
        if steps is None:
            fit_slices(x, sr, b, st)
        else:
            fit(x, sr, b, steps=steps, stages=st, notes=notes)
        for k, (hs, kit, sec) in st.items():
            key = f"{form}→{'強さ' if k == '奏法' else k}"
            rows[key] = {**ear(x, render_notes(hs, kit, dur), sr), "秒": sec, "ノート": len(kit.parts)}
            if truth is not None:
                rows[key]["強さ"] = against(truth, hs, kit)
    return name, rows, corpus


def safe(arg):
    """1 曲の失敗で、ほかの曲の結果まで失わないように。"""
    try:
        return one(arg)
    except Exception:
        print(f"失敗: {arg}\n{traceback.format_exc()}", flush=True)
        return None


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="real")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="exp16_slices")
    a = ap.parse_args()
    jobs = []
    for c in a.sets.split(","):
        F = [str(p) for (t, m), p in sorted(files().items()) if m == METHOD] if c == "real" else [str(d) for _, d in list_song_dirs((c,))]
        jobs += [(c, f) for f in (F[:: max(len(F) // a.limit, 1)][: a.limit] if a.limit else F)]
    res = [r for r in pmap(safe, jobs) if r is not None]
    (WORK / "results" / f"{a.out}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    for c in dict.fromkeys(r[2] for r in res):
        rs = [r for r in res if r[2] == c]
        v = lambda k, m, rs=rs: np.array([r[1][k][m] for r in rs])  # noqa: E731
        print(f"== {c}（{len(rs)} 曲）")
        for k in rs[0][1]:
            print(f"{k:18s} " + " ".join(f"{m} {v(k, m).mean():.4f}" for m in MEASURES)
                  + f" | 今 より良い曲 耳 {(v(k, '耳') < v('今', '耳')).sum()}・stft {(v(k, 'stft') < v('今', 'stft')).sum()} | ノートの数 {v(k, 'ノート').mean():.0f} | {v(k, '秒').mean():.0f} 秒"
                  + (" | 強さの順位相関 " + agreement([r[1] for r in rs], k) if c != "real" else ""))
