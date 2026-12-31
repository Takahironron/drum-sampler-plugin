#!/usr/bin/env python3
"""実験 28: 曲の途中でスネアの響きが変わるとき、合う響きの音が当たるか（CD 曲の感想「スネアの伸びが少ない」への手がかり）。

本作業の 2026-12-31 の調べ（スネアの伸びとキレ）と同じ形: 曲の後半のスネアにだけ、長い残響（RT60 1.2 秒）を足す。キットの音は曲の全体から選び、打には強さだけで
当てるので、残響のある打に、残響の無い所から切り出した音が当たる。その割合と、打の後ろ（+150〜+400 ms）の足りなさを、4 つの形で比べる。

    FRONTIER_MODEL=…/crnn_egmd_v7.onnx python frontier/exp28_tail.py            # StemGMD の 12 曲。どの打も自分の音を使えない（長い曲に近い）
    FRONTIER_MODEL=…/crnn_egmd_v7.onnx python frontier/exp28_tail.py --own      # 自分の音も使える
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp6_refit import KEEP  # noqa: E402
from frontier.exp12_final import ear  # noqa: E402
from frontier.exp24_noself import NoSelf, render_items  # noqa: E402
from frontier.exp27_v7 import FORMS, by_timbre  # noqa: E402
from frontier.final import ordered  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.spread import items_of  # noqa: E402

import numpy as np  # noqa: E402
from scipy.signal import butter, fftconvolve, sosfilt  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402

RT60, WET = 1.2, 0.3  # 残響の長さ（秒）と、足す残響の大きさ（元のスネアの実効値に対する割合）
TAIL = (0.150, 0.400)  # 打の後ろの窓（秒）


def late_reverb(snare: np.ndarray, sr: int, at: float) -> np.ndarray:
    """`at` 秒より後のスネアにだけ掛ける残響（減っていく雑音）。"""
    dry = snare * (np.arange(snare.size) >= at * sr)
    t = np.arange(int(1.5 * RT60 * sr)) / sr
    wet = fftconvolve(dry, np.random.default_rng(0).standard_normal(t.size) * 10 ** (-3 * t / RT60))[: snare.size]
    return wet * WET * np.sqrt(np.sum(dry**2) / (np.sum(wet**2) + 1e-12))


def tails(x: np.ndarray, y: np.ndarray, times: list[float], sr: int) -> list[float]:
    """打の後ろの、200 Hz〜10 kHz の大きさの差（dB。負 ＝ 鳴らした音の方が小さい）。次のスネアの手前まで。50 ms も取れない打は飛ばす。"""
    sos = butter(4, (200.0, 10000.0), btype="bandpass", fs=sr, output="sos")
    u, v = (np.concatenate([[0.0], np.cumsum(sosfilt(sos, s) ** 2)]) for s in (x, y))
    out = []
    for t, nxt in zip(times, [*times[1:], x.size / sr]):
        i, j = int((t + TAIL[0]) * sr), int(min(t + TAIL[1], nxt - 0.01) * sr)
        if min(j, x.size) - i >= 0.05 * sr:
            j = min(j, x.size)
            out.append(float(10 * np.log10((v[j] - v[i] + 1e-9) / (u[j] - u[i] + 1e-9))))
    return out


def one(arg):
    path, seconds, own = arg
    s = load_song("stemgmd", Path(path), seconds)
    sr, dur = s.sr, s.x.size / s.sr
    turn, rows = dur / 2, {}
    wet = late_reverb(s.parts["snare"], sr, turn)
    x, true = s.x + wet, s.parts["snare"] + wet
    a = analyze(x, sr, hits=transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"]))

    def put(form, R):
        at = sorted(((p, t) for la in R.kit.parts["snare"] for p, t in zip(la.peaks_db, la.source_times)), key=lambda q: q[0])
        late = sorted((i for i in R.items["snare"] if i.time >= turn), key=lambda i: i.time)
        early = [i for i in R.items["snare"] if i.time < turn]
        times = [i.time for i in late]
        y = render_items(R, dur)
        keep = R.items
        R.items = {"snare": keep["snare"]}
        alone = render_items(R, dur)
        R.items = keep
        rows[form] = {"耳": ear(x, y, sr)["耳"], "違う": [int(at[R.seat(i)[0]][1] < turn) for i in late], "逆": [int(at[R.seat(i)[0]][1] >= turn) for i in early],
                      "尾": tails(x, y, times, sr), "尾だけ": tails(true, alone, times, sr)}

    for size in (24, 48):
        b = build(a.parts, a.sep_stats, a.hits, sr, kit_size=size)
        kit = ordered(b.kit)
        R = NoSelf(x, kit, sr, allow=own, onset=1.0)
        if size == 24:
            for form, hits in (("いま", b.hits), ("音色 ±2 dB", by_timbre(b, a.parts, sr, not own))):
                R.load(items_of(hits, kit))
                put(form, R)
        R.load(items_of(b.hits, kit))
        for w in (0.0, 1.0):  # `fit_spread` と同じ順
            R.onset = w
            for _ in range(2):
                if R.sweep(KEEP) < 0.02 * max(len(R.every()), 1):
                    break
        if size == 24:
            put("①", R)
            continue
        for _ in range(2):
            n = sum(R.fit_table(c) for c in R.pools)
            R.sweep(KEEP)
            if n == 0:
                break
        put("①②③", R)
    return s.id, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--own", action="store_true")
    a = ap.parse_args()
    F = [str(d) for _, d in list_song_dirs(("stemgmd",))][: a.limit]
    res = pmap(one, [(f, a.seconds, a.own) for f in F])
    (WORK / "results" / f"exp28{'_own' if a.own else ''}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"{len(res)} 曲、後半のスネアにだけ残響。{'自分の音も使える' if a.own else '自分の音は使えない'}")
    for f in FORMS:
        far, back, tail, alone = ([v for _, r in res for v in r[f][k]] for k in ("違う", "逆", "尾", "尾だけ"))
        print(f"{f:10s} 耳 {np.mean([r[f]['耳'] for _, r in res]):.3f}、残響のある打に、無い音 {sum(far)}/{len(far)}（{np.mean(far):.0%}）、無い打に、ある音 {sum(back)}/{len(back)}（{np.mean(back):.0%}）、"
              f"尾: 全部の音で 中央 {np.median(tail):+.1f} dB・6 dB 超の不足 {np.mean(np.array(tail) < -6):.0%}、スネアだけで {np.median(alone):+.1f} dB・{np.mean(np.array(alone) < -6):.0%}（{len(tail)} 打）", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
