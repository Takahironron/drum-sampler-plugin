#!/usr/bin/env python3
"""実験 23: 勧める形（強さ ＋ 段の表 ＋ 48 音）は、楽器を 1 つだけ鳴らしても、本物に近いか（StemGMD の 12 曲。種類ごとの単独の録音がある）。

直しは、混ざった音しか見ずに音を選ぶ。採譜が取りこぼした打（キックと同時のハイハットなど）を、「ハイハットの混じったキック」の音で埋めていたら、混ざった音の上では
良く聞こえても、キックだけを鳴らしたとき（ミキサーで上げる、個別出力に出す）に、ほかの楽器の音が付いてくる。そうなっていないかを、直しに使っていない、種類ごとの
単独の録音と比べて確かめる（2026-12-25 の結果: なっていなかった。`docs/research/フロンティア研究/実験/5_鳴らした音で直す.md` の 5）:

- 種類ごと: 打ごとの大きさの誤差、その種類だけの聞こえの距離、そのうち「多い分」（元の単独の録音には無い音）と、余分な立ち上がり
- キックの打を、「同じ位置に、採譜が取りこぼしたほかの種類の打がある／無い」に分けて、2 kHz より上が、本物のキックより何 dB 大きいか

    python frontier/exp23_solo.py                 # 曲のはじめの 30 秒。4 プロセスで 4 分ほど
    python frontier/exp23_solo.py --seconds 60 --part 0/2
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp12_final import ear  # noqa: E402
from frontier.exp6_truth import hit_db, spread  # noqa: E402
from frontier.final import fit, ordered  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.notes import render_notes  # noqa: E402
from frontier.percept import compare, excitation, reference_gain, robust_gain  # noqa: E402
from frontier.spread import fit_spread, items_of  # noqa: E402

import numpy as np  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402

FORMS = ("いま", "強さ", "強さ＋表", "強さ＋表＋48 音")
CLASSES = ("kick", "snare", "hihat")
HIGH_HZ = 2000.0


def solo(s, hits, kit, raw) -> dict:
    y = {c: render_notes([h for h in hits if h.cls == c], kit, s.duration) for c in kit.parts}
    mix = sum(y.values(), np.zeros(int(s.duration * s.sr)))
    ref = reference_gain(s.x, s.sr)
    g = float(np.sqrt(robust_gain(excitation(s.x, s.sr) * ref, excitation(mix, s.sr) * ref)))
    high, out = butter(4, HIGH_HZ, "high", fs=s.sr, output="sos"), {}
    for c in CLASSES:
        if c not in y or c not in s.parts:
            continue
        n = min(s.parts[c].size, y[c].size)
        true, got = s.parts[c][:n], g * y[c][:n]
        mine = np.array([h.time for h in hits if h.cls == c])
        ok = np.array([h.time for h in s.truth if h.cls == c and mine.size and np.min(np.abs(mine - h.time)) < 0.05])
        if ok.size < 8:
            continue
        r = compare(true, got, s.sr, gain="none")
        out[c] = {"大きさ": spread(hit_db(got, ok, s.sr) - hit_db(true, ok, s.sr)), "距離": r["loudness"], "多い分": r["more"], "余分": r["extra"]}
        if c == "kick":  # 同じ位置に、採譜が取りこぼしたほかの種類の打があるか
            lost = np.array([h.time for h in s.truth if h.cls != c and not any(e.cls == h.cls and abs(e.time - h.time) <= 0.05 for e in raw)])
            near = np.array([lost.size > 0 and np.min(np.abs(lost - t)) < 0.03 for t in ok])
            d = hit_db(sosfiltfilt(high, got), ok, s.sr) - hit_db(sosfiltfilt(high, true), ok, s.sr)
            out[c]["高い帯域"] = {"取りこぼしあり": d[near].tolist(), "なし": d[~near].tolist()}
    return out


def one(arg):
    d, seconds = arg
    s = load_song("stemgmd", Path(d), seconds)
    x, sr = s.x, s.sr
    raw = transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"])
    a, rows = analyze(x, sr, hits=raw), {}

    def put(name, hits, kit):
        rows[name] = {**ear(x, render_notes(hits, kit, s.duration), sr), "単独": solo(s, hits, kit, raw)}

    for size in (24, 48):
        b = build(a.parts, a.sep_stats, a.hits, sr, kit_size=size)
        kit = ordered(b.kit)
        if size == 24:
            put("いま", b.hits, b.kit)
            put("強さ", *fit(x, sr, b, steps=())[:2])
        R = fit_spread(x, sr, kit, items_of(b.hits, kit))
        put("強さ＋表" + ("＋48 音" if size == 48 else ""), R.result()[0], R.expanded())
    return s.id, rows


def report(res) -> None:
    print(f"{'':16s}" + "混ざった音: 耳  STFT  " + "".join(f"｜{c:>8s}（曲）大きさ dB  距離  多い分  余分  " for c in CLASSES))
    for f in FORMS:
        line = f"{f:16s}{np.mean([r[f]['耳'] for _, r in res]):14.3f} {np.mean([r[f]['stft'] for _, r in res]):6.3f}  "
        for c in CLASSES:
            q = [(r[f]["単独"][c], r["いま"]["単独"][c]) for _, r in res if c in r[f]["単独"] and c in r["いま"]["単独"]]
            win = {k: sum(a[k] < b[k] - 1e-9 for a, b in q) for k in ("距離", "多い分", "余分")}
            line += f"｜（{len(q)}）{np.mean([a['大きさ'] for a, _ in q]):.2f}  " + "  ".join(f"{np.mean([a[k] for a, _ in q]):.3f}" + ("" if f == "いま" else f"[{win[k]}]") for k in ("距離", "多い分", "余分")) + "  "
        print(line)
    print(f"\nキックだけを鳴らした音の、{HIGH_HZ / 1000:g} kHz より上（本物のキックとの差。dB。真ん中の値と、上から 1 割の値、6 dB を超えて大きい打の割合）")
    for f in FORMS:
        for k in ("取りこぼしあり", "なし"):
            v = np.concatenate([r[f]["単独"]["kick"]["高い帯域"][k] for _, r in res if "kick" in r[f]["単独"]] or [np.zeros(0)])
            if v.size:
                print(f"{f:16s} 同じ位置に、取りこぼしたほかの打が{'ある' if k != 'なし' else '無い'} {v.size:4d} 打: {np.median(v):+.1f} dB、{np.percentile(v, 90):+.1f} dB、{np.mean(v > 6):.0%}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--part", default="0/1", help="曲を分けて同時に走らせるとき（例 0/2 と 1/2）")
    p.add_argument("--read", action="store_true", help="書いてある結果を読んで、表だけを出す")
    a = p.parse_args()
    k, n = map(int, a.part.split("/"))
    out = WORK / "results"
    out.mkdir(parents=True, exist_ok=True)
    if a.read:
        res = [r for f in sorted(out.glob("exp23_*.json")) for r in json.loads(f.read_text(encoding="utf-8"))]
    else:
        res = pmap(one, [(str(d), a.seconds) for _, d in list_song_dirs(("stemgmd",))][k::n])
        (out / f"exp23_{k}of{n}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
