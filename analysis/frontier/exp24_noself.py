#!/usr/bin/env python3
"""実験 24: 「その打そのものの音」を使わせないで、直しの効きを測る（長い曲の代わり）。

30 秒の区間から 48 音のキットを作ると、打の多くを、その打自身から切り出した音で鳴らせる。4 分の曲では 1 割ほどになる。ここでは、どの形でも、打を、その打から
切り出した音では鳴らさない（大きさの近い、ほかの打の音で鳴らす）。曲の全体で使うときに近い、厳しい側の値になる。

もう 1 つ見るのは、採譜が取りこぼした打（正解のある標本で）。取りこぼした打は、1 つ前の打から切り出した音の終わりの方に入っている。その音が、もとの打の所で鳴れば、
取りこぼしは聞こえない（2026-12-25 の聞き比べで、直した形が「打が抜けていない」と聞こえた理由）。自分の音を使えなければ、どうなるか。

    python frontier/exp24_noself.py --sets real --limit 16     # 本物の曲（正解なし）
    python frontier/exp24_noself.py --sets samples             # StemGMD 12 曲 ＋ E-GMD 14 本（はじめの 30 秒）
    （--stay 0.001 で、強さを動かしにくくした形。製品に入れるなら、こちら）
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.earrender import base_class  # noqa: E402
from frontier.exp1_bakeoff import files, read  # noqa: E402
from frontier.exp6_refit import STAY  # noqa: E402
from frontier.exp11_real import METHOD  # noqa: E402
from frontier.exp12_final import ear  # noqa: E402
from frontier.final import ordered  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.percept import EarConfig, band_centers, excitation, frame_sec, reference_gain, robust_gain, specific_loudness, temporal_window  # noqa: E402
from frontier.spread import Spread, items_of  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import CHOKE_CLASSES, CHOKE_FADE_SEC, MAX_BOOST_DB, SAMPLE_LEAD_SEC  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402

FORMS = ("いま", "強さ", "強さ＋表", "48 音のまま", "48 音＋強さ", "48 音＋強さ＋表")


class NoSelf(Spread):
    """打を、その打から切り出した音では鳴らさない `Spread`（`allow` を True にすると、ふつうの `Spread`）。"""

    def __init__(self, x, kit, sr, allow: bool = False, **kw):
        self.own: dict[tuple[str, float], int] = {}
        super().__init__(x, kit, sr, **kw)
        for c in self.pools if not allow else ():
            at = sorted(((p, t) for la in kit.parts[c] for p, t in zip(la.peaks_db, la.source_times)), key=lambda q: q[0])
            self.own.update({(c, round(t, 6)): j for j, (_, t) in enumerate(at)})

    def seat(self, it):
        j, level = super().seat(it)
        if it.info.get("j") is not None or self.own.get((it.cls, round(it.time, 6))) != j or self.pools[it.cls].size < 2:
            return j, level
        d = np.abs(self.levels[it.cls] - level)
        d[self.table[it.cls] == j] = np.inf  # 自分の音の段は飛ばして、一番近い段の音
        if np.isfinite(d.min()):
            return int(self.table[it.cls][int(np.argmin(d))]), level
        d = np.abs(self.pools[it.cls] - level)
        d[j] = np.inf
        return int(np.argmin(d)), level

    def costs(self, it, options):
        v, own = super().costs(it, options), self.own.get((it.cls, round(it.time, 6)))
        if v is not None and own is not None:
            v[[k for k, (j, _) in enumerate(options) if j == own]] = 1e3
        return v


def render_items(R: Spread, duration: float) -> np.ndarray:
    """`notes.render_notes` と同じ鳴らし方で、打ごとに `R.seat` の選ぶ音を鳴らす。"""
    sr, n = R.sr, int(duration * R.sr)
    out, lead, fade = np.zeros(n), int(round(SAMPLE_LEAD_SEC * sr)), max(int(CHOKE_FADE_SEC * sr), 1)
    ramp = 1.0 - np.arange(fade) / fade
    pools = {c: sorted(((s, p) for s, p, _ in R.kit.all_samples(c)), key=lambda t: t[1]) for c in R.kit.parts}
    for lst in R.items.values():
        pos = [int(round(i.time * sr)) for i in lst]
        for k, it in enumerate(lst):
            j, level = R.seat(it)
            s, pk = pools[it.cls][j]
            seg = s * 10 ** (min(level - pk, MAX_BOOST_DB) / 20)
            if base_class(it.cls) in CHOKE_CLASSES and k + 1 < len(lst):
                stop = pos[k + 1] - pos[k] + lead
                if stop < seg.size:
                    m = min(fade, seg.size - stop)
                    seg[stop : stop + m] *= ramp[:m]
                    seg = seg[: stop + m]
            a = pos[k] - lead
            skip, a = max(-a, 0), max(a, 0)
            m = min(seg.size - skip, n - a)
            if m > 0:
                out[a : a + m] += seg[skip : skip + m]
    return out


def missed(s, raw) -> list:
    """採譜が取りこぼした正解の打（同じ種類の打が 50 ms 以内に無い）。"""
    return [h for h in s.truth if h.time < s.duration - 0.15 and not any(g.cls == h.cls and abs(g.time - h.time) <= 0.05 for g in raw)]


def restored(x, renders: dict, hits, sr) -> list[dict]:
    """取りこぼした打の位置で、その打の帯域の大きさ（元に対する比）。元でほとんど聞こえない打は数えない（`why_all` と同じ見方）。"""
    cfg, ref = EarConfig(), reference_gain(x, sr)
    dt, f, X = frame_sec(cfg, sr), band_centers(cfg, sr), excitation(x, sr) * ref

    def loud(y):
        e = excitation(y, sr) * ref
        return specific_loudness(temporal_window(e * robust_gain(X, e), cfg), sr, cfg)

    N = {"元": specific_loudness(temporal_window(X, cfg), sr, cfg)} | {k: loud(y) for k, y in renders.items()}
    out = []
    for h in hits:
        i, m = int(h.time / dt), f >= 2000 if h.cls in ("hihat", "cymbal", "snare") else f < 200
        L = {k: float(v[m][:, max(i - 1, 0) : i + 14].mean(axis=1).sum()) for k, v in N.items()}
        if L["元"] > 2.0:
            out.append({"cls": h.cls, "time": h.time} | {k: L[k] / L["元"] for k in renders})
    return out


def one(arg):
    corpus, path, allow, seconds, stay = arg
    if corpus == "real":
        X, sr = read(Path(path))
        x, name, s = X.mean(axis=1), Path(path).parent.name, None
    else:
        s = load_song(corpus, Path(path), seconds)
        x, sr, name = s.x, s.sr, s.id
    dur = x.size / sr
    raw = transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"])
    a, Y, used = analyze(x, sr, hits=raw), {}, {}
    for size, names in ((24, FORMS[:3]), (48, FORMS[3:])):
        b = build(a.parts, a.sep_stats, a.hits, sr, kit_size=size)
        kit = ordered(b.kit)
        R = NoSelf(x, kit, sr, allow=allow, onset=1.0)
        R.load(items_of(b.hits, kit))
        Y[names[0]] = render_items(R, dur)
        for w in (0.0, 1.0):  # `fit_spread` と同じ順
            R.onset = w
            for _ in range(2):
                if R.sweep(stay) < 0.02 * max(len(R.every()), 1):
                    break
        Y[names[1]] = render_items(R, dur)
        for _ in range(2):
            n = sum(R.fit_table(c) for c in R.pools)
            R.sweep(stay)
            if n == 0:
                break
        Y[names[2]] = render_items(R, dur)
        own = NoSelf(x, kit, sr, onset=1.0).own if allow else R.own
        used[names[2]] = float(np.mean([own.get((i.cls, round(i.time, 6))) == R.seat(i)[0] for i in R.every()]))
    rows = {k: ear(x, y, sr) for k, y in Y.items()}
    return corpus, name, rows, restored(x, Y, missed(s, raw), sr) if s else [], used


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="real")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--allow", action="store_true", help="自分の音も使わせる（比べる相手。いままでの実験と同じ条件）")
    ap.add_argument("--stay", type=float, default=STAY, help="強さが、測った大きさから離れる罰（製品に入れるなら 0.001。実験 26）")
    a = ap.parse_args()
    jobs = []
    for c in ("stemgmd", "egmdci") if a.sets == "samples" else (a.sets,):
        F = [str(p) for (_, m), p in sorted(files().items()) if m == METHOD] if c == "real" else [str(d) for _, d in list_song_dirs((c,))]
        jobs += [(c, f, a.allow, a.seconds, a.stay) for f in (F[:: max(len(F) // a.limit, 1)][: a.limit] if a.limit else F)]
    res = pmap(one, jobs)
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    (WORK / "results" / f"exp24_{a.sets}{'_allow' if a.allow else ''}{a.limit or ''}{'' if a.stay == STAY else f'_stay{a.stay:g}'}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"== {a.sets}（{len(res)} 曲）、自分の音は{'使える' if a.allow else '使えない'}。自分の音で鳴った打 " + "、".join(f"{k} {np.mean([r[4][k] for r in res]):.0%}" for k in res[0][4]))
    base = np.array([[r[2]["いま"][m] for m in ("耳", "stft")] for r in res])
    for k in FORMS:
        v = np.array([[r[2][k][m] for m in ("耳", "stft")] for r in res])
        print(f"{k:14s} 耳 {v[:, 0].mean():.3f}（{v[:, 0].mean() / base[:, 0].mean() - 1:+.0%}）、STFT {v[:, 1].mean():.3f}（{v[:, 1].mean() / base[:, 1].mean() - 1:+.0%}）、いまより良い曲 {(v[:, 0] < base[:, 0]).sum()}・{(v[:, 1] < base[:, 1]).sum()}、"
              f"抜け {np.mean([r[2][k]['抜け'] for r in res]):.3f}、余分 {np.mean([r[2][k]['余分'] for r in res]):.3f}")
    lost = [h for r in res for h in r[3]]
    if lost:
        print(f"採譜が取りこぼした打（元で聞こえるもの）{len(lost)} 打の、その打の帯域の大きさ（元に対する比。真ん中の値と、85% 以上戻った打の割合）")
        for k in FORMS:
            q = np.array([h[k] for h in lost])
            print(f"{k:14s} {np.median(q):.0%}、{np.mean(q >= 0.85):.0%}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
