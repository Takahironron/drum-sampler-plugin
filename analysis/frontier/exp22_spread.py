#!/usr/bin/env python3
"""実験 22: ノートを増やさずに、「どの音を鳴らすか」の自由を増やす（強さの段ごとの表）。

いまの約束では、鳴る音は「目標の大きさに一番近い音」で、隣り合う何段かの強さが、同じ音を鳴らす。代わりに、127 段のそれぞれに、どの音を鳴らすかの表を
持たせ、曲の打に合わせて作る（`spread.py`）。ノートの番号も、MIDI の形も同じ。
- 強さ: いまのキットのまま、強さだけを選び直す（実験 5 の「強さ」）
- 表: 強さと、段の表を、交互に選び直す（表に置いてよいのは、もとの大きさから 3 dB 以内の音）
- 表→音→磨く: 表の上で、キットに入れる 24 音も選び直し、磨く（`improve_sounds`）
- GM の数、GM の数＋表: ノートを General MIDI の数まで増やした形と、その上での表
- 1 音 1 ノート: 実験 16 と同じ。どの音を鳴らすかを、完全に選べる（80 ノートほど）
どれも、書き出したキットと MIDI を `render_midi` で鳴らして測る。

    python frontier/exp22_spread.py --sets real --limit 16
    python frontier/exp22_spread.py --sets stemgmd,egmdci --quick
    python frontier/exp22_spread.py --halves --limit 16          # 片方の半分で作った表で、もう片方を鳴らす
    python frontier/exp22_spread.py --size 48 --limit 16         # 種類ごとの音の数を変える（強さだけと、表だけ。--halves とも重ねられる）
    python frontier/exp22_spread.py --count --limit 16           # いまのキットに、どの強さでも鳴らない音がいくつあるか
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.earrender import Item  # noqa: E402
from frontier.exp1_bakeoff import files, read  # noqa: E402
from frontier.exp11_real import METHOD  # noqa: E402
from frontier.exp12_final import MEASURES, ear  # noqa: E402
from frontier.exp16_slices import fit_slices  # noqa: E402
from frontier.final import fit, ordered  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.notes import GM_NOTES, render_notes  # noqa: E402
from frontier.spread import Spread, fit_spread, improve_sounds, items_of  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import Kit, level_for_velocity  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402


def one(arg):
    corpus, path, full, size = arg
    if corpus == "real":
        X, sr = read(Path(path))
        x, name = X.mean(axis=1), Path(path).parent.name
    else:
        s = load_song(corpus, Path(path))
        x, sr, name = s.x, s.sr, s.id
    dur = x.size / sr
    a = analyze(x, sr, hits=transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"]))
    b = build(a.parts, a.sep_stats, a.hits, sr, kit_size=size or 24)
    rows = {}

    def put(k, hits, kit, t0):
        sec = time.time() - t0
        rows[k] = {**ear(x, render_notes(hits, kit, dur), sr), "秒": sec, "ノート": len(kit.parts)}

    put("いま", b.hits, b.kit, time.time())
    if size:  # キットの音の数を変えたとき、強さだけと、段の表で、どこまで変わるか
        t = time.time()
        put("強さ", *fit(x, sr, b, steps=())[:2], t)
        kit, t = ordered(b.kit), time.time()
        R = fit_spread(x, sr, kit, items_of(b.hits, kit))
        put("表", R.result()[0], R.expanded(), t)
        return corpus, name, rows
    st0: dict = {}
    fit(x, sr, b, steps=("音", "継ぐ", "磨く"), stages=st0)  # いまの約束（一番近い大きさの音が鳴る）のまま
    for k, v in (("強さ", "強さ"), ("強さ→音→磨く", "磨く")):
        put(k, *st0[v][:2], time.time() - st0[v][2])
    kit = ordered(b.kit)
    t = time.time()
    R = fit_spread(x, sr, kit, items_of(b.hits, kit))
    put("表", R.result()[0], R.expanded(), t)
    improve_sounds(R, b.segments, polish=False)
    put("表→音", R.result()[0], R.expanded(), t)
    improve_sounds(R, b.segments, rounds=0)
    put("表→音→磨く", R.result()[0], R.expanded(), t)
    if full:
        t = time.time()
        hs, k, _ = fit(x, sr, b, steps=("奏法",), notes=GM_NOTES)
        put("GM の数", hs, k, t)
        R = fit_spread(x, sr, k, items_of(hs, k), notes=True)
        put("GM の数＋表", R.result()[0], R.expanded(), t)
        st: dict = {}
        fit_slices(x, sr, b, st)
        for q, v in (("1 音 1 ノート", "強さ"), ("1 音 1 ノート→磨く", "磨く")):
            rows[q] = {**ear(x, render_notes(st[v][0], st[v][1], dur), sr), "秒": st[v][2], "ノート": len(st[v][1].parts)}
    return corpus, name, rows


def halves(arg):
    """曲を半分に切り、片方で作ったキットと表で、もう片方を鳴らす（両方の向きの平均）。強さは、どの行も、鳴らす区間の音に合わせて選び直す。"""
    from frontier.exp14_halves import half

    _, path, _, size = arg
    X, sr = read(Path(path))
    x = X.mean(axis=1)
    hits, dur = transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"]), x.size / sr
    cut = min((h.time - 0.03 for h in hits), key=lambda t: abs(t - dur / 2), default=dur / 2)
    H = [half(x, sr, hits, *span, size=size or 24) for span in ((0.0, cut), (cut, dur))]
    fits = [fit_spread(y, sr, ordered(b.kit), items_of(b.hits, b.kit)) for y, b in H]
    out = []
    for i in (0, 1):
        (y, b), other = H[i], H[1 - i][1]
        common = set(b.kit.parts) & set(other.kit.parts)
        items = [q for q in items_of(b.hits, b.kit) if q.cls in common]
        if len(items) < 10:
            continue
        kit = Kit(sr, {c: other.kit.parts[c] for c in common}, {}, {c: b.kit.level_range[c] for c in common})  # よその音、この区間の強さの範囲
        r = {"いま": ear(y, render_notes([h for h in b.hits if h.cls in common], b.kit, y.size / sr), sr)}
        for name, rounds, table in (("よその音＋強さ", 0, False), ("よその音とよその表＋強さ", 0, True), ("よその音＋表と強さ", 2, False)):
            R = Spread(y, ordered(kit), sr, onset=1.0)
            if table:  # 表は「大きさ（dB）→ 音」。段の幅が違うので、同じ大きさの段から写す
                for c in common:
                    F = fits[1 - i]
                    k = np.abs(F.levels[c][None] - R.levels[c][:, None]).argmin(axis=1)
                    far = np.abs(F.levels[c][k] - R.levels[c]) > 0.5
                    R.table[c] = np.where(far, R.nearest(c), F.table[c][k])
            R.load([Item(q.cls, q.time, q.level) for q in items])
            for w in (0.0, 1.0):
                R.onset = w
                R.sweep()
                R.sweep()
            for _ in range(rounds):
                for c in R.pools:
                    R.fit_table(c)
                R.sweep()
            r[name] = ear(y, render_notes(R.result()[0], R.expanded(), y.size / sr), sr)
        out.append(r)
    return "real", Path(path).parent.name, {k: {m: float(np.mean([r[k][m] for r in out])) for m in MEASURES} | {"秒": 0.0, "ノート": len(H[0][1].kit.parts)} for k in out[0]} if out else {}


def count(arg):
    """いまの約束で、キットの音のうち、どれかの強さで鳴る音と、曲の中で実際に鳴った音の数。"""
    corpus, path, _, size = arg
    if corpus == "real":
        X, sr = read(Path(path))
        x, name = X.mean(axis=1), Path(path).parent.name
    else:
        s = load_song(corpus, Path(path))
        x, sr, name = s.x, s.sr, s.id
    a, out = analyze(x, sr, hits=transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"]), kit_size=size or 24), {}
    for c in a.kit.parts:
        pk = np.sort([p for _, p, _ in a.kit.all_samples(c)])
        near = lambda v, pk=pk, c=c: int(np.argsort(np.abs(pk - level_for_velocity(v, a.kit.level_range[c])), kind="stable")[0])  # noqa: E731
        out[c] = [int(pk.size), len({near(v) for v in range(1, 128)}), len({near(h.velocity) for h in a.hits if h.cls == c}),
                  float(np.median(np.diff(pk))) if pk.size > 1 else None]
    return corpus, name, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="real")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--quick", action="store_true", help="ノートを増やす形と、1 音 1 ノートは測らない")
    ap.add_argument("--size", type=int, default=0, help="種類ごとの音の数を変えて、「強さ」と「表」だけを測る（いまは 24）")
    ap.add_argument("--halves", action="store_true", help="片方の半分で作った音と表で、もう片方を鳴らす")
    ap.add_argument("--count", action="store_true", help="いまのキットに、どの強さでも鳴らない音がいくつあるかを数える")
    ap.add_argument("--out", default="exp22_spread")
    a = ap.parse_args()
    jobs = []
    for c in a.sets.split(","):
        F = [str(p) for (_, m), p in sorted(files().items()) if m == METHOD] if c == "real" else [str(d) for _, d in list_song_dirs((c,))]
        jobs += [(c, f, not a.quick, a.size) for f in (F[:: max(len(F) // a.limit, 1)][: a.limit] if a.limit else F)]
    if a.count:
        res = pmap(count, jobs)
        for c in ("kick", "snare", "hihat", "tom", "cymbal"):
            v = [r[2][c] for r in res if c in r[2]]
            print(f"{c:7s} {len(v)} 曲: 音 {np.mean([q[0] for q in v]):.1f}、どれかの強さで鳴る {np.mean([q[1] for q in v]):.1f}、曲の中で鳴った {np.mean([q[2] for q in v]):.1f}、"
                  f"隣の音との大きさの差の中央 {np.mean([q[3] for q in v if q[3] is not None]):.2f} dB")
        q = np.array([p[:3] for r in res for p in r[2].values()]).sum(axis=0)
        print(f"合計: どれかの強さで鳴る {q[1] / q[0]:.0%}、曲の中で鳴った {q[2] / q[0]:.0%}")
        return 0
    res = [r for r in pmap(halves if a.halves else one, jobs) if r[2]]
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    (WORK / "results" / f"{a.out}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    for c in dict.fromkeys(r[0] for r in res):
        rs = [r[2] for r in res if r[0] == c]
        v = lambda k, m, rs=rs: np.array([r[k][m] for r in rs])  # noqa: E731
        print(f"== {c}（{len(rs)} 曲）")
        ref = "よその音＋強さ" if a.halves else "強さ"
        for k in rs[0]:
            print(f"{k:16s} " + " ".join(f"{m} {v(k, m).mean():.4f}" for m in MEASURES)
                  + f" | いまより良い 耳 {(v(k, '耳') < v('いま', '耳')).sum()}・STFT {(v(k, 'stft') < v('いま', 'stft')).sum()}、「{ref}」より良い 耳 {(v(k, '耳') < v(ref, '耳')).sum()}・STFT {(v(k, 'stft') < v(ref, 'stft')).sum()}"
                  + f" | ノート {v(k, 'ノート').mean():.0f} | {v(k, '秒').mean():.0f} 秒", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
