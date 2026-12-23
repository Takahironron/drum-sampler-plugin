#!/usr/bin/env python3
"""実験 14: 直したキットは、合わせた区間の外でも良いか。

曲を半分に切り、それぞれを別の曲とみなして解析する。片方だけで作ったキットで、もう片方の打を鳴らし、もう片方の音と比べる（両方の向き）。
製品では、キットは別の打ち方（作った展開、直した打点）でも鳴らすので、合わせた区間だけに効くのでは意味が無い。

    python frontier/exp14_halves.py --sets real --limit 25
    python frontier/exp14_halves.py --sets stemgmd,egmdci,egmd

行の読み方（どれも、比べる相手は「もう片方」の音）:
- 今: もう片方の、自分のキットと強さ（いまの作り方。キットは自分の区間の音なので、有利な条件）
- よそのキット: 片方で作ったキット。強さは、いまの決め方（分けたパートのピーク）か、選び直したもの
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.earrender import EarRenderer, Item, base_class  # noqa: E402
from frontier.exp6_refit import refit_levels  # noqa: E402
from frontier.exp12_final import MEASURES, ear  # noqa: E402
from frontier.final import fit, ordered  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.notes import GM_NOTES, render_notes  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import Kit, level_for_velocity  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.labels import Hit  # noqa: E402


def play(x, sr, b, kit: Kit, refit: bool) -> tuple[list[Hit], Kit]:
    """`b`（この区間の打と強さ）を、`kit` で鳴らす。`refit` なら、強さ（奏法に分けたキットなら、ノートも）をこの区間の音に合わせて選び直す。"""
    notes = {}
    for c in kit.parts:
        notes.setdefault(base_class(c), c)
    hits = [h for h in b.hits if h.cls in notes and h.cls in b.kit.level_range]
    if not refit and all(c == n for c, n in notes.items()):
        return hits, Kit(kit.sr, kit.parts, kit.feat_norm, {**kit.level_range, **{c: r for c, r in b.kit.level_range.items() if c in kit.parts}})
    R = EarRenderer(x, ordered(kit), sr, onset=1.0)
    R.load([Item(notes[h.cls], h.time, level_for_velocity(h.velocity, b.kit.level_range[h.cls])) for h in hits])
    split = any(c != n for c, n in notes.items())
    for w in (0.0, 1.0):
        R.onset = w
        refit_levels(R, notes=split)
    return R.result()


def half(x, sr, hits, lo: float, hi: float, size: int = 24):
    """[lo, hi) 秒だけを、1 つの曲として解析する。`size` は、種類ごとの音の数。"""
    y = x[int(lo * sr) : int(hi * sr)]
    hs = [Hit(h.time - lo, h.cls, None) for h in hits if lo + 0.02 <= h.time < hi - 0.02]
    a = analyze(y, sr, hits=hs)
    return y, build(a.parts, a.sep_stats, hs, sr, kit_size=size)


def one(arg):
    corpus, path, variants = arg
    t0 = time.time()
    if corpus == "real":
        from frontier.exp1_bakeoff import read

        X, sr = read(Path(path))
        x, name = X.mean(axis=1), Path(path).parent.name
    else:
        s = load_song(corpus, Path(path))
        x, sr, name = s.x, s.sr, s.id
    hits = transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"])
    dur = x.size / sr
    # 切れ目は、真ん中に近い打の直前（打の余韻が、もう片方へ続くのは仕方ない。どの行にも同じだけ効く）
    cut = min((h.time - 0.03 for h in hits), key=lambda t: abs(t - dur / 2), default=dur / 2)
    H = [half(x, sr, hits, 0.0, cut), half(x, sr, hits, cut, dur)]
    out = []
    kits = [{"今のキット": b.kit, **{v: fit(y, sr, b, steps=st, notes=n)[1] for v, (st, n) in variants.items()}} for y, b in H]
    for i in (0, 1):
        y, b = H[i]
        d = y.size / sr
        common = set(H[0][1].kit.parts) & set(H[1][1].kit.parts)
        if sum(h.cls in common for h in b.hits) < 10:
            continue
        r = {"今（自分のキット、今の強さ）": ear(y, render_notes(b.hits, b.kit, d), sr)}
        r["今のキット（自分の区間）＋強さ"] = ear(y, render_notes(*play(y, sr, b, b.kit, True), d), sr)
        for v, kit in kits[1 - i].items():
            if not any("~" in c for c in kit.parts):
                r[f"よそで作った {v}、今の強さ"] = ear(y, render_notes(*play(y, sr, b, kit, False), d), sr)
            r[f"よそで作った {v}＋強さ"] = ear(y, render_notes(*play(y, sr, b, kit, True), d), sr)
        for v in variants:
            r[f"自分の区間で作った {v}＋強さ"] = ear(y, render_notes(*play(y, sr, b, kits[i][v], True), d), sr)
        out.append(r)
    return corpus, name, out, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="stemgmd,egmdci,egmd")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="exp14_halves")
    a = ap.parse_args()
    variants = {"直したキット（同じ形式）": (("音", "継ぐ", "磨く"), None), "直したキット（奏法、GM まで）": (("奏法", "音", "継ぐ", "磨く"), GM_NOTES)}
    sets, args = a.sets.split(","), []
    if "real" in sets:
        from frontier.exp1_bakeoff import files
        from frontier.exp11_real import METHOD

        F = [str(p) for (t, m), p in sorted(files().items()) if m == METHOD]
        args += [("real", p, variants) for p in F[:: max(len(F) // a.limit, 1)][: a.limit] or F] if a.limit else [("real", p, variants) for p in F]
    args += [(*d, variants) for d in list_song_dirs(tuple(c for c in sets if c != "real"))][: a.limit]
    res = pmap(one, args)
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    (WORK / "results" / f"{a.out}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    for corpus in dict.fromkeys(r[0] for r in res):
        rs = [r for r in res if r[0] == corpus and r[2]]
        song = lambda k, m: np.array([np.mean([h[k][m] for h in r[2]]) for r in rs])  # noqa: E731 曲ごと（両方の向きの平均）
        print(f"== {corpus}（{len(rs)} 曲、半分ずつ両方の向き。1 曲 {np.mean([r[3] for r in rs]):.0f} 秒）")
        base = "よそで作った 今のキット＋強さ"
        for k in rs[0][2][0]:
            v = song(k, "耳")
            print(f"{k:34s} " + " ".join(f"{m} {song(k, m).mean():.4f}" for m in MEASURES) +
                  f" | 今 より良い曲 {int((v < song('今（自分のキット、今の強さ）', '耳')).sum())}、「{base}」より良い曲 {int((v < song(base, '耳')).sum())}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
