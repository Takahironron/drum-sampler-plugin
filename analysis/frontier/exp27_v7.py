#!/usr/bin/env python3
"""実験 27: 採譜 v7 の打でも、直しは効くか。本作業の `--match-timbre 2`（2026-12-31 の試し）と、同じ物差しで比べる。

どちらも「打の強さを少し動かして、合う音に当てる」形。違いは、何を見て「合う」と決めるか:
- 音色（`drumeval/timbre.py` の `match_timbre`、±2 dB）: 分けたパートの、その打の音と、キットの音の、帯域ごとの形の近さ
- この研究の ①（強さ）: キットの全部を鳴らした音と、元の音の、聞こえの差。①②③ は、段の表と、種類ごと 48 音を足したもの。代表＋①②③ は、その 48 音を、曲の打を
  ひととおり代表するように選んだもの（2027-01-02 に足した。`cover.py`）

    FRONTIER_MODEL=…/crnn_egmd_v7.onnx python frontier/exp27_v7.py stemgmd              # 12 曲（60 秒まで）
    FRONTIER_MODEL=…/crnn_egmd_v7.onnx python frontier/exp27_v7.py real --limit 16 --noself   # 本物の曲。どの打も自分の音を使えない（長い曲に近い）

出すもの: 耳と STFT（0 が同じ）、強さの外れた打（実験 26 と同じ数え方。StemGMD だけ）、短く鳴る打と 2 つ鳴る打（本作業の数え方。`--noself` では出さない）。
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.cover import cover_kit  # noqa: E402
from frontier.exp1_bakeoff import files, read  # noqa: E402
from frontier.exp6_refit import KEEP  # noqa: E402
from frontier.exp11_real import METHOD  # noqa: E402
from frontier.exp12_final import ear  # noqa: E402
from frontier.exp24_noself import NoSelf, render_items  # noqa: E402
from frontier.exp26_levels import MAIN, errors  # noqa: E402
from frontier.final import ordered  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.spread import items_of  # noqa: E402

import numpy as np  # noqa: E402

from drumeval import timbre  # noqa: E402
from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import double_sounding_hits, short_ringing_hits  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402

FORMS = ("いま", "音色 ±2 dB", "①", "①②③", "代表＋①②③")


def by_timbre(b, parts, sr, noself: bool, window_db: float = 2.0):
    """`match_timbre` で動かした打。`noself` なら、どの打も、自分の音には当てない（費用を無限大にする）。"""
    audio = {c: (parts[c], sr) for c in b.kit.parts if c in parts}
    if not noself:
        return timbre.match_timbre(b.hits, b.levels_db, b.kit, audio, window_db)
    out, plain = list(b.hits), timbre.timbre_costs
    for c in audio:
        times = sorted(h.time for h in b.hits if h.cls == c)
        at = [t for _, t in sorted(((p, t) for la in b.kit.parts[c] for p, t in zip(la.peaks_db, la.source_times)), key=lambda q: q[0])]
        own = np.array([[abs(t - u) < 1e-6 for u in at] for t in times])
        timbre.timbre_costs = lambda *a, own=own: plain(*a) + np.where(own, np.inf, 0.0)
        try:
            moved = timbre.match_timbre(b.hits, b.levels_db, b.kit, {c: audio[c]}, window_db)
        finally:
            timbre.timbre_costs = plain
        out = [m if h.cls == c else o for h, m, o in zip(b.hits, moved, out)]
    return out


def one(arg):
    corpus, path, seconds, noself, stay = arg
    if corpus == "real":
        X, sr = read(Path(path))
        x, name, s = X.mean(axis=1), Path(path).parent.name, None
    else:
        s = load_song(corpus, Path(path), seconds)
        x, sr, name = s.x, s.sr, s.id
    dur, rows = x.size / sr, {}
    a = analyze(x, sr, hits=transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"]))

    def put(form, R, table=False):
        r = {"耳": ear(x, render_items(R, dur), sr)}
        if corpus == "stemgmd":
            r["外れ"] = {c: [e for e, _ in v] for c, v in errors(s.truth, s.parts, [(i.cls, i.time, i.level) for i in R.every()], sr).items()}
        if not noself:
            hits, kit = R.result()[0], R.expanded() if table else R.kit
            r["短い"], r["2 つ"] = short_ringing_hits(hits, kit, dur), double_sounding_hits(hits, kit, dur)
        rows[form] = r

    for size, form in ((24, "①"), (48, "①②③"), (48, "代表＋①②③")):
        b = build(a.parts, a.sep_stats, a.hits, sr, kit_size=size)
        kit = ordered(cover_kit(b, x, sr, size) if "代表" in form else b.kit)
        R = NoSelf(x, kit, sr, allow=not noself, onset=1.0)
        if size == 24:
            for other, hits in (("いま", b.hits), ("音色 ±2 dB", by_timbre(b, a.parts, sr, noself))):
                R.load(items_of(hits, kit))
                put(other, R)
        R.load(items_of(b.hits, kit))
        for w in (0.0, 1.0):  # `fit_spread` と同じ順
            R.onset = w
            for _ in range(2):
                if R.sweep(stay) < 0.02 * max(len(R.every()), 1):
                    break
        if size == 24:
            put(form, R)
            continue
        for _ in range(2):
            n = sum(R.fit_table(c) for c in R.pools)
            R.sweep(stay)
            if n == 0:
                break
        put(form, R, True)
    return name, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("corpus", choices=("stemgmd", "egmdci", "real"))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--noself", action="store_true")
    ap.add_argument("--stay", type=float, default=KEEP)
    a = ap.parse_args()
    F = [str(p) for (_, m), p in sorted(files().items()) if m == METHOD] if a.corpus == "real" else [str(d) for _, d in list_song_dirs((a.corpus,))]
    F = F[:: max(len(F) // a.limit, 1)][: a.limit] if a.limit else F
    res = pmap(one, [(a.corpus, f, a.seconds, a.noself, a.stay) for f in F])
    model = Path(os.environ["FRONTIER_MODEL"]).stem
    (WORK / "results" / f"exp27_{a.corpus}_{model}{'_noself' if a.noself else ''}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"== {a.corpus}（{len(res)} 曲）、{model}{'、自分の音は使えない' if a.noself else ''}")
    base = np.array([[r["いま"]["耳"][m] for m in ("耳", "stft")] for _, r in res])
    for f in FORMS:
        v = np.array([[r[f]["耳"][m] for m in ("耳", "stft")] for _, r in res])
        line = f"{f:10s} 耳 {v[:, 0].mean():.3f}（{v[:, 0].mean() / base[:, 0].mean() - 1:+.0%}）、STFT {v[:, 1].mean():.3f}（{v[:, 1].mean() / base[:, 1].mean() - 1:+.0%}）、いまより良い曲 {(v[:, 0] < base[:, 0]).sum()}・{(v[:, 1] < base[:, 1]).sum()}"
        if "外れ" in res[0][1][f]:
            line += "、3 dB 超 " + " ".join(f"{c} {sum(int(np.sum(np.abs(r[f]['外れ'].get(c, [])) > 3)) for _, r in res)}/{sum(len(r[f]['外れ'].get(c, [])) for _, r in res)}" for c in MAIN)
        for k in ("短い", "2 つ"):
            if k in res[0][1][f]:
                line += f"、{k} " + " ".join(f"{c} {sum(r[f][k].get(c, (0, 0))[0] for _, r in res)}/{sum(r[f][k].get(c, (0, 0))[1] for _, r in res)}" for c in (MAIN if k == "短い" else MAIN[1:]))
        print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
