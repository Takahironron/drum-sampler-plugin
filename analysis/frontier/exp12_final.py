#!/usr/bin/env python3
"""実験 12: まとめた形（`final.fit`）を、段ごとに測る。

- 「奏法→…」は、同じ種類の打を音色で別のノートに分けるキット（数は、音のまとまりで自動。「GM まで」は、General MIDI の表の数まで必ず分ける）。「同じ形式→…」は、いまの約束（種類ごと 24 音、強さだけで選ぶ）のまま。
- 「打→…」は、その前に、打の足し引き（`exp13_hits.revise`）をして、パート分けからやり直すもの。
- StemGMD では、直しに使っていない単独の録音とも突き合わせる（`exp6_truth` と同じ 2 つの数字）。
- `real` は、本物の曲を分離したドラム（実験 11 と同じ 50 曲。評価にだけ使う）。

    python frontier/exp12_final.py --sets real --modes v6
    python frontier/exp12_final.py --sets stemgmd,egmdci,egmd --modes v6,oracle
"""
import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.earrender import base_class  # noqa: E402
from frontier.exp2_kit import add_bleed  # noqa: E402
from frontier.exp6_truth import hit_db, spread  # noqa: E402
from frontier.exp4_threshold import match  # noqa: E402
from frontier.exp9_notes import fine_truth, rand_index  # noqa: E402
from frontier.exp13_hits import revise  # noqa: E402
from frontier.final import fit  # noqa: E402
from frontier.kits import build, measure  # noqa: E402
from frontier.notes import GM_NOTES, render_notes  # noqa: E402
from frontier.percept import compare, excitation, reference_gain, robust_gain  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit, to_coarse  # noqa: E402

MEASURES = ("耳", "聞こえ", "足りない", "多い", "抜け", "余分", "stft")


VARIANTS = {"奏法→": (False, ("奏法", "音", "継ぐ", "磨く")), "同じ形式→": (False, ("音", "継ぐ", "磨く")),
            "打→奏法→": (True, ("奏法", "音", "継ぐ", "磨く")), "打→同じ形式→": (True, ("音", "継ぐ", "磨く")),
            "奏法（GM まで）→": (False, ("奏法", "音", "継ぐ", "磨く"), GM_NOTES)}  # 3 つ目があれば、必ずその数のノートに分ける


def counts(s, hits) -> dict:
    """種類ごとの [正解, 推定, 当たり] の数。"""
    hs = [Hit(h.time, base_class(h.cls), h.velocity) for h in hits]
    hr, _ = match(s.truth, hs)
    return {c: [sum(h.cls == c for h in s.truth), sum(h.cls == c for h in hs), sum(s.truth[i].cls == c for i in hr)] for c in COARSE_CLASSES}


def ear(x, y, sr) -> dict:
    r = measure(x, y, sr)
    return {**r, "耳": r["聞こえ"] + r["抜け"] + r["余分"]}


def single(s, hs, kit) -> dict:
    """単独の録音との突き合わせ（種類ごと）: 打ごとの大きさの誤差（dB）と、その種類だけの聞こえの距離。"""
    y = {c: render_notes([h for h in hs if base_class(h.cls) == c], kit, s.duration) for c in {base_class(k) for k in kit.parts}}
    mix = sum(y.values(), np.zeros(int(s.duration * s.sr)))
    ref = reference_gain(s.x, s.sr)
    g = float(np.sqrt(robust_gain(excitation(s.x, s.sr) * ref, excitation(mix, s.sr) * ref)))
    out = {}
    for c in COARSE_CLASSES:
        if c not in y or c not in s.parts:
            continue
        n = min(s.parts[c].size, y[c].size)
        true, got = s.parts[c][:n], g * y[c][:n]
        mine = np.array([h.time for h in hs if base_class(h.cls) == c])
        ok = [h.time for h in s.truth if h.cls == c and mine.size and np.min(np.abs(mine - h.time)) < 0.05]
        if len(ok) >= 8:
            e = hit_db(got, ok, s.sr) - hit_db(true, ok, s.sr)
            out[c] = {"散らばり": spread(e), "かたより": float(np.median(e)), "単独": compare(true, got, s.sr, gain="none")["loudness"]}
    return out


def notes_match(d, s, hs) -> dict:
    """正解の細かい種類（開いた／閉じたハイハットなど）と、分けたノートの一致。"""
    fine, out = fine_truth(d, s.x.size, s.sr), {}
    for c in COARSE_CLASSES:
        pairs = []
        for f in (q for q in fine if to_coarse(q.cls) == c):
            near = min((h for h in hs if base_class(h.cls) == c), key=lambda h: abs(h.time - f.time), default=None)
            if near is not None and abs(near.time - f.time) < 0.03:
                pairs.append((f.cls, near.cls))
        kinds = {q for q, _ in pairs if sum(p == q for p, _ in pairs) >= 4}
        pairs = [p for p in pairs if p[0] in kinds]
        if len(kinds) > 1:
            out[c] = {"種類": len(kinds), "ノート": len({n for _, n in pairs}), "打": len(pairs), "一致": rand_index(*zip(*pairs))}
    return out


def one(arg):
    corpus, d, mode, bleed, variants = arg
    s = truth_dir = None
    if corpus == "real":
        from frontier.exp1_bakeoff import read

        X, sr = read(Path(d[1]))
        x, name = X.mean(axis=1), d[0]
        raw = transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"])
        a = analyze(x, sr, hits=raw)
        b, target = build(a.parts, a.sep_stats, raw, sr), x
    else:
        s = load_song(corpus, d)
        target, sr, name, truth_dir = s.x, s.sr, s.id, d
        if bleed is None:
            x, a = s.x, base_analysis(s, mode)
            hits = s.truth if mode == "oracle" else [Hit(h.time, h.cls, None) for h in a.hits]
            b = build(a.parts, a.sep_stats, hits, sr)
        else:  # にじみを足した音を解析し、にじみの無い元の音と比べる
            x = add_bleed(s.x, sr, bleed, zlib.crc32(s.id.encode()))
            hits = s.truth if mode == "oracle" else transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"])
            a = analyze(x, sr, hits=hits)
            b = build(a.parts, a.sep_stats, hits, sr)
    dur = target.size / sr
    rows = {"今": ear(target, render_midi(b.hits, b.kit, duration=dur), sr)}
    if s is not None:
        rows["今"]["数"] = counts(s, b.hits)
    check = {"今": single(s, b.hits, b.kit)} if s is not None and s.parts else {}
    agree = {}
    revised = None
    for label in variants:
        again, steps, *notes = VARIANTS[label]
        if again and revised is None:
            t0 = time.time()
            hits2 = revise(x, sr, a, os.environ["FRONTIER_MODEL"])
            a2 = analyze(x, sr, hits=hits2)
            revised, extra_sec = build(a2.parts, a2.sep_stats, hits2, sr), time.time() - t0
        st: dict = {}
        fit(x, sr, revised if again else b, steps=steps, stages=st, notes=notes[0] if notes else None)
        for k, (hs, kit, sec) in st.items():
            rows[label + k] = {**ear(target, render_notes(hs, kit, dur), sr), "秒": sec + (extra_sec if again else 0.0)}
            if s is not None:
                rows[label + k]["数"] = counts(s, hs)
            if check:
                check[label + k] = single(s, hs, kit)
            if truth_dir is not None and "奏法" in steps:
                agree[label + k] = notes_match(truth_dir, s, hs)
    return corpus, name, mode, rows, check, agree


def table(res) -> None:
    for corpus in dict.fromkeys(r[0] for r in res):
        for mode in dict.fromkeys(r[2] for r in res if r[0] == corpus):
            rs = [r for r in res if r[0] == corpus and r[2] == mode]
            print(f"== {corpus} {mode}（{len(rs)} 曲）")
            for k in rs[0][3]:
                v = lambda m, k=k: np.array([r[3][k][m] for r in rs])  # noqa: E731
                better = "・".join(f"{m} {int((v(m) < v(m, '今') - 1e-6).sum())}" for m in ("耳", "聞こえ", "stft"))
                f = ""
                if "数" in rs[0][3][k]:
                    n = np.sum([[r[3][k]["数"][c] for c in COARSE_CLASSES] for r in rs], axis=0).sum(axis=0)
                    f = f" F {2 * n[2] / (n[0] + n[1]):.3f}"
                print(f"{k:14s} " + " ".join(f"{m} {v(m).mean():.4f}" for m in MEASURES) + f + ("" if k == "今" else f" | 今 より良い曲 {better} | {v('秒').mean():.0f} 秒"), flush=True)
            if rs[0][4]:
                print("単独の録音との突き合わせ（打ごとの大きさの誤差の散らばり dB ／ かたよりの絶対値 ／ 単独の距離（曲数））")
                for k in rs[0][4]:
                    cells = []
                    for c in COARSE_CLASSES:
                        q = [r[4][k][c] for r in rs if c in r[4][k]]
                        cells.append(f"{c} " + (f"{np.mean([p['散らばり'] for p in q]):.2f}/{np.mean([abs(p['かたより']) for p in q]):.2f}/{np.mean([p['単独'] for p in q]):.3f}({len(q)})" if q else "—"))
                    print(f"{k:12s} " + "  ".join(cells))
            if rs[0][5]:
                for k in rs[0][5]:
                    print(f"分けたノートと正解の細かい種類の一致（{k}）: " + "  ".join(
                        f"{c} {np.mean([r[5][k][c]['一致'] for r in rs if c in r[5][k]]):.2f}（{sum(c in r[5][k] for r in rs)} 曲）" for c in COARSE_CLASSES if any(c in r[5][k] for r in rs)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sets", default="real")
    ap.add_argument("--modes", default="v6")
    ap.add_argument("--variants", default="奏法→,同じ形式→", help="＋で足せる: " + "、".join(VARIANTS))
    ap.add_argument("--bleed", type=float)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default="exp12_final")
    a = ap.parse_args()
    t0, jobs = time.time(), []
    for c in a.sets.split(","):
        if c == "real":
            from frontier.exp1_bakeoff import files

            jobs += [("real", (t, str(p)), "v6", None, a.variants.split(",")) for (t, m), p in sorted(files().items()) if m == "htdemucs_ft"][: a.limit]
        else:
            jobs += [(c, d, m, a.bleed, a.variants.split(",")) for _, d in list_song_dirs((c,))[: a.limit] for m in a.modes.split(",")]
    res = pmap(one, jobs)
    (WORK / "results" / f"{a.out}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"{len(res)} 件、{time.time() - t0:.0f} 秒")
    table(res)
