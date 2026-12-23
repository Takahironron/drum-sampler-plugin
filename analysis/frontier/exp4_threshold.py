#!/usr/bin/env python3
"""実験 4-1: 採譜のしきい値と、F 値・いまの距離・聞こえの距離。F 値が最も高いしきい値は、聞こえが最も近いしきい値か。

v6 の種類ごとのしきい値を、対数オッズで一律にずらす（0 が、いまの値。−1 なら 0.80 → 0.60、−2 なら 0.35、−3 なら 0.17）。
どの回も、製品の経路（パート分け → 合わせ直し → 音の無い打を除く → キット → MIDI だけで鳴らす）を通す。
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, list_song_dirs, load_song, match_rms, pmap  # noqa: E402
from frontier.percept import compare, hit_audibility, reference_gain  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze, preview  # noqa: E402
from drumeval.features import log_mel, pick_hits  # noqa: E402
from drumeval.infer import import_onnxruntime, load_meta, resample_to  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit  # noqa: E402
from drumeval.metrics import multi_resolution_stft_distance  # noqa: E402

SHIFTS = (1.5, 0.75, 0.0, -0.75, -1.5, -2.5)


def probabilities(x, sr, model):
    ort = import_onnxruntime()
    cfg, classes, thr = load_meta(model)
    feat = log_mel(resample_to(x, sr, cfg.sr) if sr != cfg.sr else x, cfg)[None]
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(model), so, providers=["CPUExecutionProvider"])
    return sess.run(None, {sess.get_inputs()[0].name: feat})[0][0], cfg, classes, thr


def shifted(thr: dict, delta: float) -> dict:
    out = {}
    for c, v in thr.items():
        z = np.log(v / (1 - v)) + delta
        out[c] = float(1 / (1 + np.exp(-z)))
    return out


def match(ref, est, tol=0.05):
    """種類ごとに、時刻の近い順に 1 対 1 で組む（二部グラフの最大の組。mir_eval と同じ）。返り値: 当たった正解の番号と、推定の番号。"""
    from mir_eval.util import match_events

    hit_r, hit_e = set(), set()
    for c in COARSE_CLASSES:
        ir = [i for i, h in enumerate(ref) if h.cls == c]
        ie = [i for i, h in enumerate(est) if h.cls == c]
        if not ir or not ie:
            continue
        for a, b in match_events(np.array([ref[i].time for i in ir]), np.array([est[i].time for i in ie]), tol):
            hit_r.add(ir[a])
            hit_e.add(ie[b])
    return hit_r, hit_e


def score(s, a, ref_parts=None, ref_aud=None):
    """1 つの解析の結果 `a` を、いろいろな物差しで採点する。"""
    y = preview(a)
    m = multi_resolution_stft_distance(s.x, match_rms(y, s.x))
    c = compare(s.x, y, s.sr)
    hr, he = match(s.truth, a.hits)
    out = {"stft": m["total"], "聞こえ": c["loudness"], "足りない": c["less"], "多い": c["more"], "抜け": c["missing"], "余分": c["extra"]}
    for cls in COARSE_CLASSES:
        nr = [i for i, h in enumerate(s.truth) if h.cls == cls]
        ne = [i for i, h in enumerate(a.hits) if h.cls == cls]
        out[f"n_{cls}"] = [len(nr), len(ne), sum(i in hr for i in nr)]
    if ref_aud is not None:  # 聞こえる大きさで重みを付けた取りこぼしと余分
        from drumeval.extract import render_midi

        by = {cc: render_midi([h for h in a.hits if h.cls == cc], a.kit, duration=a.duration) for cc in a.kit.parts}
        aud_e = hit_audibility(sum(by.values()), by, a.hits, s.sr, gain_ref=reference_gain(s.x, s.sr))
        tot = ref_aud.sum() + 1e-9
        out["重み抜け"] = float(sum(ref_aud[i] for i in range(len(s.truth)) if i not in hr) / tot)
        out["重み余分"] = float(sum(aud_e[i] for i in range(len(a.hits)) if i not in he) / tot)
    return out


def one(arg):
    corpus, d = arg
    s = load_song(corpus, d)
    prob, cfg, classes, thr = probabilities(s.x, s.sr, os.environ["FRONTIER_MODEL"])
    ref_aud = hit_audibility(s.x, s.parts, s.truth, s.sr) if s.parts else None
    rows = {}
    for z in SHIFTS:
        hits = pick_hits(prob, cfg, classes, shifted(thr, z))
        a = analyze(s.x, s.sr, hits=hits)
        rows[z] = score(s, a, ref_aud=ref_aud)
        rows[z]["除いた打"] = a.n_dropped
    rows["正解"] = score(s, analyze(s.x, s.sr, hits=s.truth), ref_aud=ref_aud)
    return corpus, s.id, rows


def pooled_f(rs, key, classes=("kick", "snare", "hihat")):
    fs, detail = [], {}
    for c in classes:
        r, e, h = np.sum([x[key][f"n_{c}"] for x in rs], axis=0)
        p, q = h / max(e, 1), h / max(r, 1)
        f = 2 * p * q / max(p + q, 1e-9)
        fs.append(f)
        detail[c] = (p, q)
    return float(np.mean(fs)), detail


if __name__ == "__main__":
    t0 = time.time()
    corpora = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("stemgmd", "egmdci")
    res = pmap(one, list_song_dirs(corpora))
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    (WORK / "results" / f"exp4_threshold_{'_'.join(corpora)}.json").write_text(
        json.dumps([(c, i, {str(k): v for k, v in r.items()}) for c, i, r in res], ensure_ascii=False, indent=1), encoding="utf-8")
    for c in corpora:
        rs = [r[2] for r in res if r[0] == c]
        print(f"== {c}（{len(rs)} 曲、{time.time() - t0:.0f} 秒）")
        for z in list(SHIFTS) + ["正解"]:
            f, det = pooled_f(rs, z)
            cols = [m for m in ("stft", "聞こえ", "足りない", "多い", "抜け", "余分", "重み抜け", "重み余分") if m in rs[0][z]]
            print(f"{z!s:>6s}  F {f:.3f}  " + "  ".join(f"{m} {np.mean([r[z][m] for r in rs]):.3f}" for m in cols)
                  + "  " + " ".join(f"{k[:2]}{p:.2f}/{q:.2f}" for k, (p, q) in det.items()))
