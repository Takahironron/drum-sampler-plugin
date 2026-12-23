#!/usr/bin/env python3
"""実験 3: 途中で切れた一打の余韻を延ばす。最後まで鳴っている単打を途中で切って延ばし、本当の余韻と比べる。

傾きの直し（prior）は、答えに使うキットを除いた 9 キットから求める。「別の録音」は、同じ太鼓の近い強さの別の録音を、音量だけ合わせたもの
（＝ 叩き直しただけの違い。延ばした音の違いが、これより小さければ、十分）。
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, pmap  # noqa: E402
from frontier.percept import compare  # noqa: E402
from frontier.tails import early_slopes, extend, fit_prior, late_slopes  # noqa: E402
from frontier.takes import INSTRUMENTS, KITS, LEAD, SR, bank  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.metrics import multi_resolution_stft_distance  # noqa: E402

CUTS_MS = (80, 150, 300)
LEVELS = (1, 4, 7)
METHODS = ("cut", "decay", "prior", "prior+modal", "donor")
TAIL_CUT_DB = -35.0


def tail_db(a, cut):
    """切れる所の手前 10 ms の大きさ（頭の最大の 10 ms から見た dB）。"""
    w = int(0.01 * SR)
    r = np.sqrt(np.convolve(a**2, np.ones(w) / w, mode="valid"))
    return 20 * np.log10(np.sqrt(np.mean(a[max(cut - w, 0) : cut] ** 2)) / (r.max() + 1e-12) + 1e-12)


def decay_time(a, drop=-30.0):
    """後ろから積んだエネルギー（Schroeder）が drop dB 下がるまでの時間（秒）。"""
    e = np.cumsum((a**2)[::-1])[::-1]
    k = np.flatnonzero(10 * np.log10(e / (e[0] + 1e-20) + 1e-12) < drop)
    return (k[0] if k.size else a.size) / SR


def slopes_of(arg):
    kit, inst = arg
    out = {ms: [] for ms in CUTS_MS}
    for t in bank(kit, inst):
        for ms in CUTS_MS:
            cut = LEAD + int(ms * 1e-3 * SR)
            if t.audio.size < cut + int(0.1 * SR) or tail_db(t.audio, cut) < TAIL_CUT_DB:
                continue
            q = late_slopes(t.audio, SR, cut)
            if q is not None:
                out[ms].append((early_slopes(t.audio, SR, cut, LEAD)[0], q))
    return kit, inst, out


def one(arg):
    kit, inst, prior = arg
    rng = np.random.default_rng([KITS.index(kit), INSTRUMENTS.index(inst)])
    takes = bank(kit, inst)
    rows = []
    for li in LEVELS:
        x = takes[li].audio
        others = [t for j, t in enumerate(takes) if t.take != takes[li].take and abs(j - li) <= 3]
        if not others:
            continue
        near = min(others, key=lambda t: abs(t.level_db - takes[li].level_db))
        n = min(int(0.15 * SR), x.size, near.audio.size)
        for ms in CUTS_MS:
            cut = LEAD + int(ms * 1e-3 * SR)
            if x.size < cut + int(0.1 * SR) or tail_db(x, cut) < TAIL_CUT_DB:
                continue
            truth = x
            ys = {}
            for m in METHODS:
                if m.startswith("prior") and prior[ms] is None:
                    continue
                ys[m] = extend(x, SR, cut, x.size - cut, m, rng, head=LEAD, prior=prior[ms], donor=near.audio)
            alt = np.zeros(x.size)
            k = min(x.size, near.audio.size)
            alt[:k] = near.audio[:k] * np.sqrt(np.mean(x[:n] ** 2) / (np.mean(near.audio[:n] ** 2) + 1e-20))
            ys["別の録音"] = alt
            pad = int(0.05 * SR)
            row = {"kit": kit, "inst": inst, "ms": ms, "level": li, "tail_db": tail_db(x, cut)}
            for m, y in ys.items():
                a, b = np.pad(truth, (pad, 0)), np.pad(y, (pad, 0))
                row[m] = [compare(a, b, SR, gain="none")["loudness"], multi_resolution_stft_distance(a, b)["total"],
                          np.log2(decay_time(y) / decay_time(truth))]
            rows.append(row)
    return rows


if __name__ == "__main__":
    t0 = time.time()
    sl = pmap(slopes_of, [(k, i) for k in KITS for i in INSTRUMENTS])
    table = {(k, i): o for k, i, o in sl}
    priors = {}
    for i in INSTRUMENTS:
        for k in KITS:
            priors[k, i] = {}
            for ms in CUTS_MS:
                pairs = [p for kk in KITS if kk != k for p in table[kk, i][ms]]
                priors[k, i][ms] = fit_prior(pairs) if len(pairs) >= 8 else None
    rows = [r for rs in pmap(one, [(k, i, priors[k, i]) for k in KITS for i in INSTRUMENTS]) for r in rs]
    out = WORK / "results" / "exp3_tails.json"
    out.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    cols = list(METHODS) + ["別の録音"]
    for mi, name in enumerate(("聞こえの距離", "STFT の距離", "減衰の時間の誤り（|log2 比| の平均。1 ＝ 2 倍／半分）")):
        print(f"== {name}（{time.time() - t0:.0f} 秒）")
        print(f"{'':22s}" + "".join(f"{c:>13s}" for c in cols) + "   数")
        for inst in INSTRUMENTS:
            for ms in CUTS_MS:
                rs = [r for r in rows if r["inst"] == inst and r["ms"] == ms]
                if len(rs) < 3:
                    continue
                v = [np.mean([abs(r[c][mi]) for r in rs if c in r]) if any(c in r for r in rs) else np.nan for c in cols]
                print(f"{inst:14s}{ms:5d} ms" + "".join(f"{a:13.3f}" for a in v) + f"  {len(rs):4d}")
        v = [np.mean([abs(r[c][mi]) for r in rows if c in r]) for c in cols]
        print(f"{'全部':20s}" + "".join(f"{a:13.3f}" for a in v) + f"  {len(rows):4d}")
