#!/usr/bin/env python3
"""実験 1-5: 「余分なキック」と「抜けたスネア」の、どちらを悪いと言うか（物差しごとに）。

区分 A の聞き比べ（2026-12-23）で、採譜を v6 → v6n（入力の音量をそろえる）に変えると、10 曲（各 60 秒ほど）の合計で、余分なキックが 115 打減り、
当たっていたスネアが 54 打減った。いまの物差しは「良くなった」、耳は「そのままの v6 の方が近い傾向」と言った。その比（24 秒あたり、
余分なキック 5 打 対 抜けたスネア 2 打）を、統制した音で作って、各物差しの答えを数える。
"""
import json
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, pmap  # noqa: E402
from frontier.exp1_metric import DUR, add_kicks, drop, metrics  # noqa: E402
from frontier.takes import another_take, grooves, performance, render  # noqa: E402

import numpy as np  # noqa: E402

SNARES = {"大きいスネア（強さ 64 以上）": lambda e: e.cls == "snare" and e.velocity >= 64,
          "スネア（全部から）": lambda e: e.cls == "snare",
          "小さいスネア（強さ 64 未満）": lambda e: e.cls == "snare" and e.velocity < 64}


def one(arg):
    song, kit, hits, seed = arg
    rng = np.random.default_rng([20261223, seed, zlib.crc32(song.encode())])
    ev = performance(hits, kit)
    x = render(ev, DUR).mix
    y = another_take(ev, rng)
    base = metrics(x, render(y, DUR).mix)
    out = {"なし": base}
    for db in (-6.0, -12.0):
        q, _ = add_kicks(y, rng, 3, db, "hits")
        q, _ = add_kicks(q, rng, 2, db, "gaps")
        out[f"余分 {db:.0f}"] = metrics(x, render(q, DUR).mix)
    for name, sel in SNARES.items():
        q, n = drop(y, rng, sel, 2)
        if n == 2:
            out[name] = metrics(x, render(q, DUR).mix)
    return song, seed, out


if __name__ == "__main__":
    t0 = time.time()
    res = pmap(one, [(s, k, h, sd) for sd in range(2) for s, k, h in grooves(DUR)])
    (WORK / "results" / "exp1_trade.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    names = list(res[0][2]["なし"])
    print(f"{len(res)} 組、{time.time() - t0:.0f} 秒")
    print("表の数字: 「余分なキック 5 打」の方が、「抜けたスネア 2 打」より元に近い、と答えた割合（耳の答えの向き ＝ 大きい方）")
    print(f"{'':50s}" + "".join(f"{m:>10s}" for m in names))
    for db in (-6, -12):
        for s in SNARES:
            v = [r[2] for r in res if s in r[2]]
            print(f"余分なキック（{db} dB）対 {s:20s}（{len(v)}）" + "".join(f"{100 * np.mean([r[f'余分 {db}'][m] < r[s][m] for r in v]):9.0f}%" for m in names))
