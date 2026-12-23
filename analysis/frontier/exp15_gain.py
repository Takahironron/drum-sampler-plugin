#!/usr/bin/env python3
"""実験 15: 1 打ずつ直すことに、どれだけ意味があるか。種類ごとの音量（5 つの数）だけを合わせた場合と比べる。

    python frontier/exp15_gain.py [曲の数]

- 今: 強さ ＝ 分けたパートのピーク
- 種類ごとの音量: 種類ごとに、全部の打の強さを同じ dB だけ動かす（−6〜＋6 dB、0.5 dB 刻み。差が最も減る値）
- 種類ごとの音量と広がり: 上に加えて、強弱の幅（中央値からの離れ方）を種類ごとに 0.5〜1.5 倍
- 1 打ずつ: `refit_levels`（まとめた形の、最初の段）

「1 打ずつ」の強さは、いまの約束では、大きさと、鳴らす音の選び（ピークが一番近い音）の 2 つを、1 つの数で兼ねる。どちらが効いているかを、別々に動かして見る
（約束には無い鳴らし方なので、`EarRenderer` の中の近似の値だけ）:
- 大きさだけ: 鳴らす音は、はじめの強さで選ばれたもののまま
- 音だけ: 大きさは、はじめのまま
- 別々に: 大きさと音を、別々に選ぶ
材料は、本物の曲を分離したドラム（実験 11 と同じ）。
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, pmap  # noqa: E402
from frontier.earrender import EarRenderer, Item  # noqa: E402
from frontier.exp1_bakeoff import files, read  # noqa: E402
from frontier.exp6_refit import STAY, STEPS, refit_levels  # noqa: E402
from frontier.exp11_real import METHOD  # noqa: E402
from frontier.exp12_final import MEASURES, ear  # noqa: E402
from frontier.final import ordered  # noqa: E402
from frontier.kits import build  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import level_for_velocity, render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402


class Free(EarRenderer):
    """強さの代わりに (目標のピーク, 音の番号) を持つ打を鳴らす。"""

    def seat(self, it):
        return it.level[1], it.level[0]


def free(R: Free, first, level: bool, sound: bool, passes: int = 3) -> float:
    """(目標のピーク, 音の番号) を、1 打ずつ選び直した後の差。"""
    items = [Item(c, t, (v, int(np.argsort(np.abs(R.pools[c] - v), kind="stable")[0]))) for c, t, v in first]
    s0 = {id(i): i.level[0] for i in items}
    R.load(items)
    for w in (0.0, 1.0):
        R.onset = w
        for _ in range(passes):
            for it in sorted(items, key=lambda i: i.time):
                lv, j = it.level
                a = s0[id(it)]
                opts = [(True, (float(np.clip(lv + d, a - 9.0, a + 9.0)), j)) for d in STEPS if d] if level else []
                opts += [(True, (lv, k)) for k in np.flatnonzero(np.abs(R.pools[it.cls] - lv) <= 9.0).tolist()] if sound else []
                if opts:
                    R.try_options(it, opts, lambda v, a=a: STAY * ((v[0] - a) / 6.0) ** 2)
    return R.distance(0, R.T)


def one(path):
    X, sr = read(Path(path))
    x = X.mean(axis=1)
    dur = x.size / sr
    a = analyze(x, sr, hits=transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"]))
    b = build(a.parts, a.sep_stats, a.hits, sr)
    out = {"今": {**ear(x, render_midi(b.hits, b.kit, duration=dur), sr), "秒": 0.0}}
    kit = ordered(b.kit)
    first = [(h.cls, h.time, level_for_velocity(h.velocity, b.kit.level_range[h.cls])) for h in b.hits if h.cls in b.kit.level_range]
    mid = {c: float(np.median([v for k, _, v in first if k == c])) for c in {k for k, _, _ in first}}
    R = EarRenderer(x, kit, sr, onset=1.0)
    gain, wide = {c: 0.0 for c in mid}, {c: 1.0 for c in mid}

    def cost() -> float:
        R.load([Item(c, t, mid[c] + (v - mid[c]) * wide[c] + gain[c]) for c, t, v in first])
        return R.distance(0, R.T)

    def search(table, grid) -> None:
        for _ in range(3):
            moved = False
            for c in table:
                was, best = table[c], (cost(), table[c])
                for v in grid:
                    table[c] = v
                    best = min(best, (cost(), v))
                table[c] = best[1]
                moved |= best[1] != was
            if not moved:
                break

    t0 = time.time()
    search(gain, np.arange(-6.0, 6.01, 1.0))
    search(gain, sorted({round(g + d, 2) for g in gain.values() for d in (-0.5, 0.0, 0.5)}))
    cost()
    out["種類ごとの音量"] = {**ear(x, render_midi(*R.result(), duration=dur), sr), "秒": time.time() - t0}
    g1 = dict(gain)
    search(wide, (0.5, 0.75, 1.0, 1.25, 1.5))
    search(gain, sorted({round(g + d, 2) for g in gain.values() for d in (-1.0, -0.5, 0.0, 0.5, 1.0)}))
    cost()
    out["種類ごとの音量と広がり"] = {**ear(x, render_midi(*R.result(), duration=dur), sr), "秒": time.time() - t0}
    near = {}
    Q = Free(x, kit, sr, onset=1.0)
    near["今"] = free(Q, first, False, False)
    for name, lv, sd in (("大きさだけ", True, False), ("音だけ", False, True), ("別々に", True, True)):
        near[name] = free(Q, first, lv, sd)
    t0 = time.time()
    R.load([Item(*f) for f in first])
    R.grid = None
    for w in (0.0, 1.0):
        R.onset = w
        refit_levels(R)
    out["1 打ずつ"] = {**ear(x, render_midi(*R.result(), duration=dur), sr), "秒": time.time() - t0}
    near["1 打ずつ（いまの約束）"] = R.distance(0, R.T)
    return Path(path).parent.name, out, g1, wide, near


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else None
    F = [str(p) for (t, m), p in sorted(files().items()) if m == METHOD]
    res = pmap(one, F[:: max(len(F) // n, 1)][:n] if n else F)
    (WORK / "results" / "exp15_gain.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    v = lambda k, m: np.array([r[1][k][m] for r in res])  # noqa: E731
    print(f"{len(res)} 曲")
    for k in res[0][1]:
        print(f"{k:14s} " + " ".join(f"{m} {v(k, m).mean():.4f}" for m in MEASURES) + f" | 今 より良い曲 耳 {(v(k, '耳') < v('今', '耳')).sum()}・stft {(v(k, 'stft') < v('今', 'stft')).sum()} | {v(k, '秒').mean():.0f} 秒")
    for name, i in (("音量", 2), ("広がり", 3)):
        print(f"選ばれた{name}: " + "  ".join(f"{c} 中央 {np.median([r[i][c] for r in res if c in r[i]]):+.2f}（{np.min([r[i][c] for r in res if c in r[i]]):+.1f}〜{np.max([r[i][c] for r in res if c in r[i]]):+.1f}）"
                                              for c in ("kick", "snare", "hihat", "tom", "cymbal") if any(c in r[i] for r in res)))
    print("何が効いているか（近似の値。耳）: " + "  ".join(f"{k} {np.mean([r[4][k] for r in res]):.4f}" for k in res[0][4]))
