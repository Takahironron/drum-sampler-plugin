#!/usr/bin/env python3
"""実験 1-0: 物差しの「床」。聞いて同じはずの 2 つの音で、距離がいくつになるか。

- 同じスペクトルの独立な雑音どうし（計算で出る床: 対数振幅の差の平均 ln 2 = 0.693、スペクトル収束 0.655、合計 1.35）
- 減衰する雑音（ハイハットのまね）を 8 分音符で並べたもの。2 本の違いは、雑音の種だけ
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier import common  # noqa: E402,F401
from frontier.percept import compare  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.metrics import multi_resolution_stft_distance as D  # noqa: E402

SR = 44100


def hats(seed, sec=10.0, step=0.2, decay=0.03):
    rng = np.random.default_rng(seed)
    x = np.zeros(int(sec * SR))
    n = int(0.18 * SR)
    env = np.exp(-np.arange(n) / SR / decay)
    for t in np.arange(0.05, sec - 0.3, step):
        s = int(t * SR)
        x[s : s + n] += env * rng.standard_normal(n) * 0.1
    return x


def main():
    a, b = (np.random.default_rng(s).standard_normal(SR * 10) * 0.05 for s in (1, 2))
    rows = [("同じ音", hats(1), hats(1)), ("定常の白色雑音（種だけ違う）", a, b), ("減衰する雑音の並び（種だけ違う）", hats(1), hats(2))]
    x = hats(1)
    quiet = x * 10 ** (-3 / 20)
    rows.append(("減衰する雑音（同じ波形、音量だけ -3 dB）", x, quiet))
    miss = hats(2)
    miss[int(1.0 * SR) : int(1.25 * SR)] = 0  # 48 打のうち 1 打を抜く
    rows.append(("減衰する雑音（種違い、49 打のうち 1〜2 打を抜く）", x, miss))
    for name, p, q in rows:
        t0 = time.time()
        d = D(p, q)
        t1 = time.time()
        c = compare(p, q, SR, gain="none")
        print(f"{name:32s} STFT {d['total']:.3f}（収束 {d['spectral_convergence']:.3f}、対数 {d['log_magnitude']:.3f}）  "
              f"聞こえ {c['loudness']:.3f}  抜け {c['missing']:.3f}  余分 {c['extra']:.3f}   ({t1 - t0:.1f} 秒 / {time.time() - t1:.1f} 秒)")


if __name__ == "__main__":
    main()
