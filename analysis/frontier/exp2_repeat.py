#!/usr/bin/env python3
"""実験 2-0: 同じ太鼓を近い強さで叩いた 2 つの録音は、波形としてどこまで同じか（帯域ごと）。

片方を、時刻（1/10 サンプルまで）と音量を合わせて引いたときの残り（dB）を測る。残りが −10 dB なら、もう片方の波形で 9 割が説明できる。
0 dB に近ければ、波形では何も説明できない（大きさだけで扱うしかない）。最小二乗や波形の引き算で、一打を解けるかの上限になる。
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import pmap  # noqa: E402
from frontier.takes import INSTRUMENTS, KITS, SR, bank  # noqa: E402

import numpy as np  # noqa: E402

PER_BAND_ALIGN = "--per-band-align" in sys.argv
BANDS = ((20, 200), (200, 1000), (1000, 4000), (4000, 10000), (10000, 20000))


def align(a, b):
    """b を a に合わせる: 相互相関の山を 1/10 サンプルまで（周波数領域でずらす）。返り値はずらした b。"""
    n = 2 ** int(np.ceil(np.log2(a.size + 256)))
    A, B = np.fft.rfft(a, n), np.fft.rfft(b, n)
    up = 10
    C = A * np.conj(B)
    cc = np.fft.irfft(np.concatenate([C, np.zeros(n * up // 2 + 1 - C.size, dtype=complex)]), n * up)
    lim = int(0.002 * SR * up)
    k = int(np.argmax(np.concatenate([cc[-lim:], cc[: lim + 1]]))) - lim
    w = np.exp(-2j * np.pi * np.arange(B.size) * (k / up) / n)
    return np.fft.irfft(B * w, n)[: a.size]


def residual_db(a, b, lo, hi, t0, t1):
    n = 2 ** int(np.ceil(np.log2(a.size)))
    f = np.fft.rfftfreq(n, 1 / SR)
    m = (f >= lo) & (f < hi)
    x, y = (np.fft.irfft(np.fft.rfft(z, n) * m, n)[: a.size] for z in (a, b))
    if PER_BAND_ALIGN:  # 帯域ごとに、時刻を合わせ直す（低い音に引かれて、高い帯域がずれていないか）
        y = align(x, y)
    x, y = x[int(t0 * SR) : int(t1 * SR)], y[int(t0 * SR) : int(t1 * SR)]
    e = float(np.dot(x, x))
    if e < 1e-12:
        return np.nan
    g = float(np.dot(x, y) / (np.dot(y, y) + 1e-20))
    return 10 * np.log10(max(float(np.sum((x - g * y) ** 2)), 1e-20) / e)


def one(arg):
    kit, inst = arg
    takes = bank(kit, inst)
    rows = []
    for i in range(10):
        for j in range(i + 1, min(i + 3, 10)):
            if takes[i].take == takes[j].take:
                continue
            n = int(0.5 * SR)
            a = np.pad(takes[i].audio[:n], (0, max(n - takes[i].audio.size, 0)))
            b = np.pad(takes[j].audio[:n], (0, max(n - takes[j].audio.size, 0)))
            b = align(a, b)
            rows.append([residual_db(a, b, lo, hi, 0.0, 0.06) for lo, hi in BANDS] + [residual_db(a, b, lo, hi, 0.06, 0.4) for lo, hi in BANDS])
    return inst, rows


if __name__ == "__main__":
    res = pmap(one, [(k, i) for k in KITS for i in INSTRUMENTS])
    print("近い強さの別の録音で引いた残り（dB、中央値）。左が頭の 60 ms、右がその後 0.4 秒まで")
    print(f"{'':14s}" + "".join(f"{f'{lo}-{hi}':>13s}" for lo, hi in BANDS) + "  |" + "".join(f"{f'{lo}-{hi}':>13s}" for lo, hi in BANDS) + "    組")
    for inst in INSTRUMENTS:
        r = np.array([x for i, rows in res if i == inst for x in rows])
        m = np.nanmedian(r, axis=0)
        print(f"{inst:14s}" + "".join(f"{v:13.1f}" for v in m[:5]) + "  |" + "".join(f"{v:13.1f}" for v in m[5:]) + f"  {len(r):5d}")
