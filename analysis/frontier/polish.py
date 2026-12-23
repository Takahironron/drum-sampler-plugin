"""キットの音の磨き直し（実験用）: 曲の中で、同じ音が何回も鳴っていることを使って、混ざった他の音と、足りない分を直す。

キットの音 1 つは、曲の中の何打にも使われる。その音を置いた全部の場所で、「元の音 ÷ 鳴らした音」の比が、帯域と時刻（打の頭から）ごとに
同じ向きに外れていれば、それは音そのものの誤り（他の太鼓の混ざりは「多すぎ」、捨てた残差は「足りない」）。1 か所でしか外れていなければ、
そこで一緒に鳴っている他の音のせい。NMFD のひな形の更新と同じ考えだが、ひな形の代わりに、切り出した音そのもの（強さごと）を使い、
直すのは、なめらかな音量の倍率だけにする（波形の細かい所は、元の録音のまま）。

倍率 A[帯域, 時刻] は、乗法の更新（β ダイバージェンス。β = 0.5 は、大きさの感じ方に近い重み）で求め、1 に引き戻す（`prior`）。
"""

from __future__ import annotations

import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import gaussian_filter1d

from drumeval.extract import Kit, Layer

from .earrender import EarRenderer
from .percept import band_centers, erb_number, excitation, temporal_window

N_FFT, HOP = 1024, 128


def apply_gain(a: np.ndarray, sr: int, G: np.ndarray, fc: np.ndarray, dt: float) -> np.ndarray:
    """音に、帯域と時刻ごとの振幅の倍率 G [帯域, コマ]（コマの間隔 `dt` 秒）を掛ける（STFT）。"""
    win = np.sqrt(np.hanning(N_FFT + 1)[:-1])
    x = np.concatenate([np.zeros(N_FFT), a, np.zeros(N_FFT)])
    n = (x.size - N_FFT) // HOP + 1
    fr = np.lib.stride_tricks.sliding_window_view(x, N_FFT)[::HOP][:n]
    Z = rfft(fr * win, axis=1)
    t = (np.arange(n) * HOP + N_FFT / 2 - N_FFT) / sr / dt
    k = np.clip(t, 0, G.shape[1] - 1)
    k0 = np.floor(k).astype(int)
    k1 = np.minimum(k0 + 1, G.shape[1] - 1)
    g = G[:, k0] * (1 - (k - k0)) + G[:, k1] * (k - k0)  # [帯域, コマ]
    e = erb_number(np.maximum(np.fft.rfftfreq(N_FFT, 1.0 / sr), 1.0))
    ec = erb_number(fc)
    j = np.clip(np.searchsorted(ec, e) - 1, 0, ec.size - 2)
    u = np.clip((e - ec[j]) / (ec[j + 1] - ec[j]), 0.0, 1.0)
    g = g[j].T * (1 - u) + g[j + 1].T * u  # [コマ, 周波数]
    y = np.zeros(x.size + N_FFT)
    w = np.zeros(x.size + N_FFT)
    out = irfft(Z * g, N_FFT, axis=1) * win
    for m in range(n):
        y[m * HOP : m * HOP + N_FFT] += out[m]
        w[m * HOP : m * HOP + N_FFT] += win**2
    return (y / np.maximum(w, 1e-6))[N_FFT : N_FFT + a.size]


def polish(R: EarRenderer, iterations: int = 12, beta: float = 0.5, prior: float = 1.0, max_db: float = 9.0, min_db: float = -15.0,
           mask: np.ndarray | None = None, background: np.ndarray | None = None) -> tuple[Kit, dict]:
    """`R`（打を読み込んだもの）の、いまのキットの音を磨き直す。返り値: (新しいキット（各音のピークは前と同じ）, 倍率の表)。

    `mask`（コマごとの真偽）を渡すと、その区間だけで倍率を求める（別の区間で確かめるため）。
    `background`（波形）は、どの打のものでもない音（パート分けの残差）。渡すと、その分をキットの音に吸い込まない。
    """
    target = temporal_window(excitation(R.x, R.sr, R.cfg) * R.ref, R.cfg)
    w_t = np.ones(R.T) if mask is None else mask.astype(float)
    use: dict[tuple[str, int], list[tuple[int, np.ndarray]]] = {}
    for lst in R.items.values():
        on = [i for i in lst if i.on]
        for k, it in enumerate(on):
            c = it.cls
            j = int(np.argsort(np.abs(R.pools[c] - it.level), kind="stable")[0])
            use.setdefault((c, j), []).append(R.contribution(it, on[k + 1].time if k + 1 < len(on) else None))
    A = {key: np.ones((target.shape[0], max(P.shape[1] for _, P in v))) for key, v in use.items()}
    floor = 1e-6 * float(target.max())
    back = 0.0
    if background is not None:
        back = temporal_window(excitation(background[: R.x.size], R.sr, R.cfg) * R.ref, R.cfg)
        back = np.pad(back, ((0, 0), (0, max(R.T - back.shape[1], 0))))[:, : R.T]
    for _ in range(iterations):
        E = np.full((target.shape[0], R.T), floor) + back
        for key, v in use.items():
            for f0, P in v:
                a, b = max(f0, 0), min(f0 + P.shape[1], R.T)
                if b > a:
                    E[:, a:b] += P[:, a - f0 : b - f0] * A[key][:, a - f0 : b - f0]
        N = E ** (beta - 2.0) * (target + floor) * w_t[None]
        D = E ** (beta - 1.0) * w_t[None]
        for key, v in use.items():
            num, den = np.zeros_like(A[key]), np.zeros_like(A[key])
            for f0, P in v:
                a, b = max(f0, 0), min(f0 + P.shape[1], R.T)
                if b > a:
                    num[:, a - f0 : b - f0] += P[:, a - f0 : b - f0] * N[:, a:b]
                    den[:, a - f0 : b - f0] += P[:, a - f0 : b - f0] * D[:, a:b]
            # 近くの時刻（後ろほど広く）と、隣の帯域を合わせて数える（なめらかな倍率にする）
            num, den = (gaussian_filter1d(gaussian_filter1d(q, 2.0, axis=1, mode="nearest"), 0.7, axis=0, mode="nearest") for q in (num, den))
            p = prior * den.mean(axis=1, keepdims=True)  # 打の少ない音、鳴っていない所は、1 に引き戻す
            A[key] = np.clip(A[key] * (num + p / np.maximum(A[key], 1e-3)) / (den + p), 10 ** (min_db / 10), 10 ** (max_db / 10))
    fc = band_centers(R.cfg, R.sr)
    parts, info = {}, {}
    for c, layers in R.kit.parts.items():
        parts[c] = []
        flat = [(p, li, j) for li, l in enumerate(layers) for j, p in enumerate(l.peaks_db)]
        rank = {(li, j): r for r, (_, li, j) in enumerate(sorted(flat, key=lambda t: t[0]))}
        for li, l in enumerate(layers):
            new = Layer(l.vel_lo, l.vel_hi, [], list(l.source_times), list(l.peaks_db), list(l.features), list(l.confidences))
            for j, s in enumerate(l.samples):
                key = (c, rank[li, j])
                if key in A:
                    G = np.sqrt(A[key])
                    y = apply_gain(s, R.sr, G, fc, R.dt)
                    y *= (np.max(np.abs(s)) + 1e-12) / (np.max(np.abs(y)) + 1e-12)  # 大きさは前のまま。強さは、後で選び直す
                    info[key] = G
                    new.samples.append(y)
                else:
                    new.samples.append(s)
            parts[c].append(new)
    return Kit(R.kit.sr, parts, R.kit.feat_norm, R.kit.level_range), info

