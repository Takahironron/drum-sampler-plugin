"""途中で切れた一打の余韻を延ばす（実験用）。

切れた所より後ろを、次のどれかで作って、つなぐ。

- `decay`      帯域（ERB）ごとに、切れる手前の音量の下がり方を直線（dB）で近似し、その傾きで延ばした雑音（DAGA 2010 の「指数の減衰で延ばす」と
               同じ考え。周波数の細かい形は、切れる手前の平均のスペクトルから取る）
- `prior`      同じ。ただし、太鼓の余韻は後ろほどゆっくり下がるので、手前の傾きから後ろの傾きへの直し（種類と帯域ごとの 1 次式）を使う。
               直しの係数は、別のキットの、最後まで鳴っている音から求める（`fit_prior`）
- `prior+modal` 1 kHz より下は、減衰する正弦波の和（ESPRIT）に分けて、波形のまま延ばす（胴の鳴りは、決まった高さの減衰する正弦波なので）
- `donor`      同じ種類の、もっと長く鳴っている別の打から、後ろを借りる（つなぎ目の帯域ごとの音量を合わせる）
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .percept import EarConfig, band_centers, erb_number

N_FFT, HOP = 1024, 256


@dataclass(frozen=True)
class SlopePrior:
    """手前の傾き（dB/秒）→ 後ろの傾き: late = a + b · early（帯域ごと）。"""

    a: np.ndarray
    b: np.ndarray


def _bands(sr: int) -> tuple[np.ndarray, np.ndarray]:
    """STFT の各点が、どの ERB 帯域に入るか。返り値: (帯域の番号 [周波数], 帯域の中心)。"""
    fc = band_centers(EarConfig(), sr)
    f = np.fft.rfftfreq(N_FFT, 1.0 / sr)
    idx = np.clip(np.round(erb_number(np.maximum(f, 1.0)) - erb_number(fc[0])).astype(int), 0, fc.size - 1)
    return idx, fc


def _frames(x: np.ndarray, a: int, b: int) -> np.ndarray:
    """x[a:b] に収まる窓の STFT（[コマ, 周波数]）。"""
    if b - a < N_FFT:
        a = max(b - N_FFT, 0)
    seg = x[a:b]
    if seg.size < N_FFT:
        seg = np.pad(seg, (N_FFT - seg.size, 0))
    win = np.hanning(N_FFT + 1)[:-1]
    fr = np.lib.stride_tricks.sliding_window_view(seg, N_FFT)
    start = (seg.size - N_FFT) % HOP
    return np.fft.rfft(fr[start::HOP] * win, axis=1)


def band_levels(x: np.ndarray, sr: int, a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
    """帯域ごとの音量（dB）[コマ, 帯域] と、各コマの中心の時刻（秒、x の頭から）。"""
    idx, fc = _bands(sr)
    Z = np.abs(_frames(x, a, b)) ** 2
    E = np.zeros((Z.shape[0], fc.size))
    for k in range(fc.size):
        m = idx == k
        E[:, k] = Z[:, m].sum(axis=1) if np.any(m) else 0.0
    n = Z.shape[0]
    t = (b - N_FFT / 2 - HOP * np.arange(n)[::-1]) / sr
    return 10.0 * np.log10(E + 1e-14), t


def _fit_slopes(L: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """帯域ごとに直線を当てはめる（後ろのコマほど重い）。返り値: (傾き dB/秒, 最後のコマの時刻での高さ)。隣の帯域と 1/4 ずつ均す。"""
    w = np.linspace(0.3, 1.0, t.size)
    tm = np.sum(w * t) / w.sum()
    Lm = (w[:, None] * L).sum(axis=0) / w.sum()
    den = float(np.sum(w * (t - tm) ** 2)) + 1e-12
    s = (w[:, None] * (t - tm)[:, None] * (L - Lm)).sum(axis=0) / den if t.size >= 3 else np.full(L.shape[1], -60.0)
    p = np.pad(s, 1, mode="edge")
    s = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
    return s, Lm + s * (t[-1] - tm)


def early_slopes(x: np.ndarray, sr: int, cut: int, head: int) -> tuple[np.ndarray, np.ndarray]:
    """切れる所の手前（頭の 15 ms を除き、最大 0.25 秒）の、帯域ごとの傾きと、切れる所での高さ（dB）。"""
    a = max(head + int(0.015 * sr), cut - int(0.25 * sr))
    if cut - a < N_FFT + 2 * HOP:  # 手前が短すぎるときは、頭から使う
        a = max(cut - (N_FFT + 2 * HOP), 0)
    L, t = band_levels(x, sr, a, cut)
    s, end = _fit_slopes(L, t)
    return s, end + s * (cut / sr - t[-1])


def late_slopes(x: np.ndarray, sr: int, cut: int) -> np.ndarray | None:
    """本当の余韻の、切れた所から 0.6 秒までの帯域ごとの傾き（直しの係数を求める用）。雑音の床まで下がった所は使わない。"""
    b = min(cut + int(0.6 * sr), x.size)
    if b - cut < N_FFT + 3 * HOP:
        return None
    L, t = band_levels(x, sr, cut, b)
    floor = L.min(axis=0) + 3.0
    out = np.zeros(L.shape[1])
    for k in range(L.shape[1]):
        ok = L[:, k] > max(floor[k], -110.0)
        if ok.sum() >= 3:
            out[k] = np.polyfit(t[ok], L[ok, k], 1)[0]
        else:
            out[k] = np.nan
    return out


def fit_prior(pairs: list[tuple[np.ndarray, np.ndarray]]) -> SlopePrior:
    """(手前の傾き, 後ろの傾き) の組から、帯域ごとの 1 次式を求める（傾きが急になる向きへは直さない。リッジで縮める）。"""
    E = np.array([p[0] for p in pairs])
    Q = np.array([p[1] for p in pairs])
    n = E.shape[1]
    a, b = np.zeros(n), np.ones(n)
    for k in range(n):
        lo, hi = max(k - 2, 0), min(k + 3, n)  # 前後 2 帯域も一緒に使う
        e, q = E[:, lo:hi].ravel(), Q[:, lo:hi].ravel()
        ok = np.isfinite(e) & np.isfinite(q)
        if ok.sum() < 8:
            a[k], b[k] = 0.0, 0.5
            continue
        e, q = np.clip(e[ok], -600, 0), np.clip(q[ok], -600, 0)
        em, qm = e.mean(), q.mean()
        b[k] = float(np.sum((e - em) * (q - qm)) / (np.sum((e - em) ** 2) + 50.0 * e.size))
        a[k] = float(qm - b[k] * em)
    return SlopePrior(a, b)


def _synth_noise(x: np.ndarray, sr: int, cut: int, n_out: int, slope: np.ndarray, end_db: np.ndarray, rng: np.random.Generator,
                 overlap: int) -> np.ndarray:
    """切れる手前のスペクトルの形を保ち、帯域ごとの傾きで下がる雑音。長さ `overlap + n_out`、時刻 `cut − overlap` から。"""
    idx, _ = _bands(sr)
    tail = _frames(x, max(cut - (N_FFT + 3 * HOP), 0), cut)
    P = np.mean(np.abs(tail) ** 2, axis=0) + 1e-16
    E = np.zeros(slope.size)
    for k in range(slope.size):
        m = idx == k
        E[k] = P[m].sum() if np.any(m) else 1.0
    shape = P / E[idx]  # 帯域の中での配分（和が 1）
    n_frames = (overlap + n_out) // HOP + 6
    t = (np.arange(n_frames) * HOP - 2 * HOP - overlap) / sr  # 切れた所からの時刻（コマの中心）
    lev = end_db[None, :] + np.clip(slope, -900.0, -2.0)[None, :] * t[:, None]
    mag = np.sqrt(10.0 ** (lev / 10.0)[:, idx] * shape[None, :])
    ph = rng.uniform(0, 2 * np.pi, mag.shape)
    win = np.hanning(N_FFT + 1)[:-1]
    y = np.zeros(n_frames * HOP + N_FFT)
    fr = np.fft.irfft(mag * np.exp(1j * ph), N_FFT, axis=1) * win
    for m in range(n_frames):
        y[m * HOP : m * HOP + N_FFT] += fr[m]
    # 乱数の位相どうしは無相関なので、出てくる音の 2 乗平均は「1 コマの 2 乗平均 × 窓の 2 乗の重なり」。元の音と同じ大きさになるように割り戻す
    y *= np.sqrt(N_FFT * HOP) / np.sum(win**2)
    s = N_FFT // 2 + 2 * HOP  # 中心が t = −overlap になる位置
    return y[s : s + overlap + n_out]


def esprit(x: np.ndarray, max_order: int = 48, drop_db: float = 45.0) -> tuple[np.ndarray, np.ndarray]:
    """減衰する正弦波の和への分解（ESPRIT）。返り値: (極 z, 複素の振幅。x[n] ≈ Σ amp · z^n)。

    Hankel 行列の特異値が、最大から `drop_db` 下がる所までを信号とみなす（`max_order` まで）。
    """
    n = x.size
    L = min(n // 2, 400)
    H = np.lib.stride_tricks.sliding_window_view(x, n - L)  # [L+1, n-L]
    U, sv, _ = np.linalg.svd(H, full_matrices=False)
    r = int(min(max(np.sum(sv > sv[0] * 10.0 ** (-drop_db / 20.0)), 2), max_order, U.shape[1] - 1))
    phi = np.linalg.lstsq(U[:-1, :r], U[1:, :r], rcond=None)[0]
    z = np.linalg.eigvals(phi)
    z = z[(np.abs(z) > 0.3) & (np.abs(z) < 1.02)]
    if z.size == 0:
        return np.zeros(0, complex), np.zeros(0, complex)
    # 減衰しない極は、残響時間 4 秒の所まで内側へ入れる
    lim = 10.0 ** (-3.0 / (4.0 * 4000.0))
    z = np.where(np.abs(z) > lim, z / np.abs(z) * lim, z)
    k = np.arange(n)
    V = np.exp(np.log(z)[None, :] * k[:, None])
    w = 10.0 ** (np.linspace(-20.0, 0.0, n) / 20.0) / (10.0 ** (np.log10(np.abs(x) ** 2 + np.mean(x**2) * 1e-3) / 2.0).max() + 1e-12)
    amp = np.linalg.lstsq(V * w[:, None], x * w, rcond=1e-6)[0]  # つなぎ目に近い所ほど、よく合わせる
    return z, amp


def _modal_low(x: np.ndarray, sr: int, cut: int, head: int, n_out: int, overlap: int, fc: float = 1000.0) -> np.ndarray:
    """fc より下を、間引いて、減衰する正弦波の和で延ばす。返り値は時刻 `cut − overlap` から。"""
    from scipy.signal import resample_poly

    q = int(sr // 4000)
    a = max(head + int(0.010 * sr), cut - int(0.35 * sr))
    if cut - a < q * 80:
        a = max(cut - q * 80, 0)
    seg = x[a:cut]
    pad = 32 * q  # 切れ目でフィルタの裾が欠けないように、後ろを点対称に折り返して足してから間引く
    pad = min(pad, seg.size - 1)
    low = resample_poly(np.concatenate([seg, 2.0 * seg[-1] - seg[-2 : -pad - 2 : -1]]), 1, q, window=("kaiser", 8.0))[: seg.size // q]
    use = low[: max(low.size - 6, 16)]  # 折り返しの影響が残る最後の 6 点（1.5 ms）は使わない
    z, amp = esprit(use)
    if z.size == 0:
        return np.zeros(overlap + n_out)
    t = (np.arange(overlap + n_out) + seg.size - overlap) / q  # 間引いた側の番号（小数）
    f = np.angle(z) * sr / q / (2 * np.pi)
    keep = np.abs(f) < fc
    y = np.zeros(t.size)
    for zz, aa in zip(z[keep], amp[keep]):
        y += np.real(aa * np.exp(np.log(zz) * t))
    return y


def _highpass(y: np.ndarray, sr: int, fc: float) -> np.ndarray:
    from scipy.signal import firwin, lfilter

    taps = firwin(511, fc, fs=sr, pass_zero=False)
    return lfilter(taps, [1.0], np.concatenate([y, np.zeros(255)]))[255:]


def extend(x: np.ndarray, sr: int, cut: int, n_out: int, method: str, rng: np.random.Generator, head: int = 0,
           prior: SlopePrior | None = None, donor: np.ndarray | None = None, donor_cut: int | None = None) -> np.ndarray:
    """x の `cut` より前を使い、その後ろ `n_out` サンプルを作ってつないだ音を返す（長さ cut + n_out）。"""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros(cut + n_out)
    out[:cut] = x[:cut]
    if method == "cut":
        k = min(int(0.010 * sr), cut)
        out[cut - k : cut] *= np.linspace(1.0, 0.0, k)
        return out
    overlap = min(int(0.012 * sr), cut // 3)
    if method == "donor":
        assert donor is not None
        dc = cut if donor_cut is None else donor_cut
        # つなぎ目の手前 30〜60 ms の帯域ごとの音量の差を、借りる側の余韻に掛ける
        idx, fc = _bands(sr)
        w = N_FFT + 3 * HOP
        La = 10 * np.log10(np.mean(10 ** (band_levels(x, sr, max(cut - w, 0), cut)[0] / 10), axis=0))
        Ld = 10 * np.log10(np.mean(10 ** (band_levels(donor, sr, max(dc - w, 0), dc)[0] / 10), axis=0))
        g = np.clip(La - Ld, -30.0, 30.0)
        p = np.pad(g, 1, mode="edge")
        g = 0.25 * p[:-2] + 0.5 * p[1:-1] + 0.25 * p[2:]
        seg = donor[dc - overlap : dc + n_out]
        seg = np.pad(seg, (0, overlap + n_out - seg.size))
        n = 2 ** int(np.ceil(np.log2(seg.size + 4096)))
        f = np.fft.rfftfreq(n, 1.0 / sr)
        gain = 10.0 ** (np.interp(erb_number(np.maximum(f, 1.0)), erb_number(fc), g) / 20.0)
        ext = np.fft.irfft(np.fft.rfft(seg, n) * gain, n)[: overlap + n_out]
    else:
        s, end = early_slopes(x, sr, cut, head)
        if method.startswith("prior"):
            assert prior is not None
            # 手前の傾きのまま始めて、すぐに後ろの傾きへ移る代わりに、後ろの傾きだけを使う（切れた所の高さは同じ）
            s = np.minimum(np.maximum(prior.a + prior.b * np.clip(s, -600.0, 0.0), np.clip(s, -600.0, 0.0)), -3.0)
        ext = _synth_noise(x, sr, cut, n_out, s, end, rng, overlap)
        if method.endswith("+modal"):
            ext = _highpass(ext, sr, 1000.0) + _modal_low(x, sr, cut, head, n_out, overlap)
    k = np.arange(overlap) / overlap
    out[cut - overlap : cut] = out[cut - overlap : cut] * np.cos(0.5 * np.pi * k) + ext[:overlap] * np.sin(0.5 * np.pi * k)
    out[cut:] = ext[overlap:]
    m = min(int(0.02 * sr), n_out)
    out[-m:] *= np.linspace(1.0, 0.0, m)
    return out
