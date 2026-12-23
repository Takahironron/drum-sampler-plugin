"""聞こえに寄せた距離（実験用の物差し）。numpy と scipy だけで動く。

いまの物差し（`drumeval.metrics.multi_resolution_stft_distance`）は、STFT の 1 点ずつを比べる。シンバル、ハイハット、響き線のような
雑音の音は、同じ太鼓を同じ強さで 2 回叩いただけで 1 点ずつの値が変わるので、距離が大きく出る（`exp1_floor.py`）。耳は、そこまで細かい
点の値を聞き分けない。ここでは、次の順に、耳の粗さまで均してから比べる。

1. 帯域: ERB（聴覚フィルタの幅）ごとのパワー。低い帯域は長い窓、高い帯域は短い窓（roex 型の重み。Glasberg & Moore 1990 の ERB の式）。
2. 時間: 聴覚の時間窓に近い、前が短く後ろが長い重みで均す（順向マスキングの代わり）。
3. 大きさ: 最小可聴値（Terhardt の式）より下は 0、上はパワーの 0.23 乗（Zwicker の比ラウドネスの形）。
4. 差: 1 点ごとの差の絶対値の和 ÷ 2 つの音の大きさの平均の和（0 = 同じ。1 に近いほど、鳴っている所が違う）。

もう 1 つの組は、立ち上がり（音が急に大きくなった所）だけを見る: 元にあって再現に無い立ち上がり（抜け）と、再現にだけある立ち上がり（余分）。
時刻のずれは ±15 ms まで許す。

再生の音の大きさは分からないので、元の音の大きい所（10 ms ごとの RMS の上位 5%）が `level_db_spl` で鳴ると仮定する。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.fft import rfft
from scipy.ndimage import maximum_filter1d


@dataclass(frozen=True)
class EarConfig:
    f_min: float = 40.0
    f_max: float = 16000.0
    band_step_erb: float = 1.0
    hop_sec: float = 0.005
    level_db_spl: float = 80.0  # 元の音の大きい所（10 ms の RMS の上位 5%）を、この音圧とみなす
    tau_fast: float = 0.008  # 時間窓の後ろ側（速い成分）
    tau_slow: float = 0.040  # 時間窓の後ろ側（遅い成分）
    slow_weight: float = 0.02
    exponent: float = 0.23
    smooth_sec: float = 0.030  # 距離を取る前に、比ラウドネスを均す長さ（雑音の揺れを消す。0 で均さない）
    onset_lag_sec: float = 0.010  # 立ち上がり: この時間の前後の差
    onset_tolerance_sec: float = 0.015  # 立ち上がりの時刻のずれを許す幅（±）


def erb_number(f: np.ndarray | float) -> np.ndarray:
    return 21.4 * np.log10(1.0 + 0.00437 * np.asarray(f, dtype=float))


def erb_to_hz(e: np.ndarray | float) -> np.ndarray:
    return (10.0 ** (np.asarray(e, dtype=float) / 21.4) - 1.0) / 0.00437


def erb_width(f: np.ndarray | float) -> np.ndarray:
    return 24.7 * (0.00437 * np.asarray(f, dtype=float) + 1.0)


def threshold_in_quiet_db(f: np.ndarray) -> np.ndarray:
    """最小可聴値（dB SPL。Terhardt 1979 の式）。"""
    k = np.asarray(f, dtype=float) / 1000.0
    return 3.64 * k**-0.8 - 6.5 * np.exp(-0.6 * (k - 3.3) ** 2) + 1e-3 * k**4


def frame_sec(cfg: EarConfig, sr: int) -> float:
    """1 コマの本当の長さ（秒）。44.1 kHz では 5 ms ちょうどではなく、220 サンプル（4.989 ms）になる。時刻とコマの換算には、これを使う。"""
    return int(round(cfg.hop_sec * sr)) / sr


def band_centers(cfg: EarConfig, sr: int) -> np.ndarray:
    top = min(cfg.f_max, sr / 2 * 0.95)
    return erb_to_hz(np.arange(erb_number(cfg.f_min), erb_number(top) + 1e-9, cfg.band_step_erb))


def _fft_size_for(fc: float, sr: int) -> int:
    """帯域の中心 → 窓の長さ（44.1 kHz で、500 Hz 未満 2048、2.5 kHz 未満 1024、それより上 512）。"""
    base = 2048 if fc < 500.0 else 1024 if fc < 2500.0 else 512
    return int(2 ** round(np.log2(base * sr / 44100.0)))


@lru_cache(maxsize=16)
def _band_weights(sr: int, cfg: EarConfig) -> tuple[tuple[int, np.ndarray, np.ndarray], ...]:
    """窓の長さごとに（窓の長さ, 帯域の番号, 重み [帯域, 周波数]）。重みは roex 型。"""
    fc = band_centers(cfg, sr)
    sizes = np.array([_fft_size_for(f, sr) for f in fc])
    out = []
    for n in sorted(set(sizes.tolist()), reverse=True):
        idx = np.flatnonzero(sizes == n)
        f = np.fft.rfftfreq(n, 1.0 / sr)
        g = np.abs(f[None, :] - fc[idx, None]) / fc[idx, None]
        p = (4.0 * fc[idx] / erb_width(fc[idx]))[:, None]
        w = (1.0 + p * g) * np.exp(-p * g)
        w[:, 0] = 0.0
        out.append((n, idx, w))
    return tuple(out)


def excitation(x: np.ndarray, sr: int, cfg: EarConfig = EarConfig(), dtype=np.float64) -> np.ndarray:
    """帯域ごとのパワー（興奮パターン）[帯域, 時間]。時間は `hop_sec` 刻み。大きさは、元の信号の二乗平均と同じ単位。

    `dtype=np.float32` は、キットの音を何千回も測るとき用（倍ほど速い。値は 6 桁ほど同じ）。
    """
    x = np.asarray(x, dtype=dtype).ravel()
    hop = int(round(cfg.hop_sec * sr))
    n_frames = x.size // hop + 1
    n_bands = band_centers(cfg, sr).size
    out = np.zeros((n_bands, n_frames))
    for n, idx, w in _band_weights(sr, cfg):
        win = np.hanning(n + 1)[:-1].astype(dtype)
        w = w.astype(dtype)
        scale = 2.0 / (n * float(np.sum(win.astype(np.float64) ** 2)))
        pad = np.concatenate([np.zeros(n // 2, dtype), x, np.zeros(n, dtype)])
        frames = np.lib.stride_tricks.sliding_window_view(pad, n)[::hop][:n_frames]
        for a in range(0, n_frames, 4096):  # 長い曲でもメモリを使いすぎないように分けて計算する
            Z = rfft(frames[a : a + 4096] * win, axis=1)
            out[idx, a : a + Z.shape[0]] = (w @ (Z.real**2 + Z.imag**2).T) * scale
    return out


def temporal_window(e: np.ndarray, cfg: EarConfig) -> np.ndarray:
    """時間方向に、後ろの長い重みで均す（速い成分と遅い成分の 2 つの指数の和。和は 1）。"""
    from scipy.signal import lfilter

    out = np.zeros_like(e)
    for tau, weight in ((cfg.tau_fast, 1.0 - cfg.slow_weight), (cfg.tau_slow, cfg.slow_weight)):
        a = np.exp(-cfg.hop_sec / tau)
        out += weight * lfilter([1.0 - a], [1.0, -a], e, axis=1)
    return out


def reference_gain(x: np.ndarray, sr: int, cfg: EarConfig = EarConfig()) -> float:
    """元の音の大きい所（10 ms の RMS の上位 5%）が `level_db_spl` になる、パワーの倍率（基準は 20 µPa ＝ 1）。"""
    x = np.asarray(x, dtype=np.float64).ravel()
    h = max(int(0.01 * sr), 1)
    n = x.size // h
    rms2 = np.mean(x[: n * h].reshape(n, h) ** 2, axis=1) if n else np.array([np.mean(x**2)])
    return 10.0 ** (cfg.level_db_spl / 10.0) / (float(np.percentile(rms2, 95.0)) + 1e-20)


def specific_loudness(e: np.ndarray, sr: int, cfg: EarConfig = EarConfig()) -> np.ndarray:
    """興奮パターン（パワー。基準は 20 µPa）→ 比ラウドネス（Zwicker の形。最小可聴値の所で 0）。"""
    tq = 10.0 ** (threshold_in_quiet_db(band_centers(cfg, sr)) / 10.0)[:, None]
    n = 0.08 * tq**cfg.exponent * ((0.5 + 0.5 * np.maximum(e, 0.0) / tq) ** cfg.exponent - 1.0)
    return np.maximum(n, 0.0)


def _smooth(a: np.ndarray, sec: float, cfg: EarConfig) -> np.ndarray:
    k = int(round(sec / cfg.hop_sec))
    if k <= 1:
        return a
    w = np.hanning(k + 2)[1:-1]
    w /= w.sum()
    pad = np.pad(a, ((0, 0), (k, k)))
    f = np.fft.rfft(pad, axis=1) * np.fft.rfft(w, pad.shape[1])[None, :]
    y = np.fft.irfft(f, pad.shape[1], axis=1)
    lag = (w.size - 1) // 2
    return y[:, k + lag : k + lag + a.shape[1]]


def robust_gain(ex: np.ndarray, ey: np.ndarray) -> float:
    """再現の音量を元に合わせるパワーの倍率: 元の大きい所（上位 20% の点）での、比の中央値。

    全体の RMS で合わせると、打が抜けた分だけ残りの打が持ち上がり、抜けが「全体の音量の違い」に化ける。中央値なら動かない。
    """
    t = np.percentile(ex, 80.0)
    sel = (ex > t) & (ey > t * 1e-3)
    if not np.any(sel):
        return 1.0
    return float(np.exp(np.median(np.log(ex[sel]) - np.log(ey[sel]))))


def onset_flux(n: np.ndarray, cfg: EarConfig) -> np.ndarray:
    """立ち上がり: `onset_lag_sec` の前後の比ラウドネスの増え分（減った所は 0）。"""
    lag = max(int(round(cfg.onset_lag_sec / cfg.hop_sec)), 1)
    d = np.zeros_like(n)
    d[:, lag:] = n[:, lag:] - n[:, :-lag]
    return np.maximum(d, 0.0)


def loudness_maps(x: np.ndarray, y: np.ndarray, sr: int, cfg: EarConfig = EarConfig(), gain: str = "robust") -> tuple[np.ndarray, ...]:
    """元 `x` と再現 `y` の比ラウドネス [帯域, 時間]。返り値: (元, 再現, 均した元, 均した再現)。音量は `gain` の決め方でそろえる。"""
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    ref = reference_gain(x, sr, cfg)
    ex, ey = excitation(x, sr, cfg) * ref, excitation(y, sr, cfg) * ref
    if gain == "robust":
        ey = ey * robust_gain(ex, ey)
    elif gain == "rms":
        ey = ey * (np.mean(x**2) + 1e-20) / (np.mean(y**2) + 1e-20)
    nx = specific_loudness(temporal_window(ex, cfg), sr, cfg)
    ny = specific_loudness(temporal_window(ey, cfg), sr, cfg)
    return nx, ny, _smooth(nx, cfg.smooth_sec, cfg), _smooth(ny, cfg.smooth_sec, cfg)


def compare(x: np.ndarray, y: np.ndarray, sr: int, cfg: EarConfig = EarConfig(), gain: str = "robust", per_band: bool = False) -> dict:
    """元 `x` と再現 `y` の、聞こえの距離。返り値（どれも 0 が「同じ」）:

    - `loudness`: 比ラウドネスの差（均した後）÷ 2 つの音の大きさの平均。音色・音量・余韻・抜け・余分の全部が入る。
    - `less`／`more`: そのうち、再現が足りない分／多い分。
    - `missing`: 元の立ち上がりのうち、再現に無い分の割合。`extra`: 再現の立ち上がりのうち、元に無い分（元の立ち上がりの和に対する割合）。
    """
    nx, ny, sx, sy = loudness_maps(x, y, sr, cfg, gain)
    total = 0.5 * float(sx.sum() + sy.sum()) + 1e-12
    d = sy - sx
    out = {
        "loudness": float(np.abs(d).sum()) / total,
        "less": float(np.maximum(-d, 0.0).sum()) / total,
        "more": float(np.maximum(d, 0.0).sum()) / total,
    }
    fx, fy = onset_flux(nx, cfg), onset_flux(ny, cfg)
    w = 2 * int(round(cfg.onset_tolerance_sec / cfg.hop_sec)) + 1
    base = float(fx.sum()) + 1e-12
    out["missing"] = float(np.maximum(fx - maximum_filter1d(fy, w, axis=1), 0.0).sum()) / base
    out["extra"] = float(np.maximum(fy - maximum_filter1d(fx, w, axis=1), 0.0).sum()) / base
    out["onset"] = out["missing"] + out["extra"]
    if per_band:
        out["band_loudness"] = np.abs(d).sum(axis=1) / total
        out["band_signed"] = d.sum(axis=1) / total
        out["bands_hz"] = band_centers(cfg, sr)
    return out


def hit_audibility(mix: np.ndarray, parts: dict[str, np.ndarray], hits, sr: int, cfg: EarConfig = EarConfig(), window_sec: float = 0.15,
                   gain_ref: float | None = None) -> np.ndarray:
    """各打が、混ざった音の中でどれだけ聞こえるか: その打を消したときに減る大きさ（比ラウドネスの和 × 秒）。

    `parts` は種類 → そのパートだけの音（本当のパートか、分けた音）。打の区間（打点の 5 ms 前から、同じ種類の次の打か `window_sec` まで）で、
    混ざった音の興奮パターンから、そのパートの分を引いたときと比べる。他の音に隠れている打は 0 に近い。
    """
    ref = reference_gain(mix, sr, cfg) if gain_ref is None else gain_ref
    dt = frame_sec(cfg, sr)
    e_mix = temporal_window(excitation(mix, sr, cfg) * ref, cfg)
    n_mix = specific_loudness(e_mix, sr, cfg)
    out = np.zeros(len(hits))
    by_cls: dict[str, list[int]] = {}
    for i, h in enumerate(hits):
        by_cls.setdefault(h.cls, []).append(i)
    for cls, idx in by_cls.items():
        if cls not in parts:
            continue
        e_part = temporal_window(excitation(parts[cls], sr, cfg) * ref, cfg)
        n_without = specific_loudness(np.maximum(e_mix[:, : e_part.shape[1]] - e_part, 0.0), sr, cfg)
        gain = np.maximum(n_mix[:, : n_without.shape[1]] - n_without, 0.0).sum(axis=0) * dt
        cum = np.concatenate([[0.0], np.cumsum(gain)])
        idx = sorted(idx, key=lambda i: hits[i].time)
        for k, i in enumerate(idx):
            end = hits[i].time + window_sec
            if k + 1 < len(idx):
                end = min(end, max(hits[idx[k + 1]].time - 0.005, hits[i].time + 0.01))
            a = min(max(int(round((hits[i].time - 0.005) / dt)), 0), gain.size)
            b = min(max(int(round(end / dt)), a + 1), gain.size)
            out[i] = cum[b] - cum[min(a, b)]
    return out
