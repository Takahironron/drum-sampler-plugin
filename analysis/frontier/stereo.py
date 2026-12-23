"""ステレオの再現の、共通の道具（実験用）。

いまの解析は、左右の平均から始まる。ここでは、採譜・パート分け・キットの選び方・強さは、いまのまま（左右の平均で計算したもの）使い、同じマスクを
左の音と右の音に掛けて、キットの同じ席の音を、左右の 2 本で切り出す。マスクを掛けるのも切り出すのも足し算と掛け算だけなので、できた左右の音の平均は、
いまのモノラルの音と同じになる（音の選ばれ方も、大きさも変わらない）。
"""

from __future__ import annotations

import numpy as np

from drumeval.extract import Kit, Layer, cut_segments_from_parts
from drumeval.labels import COARSE_CLASSES, Hit, to_coarse
from drumeval.nmfd import _istft, _stft, compute_masks, config_for, parts_for_hits

from .earrender import base_class
from .kits import masks_to_parts
from .notes import render_notes
from .percept import EarConfig, _smooth, excitation, reference_gain, specific_loudness, temporal_window

GAP_SEC = 0.25
TRY_DB = (-12.0, -6.0, -3.0, -1.5, -0.75, 0.75, 1.5, 3.0, 6.0)


def joined(X: np.ndarray, sr: int) -> np.ndarray:
    """左の後ろに、間を空けて、右をつなぐ。"""
    return np.concatenate([X[:, 0], np.zeros(int(GAP_SEC * sr)), X[:, 1]])


def note_sounds(hits: list[Hit], kit: Kit, dur: float) -> dict[str, np.ndarray]:
    """ノートごとの音（全部を足すと `render_notes` と同じ）。止め合いは、ほかのノートの打も見るので、ほかの音を無音に替えて鳴らす。"""
    out = {}
    for n in kit.parts:
        parts = {m: layers if m == n else [Layer(l.vel_lo, l.vel_hi, [np.zeros_like(a) for a in l.samples], l.source_times, l.peaks_db, l.features, l.confidences)
                                           for l in layers] for m, layers in kit.parts.items()}
        out[n] = render_notes(hits, Kit(kit.sr, parts, kit.feat_norm, kit.level_range), dur)
    return out


def fit_gains(X: np.ndarray, sounds: dict[str, np.ndarray], sr: int, group=base_class, rounds: int = 3) -> dict[str, tuple[float, float]]:
    """グループ（種類か、ノート）ごとの、左右の倍率（振幅）。左右のそれぞれで、聞こえの差が減るように 1 つずつ動かす。"""
    cfg = EarConfig()
    ref = reference_gain(joined(X, sr), sr, cfg)
    pow_of = lambda x: temporal_window(excitation(x, sr, cfg) * ref, cfg)  # noqa: E731
    loud = lambda e: _smooth(specific_loudness(e, sr, cfg), cfg.smooth_sec, cfg)[:, ::3]  # noqa: E731  （15 ms ごとに比べる）
    names = list(dict.fromkeys(group(n) for n in sounds))
    E = {g: pow_of(sum(y for n, y in sounds.items() if group(n) == g)) for g in names}
    out = {}
    for ch in range(2):
        target = loud(pow_of(X[:, ch]))
        g = dict.fromkeys(names, 1.0)  # パワーの倍率
        total = sum(E.values())
        best = np.abs(loud(total) - target).sum()
        for _ in range(rounds):
            before = best
            for n in names:
                rest, start = total - g[n] * E[n], g[n]
                for db in TRY_DB:
                    v = float(np.clip(start * 10 ** (db / 10), 1e-3, 16.0))
                    d = np.abs(loud(np.maximum(rest + v * E[n], 0.0)) - target).sum()
                    if d < best * (1 - 1e-5):
                        best, g[n] = d, v
                total = rest + g[n] * E[n]
            if best > before * (1 - 1e-3):
                break
        for n in names:
            out.setdefault(n, []).append(float(np.sqrt(g[n])))
    return {n: (v[0], v[1]) for n, v in out.items()}


def pan_and_gain(left: float, right: float) -> tuple[float, float]:
    """左右の倍率 → ミキサーの定位（−1〜1）と音量（dB）。`mixer.pan_gains` の逆。"""
    return float(np.arctan2(right, left) / (np.pi / 4) - 1.0), float(10 * np.log10((left**2 + right**2) / 2 + 1e-12))


def stereo_kits(kit: Kit, sides: list[dict[str, np.ndarray]], hits: list[Hit], sr: int) -> list[Kit]:
    """キットの同じ席の音を、左の音と右の音から切り出したキット（音を選ぶための大きさは、モノラルのまま）。"""
    out = []
    for side in sides:
        cut = {(s.cls, round(s.time, 6)): s.audio for s in cut_segments_from_parts({c: (side[c], sr) for c in {base_class(n) for n in kit.parts}}, hits)}
        parts = {n: [Layer(l.vel_lo, l.vel_hi, [cut[base_class(n), round(t, 6)] for t in l.source_times], l.source_times, l.peaks_db, l.features, l.confidences)
                     for l in layers] for n, layers in kit.parts.items()}
        out.append(Kit(kit.sr, parts, kit.feat_norm, kit.level_range))
    return out


def split(X: np.ndarray, sr: int, raw: list[Hit]) -> tuple[dict[str, np.ndarray], dict, list[dict[str, np.ndarray]]]:
    """ステレオの音 [サンプル, 2] と採譜した打 → (パートの音（モノラル。製品と同じ）, 確からしさの材料, 左右それぞれのパートの音)。"""
    m = X.mean(axis=1)
    hits = sorted((Hit(h.time, to_coarse(h.cls), None) for h in raw if 0.0 <= h.time < m.size / sr and to_coarse(h.cls) in COARSE_CLASSES), key=lambda h: h.time)
    cfg = config_for(sr)
    Z, M, names = compute_masks(m, sr, hits, cfg, parts_for_hits(hits))
    parts, stats = masks_to_parts(Z, M, names, cfg, m.size)
    sides = []
    for k in range(2):
        S = _stft(X[:, k], cfg)[2]
        sides.append({c: _istft(S * q, cfg, m.size) for c, q in zip(names, M) if c != "residual"})
    return parts, stats, sides
