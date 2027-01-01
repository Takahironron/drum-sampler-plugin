"""キットの音を、曲の打をひととおり代表するように選ぶ（実験 35。実験用）。

いまの選び方（`extract.build_kit_by_level`）は、打を音量の順に区分に分け、各区分から「普通の音」を 1 つずつ選ぶ。鳴る音が音量だけで決まる約束なら、それがよい
（変わった音を入れると、音量の近い普通の打に当たる）。強さの段ごとに鳴らす音の表（`spread.py`）があると、音量の近い音の中から、その打に合う音を選べるので、
「普通の音」ばかりより、曲に出てくる鳴り方の違い（一緒に鳴る音、響き、開き具合）をひととおり持っている方がよい。

ここでは、どの打にも「置き換えても差の小さい音」がキットの中にあるように選ぶ。差は、混ざった音からその打の音を抜き、候補の音を（動かせる範囲で大きさをそろえて）
入れたときの、耳の大きさ（`percept.specific_loudness`）の変わり方。1 つずつ、差の合計がいちばん減る音を足し、最後に入れ替えで仕上げる（施設配置問題の貪欲法）。
候補は、いまと同じ（`confident_segments` が残したもの）。打の数だけ計算するので、学習も、正解も要らない。
"""
from __future__ import annotations

import numpy as np

from drumeval.extract import SAMPLE_LEAD_SEC, Kit, Layer, confident_segments, segment_features

from .kits import Built
from .percept import EarConfig, band_centers, excitation, reference_gain, temporal_window, threshold_in_quiet_db

LOOK_SEC = 0.4  # 打の頭から、この長さまでを比べる（その打の音が先に終わるなら、そこまで）
REACH_DB = 4.5  # 大きさを合わせられる幅（段の表で ±3 dB、打の強さで ±1.5 dB）


def _power(a: np.ndarray, sr: int, ref: float, frames: int, cfg: EarConfig) -> np.ndarray:
    """音 1 つの、帯域ごとのパワー [帯域, 10 ms のコマ]。短い音の後ろは 0。"""
    e = temporal_window(excitation(a[: int((2 * frames + 4) * cfg.hop_sec * sr)], sr, cfg, np.float32), cfg)[:, : 2 * frames] * ref
    e = np.pad(e, ((0, 0), (0, 2 * frames - e.shape[1])))
    return (0.5 * (e[:, ::2] + e[:, 1::2])).astype(np.float32)


def swap_costs(every: list, cand: list, x: np.ndarray, sr: int, cfg: EarConfig = EarConfig()) -> np.ndarray:
    """[打, 候補]: 打（`every` の区間）の音を、候補の音に置き換えたときの、混ざった音 `x` の聞こえ方の変わり方。"""
    ref, frames = reference_gain(x, sr, cfg), int(LOOK_SEC / cfg.hop_sec / 2)
    tq = (10.0 ** (threshold_in_quiet_db(band_centers(cfg, sr)) / 10.0)).astype(np.float32)[:, None]
    c0, ex = (0.08 * tq**cfg.exponent).astype(np.float32), np.float32(cfg.exponent)
    loud = lambda e: np.maximum(c0 * ((np.float32(0.5) + np.float32(0.5) * e / tq) ** ex - np.float32(1.0)), np.float32(0.0))  # noqa: E731
    P = {id(s): _power(s.audio, sr, ref, frames, cfg) for s in {id(s): s for s in [*every, *cand]}.values()}
    Q = np.stack([P[id(s)] for s in cand])
    peak = np.array([s.peak_db for s in cand])
    D = np.zeros((len(every), len(cand)))
    for i, s in enumerate(every):
        f = min(int(s.audio.size / sr / cfg.hop_sec / 2) + 1, frames)
        a = max(int(round((s.time - SAMPLE_LEAD_SEC) * sr)), 0)
        mix = _power(x[a : a + s.audio.size], sr, ref, frames, cfg)[:, :f]
        rest = np.maximum(mix - P[id(s)][:, :f], 0.0)
        g = (10.0 ** (np.clip(s.peak_db - peak, -REACH_DB, REACH_DB) / 10.0)).astype(np.float32)[:, None, None]
        D[i] = np.abs(loud(rest + g * Q[:, :, :f]) - loud(mix)).sum(axis=(1, 2), dtype=np.float64)
    return D


def choose(D: np.ndarray, n: int, sweeps: int = 2) -> list[int]:
    """どの行（打）にも近い列（音）があるように、`n` 個の列を選ぶ。"""
    best, S = np.full(D.shape[0], np.inf), []
    for _ in range(min(n, D.shape[1])):
        c = np.minimum(best[:, None], D).sum(axis=0)
        c[S] = np.inf
        S.append(int(np.argmin(c)))
        best = np.minimum(best, D[:, S[-1]])
    for _ in range(sweeps if 1 < len(S) < D.shape[1] else 0):
        moved = 0
        for k in range(len(S)):
            others = S[:k] + S[k + 1 :]
            c = np.minimum(D[:, others].min(axis=1)[:, None], D).sum(axis=0)
            c[others] = np.inf
            j = int(np.argmin(c))
            if c[j] < c[S[k]] - 1e-6 * abs(c[S[k]]):
                S[k] = j
                moved += 1
        if moved == 0:
            break
    return S


def cover_kit(b: Built, x: np.ndarray, sr: int, n: int, more: Built | None = None) -> Kit:
    """`b`（`kits.build` の結果）の候補から、種類ごとに `n` 音を選び直したキット。候補が `n` 以下の種類は、その全部。強さの範囲は `b.kit` のまま。
    `more` があれば、その候補も足す（同じ打を、別の配り方で分けた音。`energy.py`）。"""
    parts = {}
    for c in b.kit.parts:
        every = [s for s in b.segments if s.cls == c]
        cand = confident_segments(every) + (confident_segments([s for s in more.segments if s.cls == c]) if more else [])
        S = [cand[j] for j in choose(swap_costs(every, cand, x, sr), n)] if len(cand) > n else list(cand)
        F = {id(s): [float(v) for v in segment_features(s.audio, sr)] for s in S}
        S.sort(key=lambda s: F[id(s)][0])
        parts[c] = [Layer(1, 127, [s.audio for s in S], [s.time for s in S], [F[id(s)][0] for s in S], [F[id(s)] for s in S], [s.confidence for s in S])]
    return Kit(b.kit.sr, parts, b.kit.feat_norm, b.kit.level_range)
