"""分けたパートから、製品と同じ手順（`analyzer.analyze` の後半）でキットと MIDI を作り、鳴らして測る（実験の共通の道具）。

パート分けを差し替えたとき（改良した NMFD、マスクの網、本当のパート）に、打ごとの SN 比だけでなく、「MIDI だけで鳴らした音が元に近いか」まで比べる。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from drumeval.extract import (
    Kit, Segment, aligned_segments, attach_confidence, build_kit_by_level, cut_segments_from_parts, hit_segments_from_parts, level_range_for,
    refine_onsets, render_midi, silent_hits, velocity_for_level,
)
from drumeval.labels import Hit, to_coarse
from drumeval.metrics import multi_resolution_stft_distance
from drumeval.nmfd import NMFDConfig, _istft, hit_confidence

from .common import match_rms
from .percept import compare


@dataclass
class Built:
    hits: list[Hit]  # 強さつき
    kit: Kit
    segments: list[Segment]  # キットの候補になった、切り出した音の全部
    levels_db: list[float | None]


def masks_to_parts(X: np.ndarray, M: np.ndarray, names: list[str], cfg: NMFDConfig, n: int, share: float = 0.0) -> tuple[dict[str, np.ndarray], dict]:
    """マスク [K, F, T]（最後は残差。和は 1）を掛けて、(パートの音, 確からしさの材料) を返す。

    `share` は、残差の取り分を、そこにいるパートへ、マスクの比で配り直す割合（0 ＝ 今まで通り捨てる、1 ＝ 全部配る）。
    確からしさは、配り直す前のマスクで計算する（`nmfd.separate` と同じ）。
    """
    power = np.abs(X) ** 2
    stats = {"hop": cfg.hop, "kept": {}, "claimed": {}}
    drums = M[:-1].sum(axis=0)
    boost = 1.0 + share * M[-1] / np.maximum(drums, 1e-6) if share > 0 else None
    out = {}
    for name, m in zip(names, M):
        claimed = m * power
        stats["claimed"][name], stats["kept"][name] = claimed.sum(axis=0), (claimed * m).sum(axis=0)
        if share > 0:
            m = np.minimum(m * boost, 1.0) if name != "residual" else m * (1.0 - share)
        out[name] = _istft(X * m, cfg, n)
    return out, stats


def build(sep: dict[str, np.ndarray], stats: dict | None, hits: list[Hit], sr: int, kit_size: int = 24) -> Built:
    """`analyzer.analyze` の、パート分けより後と同じ手順。`stats` が None（本当のパートなど）なら、確からしさでは選ばない。"""
    pa = {c: (p, sr) for c, p in sep.items() if c != "residual" and np.sqrt(np.mean(p**2)) > 1e-7}
    st: dict = {}
    hs = refine_onsets(pa, [Hit(h.time, to_coarse(h.cls), None) for h in hits if to_coarse(h.cls) in pa], stats=st)
    order = sorted(range(len(hs)), key=lambda i: hs[i].time)
    hs, corr = [hs[i] for i in order], [st["corr"][i] for i in order]

    def own(q):
        return [20.0 * np.log10(np.max(np.abs(a)) + 1e-9) if a is not None else None for a in hit_segments_from_parts(pa, q)]

    levels = own(hs)
    drop = silent_hits(hs, levels)
    if any(drop):
        hs, corr = [h for h, d in zip(hs, drop) if not d], [c for c, d in zip(corr, drop) if not d]
        levels = own(hs)
    segs = aligned_segments(cut_segments_from_parts(pa, hs), hs, corr)
    if stats is not None and hs:
        attach_confidence(segs, hs, hit_confidence(stats, hs, sr))
    kit = build_kit_by_level(segs, sr, n_per_class=kit_size)
    for c in kit.parts:
        kit.level_range[c] = level_range_for([lv for lv, h in zip(levels, hs) if lv is not None and h.cls == c])
    out = [Hit(h.time, h.cls, velocity_for_level(lv, kit.level_range[h.cls]) if lv is not None and h.cls in kit.level_range else 100)
           for h, lv in zip(hs, levels)]
    return Built(out, kit, segs, levels)


def measure(x: np.ndarray, y: np.ndarray, sr: int) -> dict[str, float]:
    c = compare(x, y, sr)
    return {"聞こえ": c["loudness"], "足りない": c["less"], "多い": c["more"], "抜け": c["missing"], "余分": c["extra"],
            "stft": multi_resolution_stft_distance(x, match_rms(y, x))["total"]}


def play(b: Built, duration: float) -> np.ndarray:
    return render_midi(b.hits, b.kit, duration=duration)


def snr(ref: np.ndarray, est: np.ndarray) -> float:
    return float(10 * np.log10((np.sum(ref**2) + 1e-12) / (np.sum((ref - est) ** 2) + 1e-12)))
