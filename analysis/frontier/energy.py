"""分けた音の大きさを、ほかの太鼓と重なった所でも保つ配り方（実験 36。記録 2 の 8）。

いまのパート分け（NMFD）は、時刻と周波数ごとに、元の音に割合 m（和が 1）を掛けて、パートに配る。同じ音を割合で分けただけなので、分けた音を
そのまま足せば元に戻る。ところが、キットは「別の打の音」どうしを足して鳴らす。位相がそろわない音は、大きさではなくパワーで足されるので、
鳴らした音の大きさは、元の √(Σm²) 倍になり、重なった所ほど小さくなる（2 つが半分ずつなら −3 dB）。キックの当たる音のように、ほかの
太鼓と同じ帯域で鳴る音が、いつも痩せる ＝ 頭がこもる、全体がくもる。

割合 m が「パワーの比」なら（NMFD のマスクはこの形）、重なった音の 1 つの本当の大きさは、元の √m 倍（パワーで m 倍）と見積もるのが正しい。m 倍は、元の
波形に一番近い見積もり（ウィーナー型）で、大きさは小さめに出る。キットの音には、波形の近さではなく、大きさの正しさが要る。
ただし、m の小さい所の音は、中身がほとんど「ほかの太鼓」なので、√m まで持ち上げると、単独で鳴らしたときに、ほかの太鼓の音が付いてくる。m が `FLOOR` より小さい所は、
持ち上げ方を止める（実験 36 の solo）。つまり、半分ずつ重なった所は +3 dB、4 分の 1 なら +6 dB、それより小さい所も +6 dB まで。

    parts = keep_energy (parts, sr)     # `nmfd.separate` の返り値（パートと残差。和が元の音）→ 大きさが保たれるように配り直したもの

パートと残差の和が元の音に等しい、という性質は無くなる（切り出した音を、その打の位置にそのまま並べると、重なった所が大きくなる）。製品に入れるなら、
`Nmfd.cpp` の `spectrum * mask` を `spectrum * mask / sqrt (max (mask, 0.25))` にする 1 行で済む（残差は、そのまま）。ここでは、分けた後の音から作り直す（マスクから直に作った音との差は、−25 dB より小さい）。
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.fft import irfft, rfft

from drumeval.extract import Kit, Layer, cut_segments_from_parts
from drumeval.nmfd import config_for

from .kits import Built

BLOCK = 512  # 1 度に計算するコマの数（長い曲でも、メモリが増えない）
FLOOR = 0.25  # 取り分がこれより小さい所（ほとんど、ほかの太鼓の音）は、持ち上げ方をこれ以上大きくしない（2 倍 ＝ 6 dB まで）


def keep_energy(parts: dict[str, np.ndarray], sr: int, floor: float = FLOOR) -> dict[str, np.ndarray]:
    """パートを、m 倍ではなく m / √max(m, `floor`) 倍で配り直す（`floor` ＝ 0 なら √m、1 なら、そのまま）。残差は、そのまま返す。"""
    cfg, names = config_for(sr), list(parts)
    n_fft, hop, n = cfg.n_fft, cfg.hop, len(next(iter(parts.values())))
    w = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)
    frames = (n + n_fft) // hop + 1
    size = (frames - 1) * hop + n_fft
    pad = {}
    for c in names:
        pad[c] = np.zeros(size, np.float32)
        pad[c][n_fft // 2 : n_fft // 2 + n] = parts[c]
    out = {c: np.zeros(size, np.float32) for c in names if c != "residual" and np.any(parts[c])}
    norm = np.zeros(size, np.float32)
    for first in range(0, frames, BLOCK):
        at = np.arange(first, min(first + BLOCK, frames)) * hop
        pick = at[:, None] + np.arange(n_fft)
        Z = {c: rfft(pad[c][pick] * w, axis=1) for c in names}
        total = sum(np.abs(z) for z in Z.values())
        for c, y in out.items():
            gain = 1.0 / np.sqrt(np.maximum(np.abs(Z[c]) / np.maximum(total, 1e-20), max(floor, 1e-9)))
            for a, frame in zip(at, irfft(Z[c] * gain, n=n_fft, axis=1) * w):
                y[a : a + n_fft] += frame
        for a in at:
            norm[a : a + n_fft] += w * w
    lo, hi = n_fft // 2, n_fft // 2 + n
    return {c: parts[c] if c not in out else (out[c][lo:hi] / np.maximum(norm[lo:hi], 1e-6)).astype(np.asarray(parts[c]).dtype) for c in names}


def with_sounds(b: Built, up: dict[str, np.ndarray], sr: int) -> Built:
    """`b`（いまの分け方から作った打・キット・候補）の、音の中身だけを、`up`（`keep_energy` の返り値）から切り直したものに替える。打点も、強さも、
    どの打の音を使うかも、大きさの目盛り（`peak_db`）も、`b` のまま ＝ MIDI は変わらず、重なっていた所の音だけが、元の大きさに戻る。"""
    cut = {(s.cls, round(s.time, 6)): s.audio for s in cut_segments_from_parts({c: (up[c], sr) for c in {s.cls for s in b.segments}}, b.hits)}
    kit = {c: [Layer(l.vel_lo, l.vel_hi, [cut[c, round(t, 6)] for t in l.source_times], l.source_times, l.peaks_db, l.features, l.confidences) for l in layers]
           for c, layers in b.kit.parts.items()}
    return Built(b.hits, Kit(b.kit.sr, kit, b.kit.feat_norm, b.kit.level_range), [replace(s, audio=cut[s.cls, round(s.time, 6)]) for s in b.segments], b.levels_db)
