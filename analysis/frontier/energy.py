"""分けた音の大きさを、ほかの太鼓と重なった所でも保つ配り方（実験 36。記録 2 の 8）。

いまのパート分け（NMFD）は、時刻と周波数ごとに、元の音に割合 m（和が 1）を掛けて、パートに配る。同じ音を割合で分けただけなので、分けた音を
そのまま足せば元に戻る。ところが、キットは「別の打の音」どうしを足して鳴らす。位相がそろわない音は、大きさではなくパワーで足されるので、
鳴らした音の大きさは、元の √(Σm²) 倍になり、重なった所ほど小さくなる（2 つが半分ずつなら −3 dB）。キックの当たる音のように、ほかの
太鼓と同じ帯域で鳴る音が、いつも痩せる ＝ 頭がこもる、全体がくもる。

割合 m が「パワーの比」なら（NMFD のマスクはこの形）、重なった音の 1 つの本当の大きさは、元の √m 倍（パワーで m 倍）と見積もるのが正しい。m 倍は、元の
波形に一番近い見積もり（ウィーナー型）で、大きさは小さめに出る。キットの音には、波形の近さではなく、大きさの正しさが要る。
ただし、m の小さい所の音は、中身がほとんど「ほかの太鼓」なので、√m まで持ち上げると、単独で鳴らしたときに、ほかの太鼓の音が付いてくる。m が `FLOOR` より小さい所は、
持ち上げ方を止める（実験 36 の solo）。つまり、半分ずつ重なった所は +3 dB、4 分の 1 なら +6 dB、それより小さい所も +6 dB まで。

**持ち上げるのは、高い帯域だけ**（`BAND`。400 Hz から下は、そのまま。2 kHz から上は、全部）。大きさが減るのは、足す音の波形がそろわないから。キックとスネアの胴鳴りは、別の打どうしでも波形がそろう
（本物の 12 曲の中央値で、キックの 400 Hz までの相関は 0.9 以上、2.5 kHz から上は 0。実験 36 の same）ので、m 倍のまま足して、ちょうど元の大きさになる。低い帯域まで持ち上げると、胴が鳴りすぎる。

**使うのは、キットに入れる音の中身だけ**（`with_sounds`）。打点、打の強さ、どの打の音を使うかは、いまの分け方のまま決める ＝ MIDI は変わらない。配り直した音で強さまで
測り直すと、ほかの太鼓の漏れも持ち上がって、打の大きさに入り、曲によって悪くなる。方式 C（元の位置に並べ直す音）にも使わない（和が元の音にならないため）。

    up = keep_energy (parts, sr)        # 曲の全体で（試しの道具。`nmfd.separate` の返り値から）
    y = louder (part, x, sr, lo, hi)    # 切り出す 1 か所だけ（製品に入れるなら、こちら。そのパートの音と、元の音だけで計算できる）

2 つは同じ音になる（差は −34〜−88 dB、大きさの差は 0.1 dB より小さい。本物の 2 曲のキットの音の全部で）。製品に入れるなら、NMFD は変えず、選び終えたキットの音を切り出す所で `louder` を通す。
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
BAND = (400.0, 2000.0)  # Hz。1 つ目より下は持ち上げない、2 つ目より上は全部。間は、対数の目盛りで少しずつ


def lift(share: np.ndarray, sr: int, n_fft: int, floor: float = FLOOR, band: tuple[float, float] | None = BAND, axis: int = -1) -> np.ndarray:
    """取り分 `share`（`axis` が周波数の軸）の音に掛ける倍率。1／√max(取り分, `floor`) を、高い帯域だけで（`band` が None なら、全部の帯域で）。"""
    f = np.fft.rfftfreq(n_fft, 1.0 / sr)
    power = np.full(f.size, 0.5) if band is None else 0.5 * np.clip(np.log(np.maximum(f, 1.0) / band[0]) / np.log(band[1] / band[0]), 0.0, 1.0)
    shape = [1] * share.ndim
    shape[axis] = f.size
    return np.maximum(share, max(floor, 1e-9)) ** -power.reshape(shape).astype(share.dtype)


def keep_energy(parts: dict[str, np.ndarray], sr: int, floor: float = FLOOR, band: tuple[float, float] | None = BAND) -> dict[str, np.ndarray]:
    """パートを、m 倍ではなく m / √max(m, `floor`) 倍で配り直す（高い帯域だけ。`floor` ＝ 0 なら √m、1 なら、そのまま）。残差は、そのまま返す。"""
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
            gain = lift(np.abs(Z[c]) / np.maximum(total, 1e-20), sr, n_fft, floor, band)
            for a, frame in zip(at, irfft(Z[c] * gain, n=n_fft, axis=1) * w):
                y[a : a + n_fft] += frame
        for a in at:
            norm[a : a + n_fft] += w * w
    lo, hi = n_fft // 2, n_fft // 2 + n
    return {c: parts[c] if c not in out else (out[c][lo:hi] / np.maximum(norm[lo:hi], 1e-6)).astype(np.asarray(parts[c]).dtype) for c in names}


def louder(part: np.ndarray, x: np.ndarray, sr: int, lo: int, hi: int, floor: float = FLOOR) -> np.ndarray:
    """パートの音の `lo`〜`hi` サンプル目だけを、`keep_energy` と同じ倍率で。割合 m は、そのパートと元の音 `x` の比から出す（パートの和は元の音なので）。"""
    cfg = config_for(sr)
    n_fft, hop = cfg.n_fft, cfg.hop
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)
    first, size = lo - n_fft, (hi - lo + n_fft) // hop * hop + 2 * n_fft  # 前後に窓 1 つ分ずつ、余分に読む

    def cut(v: np.ndarray) -> np.ndarray:
        out, a, b = np.zeros(size), max(first, 0), min(first + size, len(v))
        out[a - first : b - first] = v[a:b]
        return np.stack([out[k : k + n_fft] * w for k in range(0, size - n_fft + 1, hop)])

    P, X = rfft(cut(part), axis=1), rfft(cut(x), axis=1)
    share = np.minimum(np.abs(P) / np.maximum(np.abs(X), 1e-12), 1.0)
    y, norm = np.zeros(size), np.zeros(size)
    for k, frame in enumerate(irfft(P * lift(share, sr, n_fft, floor), n=n_fft, axis=1) * w):
        y[k * hop : k * hop + n_fft] += frame
        norm[k * hop : k * hop + n_fft] += w * w
    return (y / np.maximum(norm, 1e-6))[n_fft : n_fft + hi - lo]


def with_sounds(b: Built, up: dict[str, np.ndarray], sr: int) -> Built:
    """`b`（いまの分け方から作った打・キット・候補）の、音の中身だけを、`up`（`keep_energy` の返り値）から切り直したものに替える。打点も、強さも、
    どの打の音を使うかも、大きさの目盛り（`peak_db`）も、`b` のまま ＝ MIDI は変わらず、重なっていた所の音だけが、元の大きさに戻る。"""
    cut = {(s.cls, round(s.time, 6)): s.audio for s in cut_segments_from_parts({c: (up[c], sr) for c in {s.cls for s in b.segments}}, b.hits)}
    kit = {c: [Layer(l.vel_lo, l.vel_hi, [cut[c, round(t, 6)] for t in l.source_times], l.source_times, l.peaks_db, l.features, l.confidences) for l in layers]
           for c, layers in b.kit.parts.items()}
    return Built(b.hits, Kit(b.kit.sr, kit, b.kit.feat_norm, b.kit.level_range), [replace(s, audio=cut[s.cls, round(s.time, 6)]) for s in b.segments], b.levels_db)
