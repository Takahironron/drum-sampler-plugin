"""打の強さを、少しだけ動かして、音色の合うキットの音に当てる試し。

**評価の道具だけの試し**（`run_eval.py --match-timbre 2`、`whole_song_check.py` の「全体・音色」）。プラグインと `analyzer.analyze`
（C++ と一致させてある経路）には無い。入れるかどうかは、区分 A の聞き比べで決める。入れるなら、変わるのは、解析が打に付ける強さ
（MIDI の強さ）だけ: キットの形（`kit.json`）、鳴らし方（`render_midi` と `SampleEngine`）、MIDI の約束、画面は、いまのまま。

なぜ: MIDI で鳴らすときは、強さだけで音を選ぶ（`render_midi`: 目標のピークに、ピークの最も近い音）。キットの音は、曲の全体の打から選んだ
もの（種類ごとに 24 個まで）なので、スネアの残響や明るさが、曲の途中で変わる曲では、残響のある打に、残響の無い音が当たる（その逆も。
`docs/phase0/結果/2026-12-31_スネアの伸びとキレ_クラウドの標本での測定.md` の 5 節）。音の大きさが近い音は、たいてい、いくつもある ＝
強さを 1〜2 dB 動かすだけで、当たる音を選び直せる。

仕組み:

1. 打ごとに、その打の自分の音（パート分けした音を、打点の `SAMPLE_LEAD_SEC` 前から、次の同じ種類の打の手前まで切り出したもの ＝ キットの音の
   切り出し方と同じ）と、キットの音の、「区切り × 帯域」のエネルギーを測る（`band_profile`。頭・胴・余韻の `SLOTS_SEC` × 5 つの帯域）。
2. 大きさをそろえた後の、エネルギーの差（dB）の平均を、音色の差とする（`timbre_costs`）。比べるのは、その打が鳴っている間だけ
   （次の同じ種類の打で止まるので、その先は聞こえない）。
3. **2 つ目の音の守り**（スネアとハイハット。`second_sound_penalty`）: キットの音の中に、2 つ目の音の立ち上がり（採譜が取りこぼした打や、
   ほかの種類の打の漏れ）があって、その打の自分の音の、同じ位置には無いとき、その音を `SECOND_SOUND_DB` だけ重くする。区切りは粗い
   （余韻の区切りは 150〜400 ms）ので、これが無いと、余韻の長い打に、「少し後で、もう 1 度鳴る音」が当たって、元に無い所で鳴る打が増える。
4. その打の強さを、本当の大きさから ±`window_db` の中で動かしたときに当たる音のうち、「音色の差 ＋ `LEVEL_WEIGHT` × 大きさの差」の
   最も小さい音を選び、その音に当たる強さのうち、元の強さに最も近いものにする（`match_timbre`）。

元の強さで当たる音が最も良ければ、強さは変わらない。正解は使わない（音だけで決める）ので、区分 A でも動く。
"""

from __future__ import annotations

import numpy as np

from .extract import DOUBLE_SOUND_CLASSES, SAMPLE_LEAD_SEC, Kit, level_for_velocity, level_range_for, max_len_for, second_onset_sec
from .labels import Hit, to_coarse

BAND_EDGES_HZ = (200.0, 1000.0, 4000.0, 10000.0)  # 低／中低／中／高／超高 の境目（`run_eval.py` の帯域の差と同じ）
BAND_WEIGHTS = (1.0, 1.0, 1.0, 1.0, 0.5)  # 超高（10 kHz から上）は、軽く見る
# 区切り（切り出した音の頭から、秒）: 頭、胴の前半、胴の後半、余韻の 3 つ
SLOTS_SEC = ((0.0, 0.027), (0.027, 0.077), (0.077, 0.152), (0.152, 0.302), (0.302, 0.602), (0.602, 1.002))
SLOT_TAPER_SEC = 0.002  # 区切りの両端を、この長さで、なだらかにする（切り口の段が、高い帯域に出ないように）
FLOOR_DB = -40.0  # その打の、いちばん強い「区切り × 帯域」から、これより小さい所の差は、数えない
LEVEL_WEIGHT = 0.5  # 強さを 1 dB 動かすのと釣り合う、音色の差（dB）
SECOND_SOUND_DB = 6.0  # 2 つ目の音の位置が、その打の自分の音と合わない音を、これだけ重くする（dB）
SECOND_SOUND_NEAR_SEC = 0.015  # 2 つ目の音の位置が「合う」とみなす幅
SECOND_SOUND_ROOM_SEC = 0.02  # 2 つ目の音が始まってから、次の同じ種類の打で止まるまでが、これより短ければ、鳴らないとみなす（`extract.double_sounding_hits` と同じ）
MIN_SEGMENT_SEC = 0.027  # これより短い打（次の同じ種類の打が、すぐ後）は、比べない ＝ 強さを変えない


def band_profile(a: np.ndarray, sr: int) -> np.ndarray:
    """切り出した音の、区切り × 帯域の、2 乗の平均（ピークの 2 乗を 1 とする）。`[区切り, 帯域]`。音の無い所（終わりの後）は 0。"""
    a = np.asarray(a, dtype=np.float64)
    out = np.zeros((len(SLOTS_SEC), len(BAND_EDGES_HZ) + 1))
    peak = float(np.max(np.abs(a))) if a.size else 0.0
    if peak <= 0.0:
        return out
    ramp = max(int(SLOT_TAPER_SEC * sr), 1)
    for k, (t0, t1) in enumerate(SLOTS_SEC):
        i0, i1 = int(round(t0 * sr)), int(round(t1 * sr))
        seg = a[i0:i1]
        if seg.size == 0:
            break
        n = i1 - i0
        w = np.minimum(1.0, np.minimum(np.arange(1, n + 1), np.arange(n, 0, -1)) / ramp)[: seg.size]
        power = np.abs(np.fft.rfft(seg * w / peak, n)) ** 2
        power[1:] *= 2.0  # 負の周波数の分（端の 1 本の数え方の違いは、どの音でも同じ）
        band = np.searchsorted(BAND_EDGES_HZ, np.fft.rfftfreq(n, 1.0 / sr), side="right")
        out[k] = np.bincount(band, weights=power, minlength=out.shape[1]) / n**2
    return out


def own_segments(part: np.ndarray, sr: int, times: np.ndarray, cls: str) -> list[np.ndarray]:
    """打（時刻の順）ごとの、自分の音: 打点の `SAMPLE_LEAD_SEC` 前から、次の打点の `2 × SAMPLE_LEAD_SEC` 手前まで（種類ごとの長さの上限まで）。"""
    lead = int(round(SAMPLE_LEAD_SEC * sr))
    pos = np.round(np.asarray(times, dtype=np.float64) * sr).astype(int)
    limit = int(max_len_for(cls) * sr)
    out = []
    for k, p in enumerate(pos):
        end = p - lead + limit
        if k + 1 < pos.size:
            end = min(end, pos[k + 1] - 2 * lead)
        out.append(part[max(p - lead, 0) : max(min(end, part.size), 0)])
    return out


def timbre_costs(hits: list[np.ndarray], sounds: list[np.ndarray], sr: int) -> np.ndarray:
    """打の自分の音 × キットの音 の、音色の差（dB。大きさをそろえた後の、区切り × 帯域のエネルギーの差の、重み付きの平均）。

    区切りは、打の自分の音が、その半分より長く続いている所だけを使う（次の打で止まった先は、聞こえない）。"""
    if not hits or not sounds:
        return np.zeros((len(hits), len(sounds)))
    ph = np.stack([band_profile(a, sr) for a in hits])
    ps = np.stack([band_profile(a, sr) for a in sounds])
    mid = np.array([(t0 + t1) / 2.0 for t0, t1 in SLOTS_SEC]) * sr
    used = np.array([a.size for a in hits])[:, None] >= mid[None, :]
    floor = 10.0 ** (FLOOR_DB / 10.0) * np.max(ph, axis=(1, 2)) + 1e-20
    f = floor[:, None, None, None]
    d = np.abs(10.0 * np.log10((ps[None] + f) / (ph[:, None] + f)))
    w = used[:, None, :, None] * np.asarray(BAND_WEIGHTS)[None, None, None, :]
    return (d * w).sum(axis=(2, 3)) / np.maximum(w.sum(axis=(2, 3)), 1e-9)


def second_sound_penalty(hits: list[np.ndarray], sounds: list[np.ndarray], sr: int) -> np.ndarray:
    """打の自分の音 × キットの音 の、2 つ目の音の守り（dB）: キットの音の中の 2 つ目の立ち上がり（`extract.second_onset_sec`）が、その打が鳴って
    いる間に始まり、自分の音の 2 つ目の立ち上がりと、位置が合わなければ `SECOND_SOUND_DB`、ほかは 0。"""
    out = np.zeros((len(hits), len(sounds)))
    second = np.array([np.nan if (t := second_onset_sec(s, sr)) is None else t for s in sounds])
    if not np.any(np.isfinite(second)):
        return out
    for k, a in enumerate(hits):
        own = second_onset_sec(a, sr) if a.size else None
        heard = second < a.size / sr - SECOND_SOUND_ROOM_SEC  # 2 つ目の音の無い音（NaN）は、いつも False
        fits = np.zeros(second.size, dtype=bool) if own is None else np.abs(second - own) <= SECOND_SOUND_NEAR_SEC
        out[k, heard & ~fits] = SECOND_SOUND_DB
    return out


def match_timbre(hits: list[Hit], levels_db: list[float | None], kit: Kit, part_audio: dict[str, tuple[np.ndarray, int]],
                 window_db: float) -> list[Hit]:
    """打の強さを、本当の大きさ（`levels_db`）から ±`window_db` の中で動かして、音色の合うキットの音に当てる。時刻・種類・順は、変えない。

    `hits` の強さは、`levels_db` とキットの範囲（`kit.level_range`）から決めたもの（`velocity_for_level`）。`part_audio` は、パート分けした音
    （打点と同じ時間軸）。パートの音かキットの音の無い種類と、大きさの無い打は、そのまま返す。"""
    out = list(hits)
    for cls in kit.parts:
        if cls not in part_audio:
            continue
        part, sr = part_audio[cls]
        idx = sorted((i for i, h in enumerate(hits) if to_coarse(h.cls) == cls), key=lambda i: hits[i].time)
        pool = sorted(((peak, smp) for smp, peak, _ in kit.all_samples(cls)), key=lambda t: t[0])
        if not idx or len(pool) < 2:
            continue
        peaks = np.array([p for p, _ in pool])
        rng = kit.level_range.get(cls) or level_range_for(peaks)
        level_of = np.array([level_for_velocity(v, rng) for v in range(1, 128)])
        # 強さ 1〜127 の、それぞれで当たる音（`render_midi` と同じ選び方: ピークの最も近い音。同じ近さなら、ピークの小さい方）
        sound_of = np.array([int(np.argsort(np.abs(peaks - v), kind="stable")[0]) for v in level_of])
        own = own_segments(part, sr, np.array([hits[i].time for i in idx]), cls)
        sounds = [s for _, s in pool]
        cost = timbre_costs(own, sounds, sr)
        if cls in DOUBLE_SOUND_CLASSES:
            cost = cost + second_sound_penalty(own, sounds, sr)
        for k, i in enumerate(idx):
            level, v0 = levels_db[i], hits[i].velocity
            if level is None or v0 is None or own[k].size < MIN_SEGMENT_SEC * sr:
                continue
            away = np.abs(level_of - float(np.clip(level, *rng)))
            c = cost[k][sound_of] + LEVEL_WEIGHT * away
            allowed = away <= window_db
            allowed[v0 - 1] = True
            c = np.where(allowed, c, np.inf)
            best = np.flatnonzero(c <= c.min() + 1e-9)
            v = int(best[np.argmin(np.abs(best + 1 - v0))]) + 1
            if sound_of[v - 1] != sound_of[v0 - 1]:  # 当たる音が変わらないなら、強さも変えない
                out[i] = Hit(hits[i].time, hits[i].cls, v)
    return out
