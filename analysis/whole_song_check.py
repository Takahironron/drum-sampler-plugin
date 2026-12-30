#!/usr/bin/env python3
"""曲の全体を解析したときの「再現」（プラグインで鳴る音）と、切り出しだけを解析したときの「再現」（`run_eval.py` が測る音）を、同じ区間で比べる。

プラグインは、ステムの全体を 1 回だけ解析して、キットを 1 つ作る（種類ごとに、打の大きさの順に、24 個まで）。`run_eval.py` は、
最大 60 秒の切り出しだけを解析する。どちらも、打に当たる音は、大きさ（MIDI の強さ）だけで選ぶ ＝ 曲の途中で音の変わる曲（サビで
スネアの響きが長くなる、イントロの音がこもっている、など）では、全体のキットに、違う区間の音が混ざり、大きさの近い打に、違う区間の
音が当たる。切り出しだけの解析では、これは、数に出ない。この道具は、その差を数にする::

    python whole_song_check.py data/stems --model models/crnn_egmd_v6.onnx --out data/results/whole_v6.md [--only a05,a09]

正解の打も、パート別の録音も、要らない（区分 A で走る）。区間は `run_eval.py` と同じ（`start.txt` → `--start` → ドラムが鳴り始める
位置の自動検出、から、最大 `--max-seconds` 秒）。**プラグイン・解析の参照実装は、変えない**（`drumeval.analyzer.analyze` を、そのまま呼ぶ）。

比べる鳴らし方（どれも、MIDI の情報 ＝ 時刻・種類・強さだけで、キットを鳴らす）:

- **切り出し**: 区間だけを解析する。`run_eval.py --parts nmfd` の「MIDI だけで鳴らす」と同じ音。
- **全体**: 曲の全体を解析して、その区間を取り出す。**プラグインで鳴る音**と同じ条件。
- **区間のキット**: 全体の解析（打、強さ、パートの音）のまま、キットの音だけを、その区間の打から選ぶ。「全体」との差は、キットの音が
  曲のどこから来たか、だけ ＝ これで良くなるなら、理由は、違う区間の音が当たること。
- **全体・多い音**: 全体の解析のまま、キットの音を、種類ごとに `--more-kit`（既定 72）個まで増やす。
- **全体・音色**、**多い音・音色**: キットは「全体」「全体・多い音」のまま、打の強さを、±`--tone`（既定 2）dB の中で動かして、その打の
  音色に近い音に当てる（`drumeval/timbre.py`。評価の道具だけの試しで、プラグインには無い）。

出す数:

1. 区間での距離（多重解像度の STFT 距離。音量をそろえる。`run_eval.py` の「STFT（MIDI だけで鳴らす）」と同じ）と、「**区間の外の
   音が当たる打**」（打のうち、当たったキットの音が、その区間の外から切り出されたもの）。
2. 打の位置での差（打ごとの差の中央値、dB）。キック・スネア・ハイハットの、頭（−5〜25 ms）・胴（25〜150 ms）・尾（150〜400 ms）の
   窓で、(a)「再現の全部 − 元のステム」と、(b)「その種類だけを鳴らした音 − そのパートの音」。(b) は、ほかの楽器に隠れない分、キットの
   音の違いが、はっきり出る。全部の帯域（聞こえ方の重み ＝ A 特性のフィルタを掛けた音）と、4 kHz から上の、2 つ。**尾が負 ＝ 伸びない、
   頭の 4 kHz から上が負 ＝ こもる・キレが無い。** (c)「パートの音の差（全体の解析 − 切り出しの解析）」も出す: キットにする前の、
   パート分けの結果の差。負 ＝ 曲の全体で分けると、その種類の音が、ほかのパートに、より多く行っている（パート分けは、種類ごとに
   1 つのひな形を、曲の全体に当てる ＝ 途中で音の変わる曲では、ひな形が、間の音になる）。
3. 曲の全体を、15 秒ごとに分けたときの、足りない所（(b) と同じ差の、15 秒の中の中央値が、いちばん小さい所）＝ **どこを聞くか**。
   3 と 4 は、**大きい打だけ**で数える（その曲の、その種類の大きい打 ＝ 95 パーセンタイル、から 12 dB 以内）: 小さい打には、採譜の
   余分な打が多く、そこでのパートの音は、ほかの楽器のにじみなので、差が、聞こえない所で、大きく出る。
4. 曲の全体を、30 秒ごとに分けて、同じ打を、「全体」のキットと「区間のキット」の両方で鳴らして、打ごとに比べる: 「全体」の方が 3 dB を超えて
   小さい打が、大きい打より、ずっと多い区間 ＝ **違う区間の音が当たって、足りなくなっている所**。1 と 2 は、曲の中の 60 秒だけを見るので、
   サビなどが、その外にある曲では、見落とす。

時間とメモリ: 曲の全体を Python で解析する（7 分半のステムで、クラウドの 4 コアで 70 秒ほど、メモリは 6 GB ほど）。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drumeval import Hit, multi_resolution_stft_distance  # noqa: E402
from drumeval.analyzer import Analysis, analyze  # noqa: E402
from drumeval.extract import (  # noqa: E402
    MAX_LEN_SEC, Kit, Segment, build_kit_by_level, level_for_velocity, level_range_for, render_midi,
)
from drumeval.labels import COARSE_CLASSES, M0_CLASSES  # noqa: E402
from drumeval.metrics import HIT_BANDS_HIT_FLOOR, HIT_BANDS_HIT_OFF_DB, HIT_WINDOW_GUARD_SEC, HIT_WINDOW_MIN_SEC, HIT_WINDOWS  # noqa: E402
from drumeval.stems import resolve_start  # noqa: E402
from drumeval.timbre import match_timbre  # noqa: E402
from run_eval import _match_rms, list_songs, resolve_model_path  # noqa: E402
from stft_distance import load_mono  # noqa: E402

KIT_SIZE = 24  # プラグインと同じ（`drumeval.analyzer.analyze` の既定）
HIGH_HZ = 4000.0  # 「4 kHz から上」
BLOCK_SEC = 15.0  # 「どこを聞くか」の、1 つの長さ
BLOCK_MIN_HITS = 4  # 15 秒の中の打が、これより少なければ、中央値を出さない
LOUD_DB = 12.0  # 3 と 4 の表で数える「大きい打」: その種類の大きい打（95 パーセンタイル）から、これだけ小さい打まで（`styles.HAT_WEAK_DB` と同じ幅）
SECTION_SEC = 30.0  # 「違う区間の音が当たっている所」の、1 つの長さ（60 秒だと、サビと、その前後が、1 つの区間に混ざって、差が薄まる）
SECTION_VIEWS = (("尾", "all", "尾"), ("頭", "high", "頭の 4 kHz から上"))
PAIR_DB = 3.0  # 4 の表で数える打: 「全体」のキットで鳴らすと、「区間のキット」より、これだけ小さい（大きい）打
PAIR_FLOOR_DB = 20.0  # どちらのキットの音も、パートの音より、これより小さければ、同じ（鳴らない）とみなす
PAIR_MIN_HITS = 8  # 区間の中の打が、これより少なければ、値を出さない（少ないと、キットの音 1 つの違いで、割合が大きく動く）
# 4 の表の印: 小さい打の割合 − 大きい打の割合が、これ以上（クラウドで、スネアの一部にだけ残響を足した長いステムでは、残響のある区間 22 のうち 10、無い区間 16 の
# うち 0。音の加工の変わらない、3 分半〜4 分の曲 8 曲では、61 区間のうち 8（うち 5 つは、1 曲）。0.15 にすると、11、0、11）
SUSPECT_SHARE = 0.20
MIN_HITS = 5  # 区間の中の打が、これより少なければ、値を出さない（`metrics.HIT_BANDS_MIN_HITS` と同じ）
ARMS = (("cut", "切り出し"), ("whole", "全体"), ("near", "区間のキット"), ("more", "全体・多い音"), ("tone", "全体・音色"), ("more_tone", "多い音・音色"))
VIEWS = (("all", "全部の帯域"), ("high", "4 kHz から上"))
# `--render` の書き出しの名前（rerender_midi_<ここ>.wav）
RENDER_TAGS = {"cut": "wcut", "whole": "whole", "near": "wnear", "more": "wmore", "tone": "wtone", "more_tone": "wmoretone"}
CLASS_NAMES = {"kick": "キック", "snare": "スネア", "hihat": "ハイハット"}
RING_SEC = max(MAX_LEN_SEC.values()) + 0.1  # 区間の手前で鳴り始めた音が、区間に残りうる長さ（いちばん長いキットの音 ＋ 余り）


def a_weighted(x: np.ndarray, sr: int) -> np.ndarray:
    """聞こえ方の重み（A 特性）のフィルタを掛けた音。1 kHz で 0 dB、100 Hz で −19 dB。双 1 次変換なので、10 kHz から上は、少し下がる
    （比べる 2 つの音に、同じフィルタを掛けて、差だけを読む）。"""
    from scipy.signal import bilinear_zpk, sosfilt, zpk2sos

    f1, f2, f3, f4 = 20.598997, 107.65265, 737.86223, 12194.217
    poles = -2.0 * np.pi * np.array([f1, f1, f2, f3, f4, f4])
    gain = (2.0 * np.pi * f4) ** 2 * 10.0 ** (1.9997 / 20.0)
    return sosfilt(zpk2sos(*bilinear_zpk(np.zeros(4), poles, gain, fs=sr)), x)


def high_passed(x: np.ndarray, sr: int, cutoff_hz: float = HIGH_HZ) -> np.ndarray:
    """`cutoff_hz` から上だけの音（4 次のバターワース）。"""
    from scipy.signal import butter, sosfilt

    if cutoff_hz >= sr / 2.0 * 0.999:
        return np.zeros_like(x)
    return sosfilt(butter(4, cutoff_hz, "highpass", fs=sr, output="sos"), x)


def view_energy(x: np.ndarray, sr: int) -> dict[str, np.ndarray]:
    """見方（全部の帯域、4 kHz から上）ごとの、エネルギーの累積和（窓の中のエネルギーが、2 点の差で出る）。"""
    x = np.asarray(x, dtype=np.float64)
    return {name: np.concatenate([[0.0], np.cumsum(y * y)]) for name, y in (("all", a_weighted(x, sr)), ("high", high_passed(x, sr)))}


def hit_windows(times: np.ndarray, sr: int, n: int, w_start: float, w_end: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """打点（昇順）の窓の、頭と終わりのサンプルと、使う打の印。決まりは `metrics.hit_band_balance_db` と同じ（次の同じ種類の打の
    `HIT_WINDOW_GUARD_SEC` 手前で切り、`HIT_WINDOW_MIN_SEC` より短くなった窓は、使わない）。"""
    t = np.asarray(times, dtype=np.float64)
    end = t + w_end
    if t.size > 1:
        end[:-1] = np.minimum(end[:-1], t[1:] - HIT_WINDOW_GUARD_SEC)
    a = np.clip(np.round((t + w_start) * sr), 0, n).astype(int)
    b = np.clip(np.round(end * sr), 0, n).astype(int)
    return a, b, (b - a) >= int(round(HIT_WINDOW_MIN_SEC * sr))


def hit_diffs(ref: np.ndarray, est: np.ndarray, sr: int, times: np.ndarray, w_start: float, w_end: float) -> tuple[np.ndarray, np.ndarray]:
    """打ごとの差（est − ref、dB）と、その打点。`ref`・`est` は、`view_energy` の累積和。ほとんど音の無い打で、小さい数どうしの比に
    ならないように、両方に、床（打ごとの `ref` のエネルギーの中央値の −30 dB）を足す。"""
    t = np.sort(np.asarray(times, dtype=np.float64))
    if t.size == 0:
        return np.zeros(0), np.zeros(0)
    a, b, ok = hit_windows(t, sr, min(ref.size, est.size) - 1, w_start, w_end)
    r = np.maximum(ref[b[ok]] - ref[a[ok]], 0.0)
    e = np.maximum(est[b[ok]] - est[a[ok]], 0.0)
    if r.size == 0:
        return np.zeros(0), np.zeros(0)
    floor = HIT_BANDS_HIT_FLOOR * float(np.median(r)) + 1e-20
    return 10.0 * np.log10((e + floor) / (r + floor)), t[ok]


def summarize_diffs(d: np.ndarray) -> dict | None:
    """打ごとの差のまとめ: 打の数、中央値、`HIT_BANDS_HIT_OFF_DB` を超えて足りない打の割合。打が `MIN_HITS` より少なければ None。"""
    if d.size < MIN_HITS:
        return None
    return {"n": int(d.size), "med": float(np.median(d)), "low": float(np.mean(d < -HIT_BANDS_HIT_OFF_DB))}


def kit_choice(hits: list[Hit], kit: Kit, cls: str) -> np.ndarray:
    """その種類の打（`hits` の順）に当たるキットの音の、切り出した時刻（秒）。選び方は `render_midi` と同じ（強さ → 目標のピーク →
    ピークの最も近い音。同じ近さなら、ピークの小さい方）。"""
    pool = sorted(((peak, src) for layer in kit.parts.get(cls, []) for peak, src in zip(layer.peaks_db, layer.source_times)), key=lambda t: t[0])
    if not pool:
        return np.full(len(hits), np.nan)
    peaks = np.array([p for p, _ in pool])
    rng_db = kit.level_range.get(cls) or level_range_for(peaks)
    near = [int(np.argsort(np.abs(peaks - level_for_velocity(h.velocity, rng_db)), kind="stable")[0]) for h in hits]
    return np.array([pool[j][1] for j in near])


def kit_candidates(a: Analysis) -> list[Segment]:
    """`analyze(…, kit_size=0)`（候補の全部をキットに入れた解析）から、キットの音の候補（切り出した音）を、時刻の順に取り出す。"""
    out = [Segment(cls, src, smp, peak, conf)
           for cls, layers in a.kit.parts.items() for layer in layers
           for smp, src, peak, conf in zip(layer.samples, layer.source_times, layer.peaks_db, layer.confidences)]
    return sorted(out, key=lambda s: s.time)


def kit_from(cands: list[Segment], a: Analysis, size: int) -> Kit:
    """候補から、製品と同じ選び方でキットを作る。候補は、もう確からしさで選ばれているので、もう 1 度は選ばない
    （`confident_segments` は、残った候補の中央値も見るので、2 度掛けると、結果が変わる）。強さと音量の対応は、解析のまま。"""
    kit = build_kit_by_level(cands, a.sr, n_per_class=size, min_confidence=0.0)
    kit.level_range = dict(a.kit.level_range)
    return kit


def render_window(hits: list[Hit], kit: Kit, i0: int, i1: int) -> dict[str, np.ndarray]:
    """曲の全体の打のうち、区間（サンプル `i0`〜`i1`）に聞こえる分を、種類ごとに鳴らす。足すと、`render_midi` で全部を鳴らして、
    区間を取り出した音と同じ（止め方は、同じ種類の中だけなので、種類ごとに分けて鳴らせる）。"""
    sr = kit.sr
    head = max(i0 - int(RING_SEC * sr), 0)
    near = [Hit(h.time - head / sr, h.cls, h.velocity) for h in hits if head <= h.time * sr < i1 + sr]
    out = {}
    for cls in COARSE_CLASSES:
        own = [h for h in near if h.cls == cls]
        if own and cls in kit.parts:
            out[cls] = render_midi(own, kit, duration=(i1 - head) / sr + 0.01)[i0 - head : i1 - head]
    return out


@dataclass
class Arm:
    """1 つの鳴らし方の、区間の中の音。"""

    hits: list[Hit]  # 区間の頭からの時刻
    kit: Kit
    own: dict[str, np.ndarray]  # 種類ごとの、その種類だけを鳴らした音
    parts: dict[str, np.ndarray]  # その解析の、パートの音
    sources: dict[str, np.ndarray] = field(default_factory=dict)  # 種類ごとの、打に当たった音の、切り出した時刻（区間の頭から。`hits` の順）

    def times(self, cls: str) -> np.ndarray:
        return np.array([h.time for h in self.hits if h.cls == cls])

    def mix(self, n: int) -> np.ndarray:
        y = np.zeros(n)
        for v in self.own.values():
            y[: v.size] += v
        return y


def window_arms(x_full: np.ndarray, sr: int, whole: Analysis, start: float, seconds: float, model: str | None = None,
                hits: list[Hit] | None = None, more_kit: int = 72, tone_db: float = 2.0) -> tuple[np.ndarray, dict[str, Arm]]:
    """区間（`start` 秒から `seconds` 秒）の、元の音と、鳴らし方（`ARMS`）。`whole` は、`analyze(x_full, …, kit_size=0)`。

    切り出しの解析の採譜は `model`、無ければ、渡された打点 `hits`（ファイルの頭からの時刻）の、区間の中のもの。
    """
    i0 = int(start * sr)  # `run_eval.py` と同じ切り方
    i1 = min(i0 + int(seconds * sr), x_full.size)
    x = x_full[i0:i1]
    t0, t1 = i0 / sr, i1 / sr
    own_hits = None if model else [Hit(h.time - t0, h.cls, h.velocity) for h in (hits or []) if t0 <= h.time < t1]
    cut = analyze(x, sr, model, hits=own_hits)
    arms = {"cut": Arm(cut.hits, cut.kit, _render_classes(cut.hits, cut.kit, x.size), {c: v for c, v in cut.parts.items() if c in COARSE_CLASSES})}

    cands = kit_candidates(whole)
    kit_whole = kit_from(cands, whole, KIT_SIZE)
    inside = [s for s in cands if t0 <= s.time < t1]
    kit_near = kit_from(inside, whole, KIT_SIZE)
    for cls, layers in kit_whole.parts.items():  # 区間の中に候補の無い種類は、全体のキットのまま
        kit_near.parts.setdefault(cls, layers)
    kits = {"whole": kit_whole, "near": kit_near}
    if more_kit > 0:
        kits["more"] = kit_from(cands, whole, more_kit)
    played = {name: whole.hits for name in kits}
    if tone_db > 0.0:  # キットは、そのまま。打の強さを、少しだけ動かして、音色の合う音に当てる
        full = {c: (v, sr) for c, v in whole.parts.items() if c in COARSE_CLASSES}
        for name, tone in (("whole", "tone"), ("more", "more_tone")):
            if name in kits:
                kits[tone], played[tone] = kits[name], match_timbre(whole.hits, whole.levels_db, kits[name], full, tone_db)
    parts = {c: v[i0:i1] for c, v in whole.parts.items() if c in COARSE_CLASSES}
    for name, kit in kits.items():
        in_window = [Hit(h.time - t0, h.cls, h.velocity) for h in played[name] if t0 <= h.time < t1]
        arms[name] = Arm(in_window, kit, render_window(played[name], kit, i0, i1), parts)
    for name, arm in arms.items():
        shift = 0.0 if name == "cut" else t0
        arm.sources = {c: kit_choice([h for h in arm.hits if h.cls == c], arm.kit, c) - shift for c in arm.kit.parts}
    return x, arms


def _render_classes(hits: list[Hit], kit: Kit, n: int) -> dict[str, np.ndarray]:
    out = {}
    for cls in COARSE_CLASSES:
        own = [h for h in hits if h.cls == cls]
        if own and cls in kit.parts:
            y = render_midi(own, kit, duration=n / kit.sr)
            out[cls] = y[:n] if y.size >= n else np.concatenate([y, np.zeros(n - y.size)])
    return out


def diff_cells(ref: dict[str, np.ndarray], est: dict[str, np.ndarray], sr: int, times: np.ndarray) -> dict[str, dict[str, dict]]:
    """窓 → 見方 → 打ごとの差（est − ref）のまとめ。`ref`・`est` は `view_energy`。打が少なくて値の出ない所は、入れない。"""
    out: dict[str, dict[str, dict]] = {}
    for w_name, w_start, w_end in HIT_WINDOWS:
        for view, _ in VIEWS:
            s = summarize_diffs(hit_diffs(ref[view], est[view], sr, times, w_start, w_end)[0])
            if s:
                out.setdefault(w_name, {})[view] = s
    return out


def window_numbers(x: np.ndarray, sr: int, arms: dict[str, Arm]) -> dict[str, dict]:
    """区間の中の、鳴らし方ごとの数（この道具の頭の 1 と 2）。"""
    seconds = x.size / sr
    x_energy = view_energy(x, sr)
    part_energy: dict[int, dict[str, np.ndarray]] = {}  # 同じパートの音（全体の解析の鳴らし方で共通）は、1 度だけ測る

    def energy_of(part: np.ndarray) -> dict[str, np.ndarray]:
        if id(part) not in part_energy:
            part_energy[id(part)] = view_energy(part, sr)
        return part_energy[id(part)]

    out: dict[str, dict] = {}
    for name, arm in arms.items():
        y = arm.mix(x.size)
        y_energy = view_energy(y, sr)
        row: dict = {"stft": float(multi_resolution_stft_distance(x, _match_rms(y, x))["total"]), "ab": {}, "own": {}, "outside": {}, "kit": {}}
        for cls in M0_CLASSES:
            times = arm.times(cls)
            if cls not in arm.own or cls not in arm.parts or times.size == 0:
                continue
            src = arm.sources[cls]
            row["outside"][cls] = [int(np.sum((src < 0.0) | (src >= seconds))), int(times.size)]
            row["kit"][cls] = arm.kit.n_samples(cls)
            own_energy = view_energy(arm.own[cls], sr)
            for key, ref, est in (("ab", x_energy, y_energy), ("own", energy_of(arm.parts[cls]), own_energy)):
                cells = diff_cells(ref, est, sr, times)
                if cells:
                    row[key][cls] = cells
        if name == "whole":  # キットにする前の、パートの音の差（全体の解析 − 切り出しの解析）
            row["part"] = {cls: diff_cells(energy_of(arms["cut"].parts[cls]), energy_of(arm.parts[cls]), sr, arm.times(cls))
                           for cls in M0_CLASSES if cls in arms["cut"].parts and cls in arm.parts and arm.times(cls).size}
        out[name] = row
    return out


def loud_times(a: Analysis, cls: str) -> np.ndarray:
    """その種類の打のうち、大きい打（その曲の大きい打 ＝ 95 パーセンタイル、から `LOUD_DB` 以内）の時刻。"""
    own = [(h.time, level) for h, level in zip(a.hits, a.levels_db) if h.cls == cls and level is not None]
    if not own:
        return np.zeros(0)
    times, levels = np.array(own).T
    return times[levels >= np.percentile(levels, 95) - LOUD_DB]


@dataclass
class SongEnergy:
    """曲の全体の、`view_energy`（累積和）: 元のステムと、プラグインと同じキット（全体から 24 個）で鳴らした音。"""

    stem: dict[str, np.ndarray]
    mix: dict[str, np.ndarray]  # 再現の全部
    own: dict[str, dict[str, np.ndarray]]  # 種類ごとの、その種類だけを鳴らした音
    parts: dict[str, dict[str, np.ndarray]]  # 種類ごとの、パートの音


def song_energy(x_full: np.ndarray, sr: int, whole: Analysis) -> SongEnergy:
    kit = kit_from(kit_candidates(whole), whole, KIT_SIZE)
    n = x_full.size
    own, mix = {}, np.zeros(n)
    for cls, y in _render_classes(whole.hits, kit, n).items():
        mix += y
        if cls in M0_CLASSES and cls in whole.parts:
            own[cls] = view_energy(y, sr)
    return SongEnergy(view_energy(x_full, sr), view_energy(mix, sr), own, {cls: view_energy(whole.parts[cls][:n], sr) for cls in own})


def song_blocks(x_full: np.ndarray, sr: int, whole: Analysis, block_sec: float = BLOCK_SEC, energy: SongEnergy | None = None) -> dict[str, list[dict]]:
    """曲の全体を `block_sec` 秒ごとに分けたときの、種類ごとの、打ごとの差の中央値（この道具の頭の 3）。

    「その種類だけを鳴らした音 − そのパートの音」（own）と、「再現の全部 − 元のステム」（ab）の両方。キットは、プラグインと同じ（全体から 24 個）。
    数えるのは、大きい打だけ（`loud_times`）。
    """
    energy = energy or song_energy(x_full, sr, whole)
    x_energy, y_energy = energy.stem, energy.mix
    out: dict[str, list[dict]] = {}
    for cls, own in energy.own.items():
        times = loud_times(whole, cls)
        part = energy.parts[cls]
        blocks: dict[int, dict] = {}
        for w_name, w_start, w_end in HIT_WINDOWS:
            for view, _ in VIEWS:
                for key, ref, est in (("own", part, own), ("ab", x_energy, y_energy)):
                    d, t = hit_diffs(ref[view], est[view], sr, times, w_start, w_end)
                    index = np.floor(t / block_sec).astype(int)
                    for k in np.unique(index):
                        sel = d[index == k]
                        if sel.size >= BLOCK_MIN_HITS:
                            b = blocks.setdefault(int(k), {"start": float(k * block_sec), "n": 0})
                            b["n"] = max(b["n"], int(sel.size))
                            b.setdefault(key, {}).setdefault(w_name, {})[view] = float(np.median(sel))
        out[cls] = [blocks[k] for k in sorted(blocks)]
    return out


def song_sections(x_full: np.ndarray, sr: int, whole: Analysis, section_sec: float = SECTION_SEC, energy: SongEnergy | None = None) -> dict[str, list[dict]]:
    """曲の全体を `section_sec` 秒ごとに分けたときの、「全体」と「区間のキット」の差（この道具の頭の 4）。

    どちらも、打とパートの音は同じ（全体の解析）で、キットの音を、曲の全体から選ぶか、その区間の中から選ぶか、だけが違う ＝ 「全体」だけが足りなければ、
    違う区間の音が当たっている。終わりの区間が、半分より短くなるときは、手前の区間に足す（区間が 1 つだけの短い曲では、差は 0）。
    数えるのは、大きい打（`loud_times`）だけ。窓は、次の打（小さい打も）の手前で切る（鳴っている音が、そこで止まるので）。`whole`・`near` は、「その種類だけを
    鳴らした音 − そのパートの音」のまとめ（`summarize_diffs`）、`pair` は、同じ打どうしの差（全体 − 区間のキット）で、小さい打・大きい打の割合（`pair_shares`）。"""
    energy = energy or song_energy(x_full, sr, whole)
    n, cands = x_full.size, kit_candidates(whole)
    kit_whole = kit_from(cands, whole, KIT_SIZE)
    count = max(int(n / sr / section_sec + 0.5), 1)
    starts = np.arange(count) * section_sec
    near = {cls: np.zeros(n) for cls in energy.own}  # 区間ごとに、その区間のキットで鳴らした音を、つないだもの
    for k in range(count):
        t0, t1 = starts[k], (starts[k + 1] if k + 1 < count else n / sr)
        i0, i1 = int(t0 * sr), (int(t1 * sr) if k + 1 < count else n)
        kit_near = kit_from([s for s in cands if t0 <= s.time < t1], whole, KIT_SIZE)
        for cls, layers in kit_whole.parts.items():  # 区間の中に候補の無い種類は、全体のキットのまま
            kit_near.parts.setdefault(cls, layers)
        for cls, y in render_window(whole.hits, kit_near, i0, i1).items():
            if cls in near:
                near[cls][i0:i1] = y
    out: dict[str, list[dict]] = {}
    for cls, y in near.items():
        times, loud = np.array([h.time for h in whole.hits if h.cls == cls]), loud_times(whole, cls)
        section_of = lambda t: np.searchsorted(starts, t, side="right") - 1
        played = {"whole": energy.own[cls], "near": view_energy(y, sr)}
        found = [{"start": float(starts[k]), "end": float(starts[k + 1]) if k + 1 < count else n / sr, "n": int(np.sum(section_of(loud) == k)), "whole": {}, "near": {}, "pair": {}}
                 for k in range(count)]
        for w_name, w_start, w_end in HIT_WINDOWS:
            for view, _ in VIEWS:
                diffs = {}
                for arm, est in played.items():  # 窓は、どちらも同じ（打は同じ）＝ 差は、同じ打どうしで並ぶ
                    d, t = hit_diffs(energy.parts[cls][view], est[view], sr, times, w_start, w_end)
                    use = np.isin(t, loud)
                    diffs[arm], at = d[use], section_of(t[use])
                for k, section in enumerate(found):
                    for arm, d in diffs.items():
                        if cell := summarize_diffs(d[at == k]):
                            section[arm].setdefault(w_name, {})[view] = cell
                    if cell := pair_shares(diffs["whole"][at == k], diffs["near"][at == k]):
                        section["pair"].setdefault(w_name, {})[view] = cell
        out[cls] = found
    return out


def pair_shares(whole: np.ndarray, near: np.ndarray) -> dict | None:
    """同じ打を、2 つのキットで鳴らしたときの差（`hit_diffs` の値どうし）: 「全体」の方が `PAIR_DB` を超えて小さい打の割合（less）と、大きい打の割合（more）。

    音の変わらない曲でも、キットの音が入れ替われば、小さい打も大きい打も出る（同じくらいずつ）＝ 見るのは、`less` そのものではなく、`less − more`。"""
    if whole.size < PAIR_MIN_HITS:
        return None
    d = np.maximum(whole, -PAIR_FLOOR_DB) - np.maximum(near, -PAIR_FLOOR_DB)
    return {"n": int(d.size), "less": float(np.mean(d < -PAIR_DB)), "more": float(np.mean(d > PAIR_DB))}


def lacking(section: dict, window: str, view: str) -> float | None:
    """「全体」のキットの方が小さい打の割合 − 大きい打の割合（4 の表の値）。値の無い所は None。"""
    pair = section["pair"].get(window, {}).get(view)
    return pair["less"] - pair["more"] if pair else None


def measure_song(song_id: str, song_dir: Path, wav: Path, model: str | None, max_seconds: float = 60.0, start_sec: float | None = None,
                 hits: list[Hit] | None = None, more_kit: int = 72, tone_db: float = 2.0, render: bool = False) -> dict:
    """1 曲を測る。`hits`（ファイルの頭からの時刻）を渡すと、採譜の代わりに使う（テスト用。`model` が無いとき）。"""
    x_full, sr = load_mono(str(wav), None)
    start = resolve_start(song_dir, x_full, sr, start_sec, load=lambda path, target_sr: load_mono(str(path), target_sr)[0])
    whole = analyze(x_full, sr, model, hits=hits, kit_size=0)
    x, arms = window_arms(x_full, sr, whole, start, max_seconds, model, hits, more_kit, tone_db)
    energy = song_energy(x_full, sr, whole)
    row = {"song": song_id, "seconds": x_full.size / sr, "start": int(start * sr) / sr, "window": x.size / sr,
           "arms": window_numbers(x, sr, arms), "blocks": song_blocks(x_full, sr, whole, energy=energy), "sections": song_sections(x_full, sr, whole, energy=energy)}
    if render:
        write_renders(song_dir, x, sr, arms)
    return row


def write_renders(song_dir: Path, x: np.ndarray, sr: int, arms: dict[str, Arm]) -> None:
    """聞き比べ用の音と打点（`listen_diff.py` が読む名前と形。音は、`run_eval.py --render` と同じく、最大値を 0.9 にそろえる）。"""
    import soundfile as sf

    from drumeval.labels import save_hits_midi

    sf.write(song_dir / "original_cut.wav", x.astype(np.float32), sr)
    for name, arm in arms.items():
        y = arm.mix(x.size)
        sf.write(song_dir / f"rerender_midi_{RENDER_TAGS[name]}.wav", (y / (np.max(np.abs(y)) + 1e-9) * 0.9).astype(np.float32), sr)
        save_hits_midi(arm.hits, song_dir / f"hits_model_{RENDER_TAGS[name]}.mid")


def clock(sec: float) -> str:
    return f"{int(sec) // 60}:{int(sec) % 60:02d}"


def _db(v: float | None) -> str:
    return "—" if v is None else f"{v:+.1f}".replace("-", "−")


def _cell(row: dict, arm: str, key: str, cls: str, window: str, view: str) -> float | None:
    s = row["arms"].get(arm, {}).get(key, {}).get(cls, {}).get(window, {}).get(view)
    return s["med"] if s else None


def _median(values: list[float | None]) -> float | None:
    v = [x for x in values if x is not None]
    return float(np.median(v)) if v else None


def _pooled_low(rows: list[dict], arm: str, key: str, cls: str, window: str, view: str) -> float | None:
    """`HIT_BANDS_HIT_OFF_DB` を超えて足りない打の割合（全部の曲の打をまとめて数える）。値の無い曲は、数えない。"""
    found = [s for r in rows if (s := r["arms"].get(arm, {}).get(key, {}).get(cls, {}).get(window, {}).get(view))]
    return sum(s["low"] * s["n"] for s in found) / sum(s["n"] for s in found) if found else None


def _cells(rows: list[dict], names: list[tuple[str, str]], key: str, cls: str, window: str, view: str) -> str:
    """表 2 の 1 つの欄: 鳴らし方ごとの中央値（曲が 2 つ以上なら、曲の中央値）と、かっこの中に、足りない打の割合（%）。"""
    med = "／".join(_db(_median([_cell(r, a, key, cls, window, view) for r in rows])) for a, _ in names)
    low = [_pooled_low(rows, a, key, cls, window, view) for a, _ in names]
    return med if all(v is None for v in low) else med + "（" + "／".join("—" if v is None else f"{100 * v:.0f}" for v in low) + "）"


def report(rows: list[dict], header: list[str]) -> str:
    """結果の Markdown。"""
    names = [(a, n) for a, n in ARMS if any(a in r["arms"] for r in rows)]
    label = "／".join(n for _, n in names)
    lines = [f"# 曲の全体の解析と、切り出しだけの解析の比べ（{date.today().isoformat()}）", "", *header, ""]
    lines += ["- どれも、MIDI の情報（時刻・種類・強さ）だけで、キットを鳴らした音。**切り出し** ＝ 区間だけを解析（`run_eval.py` と同じ）、**全体** ＝ 曲の全体を"
              "解析（**プラグインと同じ条件**）、**区間のキット** ＝ 全体の解析のまま、キットの音だけを、区間の中の打から選ぶ、**全体・多い音** ＝ "
              "全体の解析のまま、キットの音を増やす。**全体・音色**、**多い音・音色** ＝ キットは、そのまま、打の強さを、少しだけ動かして、その打の音色に"
              "近い音に当てる（試し。プラグインには無い）。",
              "- 差は、どれも、打ごとの差の中央値（dB）。負 ＝ 再現の方が小さい。どの数字も、聞いて確かめたものではない。", ""]

    lines += ["## 1. 区間での距離と、区間の外の音が当たる打", "",
              "距離は、多重解像度の STFT 距離（音量をそろえる。小さいほど近い）。「区間の外の音」は、「全体」で、打に当たったキットの音が、区間の外から切り出されたもの"
              "（打の数。ほかの区間の音でも、音が同じなら、害は無い）。", "",
              "| 曲 | 曲の長さ | 区間 | " + " | ".join(n for _, n in names) + " | 全体 − 切り出し | 区間の外の音（キック、スネア、ハイハット） |",
              "|---|---|---|" + "---|" * len(names) + "---|---|"]
    for r in rows:
        out = r["arms"]["whole"]["outside"]
        lines.append(f"| {r['song']} | {clock(r['seconds'])} | {clock(r['start'])}〜{clock(r['start'] + r['window'])} | "
                     + " | ".join(f"{r['arms'][a]['stft']:.3f}" for a, _ in names)
                     + f" | {r['arms']['whole']['stft'] - r['arms']['cut']['stft']:+.3f} | "
                     + "、".join(f"{out[c][0]}／{out[c][1]}" if c in out else "—" for c in M0_CLASSES) + " |")
    if len(rows) > 1:
        diff = [r["arms"]["whole"]["stft"] - r["arms"]["cut"]["stft"] for r in rows]
        total = [[sum(r["arms"]["whole"]["outside"].get(c, [0, 0])[i] for r in rows) for i in (0, 1)] for c in M0_CLASSES]
        lines.append("| 平均 | | | " + " | ".join(f"{np.mean([r['arms'][a]['stft'] for r in rows]):.3f}" for a, _ in names)
                     + f" | {np.mean(diff):+.3f}（悪い {sum(d > 0 for d in diff)}／{len(diff)} 曲） | "
                     + "、".join(f"{100 * a / b:.0f}%" if b else "—" for a, b in total) + " |")
    lines.append("")

    lines += ["## 2. 打の位置での差（区間の中）", "",
              f"値は「{label}」の順。「その種類だけ」 ＝ その種類だけを鳴らした音 − そのパートの音（キットの音の違いが、はっきり出る）。「再現の全部」 ＝ 再現の全部 − "
              "元のステム（プラグインの「元のステム／再現」と同じ比べ）。**尾（打の 150〜400 ms 後）が負 ＝ 伸びない。頭（−5〜25 ms）の 4 kHz から上が負 ＝ こもる・"
              f"キレが無い。** かっこの中は、{HIT_BANDS_HIT_OFF_DB:g} dB を超えて足りない打の割合（%。同じ順。曲をまとめた行は、全部の打で数える）。", ""]
    columns = (("尾", "all", "own"), ("尾", "all", "ab"), ("頭", "high", "own"), ("頭", "high", "ab"))
    for cls in M0_CLASSES:
        if not any(cls in r["arms"]["whole"]["own"] for r in rows):
            continue
        lines += [f"### {CLASS_NAMES[cls]}", "",
                  "| 曲 | 打 | 尾（その種類だけ） | 尾（再現の全部） | 頭の 4 kHz から上（その種類だけ） | 頭の 4 kHz から上（再現の全部） |", "|---|---|---|---|---|---|"]
        for r in rows:
            n = r["arms"]["whole"]["outside"].get(cls)
            lines.append(f"| {r['song']} | {n[1] if n else 0} | "
                         + " | ".join(_cells([r], names, key, cls, w, v) for w, v, key in columns) + " |")
        if len(rows) > 1:
            lines.append("| 曲の中央値 | | " + " | ".join(_cells(rows, names, key, cls, w, v) for w, v, key in columns) + " |")
        lines.append("")

    part_columns = (("頭", "high", "頭の 4 kHz から上"), ("尾", "all", "尾"))
    lines += ["### パートの音の差（全体の解析 − 切り出しの解析）", "",
              "キットにする前の、パート分けの結果の差（打ごとの差の中央値）。負 ＝ 曲の全体で分けると、その種類の音が、ほかのパートに、より多く行っている"
              "（「その種類だけ」の差には、出ない分）。", "",
              "| 曲 | " + " | ".join(f"{CLASS_NAMES[c]}: {label}" for c in M0_CLASSES for _, _, label in part_columns) + " |", "|---|" + "---|" * (len(M0_CLASSES) * len(part_columns))]
    part_rows = [[_cell(r, "whole", "part", c, w, v) for c in M0_CLASSES for w, v, _ in part_columns] for r in rows]
    lines += [f"| {r['song']} | " + " | ".join(_db(v) for v in values) + " |" for r, values in zip(rows, part_rows)]
    if len(rows) > 1:
        lines.append("| 曲の中央値 | " + " | ".join(_db(_median([v[i] for v in part_rows])) for i in range(len(part_rows[0]))) + " |")
    lines.append("")

    lines += [f"## 3. どこを聞くか（曲の全体、{BLOCK_SEC:g} 秒ごと）", "",
              f"「全体」（プラグインと同じ条件）で、曲の頭から {BLOCK_SEC:g} 秒ごとに見た、その種類だけの差の中央値の、いちばん小さい所と、いちばん大きい所（時刻は、ファイルの"
              f"頭から。大きい打だけで数える。{BLOCK_SEC:g} 秒の中の打が {BLOCK_MIN_HITS} より少ない所は、数えない。かっこの中は、同じ所の「再現の全部」の差）。**小さい所 ＝ 伸びない・こもる音が"
              "当たっている所、大きい所 ＝ 伸びすぎる・明るすぎる音が当たっている所。** 小さい所と大きい所の開きが大きい曲は、曲の途中で、その種類の音が変わっている"
              "疑い。", "",
              "| 曲 | 種類 | 尾のいちばん小さい所 | 尾のいちばん大きい所 | 頭の 4 kHz から上の、いちばん小さい所 | いちばん大きい所 |", "|---|---|---|---|---|---|"]
    for r in rows:
        for cls in M0_CLASSES:
            cells = []
            for w, v in (("尾", "all"), ("頭", "high")):
                found = [(b["own"][w][v], b.get("ab", {}).get(w, {}).get(v), b["start"]) for b in r["blocks"].get(cls, []) if v in b.get("own", {}).get(w, {})]
                for pick in (min, max):
                    if found:
                        own, ab, at = pick(found, key=lambda t: t[0])
                        cells.append(f"{clock(at)}〜 {_db(own)}（{_db(ab)}）")
                    else:
                        cells.append("—")
            if any(c != "—" for c in cells):
                lines.append(f"| {r['song']} | {CLASS_NAMES[cls]} | " + " | ".join(cells) + " |")
    lines.append("")

    lines += [f"## 4. 違う区間の音が当たって、足りなくなっている所（曲の全体、{SECTION_SEC:g} 秒ごと）", "",
              f"曲の頭から {SECTION_SEC:g} 秒ごとに、同じ打を、「全体」のキットと「区間のキット」（打とパートの音は同じで、キットの音を、曲の全体から選ぶか、その区間から選ぶか、"
              f"だけの違い）で鳴らして、打ごとに比べた。値は、「全体」の方が {PAIR_DB:g} dB を超えて小さい打 − 大きい打（%。大きい打 ＝ その種類の大きい打から {LOUD_DB:g} dB 以内、だけで数える。"
              f"かっこの中は、数えた打の数）。**小さい打の方が、ずっと多ければ、違う区間の音が当たって、足りなくなっている。** 「印の付いた区間の数／全部」と、印の付いた区間（差が {100 * SUSPECT_SHARE:g} 点以上）の"
              "時刻。印が無ければ、差のいちばん大きい所。1 と 2 の表は、曲の中の 1 か所だけなので、響きの変わる所が、その外にある曲は、ここで見て、その時刻を聞く。印は、「足りない」ことの印で、"
              "音の変わる曲でも、足りなくならない区間には、付かない（読み方は、`analysis/README.md`）。", "",
              "| 曲 | 種類 | " + " | ".join(label for _, _, label in SECTION_VIEWS) + " |", "|---|---|" + "---|" * len(SECTION_VIEWS)]
    shown = False
    for r in rows:
        for cls in M0_CLASSES:
            sections = r.get("sections", {}).get(cls, [])
            if len(sections) < 2:  # 1 つだけなら、全体と区間は同じ
                continue
            shown, cells = True, []
            for w, v, _ in SECTION_VIEWS:
                found = [(gap, sec) for sec in sections if (gap := lacking(sec, w, v)) is not None]

                def text(sec: dict) -> str:
                    pair = sec["pair"][w][v]
                    return f"{clock(sec['start'])}〜 {100 * pair['less']:.0f}−{100 * pair['more']:.0f}（{pair['n']}）"

                marked = [text(sec) for gap, sec in found if gap >= SUSPECT_SHARE]
                worst = f"（差のいちばん大きい所: {text(max(found, key=lambda t: t[0])[1])}）" if found and not marked else ""
                cells.append(f"{len(marked)}／{len(found)}" + (f": **{'、'.join(marked)}**" if marked else worst))
            lines.append(f"| {r['song']} | {CLASS_NAMES[cls]} | " + " | ".join(cells) + " |")
    if not shown:
        lines.append(f"| （{1.5 * SECTION_SEC:g} 秒より長い曲が無い） |" + " |" * (1 + len(SECTION_VIEWS)))
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems_dir", help="ステムのフォルダ（run_eval.py と同じ形。正解の打も、パート別の録音も、要らない）")
    ap.add_argument("--model", required=True, help="ONNX の採譜モデル（同じ名前の .json が隣に要る）")
    ap.add_argument("--only", default=None, help="曲 ID をコンマ区切りで指定すると、その曲だけ測る（例: a05,a09）")
    ap.add_argument("--max-seconds", type=float, default=60.0, help="比べる区間の長さ（秒。run_eval.py と同じ既定）")
    ap.add_argument("--start", type=float, default=None, help="比べる区間の頭（秒。start.txt のある曲は、start.txt が優先。無ければ、run_eval.py と同じ自動検出）")
    ap.add_argument("--more-kit", type=int, default=72, help="「全体・多い音」の、種類ごとの音の数（0 で、この鳴らし方を省く）")
    ap.add_argument("--tone", type=float, default=2.0, metavar="dB",
                    help="「全体・音色」「多い音・音色」で、打の強さを動かす幅（既定 2。0 で、この 2 つを省く）")
    ap.add_argument("--render", action="store_true",
                    help="聞き比べ用の WAV と打点を、曲のフォルダに書く（original_cut.wav、rerender_midi_<" + "・".join(RENDER_TAGS.values())
                         + ">.wav。listen_diff.py --a whole --b wnear --blind で並べて聞ける）。元のステムの音が入る ＝ data/ の外に置かない")
    ap.add_argument("--out", default=None, help="Markdown の出力先。省略時は標準出力")
    ap.add_argument("--json", default=None, help="全部の数（窓と見方の全部、15 秒ごとの値の全部）を、JSON でも書く先")
    args = ap.parse_args(argv)
    if args.max_seconds <= 0 or args.more_kit < 0 or not 0.0 <= args.tone <= 6.0:
        ap.error("--max-seconds は 0 より大きい数、--more-kit は 0 以上の数、--tone は 0〜6（dB）")

    stems_dir = Path(args.stems_dir)
    if not stems_dir.is_dir():
        print(f"フォルダが無い: {stems_dir.resolve()}", file=sys.stderr)
        return 1
    songs = list_songs(stems_dir)
    if args.only:
        wanted = {w.strip() for w in args.only.split(",") if w.strip()}
        missing = wanted - {s[0] for s in songs}
        if missing:
            print(f"--only の曲が無い: {'、'.join(sorted(missing))}（{stems_dir.resolve()}）", file=sys.stderr)
            return 1
        songs = [s for s in songs if s[0] in wanted]
    if not songs:
        print(f"音声ファイルが見つからない: {stems_dir.resolve()}", file=sys.stderr)
        return 1

    rows = []
    for song_id, song_dir, wav in songs:
        model = resolve_model_path(args.model, song_id)
        if not Path(model).exists():
            print(f"モデルが無い: {model}", file=sys.stderr)
            return 1
        print(f"{song_id} ({wav.name}) ...", file=sys.stderr, flush=True)
        in_own_folder = song_dir != stems_dir  # 音声が直接並んだ形では、書き出す音の名前が、曲どうしでぶつかる
        if args.render and not in_own_folder:
            print(f"{song_id}: 曲のフォルダが無いので、聞き比べ用の音は書かない", file=sys.stderr)
        rows.append(measure_song(song_id, song_dir, wav, model, args.max_seconds, args.start, more_kit=args.more_kit, tone_db=args.tone,
                                 render=args.render and in_own_folder))

    header = [f"- モデル: `{Path(args.model).stem}`", f"- ステム: `{stems_dir}` の {len(rows)} 曲",
              f"- キットの音は、種類ごとに {KIT_SIZE} 個まで（「全体・多い音」は {args.more_kit} 個まで）" if args.more_kit else f"- キットの音は、種類ごとに {KIT_SIZE} 個まで"]
    md = report(rows, header)
    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps({"model": Path(args.model).stem, "stems_dir": str(stems_dir), "kit_size": KIT_SIZE, "more_kit": args.more_kit, "tone_db": args.tone,
                                               "block_sec": BLOCK_SEC, "songs": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"書き出し: {args.json}", file=sys.stderr)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md, encoding="utf-8")
        print(f"書き出し: {args.out}", file=sys.stderr)
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
