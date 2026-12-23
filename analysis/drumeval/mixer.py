"""パートごとのチャンネル（EQ → コンプ → 音量 → 定位）の参照実装。プラグインの `Mixer`（`plugin/Source/Mixer.cpp`）と同じ式。

プラグインは、種類（kick、snare、hihat、tom、cymbal）ごとに 1 つのチャンネルを持つ。その種類の音（モノラル）を
EQ → コンプ → 音量 → 定位 の順に通して、左右に出す。ここはその計算を Python で書いたもので、同じ設定なら
1 サンプル単位で同じ結果になる（`engine_parity.py` と CI で確かめる）。式や既定値を変えるときは、両方を変える。

- EQ: ローカット（12 dB/oct）、低域（シェルフ）、中域（ピーク）、高域（シェルフ）。係数は Audio EQ Cookbook（Robert Bristow-Johnson）の式。
  増減が 0 dB の帯は、何もしないのと同じ。ローカットは `LOW_CUT_OFF_HZ` 以下なら通さない。
- コンプ: 1 サンプルごとの大きさ（dB）がしきい値を超えた分を比で下げる。折れ目は `COMP_KNEE_DB` の幅でなだらか。
  下げる量を、アタックとリリースの時定数でならす。先読みは無い。
- 定位: 中央で左右とも 1 倍、端で片方が √2 倍（足した強さが一定）。
- ミュートとソロ: ソロのチャンネルが 1 つでもあれば、ソロのチャンネルだけを鳴らす。ミュートはソロより強い。
- 既定の設定（EQ とコンプは切、0 dB、中央）では、入った音がそのまま左右に出る。

設定は `mix.json`（キットのフォルダに置く）に書く。項目の名前は `StripSettings` のものと同じ（`save_mix`、`load_mix`）。

Phase 0 のエフェクトの当てはめの試作（`fx.py`）は別のチェーン（リバーブ込み、コンプ無し）。Phase 2 で当てはめを
プラグインに入れるときは、ここのチェーンを目標にする（当てはめた設定が、そのままプラグインの設定になる）。
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from .extract import SAMPLE_LEAD_SEC, Kit, render_midi
from .labels import COARSE_CLASSES, Hit, to_coarse

LOW_CUT_OFF_HZ = 20.0  # ローカットの周波数がこれ以下なら、ローカットを通さない
COMP_KNEE_DB = 6.0  # コンプの折れ目の幅（固定）
COMP_FLOOR = 1e-6  # コンプが見る大きさの下限（−120 dB）
SHELF_Q = 0.70710678118654752440  # 1/√2（ローカットとシェルフ）

# 種類ごとの EQ の周波数の既定値（低域、中域、高域）。プラグインの `StripSettings::defaultsFor` と同じ
DEFAULT_EQ_FREQS: dict[str, tuple[float, float, float]] = {
    "kick": (60.0, 400.0, 4000.0),
    "snare": (200.0, 1000.0, 6000.0),
    "hihat": (300.0, 3000.0, 10000.0),
    "tom": (100.0, 500.0, 5000.0),
    "cymbal": (300.0, 3000.0, 10000.0),
}


@dataclass
class StripSettings:
    """1 つのチャンネルの設定。名前と既定値は、プラグインの `kit::StripSettings`（と `mix.json`）と同じ。"""

    gain_db: float = 0.0  # 音量
    pan: float = 0.0  # 定位（−1 = 左、0 = 中央、+1 = 右）
    mute: bool = False
    solo: bool = False

    eq_on: bool = False
    low_cut_hz: float = 20.0  # ローカット（12 dB/oct）。LOW_CUT_OFF_HZ 以下なら通さない
    low_gain_db: float = 0.0  # 低域（シェルフ）
    low_freq: float = 100.0
    mid_gain_db: float = 0.0  # 中域（ピーク）
    mid_freq: float = 1000.0
    mid_q: float = 0.9
    high_gain_db: float = 0.0  # 高域（シェルフ）
    high_freq: float = 8000.0

    comp_on: bool = False
    threshold_db: float = -18.0
    ratio: float = 4.0
    attack_ms: float = 10.0
    release_ms: float = 120.0
    makeup_db: float = 0.0


Mix = dict[str, StripSettings]


def defaults_for(cls: str) -> StripSettings:
    """その種類の既定値（EQ の周波数が種類ごとに違う。ほかは同じ）。"""
    s = StripSettings()
    if cls in DEFAULT_EQ_FREQS:
        s.low_freq, s.mid_freq, s.high_freq = DEFAULT_EQ_FREQS[cls]
    return s


def default_mix() -> Mix:
    return {c: defaults_for(c) for c in COARSE_CLASSES}


# ---------------------------------------------------------------------------
# EQ（2 次のフィルター。係数は a0 = 1 に正規化した (b, a)）
# ---------------------------------------------------------------------------

def _usable_frequency(hz: float, sr: float) -> float:
    """フィルターの周波数は、サンプリング周波数の半分の少し手前まで。"""
    return min(max(hz, 10.0), 0.45 * sr)


def _normalised(b0: float, b1: float, b2: float, a0: float, a1: float, a2: float) -> tuple[list[float], list[float]]:
    return [b0 / a0, b1 / a0, b2 / a0], [1.0, a1 / a0, a2 / a0]


def low_cut_coefficients(hz: float, sr: float) -> tuple[list[float], list[float]]:
    """12 dB/oct のハイパス（Q = 1/√2）。"""
    w0 = 2.0 * math.pi * _usable_frequency(hz, sr) / sr
    cosw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * SHELF_Q)
    return _normalised((1.0 + cosw) / 2.0, -(1.0 + cosw), (1.0 + cosw) / 2.0, 1.0 + alpha, -2.0 * cosw, 1.0 - alpha)


def low_shelf_coefficients(hz: float, gain_db: float, sr: float) -> tuple[list[float], list[float]]:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * _usable_frequency(hz, sr) / sr
    cosw = math.cos(w0)
    beta = 2.0 * math.sqrt(a) * (math.sin(w0) / (2.0 * SHELF_Q))
    return _normalised(a * ((a + 1.0) - (a - 1.0) * cosw + beta),
                       2.0 * a * ((a - 1.0) - (a + 1.0) * cosw),
                       a * ((a + 1.0) - (a - 1.0) * cosw - beta),
                       (a + 1.0) + (a - 1.0) * cosw + beta,
                       -2.0 * ((a - 1.0) + (a + 1.0) * cosw),
                       (a + 1.0) + (a - 1.0) * cosw - beta)


def peak_coefficients(hz: float, gain_db: float, q: float, sr: float) -> tuple[list[float], list[float]]:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * _usable_frequency(hz, sr) / sr
    cosw = math.cos(w0)
    alpha = math.sin(w0) / (2.0 * max(0.05, q))
    return _normalised(1.0 + alpha * a, -2.0 * cosw, 1.0 - alpha * a, 1.0 + alpha / a, -2.0 * cosw, 1.0 - alpha / a)


def high_shelf_coefficients(hz: float, gain_db: float, sr: float) -> tuple[list[float], list[float]]:
    a = 10.0 ** (gain_db / 40.0)
    w0 = 2.0 * math.pi * _usable_frequency(hz, sr) / sr
    cosw = math.cos(w0)
    beta = 2.0 * math.sqrt(a) * (math.sin(w0) / (2.0 * SHELF_Q))
    return _normalised(a * ((a + 1.0) + (a - 1.0) * cosw + beta),
                       -2.0 * a * ((a - 1.0) + (a + 1.0) * cosw),
                       a * ((a + 1.0) + (a - 1.0) * cosw - beta),
                       (a + 1.0) - (a - 1.0) * cosw + beta,
                       2.0 * ((a - 1.0) - (a + 1.0) * cosw),
                       (a + 1.0) - (a - 1.0) * cosw - beta)


def eq_sections(s: StripSettings, sr: float) -> list[tuple[list[float], list[float]]]:
    """EQ を通す順のフィルター（ローカット → 低域 → 中域 → 高域）。"""
    sections = []
    if s.low_cut_hz > LOW_CUT_OFF_HZ:
        sections.append(low_cut_coefficients(s.low_cut_hz, sr))
    sections.append(low_shelf_coefficients(s.low_freq, s.low_gain_db, sr))
    sections.append(peak_coefficients(s.mid_freq, s.mid_gain_db, s.mid_q, sr))
    sections.append(high_shelf_coefficients(s.high_freq, s.high_gain_db, sr))
    return sections


def apply_eq(x: np.ndarray, sr: float, s: StripSettings) -> np.ndarray:
    """EQ を通す（`s.eq_on` は見ない。切のときに通さないのは `process_strip`）。"""
    y = np.asarray(x, dtype=np.float64)
    for b, a in eq_sections(s, sr):
        y = lfilter(b, a, y)  # 転置直接型 II（プラグインの Biquad と同じ計算の順）
    return y


# ---------------------------------------------------------------------------
# コンプ
# ---------------------------------------------------------------------------

def gain_reduction_db(level_db: np.ndarray | float, threshold_db: float, ratio: float) -> np.ndarray:
    """その大きさ（dB）のときに下げる量（dB、0 以上）。折れ目は `COMP_KNEE_DB` の幅でなだらか。"""
    slope = 1.0 - 1.0 / max(1.0, ratio)
    over = np.asarray(level_db, dtype=np.float64) - threshold_db
    knee = slope * (over + COMP_KNEE_DB / 2.0) ** 2 / (2.0 * COMP_KNEE_DB)
    return np.where(2.0 * over >= COMP_KNEE_DB, slope * over, np.where(2.0 * over > -COMP_KNEE_DB, knee, 0.0))


def compress(x: np.ndarray, sr: float, s: StripSettings) -> np.ndarray:
    """コンプを通す（`s.comp_on` は見ない）。"""
    x = np.asarray(x, dtype=np.float64)
    level = 20.0 * np.log10(np.maximum(np.abs(x), COMP_FLOOR))
    target = gain_reduction_db(level, s.threshold_db, s.ratio)
    attack = math.exp(-1.0 / (max(0.01, s.attack_ms) * 0.001 * sr))
    release = math.exp(-1.0 / (max(0.01, s.release_ms) * 0.001 * sr))
    env = np.empty(x.size)
    e = 0.0
    for i, g in enumerate(target.tolist()):  # 下げる量を増やす向きはアタック、戻す向きはリリースの時定数
        e = (attack if g > e else release) * (e - g) + g
        env[i] = e
    return x * 10.0 ** ((s.makeup_db - env) / 20.0)


# ---------------------------------------------------------------------------
# チャンネルと、まとめ
# ---------------------------------------------------------------------------

def pan_gains(pan: float) -> tuple[float, float]:
    """定位 → 左右の倍率。中央で両方 1、端で片方が √2（足した強さが一定）。"""
    theta = (min(max(pan, -1.0), 1.0) + 1.0) * (math.pi / 4.0)
    return math.cos(theta) / math.cos(math.pi / 4.0), math.sin(theta) / math.sin(math.pi / 4.0)


def process_strip(x: np.ndarray, sr: float, s: StripSettings) -> np.ndarray:
    """EQ → コンプ → 音量（モノラルのまま。ミュート・ソロと定位は `mix_parts`）。"""
    y = np.asarray(x, dtype=np.float64)
    if s.eq_on:
        y = apply_eq(y, sr, s)
    if s.comp_on:
        y = compress(y, sr, s)
    return y * 10.0 ** (s.gain_db / 20.0)


def audible_classes(mix: Mix) -> set[str]:
    """鳴らす種類。ソロが 1 つでもあれば、ソロの種類だけ。ミュートはソロより強い。"""
    full = {c: mix.get(c) or defaults_for(c) for c in COARSE_CLASSES}
    any_solo = any(s.solo for s in full.values())
    return {c for c, s in full.items() if not s.mute and (not any_solo or s.solo)}


def mix_parts(parts: dict[str, np.ndarray], sr: float, mix: Mix | None = None) -> np.ndarray:
    """種類ごとのモノラルの音を、それぞれのチャンネルに通して足す。戻り値は (サンプル数, 2)。"""
    mix = mix or {}
    n = max((np.asarray(x).size for x in parts.values()), default=0)
    out = np.zeros((n, 2))
    audible = audible_classes(mix)
    for cls, x in parts.items():
        if cls not in audible:
            continue
        s = mix.get(cls) or defaults_for(cls)
        y = process_strip(x, sr, s)
        left, right = pan_gains(s.pan)
        out[: y.size, 0] += y * left
        out[: y.size, 1] += y * right
    return out


def render_mix(hits: list[Hit], kit: Kit, mix: Mix | None = None, duration: float | None = None) -> np.ndarray:
    """MIDI の情報だけでキットを鳴らし（`render_midi`）、種類ごとのチャンネルを通す。プラグインのメインの出力と同じ音。(サンプル数, 2)。

    時間の進め方もプラグインと同じにする: 各音は打点の位置から頭を鳴らし（立ち上がりは `SAMPLE_LEAD_SEC` 後）、チャンネルを
    通した後で、その長さだけ前に詰める（ホストが遅れを補正するのと同じ）。既定の設定なら、左右とも `render_midi` と同じ音。
    """
    sr = kit.sr
    lead = int(round(SAMPLE_LEAD_SEC * sr))
    if duration is None:
        duration = max((h.time for h in hits), default=0.0) + 1.5
    n = int(duration * sr)
    shifted = [replace(h, time=(int(round(h.time * sr)) + lead) / sr) for h in hits]
    parts = {}
    for cls in kit.parts:
        sub = [h for h in shifted if to_coarse(h.cls) == cls]
        parts[cls] = render_midi(sub, kit, duration=(n + lead + 0.5) / sr)
    return mix_parts(parts, sr, mix)[lead : lead + n]


# ---------------------------------------------------------------------------
# mix.json
# ---------------------------------------------------------------------------

def mix_to_dict(mix: Mix, sparse: bool = False) -> dict[str, dict]:
    """`mix.json` の形。`sparse` なら、その種類の既定値と違う項目だけを書く。"""
    out: dict[str, dict] = {}
    for cls in COARSE_CLASSES:
        if cls not in mix:
            continue
        d = asdict(mix[cls])
        if sparse:
            base = asdict(defaults_for(cls))
            d = {k: v for k, v in d.items() if v != base[k]}
        out[cls] = d
    return out


def mix_from_dict(data: dict) -> Mix:
    """`mix.json` の中身 → 設定。無い種類と無い項目は既定値、知らない項目は読み飛ばす。型が違えば ValueError。"""
    if not isinstance(data, dict):
        raise ValueError("ミックスの設定が、種類ごとの表になっていない")
    mix = default_mix()
    for cls in COARSE_CLASSES:
        d = data.get(cls)
        if d is None:
            continue
        if not isinstance(d, dict):
            raise ValueError(f"ミックスの設定の {cls} が、項目の表になっていない")
        s = mix[cls]
        for f in fields(StripSettings):
            if f.name not in d:
                continue
            v = d[f.name]
            if f.type == "bool":
                if not isinstance(v, bool):
                    raise ValueError(f"ミックスの設定の {cls}.{f.name} が true か false でない")
                setattr(s, f.name, v)
            else:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    raise ValueError(f"ミックスの設定の {cls}.{f.name} が数でない")
                setattr(s, f.name, float(v))
    return mix


def save_mix(path: str | Path, mix: Mix, sparse: bool = False) -> None:
    Path(path).write_text(json.dumps(mix_to_dict(mix, sparse), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def load_mix(path: str | Path) -> Mix:
    return mix_from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
