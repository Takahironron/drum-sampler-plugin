"""ONNX の採譜モデルを ONNX Runtime で動かして打点を出す（プラグイン側と同じ経路）。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .features import FeatureConfig, log_mel, noise_floor_mel, pick_hits
from .labels import Hit


def import_onnxruntime():
    """onnxruntime を読み込んで返す。読み込む前に、利用状況の送信（テレメトリ）を切る。

    onnxruntime の公式の配布物（pip 版も。1.31.0 で確認）は、利用状況を Microsoft に送る機能が既定で有効（同梱の Privacy.md）。
    初期化の前に環境変数 `ORT_DISABLE_TELEMETRY=1` があると、そのプロセスでは送信の仕組みも端末の識別子も作られない。
    すでに値が入っていれば、それに従う。onnxruntime を使う所は、直接 import せずにこれを呼ぶ。
    """
    import os

    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    import onnxruntime

    return onnxruntime


def resample_to(x: np.ndarray, sr: int, sr_target: int) -> np.ndarray:
    """学習（`egmd.load_audio`）と同じ多相フィルタで間引く。線形補間（np.interp）だと高域が残って学習時と入力がずれる。
    C++ に移すときも同じ（窓付き sinc か多相）にする。"""
    from math import gcd

    from scipy.signal import resample_poly

    if sr == sr_target:
        return x
    g = gcd(int(sr), int(sr_target))
    return resample_poly(np.asarray(x, dtype=np.float64), sr_target // g, sr // g)


def load_meta(onnx_path: str | Path) -> tuple[FeatureConfig, tuple[str, ...], float | dict[str, float]]:
    """返り値のしきい値は、json に `thresholds`（種類別）があればその辞書、無ければ `threshold`（1 つ）。"""
    meta = json.loads(Path(onnx_path).with_suffix(".json").read_text(encoding="utf-8"))
    cfg = FeatureConfig(**meta["features"])
    if not cfg.log_scale > 0:  # 対数メルの log(1 + log_scale × パワー)。C++（`readModelInfo`）も、0 以下なら止まる
        raise ValueError(f"採譜モデルの json の features.log_scale がおかしい: {cfg.log_scale!r}（{Path(onnx_path).with_suffix('.json')}）")
    thr = meta.get("thresholds") or float(meta.get("threshold", 0.5))
    return cfg, tuple(meta["classes"]), thr


# 入力の音量をそろえる（2026-12-19 に評価の道具で試し、2026-12-20 にモデルの json の項目にした）。
# モデルは音量をそろえずに対数メルを見るので、学習した音量から外れると答えが変わる（E-GMD の録音は最大値の中央が −15 dBFS、
# 学習の増強は −12〜+6 dB。−1 dBFS の生音の標本では、12〜18 dB 下げた方が合う。
# `docs/phase0/結果/2026-12-19_採譜v6_生音の標本と入力の音量.md`、`2026-12-20_採譜v6_区分Aでの結果と頭の打の正解.md`）。
# モデルの json に `"input_level": {"stat": "peak", "dbfs": -15.0}` があれば、間引いた後の音の最大値をその値にそろえてから
# 対数メルを作る。C++（`plugin/Source/Analysis/Features.cpp` の `inputGain`、`Transcriber::transcribe`）も同じ（CI の transcribe-parity）。
LEVEL_STATS = ("peak", "p95")  # 評価の道具（--input-level）で選べる物差し
MODEL_LEVEL_STATS = ("peak",)  # モデルの json に書ける物差し（C++ にあるもの）
SILENCE_LEVEL = 1e-6  # これ以下（−120 dBFS）は、音が無いとみなして、そろえない


def level_linear(x: np.ndarray, hop: int, stat: str = "peak") -> float:
    """音量の物差し（振幅）。

    - `peak`: 最大値。
    - `p95`: `hop` サンプル（モデルの 1 コマ、約 10 ms）ごとの RMS の、上から 5% の値（大きい打のあるコマの大きさ。
      1 つだけ飛び出た山に引きずられない）。
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if stat == "peak":
        return float(np.max(np.abs(x))) if x.size else 0.0
    if stat == "p95":
        n = x.size // hop
        return float(np.percentile(np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1)), 95.0)) if n else 0.0
    raise ValueError(f"音量の物差しは {'・'.join(LEVEL_STATS)} のどれか: {stat}")


def level_db(x: np.ndarray, hop: int, stat: str = "peak") -> float:
    """音量の物差し（dBFS）。音が無ければ −inf。"""
    v = level_linear(x, hop, stat)
    return 20.0 * math.log10(v) if v > 0.0 else float("-inf")


def parse_input_level(spec: str) -> tuple[str, float]:
    """`"peak:-15"` → `("peak", -15.0)`。形が違えば ValueError。"""
    stat, sep, value = str(spec).partition(":")
    if not sep or stat not in LEVEL_STATS:
        raise ValueError(f"入力の音量は「物差し:dBFS」の形で書く（物差しは {'・'.join(LEVEL_STATS)}。例: peak:-15）: {spec}")
    return stat, float(value)


def format_input_level(stat: str, dbfs: float) -> str:
    """`("peak", -15.0)` → `"peak:-15"`（`parse_input_level` で、同じ値に戻る）。"""
    short = f"{dbfs:g}"
    return f"{stat}:{short if float(short) == dbfs else repr(float(dbfs))}"


def input_gain(x: np.ndarray, hop: int, spec: str) -> float:
    """`x` の音量を `spec`（例 `"peak:-15"`）にそろえる係数。音が無い（−120 dBFS 以下）ときは 1。

    式は「目標の振幅 ÷ いまの値」（C++ の `inputGain` と同じ）。
    """
    stat, target = parse_input_level(spec)
    now = level_linear(x, hop, stat)
    return 10.0 ** (target / 20.0) / now if now > SILENCE_LEVEL else 1.0


def model_input_level(onnx_path: str | Path) -> str | None:
    """モデルの json の `input_level`（`{"stat": "peak", "dbfs": -15.0}`）を、`"peak:-15"` の形で返す。項目が無ければ None。

    json に書ける物差しは `peak` だけ（プラグインの C++ にあるもの）。ほかの値や、形が違うときは ValueError
    （Python だけが黙って別の音量で採譜する、ということが起きないように）。
    """
    meta = json.loads(Path(onnx_path).with_suffix(".json").read_text(encoding="utf-8"))
    value = meta.get("input_level")
    if value is None:
        return None
    stat, dbfs = (value.get("stat"), value.get("dbfs")) if isinstance(value, dict) else (None, None)
    if stat not in MODEL_LEVEL_STATS or isinstance(dbfs, bool) or not isinstance(dbfs, (int, float)) or not math.isfinite(dbfs):
        raise ValueError(f"モデルの json の input_level は {{\"stat\": \"peak\", \"dbfs\": 数}} の形で書く: {value!r}（{Path(onnx_path).with_suffix('.json')}）")
    return format_input_level(stat, float(dbfs))


def resolve_input_level(onnx_path: str | Path, override: str | None = None) -> str | None:
    """採譜の前に入力の音量をそろえる条件（`"peak:-15"` の形。そろえないなら None）。

    - `override` が None: モデルの json の `input_level` に従う（プラグインと同じ）。
    - `"none"`: json にあっても、そろえない（比べるため）。
    - `"peak:-15"`、`"p95:-30"` の形: その値でそろえる（評価の道具の `--input-level`）。
    """
    if override is None:
        return model_input_level(onnx_path)
    if override == "none":
        return None
    parse_input_level(override)
    return override


# 入力の床（試し。2026-12-31。評価の道具の `--input-floor` だけ。モデルの json にも、プラグイン・C++ にも、無い）。
# v7 は、対数メルの床（`log_scale`）を 1e10 まで下げたので、とても小さい音まで見る。曲から分けたステムには、ほかの楽器の漏れや、分離の跡が、
# ごく小さく残っていて、それをハイハットやスネアとして拾う。メルのパワーに、「音の最大値より何 dB か小さい白色雑音」と同じだけの一定の値を
# 足すと、それより小さい音は、床に埋まる。乱数を使わないので、同じ入力なら、同じ答え。
# `docs/phase0/結果/2026-12-31_採譜v7_区分Aでの結果と入力の床.md`
FLOOR_RANGE_DB = (-120.0, -10.0)


def check_input_floor(floor_db: float) -> float:
    """床の高さ（音の最大値から何 dB か。例: −50）。範囲の外と、数でない値は ValueError。"""
    v = float(floor_db)
    if not math.isfinite(v) or not FLOOR_RANGE_DB[0] <= v <= FLOOR_RANGE_DB[1]:
        raise ValueError(f"入力の床は、音の最大値から何 dB か（{FLOOR_RANGE_DB[0]:g}〜{FLOOR_RANGE_DB[1]:g}。例: -50）: {floor_db}")
    return v


def input_floor_mel(x: np.ndarray, cfg: FeatureConfig, floor_db: float | None) -> np.ndarray | None:
    """`x`（cfg.sr のモノラル。音量をそろえた後）の最大値より `floor_db` dB の所に置く床を、メルのパワーで返す。None なら、足さない。"""
    if floor_db is None:
        return None
    return noise_floor_mel(level_linear(x, cfg.hop, "peak") * 10.0 ** (check_input_floor(floor_db) / 20.0), cfg)


def resolve_thresholds(onnx_path: str | Path, override: float | dict[str, float] | None = None) -> float | dict[str, float]:
    """打点を拾うしきい値。`override` が None ならモデルの json の値、数なら全部の種類にその値、
    辞書（例 `{"hihat": 0.7}`）なら、その種類だけを替えて、ほかはモデルの json の値。"""
    _, classes, thr = load_meta(onnx_path)
    if override is None:
        return thr
    if not isinstance(override, dict):
        return float(override)
    unknown = [c for c in override if c not in classes]
    if unknown:
        raise ValueError(f"しきい値の種類がモデルに無い: {'、'.join(unknown)}（モデルの種類: {'、'.join(classes)}）")
    base = dict(thr) if isinstance(thr, dict) else {c: float(thr) for c in classes}
    return {**{c: float(base.get(c, 0.5)) for c in classes}, **{c: float(v) for c, v in override.items()}}


def transcribe_onnx(x: np.ndarray, sr: int, onnx_path: str | Path, threshold: float | dict[str, float] | None = None,
                    input_level: str | None = None, input_floor: float | None = None) -> list[Hit]:
    """ステム（モノラル）→ 打点。間引き → 入力の音量をそろえる（モデルの json に `input_level` があれば）→ 対数メル → 推論 → 打点を拾う。

    既定（`threshold` も `input_level` も `input_floor` も None）は、モデルの json の通りで、C++（`plugin/Source/Analysis/` の
    `Transcriber::transcribe`）と一致する。`threshold`（数か、種類ごとの辞書）、`input_level`（`"none"`、`"peak:-15"`、`"p95:-30"`）、
    `input_floor`（音の最大値から何 dB か。例: −50）は、評価の道具が条件を変えて比べるためのもの（`resolve_thresholds`、
    `resolve_input_level`、`input_floor_mel`）。
    """
    ort = import_onnxruntime()

    cfg, classes, _ = load_meta(onnx_path)
    thr = resolve_thresholds(onnx_path, threshold)
    level = resolve_input_level(onnx_path, input_level)
    if sr != cfg.sr:
        x = resample_to(x, sr, cfg.sr)
    if level is not None:
        x = np.asarray(x, dtype=np.float64) * input_gain(x, cfg.hop, level)
    feat = log_mel(x, cfg, input_floor_mel(x, cfg, input_floor))[None]  # [1, T, M]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    out = sess.run(None, {sess.get_inputs()[0].name: feat})[0]
    # 出力は、単精度の [1, コマ, 種類]。C++（`Transcriber::run`）と同じ所で、同じ理由の文で止まる（2026-12-25。C++ は、出力を単精度の数として
    # 読むので、型の違うモデルを通すと、確保の外を読む。CI の pipeline parity の「断るモデル」）
    if getattr(out, "ndim", 0) != 3 or out.shape[0] != 1 or out.shape[2] != len(classes):
        raise ValueError(f"モデルの出力の形が [1, frames, classes] ではない: {getattr(out, 'shape', None)}（{onnx_path}）")
    if out.dtype != np.float32:
        raise ValueError(f"モデルの出力が、単精度の浮動小数点ではない: {out.dtype}（{onnx_path}）")
    return pick_hits(out[0], cfg, classes, thr)
