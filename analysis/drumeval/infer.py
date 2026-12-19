"""ONNX の採譜モデルを ONNX Runtime で動かして打点を出す（プラグイン側と同じ経路）。"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .features import FeatureConfig, log_mel, pick_hits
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
    thr = meta.get("thresholds") or float(meta.get("threshold", 0.5))
    return cfg, tuple(meta["classes"]), thr


# 入力の音量の物差し（試し。2026-12-19）。モデルは音量をそろえずに対数メルを見るので、学習した音量から外れると答えが変わる
# （E-GMD の録音は最大値の中央が −15 dBFS、学習の増強は −12〜+6 dB。−1 dBFS の生音の標本では、12〜18 dB 下げた方が合う。
# `docs/phase0/結果/2026-12-19_採譜v6_生音の標本と入力の音量.md`）。
LEVEL_STATS = ("peak", "p95")


def level_db(x: np.ndarray, hop: int, stat: str = "peak") -> float:
    """音量の物差し（dBFS）。音が無ければ −inf。

    - `peak`: 最大値。
    - `p95`: `hop` サンプル（モデルの 1 コマ、約 10 ms）ごとの RMS の、上から 5% の値（大きい打のあるコマの大きさ。
      1 つだけ飛び出た山に引きずられない）。
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if stat == "peak":
        v = float(np.max(np.abs(x))) if x.size else 0.0
    elif stat == "p95":
        n = x.size // hop
        v = float(np.percentile(np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1)), 95.0)) if n else 0.0
    else:
        raise ValueError(f"音量の物差しは {'・'.join(LEVEL_STATS)} のどれか: {stat}")
    return 20.0 * math.log10(v) if v > 0.0 else float("-inf")


def parse_input_level(spec: str) -> tuple[str, float]:
    """`"peak:-15"` → `("peak", -15.0)`。形が違えば ValueError。"""
    stat, sep, value = str(spec).partition(":")
    if not sep or stat not in LEVEL_STATS:
        raise ValueError(f"入力の音量は「物差し:dBFS」の形で書く（物差しは {'・'.join(LEVEL_STATS)}。例: peak:-15）: {spec}")
    return stat, float(value)


def input_gain(x: np.ndarray, hop: int, spec: str) -> float:
    """`x` の音量を `spec`（例 `"peak:-15"`）にそろえる係数。音が無い（−120 dBFS 未満）ときは 1。"""
    stat, target = parse_input_level(spec)
    now = level_db(x, hop, stat)
    return 10.0 ** ((target - now) / 20.0) if now > -120.0 else 1.0


def transcribe_onnx(x: np.ndarray, sr: int, onnx_path: str | Path, threshold: float | None = None,
                    input_level: str | None = None) -> list[Hit]:
    """`input_level`（例 `"peak:-15"`）を渡すと、間引いた後の音の音量をそろえてから対数メルを作る。

    **`input_level` は試し**（評価の道具の `--input-level`）。C++ の側（`plugin/Source/Analysis/`）には、まだ無い。
    既定（None）は、今まで通りで、C++ と一致する。製品に入れると決めたら、モデルの `.json` に書く形で、両方に入れる。
    """
    ort = import_onnxruntime()

    cfg, classes, thr = load_meta(onnx_path)
    if sr != cfg.sr:
        x = resample_to(x, sr, cfg.sr)
    if input_level is not None:
        x = np.asarray(x, dtype=np.float64) * input_gain(x, cfg.hop, input_level)
    feat = log_mel(x, cfg)[None]  # [1, T, M]
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    prob = sess.run(None, {sess.get_inputs()[0].name: feat})[0][0]
    return pick_hits(prob, cfg, classes, thr if threshold is None else threshold)
