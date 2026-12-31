"""採譜の入力の床（試し。`--input-floor`、`sweep_transcription.py` の `floor:-50`）のテスト。

既定（床なし）は、プラグイン（C++）と一致する経路なので、床を足す道を作っても、値が 1 つも変わらないことを、最初に確かめる。
"""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import sweep_transcription  # noqa: E402
from drumeval import save_hits_csv  # noqa: E402
from drumeval.features import FeatureConfig, log_mel, noise_floor_mel  # noqa: E402
from drumeval.infer import check_input_floor, input_floor_mel, transcribe_onnx  # noqa: E402
from drumeval.synth import render  # noqa: E402
from tests.test_extract import _sparse_pattern  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1]
MODEL = TOOLS / "models" / "crnn_synth_v0.onnx"
SR = 22050


def _run(script: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, str(TOOLS / script), *args], capture_output=True, text=True, encoding="utf-8")


def test_floor_equals_the_mean_of_white_noise():
    """床の値は、同じ大きさの白色雑音のメルのパワーの平均と、同じ。"""
    cfg = FeatureConfig(log_scale=1e10)
    rms = 10 ** (-50 / 20)
    x = np.random.default_rng(0).standard_normal(cfg.sr * 20) * rms
    power = np.expm1(log_mel(x, cfg).astype(np.float64)) / cfg.log_scale  # 対数メル → メルのパワー
    got = power[5:-5].mean(axis=0)
    want = noise_floor_mel(rms, cfg)
    keep = want > 0  # 低い帯域には、FFT の点が 1 つも入らないメルがありうる
    assert keep.sum() > 50
    assert np.max(np.abs(10 * np.log10(got[keep] / want[keep]))) < 0.8


def test_no_floor_changes_nothing_and_floor_is_relative_to_the_peak():
    cfg = FeatureConfig(log_scale=1e10)
    y = np.asarray(render(_sparse_pattern(2), sr=SR), dtype=np.float64)
    assert input_floor_mel(y, cfg, None) is None
    np.testing.assert_array_equal(log_mel(y, cfg), log_mel(y, cfg, None))
    np.testing.assert_array_equal(log_mel(y, cfg), log_mel(y, cfg, np.zeros(cfg.n_mels)))
    f = input_floor_mel(y, cfg, -50.0)
    np.testing.assert_allclose(input_floor_mel(0.1 * y, cfg, -50.0), 0.01 * f, rtol=1e-12)  # 音を 20 dB 下げれば、床も 20 dB 下がる
    np.testing.assert_allclose(f, noise_floor_mel(np.max(np.abs(y)) * 10 ** (-50 / 20), cfg), rtol=1e-12)
    assert np.all(log_mel(y, cfg, f) >= log_mel(y, cfg))  # 床は、上げるだけ
    assert not np.any(input_floor_mel(np.zeros(1000), cfg, -50.0))  # 音が無ければ、床も無い


def test_floor_range():
    assert check_input_floor(-50) == -50.0
    for bad in (0.0, 5.0, -5.0, -121.0, float("nan"), float("-inf")):
        with pytest.raises(ValueError):
            check_input_floor(bad)


def test_transcription_with_a_floor_is_repeatable():
    pytest.importorskip("onnxruntime")
    x, sr = render(_sparse_pattern(4), sr=SR), SR
    key = lambda hits: [(h.cls, h.time) for h in hits]  # noqa: E731
    base = key(transcribe_onnx(x, sr, MODEL))
    assert base == key(transcribe_onnx(x, sr, MODEL, input_floor=None)) and base
    # とても低い床は、床の高いモデル（合成音で学習した v0。log_scale 1000）の答えを変えない。乱数を使わないので、2 回とも同じ
    assert key(transcribe_onnx(x, sr, MODEL, input_floor=-110.0)) == base
    assert key(transcribe_onnx(x, sr, MODEL, input_floor=-30.0)) == key(transcribe_onnx(x, sr, MODEL, input_floor=-30.0))
    with pytest.raises(ValueError):
        transcribe_onnx(x, sr, MODEL, input_floor=3.0)


def _stems(root: Path) -> Path:
    hits = _sparse_pattern(4)
    x = render(hits, sr=SR)
    d = root / "stems" / "s01"
    d.mkdir(parents=True)
    sf.write(d / "drums.wav", (0.5 * x / np.max(np.abs(x))).astype(np.float32), SR, subtype="FLOAT")
    (d / "start.txt").write_text("0", encoding="utf-8")
    save_hits_csv(hits, d / "hits.csv")
    return root / "stems"


def test_sweep_and_run_eval_take_the_floor(tmp_path):
    pytest.importorskip("onnxruntime")
    stems = _stems(tmp_path)
    out = tmp_path / "sweep.md"
    assert sweep_transcription.main([str(MODEL), str(stems), "--conditions", "gain:0,floor:-50", "--sweep-at", "floor:-50", "--out", str(out)]) == 0
    md = out.read_text(encoding="utf-8")
    assert "床を、最大値の -50 dB に" in md
    assert sweep_transcription.main([str(MODEL), str(stems), "--conditions", "floor:20"]) == 2  # 範囲の外
    res = tmp_path / "result.md"
    r = _run("run_eval.py", str(stems), "--model", str(MODEL), "--input-floor", "-50", "--out", str(res))
    assert r.returncode == 0, r.stderr
    assert "crnn_synth_v0、入力の床 -50 dB" in res.read_text(encoding="utf-8")
    for bad in (["--input-floor", "-50"], ["--input-floor", "10", "--model", str(MODEL)]):  # モデルが無い、範囲の外
        r = _run("run_eval.py", str(stems), *bad)
        assert r.returncode == 2 and ("--input-floor" in r.stderr or "入力の床" in r.stderr), r.stderr


def test_analyze_stem_writes_the_floor(tmp_path):
    pytest.importorskip("onnxruntime")
    wav = _stems(tmp_path) / "s01" / "drums.wav"
    plain, floored = tmp_path / "plain", tmp_path / "floored"
    assert _run("analyze_stem.py", str(wav), str(plain), "--model", str(MODEL)).returncode == 0
    r = _run("analyze_stem.py", str(wav), str(floored), "--model", str(MODEL), "--input-floor", "-50")
    assert r.returncode == 0, r.stderr
    assert "input_floor_db" not in json.loads((plain / "analysis.json").read_text(encoding="utf-8"))
    assert json.loads((floored / "analysis.json").read_text(encoding="utf-8"))["input_floor_db"] == -50.0
    assert (floored / "kit.json").exists() and "採譜の入力の床" in r.stdout
    assert _run("analyze_stem.py", str(wav), str(floored), "--hits", "x.csv", "--input-floor", "-50").returncode == 2  # モデルが無い
