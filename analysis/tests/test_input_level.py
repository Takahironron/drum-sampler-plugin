"""入力の音量をそろえてから採譜する試し（`--input-level`）と、採譜だけを音量・しきい値ごとに測る道具のテスト。"""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import save_hits_csv  # noqa: E402
from drumeval.infer import input_gain, level_db, parse_input_level, transcribe_onnx  # noqa: E402
from drumeval.synth import render  # noqa: E402
from tests.test_extract import _sparse_pattern  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1]
MODEL = TOOLS / "models" / "crnn_synth_v0.onnx"
HOP = 220


def _sine(amplitude: float, seconds: float = 1.0, sr: int = 22050) -> np.ndarray:
    """1 周期が 20 サンプルの正弦波（山がサンプルの位置に来る。1 コマ ＝ 220 サンプルは、ちょうど 11 周期）。"""
    return amplitude * np.sin(2 * np.pi * np.arange(int(seconds * sr)) / 20.0)


def test_level_measures():
    x = _sine(0.5)
    assert level_db(x, HOP, "peak") == pytest.approx(20 * math.log10(0.5), abs=0.01)
    # 同じ大きさで鳴り続ける音は、どのコマの RMS も同じ ＝ 振幅 ÷ √2
    assert level_db(x, HOP, "p95") == pytest.approx(20 * math.log10(0.5 / math.sqrt(2)), abs=0.05)
    assert level_db(np.zeros(4410), HOP, "peak") == float("-inf") and level_db(np.zeros(4410), HOP, "p95") == float("-inf")
    assert level_db(np.zeros(0), HOP, "peak") == float("-inf") and level_db(np.zeros(10), HOP, "p95") == float("-inf")  # 1 コマに満たない
    with pytest.raises(ValueError):
        level_db(x, HOP, "rms")


def test_p95_is_not_pulled_by_one_spike():
    x = _sine(0.05, seconds=2.0)
    spiked = x.copy()
    spiked[1000] = 1.0  # 1 サンプルだけの山
    assert level_db(spiked, HOP, "peak") == pytest.approx(0.0, abs=1e-9)
    assert level_db(spiked, HOP, "p95") == pytest.approx(level_db(x, HOP, "p95"), abs=0.1)


def test_parse_and_gain():
    assert parse_input_level("peak:-15") == ("peak", -15.0)
    assert parse_input_level("p95:-30.5") == ("p95", -30.5)
    for bad in ("rms:-30", "peak", "-15", "gain:-6", "peak:abc"):
        with pytest.raises(ValueError):
            parse_input_level(bad)
    x = _sine(0.5)
    g = input_gain(x, HOP, "peak:-12")
    assert level_db(x * g, HOP, "peak") == pytest.approx(-12.0, abs=1e-6)
    assert level_db(x * input_gain(x, HOP, "p95:-30"), HOP, "p95") == pytest.approx(-30.0, abs=1e-6)
    assert input_gain(np.zeros(4410), HOP, "peak:-15") == 1.0  # 音が無いときは、何もしない


def test_transcription_does_not_depend_on_input_volume_when_levelled():
    """音量をそろえてから採譜すると、同じ音を小さくして渡しても、同じ打点が出る。既定（そろえない）は、今まで通り。"""
    pytest.importorskip("onnxruntime")
    sr = 22050
    x = render(_sparse_pattern(4), sr=sr)
    loud = transcribe_onnx(x, sr, MODEL, input_level="peak:-15")
    quiet = transcribe_onnx(0.02 * x, sr, MODEL, input_level="peak:-15")  # 34 dB 小さい
    assert loud and [(h.cls, round(h.time, 6)) for h in loud] == [(h.cls, round(h.time, 6)) for h in quiet]
    plain = transcribe_onnx(x, sr, MODEL)
    assert [(h.cls, h.time) for h in plain] == [(h.cls, h.time) for h in transcribe_onnx(x, sr, MODEL, None, None)]
    assert len(transcribe_onnx(0.02 * x, sr, MODEL)) != len(plain)  # そろえないと、小さい音では打が減る（この違いを消すのが目的）
    # 44.1 kHz で渡しても、音量は、モデルが見る音（間引いた後）で測る
    x44 = render(_sparse_pattern(4), sr=44100)
    a = transcribe_onnx(x44, 44100, MODEL, input_level="p95:-30")
    b = transcribe_onnx(0.1 * x44, 44100, MODEL, input_level="p95:-30")
    assert a and [(h.cls, round(h.time, 6)) for h in a] == [(h.cls, round(h.time, 6)) for h in b]


def _stems(tmp_path: Path) -> Path:
    """同じ演奏を、そのままの音量（s01）と 20 dB 小さく（s02）置く。s03 は、正解の無い曲。"""
    import soundfile as sf

    sr = 22050
    hits = _sparse_pattern(4)
    x = render(hits, sr=sr)
    x = 0.8 * x / np.max(np.abs(x))
    for name, gain, labeled in (("s01", 1.0, True), ("s02", 0.1, True), ("s03", 1.0, False)):
        d = tmp_path / "stems" / name
        d.mkdir(parents=True)
        sf.write(d / "drums.wav", (gain * x).astype(np.float32), sr, subtype="FLOAT")
        (d / "start.txt").write_text("0", encoding="utf-8")
        if labeled:
            save_hits_csv(hits, d / "hits.csv")
    return tmp_path / "stems"


def test_sweep_tool_writes_tables(tmp_path):
    pytest.importorskip("onnxruntime")
    import sweep_transcription

    stems = _stems(tmp_path)
    out = tmp_path / "sweep.md"
    assert sweep_transcription.main([str(MODEL), str(stems), "--out", str(out), "--conditions", "gain:-6,peak:-15", "--sweep-at", "peak:-15"]) == 0
    md = out.read_text(encoding="utf-8")
    assert "## 1. 曲ごとの音量と M0-1" in md and "## 2. 入力の音量ごとの F" in md and "### 入力: peak:-15" in md
    assert "2 曲（正解のある曲 2、疑似正解の曲 0）" in md and "| s03 |" not in md  # 正解の無い曲は数えない
    rows = {line.split("|")[1].strip(): [c.strip() for c in line.split("|")[1:-1]] for line in md.splitlines() if line.startswith("| s0")}
    heads = [c.strip() for c in next(line for line in md.splitlines() if line.startswith("| 曲 |")).split("|")[1:-1]]
    peak = heads.index("最大値（dBFS）")
    assert float(rows["s01"][peak]) == pytest.approx(-1.9, abs=0.2) and float(rows["s02"][peak]) == pytest.approx(-21.9, abs=0.2)
    # 音量をそろえた列は、20 dB 小さい曲でも同じ値になる。「そのまま」の行は、いつも出る
    levelled = heads.index("M0-1（peak:-15）")
    assert rows["s01"][levelled] == rows["s02"][levelled]
    assert "| そのまま |" in md and "| -6 dB |" in md and "| peak:-15 |" in md and "| モデルの値 |" in md


def test_sweep_tool_rejects_bad_input(tmp_path):
    import sweep_transcription

    stems = _stems(tmp_path)
    assert sweep_transcription.main([str(MODEL), str(stems), "--conditions", "rms:-30"]) == 2
    assert sweep_transcription.main([str(MODEL), str(tmp_path / "無い")]) == 1
    empty = tmp_path / "empty"
    (empty / "s01").mkdir(parents=True)
    assert sweep_transcription.main([str(MODEL), str(empty)]) == 1


def test_run_eval_takes_input_level(tmp_path):
    pytest.importorskip("onnxruntime")
    stems = _stems(tmp_path)
    out = tmp_path / "result.md"
    script = TOOLS / "run_eval.py"
    r = subprocess.run([sys.executable, str(script), str(stems), "--model", str(MODEL), "--input-level", "peak:-15", "--only", "s01,s02", "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    md = out.read_text(encoding="utf-8")
    assert md.count("crnn_synth_v0、入力 peak:-15") == 2
    # 同じ演奏なので、音量をそろえれば、20 dB 小さい曲でも同じ数の打が出る
    rows = [[c.strip() for c in line.split("|")[1:-1]] for line in md.splitlines() if line.startswith("| s0")]
    heads = [c.strip() for c in md.splitlines()[2].split("|")[1:-1]]
    counts = heads.index("推定の打（種類別）")
    assert rows[0][counts] == rows[1][counts] and rows[0][counts]
    for bad in (["--input-level", "rms:-30", "--model", str(MODEL)], ["--input-level", "peak:-15"]):  # 物差しの名前が違う、モデルが無い
        r = subprocess.run([sys.executable, str(script), str(stems), *bad], capture_output=True, text=True)
        assert r.returncode == 2 and ("--input-level" in r.stderr or "入力の音量" in r.stderr), r.stderr


def test_eval_egmd_does_not_write_thresholds_with_input_level(tmp_path, capsys):
    """しきい値をモデルの設定に書くのは、プラグインと同じ条件（音量をそろえない）で選んだときだけ。"""
    import eval_egmd

    args = ["model.onnx", str(tmp_path), "--split", "validation", "--write-thresholds", "--input-level", "peak:-15"]
    assert eval_egmd.main(args) == 2 and "--input-level" in capsys.readouterr().err
    assert eval_egmd.main(["model.onnx", str(tmp_path), "--input-level", "loud"]) == 2
