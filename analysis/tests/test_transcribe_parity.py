"""採譜の一致の検査（transcribe_parity.py）そのものを確かめる。C++ の出力の代わりに、Python の結果を同じ形式で書いたものを使う。

本物の C++（`TranscribeTest`）との比較は CI の transcribe-parity で行う。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import transcribe_parity  # noqa: E402


def _write_like_cpp(work: Path, name: str, feature_shift: float = 0.0, prob_shift: float = 0.0, drop_hit: bool = False, time_shift: float = 0.0,
                    gain_scale: float = 1.0, level_input: bool | None = None) -> None:
    ref = np.load(work / f"python_{name}.npz")
    out = work / f"cpp_{name}"
    out.mkdir(exist_ok=True)
    feat = ref["features"].copy()
    feat[3, 5] += feature_shift
    prob = ref["probs"].copy()
    prob[7, 0] += prob_shift
    feat.astype(np.float32).tofile(out / "features.f32")
    prob.astype(np.float32).tofile(out / "probs.f32")
    rows = [(t + time_shift, c) for t, c in zip(ref["times"], ref["classes"])]
    if drop_hit:
        rows = rows[:-1]
    (out / "hits.csv").write_text("time_sec,class,probability\n" + "".join(f"{t:.9f},{c},0.9\n" for t, c in rows), encoding="utf-8")
    info = {"seconds": 1.0, "frames": int(feat.shape[0]), "mels": int(feat.shape[1]), "milliseconds": {},
            "level_input": bool(ref["levelled"]) if level_input is None else level_input, "input_gain": f"{float(ref['gain']) * gain_scale:.17f}"}
    (out / "info.json").write_text(json.dumps(info), encoding="utf-8")


def test_make_and_check(tmp_path, capsys):
    pytest.importorskip("onnxruntime")
    work = tmp_path / "work"
    assert transcribe_parity.main(["make", str(work), "--seconds", "6"]) == 0
    assert {f"{n}.wav" for n in transcribe_parity.STEMS} <= {p.name for p in work.iterdir()}
    ref = np.load(work / "python_stereo_48000.npz")
    assert ref["features"].shape[1] == 64 and ref["probs"].shape[0] == ref["features"].shape[0] and len(ref["classes"]) > 5

    # 入力の音量をそろえる経路: json に input_level を足したモデルの写しと、音量の違う 3 本のステム
    level_dir = work / transcribe_parity.LEVEL_DIR
    level_names = [name for name, _, _ in transcribe_parity.LEVEL_STEMS]
    assert {f"{n}.wav" for n in level_names} <= {p.name for p in level_dir.iterdir()}
    meta = json.loads((level_dir / "crnn_synth_v0_level.json").read_text(encoding="utf-8"))
    assert meta["input_level"] == {"stat": "peak", "dbfs": transcribe_parity.LEVEL_DBFS}
    gains = {n: float(np.load(level_dir / f"python_{n}.npz")["gain"]) for n in level_names}
    assert gains["loud_44100"] < 0.25 and gains["quiet_48000"] > 10.0  # 大きい音は下げ、小さい音は上げる
    assert not bool(ref["levelled"]) and float(ref["gain"]) == 1.0  # 元のモデル（json に input_level が無い）は、そろえない

    # 対数メルの床の高さの経路: json の features に log_scale を足したモデルの写しと、音量の違う 2 本のステム
    scale_dir = work / transcribe_parity.SCALE_DIR
    scale_names = [name for name, _, _ in transcribe_parity.SCALE_STEMS]
    assert {f"{n}.wav" for n in scale_names} <= {p.name for p in scale_dir.iterdir()}
    meta = json.loads((scale_dir / "crnn_synth_v0_wide.json").read_text(encoding="utf-8"))
    assert meta["features"]["log_scale"] == transcribe_parity.SCALE_VALUE and meta["features"]["n_mels"] == 64
    assert "log_scale" not in json.loads(transcribe_parity.DEFAULT_MODEL.with_suffix(".json").read_text(encoding="utf-8"))["features"]  # 元のモデルには無い
    # 小さい音（−40 dBFS）は、1000 のままだと、ほぼパワーに比例する区間（値が 0.1 より小さい）。v7 の値（1e10）なら、対数の区間に入る
    wide = np.load(scale_dir / "python_wide_quiet_48000.npz")
    plain = transcribe_parity.python_reference(scale_dir / "wide_quiet_48000.wav", transcribe_parity.DEFAULT_MODEL)
    assert float(plain["features"].max()) < 0.1 and float(wide["features"].max()) > 1.5

    def check(level_changes: dict | None = None, scale_changes: dict | None = None, **changes) -> int:
        for name in transcribe_parity.STEMS:
            _write_like_cpp(work, name)
        for name in level_names:
            _write_like_cpp(level_dir, name)
        for name in scale_names:
            _write_like_cpp(scale_dir, name)
        _write_like_cpp(work, "mono_96000", **changes)
        _write_like_cpp(level_dir, "quiet_48000", **(level_changes or {}))
        _write_like_cpp(scale_dir, "wide_quiet_48000", **(scale_changes or {}))
        code = transcribe_parity.main(["check", str(work)])
        capsys.readouterr()
        return code

    assert check() == 0
    assert check(feature_shift=1e-6, prob_shift=1e-5) == 0  # float の丸めの程度の差は通す
    assert check(feature_shift=1e-2) == 1  # 対数メルが違う
    assert check(prob_shift=1e-2) == 1  # 確率が違う
    assert check(drop_hit=True) == 1  # 打が 1 つ足りない
    assert check(time_shift=0.01) == 1  # 打点が 1 フレームずれている
    assert check(level_changes={"gain_scale": 1.0 + 1e-9}) == 1  # 音量をそろえる倍率が違う
    assert check(level_changes={"level_input": False}) == 1  # C++ が、音量をそろえていない
    assert check(level_changes={"feature_shift": 1e-2}) == 1
    assert check(level_input=True) == 1  # json に input_level が無いのに、C++ がそろえた
    assert check(scale_changes={"feature_shift": 1e-2}) == 1  # log_scale のあるモデルで、対数メルが違う
    assert check(scale_changes={"drop_hit": True}) == 1
    # C++ の出力が無い
    for p in (work / "cpp_mono_16000").iterdir():
        p.unlink()
    assert transcribe_parity.main(["check", str(work)]) == 1
    assert "C++ の出力が無い" in capsys.readouterr().out


def test_onnxruntime_is_loaded_with_telemetry_off(monkeypatch):
    """onnxruntime を読み込む前に、利用状況の送信を切る環境変数を置く。利用者が値を入れていれば、それを変えない。"""
    pytest.importorskip("onnxruntime")
    from drumeval.infer import import_onnxruntime

    monkeypatch.delenv("ORT_DISABLE_TELEMETRY", raising=False)
    assert import_onnxruntime().__name__ == "onnxruntime"
    import os

    assert os.environ["ORT_DISABLE_TELEMETRY"] == "1"
    monkeypatch.setenv("ORT_DISABLE_TELEMETRY", "0")
    import_onnxruntime()
    assert os.environ["ORT_DISABLE_TELEMETRY"] == "0"
    # スクリプトは onnxruntime を直接 import しない（必ず import_onnxruntime を通す）
    root = Path(__file__).resolve().parents[1]
    for path in list(root.glob("*.py")) + list((root / "drumeval").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        direct = [line for line in text.splitlines() if line.strip().startswith(("import onnxruntime", "from onnxruntime"))]
        assert not direct or path.name == "infer.py", (path.name, direct)


def test_copy_tool_with_missing_dependency(tmp_path, capsys):
    """写しの onnxruntime.dll の、取り込む DLL の名前を、1 か所だけ、同じ長さの無い名前に変える。元のフォルダは、変えない。"""
    release = tmp_path / "Release"
    release.mkdir()
    tool = release / "TranscribeTest.exe"
    tool.write_bytes(b"exe")
    original = b"head\x00KERNEL32.dll\x00MSVCP140.dll\x00MSVCP140_1.dll\x00VCRUNTIME140.dll\x00tail"
    (release / "onnxruntime.dll").write_bytes(original)
    copied = transcribe_parity.copy_tool_with_missing_dependency(tool, tmp_path / "copy")
    assert copied == tmp_path / "copy" / "TranscribeTest.exe" and copied.read_bytes() == b"exe"
    patched = (tmp_path / "copy" / "onnxruntime.dll").read_bytes()
    assert patched == original.replace(b"\x00MSVCP140.dll\x00", b"\x00MSVCP14X.dll\x00") and len(patched) == len(original)
    assert b"MSVCP140_1.dll" in patched  # 別の DLL の名前は、そのまま
    assert (release / "onnxruntime.dll").read_bytes() == original

    # 名前が、1 か所でないとき（無い、2 か所）と、onnxruntime.dll が無いとき（Windows 以外のビルド）は、書き換えずに None
    for content in (b"KERNEL32.dll\x00", b"MSVCP140.dll\x00 MSVCP140.dll\x00"):
        (release / "onnxruntime.dll").write_bytes(content)
        assert transcribe_parity.copy_tool_with_missing_dependency(tool, tmp_path / f"copy_{len(content)}") is None
        assert (tmp_path / f"copy_{len(content)}" / "onnxruntime.dll").read_bytes() == content
    (release / "onnxruntime.dll").unlink()
    assert transcribe_parity.copy_tool_with_missing_dependency(tool, tmp_path / "copy_none") is None
    assert "onnxruntime.dll が無い" in capsys.readouterr().out

