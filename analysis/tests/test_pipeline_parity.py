"""解析の全体の一致の検査（pipeline_parity.py）のうち、`real`（本物のモデルと、本物の録音だけで比べる）の作りを確かめる。

C++ のプログラム（`AnalyzeStem`）の代わりに、同じ引数を受けて、Python の参照実装で結果を書く小さいスクリプトを使う
（本物の C++ との比較は、CI の transcribe-parity の `run` と、手元の `real`）。
"""

import json
import stat
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pipeline_parity  # noqa: E402
from drumeval import Hit  # noqa: E402
from drumeval.synth import render  # noqa: E402

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="代わりのプログラムを、スクリプトの 1 行目（#!）で走らせる")


def _stems(folder: Path, names: list[str], seconds: float = 6.0) -> None:
    import soundfile as sf

    sr, beat = 22050, 0.5
    for k, name in enumerate(names):
        n = int(seconds / beat) - 2
        hits = sorted([Hit(0.1 + j * beat, "kick" if j % 2 == 0 else "snare", 100 - 5 * (j % 3)) for j in range(n)]
                      + [Hit(0.1 + (j + 0.5) * beat, "hihat_closed", 70 + 10 * (j % 2)) for j in range(n)], key=lambda h: h.time)
        x = render(hits, sr=sr, duration=seconds) * (0.8 - 0.2 * k)
        (folder / name).mkdir(parents=True)
        if k % 2:  # 24 bit のステレオ（分け直したステムの形）
            sf.write(folder / name / "drums.wav", np.stack([x, 0.9 * x], axis=1), sr, subtype="PCM_24")
        else:
            sf.write(folder / name / "drums.wav", x.astype(np.float32), sr, subtype="PCM_16")
    (folder / "notes").mkdir()  # `drums.wav` の無いフォルダは、数えない


def _tool(path: Path, mode: str) -> Path:
    """`AnalyzeStem` と同じ引数（ステム、結果のフォルダ、--model、--threads）を受ける、代わりのプログラム。"""
    analysis = Path(__file__).resolve().parents[1]
    path.write_text(f"""#!{sys.executable}
import sys
from pathlib import Path

sys.path.insert(0, {str(analysis)!r})
import pipeline_parity

wav, out = Path(sys.argv[1]), Path(sys.argv[2])
model = Path(sys.argv[sys.argv.index("--model") + 1])
(out.parent / (out.name + ".args")).write_text(" ".join(sys.argv[3:]), encoding="utf-8")
if {mode!r} == "fail":
    print("読めない", file=sys.stderr)
    sys.exit(3)
pipeline_parity.python_reference(wav, model, out)
if {mode!r} == "differ":
    mid = out / "hits.mid"
    data = bytearray(mid.read_bytes())
    data[-5] ^= 1
    mid.write_bytes(bytes(data))
""", encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_real_compares_every_stem_and_cleans_up(tmp_path, capsys):
    """`real`: フォルダの全部のステムを、頭から終わりまで比べる。一致したステムの写しと結果は消し、まとめを JSON に書く。"""
    pytest.importorskip("onnxruntime")
    stems = tmp_path / "stems"
    _stems(stems, ["a01", "a02"])
    work = tmp_path / "work"
    tool = _tool(tmp_path / "same_tool", "same")
    assert pipeline_parity.main(["real", str(work), "--tool", str(tool), "--stems-dir", str(stems), "--threads", "2"]) == 0
    out = capsys.readouterr().out
    assert "2 本（合わせて 12 秒、" in out and out.rstrip().endswith("モデル crnn_synth_v0.onnx: 一致")
    summary = json.loads((work / "pipeline_real.json").read_text(encoding="utf-8"))
    assert summary["all_same"] is True and [s["name"] for s in summary["stems"]] == ["a01", "a02"]
    assert [(s["subtype"], s["channels"], s["same"]) for s in summary["stems"]] == [("PCM_16", 1, True), ("PCM_24", 2, True)]
    assert all(abs(s["seconds"] - 6.0) < 0.01 and s["hits"] > 20 and s["kit"] > 3 for s in summary["stems"])
    folder = work / pipeline_parity.SUBFOLDER
    left = sorted(p.name for p in folder.iterdir())
    assert left == ["cpp_a01.args", "cpp_a02.args"], left  # 写しと、2 つの結果のフォルダは、消してある
    assert (folder / "cpp_a01.args").read_text(encoding="utf-8").endswith("--threads 2")


def test_real_keeps_what_differs_and_reports_failures(tmp_path, capsys):
    """食い違ったステムの分は、残す（調べるため）。プログラムが失敗したら、終了コード 1 で、言ったことを出す。本数と長さは、減らせる。"""
    pytest.importorskip("onnxruntime")
    stems = tmp_path / "stems"
    _stems(stems, ["a01", "a02"])
    folder_of = lambda work: work / pipeline_parity.SUBFOLDER  # noqa: E731

    work = tmp_path / "differ"
    args = ["--stems-dir", str(stems), "--max-stems", "1", "--stem-seconds", "4"]
    assert pipeline_parity.main(["real", str(work), "--tool", str(_tool(tmp_path / "differ_tool", "differ")), *args]) == 1
    out = capsys.readouterr().out
    assert "1 本（合わせて 4 秒、" in out and out.rstrip().endswith("不一致") and "hits.mid" in out
    summary = json.loads((work / "pipeline_real.json").read_text(encoding="utf-8"))
    assert summary["all_same"] is False and [s["same"] for s in summary["stems"]] == [False]
    assert {"a01.wav", "python_a01", "cpp_a01"} <= {p.name for p in folder_of(work).iterdir()}
    assert not (folder_of(work) / "cpp_a01.args").read_text(encoding="utf-8").count("--threads")  # 既定は、コアの数 ＝ 渡さない

    work = tmp_path / "fail"
    assert pipeline_parity.main(["real", str(work), "--tool", str(_tool(tmp_path / "fail_tool", "fail")), *args]) == 1
    out = capsys.readouterr().out
    assert "fail_tool が失敗した（終了コード 3）: 読めない" in out and out.rstrip().endswith("不一致")

    work = tmp_path / "keep"
    assert pipeline_parity.main(["real", str(work), "--tool", str(_tool(tmp_path / "keep_tool", "same")), *args, "--keep"]) == 0
    capsys.readouterr()
    assert {"a01.wav", "python_a01", "cpp_a01"} <= {p.name for p in folder_of(work).iterdir()}
    assert (folder_of(work) / "python_a01" / "hits.mid").read_bytes() == (folder_of(work) / "cpp_a01" / "hits.mid").read_bytes()


def test_real_needs_a_tool_and_a_folder_of_stems(tmp_path, capsys):
    with pytest.raises(SystemExit):
        pipeline_parity.main(["real", str(tmp_path / "w"), "--stems-dir", str(tmp_path)])
    with pytest.raises(SystemExit):
        pipeline_parity.main(["real", str(tmp_path / "w"), "--tool", "AnalyzeStem"])
    capsys.readouterr()
    (tmp_path / "empty" / "notes").mkdir(parents=True)
    assert pipeline_parity.main(["real", str(tmp_path / "w"), "--tool", "AnalyzeStem", "--stems-dir", str(tmp_path / "empty")]) == 1
    assert "`drums.wav` のあるフォルダが無い" in capsys.readouterr().out
