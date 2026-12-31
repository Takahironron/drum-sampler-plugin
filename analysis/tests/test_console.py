"""標準出力が、書けない字で止まらないこと（`drumeval.console`）。

日本語の Windows で、出力をファイルやパイプに向けたときの形（標準出力が cp932、書けない字は止まる）を、`PYTHONIOENCODING` で作る。
"""

from __future__ import annotations

import ast
import io
import os
import subprocess
import sys
from pathlib import Path

ANALYSIS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ANALYSIS))

from drumeval.console import keep_printing  # noqa: E402

TEXT = "表の — と ≥ と 日本語"  # 「—」と「≥」は、cp932 に無い


def _print_in_child(first_line: str, encoding: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONIOENCODING": encoding}  # UTF-8 モード（CI の PYTHONUTF8=1）より、こちらが優先される
    return subprocess.run([sys.executable, "-c", f"{first_line}\nprint({TEXT!r})"], cwd=str(ANALYSIS), env=env, capture_output=True, timeout=300)


def test_print_does_not_stop_on_cp932_stdout():
    # 見分け方の確かめ: drumeval を import しなければ、この形で、止まる
    plain = _print_in_child("pass", "cp932")
    assert plain.returncode != 0 and b"UnicodeEncodeError" in plain.stderr and plain.stdout == b""
    # drumeval を import した後は、止まらない。書けない字は \uXXXX の形、書ける字は cp932 のまま
    kept = _print_in_child("import drumeval", "cp932")
    assert kept.returncode == 0, kept.stderr.decode("utf-8", "replace")
    assert kept.stdout.replace(b"\r\n", b"\n") == "表の \\u2014 と \\u2265 と 日本語\n".encode("cp932")
    # 文字コードが全部の字を書けるとき（UTF-8）は、前と同じバイト列
    utf8 = _print_in_child("import drumeval", "utf-8")
    assert utf8.returncode == 0 and utf8.stdout.replace(b"\r\n", b"\n") == (TEXT + "\n").encode("utf-8")


def test_keep_printing_leaves_other_streams_alone(monkeypatch):
    for stream in (None, io.StringIO()):  # 標準出力が無い、設定を変えられない物に差し替えてある
        monkeypatch.setattr(sys, "stdout", stream)
        keep_printing()  # 何もしないで、戻る
    closed = io.TextIOWrapper(io.BytesIO(), encoding="cp932")
    closed.close()
    monkeypatch.setattr(sys, "stdout", closed)
    keep_printing()  # 閉じてあっても、例外にしない
    buffer = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(buffer, encoding="cp932", newline="\n"))
    keep_printing()
    print("—、日本語")
    sys.stdout.flush()
    assert sys.stdout.encoding == "cp932" and buffer.getvalue() == "\\u2014、日本語\n".encode("cp932")


def _text_io_without_encoding(source: str) -> list[int]:
    """文字コードを書かずに、文字のファイルを読み書きしている行（`open`、`read_text`、`write_text`）。"""
    lines = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Call) or any(k.arg in ("encoding", None) for k in node.keywords):  # None は、**kwargs
            continue
        name = node.func.id if isinstance(node.func, ast.Name) else node.func.attr if isinstance(node.func, ast.Attribute) else ""
        if name == "open" and isinstance(node.func, ast.Name):  # 組み込みの open だけ（zipfile などの open は、文字コードを取らない）
            mode = next((k.value for k in node.keywords if k.arg == "mode"), node.args[1] if len(node.args) > 1 else ast.Constant("r"))
            if isinstance(mode, ast.Constant) and "b" in str(mode.value):
                continue
        elif not (name == "read_text" and not node.args or name == "write_text" and len(node.args) < 2):
            continue
        lines.append(node.lineno)
    return lines


def test_tools_say_the_encoding_of_the_files_they_read_and_write():
    # 書き忘れると、Linux と Mac では動いて、日本語の Windows（既定が cp932）でだけ、止まるか、字が化ける
    sample = "open('a')\nopen('a', 'rb')\nopen('a', encoding='utf-8')\np.read_text()\np.write_text('x')\np.write_text('x', encoding='utf-8')\nz.open('a')\nopen('a', mode='w')\n"
    assert _text_io_without_encoding(sample) == [1, 4, 5, 8]
    tools = [*ANALYSIS.glob("*.py"), *(ANALYSIS / "drumeval").glob("*.py"), *(ANALYSIS.parent / "scripts").glob("*.py")]
    assert len(tools) > 30
    missing = {p.name: lines for p in tools if (lines := _text_io_without_encoding(p.read_text(encoding="utf-8")))}
    assert not missing, missing
