"""標準出力が、書けない字で止まらないこと（`drumeval.console`）。

日本語の Windows で、出力をファイルやパイプに向けたときの形（標準出力が cp932、書けない字は止まる）を、`PYTHONIOENCODING` で作る。
"""

from __future__ import annotations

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
