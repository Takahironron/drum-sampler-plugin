"""手順書に書いてあるコマンド（`python analysis\\….py …`）の引数が、いまの道具に合っているか。

Takahiro は、手順書のコマンドを、そのまま PowerShell に貼って走らせる。道具の引数の名前や形を変えたときに、手順書だけ古いまま残ると、
PC の上で初めて気付くことになる。ここで見るのは、引数を読む所まで（ファイルがあるか、計算が合うかは、見ない）。
"""

from __future__ import annotations

import argparse
import re
import runpy
import shlex
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
COMMAND = re.compile(r"python3? +analysis[\\/]\S+\.py\b[^`]*")


class Parsed(Exception):
    """引数を読み終わった印（道具の中身は、走らせない）。"""


def documented_commands() -> dict[str, list[str]]:
    """手順書のコマンド → 書いてある所。「…」や「<…>」で省いた書き方は、そのままでは走らないので、除く。"""
    found: dict[str, list[str]] = {}
    docs = [ROOT / "CLAUDE.md", *sorted((ROOT / "docs/plan").glob("*.md")), *sorted((ROOT / "docs/phase0").glob("*.md")),
            ROOT / "analysis/README.md", ROOT / "plugin/README.md"]
    for doc in docs:
        in_block = False
        for n, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            if line.lstrip().startswith("```"):
                in_block = not in_block
                continue
            commands = [line.strip()] if in_block and COMMAND.match(line.strip()) else [] if in_block else re.findall(r"`([^`]+)`", line)
            for c in commands:
                c = re.sub(r"\s+#.*$", "", c).strip()
                if COMMAND.fullmatch(c) and not any(mark in c for mark in ("…", "<", "...")):
                    found.setdefault(c, []).append(f"{doc.relative_to(ROOT).as_posix()}:{n}")
    return found


def test_documented_commands_match_the_tools(monkeypatch, capsys):
    commands = documented_commands()
    assert len(commands) > 50  # 拾い方が壊れて、何も見ていない、を防ぐ
    real = argparse.ArgumentParser.parse_args

    def stop_after_parsing(self, args=None, namespace=None):
        real(self, args, namespace)
        raise Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop_after_parsing)
    monkeypatch.syspath_prepend(str(ROOT / "analysis"))
    bad = []
    for command, places in commands.items():
        _, script, *args = shlex.split(command.replace("\\", "/"))
        monkeypatch.setattr(sys, "argv", [script, *args])
        if not (ROOT / script).is_file():
            bad.append(f"{places[0]}  道具が無い: {command}")
            continue
        try:
            runpy.run_path(str(ROOT / script), run_name="__main__")
            bad.append(f"{places[0]}  引数を読まずに終わった: {command}")
        except Parsed:
            pass
        except SystemExit:
            why = capsys.readouterr().err.strip().splitlines() or ["（理由の文が無い）"]
            bad.append(f"{places[0]}  {why[-1]}: {command}")
    if bad:
        pytest.fail("手順書のコマンドが、いまの道具に合わない:\n" + "\n".join(bad))
