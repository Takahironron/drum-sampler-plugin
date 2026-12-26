"""標準出力が、書けない字で止まらないようにする。

日本語の Windows で、道具の出力をファイルやパイプに向けると（`python analysis\\tool.py > out.md`、`| Tee-Object`）、Python は、
標準出力を、PC の文字コード（cp932）で書く。cp932 に無い字（表の「—」、外国語の曲名など）が 1 つでもあると、`print` が
`UnicodeEncodeError` で止まる ＝ 何分も計算した後の、最後の表を書く所で止まって、何も残らない（2026-12-26。クラウドで、
`PYTHONIOENCODING=cp932` を付けて再現した。Windows の実物では、見ていない）。画面にそのまま出すときは、起きない（Python は、
Windows の画面には、文字コードに依らない書き方をする ＝ PEP 528）。`--out` で書くファイルは、いつも UTF-8 なので、これも起きない。

`keep_printing` は、標準出力の、書けない字の扱いを、「止まる」から「`\\u2014` の形で書く」に変える。文字コードは、変えない
（書ける字は、前と同じバイト列）。標準エラー出力は、Python が、元からこの扱いにしている。`drumeval` を import すると、呼ばれる。
"""

from __future__ import annotations

import sys


def keep_printing() -> None:
    """標準出力に書けない字があっても、`print` が止まらないようにする（書けない字は `\\uXXXX` の形になる）。"""
    out = sys.stdout
    reconfigure = getattr(out, "reconfigure", None)  # 標準出力が無い（None）、ほかの物に差し替えてある、のときは、何もしない
    if reconfigure is None:
        return
    try:
        reconfigure(errors="backslashreplace")
    except (OSError, ValueError):  # 閉じてある、など
        pass
