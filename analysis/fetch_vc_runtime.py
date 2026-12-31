#!/usr/bin/env python3
"""検査用に、決まった版の Visual C++ の実行時 DLL（MSVCP140.dll。x64）を取ってくる（Windows の CI で使う）。

なぜ要るか: プラグインが解析に使う ONNX Runtime の配布物（onnxruntime.dll）は、Visual C++ の実行時 DLL を、自分では持たずに、
プロセスが先に読み込んでいるもの（DAW が自分のフォルダに持っている版）か、PC に入っているもの（「Visual C++ 再頒布可能
パッケージ」）を使う。ONNX Runtime 1.31.0 は、Visual Studio 2022 17.10 より後のコンパイラで作られていて、鍵（std::mutex）を、
DLL の初期化の関数を呼ばずに作る。古い版の MSVCP140.dll（14.38 より前）は、そういう鍵を掛ける所で、0 番地を読んで落ちる
（プラグインは DAW のプロセスの中で動くので、DAW ごと落ちる）。その場面を CI で作るために、古い版の DLL を、確認用の
プログラムに先に読み込ませる（`TranscribeTest --preload-library`）。調べた記録は
`docs/phase0/結果/2026-12-26_Windowsの実行時ライブラリ.md`。

取ってくる先は、Microsoft の再頒布可能な DLL を、そのまま配っている 2 つのパッケージ:
  - PyPI の `msvc-runtime`（wheel ＝ zip）
  - conda-forge の `vc14_runtime`（.conda ＝ zip の中に、zstd で固めた tar。読むのに `pip install zstandard` が要る）
取ったファイルと、取り出した msvcp140.dll は、下の表の sha256 と突き合わせる（合わなければ、止まる）。Microsoft の署名は、
Windows の側で確かめられる（PowerShell の `Get-AuthenticodeSignature`）。

**取った DLL は、検査にだけ使う。リポジトリに置かない。製品に入れない。**

使い方:
    python analysis/fetch_vc_runtime.py <出力フォルダ>                      # 既定の 2 つ（境目の両側: 14.36.32532 と 14.38.33130）
    python analysis/fetch_vc_runtime.py <出力フォルダ> --versions all       # 表の全部（8 つ）
    python analysis/fetch_vc_runtime.py <出力フォルダ> --versions 14.34.31931,14.40.33810   # wheel の分だけなら、zstandard は要らない
できるもの: `<出力フォルダ>/<msvcp140.dll のファイルの版>/msvcp140.dll`
"""

from __future__ import annotations

import argparse
import hashlib
import io
import struct
import sys
import tarfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Source:
    kind: str  # "wheel"（PyPI の msvc-runtime）か "conda"（conda-forge の vc14_runtime）
    url: str
    archive_sha256: str
    dll_sha256: str


PYPI = "https://files.pythonhosted.org/packages"
CONDA = "https://conda.anaconda.org/conda-forge/win-64"

# 鍵は、取り出した msvcp140.dll の、ファイルの版（パッケージの版と、少し違うものがある: msvc-runtime 14.40.33807 の中は 14.40.33810）
RUNTIMES: dict[str, Source] = {
    "14.29.30133": Source(
        "wheel", f"{PYPI}/6d/4a/602120a9e6625169fbddbdd036fe5559af638986dc0c3c3b602d3d60f95e/msvc_runtime-14.29.30133-cp310-cp310-win_amd64.whl",
        "1f1be3e62b94f824a695b5091de56a4e22cc682ba398e066ab4314a5bf43a696",
        "d86ac158123a245b927592c80cc020fea29c8c4addc144466c4625a00ca9c77a"),
    "14.34.31931": Source(
        "wheel", f"{PYPI}/de/1d/cdbe60cd53775ca27aa6af4b17abd0bb9af032869a6ee4e8274dfaea0610/msvc_runtime-14.34.31931-cp311-cp311-win_amd64.whl",
        "21a7d75e98e8197e708b1ba95bce35cdc351f304e7f1326ae9f427d43fd9a728",
        "cb3c74d6fcc091f4eb7c67ee5eb5f76c1c973dea8b1c6b851fcca62c2a9d8aa8"),
    "14.36.32532": Source(
        "conda", f"{CONDA}/vc14_runtime-14.36.32532-hdcecf7f_17.conda",
        "b317d49af32d5c031828e62c08d56f01d9a64cd3f40d4cccb052bc38c7a9e62e",
        "74892d9b4028c05debaf0b9b5d9dc6d22f7956fa7d7eee00c681318c26792823"),
    "14.38.33130": Source(
        "conda", f"{CONDA}/vc14_runtime-14.38.33130-h16ead72_20.conda",
        "d558243ccd4201c65983e392976adf11ce6eca6ec11f6c5db73160226a7052ea",
        "a030dc2dfd2eca28a9375c92989adf4daf161f988db5e16b9e10678eb0dff4c7"),
    "14.38.33135": Source(
        "conda", f"{CONDA}/vc14_runtime-14.38.33135-heef5f82_24.conda",
        "91f7bf0f05f560f805595d7a68c1da4dfe3fc97c72861f0f3b0b0f77fda287a4",
        "1e57a6df9e3742e31a1c6d9bff81ebeeae8a7de3b45a26e5079d5e1cce54cd98"),
    "14.40.33810": Source(
        "wheel", f"{PYPI}/3e/1c/ee26a85580a5c0fbf88eace64be3419abfcf2f292175ce6841fb5a06b4ab/msvc_runtime-14.40.33807-cp312-cp312-win_amd64.whl",
        "fd0f00dd1b9082a3263f0efabc7167003954b06f8a61a5ecc3b1d75befed630d",
        "a4c2229bdc2a2a630acdc095b4d86008e5c3e3bc7773174354f3da4f5beb9cde"),
    "14.42.34433": Source(
        "wheel", f"{PYPI}/e9/7f/9cd962f15a050dafc6ad3cb42196410eb4291272af1dbb615a2607d1266e/msvc_runtime-14.42.34433-cp312-cp312-win_amd64.whl",
        "0f1c2733bf16fee37ab5f48a4c1cdf8f8bd26a945679a111e4219396e89a9049",
        "9057d39b36b6c7d054865ee2bf9cde7a490fe3b01ec4e82514687e24f576269f"),
    "14.44.35211": Source(
        "wheel", f"{PYPI}/21/3b/134d04268ab8e35853cd007582076429b45d60d6abb1036d159be9c50342/msvc_runtime-14.44.35112-cp312-cp312-win_amd64.whl",
        "32f9c706009e16ccc319d6947ce3bffe20e5192bee52b18cf48313f9e7bedfbe",
        "0f885b509a685d2bbfa652fed26b5fb31d88fbdab0a978c641d1c7b8aa460aa9"),
}

# 既定で取る 2 つ: 境目の両側 ＝ 落ちる版のうち、いちばん新しいもの（守りが断るはずの版）と、動く版のうち、いちばん古いもの
# （守りが断ってはいけない版。ONNX Runtime の版を上げて、要る版が上がったら、ここが落ちて、分かる）。
# どちらも conda-forge の分（zstandard が要る）
DEFAULT_VERSIONS = ("14.36.32532", "14.38.33130")

DLL_NAME = "msvcp140.dll"
MAX_ARCHIVE_BYTES = 16 * 1024 * 1024  # 取るファイルは、どれも 2 MB ほど


def file_version(data: bytes) -> str | None:
    """PE の版の資源（VS_FIXEDFILEINFO。印は 0xFEEF04BD）から、ファイルの版を読む。"""
    at = data.find(struct.pack("<I", 0xFEEF04BD))
    if at < 0 or at + 16 > len(data):
        return None
    _signature, _struct_version, ms, ls = struct.unpack_from("<IIII", data, at)
    return f"{ms >> 16}.{ms & 0xFFFF}.{ls >> 16}"


def download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310 （表の https の URL だけ）
        data = r.read(MAX_ARCHIVE_BYTES + 1)
    if len(data) > MAX_ARCHIVE_BYTES:
        raise RuntimeError(f"取ったファイルが大きすぎる: {url}")
    return data


def dll_from_wheel(archive: bytes) -> bytes:
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        names = [n for n in z.namelist() if n.lower().rsplit("/", 1)[-1] == DLL_NAME]
        if not names:
            raise RuntimeError(f"wheel の中に {DLL_NAME} が無い")
        return z.read(names[0])


def dll_from_conda(archive: bytes) -> bytes:
    try:
        import zstandard
    except ImportError as e:
        raise RuntimeError("conda-forge のパッケージ（.conda）を読むには、zstandard が要る: pip install zstandard") from e
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        inner = [n for n in z.namelist() if n.startswith("pkg-") and n.endswith(".tar.zst")]
        if len(inner) != 1:
            raise RuntimeError(".conda の中に、pkg-*.tar.zst が 1 つではない")
        packed = z.read(inner[0])
    raw = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(packed)).read()
    with tarfile.open(fileobj=io.BytesIO(raw)) as t:
        for member in t.getmembers():
            if member.isfile() and member.name.lower().rsplit("/", 1)[-1] == DLL_NAME:
                f = t.extractfile(member)
                if f is not None:
                    return f.read()
    raise RuntimeError(f".conda の中に {DLL_NAME} が無い")


def fetch(version: str, out_dir: Path) -> Path:
    source = RUNTIMES[version]
    target = out_dir / version / DLL_NAME
    if target.is_file() and hashlib.sha256(target.read_bytes()).hexdigest() == source.dll_sha256:
        return target  # 前に取ったものが、そのまま使える
    archive = download(source.url)
    got = hashlib.sha256(archive).hexdigest()
    if got != source.archive_sha256:
        raise RuntimeError(f"{version}: 取ったファイルの sha256 が、表と違う（{got}）: {source.url}")
    dll = dll_from_wheel(archive) if source.kind == "wheel" else dll_from_conda(archive)
    got = hashlib.sha256(dll).hexdigest()
    if got != source.dll_sha256:
        raise RuntimeError(f"{version}: 取り出した {DLL_NAME} の sha256 が、表と違う（{got}）")
    if file_version(dll) != version:
        raise RuntimeError(f"{version}: 取り出した {DLL_NAME} のファイルの版が、表と違う（{file_version(dll)}）")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(dll)
    return target


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="検査用に、決まった版の Visual C++ の実行時 DLL（msvcp140.dll）を取ってくる")
    ap.add_argument("out_dir", help="出力フォルダ（<版>/msvcp140.dll を書く）")
    ap.add_argument("--versions", default=",".join(DEFAULT_VERSIONS),
                    help=f"取る版（コンマ区切り）か all。表にある版: {', '.join(RUNTIMES)}。既定: %(default)s")
    args = ap.parse_args(argv)
    versions = list(RUNTIMES) if args.versions == "all" else [v.strip() for v in args.versions.split(",") if v.strip()]
    unknown = [v for v in versions if v not in RUNTIMES]
    if unknown:
        print(f"表に無い版: {', '.join(unknown)}（ある版: {', '.join(RUNTIMES)}）")
        return 1
    out_dir = Path(args.out_dir)
    for version in versions:
        try:
            target = fetch(version, out_dir)
        except Exception as e:  # noqa: BLE001 （取れない理由を、そのまま見せて止まる）
            print(f"{version}: 取れない: {e}")
            return 1
        print(f"{version}: {target}（{target.stat().st_size} bytes、{RUNTIMES[version].kind}）")
    return 0


if __name__ == "__main__":
    sys.exit(main())
