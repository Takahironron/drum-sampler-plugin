#!/usr/bin/env python3
"""StemGMD（CC BY 4.0）の「1 打ずつの音」を取ってくる（0.2 GB。生音のキット 10 種 × 9 パート × 強さ 10 段）。

採譜モデルの学習で、E-GMD の演奏（MIDI）を、生音のキットの音で鳴らすのに使う（`drumeval/samplekit.py`、
`train_transcriber.py --sample-kits`）。E-GMD の音は電子ドラムの 43 キットだけなので、生音のシンバルやタムを、v6 は、ほとんど拾えない::

    python analysis/fetch_stemgmd_single_hits.py                 # data/stemgmd_single_hits に置く
    python analysis/train_transcriber.py --egmd <E-GMD> --sample-kits data/stemgmd_single_hits ...

- 置き方: `<out>/StemGMD_single_hits/<キット>/<パート>-<0〜9>.wav`（zip を展開したまま。0 が強い打）。
- StemGMD の本体（パート別の録音。展開すると 1.13 TB）は取らない。評価用の少数の曲は `fetch_stemgmd_sample.py`。
- 出典の表示: Mezza, Giampiccolo, Bernardini, Sarti (2024) "Toward Deep Drum Source Separation", Pattern Recognition Letters。
  https://zenodo.org/records/7882857 （CC BY 4.0）。
- 音は、学習データにだけ使う。切り出して製品（内蔵の音）に入れない（元は Logic Pro X のキットの音。`docs/phase0/ライセンス一覧.md` の注 7）。
- `data/` は `.gitignore` 済み。音声はコミットしない。
"""

from __future__ import annotations

import argparse
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

URL = "https://zenodo.org/api/records/7882857/files/StemGMD_single_hits.zip/content"
ZIP_NAME = "StemGMD_single_hits.zip"
ZIP_BYTES = 200_399_493  # 配布物の大きさ（2026-12-23 に取ったとき）。違っていたら、知らせるだけ


def download(url: str, dest: Path) -> None:
    """`dest` に落とす。途中で止まったファイルを残さない（`.part` に書いて、終わってから名前を変える）。"""
    part = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "fetch_stemgmd_single_hits"})
    with urllib.request.urlopen(req, timeout=120) as r, open(part, "wb") as f:
        total = int(r.headers.get("Content-Length") or 0)
        done, shown = 0, -1
        while True:
            block = r.read(1 << 20)
            if not block:
                break
            f.write(block)
            done += len(block)
            step = done * 10 // total if total else done // (20 << 20)
            if step != shown:
                shown = step
                print(f"  {done / 1e6:.0f} MB" + (f" / {total / 1e6:.0f} MB" if total else ""), file=sys.stderr, flush=True)
    part.replace(dest)


def extract(zip_path: Path, out: Path) -> int:
    """WAV だけを展開する。zip の中の名前が、出力先の外を指していたら止める。返すのは、展開したファイルの数。"""
    n = 0
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            if info.is_dir() or not name.lower().endswith(".wav"):
                continue
            target = (out / name).resolve()
            if out.resolve() not in target.parents:
                raise ValueError(f"zip の中の名前が、出力先の外を指している: {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(info) as src, open(target, "wb") as dst:
                shutil.copyfileobj(src, dst)
            n += 1
    return n


def main(argv: list[str] | None = None) -> int:
    from drumeval.samplekit import N_LAYERS, PIECES, kit_names

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    root = Path(__file__).resolve().parents[1]
    ap.add_argument("--out", default=str(root / "data" / "stemgmd_single_hits"), help="置くフォルダ")
    ap.add_argument("--zip", default=None, help="もう落としてある StemGMD_single_hits.zip（指定すると、取りに行かない）")
    ap.add_argument("--keep-zip", action="store_true", help="展開した後も、落とした zip を消さない")
    args = ap.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if kit_names(out):
        print(f"もうある: {out}（キット {len(kit_names(out))} 種）。取り直すなら、フォルダを消してから", file=sys.stderr)
        return 0
    zip_path = Path(args.zip) if args.zip else out / ZIP_NAME
    if not args.zip and not zip_path.exists():
        print(f"取ってくる: {URL}（0.2 GB）", file=sys.stderr)
        download(URL, zip_path)
    if not zip_path.exists():
        print(f"zip が無い: {zip_path}", file=sys.stderr)
        return 1
    if zip_path.stat().st_size != ZIP_BYTES:
        print(f"  注意: zip の大きさが、前に取ったとき（{ZIP_BYTES:,} バイト）と違う: {zip_path.stat().st_size:,} バイト", file=sys.stderr)
    n = extract(zip_path, out)
    kits = kit_names(out)
    (out / "README.txt").write_text(
        "StemGMD の single hits（1 打ずつの音）。CC BY 4.0。https://zenodo.org/records/7882857\n"
        "Mezza, Giampiccolo, Bernardini, Sarti (2024) \"Toward Deep Drum Source Separation\", Pattern Recognition Letters.\n"
        "analysis/fetch_stemgmd_single_hits.py で取得。採譜モデルの学習データにだけ使う（製品の音には入れない）。\n", encoding="utf-8")
    if not args.zip and not args.keep_zip:
        zip_path.unlink()
    want = len(PIECES) * N_LAYERS
    print(f"{n} 個の WAV を {out} に置いた。そろっているキット（{len(PIECES)} パート × {N_LAYERS} 段 ＝ {want} 個）: {len(kits)} 種（{'、'.join(kits)}）", file=sys.stderr)
    return 0 if kits else 1


if __name__ == "__main__":
    raise SystemExit(main())
