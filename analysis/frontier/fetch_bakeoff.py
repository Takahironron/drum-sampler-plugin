#!/usr/bin/env python3
"""ドラムの分離の聴取データ（2025 Metrics Bake-off）の、ドラムの分だけを取ってくる。評価にだけ使う（リポジトリにも、製品にも、学習にも入れない）。

    python analysis/frontier/fetch_bakeoff.py --out data/bakeoff              # 全部（人の点、本物のドラム、4 方式。約 1.1 GB）
    python analysis/frontier/fetch_bakeoff.py --out data/bakeoff --only-songs # htdemucs_ft で分離したドラム 50 曲だけ（約 270 MB。exp11、exp12 の real）

- 人の点と、htdemucs_ft・SCNet-large・Open-UMix で分離した音: Jaffe & Burgoyne 2025, https://zenodo.org/records/15843081
  （README は CC BY-NC-SA 4.0、Zenodo の欄は CC BY 4.0。厳しい方に合わせて、非商用の評価にだけ使う）
- 本物のドラムと IRM1（理想のマスク）: SiSEC18-MUS 30s Excerpts, https://zenodo.org/records/1256003
- zip の中の要るファイルだけを、HTTP の範囲指定で読む。もうあるファイルは取り直さない。
"""

from __future__ import annotations

import argparse
import csv
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from fetch_egmd_sample import HttpRangeFile  # noqa: E402
from frontier.exp1_bakeoff import METHODS, norm  # noqa: E402

RATINGS = "https://zenodo.org/api/records/15843081/files/raw_listener_responses_w_violations.csv/content"
SOTA = "https://zenodo.org/api/records/15843081/files/SOTA_OUTPUT_30s.zip/content"
REAL = "https://zenodo.org/api/records/1256003/files/MUSDB18-30-WAV.zip/content"
SISEC = "https://zenodo.org/api/records/1256003/files/SiSEC18-MUS-30-WAV.zip/content"


def take(z: zipfile.ZipFile, name: str, dst: Path) -> None:
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(z.read(name))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("data/bakeoff"))
    ap.add_argument("--only-songs", action="store_true")
    ap.add_argument("--limit", type=int, help="曲の数を絞る（試し用）")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    drums = lambda z: [n for n in z.namelist() if "drums" in Path(n).name.lower() and n.lower().endswith(".wav") and "__MACOSX" not in n]  # noqa: E731
    z = zipfile.ZipFile(HttpRangeFile(SOTA))
    want = METHODS[-1:] if a.only_songs else METHODS[1:]
    for m in want:
        names = [n for n in drums(z) if norm(m) in norm(n.split("/")[1])][: a.limit]
        for n in names:
            take(z, n, a.out / "sota" / m / Path(n).parent.name / "drums.wav")
        print(f"{m}: {len(names)} 曲", flush=True)
    if a.only_songs:
        return 0
    raw = a.out / "raw.csv"
    if not raw.exists():
        with urllib.request.urlopen(RATINGS, timeout=120) as r:
            raw.write_bytes(r.read())
    with open(raw, encoding="utf-8-sig") as f:
        tracks = sorted({r["track"] for r in csv.DictReader(f) if r["stem type"] == "drums"})[: a.limit]
    for url, where, pick in ((REAL, "ref", lambda n: True), (SISEC, "sisec/IRM1", lambda n: n.startswith("IRM1/"))):
        z = zipfile.ZipFile(HttpRangeFile(url))
        names = [n for n in drums(z) if pick(n)]
        got = 0
        for t in tracks:
            hit = [n for n in names if norm(t) in norm(n)]
            if hit:
                take(z, hit[0], a.out / where / f"{norm(t)}.wav")
                got += 1
        print(f"{where}: {got}/{len(tracks)} 曲", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
