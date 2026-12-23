#!/usr/bin/env python3
"""StemGMD の評価用の曲を、ステレオのまま取ってくる（`fetch_stemgmd_sample.py` と同じ曲・同じ選び方。あちらは左右を平均して置く）。

    python frontier/fetch_stemgmd_stereo.py --n 12 --out ../data/stemgmd_stereo

StemGMD は CC BY 4.0（https://zenodo.org/records/7882857）。置いた音はコミットしない。
"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch_stemgmd_sample as f  # noqa: E402


def read_stereo(z, name):
    import soundfile as sf

    x, sr = sf.read(io.BytesIO(z.open(name).read()), dtype="float64", always_2d=True)
    return (x[:, :2] if x.shape[1] > 1 else x.repeat(2, axis=1)), sr


if __name__ == "__main__":
    a = sys.argv[1:]
    if "--out" not in a:
        raise SystemExit("--out を付ける（モノラルの標本と混ぜないため）")
    f.read_wav = read_stereo
    code = f.main(a)
    note = Path(a[a.index("--out") + 1]) / "README.txt"
    if note.exists():
        note.write_text(note.read_text(encoding="utf-8").replace("モノラルにし、", "ステレオのまま、"), encoding="utf-8")
    raise SystemExit(code)
