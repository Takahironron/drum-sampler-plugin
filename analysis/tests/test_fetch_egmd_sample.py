"""`fetch_egmd_sample.py` の、曲の選び方（ネットワークは使わない）。"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import fetch_egmd_sample  # noqa: E402


def row(gid: str, kit: str, split: str = "test") -> dict:
    return {"id": gid, "kit_name": kit, "split": split, "beat_type": "fill", "duration": "3.0", "style": "rock",
            "midi_filename": f"{gid}_{kit}.midi", "audio_filename": f"{gid}_{kit}.wav"}


def test_select_by_ids_takes_the_named_performances_on_the_matching_kits():
    """`--ids`: 名指しの演奏を、`--kits` に合うキットの全部で取る。長さと `beat` の条件は、見ない。順は、`ids` の順、キット名の順。"""
    rows = [row("d1/s1/8", "Jazz Funk"), row("d1/s1/8", "Acoustic Kit"), row("d1/s1/8", "Classic Rock"), row("d1/s1/8", "Jazz"),
            row("d7/s3/132", "Acoustic Kit"), row("d7/s3/132", "Jazz Funk"), row("d2/s1/1", "Acoustic Kit"), row("d9/s1/7", "Acoustic Kit", "train")]
    picked = fetch_egmd_sample.select_by_ids(rows, ["d7/s3/132", "d1/s1/8"], "test", ["Acoustic Kit", "Jazz Funk"])
    assert [(r["id"], r["kit_name"]) for r in picked] == [("d7/s3/132", "Acoustic Kit"), ("d7/s3/132", "Jazz Funk"),
                                                         ("d1/s1/8", "Acoustic Kit"), ("d1/s1/8", "Jazz Funk")]
    # キットを書かなければ、その演奏の全部のキット。キットの名前は、一部でも合う（大文字と小文字を分けない）
    assert len(fetch_egmd_sample.select_by_ids(rows, ["d1/s1/8"], "test", [])) == 4
    assert [r["kit_name"] for r in fetch_egmd_sample.select_by_ids(rows, ["d1/s1/8"], "test", ["jazz"])] == ["Jazz", "Jazz Funk"]
    # 分割が違う演奏は、取らない（`all` なら、取る）
    assert fetch_egmd_sample.select_by_ids(rows, ["d9/s1/7"], "test", []) == []
    assert len(fetch_egmd_sample.select_by_ids(rows, ["d9/s1/7"], "all", [])) == 1
    assert fetch_egmd_sample.select_by_ids(rows, ["no/such/id"], "all", []) == []
