"""E-GMD の正解の時刻のずれ: 一覧を作り（egmd_offsets.py）、学習と採点の打点に反映する。"""

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import egmd_offsets  # noqa: E402
from drumeval import Hit, save_hits_csv  # noqa: E402
from drumeval.egmd import OFFSETS_CSV, read_index, track_hits  # noqa: E402
from drumeval.labels import load_hits_midi, save_hits_midi  # noqa: E402
from drumeval.synth import render  # noqa: E402
from tests.test_pipeline import _rock_pattern  # noqa: E402

SR = 22050
DELAYS_MS = {"a": 0.0, "b": 40.0, "c": -30.0}


def _make_dataset(root: Path) -> None:
    """E-GMD と同じ配置の小さなデータ: 音が正解の MIDI より 0／+40／−30 ms ずれた 3 本。"""
    import soundfile as sf

    hits = [Hit(h.time + 0.3, h.cls, h.velocity) for h in _rock_pattern(6)]
    (root / "drummer1" / "session1").mkdir(parents=True)
    rows = []
    for name, delay in DELAYS_MS.items():
        x = render([Hit(h.time + delay / 1000.0, h.cls, h.velocity) for h in hits], sr=SR)
        sf.write(root / "drummer1" / "session1" / f"{name}.wav", x.astype(np.float32), SR)
        save_hits_midi(hits, root / "drummer1" / "session1" / f"{name}.midi")
        rows.append({"audio_filename": f"drummer1/session1/{name}.wav", "midi_filename": f"drummer1/session1/{name}.midi",
                     "split": "train" if name != "c" else "test", "duration": f"{x.size / SR:.2f}", "kit_name": "Kit", "style": "rock"})
    with open(root / "e-gmd-v1.0.0.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_offsets_csv_is_written_and_applied_to_labels(tmp_path, capsys):
    root = tmp_path / "egmd"
    _make_dataset(root)
    assert all(t.offset == 0.0 for t in read_index(root))  # 一覧が無ければ直さない
    assert egmd_offsets.main([str(root), "--workers", "1", "--max-tracks", "2"]) == 0  # 途中まで
    assert egmd_offsets.main([str(root), "--workers", "1"]) == 0  # 続きから
    out = capsys.readouterr().out
    assert "測り済み 2 本、これから 1 本" in out
    with open(root / OFFSETS_CSV, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 3  # 同じトラックを 2 度書かない
    tracks = {Path(t.midi).stem: t for t in read_index(root)}
    assert len(tracks) == 3  # label_offsets.csv を E-GMD の目録と取り違えない
    for name, delay in DELAYS_MS.items():
        assert abs(tracks[name].offset * 1000 - delay) < 2.5, (name, tracks[name].offset)
        raw = load_hits_midi(tracks[name].midi)
        fixed = track_hits(tracks[name])
        assert len(fixed) == len(raw)
        assert abs(np.median([f.time - r.time for f, r in zip(fixed, raw)]) * 1000 - delay) < 2.5  # 打点は音に合う時刻になる
    assert all(t.offset == 0.0 for t in read_index(root, use_offsets=False))  # 比較用に、直さない読み方もできる


def test_weak_estimates_are_not_applied(tmp_path):
    root = tmp_path / "egmd"
    _make_dataset(root)
    with open(root / OFFSETS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["midi_filename", "offset_ms", "sharpness", "n_hits"])
        w.writerow(["drummer1/session1/a.midi", "80.0", "1.2", "50"])  # 山がはっきりしない → 使わない
        w.writerow(["drummer1/session1/b.midi", "40.0", "4.0", "50"])
    tracks = {Path(t.midi).stem: t for t in read_index(root)}
    assert tracks["a"].offset == 0.0 and abs(tracks["b"].offset - 0.040) < 1e-9 and tracks["c"].offset == 0.0
    # 正解の時刻が確かでないものは、学習と採点に使わない（理由を持たせる）。一覧に無いもの（c）は空。直さずに読むときも同じものを外す
    assert (tracks["a"].offset_note, tracks["b"].offset_note, tracks["c"].offset_note) == ("山がはっきりしない", "", "")
    assert {Path(t.midi).stem: t.offset_note for t in read_index(root, use_offsets=False)}["a"] == "山がはっきりしない"


def test_stems_mode_writes_label_offset_and_run_eval_uses_it(tmp_path, capsys):
    """run_eval.py の形のフォルダ: label_offset.txt を書き、評価では正解の打点にその値を足す。"""
    import subprocess

    import soundfile as sf

    from drumeval.stems import read_label_offset

    hits = [Hit(h.time + 0.3, h.cls, h.velocity) for h in _rock_pattern(6)]
    song = tmp_path / "stems" / "e01"
    song.mkdir(parents=True)
    x = render([Hit(h.time - 0.060, h.cls, h.velocity) for h in hits], sr=SR)  # 音が正解より 60 ms 早い（採点の許容 50 ms を超える）
    sf.write(song / "drums.wav", x.astype(np.float32), SR)
    save_hits_csv(hits, song / "hits.csv")
    (song / "start.txt").write_text("0", encoding="utf-8")
    script = Path(__file__).resolve().parents[1] / "run_eval.py"

    def m0_1() -> float:
        r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems"), "--out", str(tmp_path / "r.md")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        line = next(l for l in (tmp_path / "r.md").read_text(encoding="utf-8").splitlines() if l.startswith("| e01 |"))
        heads = [h.strip() for h in (tmp_path / "r.md").read_text(encoding="utf-8").splitlines()[2].split("|")[1:-1]]
        return float([v.strip() for v in line.split("|")[1:-1]][heads.index("M0-1")])

    before = m0_1()
    assert read_label_offset(song) == 0.0
    assert egmd_offsets.main(["--stems", str(tmp_path / "stems")]) == 0
    capsys.readouterr()
    assert abs(read_label_offset(song) * 1000 + 60.0) < 2.5
    after = m0_1()
    assert after > before + 0.3, (before, after)  # ずれたままだと、正しい検出が誤りに数えられていた
    import re

    assert re.search(r"正解（時刻を -(59|60|61) ms 直した）", (tmp_path / "r.md").read_text(encoding="utf-8"))


def test_a_hit_at_the_very_start_survives_a_tiny_negative_offset():
    """曲の頭ちょうどの打は、ずれの測定の誤差（−0.1 ms）で正解から落ちない。区間より十分前の打は落ちる。"""
    from drumeval.stems import truth_hits_in_window

    hits = [Hit(0.0, "kick", 100), Hit(0.5, "snare", 90), Hit(0.995, "hihat", 80), Hit(1.2, "kick", 100)]
    got = truth_hits_in_window(hits, start=0.0, duration=1.0, offset=-0.0001)
    assert [(round(h.time, 4), h.cls) for h in got] == [(0.0, "kick"), (0.4999, "snare"), (0.9949, "hihat")]
    # 区間を途中から始めるとき: 頭の 3 ms 前の打は頭の打として残し（時刻 0）、20 ms 前の打は落とす
    got = truth_hits_in_window([Hit(0.480, "kick", 100), Hit(0.497, "snare", 90), Hit(0.6, "kick", 100)], start=0.5, duration=1.0)
    assert [(round(h.time, 3), h.cls) for h in got] == [(0.0, "snare"), (0.1, "kick")]


def test_label_offset_grows_over_the_head_of_the_file():
    """E-GMD の音は、ファイルの最初の打が MIDI の時刻のまま鳴っている。ずれ（label_offset.txt）は、最初の打から 100 ms かけて付く。"""
    from drumeval.stems import truth_hits_in_window

    hits = [Hit(0.0, "kick", 100), Hit(0.045, "snare", 127), Hit(0.09, "snare", 60), Hit(0.5, "hihat", 80)]
    # 音が 60 ms 遅い: 最初の打はそのまま。45 ms の打は 45%、90 ms の打は 90%、100 ms より後の打は全部
    got = truth_hits_in_window(hits, start=0.0, duration=1.0, offset=0.060)
    assert [(round(h.time, 4), h.cls) for h in got] == [(0.0, "kick"), (0.072, "snare"), (0.144, "snare"), (0.56, "hihat")]
    # 音が 70 ms 早い
    got = truth_hits_in_window(hits, start=0.0, duration=1.0, offset=-0.070)
    assert [(round(h.time, 4), h.cls) for h in got] == [(0.0, "kick"), (0.0135, "snare"), (0.027, "snare"), (0.43, "hihat")]
    # 決まりは、ファイルの頭からの時刻に当てる（区間を途中から始めても、同じ打が同じだけ動く）
    got = truth_hits_in_window(hits, start=0.010, duration=1.0, offset=-0.070)
    assert [(round(h.time, 4), h.cls) for h in got] == [(0.0035, "snare"), (0.017, "snare"), (0.42, "hihat")]
    # 最初の打が頭から離れているファイルは、最初の打から数える
    late = [Hit(0.068, "hihat", 90), Hit(0.076, "kick", 100), Hit(0.4, "snare", 100)]
    got = truth_hits_in_window(late, start=0.0, duration=1.0, offset=-0.016)
    assert [(round(h.time, 4), h.cls) for h in got] == [(0.068, "hihat"), (0.0747, "kick"), (0.384, "snare")]
    # ずれが 0 なら、何も変わらない
    got = truth_hits_in_window(hits, start=0.0, duration=1.0)
    assert [(h.time, h.cls) for h in got] == [(h.time, h.cls) for h in hits]


def test_summary_reports_direction_tail_and_where_offsets_come_from():
    """要約: ずれの向き、探す範囲の端に当たったもの、ずれが演奏（元の MIDI）で決まるのかキットで決まるのか。"""
    rng = np.random.default_rng(0)
    offsets = [0.3, -0.5, 1.0, 12.0, 35.0, -60.0, 120.0, 245.0, 0.1, 0.2]
    text = egmd_offsets.summarize(offsets, [3.0] * 9 + [1.0])
    assert "9 本" in text and "山がはっきりせず使わないもの 1 本" in text
    assert "音が遅いもの（正）80%、早いもの（負）20%" in text  # 10 ms 以上の 5 本のうち 4 本が正
    assert "100 ms 以上 2 本" in text and "端から 10 ms 以内 1 本" in text and "範囲の外かもしれない" in text
    assert "範囲の外" not in egmd_offsets.summarize([0.0, 20.0, -30.0], [3.0, 3.0, 3.0])

    assert egmd_offsets.sequence_of("drummer1/session1/12_rock_120_beat_4-4_37.midi") == "drummer1/session1/12_rock_120_beat_4-4"
    assert egmd_offsets.sequence_of("drummer1/session1/a.midi") == "drummer1/session1/a.midi"
    # 演奏と録音のまとまり（キット 1〜44 と 51〜58）ごとに決まるずれ（キットによらない）＋ 小さな測定の誤差。
    # 3 つに 1 つの演奏は、2 つのまとまりの間でずれが違う
    rows = []
    for i in range(12):
        a = float(rng.choice([0.0, 0.0, 15.0, -40.0, 80.0]))
        b = a + (30.0 if i % 3 == 0 else 0.0)
        for k in (1, 2, 3, 4, 5, 6, 51, 52, 53):
            rows.append((f"drummer1/session1/{i}_rock_120_beat_4-4_{k}.midi", f"kit{k}", (a if k < 51 else b) + float(rng.normal(0, 0.5))))
    lines = egmd_offsets.structure(rows)
    assert len(lines) == 3 and lines[0].startswith("演奏（") and lines[1].startswith("演奏 × 録音のまとまり") and lines[2].startswith("キット")
    explained = [int(line.split("ばらつきの ")[1].split("%")[0]) for line in lines]
    assert explained[1] >= 98 and explained[2] <= 10 and explained[0] < explained[1], lines
    assert egmd_offsets.structure(rows[:10]) == []  # 少なすぎるときは出さない


def test_offsets_are_checked_within_the_same_performance_and_recording():
    """ずれの一覧を、同じ演奏・同じ録音のまとまりの中で突き合わせ、正解の時刻が確かでないものを学習と採点から外す。"""
    from drumeval.egmd import check_offsets, recording_group

    assert recording_group("drummer1/session1/12_rock_120_beat_4-4_37.midi") == ("drummer1/session1/12_rock_120_beat_4-4", "1-44")
    assert recording_group("drummer1/session1/12_rock_120_beat_4-4_51.midi") == ("drummer1/session1/12_rock_120_beat_4-4", "51-58")
    assert recording_group("drummer1/session1/a.midi") == ("drummer1/session1/a.midi", "")

    def key(perf: int, kit: int) -> str:
        return f"drummer1/session1/{perf}_rock_120_beat_4-4_{kit}.midi"

    off: dict[str, tuple[float, float]] = {}
    # 演奏 1: キット 1〜44 の側は +30 ms でそろい、1 本だけ食い違う（+75 ms）。山がはっきりしないものと、測れていないものが 1 本ずつ。
    # キット 51〜58 の側は、別の値（0 ms）でそろう（まとまりが違うので、食い違いではない）
    for k in range(1, 11):
        off[key(1, k)] = (0.030 + 0.0005 * (k % 3), 4.0)
    off[key(1, 11)] = (0.075, 3.0)
    off[key(1, 12)] = (0.150, 1.2)
    off[key(1, 13)] = (0.0, 0.0)
    for k in range(51, 59):
        off[key(1, k)] = (0.0005 * (k % 2), 5.0)
    # 演奏 2: 打が同じ間隔で並ぶフィル。キットによって選ぶ山が分かれる（+239.5 ms が 6 本、0 ms が 4 本）。多数決では直せないので、全員使わない
    for k in range(1, 11):
        off[key(2, k)] = (0.2395 if k <= 6 else 0.0, 3.0)
    # 演奏 3: 測れたものが GROUP_MIN 本未満のまとまりは、突き合わせない。探す範囲の端のものは使わない
    off[key(3, 1)], off[key(3, 2)], off[key(3, 3)] = (0.020, 3.0), (-0.060, 3.0), (0.245, 3.0)

    notes = check_offsets(off)
    assert notes[key(1, 11)] == "まとまりと食い違う" and notes[key(1, 12)] == "山がはっきりしない" and notes[key(1, 13)] == "打が少なくて測れない"
    assert all(notes[key(1, k)] == "" for k in list(range(1, 11)) + list(range(51, 59)))
    assert all(notes[key(2, k)] == "まとまりの中で値が割れている" for k in range(1, 11))
    assert notes[key(3, 1)] == "" and notes[key(3, 2)] == "" and notes[key(3, 3)] == "探す範囲の端"

    text = egmd_offsets.describe_checks(notes, list(off))
    assert "使わないもの 14 本（41.2%）" in text, text
    assert "まとまりの中で値が割れている 10（1 組）" in text and "まとまりと食い違う 1" in text and "打が少なくて測れない 1" in text
    assert "10 ms 以内で合うものを使う" in text
    assert egmd_offsets.describe_checks(notes, []) == ""


def test_egmd_note_map_counts_tambourine_and_cowbell(tmp_path):
    """E-GMD の MIDI は、パッドが鳴らす音に合わせてノート番号を書き換えてある。タンバリン（54。ハイハットのパッド）とカウベル（56。
    タムのパッド）も正解の打に数える。GM ドラムマップ（区分 A の採点や、C++ と一致させた表が使う）は変えない。"""
    import mido

    from drumeval.egmd import EGMD_NOTE_MAP, Track
    from drumeval.labels import GM_DRUM_MAP, to_coarse

    path = tmp_path / "t.midi"
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    for note in (36, 54, 56, 38):
        tr.append(mido.Message("note_on", channel=9, note=note, velocity=100, time=240))
        tr.append(mido.Message("note_off", channel=9, note=note, velocity=0, time=10))
    mid.save(str(path))
    assert [to_coarse(h.cls) for h in load_hits_midi(path)] == ["kick", "snare"]  # GM ドラムマップでは落ちる
    track = Track(audio="", midi=str(path), split="test", duration=0.0, kit="Compact Lite (w/ Tambourine HH)", style="rock")
    assert [to_coarse(h.cls) for h in track_hits(track)] == ["kick", "hihat", "cymbal", "snare"]
    assert 54 not in GM_DRUM_MAP and 56 not in GM_DRUM_MAP and EGMD_NOTE_MAP[42] == GM_DRUM_MAP[42]
