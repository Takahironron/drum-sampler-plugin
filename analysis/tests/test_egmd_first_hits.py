"""E-GMD の音の頭の打の時刻を調べる道具（egmd_first_hits.py）。"""

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import egmd_first_hits as fh  # noqa: E402
from drumeval import Hit  # noqa: E402
from drumeval.egmd import OFFSETS_CSV  # noqa: E402
from drumeval.labels import save_hits_midi  # noqa: E402
from drumeval.synth import render  # noqa: E402

SR = 22050
HEAD_SEC = 0.0464  # 偽のデータでは、この時刻より前の打は、音の中で MIDI の時刻のまま（ファイルのずれが当てはまらない）
HEAD_HITS = [Hit(0.0, "kick", 110), Hit(0.025, "hihat_closed", 100), Hit(0.150, "snare", 110), Hit(0.250, "kick", 100)]


def _make_dataset(root: Path) -> None:
    """E-GMD と同じ配置の小さなデータ。

    演奏 1: 頭から 0・25・150・250 ms に打がある。録音のまとまりが 2 つ（キット 1〜4 は音が 40 ms 遅い、キット 51〜53 は 35 ms 早い）。
    どちらも、頭から 46.4 ms より前の打（0 と 25 ms）だけは、MIDI の時刻のまま鳴っている。
    演奏 2: 最初の打が 900 ms。ずれは無い（キット 1〜3）。
    """
    import soundfile as sf

    folder = root / "drummer1" / "session1"
    folder.mkdir(parents=True)
    tail = [Hit(0.5 + 0.25 * i, "kick" if i % 2 == 0 else "snare", 100) for i in range(6)]
    plans = [("1_rock_120_beat_4-4", HEAD_HITS + tail, {1: 0.040, 2: 0.040, 3: 0.040, 4: 0.040, 51: -0.035, 52: -0.035, 53: -0.035}),
             ("2_funk_100_beat_4-4", [Hit(h.time + 0.4, h.cls, h.velocity) for h in tail], {1: 0.0, 2: 0.0, 3: 0.0})]
    rows, offsets = [], []
    for name, hits, kits in plans:
        for kit, off in kits.items():
            moved = [Hit(h.time if h.time < HEAD_SEC else h.time + off, h.cls, h.velocity) for h in hits]
            x = render(moved, sr=SR, seed=kit, variation=0.5)  # キットごとに、音色が違う
            sf.write(folder / f"{name}_{kit}.wav", x.astype(np.float32), SR)
            save_hits_midi(hits, folder / f"{name}_{kit}.midi")
            rows.append({"audio_filename": f"drummer1/session1/{name}_{kit}.wav", "midi_filename": f"drummer1/session1/{name}_{kit}.midi",
                         "split": "test", "duration": f"{x.size / SR:.2f}", "kit_name": f"Kit {kit}", "style": "rock"})
            offsets.append([f"drummer1/session1/{name}_{kit}.midi", f"{off * 1000.0:.1f}", "4.0", str(len(hits))])
    with open(root / "e-gmd-v1.0.0.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with open(root / OFFSETS_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["midi_filename", "offset_ms", "sharpness", "n_hits"])
        w.writerows(offsets)


def test_head_notes_are_found_at_the_midi_time_and_later_notes_at_the_shifted_time(tmp_path, capsys):
    root = tmp_path / "egmd"
    _make_dataset(root)
    out_path = tmp_path / "results" / "first_hits.md"
    assert fh.main([str(root), "--workers", "1", "--out", str(out_path)]) == 0
    out = capsys.readouterr().out
    # 表 1: 最初の打が頭にある 2 まとまり（+40 と −35 ms）と、最初の打が 900 ms のまとまり（ずれ 0）
    assert "## 1. 最初の打の時刻と、ずれ（3 まとまり ＝ 演奏 × 録音のまとまり。10 本）" in out
    assert "| 0〜0.05 | 2 | 2 | 2 | 2 | 0 | 37.5 |" in out
    assert "| 300〜1000 | 1 | 0 | 0 | 0 | 0 | 0.0 |" in out
    assert "最初の打が頭から 50 ms 以上で、ずれが 5 ms 以上あるまとまり:\n  無し" in out
    assert "ずれが 10 ms 以上のもの 7 本（70.0%、打 70）" in out and "頭から 50 ms 未満の打 14（1 本あたり 2.00）" in out
    # 表 2: 打ごとの場所。ずれが負のまとまりの最初の打（0 ms）は、「音が頭から鳴っている」ことしか分からない
    results = {g["recording"]: g for g in json.loads((root / "first_hits.json").read_text(encoding="utf-8"))}
    assert set(results) == {"1-44", "51-58"}
    assert (results["1-44"]["offset_ms"], results["1-44"]["kits"], results["51-58"]["offset_ms"], results["51-58"]["kits"]) == (40.0, 4, -35.0, 3)
    assert np.allclose([n["u_ms"] for n in results["1-44"]["notes"]], [0.0, 25.0, 150.0, 250.0], atol=1.0)  # MIDI の時刻は、刻みに丸まる
    assert [n["label"] for n in results["1-44"]["notes"]] == ["MIDI の時刻", "MIDI の時刻", "ずれた時刻", "ずれた時刻"]
    assert [n["label"] for n in results["51-58"]["notes"]] == ["頭（0 ms）", "MIDI の時刻", "ずれた時刻", "ずれた時刻"]
    for g in results.values():
        assert all(abs(n["r"] - (0.0 if n["u_ms"] < 46.4 else 1.0)) < 0.15 for n in g["notes"]), g["notes"]
        # 立ち上がりの山も残す（後から見直せるように）: 頭の 2 打は MIDI の時刻、3 つ目の打は、ずれた時刻
        assert [min(abs(t - want) for t, _ in g["peaks"]) < 4.0 for want in (0.0, 25.0, 150.0 + g["offset_ms"])] == [True, True, True], g["peaks"]
        assert not any(abs(t - 150.0) < 4.0 for t, _ in g["peaks"])
    assert "| 0〜10 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |" in out and "| 20〜30 | 2 | 0 | 0 | 0 | 0 | 0 | 0 |" in out
    assert "| 150〜200 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |" in out and "| 200〜300 | 0 | 0 | 0 | 2 | 0 | 0 | 0 |" in out
    # 表 3: 境目は、25 ms の打と 150 ms の打の間（どちらのまとまりも）
    assert "手がかりのあるまとまり: 2" in out
    assert "| 20 | 0 | 2 |" in out and "| 30 | 2 | 0 |" in out and "| 46.4 | 2 | 0 |" in out and "| 150 | 2 | 0 |" in out and "| 200 | 0 | 2 |" in out
    assert "境目 50 ms に合わないまとまり:\n  無し" in out
    assert out_path.read_text(encoding="utf-8") == out  # --out は、画面に出したものと同じ


def test_no_audio_prints_only_the_first_table_and_missing_offsets_stop(tmp_path, capsys):
    root = tmp_path / "egmd"
    _make_dataset(root)
    assert fh.main([str(root), "--no-audio"]) == 0
    out = capsys.readouterr().out
    assert "## 1." in out and "| 0〜0.05 | 2 | 2 | 2 | 2 | 0 | 37.5 |" in out and "## 2." not in out
    assert not (root / "first_hits.json").exists()
    (root / OFFSETS_CSV).unlink()  # ずれの一覧が無ければ、始めない
    assert fh.main([str(root)]) == 1
    assert "egmd_offsets.py" in capsys.readouterr().err


def test_note_groups_merges_simultaneous_hits():
    hits = [Hit(0.1005, "snare", 80), Hit(0.1, "kick", 100), Hit(0.102, "hihat_closed", 60), Hit(0.2, "kick", 90), Hit(0.203, "snare", 70)]
    assert fh.note_groups(hits) == [(0.1, 100, "k+s+h"), (0.2, 90, "k"), (0.203, 70, "s")]
    assert fh.note_groups([]) == []


def test_consensus_keeps_onsets_that_every_kit_has(tmp_path):
    """キットをまたいだ中央値: どのキットにもある立ち上がりは残り（音の頭ちょうどの打も）、1 つのキットにしか無い音は消える。"""
    shared = [Hit(0.0, "kick", 110), Hit(0.2, "snare", 110)]
    audios = [render(shared + ([Hit(0.1, "tom", 120)] if kit == 1 else []), sr=SR, duration=0.6, seed=kit, variation=0.5) for kit in (1, 2, 3)]
    curve, rate = fh.consensus_onsets(audios, SR)
    assert abs(rate - SR / fh.HOP) < 1e-9 and abs(float(curve.max()) - 1.0) < 1e-9
    peaks = fh._peaks(curve, rate)
    assert any(t <= 0.004 for t, _ in peaks) and any(abs(t - 0.2) <= 0.004 for t, _ in peaks)
    assert not any(0.05 < t < 0.15 for t, _ in peaks), peaks
    alone, _ = fh.consensus_onsets(audios[:1], SR)  # 1 キットだけなら、その音の立ち上がりが全部見える
    assert any(abs(t - 0.1) <= 0.004 for t, _ in fh._peaks(alone, rate))
    assert fh.consensus_onsets([np.zeros(SR // 2)], SR)[0].size == 0  # 無音は、数えない


def test_classify_note_compares_the_midi_time_the_shifted_time_and_between():
    end, off, u = 0.6, 0.040, 0.150

    def label(peaks, others=(), u=u, off=off):
        return fh.classify_note(peaks, end, u, off, list(others))

    assert label([(0.151, 0.8)])[0] == "MIDI の時刻" and abs(label([(0.151, 0.8)])[1] - 0.025) < 1e-9
    assert label([(0.189, 0.8)])[0] == "ずれた時刻" and abs(label([(0.189, 0.8)])[1] - 0.975) < 1e-9
    assert label([(0.170, 0.8)])[0] == "間" and abs(label([(0.170, 0.8)])[1] - 0.5) < 1e-9
    assert label([])[0] == "弱い" and label([(0.151, 0.05)])[0] == "弱い"
    assert label([(0.150, 0.8), (0.190, 0.5)])[0] == "分からない"  # 2 か所に、同じくらいの山
    assert label([(0.150, 0.8), (0.190, 0.3)])[0] == "MIDI の時刻"  # 半分より低い山は、数えない
    # ほかの打が鳴っているかもしれない時刻が、区間の近くにあれば、決めない（その打の音かもしれない）
    assert label([(0.151, 0.8)], others=[0.160])[0] == "混ざる" and label([(0.189, 0.8)], others=[0.200])[0] == "混ざる"
    assert label([(0.151, 0.8)], others=[0.170])[0] == "MIDI の時刻"  # 間の区間だけが見えないときは、両端で決める
    assert label([(0.151, 0.8), (0.170, 0.9)], others=[0.170])[0] == "MIDI の時刻"  # 見えない区間の山は、使わない
    assert label([(0.151, 0.8)], others=[0.163])[0] == "MIDI の時刻" and label([(0.151, 0.8)], others=[0.162])[0] == "混ざる"
    # ずれた時刻が音の頭より前: MIDI の時刻の区間だけで見る。その区間が音の頭にかかっていれば「頭（0 ms）」
    assert label([(0.001, 1.0)], u=0.0, off=-0.030)[0] == "頭（0 ms）"
    assert label([(0.021, 0.6)], u=0.020, off=-0.030)[0] == "MIDI の時刻"
    assert label([], u=0.020, off=-0.030)[0] == "弱い"
    # 見えている音の終わりより後ろの区間は、決めない
    assert fh.classify_note([(0.151, 0.8)], 0.17, u, off, [])[0] == "混ざる"
    # ずれが小さいときは、区間を狭くする（ずれの 0.4 倍）
    assert label([(0.150, 0.8)], off=0.010)[0] == "MIDI の時刻" and label([(0.160, 0.8)], off=0.010)[0] == "ずれた時刻"
    assert label([(0.155, 0.8)], off=0.010)[0] == "間"


def test_classify_group_uses_decided_notes_to_unblock_their_neighbours():
    """ずれが −30 ms、打が 0・20・150 ms。20 ms の打の「ずれた時刻」（−10 ms）は、最初の打の区間の近くなので、最初の打は、はじめは
    決められない。20 ms の打が MIDI の時刻で鳴っていると決まると、最初の打も決まる。"""
    notes = [(0.0, 110, "k"), (0.020, 90, "h"), (0.150, 110, "s"), (0.400, 100, "k")]
    peaks = [(0.001, 1.0), (0.021, 0.6), (0.121, 0.9)]
    assert fh.classify_note(peaks, 0.6, 0.0, -0.030, [0.020, -0.010, 0.150, 0.120])[0] == "混ざる"
    got = fh.classify_group(peaks, 0.6, notes, -0.030)
    assert [(n["u_ms"], n["label"]) for n in got] == [(0.0, "頭（0 ms）"), (20.0, "MIDI の時刻"), (150.0, "ずれた時刻")]  # 300 ms より後の打は、調べない
    assert got[2]["r"] == 0.97 and got[0]["vel"] == 110 and got[1]["cls"] == "h"
    # ずれた時刻が、次の打の MIDI の時刻と重なる 2 打は、どちらも決められない
    got = fh.classify_group([(0.101, 1.0), (0.141, 0.9)], 0.6, [(0.100, 100, "k"), (0.140, 100, "s")], 0.040)
    assert [(n["label"], n["r"]) for n in got] == [("混ざる", None), ("混ざる", None)]


def test_boundary_scores_use_each_peak_once():
    notes = [(0.0, 110, "k"), (0.020, 90, "h"), (0.150, 110, "s"), (0.250, 100, "k"), (0.500, 100, "s")]
    peaks = [(0.001, 1.0), (0.021, 0.6), (0.190, 0.9), (0.290, 0.8), (0.541, 0.7)]
    times, scores = fh.boundary_scores(peaks, notes, 0.040)
    assert times == [0.0, 0.020, 0.150, 0.250]  # 300 ms までの打
    assert np.allclose(scores, [0.1, 2.1, 3.3, 1.5, -0.1])  # 最初の 2 打が MIDI の時刻のまま、が最も合う
    g = {"notes": [{"u_ms": t * 1000.0} for t in times], "scores": scores}
    assert [t for t in fh.BOUNDARY_GRID_MS if fh._fits(g, t)] == [30.0, 40.0, 46.4, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 130.0, 150.0]
    # ずれが負: ずれた時刻が音の頭より前になる打は、音の頭で鳴るものとして数える（山は、1 つの打にだけ使う）
    _, scores = fh.boundary_scores([(0.001, 1.0), (0.021, 0.6), (0.120, 0.9)], notes[:3], -0.030)
    assert np.allclose(scores, [1.3, 1.3, 2.5, 0.7])
    # 1 つの山を、2 つの打に使わない: 60 ms の打がずれたのか、100 ms の打がそのままなのかは、この山だけでは決まらない
    _, scores = fh.boundary_scores([(0.100, 1.0)], [(0.060, 100, "k"), (0.100, 100, "s")], 0.040)
    assert np.allclose(scores, [1.0, -1.0, 1.0])
    table = fh.boundary_table([{"notes": g["notes"], "scores": list(scores)} for scores in ([0.1, 2.1, 3.3, 1.5, -0.1], [1.0, 1.1, 1.0, 1.1, 1.0])])
    assert table[0] == "手がかりのあるまとまり: 1" and "| 46.4 | 1 | 0 |" in table and "| 200 | 0 | 1 |" in table  # 得点の幅が小さいまとまりは、数えない
    rows = fh.misfit_list([{"notes": g["notes"], "scores": [0.1, 2.1, 3.3, 1.5, -0.1], "offset_ms": 40.0, "kits": 4, "performance": "p", "recording": "1-44"}], 200.0)
    assert len(rows) == 1 and "全部ずれた時刻:+0.10" in rows[0] and "0:+2.10 20:+3.30 150:+1.50 250:-0.10" in rows[0]
    assert fh.misfit_list([{"notes": g["notes"], "scores": [0.1, 2.1, 3.3, 1.5, -0.1], "offset_ms": 40.0, "kits": 4, "performance": "p", "recording": "1-44"}], 50.0) == []


def test_tables_about_the_first_note_and_the_number_of_affected_notes():
    lines = fh.first_note_table([(0.0, 0.040), (0.0, -0.030), (0.020, 0.004), (0.4, 0.0)])
    assert lines[2:] == ["| 0〜0.05 | 2 | 2 | 2 | 2 | 0 | 35.0 |", "| 10〜30 | 1 | 0 | 0 | 0 | 0 | 4.0 |", "| 300〜1000 | 1 | 0 | 0 | 0 | 0 | 0.0 |"]
    late = fh.late_first_note_list([(0.4, 0.012, "drummer1/session1/9_rock_100_beat_4-4", "1-44", 5), (0.0, 0.040, "p", "1-44", 4), (0.4, 0.004, "q", "1-44", 4)])
    assert len(late) == 1 and "最初の打   400.0 ms" in late[0] and "ずれ  +12.0" in late[0] and "9_rock_100_beat_4-4 1-44" in late[0]
    assert fh.late_first_note_list([]) == ["  無し"]
    lines = fh.impact_lines([(0.040, 4, [0.0, 0.020, 0.060, 0.150]), (0.0, 3, [0.4, 0.65])], 0.010)
    assert lines[0] == "使うトラック 7 本（打 22）のうち、ずれが 10 ms 以上のもの 4 本（57.1%、打 16）。"
    assert lines[1] == "その中で、頭から 50 ms 未満の打 8（1 本あたり 2.00）、50〜110 ms の打 4（1 本あたり 1.00）。全部の打に対して 36.36% と 18.18%。"
    assert fh.impact_lines([], 0.010) == []
