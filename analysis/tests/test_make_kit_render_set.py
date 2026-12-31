"""タムとシンバルの多い評価用ステムを作る道具（make_kit_render_set.py）: 演奏の選び方と、書き出すフォルダの形。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import make_kit_render_set as mk  # noqa: E402
from drumeval import Hit, load_hits  # noqa: E402
from drumeval.labels import save_hits_midi, to_coarse  # noqa: E402
from tests.test_samplekit import fake_kits  # noqa: E402


def _performance(n_tom: int, n_cymbal: int, seconds: float = 20.0, n_kick: int = 10, n_snare: int = 10, n_hihat: int = 40) -> list[Hit]:
    """種類ごとの打の数を決めた演奏（それぞれ、`seconds` 秒に等間隔）。"""
    hits = []
    for cls, n, vel in (("kick", n_kick, 110), ("snare", n_snare, 100), ("hihat_closed", n_hihat, 70), ("tom_low", n_tom, 90), ("ride", n_cymbal, 80)):
        hits += [Hit(0.05 + (seconds - 0.1) * (k + 0.5) / n, cls, vel - 8 * (k % 5)) for k in range(n)]
    return sorted(hits, key=lambda h: h.time)


def _egmd(root: Path, songs: dict[str, list[Hit]]) -> Path:
    for rel, hits in songs.items():
        p = root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        save_hits_midi(hits, p)
    return root


def test_one_file_per_performance_with_the_smallest_kit_number(tmp_path):
    """同じ演奏の、キット違いの録り直し（名前の終わりの番号だけが違う）は、番号の最も小さい 1 本にまとめる。"""
    assert mk.performance_key(Path("drummer1/session1/1_funk_120_beat_4-4_7.midi")) == (("drummer1", "session1", "1_funk_120_beat_4-4"), 7)
    assert mk.performance_key(Path("x/groove.mid")) == (("x", "groove"), 0)
    hits = _performance(5, 5)
    root = _egmd(tmp_path / "egmd", {
        "drummer1/session1/1_rock_100_beat_4-4_10.midi": hits,
        "drummer1/session1/1_rock_100_beat_4-4_2.midi": hits,  # 番号は、数として比べる（文字の順なら 10 が先）
        "drummer1/session1/1_rock_100_beat_4-4_33.midi": hits,
        "drummer1/session1/2_rock_100_beat_4-4_5.midi": hits,
        "drummer1/session2/1_rock_100_beat_4-4_4.midi": hits,  # 別のセッションの、同じ名前は、別の演奏
        "Drummer0/session1/9_jazz_90_fill_4-4_1.mid": hits,
    })
    (root / "drummer1" / "notes.txt").write_text("MIDI でないファイル", encoding="utf-8")
    got = [p.relative_to(root).as_posix() for p in mk.list_performances(root)]
    assert got == ["Drummer0/session1/9_jazz_90_fill_4-4_1.mid", "drummer1/session1/1_rock_100_beat_4-4_2.midi",
                   "drummer1/session1/2_rock_100_beat_4-4_5.midi", "drummer1/session2/1_rock_100_beat_4-4_4.midi"]


def test_selection_takes_tom_and_cymbal_rich_performances_first(tmp_path):
    """タムとシンバルの「少ない方の数」が多い順。打の少ない演奏、キックかスネアの少ない演奏、短い演奏は、選ばない。"""
    root = _egmd(tmp_path / "egmd", {
        "d1/s1/1_a_1.midi": _performance(12, 30),
        "d1/s1/2_b_1.midi": _performance(40, 25),
        "d1/s1/3_c_1.midi": _performance(25, 60),  # 少ない方が、2_b と同じ 25 ＝ 道の順で、2_b の後
        "d1/s1/4_short_1.midi": _performance(50, 50, seconds=10.0),  # 最後の打が、15 秒より前
        "d1/s1/5_nokick_1.midi": _performance(50, 50, n_kick=3),
        "d1/s1/6_nosnare_1.midi": _performance(50, 50, n_snare=7),
        "d1/s1/7_few_1.midi": _performance(9, 9, n_hihat=20),  # 打が 58
        "d1/s1/8_long_1.midi": _performance(50, 2, seconds=60.0, n_kick=15, n_snare=15),  # 数えるのは、頭の 40 秒（シンバルは 1 打）
    })
    full = mk.select_performances(root, 40.0, 10)
    assert [p.name for p, _ in full] == ["2_b_1.midi", "3_c_1.midi", "1_a_1.midi", "8_long_1.midi"]
    assert [p.name for p, _ in mk.select_performances(root, 40.0, 2)] == ["2_b_1.midi", "3_c_1.midi"]
    long_hits = full[3][1]
    assert max(h.time for h in long_hits) < 40.0 and mk.class_counts(long_hits)["cymbal"] == 1 and mk.class_counts(long_hits)["tom"] == 33
    assert mk.class_counts(full[0][1]) == {"kick": 10, "snare": 10, "hihat": 40, "tom": 40, "cymbal": 25}
    assert [h.time for h in long_hits] == sorted(h.time for h in long_hits)


def _with_crashes(n_crash: int, gap: float, cls: str = "crash") -> list[Hit]:
    """20 秒の、タムとシンバルの無い演奏に、`gap` 秒おきのクラッシュ系の打を `n_crash` 個足す。"""
    return sorted(_performance(0, 0) + [Hit(0.5 + gap * k, cls, 110) for k in range(n_crash)], key=lambda h: h.time)


def test_crash_pick_takes_turns_between_drummers(tmp_path):
    """`--pick crash`: クラッシュ系の打の数と間隔で絞って、多い順に、奏者を 1 人ずつ回す。"""
    root = _egmd(tmp_path / "egmd", {
        "d1/s1/1_a_1.midi": _with_crashes(5, 3.0),
        "d1/s1/2_b_1.midi": _with_crashes(12, 1.0),
        "d1/s1/3_c_1.midi": _with_crashes(8, 2.0, "splash"),
        "d1/s1/4_two_1.midi": _with_crashes(2, 5.0),  # 少なすぎる
        "d1/s1/5_ride_1.midi": _with_crashes(24, 0.5),  # クラッシュで刻む演奏
        "d1/s1/6_cymbals_1.midi": _performance(30, 30),  # ライドだけ
        "d2/s1/1_d_1.midi": _with_crashes(4, 3.0, "china"),
        "d2/s1/2_e_1.midi": _with_crashes(3, 0.8),  # 間隔が、ちょうど下限
    })
    got = [p.relative_to(root).as_posix() for p, _ in mk.select_performances(root, 40.0, 10, "crash")]
    assert got == ["d1/s1/2_b_1.midi", "d2/s1/1_d_1.midi", "d1/s1/3_c_1.midi", "d2/s1/2_e_1.midi", "d1/s1/1_a_1.midi"]
    assert [p.name for p, _ in mk.select_performances(root, 40.0, 2, "crash")] == ["2_b_1.midi", "1_d_1.midi"]
    # 数えるのは、頭の `seconds` 秒の打だけ
    assert [mk.crash_count(h) for h in (_with_crashes(41, 0.4), _with_crashes(40, 0.9), _with_crashes(41, 0.9), [])] == [0, 40, 0, 0]


def test_split_and_every_kit(tmp_path):
    """`--split` は、目録（csv）で、その分割の演奏だけにする。`--each-kit` は、選んだ演奏を、使うキットの全部で鳴らす。"""
    kits = fake_kits(tmp_path / "kits", names=("kit_b", "kit_a", "kit_c"))
    root = _egmd(tmp_path / "egmd", {"d1/s1/1_a_3.midi": _with_crashes(9, 2.0), "d1/s1/2_b_1.midi": _with_crashes(5, 3.0), "d2/s1/1_c_1.midi": _with_crashes(4, 3.0)})
    base = [str(root), "--kits", str(kits), "--sr", "22050", "--pick", "crash"]
    out = tmp_path / "out"
    assert mk.main([*base, str(out), "--split", "test"]) == 1 and not out.exists()  # 目録が無い
    rows = [("d1/s1/1_a_3.midi", "train"), ("d1/s1/1_a_4.midi", "train"), ("d1/s1/2_b_1.midi", "test"), ("d2/s1/1_c_1.midi", "validation")]
    (root / "e-gmd.csv").write_text("drummer,split,midi_filename,audio_filename\n" + "".join(f"d,{s},{m},{m[:-5]}.wav\n" for m, s in rows), encoding="utf-8")
    assert mk.main([*base, str(out), "--split", "test,validation", "--kit-names", "kit_a,kit_c", "--each-kit"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["README.txt", "k01_kit_a", "k01_kit_c", "k02_kit_a", "k02_kit_c"]
    sources = {d.name: (d / "source.txt").read_text(encoding="utf-8").splitlines() for d in out.iterdir() if d.is_dir()}
    assert sources["k01_kit_a"] == ["d1/s1/2_b_1.midi", "kit=kit_a"] and sources["k01_kit_c"] == ["d1/s1/2_b_1.midi", "kit=kit_c"]
    assert sources["k02_kit_a"][0] == sources["k02_kit_c"][0] == "d2/s1/1_c_1.midi"
    assert (out / "k01_kit_a" / "hits.csv").read_bytes() == (out / "k01_kit_c" / "hits.csv").read_bytes()
    assert (out / "k01_kit_a" / "drums.wav").read_bytes() != (out / "k01_kit_c" / "drums.wav").read_bytes()
    text = (out / "README.txt").read_text(encoding="utf-8")
    assert "クラッシュの多い演奏" in text and "test・validation" in text
    assert mk.main([*base, str(tmp_path / "none"), "--split", "nothing"]) == 1  # その分割の演奏が無い


def test_main_writes_songs_with_true_parts_that_the_eval_tools_can_read(tmp_path):
    import soundfile as sf

    from drumeval.stems import find_part_stems, find_stem, read_start_override

    sr = 22050
    kits = fake_kits(tmp_path / "kits", names=("kit_b", "kit_a"))
    root = _egmd(tmp_path / "egmd", {
        "d1/s1/1_a_3.midi": _performance(12, 30),
        "d1/s1/2_b_1.midi": _performance(40, 25, seconds=50.0, n_kick=30, n_snare=30),
        "d1/s2/3_c_1.midi": _performance(25, 0, n_hihat=60),  # シンバルが無い
    })
    out = tmp_path / "out"
    base = [str(root), str(out), "--kits", str(kits), "--sr", str(sr)]
    assert mk.main([*base, "--n", "3"]) == 0
    # キットは、名前の順に回す。曲は、タムとシンバルの少ない方の数が多い順（1_a: 12、2_b: 頭の 40 秒で 20、3_c: 0）
    assert sorted(p.name for p in out.iterdir()) == ["README.txt", "k01_kit_a", "k02_kit_b", "k03_kit_a"]
    sources = {d.name: (d / "source.txt").read_text(encoding="utf-8").splitlines() for d in out.iterdir() if d.is_dir()}
    assert sources == {"k01_kit_a": ["d1/s1/2_b_1.midi", "kit=kit_a"], "k02_kit_b": ["d1/s1/1_a_3.midi", "kit=kit_b"],
                       "k03_kit_a": ["d1/s2/3_c_1.midi", "kit=kit_a"]}
    for d in sorted(p for p in out.iterdir() if p.is_dir()):
        midi = root / sources[d.name][0]
        want = mk.playable_hits(midi, 40.0)
        got = load_hits(d / "hits.csv")
        assert [(round(h.time, 6), h.cls, h.velocity) for h in got] == [(round(h.time, 6), h.cls, h.velocity) for h in want]
        counts = mk.class_counts(want)
        parts = find_part_stems(d)
        assert set(parts) == {c for c, n in counts.items() if n} and find_stem(d).name == "drums.wav"  # 打の無い種類の音は、書かない
        assert read_start_override(d) == 0.0
        mix, mix_sr = sf.read(d / "drums.wav", dtype="float64")
        assert mix_sr == sr and mix.ndim == 1 and sf.info(d / "drums.wav").subtype == "PCM_24"
        assert abs(mix.size / sr - min(want[-1].time + 2.0, 40.0)) < 1.0 / sr + 1e-9
        assert abs(np.max(np.abs(mix)) - 10.0 ** (-1.0 / 20.0)) < 1e-6  # 最大値 −1 dBFS
        total = np.zeros_like(mix)
        for c, path in parts.items():
            x, _ = sf.read(path, dtype="float64")
            assert x.size == mix.size
            total += x
            # その種類の最初の打の前は、無音。打の所に、音がある
            first = min(h.time for h in want if to_coarse(h.cls) == c)
            n0 = int(round(first * sr))
            assert np.max(np.abs(x[: max(n0 - 2, 0)]), initial=0.0) == 0.0 and np.max(np.abs(x[n0: n0 + int(0.01 * sr)])) > 1e-3, (d.name, c)
        assert np.max(np.abs(total - mix)) < 1e-6  # 種類ごとの音の和 ＝ 混ざった音（24 bit の丸めの分だけ違う）
    assert "CC BY 4.0" in (out / "README.txt").read_text(encoding="utf-8")
    assert not (out / "k03_kit_a" / "cymbal.wav").exists() and (out / "k03_kit_a" / "tom.wav").exists()

    # もう何かあるフォルダには、書かない（--overwrite で、書く。同じ入力なら、同じファイル）
    before = (out / "k01_kit_a" / "drums.wav").read_bytes()
    (out / "k01_kit_a" / "drums.wav").write_bytes(b"x")
    assert mk.main([*base, "--n", "3"]) == 1 and (out / "k01_kit_a" / "drums.wav").read_bytes() == b"x"
    assert mk.main([*base, "--n", "3", "--overwrite"]) == 0 and (out / "k01_kit_a" / "drums.wav").read_bytes() == before

    # キットを絞る。無いキットの名前、キットの無いフォルダ、E-GMD の無いフォルダ、条件に合う演奏が無いときは、止まる
    out2 = tmp_path / "out2"
    assert mk.main([str(root), str(out2), "--kits", str(kits), "--sr", str(sr), "--n", "2", "--kit-names", "kit_b"]) == 0
    assert sorted(p.name for p in out2.iterdir()) == ["README.txt", "k01_kit_b", "k02_kit_b"]
    out3 = tmp_path / "out3"
    assert mk.main([str(root), str(out3), "--kits", str(kits), "--kit-names", "kit_b,nope"]) == 1
    assert mk.main([str(root), str(out3), "--kits", str(tmp_path / "no_kits")]) == 1
    assert mk.main([str(tmp_path / "no_egmd"), str(out3), "--kits", str(kits)]) == 1
    empty = _egmd(tmp_path / "egmd_few", {"d1/s1/1_x_1.midi": _performance(9, 9, n_hihat=20)})
    assert mk.main([str(empty), str(out3), "--kits", str(kits)]) == 1
    assert mk.main([str(root), str(out3), "--kits", str(kits), "--n", "-1"]) == 1  # 負の数は、「終わりから 1 つ除く」にならない
    assert mk.main([str(root), str(out3), "--kits", str(kits), "--seconds", "15"]) == 1  # 最後の打が 15 秒より後の演奏は、無い
    assert not out3.exists()
