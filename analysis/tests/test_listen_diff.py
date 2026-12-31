"""`listen_diff.py`（2 つの回の、音の違う所だけを聞き比べる音を作る）のテスト。"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import listen_diff as ld  # noqa: E402
from drumeval import Hit  # noqa: E402
from drumeval.labels import save_hits_midi  # noqa: E402

SR = 22050


def _burst(sr: int, seed: int, sec: float = 0.12, hi: bool = True) -> np.ndarray:
    """短い雑音の音（打の代わり）。`hi` なら高い帯域、そうでなければ低い帯域。"""
    rng = np.random.default_rng(seed)
    n = int(sec * sr)
    x = rng.standard_normal(n) * np.exp(-np.arange(n) / (0.03 * sr))
    spec = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1.0 / sr)
    spec[(f < 4000) if hi else (f > 400)] = 0.0
    return np.fft.irfft(spec, n)


def _song(sr: int, sec: float, times: list[float], seed: int = 0, hi: bool = True) -> np.ndarray:
    x = np.zeros(int(sec * sr))
    for k, t in enumerate(times):
        b = _burst(sr, seed + k, hi=hi)
        a = int(t * sr)
        x[a : a + b.size] += b[: x.size - a]
    return x


def test_difference_curve_is_zero_for_the_same_sound_and_peaks_where_one_has_an_extra_hit():
    base = _song(SR, 6.0, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    extra = base + _song(SR, 6.0, [3.0], seed=50)
    curve, hop = ld.difference_curve(base, base.copy(), base, SR)
    assert np.all(curve == 0.0)
    curve, hop = ld.difference_curve(base, extra, base, SR)
    t = np.arange(curve.size) * hop
    assert abs(t[int(np.argmax(curve))] - 3.03) < 0.06  # 足した音の所が、最も大きい
    assert np.all(curve[(t < 2.85) | (t > 3.3)] == 0.0)  # ほかの所は、同じ音なので 0
    # 全体の音量が違うだけなら、どこも 0（全体の音量の差は、違いに数えない）
    for db in (1.0, 3.0, -6.0):
        assert np.all(ld.difference_curve(base, base * 10 ** (db / 20), base, SR)[0] == 0.0)
    # 全体の音量が違っていても、足した音の所だけが残る
    curve, _ = ld.difference_curve(base, extra * 10 ** (-4 / 20), base, SR)
    assert abs(t[int(np.argmax(curve))] - 3.03) < 0.06 and np.all(curve[(t < 2.85) | (t > 3.3)] == 0.0)
    # 1 つの打だけ音量が違うとき: 1 dB なら数えない、3 dB なら数える
    one = _song(SR, 6.0, [0.5, 1.5, 2.5, 3.5, 4.5, 5.5])
    for db, differs in ((1.0, False), (3.0, True)):
        louder = one.copy()
        louder[int(2.4 * SR) : int(2.9 * SR)] *= 10 ** (db / 20)
        curve, _ = ld.difference_curve(one, louder, one, SR)
        assert (curve.max() > 0.0) == differs
        assert np.all(curve[(t < 2.3) | (t > 3.0)] == 0.0)


def test_difference_curve_does_not_depend_on_which_is_a_and_which_is_b():
    base = _song(SR, 4.0, [0.5, 1.5, 2.5, 3.5])
    other = base + _song(SR, 4.0, [2.0], seed=9, hi=False)
    ab, _ = ld.difference_curve(base, other, base, SR)
    ba, _ = ld.difference_curve(other, base, base, SR)
    assert np.allclose(ab, ba)
    # 全体の音量が違う 2 つでも、同じ（全体の音量の差は、両方に半分ずつ割り振る）
    ab, _ = ld.difference_curve(base, 0.4 * other, base, SR)
    ba, _ = ld.difference_curve(0.4 * other, base, base, SR)
    assert ab.max() > 0.0 and np.allclose(ab, ba)


def test_difference_curve_is_relative_to_the_loudness_of_the_reference():
    base = _song(SR, 4.0, [0.5, 1.5, 2.5, 3.5])
    other = base + _song(SR, 4.0, [2.0], seed=9, hi=True)
    curve, _ = ld.difference_curve(base, other, base, SR)
    # 3 つの音を同じ倍率で大きくしても、変わらない（録音の音量によらない）
    assert np.allclose(ld.difference_curve(4 * base, 4 * other, 4 * base, SR)[0], curve)
    # 元の音だけを 2 倍（大きさは 2 の 0.6 乗倍）にすると、その分、小さくなる
    assert np.allclose(ld.difference_curve(base, other, 2 * base, SR)[0], curve / 2 ** (2 * ld.LOUDNESS_POWER))
    # 足した音が、元の音と同じくらいの大きさなら、その所の値は、1 の桁（元の平均の大きさに対する割合）
    assert 0.5 < curve.max() < 20.0


def test_pick_spots_takes_the_largest_first_centers_it_and_does_not_overlap():
    hop = 0.01
    curve = np.zeros(2000)  # 20 秒
    curve[500:510] = 1.0  # 5.0 秒の所に、小さい違い
    curve[1200:1240] = 1.0  # 12.0〜12.4 秒に、大きい違い
    spots = ld.pick_spots(curve, hop, clip_sec=3.0, max_spots=6, min_score=1e-6)
    assert len(spots) >= 2
    (t1, s1), (t2, s2) = spots[:2]
    assert s1 > s2
    assert abs((t1 + 1.5) - 12.2) < 0.05  # 違いが、切り出した音の真ん中に来る
    assert abs((t2 + 1.5) - 5.05) < 0.05
    starts = sorted(t for t, _ in spots)
    assert all(b - a >= 3.0 - 1e-9 for a, b in zip(starts, starts[1:]))  # 重ならない
    assert all(0.0 <= t <= 20.0 - 3.0 + 1e-9 for t, _ in spots)  # 曲の中に収まる
    assert [s for _, s in spots] == sorted((s for _, s in spots), reverse=True)  # 大きい順


def test_pick_spots_stops_at_the_limit_and_at_small_differences():
    hop = 0.01
    curve = np.zeros(3000)
    for k, at in enumerate((300, 900, 1500, 2100, 2700)):
        curve[at : at + 20] = 1.0 / (k + 1)
    assert len(ld.pick_spots(curve, hop, 3.0, max_spots=2, min_score=1e-6)) == 2
    spots = ld.pick_spots(curve, hop, 3.0, max_spots=10, min_score=0.05)
    assert [round(t + 1.5, 1) for t, _ in spots] == [3.1, 9.1]  # 3 つ目からは、下限より小さい（均した値は、真ん中の重み 2/300 × 20 コマ ÷ (k+1) ≒ 0.133/(k+1)）
    assert [s for _, s in spots] == pytest.approx([0.133, 0.0667], rel=0.02)
    assert ld.pick_spots(np.zeros(1000), hop, 3.0, 6) == []  # 違いが無ければ、取らない
    assert ld.pick_spots(np.zeros(0), hop, 3.0, 6) == []
    short = ld.pick_spots(np.ones(100), hop, 3.0, 6, min_score=0.5)  # 1 か所の長さより短い曲: 全体を 1 か所として
    assert short == [(0.0, pytest.approx(1.0))]


def test_hit_differences_pairs_hits_of_the_same_class_within_the_tolerance():
    a = [Hit(1.000, "kick", 100), Hit(1.000, "hihat_closed", 60), Hit(2.000, "hihat_closed", 60), Hit(3.000, "snare", 90)]
    b = [Hit(1.012, "kick", 90), Hit(1.020, "hihat_closed", 50), Hit(2.045, "hihat_closed", 60), Hit(2.500, "hihat_open", 70), Hit(3.000, "tom_high", 90)]
    only_a, only_b = ld.hit_differences(a, b)
    assert [(h.time, h.cls) for h in only_a] == [(2.000, "hihat_closed"), (3.000, "snare")]  # 45 ms 離れた打は、別の打。種類が違えば、同じ時刻でも別
    assert [(h.time, h.cls) for h in only_b] == [(2.045, "hihat_closed"), (2.500, "hihat_open"), (3.000, "tom_high")]
    assert ld.hit_differences(a, a) == ([], [])
    assert ld.hit_differences([], b) == ([], sorted(b, key=lambda h: h.time))
    # 1 対 1 で組にする: 近くに 2 つあっても、1 つの打は 1 回しか使わない
    only_a, only_b = ld.hit_differences([Hit(1.0, "snare", 90)], [Hit(0.99, "snare", 90), Hit(1.01, "snare", 90)])
    assert only_a == [] and len(only_b) == 1


def test_with_other_class_looks_at_hits_of_other_classes_at_the_same_time():
    hits = [Hit(1.000, "snare", 100), Hit(1.020, "hihat_closed", 60), Hit(2.000, "hihat_closed", 60), Hit(2.010, "hihat_open", 60)]
    assert ld.with_other_class(hits[1], hits)  # スネアと同時
    assert not ld.with_other_class(hits[2], hits)  # 近くにあるのは、同じ種類（ハイハット）の打だけ
    # 「同時」は 30 ms 以内: 25 ms 離れた打は同時、50 ms 離れた打は別
    assert ld.with_other_class(Hit(5.000, "hihat_closed", 60), [Hit(5.025, "kick", 100)])
    assert not ld.with_other_class(Hit(5.000, "hihat_closed", 60), [Hit(5.050, "kick", 100)])


def test_build_clip_lays_out_reference_a_b_with_one_gain_for_all():
    sr = 8000
    n = sr * 10
    tracks = [np.full(n, 0.5), np.full(n, 0.25), np.full(n, 1.0)]
    audio, at = ld.build_clip(tracks, sr, [2.0, 6.0], clip_sec=1.0, orders=[(0, 1, 2), (0, 2, 1)], beep=False)
    block = 3 * 1.0 + 2 * ld.GAP_SEC + ld.BLOCK_GAP_SEC
    assert at == [0.0, pytest.approx(block)]
    assert audio.size == int(round(2 * block * sr))
    mid = lambda k, j: float(audio[int((k * block + j * (1.0 + ld.GAP_SEC) + 0.5) * sr)])  # noqa: E731
    # 最大値が PEAK になる 1 つの倍率（最も大きい音 ＝ 1.0 の音が PEAK）。音どうしの比は、そのまま
    assert [mid(0, j) for j in range(3)] == pytest.approx([0.5 * ld.PEAK, 0.25 * ld.PEAK, 1.0 * ld.PEAK])
    assert [mid(1, j) for j in range(3)] == pytest.approx([0.5 * ld.PEAK, 1.0 * ld.PEAK, 0.25 * ld.PEAK])  # 2 か所目は、順が逆
    assert audio[int((1.0 + ld.GAP_SEC / 2) * sr)] == 0.0  # 音と音の間は、無音
    assert abs(audio[0]) < 1e-9 and abs(audio[int(1.0 * sr) - 1]) < 0.2  # 頭と終わりは、坂
    with_beep, at_beep = ld.build_clip(tracks, sr, [2.0], clip_sec=1.0, orders=[(0, 1, 2)], beep=True)
    lead = int(round((ld.BEEP_SEC + ld.BEEP_GAP_SEC) * sr))
    assert with_beep.size == lead + int(round(block * sr))
    assert np.max(np.abs(with_beep[: int(ld.BEEP_SEC * sr)])) == pytest.approx(ld.BEEP_LEVEL, rel=0.03)  # 合図の音量は、決まった値（倍率を掛けない）
    quiet, _ = ld.build_clip([0.01 * t for t in tracks], sr, [2.0], clip_sec=1.0, orders=[(0, 1, 2)], beep=True)  # 小さい音（倍率が 90 倍）でも同じ
    assert np.max(np.abs(quiet[: int(ld.BEEP_SEC * sr)])) == pytest.approx(ld.BEEP_LEVEL, rel=0.03)
    assert np.allclose(quiet, with_beep)
    assert np.allclose(with_beep[lead:], audio[: int(round(block * sr))])


def test_blind_order_depends_only_on_seed_song_and_spot():
    orders = [ld.blind_order(0, "a01", k) for k in range(1, 41)]
    assert orders == [ld.blind_order(0, "a01", k) for k in range(1, 41)]
    assert {("a", "b"), ("b", "a")} == set(orders)  # 両方の順が出る
    assert orders != [ld.blind_order(1, "a01", k) for k in range(1, 41)]
    assert orders != [ld.blind_order(0, "a02", k) for k in range(1, 41)]


def _write_run(song_dir: Path, tag: str, audio: np.ndarray, hits: list[Hit], sr: int = SR) -> None:
    import soundfile as sf

    sf.write(str(song_dir / f"rerender_midi_{tag}.wav"), (audio / (np.max(np.abs(audio)) + 1e-9) * 0.9).astype(np.float32), sr)  # run_eval.py と同じく、最大値を 0.9 に
    save_hits_midi(hits, song_dir / f"hits_model_{tag}.mid")


@pytest.fixture()
def stems(tmp_path):
    """2 曲の、2 つの回（x と y）の材料。s1 は、y の回にだけ、8.0 秒にハイハット（スネアと同時）と 13.0 秒にハイハット（離れた打）。s2 は、2 つの回が同じ。"""
    import soundfile as sf

    root = tmp_path / "stems"
    grid = [0.5 + k for k in range(20)]
    for sid in ("s1", "s2"):
        d = root / sid
        d.mkdir(parents=True)
        kicks = _song(SR, 21.0, grid, seed=100, hi=False)
        snare_t = [8.0]
        base = kicks + 0.8 * _song(SR, 21.0, snare_t, seed=300, hi=True) * 0.0 + _song(SR, 21.0, [8.0], seed=301, hi=False)
        hits = [Hit(t, "kick", 100) for t in grid] + [Hit(8.0, "snare", 110)]
        sf.write(str(d / "original_cut.wav"), (0.3 * base).astype(np.float32), SR)
        _write_run(d, "x", base, hits)
        if sid == "s1":
            added = [8.01, 13.0]
            _write_run(d, "y", base + _song(SR, 21.0, added, seed=500, hi=True), hits + [Hit(t, "hihat_closed", 70) for t in added])
        else:
            _write_run(d, "y", base, hits)
    return root


def test_main_writes_clips_list_and_json(stems, tmp_path):
    import soundfile as sf

    out = tmp_path / "out"
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out), "--spots", "4"]) == 0
    res = json.loads((out / "listen.json").read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in res["songs"]}
    assert set(by_id) == {"s1", "s2"} and res["skipped"] == {}
    s1, s2 = by_id["s1"], by_id["s2"]
    assert s2["spots"] == [] and s2["difference"] == 0.0 and "file" not in s2 and not (out / "s2.wav").exists()  # 同じ音の曲は、か所が無い
    assert s1["only_a"] == {} and s1["only_b"] == {"hihat": 2} and s2["only_b"] == {}
    assert len(s1["spots"]) == 2
    centers = sorted(r["song_sec"] + 1.5 for r in s1["spots"])
    assert abs(centers[0] - 8.05) < 0.1 and abs(centers[1] - 13.05) < 0.1  # 足した 2 つの打の所
    for r in s1["spots"]:
        assert r["order"] == ["a", "b"] and r["only_a"] == [] and len(r["only_b"]) == 1
        h = r["only_b"][0]
        assert h["cls"] == "hihat" and h["with_other"] == (abs(h["time"] - 8.01) < 0.01)  # 8.0 秒の打は、スネアと同時。13.0 秒の打は、離れている
        assert abs(h["in_clip"] - 1.45) < 0.1
        assert r["dist_b"] > r["dist_a"] >= 0.0  # 元（x と同じ音）に、足した打は無い ＝ 距離は、足した回の方が遠い
    audio, sr = sf.read(str(out / "s1.wav"))
    block = ld.BEEP_SEC + ld.BEEP_GAP_SEC + 3 * 3.0 + 2 * ld.GAP_SEC + ld.BLOCK_GAP_SEC
    assert sr == SR and abs(audio.size / sr - 2 * block) < 0.01
    assert [r["file_sec"] for r in s1["spots"]] == pytest.approx([0.0, block], abs=0.01)
    assert np.max(np.abs(audio)) == pytest.approx(ld.PEAK, abs=1e-3)
    # 1 か所目の中身: 元と A は同じ音（同じ材料を、RMS を合わせて並べた）。B には、足した打がある
    lead = ld.BEEP_SEC + ld.BEEP_GAP_SEC
    seg = lambda j: audio[int((lead + j * (3.0 + ld.GAP_SEC)) * sr) : int((lead + j * (3.0 + ld.GAP_SEC) + 3.0) * sr)]  # noqa: E731
    assert np.allclose(seg(0), seg(1), atol=2e-3)
    assert np.max(np.abs(seg(2) - seg(1))) > 0.05

    md = (out / "listen.md").read_text(encoding="utf-8")
    assert "元 → A（x） → B（y）" in md and "| s1 | 21 | 2 |" in md and "| s2 | 21 | 0 | 0.00 | 0 | 0 |" in md
    assert "ハイハット 1（ほかの種類の打と同時 1）" in md and "| ハイハット 1 |" in md
    assert "s1: 1= 2=" in md and "s2:" not in md.split("## 答えの書き方")[1]


def test_main_blind_hides_the_order_and_the_hits_from_the_list(stems, tmp_path):
    import soundfile as sf

    out = tmp_path / "blind"
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out), "--blind", "--seed", "3", "--no-beep", "--only", "s1"]) == 0
    res = json.loads((out / "listen.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in res["songs"]] == ["s1"] and res["blind"] is True and res["seed"] == 3
    spots = res["songs"][0]["spots"]
    assert [r["order"] for r in spots] == [list(ld.blind_order(3, "s1", r["n"])) for r in spots]
    audio, sr = sf.read(str(out / "s1.wav"))
    for r in spots:  # 元と同じ音（＝ x の回）が、order の通りの位置にある
        seg = lambda j: audio[int((r["file_sec"] + j * (3.0 + ld.GAP_SEC)) * sr) : int((r["file_sec"] + j * (3.0 + ld.GAP_SEC) + 3.0) * sr)]  # noqa: E731, B023
        same = [bool(np.allclose(seg(0), seg(j), atol=2e-3)) for j in (1, 2)]
        assert same == [o == "a" for o in r["order"]]
    md = (out / "listen.md").read_text(encoding="utf-8")
    assert "元 → 1 つ目 → 2 つ目" in md and "入れ替えてある" in md
    assert "ハイハット" not in md and "にだけある打" not in md  # 打の違いは、書かない（どちらが足した回かが分かるので）
    import re

    rows = [ln for ln in md.splitlines() if ln.startswith("| s1 |") or re.match(r"\| [12] \|", ln)]
    assert len(rows) == 3 and all(ln.count("|") == 5 for ln in rows)  # 曲の行も、か所の行も、4 つの欄だけ（打の欄が無い）
    assert "`1`（1 つ目が元に近い）" in md
    # 同じ材料と種なら、何度作っても同じ
    out2 = tmp_path / "blind2"
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out2), "--blind", "--seed", "3", "--no-beep", "--only", "s1"]) == 0
    assert json.loads((out2 / "listen.json").read_text(encoding="utf-8"))["songs"] == res["songs"]


def test_spot_hits_are_judged_against_the_hits_of_their_own_run(tmp_path):
    """片方にだけある打が「ほかの種類の打と同時」かどうかは、その打のある回の打で見る（相手の回の打ではない）。"""
    import soundfile as sf

    d = tmp_path / "stems" / "s3"
    d.mkdir(parents=True)
    grid = [0.5 + k for k in range(12)]
    base = _song(SR, 13.0, grid, seed=100, hi=False)
    kicks = [Hit(t, "kick", 100) for t in grid]
    sf.write(str(d / "original_cut.wav"), (0.3 * base).astype(np.float32), SR)
    # p の回: 5.0 秒に、ハイハットとスネア（どちらも p にだけある。互いに同時）。q の回: 9.0 秒に、ハイハットだけ
    _write_run(d, "p", base + _song(SR, 13.0, [5.0], seed=500, hi=True), kicks + [Hit(5.0, "hihat_closed", 70), Hit(5.01, "snare", 100)])
    _write_run(d, "q", base + _song(SR, 13.0, [9.0], seed=600, hi=True), kicks + [Hit(9.0, "hihat_closed", 70)])
    out = tmp_path / "out"
    assert ld.main([str(d.parent), "--a", "p", "--b", "q", "--out-dir", str(out)]) == 0
    s3 = json.loads((out / "listen.json").read_text(encoding="utf-8"))["songs"][0]
    assert s3["only_a"] == {"snare": 1, "hihat": 1} and s3["only_b"] == {"hihat": 1}
    by_time = {round(h["time"]): (h["cls"], h["with_other"]) for r in s3["spots"] for key in ("only_a", "only_b") for h in r[key] if h["cls"] == "hihat"}
    assert by_time == {5: ("hihat", True), 9: ("hihat", False)}
    md = (out / "listen.md").read_text(encoding="utf-8")
    assert "スネア 1（ほかの種類の打と同時 1）、ハイハット 1（ほかの種類の打と同時 1）" in md and "| sn1 hi1 | hi1 |" in md


def test_main_reports_missing_material(stems, tmp_path, capsys):
    (stems / "s2" / "rerender_midi_y.wav").unlink()
    out = tmp_path / "out"
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out)]) == 0  # 材料の足りない曲は飛ばして、理由を書く
    res = json.loads((out / "listen.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in res["songs"]] == ["s1"] and "rerender_midi_y.wav" in res["skipped"]["s2"]
    assert "飛ばした曲: s2" in (out / "listen.md").read_text(encoding="utf-8")
    # 打点の MIDI が片方に無ければ、打の違いは書かない（音は作る）
    (stems / "s1" / "hits_model_x.mid").unlink()
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out)]) == 0
    s1 = json.loads((out / "listen.json").read_text(encoding="utf-8"))["songs"][0]
    assert "only_b" not in s1 and "only_b" not in s1["spots"][0] and len(s1["spots"]) == 2
    assert "| s1 | 21 | 2 |" in (out / "listen.md").read_text(encoding="utf-8") and "| — | — |" in (out / "listen.md").read_text(encoding="utf-8")
    # 比べられる曲が 1 つも無い、タグが同じ、フォルダが無い: 止まる
    assert ld.main([str(stems), "--a", "x", "--b", "z", "--out-dir", str(tmp_path / "none")]) == 1
    assert "比べられる曲が無い" in capsys.readouterr().err
    assert ld.main([str(stems), "--a", "x", "--b", "x"]) == 1
    assert ld.main([str(tmp_path / "nowhere"), "--a", "x", "--b", "y"]) == 1
    assert ld.main([str(tmp_path), "--a", "x", "--b", "y"]) == 1  # original_cut.wav のある曲のフォルダが無い


def test_main_keeps_the_folder_in_step_with_the_list_and_stays_out_of_the_stems(stems, tmp_path, capsys):
    import shutil

    out = tmp_path / "out"
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out)]) == 0
    (out / "memo.wav").write_bytes(b"x")  # この道具が書いたのではないファイル
    assert (out / "s1.wav").exists()
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out)]) == 0  # 同じ材料で作り直す: 今回書いた音は、残る
    assert (out / "s1.wav").exists() and (out / "memo.wav").exists()
    # 2 つの回が同じ音になった（作り直した）曲は、か所が無い: 前の回の音を残さない。ほかのファイルには触らない
    shutil.copy(str(stems / "s1" / "rerender_midi_x.wav"), str(stems / "s1" / "rerender_midi_y.wav"))
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out)]) == 0
    res = json.loads((out / "listen.json").read_text(encoding="utf-8"))
    assert all("file" not in s and s["spots"] == [] for s in res["songs"])
    assert not (out / "s1.wav").exists() and (out / "memo.wav").exists()
    assert "## 答えの書き方" not in (out / "listen.md").read_text(encoding="utf-8")
    # 壊れた listen.json があっても、止まらない（何も消さない）
    (out / "listen.json").write_text("{", encoding="utf-8")
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out)]) == 0 and (out / "memo.wav").exists()
    # ステムのフォルダの中には、書かない（評価の道具が、曲として拾うので）
    capsys.readouterr()
    for bad in (stems, stems / "listen", stems / "s1" / "listen"):
        assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(bad)]) == 1
        assert "ステムのフォルダの外" in capsys.readouterr().err
    assert not (stems / "listen").exists() and not (stems / "listen.md").exists()


def test_previous_files_lists_only_plain_wav_names_from_the_last_list(tmp_path):
    assert ld.previous_files(tmp_path) == set()
    (tmp_path / "listen.json").write_text(json.dumps({"songs": [{"id": "a", "file": "a.wav"}, {"id": "b"}, {"id": "c", "file": "../c.wav"},
                                                                {"id": "d", "file": "d.txt"}, {"id": "e", "file": 3}]}), encoding="utf-8")
    assert ld.previous_files(tmp_path) == {"a.wav"}  # フォルダの外を指す名前、WAV でない名前は、相手にしない


def test_main_default_out_dir_is_next_to_the_stems_and_untagged_runs_use_a_dash(stems):
    import shutil

    for sid in ("s1", "s2"):  # x の回を、タグなしの名前にする
        shutil.move(str(stems / sid / "rerender_midi_x.wav"), str(stems / sid / "rerender_midi.wav"))
        shutil.move(str(stems / sid / "hits_model_x.mid"), str(stems / sid / "hits_model.mid"))
    assert ld.main([str(stems), "--a", "-", "--b", "y"]) == 0
    out = stems.parent / "results" / "listen_notag_vs_y"
    res = json.loads((out / "listen.json").read_text(encoding="utf-8"))
    assert len(res["songs"]) == 2 and (out / "s1.wav").exists() and (out / "listen.md").exists()
    assert "`rerender_midi.wav`（A）と `rerender_midi_y.wav`（B）" in (out / "listen.md").read_text(encoding="utf-8")
