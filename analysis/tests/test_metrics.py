"""合成データで採点スクリプトの動きを確かめる。"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import Hit, load_hits, m0_transcription_score, multi_resolution_stft_distance, save_hits_csv, transcription_scores  # noqa: E402
from drumeval.labels import load_hits_midi  # noqa: E402


def _pattern(n_bars: int = 4, bpm: float = 120.0) -> list[Hit]:
    beat = 60.0 / bpm
    hits = []
    for bar in range(n_bars):
        t0 = bar * 4 * beat
        hits += [Hit(t0, "kick", 110), Hit(t0 + 2 * beat, "kick", 100)]
        hits += [Hit(t0 + beat, "snare", 115), Hit(t0 + 3 * beat, "snare", 115)]
        hits += [Hit(t0 + k * beat / 2, "hihat_closed", 70) for k in range(8)]
    return hits


def test_perfect_estimate_scores_one():
    ref = _pattern()
    assert m0_transcription_score(ref, ref) == pytest.approx(1.0)


def test_jitter_within_tolerance_still_matches():
    ref = _pattern()
    est = [Hit(h.time + 0.03, h.cls, h.velocity) for h in ref]
    assert m0_transcription_score(ref, est) == pytest.approx(1.0)
    est = [Hit(h.time + 0.08, h.cls, h.velocity) for h in ref]
    assert m0_transcription_score(ref, est) == pytest.approx(0.0)


def test_missing_class_lowers_only_that_class():
    ref = _pattern()
    est = [h for h in ref if h.cls != "snare"]
    s = transcription_scores(ref, est)
    assert s["kick"].f_measure == pytest.approx(1.0)
    assert s["hihat"].f_measure == pytest.approx(1.0)
    assert s["snare"].f_measure == pytest.approx(0.0)
    assert s["snare"].n_est == 0
    # 正解も推定も無い種類は 1
    assert s["tom"].f_measure == pytest.approx(1.0)
    assert m0_transcription_score(ref, est) == pytest.approx(2 / 3)


def test_fine_classes_fold_into_coarse():
    ref = [Hit(0.0, "hihat_closed"), Hit(0.5, "hihat_open"), Hit(1.0, "ride_bell")]
    est = [Hit(0.0, "hihat"), Hit(0.5, "hihat"), Hit(1.0, "cymbal")]
    s = transcription_scores(ref, est)
    assert s["hihat"].f_measure == pytest.approx(1.0)
    assert s["cymbal"].f_measure == pytest.approx(1.0)


def test_csv_roundtrip(tmp_path):
    ref = _pattern(1)
    p = tmp_path / "hits.csv"
    save_hits_csv(ref, p)
    back = load_hits(p)
    assert [(round(h.time, 6), h.cls, h.velocity) for h in back] == [(round(h.time, 6), h.cls, h.velocity) for h in sorted(ref, key=lambda h: h.time)]


def test_midi_gm_map(tmp_path):
    mido = pytest.importorskip("mido")
    mid = mido.MidiFile(ticks_per_beat=480)
    tr = mido.MidiTrack()
    mid.tracks.append(tr)
    tr.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(120), time=0))
    tr.append(mido.Message("note_on", channel=9, note=36, velocity=100, time=0))
    tr.append(mido.Message("note_off", channel=9, note=36, velocity=0, time=120))
    tr.append(mido.Message("note_on", channel=9, note=42, velocity=60, time=120))  # 0.25 秒
    tr.append(mido.Message("note_off", channel=9, note=42, velocity=0, time=120))
    tr.append(mido.Message("note_on", channel=9, note=38, velocity=120, time=120))  # 0.5 秒
    tr.append(mido.Message("note_off", channel=9, note=38, velocity=0, time=120))
    p = tmp_path / "x.mid"
    mid.save(str(p))
    hits = load_hits_midi(p)
    assert [(round(h.time, 3), h.cls, h.velocity) for h in hits] == [(0.0, "kick", 100), (0.25, "hihat_closed", 60), (0.5, "snare", 120)]


def test_stft_distance_zero_for_identical_and_grows_with_difference():
    rng = np.random.default_rng(0)
    sr = 44100
    t = np.arange(sr) / sr
    x = np.sin(2 * np.pi * 110 * t) * np.exp(-6 * t) + 0.01 * rng.standard_normal(sr)
    d0 = multi_resolution_stft_distance(x, x)
    assert d0["total"] == pytest.approx(0.0, abs=1e-9)
    y_small = x + 0.02 * rng.standard_normal(sr)
    y_big = x + 0.2 * rng.standard_normal(sr)
    d_small = multi_resolution_stft_distance(x, y_small)
    d_big = multi_resolution_stft_distance(x, y_big)
    assert 0 < d_small["total"] < d_big["total"]


def test_stft_distance_detects_eq_change():
    """ローパスを掛けると距離が増え、掛け直して戻すと減る（M0-3 の形の確認）。"""
    from scipy.signal import butter, lfilter

    rng = np.random.default_rng(1)
    sr = 44100
    x = rng.standard_normal(sr)  # 白色雑音
    b, a = butter(2, 2000 / (sr / 2))
    y = lfilter(b, a, x)
    d_filtered = multi_resolution_stft_distance(x, y)
    d_same = multi_resolution_stft_distance(x, x)
    assert d_filtered["total"] > d_same["total"] + 0.1


def test_band_balance_shows_missing_highs():
    """高域を落とした音は、音量をそろえた後の高域の差が負になる（「こもる」を数字にする）。"""
    from scipy.signal import butter, lfilter

    from drumeval.metrics import band_balance_db

    sr = 44100
    rng = np.random.default_rng(0)
    x = rng.standard_normal(sr * 2)
    b, a = butter(2, 3000.0 / (sr / 2))
    dull = lfilter(b, a, x)
    d = band_balance_db(x, dull, sr)
    assert d["高"] < -3.0 and d["超高"] < -15.0 and d["低"] > 3.0  # 音量をそろえると低域は相対的に上がる
    same = band_balance_db(x, 0.5 * x, sr)
    assert all(abs(v) < 0.1 for v in same.values())  # 音量だけの違いは差にならない
    absolute = band_balance_db(x, 0.5 * x, sr, match_rms=False)
    assert all(abs(v + 6.02) < 0.1 for v in absolute.values())


def _clicks(sr: int, times: list[float], freq: float, seconds: float, decay: float = 0.03) -> np.ndarray:
    """打点ごとに、減衰する正弦波を置いた音（打の位置の窓の検査用）。"""
    y = np.zeros(int(seconds * sr))
    t = np.arange(int(0.3 * sr)) / sr
    burst = np.sin(2 * np.pi * freq * t) * np.exp(-t / decay)
    for t0 in times:
        a = int(round(t0 * sr))
        m = min(burst.size, y.size - a)
        y[a : a + m] += burst[:m]
    return y


def test_split_bands_puts_a_tone_in_its_band_and_keeps_its_timing():
    """帯域に分けた波形: 音は、その帯域にだけ出て、時刻はずれない。ナイキスト周波数より上の帯域は、作らない。"""
    from drumeval.metrics import split_bands

    sr = 44100
    x = _clicks(sr, [0.5], 2000.0, 1.0)
    bands = split_bands(x, sr)
    assert list(bands) == ["低", "中低", "中", "高", "超高"]
    energy = {name: float(np.sum(b**2)) for name, b in bands.items()}
    assert energy["中"] > 0.9 * float(np.sum(x**2))
    assert max(energy["低"], energy["超高"]) < 1e-3 * energy["中"]
    start = int(0.5 * sr)
    assert float(np.sum(bands["中"][: start - 220] ** 2)) < 1e-3 * energy["中"]  # 打点の 5 ms より前に、音が出ない
    assert list(split_bands(x[::4], sr // 4)) == ["低", "中低", "中", "高"]  # 11 kHz の音に、10 kHz から上の帯域は無い
    assert all(b.shape == (10,) for b in split_bands(np.ones(10), sr).values())  # ごく短い音でも、止まらない


def test_hit_band_balance_reads_only_the_hit_windows():
    """打の位置での帯域の差: 打の所だけを比べる。打の間の音の違いは、数えない。音量は、そろえない。"""
    from drumeval.metrics import hit_band_balance_db, split_bands

    sr = 44100
    times = [0.5 + 0.5 * i for i in range(8)]
    low = _clicks(sr, times, 80.0, 5.0, decay=0.08)
    click = _clicks(sr, times, 3000.0, 5.0, decay=0.004)  # 立ち上がりの、短い高い音
    ref = low + 0.5 * click
    between = _clicks(sr, [t + 0.42 for t in times], 3000.0, 5.0, decay=0.004)  # 打の間（尾の窓より後）の音
    rb = split_bands(ref, sr)
    same = hit_band_balance_db(rb, split_bands(ref + between, sr), sr, times)
    assert set(same) == {"頭", "胴", "尾"} and all(v["n"] == 8 for v in same.values())
    assert all(abs(d) < 0.3 for v in same.values() for d in v["db"].values())  # 打の間の音は、どの窓にも入らない
    dull = hit_band_balance_db(rb, split_bands(low + 0.125 * click, sr), sr, times)  # 立ち上がりの高い音だけ、4 分の 1 に
    assert dull["頭"]["db"]["中"] == pytest.approx(-12.04, abs=0.3)
    assert abs(dull["頭"]["db"]["低"]) < 0.1 and abs(dull["胴"]["db"]["低"]) < 0.1
    quiet = hit_band_balance_db(rb, split_bands(0.5 * ref, sr), sr, times)
    assert quiet["頭"]["db"]["低"] == pytest.approx(-6.02, abs=0.05)  # 音量だけの違いも、そのまま差に出る


def test_hit_band_balance_counts_hits_that_lack_a_band_even_when_the_sum_is_even():
    """足りない打の割合: ある打では鳴り、ある打では鳴らない音は、足した値では打ち消し合っても、打ごとの数に出る。"""
    from drumeval.metrics import hit_band_balance_db, split_bands

    sr = 44100
    times = [0.5 + 0.5 * i for i in range(8)]
    low = _clicks(sr, times, 80.0, 5.0, decay=0.08)
    click = _clicks(sr, times, 3000.0, 5.0, decay=0.004)
    ref = low + 0.5 * click
    # 偶数番目の打には、立ち上がりの高い音が無く、奇数番目の打には、その分だけ多い（エネルギーの和は、元と同じ）
    uneven = low + 0.5 * np.sqrt(2.0) * _clicks(sr, times[1::2], 3000.0, 5.0, decay=0.004)
    got = hit_band_balance_db(split_bands(ref, sr), split_bands(uneven, sr), sr, times)
    assert abs(got["頭"]["db"]["中"]) < 0.3  # 足した値は、ほぼ同じ
    assert got["頭"]["low"]["中"] == pytest.approx(0.5)  # 半分の打で、足りない
    assert got["頭"]["low"]["低"] == 0.0
    # ほとんど音の無い帯域（ここでは、10 kHz から上 ＝ フィルタの漏れだけ）は、値を出さない（聞こえない音どうしの比を、差にしない）
    assert "超高" not in got["頭"]["db"] and "超高" not in got["頭"]["low"]
    same = hit_band_balance_db(split_bands(ref, sr), split_bands(ref, sr), sr, times)
    assert all(v == 0.0 for w in same.values() for v in w["low"].values())
    # 元には無い帯域に、再現が音を足したときは、出す（大きい正の差）
    hiss = _clicks(sr, times, 14000.0, 5.0, decay=0.004)
    added = hit_band_balance_db(split_bands(ref, sr), split_bands(ref + 0.5 * hiss, sr), sr, times)
    assert added["頭"]["db"]["超高"] > 20.0


def test_hit_band_balance_median_tells_one_loud_hit_from_every_hit():
    """打ごとの差の中央値: 足した差は、大きい打 1 つで決まることがある。中央値は、ふつうの打での差。"""
    from drumeval.metrics import hit_band_balance_db, split_bands

    sr = 44100
    times = [0.5 + 0.5 * i for i in range(9)]
    low = _clicks(sr, times, 80.0, 5.5, decay=0.08)
    click = _clicks(sr, times, 3000.0, 5.5, decay=0.004)
    loud = _clicks(sr, times[4:5], 3000.0, 5.5, decay=0.004)  # 5 つ目の打だけ、立ち上がりの高い音が 10 倍
    ref = low + 0.3 * click + 2.7 * loud
    # (1) 大きい打 1 つだけ、その音が抜けた再現: 足した差は大きく負、打ごとの差の中央値は 0、足りない打は 9 つのうち 1 つ
    one = hit_band_balance_db(split_bands(ref, sr), split_bands(low + 0.3 * click - 0.3 * loud, sr), sr, times)["頭"]
    assert one["db"]["中"] < -8.0 and abs(one["med"]["中"]) < 0.1 and one["low"]["中"] == pytest.approx(1 / 9)
    # (2) どの打でも、その音が半分の再現: 両方が −6 dB
    every = hit_band_balance_db(split_bands(ref, sr), split_bands(low + 0.15 * click + 1.35 * loud, sr), sr, times)["頭"]
    assert every["db"]["中"] == pytest.approx(-6.0, abs=0.3) and every["med"]["中"] == pytest.approx(-6.0, abs=0.3)
    assert abs(every["med"]["低"]) < 0.1 and set(every["med"]) == set(every["db"]) == set(every["low"])


def test_band_loudness_weights_follow_the_a_curve():
    """聞こえ方の重み: 1 kHz で 0 dB、低い帯域は小さく、1〜4 kHz がいちばん大きい。"""
    from drumeval.metrics import a_weight_db, band_loudness_weights

    assert a_weight_db(1000.0) == pytest.approx(0.0, abs=0.05)
    assert a_weight_db(100.0) == pytest.approx(-19.1, abs=0.2) and a_weight_db(10000.0) == pytest.approx(-2.5, abs=0.2)
    w = {name: 10.0 * np.log10(v) for name, v in band_loudness_weights().items()}
    assert list(w) == ["低", "中低", "中", "高", "超高"]
    assert w["低"] == pytest.approx(-21.0, abs=1.0) and w["中"] == pytest.approx(1.2, abs=0.2)
    assert w["低"] < w["中低"] < w["中"] and w["超高"] < w["高"] < w["中"]


def test_hit_band_balance_keeps_a_quiet_click_on_a_loud_low_note():
    """低い音が、エネルギーで 40 dB 大きくても、立ち上がりの高い音は、聞こえる帯域として数える（キックのアタック）。"""
    from drumeval.metrics import hit_band_balance_db, split_bands

    sr = 44100
    times = [0.5 + 0.5 * i for i in range(8)]
    low = _clicks(sr, times, 70.0, 5.0, decay=0.08)
    click = 0.05 * _clicks(sr, times, 6000.0, 5.0, decay=0.002)  # エネルギーは、低い音の 1 万分の 1 より小さい
    ref = low + click
    rb = split_bands(ref, sr)
    assert 10 * np.log10(np.sum(rb["高"] ** 2) / np.sum(rb["低"] ** 2)) < -40.0
    got = hit_band_balance_db(rb, split_bands(low, sr), sr, times)  # 再現には、高い音が無い
    assert got["頭"]["db"]["高"] < -10.0 and got["頭"]["low"]["高"] == 1.0
    assert abs(got["頭"]["db"]["低"]) < 0.1 and got["頭"]["low"]["低"] == 0.0


def test_hit_band_mono_loss_counts_what_the_mono_sum_cancels():
    """「再現がモノラルである分」: 中央の音は 0 dB、左右で関係の無い音は −3 dB、左右で逆の向きの音は、消える。"""
    from drumeval.metrics import hit_band_mono_loss_db, split_bands, stereo_is_wide

    sr = 44100
    times = [0.5 + 0.5 * i for i in range(8)]
    n = int(5.0 * sr)
    t = np.arange(int(0.3 * sr)) / sr

    def bursts(wave: np.ndarray) -> np.ndarray:
        y = np.zeros(n)
        for t0 in times:
            a = int(round(t0 * sr))
            y[a : a + wave.size] += wave
        return y

    centre = _clicks(sr, times, 70.0, 5.0, decay=0.08)  # 低: 中央（左右で同じ）
    opposite = 0.3 * _clicks(sr, times, 500.0, 5.0, decay=0.05)  # 中低: 左右で逆の向き
    env = np.exp(-t / 0.05)
    wide_l = 0.3 * bursts(np.sin(2 * np.pi * 2000.0 * t) * env)  # 中: 左右で 90 度ずれた波 ＝ 関係の無い音
    wide_r = 0.3 * bursts(np.cos(2 * np.pi * 2000.0 * t) * env * (t > 0))
    left, right = centre + opposite + wide_l, centre - opposite + wide_r
    assert stereo_is_wide(left, right) and not stereo_is_wide(centre, centre) and not stereo_is_wide(np.zeros(8), np.zeros(8))
    got = hit_band_mono_loss_db(split_bands(left, sr), split_bands(right, sr), sr, times)
    assert set(got) == {"頭", "胴", "尾"} and got["胴"]["n"] == 8
    assert abs(got["胴"]["db"]["低"]) < 0.05
    assert got["胴"]["db"]["中低"] < -20.0  # 逆の向きの音は、モノラルで消える
    assert got["胴"]["db"]["中"] == pytest.approx(-3.0, abs=0.3)
    assert "高" not in got["胴"]["db"] and "low" not in got["胴"]  # 音の無い帯域は、出さない。打ごとの割合は、無い
    # どの値も、0 以下（モノラルにして、増えることは無い）
    assert all(v <= 1e-9 for w in got.values() for v in w["db"].values())
    # 左右が同じなら、どの帯域も 0。打が足りなければ、出さない
    same = hit_band_mono_loss_db(split_bands(left, sr), split_bands(left, sr), sr, times)
    assert all(abs(v) < 1e-9 for w in same.values() for v in w["db"].values())
    assert hit_band_mono_loss_db(split_bands(left, sr), split_bands(right, sr), sr, times[:4]) == {}


def test_hit_band_balance_cuts_windows_at_the_next_hit_and_needs_enough_hits():
    """窓は、次の同じ種類の打点の手前で切る。短くなりすぎた窓は数えず、数えた窓が少ない窓には、値を出さない。"""
    from drumeval.metrics import HIT_BANDS_MIN_HITS, hit_band_balance_db, split_bands

    sr = 44100
    times = [0.5 + 0.1 * i for i in range(10)]  # 100 ms おき: 胴の窓は切られ、尾の窓が取れるのは、最後の打だけ
    x = _clicks(sr, times, 200.0, 3.0) + _clicks(sr, times, 3000.0, 3.0)
    xb = split_bands(x, sr)
    got = hit_band_balance_db(xb, xb, sr, times)
    assert got["頭"]["n"] == 10 and got["胴"]["n"] == 10
    assert "尾" not in got  # 尾の窓は 1 つだけ ＝ 5 打に足りない
    assert hit_band_balance_db(xb, xb, sr, times[: HIT_BANDS_MIN_HITS - 1]) == {}
    assert hit_band_balance_db(xb, xb, sr, []) == {}
    # 次の打の 3 ms 手前に置いた音は、次の打の頭の窓にだけ入り、前の打の胴の窓には入らない
    extra = 10.0 * _clicks(sr, [t + 0.097 for t in times[:-1]], 3000.0, 3.0, decay=0.0005)
    with_extra = hit_band_balance_db(xb, split_bands(x + extra, sr), sr, times)
    assert with_extra["頭"]["db"]["中"] > 3.0
    assert abs(with_extra["胴"]["db"]["中"]) < 0.3


def test_part_distance_ignores_silence_between_hits_and_overall_level():
    """パート 1 つの距離: 音量だけの違いと、打の間の聞こえない所の違いは数えない。打の位置がずれると大きくなる。"""
    from drumeval import part_stft_distance

    sr = 22050
    rng = np.random.default_rng(1)
    t = np.arange(int(0.12 * sr)) / sr
    hit = np.sin(2 * np.pi * 70 * t) * np.exp(-t / 0.03)
    x = np.zeros(2 * sr)
    for k in range(4):
        x[int((0.1 + 0.45 * k) * sr):][: hit.size] += hit
    assert part_stft_distance(x, 0.25 * x) < 1e-6  # 音量だけの違い
    quiet = x + rng.standard_normal(x.size) * 1e-6  # 聞こえない雑音（そのまま測ると、無音の所の対数の差で大きくなる）
    assert part_stft_distance(x, quiet) < 0.05
    assert multi_resolution_stft_distance(x, quiet)["total"] > 5 * part_stft_distance(x, quiet)
    late = np.concatenate([np.zeros(int(0.010 * sr)), x])[: x.size]  # 全部の打が 10 ms 遅い
    assert part_stft_distance(x, late) > 10 * part_stft_distance(x, quiet)


# ---------------------------------------------------------------------------
# 打の強さの正しさ（本当のパート別の録音での大きさと比べる）
# ---------------------------------------------------------------------------

def _bursts(times, amps, sr=22050, seconds=6.0, length=0.15, shift=0.0):
    """各時刻に、絶対値の最大がちょうど `amps` の、短く消える音を置いた「本当のパートの録音」。1 つおきに、向きが逆。"""
    x = np.zeros(int(seconds * sr))
    t = np.arange(int(length * sr)) / sr
    for k, (time, a) in enumerate(zip(times, amps)):
        n0 = int(round((time + shift) * sr))
        seg = (-a if k % 2 else a) * np.exp(-t / 0.02) * np.cos(2 * np.pi * 200.0 * t)  # 頭のサンプルが、絶対値の最大（＝ a）
        x[n0: n0 + seg.size] += seg[: x.size - n0]
    return x


def _db(a):
    return 20.0 * np.log10(np.asarray(a, dtype=float))


def test_level_errors_are_zero_when_levels_follow_the_true_part():
    """推定の大きさが、本当の大きさ + 一定（全体の音量の違い）なら、誤差は 0。時刻が少しずれていても、同じ打どうしを比べる。"""
    from drumeval.metrics import hit_level_errors

    sr = 22050
    times = 0.5 * np.arange(8)  # 最初の打は、音の頭（手前に 3 ms 取れない）
    amps = np.array([0.1, 0.8, 0.3, 0.5, 0.05, 0.6, 0.2, 0.4])
    ref = [Hit(float(t), "snare", 100) for t in times]
    est = [Hit(float(t + (0.01 if k % 2 else -0.01)), "snare", 100) for k, t in enumerate(times)]
    errs = hit_level_errors(ref, {"snare": _bursts(times, amps, sr)}, est, list(_db(amps) + 7.0), sr)
    assert set(errs) == {"snare"} and errs["snare"].size == 8
    assert np.max(np.abs(errs["snare"])) < 1e-6


def test_level_errors_find_the_hits_that_are_off_in_truth_time_order():
    """外れた打だけに、誤差が出る。返る順は、正解の時刻の順（推定の打の並びには、よらない）。"""
    from drumeval.metrics import hit_level_errors

    sr = 22050
    times = 0.3 + 0.5 * np.arange(8)
    amps = np.array([0.1, 0.8, 0.3, 0.5, 0.05, 0.6, 0.2, 0.4])
    ref = [Hit(float(t), "snare_rim" if k % 3 == 0 else "snare", 100) for k, t in enumerate(times)]  # 細かい種類は、粗い種類にまとめる
    levels = _db(amps) - 3.0
    levels[2] += 5.0
    levels[4] -= 4.0
    order = [5, 0, 7, 2, 4, 1, 6, 3]  # 推定の打は、時刻の順に並んでいない
    est = [Hit(float(times[k]), "snare", 100) for k in order]
    errs = hit_level_errors(ref, {"snare": _bursts(times, amps, sr)}, est, [float(levels[k]) for k in order], sr)
    assert np.allclose(errs["snare"], [0, 0, 5.0, 0, -4.0, 0, 0, 0], atol=1e-6)


def test_level_errors_compare_only_matched_hits_of_the_same_class():
    """余分な打、ほかの種類の打、対応の幅（30 ms）の外の打は、比べない。"""
    from drumeval.metrics import LEVEL_MATCH_SEC, hit_level_errors

    sr = 22050
    times = 0.3 + 0.5 * np.arange(8)
    amps = np.full(8, 0.5)
    part = _bursts(times, amps, sr)
    ref = [Hit(float(t), "snare", 100) for t in times]
    est = [Hit(float(t), "snare", 100) for t in times]
    levels = list(_db(amps))
    # 余分なスネア（正解から 0.2 秒）と、スネアの正解の位置にあるキック。どちらも、でたらめな大きさ
    est += [Hit(float(times[3] + 0.2), "snare", 100), Hit(float(times[5]), "kick", 100)]
    levels += [30.0, -70.0]
    errs = hit_level_errors(ref, {"snare": part, "kick": part}, est, levels, sr)
    assert set(errs) == {"snare"} and errs["snare"].size == 8 and np.max(np.abs(errs["snare"])) < 1e-6
    # 40 ms ずれた打は、対応が付かない（採点の幅 50 ms なら、付く）
    assert LEVEL_MATCH_SEC == 0.030
    est[6] = Hit(float(times[6] + 0.040), "snare", 100)
    levels[6] += 9.0
    assert hit_level_errors(ref, {"snare": part}, est, levels, sr)["snare"].size == 7
    wide = hit_level_errors(ref, {"snare": part}, est, levels, sr, tolerance=0.05)["snare"]
    assert wide.size == 8 and wide[6] == pytest.approx(9.0, abs=1e-6)


def test_true_level_stops_at_the_next_hit_of_the_same_coarse_class():
    """本当の大きさは、次の同じ種類の正解の打まで。小さい打の後ろに大きい打があっても、小さい打の大きさは、小さいまま。"""
    from drumeval.metrics import hit_level_errors

    sr = 22050
    times = 0.3 + 0.25 * np.arange(12)
    amps = np.where(np.arange(12) % 2 == 0, 0.05, 0.8)  # 小さい閉じた打と、大きい開いた打が、交互
    ref = [Hit(float(t), "hihat_closed" if k % 2 == 0 else "hihat_open", 100) for k, t in enumerate(times)]
    est = [Hit(float(t), "hihat", 100) for t in times]
    errs = hit_level_errors(ref, {"hihat": _bursts(times, amps, sr)}, est, list(_db(amps)), sr)
    assert errs["hihat"].size == 12 and np.max(np.abs(errs["hihat"])) < 1e-6  # 区間が次の打で止まらないと、±12 dB になる


def test_true_level_is_capped_by_the_segment_limit_of_the_class():
    """本当の大きさを測る区間には、種類ごとの上限がある。上限より後ろの音（正解の打の無い音）は、入らない。"""
    from drumeval.extract import max_len_for
    from drumeval.metrics import hit_level_errors

    sr = 22050
    gap = 2.4
    times = 0.3 + gap * np.arange(6)
    amps = np.full(6, 0.2)
    late = max_len_for("kick") + 0.1  # 上限より後ろで、次の打より前
    assert late + 0.2 < gap
    part = _bursts(times, amps, sr, seconds=16.0) + _bursts(times[::2] + late, np.full(3, 0.9), sr, seconds=16.0)  # 1 つおきに、後ろに大きい音
    ref = [Hit(float(t), "kick", 100) for t in times]
    errs = hit_level_errors(ref, {"kick": part}, ref, list(_db(amps)), sr)
    assert errs["kick"].size == 6 and np.max(np.abs(errs["kick"])) < 1e-6
    # 上限を伸ばすと、後ろの音が入って、1 つおきに外れる
    long = hit_level_errors(ref, {"kick": part}, ref, list(_db(amps)), sr, max_len_sec=late + 0.1)["kick"]
    assert np.max(np.abs(long)) > 5.0


def test_true_level_starts_just_before_the_truth_time():
    """正解の時刻が、音の立ち上がりより少し遅くても、立ち上がりを逃さない（3 ms 手前から測る）。"""
    from drumeval.metrics import LEVEL_LEAD_SEC, hit_level_errors

    sr = 22050
    times = 0.3 + 0.5 * np.arange(6)
    amps = np.array([0.1, 0.8, 0.3, 0.5, 0.05, 0.6])
    assert LEVEL_LEAD_SEC == 0.003
    part = _bursts(times, amps, sr, length=0.0015, shift=-0.002)  # 正解の 2 ms 手前で鳴って、正解の時刻の前に終わる音
    ref = [Hit(float(t), "snare", 100) for t in times]
    errs = hit_level_errors(ref, {"snare": part}, ref, list(_db(amps)), sr)
    assert errs["snare"].size == 6 and np.max(np.abs(errs["snare"])) < 1e-6


def test_level_errors_skip_hits_without_a_level_and_hits_with_no_sound_in_the_true_part():
    from drumeval.metrics import hit_level_errors

    sr = 22050
    times = 0.3 + 0.5 * np.arange(8)
    amps = np.array([0.1, 0.8, 0.3, 0.5, 0.05, 0.6, 0.2, 0.4])
    part = _bursts(times[:7], amps[:7], sr)  # 最後の正解の打には、録音に音が無い
    ref = [Hit(float(t), "tom_low", 100) for t in times]
    levels = [float(v) for v in _db(amps)]
    levels[1] = None  # 大きさの無い打（区間を取れなかった打）
    levels[7] = 0.0  # 音の無い正解に当たった打。比べると、数が変わる
    errs = hit_level_errors(ref, {"tom": part}, ref, levels, sr)
    assert errs["tom"].size == 6 and np.max(np.abs(errs["tom"])) < 1e-6
    # 録音が、打点より短い（録音の終わりより後ろの正解の打）: 比べない。止まらない
    ref.append(Hit(part.size / sr + 1.0, "tom_low", 100))
    assert hit_level_errors(ref, {"tom": part}, ref, levels + [0.0], sr)["tom"].size == 6


def test_level_errors_need_enough_hits_and_a_true_part():
    """対応の付いた打が 5 つに満たない種類と、本当のパートの録音の無い種類は、返さない。"""
    from drumeval.metrics import LEVEL_MIN_HITS, hit_level_errors

    sr = 22050
    times = 0.3 + 0.5 * np.arange(5)
    amps = np.array([0.1, 0.8, 0.3, 0.5, 0.05])
    part = _bursts(times, amps, sr)
    ref = [Hit(float(t), "kick", 100) for t in times]
    levels = list(_db(amps))
    assert LEVEL_MIN_HITS == 5
    assert hit_level_errors(ref, {"kick": part}, ref, levels, sr)["kick"].size == 5
    assert hit_level_errors(ref[:4], {"kick": part}, ref[:4], levels[:4], sr) == {}
    assert hit_level_errors(ref[:4], {"kick": part}, ref[:4], levels[:4], sr, min_hits=4)["kick"].size == 4
    assert hit_level_errors(ref, {"snare": part}, ref, levels, sr) == {}  # キックの録音が無い
    assert hit_level_errors(ref, {"kick": part}, [], [], sr) == {} and hit_level_errors([], {"kick": part}, ref, levels, sr) == {}


def test_hits_at_same_position_counts_toms_on_kicks():
    """「キックと同じ位置のタム」: タムの打のうち、30 ms 以内にキックのある打を数える（種類は、粗い 5 種類にまとめる。順は問わない）。"""
    from drumeval.metrics import hits_at_same_position

    hits = [Hit(1.0, "kick", 100), Hit(1.02, "tom_floor", 90),  # キックの 20 ms 後 → 同じ位置
            Hit(2.0, "tom_high", 80),  # ひとり
            Hit(3.0, "kick", 100), Hit(2.975, "tom_mid", 80),  # キックの 25 ms 手前 → 同じ位置
            Hit(4.0, "kick", 100), Hit(4.035, "tom_low", 80),  # 35 ms 離れている → 数えない
            Hit(5.0, "snare", 100), Hit(5.0, "tom_low", 80)]  # スネアと同時は、数えない
    assert hits_at_same_position(hits) == (2, 5)
    assert hits_at_same_position(hits[::-1]) == (2, 5)
    assert hits_at_same_position(iter(hits)) == (2, 5)  # 1 回しか読めない入力でも、同じ
    assert hits_at_same_position(hits, tolerance=0.04) == (3, 5)
    assert hits_at_same_position(hits, "tom", "snare") == (1, 5)
    assert hits_at_same_position(hits, "kick", "tom") == (2, 3)  # 向きを変えると、分母は、キックの打


def test_hits_at_same_position_edges():
    """打が無い種類、いちばん前と後ろの打、1 つのキックに 2 つのタム、2 つのキックの間のタム。"""
    from drumeval.metrics import hits_at_same_position

    assert hits_at_same_position([]) == (0, 0)
    assert hits_at_same_position([Hit(1.0, "kick", 100), Hit(1.0, "snare", 100)]) == (0, 0)  # タムが無い
    assert hits_at_same_position([Hit(1.0, "tom_low", 100), Hit(2.0, "tom_low", 100)]) == (0, 2)  # キックが無い
    # 最初のキックより前のタム、最後のキックより後ろのタム（どちらも 10 ms）と、遠いタム
    hits = [Hit(0.99, "tom_low", 90), Hit(1.0, "kick", 100), Hit(2.0, "kick", 100), Hit(2.01, "tom_low", 90), Hit(0.5, "tom_low", 90), Hit(2.5, "tom_low", 90)]
    assert hits_at_same_position(hits) == (2, 4)
    # 1 つのキックの両側のタムは、どちらも数える。1 つのタムは、近くにキックが 2 つあっても、1 回
    assert hits_at_same_position([Hit(0.99, "tom_low", 90), Hit(1.0, "kick", 100), Hit(1.01, "tom_high", 90)]) == (2, 2)
    assert hits_at_same_position([Hit(1.0, "kick", 100), Hit(1.01, "tom_low", 90), Hit(1.02, "kick", 100)]) == (1, 1)
    # 2 つのキックの間のタム: 前のキックに近い打、後ろのキックに近い打、どちらからも遠い打
    hits = [Hit(1.0, "kick", 100), Hit(1.2, "kick", 100), Hit(1.02, "tom_low", 90), Hit(1.18, "tom_low", 90), Hit(1.1, "tom_low", 90)]
    assert hits_at_same_position(hits) == (2, 3)


def test_open_hihat_outcomes_sorts_what_the_transcriber_put_there():
    """正解のオープンのハイハットの位置（50 ms 以内）に、採譜が出したもの: ハイハットだけ／両方／シンバルだけ／どちらも無い。"""
    from drumeval.metrics import open_hihat_outcomes

    ref = [Hit(1.0, "hihat_open", 90), Hit(2.0, "hihat_open", 90), Hit(3.0, "hihat_open", 90), Hit(4.0, "hihat_open", 90),
           Hit(5.0, "hihat_closed", 90),  # クローズは、数えない
           Hit(6.0, "hihat_open", 90), Hit(6.01, "crash", 100),  # 正解に、シンバルが同じ位置にある: 数えない（シンバルが出て、正しい）
           Hit(7.0, "hihat_open", 90), Hit(7.2, "ride", 100)]  # 正解のシンバルが、離れている: 数える
    est = [Hit(1.03, "hihat_closed", 80),  # ハイハットだけ（細かい種類は、問わない）
           Hit(2.0, "hihat", 80), Hit(1.96, "crash", 80),  # 両方
           Hit(3.04, "ride", 80),  # シンバルだけ
           Hit(4.06, "hihat", 80), Hit(4.0, "snare", 80),  # 60 ms 離れたハイハットと、スネア: どちらも無い
           Hit(5.0, "cymbal", 80), Hit(6.0, "cymbal", 80),
           Hit(7.0, "hihat_open", 80), Hit(7.2, "ride", 80)]  # 離れたシンバルは、その位置のものと数えない
    want = {"hits": 5, "hihat": 2, "both": 1, "cymbal": 1, "none": 1}
    assert open_hihat_outcomes(ref, est) == want
    assert open_hihat_outcomes(iter(ref), iter(est[::-1])) == want  # 1 回しか読めない入力でも、順が違っても、同じ
    assert sum(v for k, v in want.items() if k != "hits") == want["hits"]
    assert open_hihat_outcomes(ref, est, tolerance=0.07)["none"] == 0  # 幅を広げると、60 ms 離れたハイハットが入る
    assert open_hihat_outcomes(ref, []) == {"hits": 5, "hihat": 0, "both": 0, "cymbal": 0, "none": 5}


def test_open_hihat_outcomes_can_count_only_hits_played_in_a_row():
    """`after_open_sec`: 続けて叩かれるオープンのハイハット（1 つ前のハイハットの打もオープンで、その秒数以内）だけを数える。"""
    from drumeval.metrics import OPEN_HIHAT_RUN_SEC, open_hihat_outcomes

    ref = [Hit(1.0, "hihat_open", 90),  # 最初の打: 前が無い
           Hit(1.5, "hihat_open", 90), Hit(2.0, "hihat_open", 90),  # 続けて叩かれる打
           Hit(2.4, "kick", 100),  # ほかの種類の打は、間にあっても、関係ない
           Hit(2.5, "hihat_open", 90),  # 続けて叩かれる打
           Hit(3.0, "hihat_pedal", 60),  # ペダルで閉じる
           Hit(3.5, "hihat_open", 90),  # 前が、ペダル: 数えない
           Hit(4.5, "hihat_open", 90),  # 前のオープンから、ちょうど 1 秒: 数える
           Hit(6.0, "hihat_open", 90),  # 前のオープンから 1.5 秒: 数えない
           Hit(6.5, "hihat_open", 90), Hit(6.5, "crash", 100)]  # 続けて叩かれるが、正解に、シンバルが同じ位置にある: 数えない
    est = [Hit(1.5, "hihat", 80), Hit(2.0, "cymbal", 80), Hit(2.5, "hihat", 80), Hit(2.5, "ride", 80), Hit(3.5, "crash", 80), Hit(6.0, "crash", 80)]
    assert OPEN_HIHAT_RUN_SEC == 1.0
    assert open_hihat_outcomes(ref, est, after_open_sec=OPEN_HIHAT_RUN_SEC) == {"hits": 4, "hihat": 1, "both": 1, "cymbal": 1, "none": 1}
    assert open_hihat_outcomes(ref, est, after_open_sec=0.4)["hits"] == 0  # 幅を狭めると、続けて叩かれる打は、無い
    assert open_hihat_outcomes(ref, est)["hits"] == 7  # 選択肢を付けなければ、全部のオープンのハイハット（8 打から、正解のシンバルと同じ位置の 1 打を除く）
    # 細かい種類の無い「hihat」の打は、オープンとは数えない（前の打としても）
    coarse = [Hit(1.0, "hihat", 90), Hit(1.5, "hihat_open", 90), Hit(2.0, "hihat_open", 90)]
    assert open_hihat_outcomes(coarse, [], after_open_sec=1.0) == {"hits": 1, "hihat": 0, "both": 0, "cymbal": 0, "none": 1}


def test_same_type_hits_compares_the_hit_with_the_kit_sound_it_gets():
    """打と同じ細かい種類の音が当たる打: 打の種類も、音の種類も、その時刻の正解の打で決める。余分な打と、2 つの組が重なる打は、数えない。
    音の側が、余分な打の音なら、「違う」。"""
    from drumeval.metrics import same_type_hits

    ref = [Hit(1.0, "hihat_open", 90), Hit(2.0, "hihat_closed", 90), Hit(3.0, "hihat_pedal", 60), Hit(4.0, "hihat_open", 90),
           Hit(5.0, "hihat_closed", 80), Hit(5.01, "hihat_open", 80),  # 2 つの組が重なる
           Hit(2.0, "snare", 90), Hit(3.0, "snare_sidestick", 90), Hit(4.0, "tom_low", 90), Hit(7.0, "tom_low", 90)]
    hits = [Hit(1.02, "hihat", 80), Hit(2.0, "hihat", 80), Hit(3.0, "hihat", 80), Hit(4.0, "hihat", 80), Hit(5.0, "hihat", 80), Hit(6.0, "hihat", 80),
            Hit(2.0, "snare", 80), Hit(3.0, "snare", 80), Hit(4.0, "tom", 80), Hit(7.0, "tom", 80)]
    sources = [4.0,  # 開いた打に、開いた音
               1.0,  # 閉じた打に、開いた音
               2.02,  # ペダルの打に、閉じた音: 同じ組
               6.0,  # 開いた打に、余分な打の音: 違う
               1.0, 2.0,  # 組が重なる打と、余分な打: 数えない
               2.0, 2.0, 4.0, 4.0]
    assert same_type_hits(ref, hits, sources, "hihat") == {"開": (1, 2), "閉": (1, 2)}
    assert same_type_hits(iter(ref), iter(hits), iter(sources), "hihat") == {"開": (1, 2), "閉": (1, 2)}  # 1 回しか読めない入力でも、同じ
    assert same_type_hits(ref, hits, sources, "snare") == {"打面": (1, 1), "リム": (0, 1)}
    assert same_type_hits(ref, hits, sources, "tom") == {}  # 正解の組が 1 つだけ: どの音でも合うので、数えない
    assert same_type_hits(ref, hits, sources, "kick") == {}
    assert same_type_hits(ref, hits, [None] * len(hits), "hihat") == {}  # 音の無い打
    coarse = [Hit(h.time, "hihat", h.velocity) for h in ref if h.cls.startswith("hihat")]
    assert same_type_hits(coarse, hits, sources, "hihat") == {}  # 細かい種類の無い正解（疑似正解 ＝ 区分 A）
    with pytest.raises(ValueError, match="数が違う"):
        same_type_hits(ref, hits, sources[:-1], "hihat")


def test_crash_outcomes_separates_missed_and_confused_hits():
    """正解のクラッシュ系の位置に出たもの: シンバル／ハイハットだけ（取り違え）／どちらも無い（取りこぼし）。"""
    from drumeval import Hit
    from drumeval.metrics import crash_outcomes

    ref = [Hit(1.0, "crash", 100), Hit(2.0, "splash", 90), Hit(3.0, "china", 95), Hit(4.0, "crash", 100), Hit(5.0, "crash", 100),
           Hit(5.01, "hihat_pedal", 40), Hit(6.0, "crash", 100), Hit(6.0, "hihat_closed", 60), Hit(7.0, "ride", 70), Hit(8.0, "cymbal", 90)]
    est = [Hit(1.03, "cymbal", 80),                                # シンバルが出た
           Hit(2.0, "hihat", 80), Hit(1.98, "cymbal", 80),         # 両方が出た ＝ シンバルが出た打
           Hit(3.02, "hihat", 80),                                 # ハイハットだけ ＝ 取り違え
           Hit(4.0, "kick", 100), Hit(4.06, "cymbal", 80),         # 60 ms 離れたシンバルは、別の打 ＝ 取りこぼし
           Hit(5.0, "hihat", 50),                                  # 正解のハイハット（ペダル）もある ＝ ハイハットは正しい。シンバルは、取りこぼし
           Hit(6.01, "hihat", 60), Hit(6.01, "cymbal", 90)]        # 正解のハイハットがあっても、シンバルが出ていれば、シンバル
    want = {"hits": 6, "cymbal": 3, "hihat": 1, "none": 2}
    assert crash_outcomes(ref, est) == want  # ライドと、細かい種類の無いシンバルは、数えない
    assert crash_outcomes(iter(ref), iter(est[::-1])) == want  # 1 回しか読めない入力でも、順が違っても、同じ
    assert crash_outcomes(ref, est, tolerance=0.07)["cymbal"] == 4
    assert crash_outcomes(ref, []) == {"hits": 6, "cymbal": 0, "hihat": 0, "none": 6}
    zero = {"hits": 0, "cymbal": 0, "hihat": 0, "none": 0}
    assert crash_outcomes([], est) == zero and crash_outcomes([Hit(1.0, "cymbal", 90), Hit(2.0, "ride_bell", 90)], est) == zero  # 疑似正解・ライドだけ


def test_open_hihat_outcomes_needs_fine_labels():
    """細かい種類の無い正解（疑似正解 ＝ 粗い 5 種類だけ）と、オープンのハイハットの無い曲では、数える打が無い。"""
    from drumeval.metrics import open_hihat_outcomes

    zero = {"hits": 0, "hihat": 0, "both": 0, "cymbal": 0, "none": 0}
    assert open_hihat_outcomes([], [Hit(1.0, "cymbal", 80)]) == zero
    assert open_hihat_outcomes([Hit(1.0, "hihat", 90), Hit(2.0, "hihat_closed", 90), Hit(3.0, "hihat_pedal", 90)], [Hit(1.0, "cymbal", 80)]) == zero
    # 正解のオープンのハイハットが、全部、正解のシンバルと同じ位置: 数える打が無い
    assert open_hihat_outcomes([Hit(1.0, "hihat_open", 90), Hit(1.0, "crash", 90)], [Hit(1.0, "cymbal", 80)]) == zero


# ---------------------------------------------------------------------------
# 打の時刻の正しさ（MIDI にする打の時刻を、正解の時刻と比べる）
# ---------------------------------------------------------------------------

def test_time_errors_are_estimate_minus_truth_in_truth_time_order():
    """誤差は、推定の時刻 − 正解の時刻（正なら、遅い）。返る順は、正解の時刻の順（推定の打の並びには、よらない）。細かい種類は、粗い種類にまとめる。"""
    from drumeval.metrics import hit_time_errors

    times = 0.3 + 0.5 * np.arange(8)
    offsets = np.array([0.001, -0.012, 0.0, 0.004, -0.006, 0.011, -0.002, 0.007])
    ref = [Hit(float(t), "hihat_closed" if k % 2 else "hihat_open", 100) for k, t in enumerate(times)]
    order = [5, 0, 7, 2, 4, 1, 6, 3]
    est = [Hit(float(times[k] + offsets[k]), "hihat", 80) for k in order]
    errs = hit_time_errors(ref, est)
    assert set(errs) == {"hihat"} and np.allclose(errs["hihat"], offsets, atol=1e-12)
    # 入力は、1 回しか読めないもの（ジェネレーター）でもよい
    assert np.allclose(hit_time_errors((h for h in ref), (h for h in est))["hihat"], offsets, atol=1e-12)


def test_time_errors_keep_the_constant_shift_of_a_class():
    """その種類の打が、まとめて早い（か遅い）分は、引かない（見たいのは、それ）。種類ごとの一定のずれは、差の中央値。"""
    from drumeval.metrics import TIME_OFF_SEC, TIME_SHIFT_SEC, hit_time_errors

    times = 0.2 + 0.4 * np.arange(12)
    ref = [Hit(float(t), "kick", 100) for t in times] + [Hit(float(t + 0.2), "hihat_closed", 90) for t in times]
    est = [Hit(float(t + 0.001), "kick", 100) for t in times] + [Hit(float(t + 0.2 - 0.012), "hihat", 90) for t in times]
    errs = hit_time_errors(ref, est)
    assert abs(float(np.median(errs["kick"])) - 0.001) < 1e-9 and abs(float(np.median(errs["hihat"])) + 0.012) < 1e-9
    assert int(np.sum(np.abs(errs["kick"]) > TIME_OFF_SEC[0])) == 0
    assert int(np.sum(np.abs(errs["hihat"]) > TIME_OFF_SEC[0])) == 12 and int(np.sum(np.abs(errs["hihat"]) > TIME_OFF_SEC[1])) == 12
    assert abs(float(np.median(errs["hihat"]))) > TIME_SHIFT_SEC > abs(float(np.median(errs["kick"])))


def test_time_errors_compare_only_matched_hits_of_the_same_class():
    """比べるのは、同じ種類で、30 ms 以内の打を、1 対 1 で対応させたものだけ。余分な打、取りこぼした打、ほかの種類の打は、入らない。"""
    from drumeval.metrics import LEVEL_MATCH_SEC, hit_time_errors

    times = 0.5 + 0.5 * np.arange(8)
    ref = [Hit(float(t), "snare", 100) for t in times]
    est = [Hit(float(t + 0.002), "snare", 100) for t in times[:6]]  # 終わりの 2 打は、取りこぼし
    est += [Hit(float(times[6] + 0.040), "snare", 100)]  # 40 ms 離れた打は、同じ打とみなさない
    est += [Hit(float(times[7] + 0.001), "kick", 100)]  # ほかの種類の打は、対応させない
    est += [Hit(0.25, "snare", 100), Hit(0.26, "snare", 100)]  # 余分な打
    errs = hit_time_errors(ref, est)
    assert set(errs) == {"snare"} and errs["snare"].size == 6 and np.allclose(errs["snare"], 0.002, atol=1e-12)
    assert LEVEL_MATCH_SEC == 0.030
    wide = hit_time_errors(ref, est, tolerance=0.05)["snare"]
    assert wide.size == 7 and abs(wide[-1] - 0.040) < 1e-12
    # 1 つの正解の打に、推定の打が 2 つあっても、対応は 1 つ
    twice = hit_time_errors(ref, est + [Hit(float(times[0] + 0.010), "snare", 100)])["snare"]
    assert twice.size == 6


def test_time_errors_need_enough_hits():
    """対応の付いた打が 5 つに満たない種類は、返さない（中央値が、決まらない）。打の無い種類も。"""
    from drumeval.metrics import LEVEL_MIN_HITS, hit_time_errors

    ref = [Hit(0.5 * k, "tom", 100) for k in range(1, 6)]
    assert LEVEL_MIN_HITS == 5
    assert hit_time_errors(ref, ref)["tom"].size == 5 and not np.any(hit_time_errors(ref, ref)["tom"])
    assert hit_time_errors(ref[:4], ref[:4]) == {}
    assert hit_time_errors(ref[:4], ref[:4], min_hits=4)["tom"].size == 4
    assert hit_time_errors(ref, []) == {} and hit_time_errors([], ref) == {}
    assert hit_time_errors(ref, [Hit(h.time, "cymbal", 100) for h in ref]) == {}
