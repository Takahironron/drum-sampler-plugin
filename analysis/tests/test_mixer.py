"""ミキサーの参照実装（drumeval/mixer.py）の式を確かめる。C++（plugin/Source/Mixer.cpp）との比較は engine_parity.py と CI。"""

import json
import math
import sys
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
from scipy.signal import freqz

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import make_demo_kit  # noqa: E402
from drumeval import Hit  # noqa: E402
from drumeval import mixer  # noqa: E402
from drumeval.extract import load_kit, render_midi  # noqa: E402
from drumeval.labels import COARSE_CLASSES  # noqa: E402
from drumeval.mixer import StripSettings  # noqa: E402

SR = 44100


def gain_db_at(section, hz: float, sr: float = SR) -> float:
    b, a = section
    _, h = freqz(b, a, worN=[hz], fs=sr)
    return float(20 * np.log10(abs(h[0])))


def test_default_settings_pass_the_sound_through():
    x = np.random.default_rng(0).standard_normal(2000)
    assert np.array_equal(mixer.process_strip(x, SR, StripSettings()), x)
    assert mixer.pan_gains(0.0) == (1.0, 1.0)  # 中央では、左右ともちょうど 1 倍
    out = mixer.mix_parts({"kick": x}, SR)
    assert out.shape == (2000, 2) and np.array_equal(out[:, 0], x) and np.array_equal(out[:, 1], x)
    for cls in COARSE_CLASSES:  # 種類ごとの既定値でも同じ（違うのは EQ の周波数だけで、EQ は切）
        assert np.array_equal(mixer.process_strip(x, SR, mixer.defaults_for(cls)), x)


def test_eq_bands_at_zero_db_do_nothing():
    x = np.random.default_rng(1).standard_normal(4000)
    y = mixer.apply_eq(x, SR, StripSettings(eq_on=True, low_freq=80.0, mid_freq=2000.0, mid_q=3.0, high_freq=9000.0))
    assert np.max(np.abs(y - x)) < 1e-12
    assert len(mixer.eq_sections(StripSettings(), SR)) == 3  # ローカットは 20 Hz 以下なら通さない
    assert len(mixer.eq_sections(StripSettings(low_cut_hz=20.0), SR)) == 3
    assert len(mixer.eq_sections(StripSettings(low_cut_hz=20.5), SR)) == 4


def test_eq_frequency_response():
    low = mixer.low_shelf_coefficients(100.0, 6.0, SR)
    assert gain_db_at(low, 5.0) == pytest.approx(6.0, abs=0.05)
    assert gain_db_at(low, 100.0) == pytest.approx(3.0, abs=0.05)  # シェルフの周波数で、増減の半分
    assert gain_db_at(low, 10000.0) == pytest.approx(0.0, abs=0.05)

    high = mixer.high_shelf_coefficients(5000.0, -9.0, SR)
    assert gain_db_at(high, 22000.0) == pytest.approx(-9.0, abs=0.05)
    assert gain_db_at(high, 5000.0) == pytest.approx(-4.5, abs=0.05)
    assert gain_db_at(high, 50.0) == pytest.approx(0.0, abs=0.05)

    peak = mixer.peak_coefficients(1000.0, 8.0, 2.0, SR)
    assert gain_db_at(peak, 1000.0) == pytest.approx(8.0, abs=1e-6)
    assert gain_db_at(peak, 50.0) == pytest.approx(0.0, abs=0.05)
    assert gain_db_at(peak, 20000.0) == pytest.approx(0.0, abs=0.05)
    wide, narrow = mixer.peak_coefficients(1000.0, 8.0, 0.5, SR), mixer.peak_coefficients(1000.0, 8.0, 4.0, SR)
    assert gain_db_at(wide, 2000.0) > gain_db_at(peak, 2000.0) > gain_db_at(narrow, 2000.0)  # Q が大きいほど狭い

    cut = mixer.low_cut_coefficients(100.0, SR)
    assert gain_db_at(cut, 100.0) == pytest.approx(-3.01, abs=0.02)
    assert gain_db_at(cut, 50.0) == pytest.approx(-12.3, abs=0.1)  # 12 dB/oct
    assert gain_db_at(cut, 25.0) == pytest.approx(-24.1, abs=0.1)
    assert gain_db_at(cut, 2000.0) == pytest.approx(0.0, abs=0.01)

    # 周波数は、サンプリング周波数の半分の少し手前で止まる（22.05 kHz のキットに 16 kHz を指定しても壊れない）
    assert mixer.high_shelf_coefficients(16000.0, 6.0, 22050) == mixer.high_shelf_coefficients(0.45 * 22050, 6.0, 22050)
    assert mixer.low_cut_coefficients(1.0, SR) == mixer.low_cut_coefficients(10.0, SR)
    assert mixer.peak_coefficients(1000.0, 6.0, 0.0, SR) == mixer.peak_coefficients(1000.0, 6.0, 0.05, SR)  # Q の下限


def test_eq_filters_the_sound():
    t = np.arange(SR) / SR
    low_tone, high_tone = np.sin(2 * np.pi * 50 * t), np.sin(2 * np.pi * 8000 * t)
    s = StripSettings(eq_on=True, low_cut_hz=200.0, high_gain_db=6.0, high_freq=4000.0)
    rms = lambda v: float(np.sqrt(np.mean(v[SR // 2 :] ** 2)))  # noqa: E731
    assert 20 * math.log10(rms(mixer.process_strip(low_tone, SR, s)) / rms(low_tone)) == pytest.approx(-24.1, abs=0.3)
    assert 20 * math.log10(rms(mixer.process_strip(high_tone, SR, s)) / rms(high_tone)) == pytest.approx(6.0, abs=0.3)
    assert np.array_equal(mixer.process_strip(low_tone, SR, replace(s, eq_on=False)), low_tone)  # 切なら通さない


def test_compressor_static_curve():
    threshold, ratio = -18.0, 4.0
    slope = 0.75
    g = lambda level: float(mixer.gain_reduction_db(level, threshold, ratio))  # noqa: E731
    assert g(-60.0) == 0.0
    assert g(threshold - 3.0) == 0.0  # 折れ目の始まり（幅 6 dB）
    assert g(threshold) == pytest.approx(slope * 3.0**2 / 12.0)
    assert g(threshold + 3.0) == pytest.approx(slope * 3.0)  # 折れ目の終わりで、直線につながる
    assert g(-6.0) == pytest.approx(slope * 12.0)
    assert g(0.0) == pytest.approx(slope * 18.0)
    levels = np.linspace(-40.0, 0.0, 4001)
    curve = mixer.gain_reduction_db(levels, threshold, ratio)
    assert np.all(np.diff(curve) >= 0) and np.max(np.diff(curve)) < slope * 0.011  # つながっていて、傾きは比で決まる値を超えない
    assert float(mixer.gain_reduction_db(0.0, threshold, 1.0)) == 0.0  # 比 1 は下げない
    assert float(mixer.gain_reduction_db(0.0, threshold, 0.5)) == 0.0  # 1 より小さい比は 1 として扱う
    assert float(mixer.gain_reduction_db(0.0, threshold, 1e9)) == pytest.approx(18.0, rel=1e-6)  # 大きい比は、しきい値で止める


def test_compressor_attack_release_and_makeup():
    s = StripSettings(comp_on=True, threshold_db=-18.0, ratio=4.0, attack_ms=10.0, release_ms=100.0)
    loud, quiet = 0.5, 0.001
    target = 0.75 * (20 * math.log10(loud) + 18.0)  # 8.98 dB
    x = np.concatenate([np.full(SR, loud), np.full(SR, quiet)])
    y = mixer.compress(x, SR, s)
    reduction = -20 * np.log10(y / x)
    assert reduction[0] == pytest.approx(target * (1 - math.exp(-1 / 441)), rel=1e-9)  # 最初のサンプルから下げ始める
    assert reduction[441 - 1] == pytest.approx(target * (1 - math.exp(-1)), rel=1e-6)  # アタックの時間で、目標の 63%
    assert reduction[SR - 1] == pytest.approx(target, rel=1e-6)
    assert reduction[SR + 4410 - 1] == pytest.approx(target * math.exp(-1), rel=1e-6)  # リリースの時間で、37% まで戻る
    assert reduction[-1] == pytest.approx(0.0, abs=1e-3)

    soft = 0.01 * np.sin(2 * np.pi * 200 * np.arange(SR // 10) / SR)  # しきい値より下（−40 dB）は変えない
    assert np.max(np.abs(mixer.compress(soft, SR, s) - soft)) < 1e-15
    assert np.allclose(mixer.compress(soft, SR, replace(s, makeup_db=6.0)), soft * 10 ** (6 / 20), rtol=1e-12, atol=0)
    assert np.array_equal(mixer.process_strip(x, SR, replace(s, comp_on=False)), x)
    zeros = np.zeros(100)
    assert np.array_equal(mixer.compress(zeros, SR, s), zeros)  # 無音でも壊れない（大きさの下限）
    assert mixer.compress(np.full(10, loud), SR, replace(s, attack_ms=0.0))[0] > 0  # 0 ms は、下限（0.01 ms）として扱う


def test_strip_order_is_eq_then_compressor_then_gain():
    x = 0.8 * np.sin(2 * np.pi * 60 * np.arange(SR // 2) / SR)
    s = StripSettings(gain_db=-3.0, eq_on=True, low_gain_db=9.0, low_freq=100.0, comp_on=True, threshold_db=-20.0, ratio=8.0)
    want = mixer.compress(mixer.apply_eq(x, SR, s), SR, s) * 10 ** (-3 / 20)
    assert np.array_equal(mixer.process_strip(x, SR, s), want)
    other = mixer.apply_eq(mixer.compress(x, SR, s), SR, s) * 10 ** (-3 / 20)
    assert np.max(np.abs(want - other)) > 0.05  # 順を入れ替えると、違う音になる


def test_pan_keeps_the_power():
    left, right = mixer.pan_gains(-1.0)
    assert left == pytest.approx(math.sqrt(2)) and abs(right) < 1e-15
    left, right = mixer.pan_gains(1.0)
    assert abs(left) < 1e-15 and right == pytest.approx(math.sqrt(2))
    assert mixer.pan_gains(-5.0) == mixer.pan_gains(-1.0) and mixer.pan_gains(5.0) == mixer.pan_gains(1.0)
    pans = np.linspace(-1, 1, 41)
    gains = np.array([mixer.pan_gains(float(p)) for p in pans])
    assert np.allclose(np.sum(gains**2, axis=1), 2.0)  # 左右の強さの和は一定
    assert np.all(np.diff(gains[:, 0]) < 0) and np.all(np.diff(gains[:, 1]) > 0)
    x = np.random.default_rng(2).standard_normal(100)
    out = mixer.mix_parts({"snare": x}, SR, {"snare": StripSettings(pan=-1.0, gain_db=-6.0)})
    assert np.allclose(out[:, 0], x * math.sqrt(2) * 10 ** (-6 / 20)) and np.max(np.abs(out[:, 1])) < 1e-14


def test_mute_and_solo():
    mix = mixer.default_mix()
    assert mixer.audible_classes(mix) == set(COARSE_CLASSES)
    assert mixer.audible_classes({}) == set(COARSE_CLASSES)  # 書いていない種類は既定値
    mix["kick"].mute = True
    assert mixer.audible_classes(mix) == set(COARSE_CLASSES) - {"kick"}
    mix["snare"].solo = True
    assert mixer.audible_classes(mix) == {"snare"}
    mix["hihat"].solo = True
    assert mixer.audible_classes(mix) == {"snare", "hihat"}
    mix["snare"].mute = True  # ミュートはソロより強い
    assert mixer.audible_classes(mix) == {"hihat"}
    mix["hihat"].mute = True  # ソロの種類が全部ミュートなら、何も鳴らない
    assert mixer.audible_classes(mix) == set()

    x = np.ones(10)
    parts = {"kick": x, "snare": 2 * x, "tom": 4 * x}
    assert np.array_equal(mixer.mix_parts(parts, SR)[:, 0], 7 * x)
    assert np.array_equal(mixer.mix_parts(parts, SR, {"snare": StripSettings(mute=True)})[:, 0], 5 * x)
    assert np.array_equal(mixer.mix_parts(parts, SR, {"tom": StripSettings(solo=True)})[:, 1], 4 * x)
    # キットに無い種類がソロでも、ソロとして数える（プラグインは、いつも 5 つのチャンネルを持つ）
    assert np.array_equal(mixer.mix_parts(parts, SR, {"cymbal": StripSettings(solo=True)})[:, 0], 0 * x)


@pytest.fixture(scope="module")
def demo_kit(tmp_path_factory):
    kit_dir = tmp_path_factory.mktemp("mixer_kit")
    assert make_demo_kit.main([str(kit_dir), "--sr", "22050"]) == 0
    return load_kit(kit_dir)


def demo_hits(kit, seconds: float = 3.0, seed: int = 3) -> list[Hit]:
    rng = np.random.default_rng(seed)
    hits = [Hit(0.0, cls, 127) for cls in kit.parts]  # 先頭の打（音の頭が、時刻 0 より前に出る）
    for cls in kit.parts:
        hits += [Hit(float(t), cls, int(rng.integers(1, 128))) for t in rng.uniform(0.0, seconds, 12)]
    return hits


def test_render_mix_with_defaults_equals_render_midi(demo_kit):
    hits = demo_hits(demo_kit)
    for duration in (None, 4.0):
        mono = render_midi(hits, demo_kit, duration=duration)
        stereo = mixer.render_mix(hits, demo_kit, duration=duration)
        assert stereo.shape == (mono.size, 2)
        assert np.max(np.abs(mono)) > 0.1
        assert np.max(np.abs(stereo[:, 0] - mono)) < 1e-12 and np.max(np.abs(stereo[:, 1] - mono)) < 1e-12
    assert np.array_equal(mixer.render_mix(hits, demo_kit, {}), mixer.render_mix(hits, demo_kit, mixer.default_mix()))


def test_render_mix_applies_each_strip_to_its_own_part(demo_kit):
    hits = demo_hits(demo_kit)
    duration = 4.0
    parts = {cls: render_midi([h for h in hits if h.cls == cls], demo_kit, duration=duration) for cls in demo_kit.parts}
    mix = mixer.default_mix()
    mix["kick"] = replace(mix["kick"], gain_db=-6.0, pan=-1.0)
    mix["hihat"] = replace(mix["hihat"], mute=True)
    stereo = mixer.render_mix(hits, demo_kit, mix, duration=duration)
    rest = sum(parts[c] for c in demo_kit.parts if c not in ("kick", "hihat"))
    assert np.max(np.abs(stereo[:, 0] - (rest + parts["kick"] * math.sqrt(2) * 10 ** (-6 / 20)))) < 1e-12
    assert np.max(np.abs(stereo[:, 1] - rest)) < 1e-12

    # EQ とコンプは、その種類の音だけに掛かる（ほかの種類の音は変わらない）
    mix = mixer.default_mix()
    mix["snare"] = replace(mix["snare"], eq_on=True, low_cut_hz=150.0, mid_gain_db=6.0, comp_on=True, threshold_db=-24.0)
    stereo = mixer.render_mix(hits, demo_kit, mix, duration=duration)
    others = sum(parts[c] for c in demo_kit.parts if c != "snare")
    snare = stereo[:, 0] - others
    assert np.max(np.abs(snare - parts["snare"])) > 0.01
    quiet = np.abs(parts["snare"]) < 1e-9  # スネアが鳴っていない所
    assert quiet.sum() > 100 and np.max(np.abs(snare[quiet])) < 0.05


def test_mix_json_round_trip(tmp_path):
    mix = mixer.default_mix()
    mix["kick"] = replace(mix["kick"], gain_db=-3.0, eq_on=True, low_gain_db=4.5, mute=True)
    mix["cymbal"] = replace(mix["cymbal"], pan=0.4, comp_on=True, ratio=8.0, solo=True)
    mixer.save_mix(tmp_path / "mix.json", mix)
    assert mixer.load_mix(tmp_path / "mix.json") == mix
    data = json.loads((tmp_path / "mix.json").read_text(encoding="utf-8"))
    assert list(data) == list(COARSE_CLASSES)
    assert set(data["kick"]) == {f.name for f in fields(StripSettings)}

    mixer.save_mix(tmp_path / "sparse.json", mix, sparse=True)  # 既定値と違う項目だけ
    sparse = json.loads((tmp_path / "sparse.json").read_text(encoding="utf-8"))
    assert sparse == {"kick": {"gain_db": -3.0, "eq_on": True, "low_gain_db": 4.5, "mute": True}, "snare": {}, "hihat": {}, "tom": {},
                      "cymbal": {"pan": 0.4, "comp_on": True, "ratio": 8.0, "solo": True}}
    assert mixer.load_mix(tmp_path / "sparse.json") == mix


def test_mix_json_defaults_and_errors():
    mix = mixer.mix_from_dict({"snare": {"gain_db": 2, "unknown": 1}, "cowbell": {"gain_db": -99}})
    assert mix["snare"].gain_db == 2.0 and isinstance(mix["snare"].gain_db, float)
    assert set(mix) == set(COARSE_CLASSES)  # 無い種類は既定値、知らない種類と項目は読み飛ばす
    assert mix["kick"] == mixer.defaults_for("kick")
    assert (mix["kick"].low_freq, mix["kick"].mid_freq, mix["kick"].high_freq) == (60.0, 400.0, 4000.0)  # EQ の周波数の既定値は種類ごと
    assert (mix["hihat"].low_freq, mix["hihat"].mid_freq, mix["hihat"].high_freq) == (300.0, 3000.0, 10000.0)
    assert mixer.defaults_for("other") == StripSettings()
    for bad in ([], {"kick": 3}, {"kick": {"gain_db": "loud"}}, {"kick": {"mute": 1}}, {"kick": {"pan": True}}, {"kick": {"ratio": float("nan")}},
                {"kick": {"gain_db": None}}):
        with pytest.raises(ValueError):
            mixer.mix_from_dict(bad)
