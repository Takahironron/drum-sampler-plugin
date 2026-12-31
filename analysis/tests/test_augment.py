"""学習用の増強（v7）: 圧縮・リミッター・残響・音量。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval.augment import (  # noqa: E402
    V7_PEAK_DBFS, V7SEP_PROB, augment_meta, augment_v7, augment_v7sep, compressor, limiter, reverb, separation_mimic, set_peak, soft_clip,
)
from drumeval.infer import level_db  # noqa: E402

SR = 22050


def _drums(seconds: float = 4.0) -> np.ndarray:
    """大きい打（低い音が 40 ms で消える）と、その間の小さい打（雑音が 15 ms で消える）。山と谷の差が大きい音。"""
    rng = np.random.default_rng(0)
    x = np.zeros(int(seconds * SR))
    for k in range(int(seconds * 2)):
        i, n = int((0.5 * k + 0.02) * SR), int(0.3 * SR)
        x[i: i + n] += 0.8 * np.exp(-np.arange(n) / (0.040 * SR)) * np.sin(2 * np.pi * 180 * np.arange(n) / SR)
        j, m = int((0.5 * k + 0.27) * SR), int(0.08 * SR)
        x[j: j + m] += 0.08 * rng.standard_normal(m) * np.exp(-np.arange(m) / (0.015 * SR))
    return x


def _crest(x: np.ndarray) -> float:
    return level_db(x, 220, "peak") - level_db(x, 220, "p95")


def test_limiter_keeps_the_ceiling_and_leaves_quiet_parts():
    rng = np.random.default_rng(0)
    for k in range(40):
        # 0.25 秒ごとに山のある雑音
        x = rng.standard_normal(2 * SR) * np.exp(-((np.arange(2 * SR) % (SR // 4)) / 600.0)) * 0.3
        reduce_db = float(rng.uniform(1.0, 14.0))
        y = limiter(x, SR, reduce_db, release_sec=float(rng.uniform(0.02, 0.1)))
        ceiling = np.max(np.abs(x)) * 10.0 ** (-reduce_db / 20.0)
        assert np.max(np.abs(y)) <= ceiling * (1.0 + 1e-9), k  # 天井を超えない
        assert np.all(np.abs(y) <= np.abs(x) + 1e-12)  # 元より大きくはしない
    # 山に届かない所は、そのまま。山と谷の差は縮む
    x = _drums()
    y = limiter(x, SR, 9.0)
    assert _crest(y) < _crest(x) - 3.0
    quiet = np.zeros(SR)
    quiet[: SR // 2] = 0.01 * np.sin(2 * np.pi * 440 * np.arange(SR // 2) / SR)
    loud_then_quiet = np.concatenate([x, np.zeros(SR), quiet])
    z = limiter(loud_then_quiet, SR, 9.0)
    assert np.array_equal(z[x.size + SR:], quiet)  # 山から 1 秒より後は、倍率が 1 に戻っている
    # 掛けない設定と、無音
    assert np.array_equal(limiter(x, SR, 0.0), x) and not np.any(limiter(np.zeros(100), SR, 6.0))


def test_limiter_releases_in_a_straight_line_in_db():
    x = np.full(SR, 0.2)
    x[5000] = 1.0  # 1 サンプルの山。天井は 12 dB 下（0.251）で、周りの 0.2 は天井に届かない
    y = limiter(x, SR, 12.0, release_sec=0.05, lookahead_sec=0.002)
    gain_db = 20.0 * np.log10(y / x)
    look = int(0.002 * SR)
    assert abs(gain_db[5000] + 12.0) < 1e-6 and abs(gain_db[5000 + look - look // 2 - 1] + 12.0) < 1e-6  # 山と、先読みの幅の中は、下がったまま
    assert gain_db[5000 - 3 * look] == 0.0  # 先読みより前は、そのまま
    # 山の後は、0.05 秒で 10 dB ＝ 1 サンプルに 10 / (0.05 × sr) dB の速さで戻る
    slope = 10.0 / (0.05 * SR)
    for n in (200, 600, 1000):
        assert abs(gain_db[5000 + look + n] - (-12.0 + slope * n)) < 0.05, n
    assert gain_db[5000 + look + int(12.0 / slope) + look] == 0.0  # 戻り切った後は、そのまま


def test_compressor_brings_levels_closer():
    t = np.arange(SR) / SR
    tone = np.sin(2 * np.pi * 300 * t)
    x = np.concatenate([0.5 * tone, 0.05 * tone])  # 20 dB 違う 2 つの音
    y = compressor(x, SR, threshold_below_p95_db=40.0, ratio=4.0, tau_sec=0.005)  # しきい値は、どちらの音よりも下

    def rms_db(seg):
        return 10.0 * np.log10(np.mean(seg**2))

    before = rms_db(x[SR // 2: SR]) - rms_db(x[SR + SR // 2:])
    after = rms_db(y[SR // 2: SR]) - rms_db(y[SR + SR // 2:])
    assert abs(before - 20.0) < 0.01 and abs(after - 5.0) < 0.3  # 差が 1/4 になる
    assert np.array_equal(compressor(x, SR, 10.0, ratio=1.0), x)  # 比が 1 なら、そのまま
    # 音の大きさに依らない（しきい値は、その音の p95 からの相対）
    assert np.allclose(compressor(0.1 * x, SR, 10.0, 4.0), 0.1 * compressor(x, SR, 10.0, 4.0), rtol=1e-9, atol=1e-12)


def test_soft_clip_reverb_and_set_peak():
    x = _drums(2.0)
    y = soft_clip(x, 2.0)
    assert abs(np.max(np.abs(y)) - np.max(np.abs(x))) < 1e-12 and _crest(y) < _crest(x)  # 最大値は同じで、山が潰れる
    assert np.array_equal(soft_clip(x, 0.0), x)
    r = reverb(x, SR, 0.8, 0.3, np.random.default_rng(1))
    assert r.size == x.size and not np.allclose(r, x)
    gap = slice(int(0.40 * SR), int(0.50 * SR))  # 小さい打も消えた後の、打と打の間
    assert np.mean(r[gap] ** 2) > 2.0 * np.mean(x[gap] ** 2)  # 響きが、間を埋める
    for dbfs in (-30.0, 0.0, 6.0):
        assert abs(level_db(set_peak(x, dbfs), 220, "peak") - dbfs) < 1e-6
    assert not np.any(set_peak(np.zeros(100), 0.0))  # 無音は、そのまま


def test_augment_v7_covers_levels_and_compression(tmp_path):
    import soundfile as sf

    x = _drums().astype(np.float32)
    bleed = tmp_path / "bleed.wav"
    sf.write(bleed, (0.2 * np.sin(2 * np.pi * 110 * np.arange(SR * 6) / SR)).astype(np.float32), SR)
    peaks, crests = [], []
    for seed in range(300):
        y = augment_v7(x, SR, np.random.default_rng(seed), [bleed] if seed % 2 else None)
        assert y.dtype == np.float32 and y.shape == x.shape and np.all(np.isfinite(y))
        peaks.append(level_db(y.astype(np.float64), 220, "peak"))
        crests.append(_crest(y.astype(np.float64)))
    lo, hi = V7_PEAK_DBFS
    assert min(peaks) >= lo - 1e-3 and max(peaks) <= hi + 1e-3
    assert min(peaks) < lo + 3.0 and max(peaks) > hi - 3.0  # 範囲の端まで出る
    assert max(peaks) > 0.5  # 最大値を 1（0 dBFS）に切り詰めない（v6 までは、切り詰めていた）
    base = _crest(x.astype(np.float64))
    assert min(crests) < base - 5.0 and np.percentile(crests, 75) > base - 2.0  # 強く圧縮した音も、ほぼ元のままの音もある
    # 同じ乱数の種なら、同じ音
    a = augment_v7(x, SR, np.random.default_rng(7), [bleed])
    b = augment_v7(x, SR, np.random.default_rng(7), [bleed])
    assert np.array_equal(a, b)
    # 無音でも落ちない
    assert not np.any(augment_v7(np.zeros(SR, dtype=np.float32), SR, np.random.default_rng(0)))
    meta = augment_meta()
    assert meta["augment_peak_dbfs"] == [lo, hi] and 0.0 < meta["augment_dynamics_prob"] <= 1.0


def test_separation_mimic_keeps_the_time_and_is_optional(tmp_path):
    """分離の道具のまね（試し。`--augment v7sep` のときだけ）: 打の位置は動かない（正解の時刻が、そのまま使える）。ドラムは削られ、伴奏が漏れる。
    v7 の増強は、変わらない ＝ まねを通さない区間は、`augment_v7` そのもの。"""
    import soundfile as sf

    rng = np.random.default_rng(1)
    t = np.arange(SR * 6) / SR
    band = tmp_path / "band.wav"
    sf.write(band, (0.1 * rng.standard_normal(t.size) * (1.0 + 0.5 * np.sin(2 * np.pi * 0.7 * t))).astype(np.float32), SR)
    x = _drums(4.0)
    x[3 * SR:] = 0.0  # 終わりの 1 秒は、ドラムが無い
    gains = []
    for seed in range(12):
        y = separation_mimic(x, SR, np.random.default_rng(seed), [band])
        assert y.shape == x.shape and np.all(np.isfinite(y))
        lags = range(-60, 61)
        best = max(lags, key=lambda k: float(y[max(0, k): y.size + min(0, k)] @ x[max(0, -k): x.size - max(0, k)]))
        assert abs(best) <= 2, (seed, best)  # 0.1 ms より動かない
        gains.append(float(y @ x / (x @ x)))
        assert np.any(np.abs(y[int(3.5 * SR):]) > 0.0)  # ドラムの無い所にも、伴奏が、少し漏れる
    assert min(gains) < 0.8 and max(gains) <= 1.05, gains  # 重なる所のドラムは、削られる
    # 音が無いとき、読めない伴奏しか無いときは、そのまま
    assert not np.any(separation_mimic(np.zeros(SR), SR, np.random.default_rng(0), [band]))
    broken = tmp_path / "broken.wav"
    broken.write_bytes(b"not a wav")
    assert np.array_equal(separation_mimic(x, SR, np.random.default_rng(0), [broken]), x)

    # 増強の全体: 半分ほどの区間だけが、まねを通る。残りは、`augment_v7` と、乱数まで同じ
    f = x.astype(np.float32)
    same = 0
    for seed in range(40):
        y = augment_v7sep(f, SR, np.random.default_rng(seed), [band])
        assert y.dtype == np.float32 and y.shape == f.shape and np.all(np.isfinite(y))
        after_first_draw = np.random.default_rng(seed)
        after_first_draw.random()  # まねを通すかを決める 1 つ目の乱数
        same += bool(np.array_equal(y, augment_v7(f, SR, after_first_draw, [band])))
    assert 10 <= same <= 30
    assert np.array_equal(augment_v7sep(f, SR, np.random.default_rng(3)), augment_v7(f, SR, np.random.default_rng(3)))  # 伴奏が無ければ、v7
    assert augment_meta() == augment_meta("v7") and "augment_separation_prob" not in augment_meta()
    assert augment_meta("v7sep") == {**augment_meta(), "augment_separation_prob": V7SEP_PROB}
