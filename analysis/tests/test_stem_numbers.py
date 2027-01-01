"""ステムの数だけを書き出す道具（stem_numbers.py）のテスト。"""

import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import stem_numbers as sn  # noqa: E402
from drumeval import save_hits_csv  # noqa: E402
from drumeval.infer import load_meta, transcribe_onnx  # noqa: E402
from drumeval.synth import render  # noqa: E402
from tests.test_extract import _sparse_pattern  # noqa: E402

MODEL = Path(__file__).resolve().parents[1] / "models" / "crnn_synth_v0.onnx"
SR = 22050


def _write(path: Path, x: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.asarray(x, dtype=np.float32), SR, subtype="FLOAT")


def test_levels_follow_the_sound():
    """0.5 秒に始まって、すぐ減る高い音と、鳴り続ける低い音: 帯域と、打からの時間を、取り違えない。"""
    t = np.arange(int(2.0 * SR)) / SR
    burst = np.where(t >= 0.5, 0.5 * np.exp(-np.maximum(t - 0.5, 0.0) * 30.0) * np.sin(2 * np.pi * 6000.0 * t), 0.0)
    low = 0.1 * np.sin(2 * np.pi * 100.0 * t)
    lv = sn.levels_at(sn.band_power(burst + low), [0.5])[0]  # [帯域, 時刻]
    b6k = next(i for i in range(6) if sn.BANDS_HZ[i] <= 6000 < sn.BANDS_HZ[i + 1])
    before, head, at100, at200, *_ = lv[b6k]
    assert before < -60 and -14 < head < -5  # 振幅 0.5 ＝ −6 dB（コマの中で減る分だけ小さい）
    assert at100 == pytest.approx(head - 26, abs=6) and at200 == pytest.approx(at100 - 26, abs=4)  # 1 秒に 260 dB の減り方
    np.testing.assert_allclose(lv[0], -20.0, atol=1.5)  # 低い音は、いつも −20 dB
    assert np.all(sn.levels_at(sn.band_power(low), [10.0]) == -90)  # 音の外


def test_holes_show_a_masked_spectrum():
    """白い雑音から、10 本 × 8 コマ（およそ 200 Hz × 90 ms）の成分を、でたらめに 1 割消すと、下の 1% と 5% が、大きく下がり、真ん中は、ほとんど同じ。"""
    rng = np.random.default_rng(0)
    x = 0.1 * rng.standard_normal(SR * 4)
    n, h = 1024, 256
    w = np.sqrt(np.hanning(n + 1)[:-1])
    spec = np.stack([np.fft.rfft(w * x[i : i + n]) for i in range(0, x.size - n, h)])
    keep = np.kron(rng.random((spec.shape[0] // 8 + 1, spec.shape[1] // 10 + 1)) >= 0.1, np.ones((8, 10)))[: spec.shape[0], : spec.shape[1]]
    y = np.zeros(x.size)
    for i, s in enumerate(spec * keep):
        y[i * h : i * h + n] += 0.5 * w * np.fft.irfft(s)
    a, b = sn.hole_table(x)[4], sn.hole_table(y)[4]
    assert -11.0 < a[1] < -7.0 and b[1] < a[1] - 6.0 and b[2] < a[2] - 3.0 and abs(b[4] - a[4]) < 1.0


def test_levels_text_and_merge():
    v = np.arange(-90, 1)[:90].reshape(5, 3, 6)
    assert np.array_equal(sn.decode_levels(sn.encode_levels(v), (3, 6)), v)
    assert len(sn.LEVEL_CHARS) == 91 and not set(sn.LEVEL_CHARS) & set('"\\')
    assert sn.merge_times([1.0, 0.0, 0.02, 0.05, 1.029]) == [0.0, 0.05, 1.0]


def test_numbers_of_a_folder(tmp_path):
    pytest.importorskip("onnxruntime")
    hits = _sparse_pattern(4)
    x = render(hits, sr=SR)
    x = 0.5 * x / np.max(np.abs(x))
    d = tmp_path / "stems" / "s01"
    _write(d / "drums.wav", x)
    _write(d / "kick.wav", 0.5 * x)
    (d / "start.txt").write_text("0.5", encoding="utf-8")
    save_hits_csv(hits, d / "hits.csv")
    _write(tmp_path / "stems" / "s02" / "drums.wav", x[: 2 * SR])  # 正解の無い曲も、書き出せる
    out = tmp_path / "out" / "numbers.json"
    assert sn.main([str(tmp_path / "stems"), "--model", str(MODEL), "--out", str(out)]) == 0
    got = sn.load_numbers(out)
    song = got["songs"]["s01"]
    assert set(got["songs"]) == {"s01", "s02"} and got["songs"]["s02"]["ref"] == {} and got["songs"]["s02"]["window"] is None
    assert got["models"][0]["name"] == MODEL.stem and set(song["peaks"][MODEL.stem]) == {"gain:0", "floor:-50"}
    # しきい値を超える山だけを残すと、採譜（プラグインと同じ経路）の打と同じ
    _, classes, thr = load_meta(MODEL)
    thr_of = (lambda c: thr.get(c, 0.5)) if isinstance(thr, dict) else (lambda c: thr)
    for t in (thr, 0.85):
        want = [(h.cls, round(h.time, 6)) for h in transcribe_onnx(x, SR, MODEL, threshold=t)]
        lim = thr_of if t is thr else (lambda c: 0.85)
        have = [(c, round(tm, 6)) for c in classes for tm, p in song["peaks"][MODEL.stem]["gain:0"][c] if p > lim(c)]
        assert sorted(want) == sorted(have) and want
    n = len(song["positions"])
    assert song["levels"].shape == (n, 6, 6) and song["part_levels"]["kick"].shape == (n, 6)
    assert np.array(song["mel_db"]).shape == (64, 7) and np.array(song["hole_db"]).shape == (6, 5) and song["peak_db"] == pytest.approx(-6.02, abs=0.05)
    # 正解の時刻は、ファイルの頭から（区間の頭からではない）
    assert song["window"][0] == 0.5 and min(t for v in song["ref"].values() for t, _ in v) >= 0.5
    assert {round(t, 3) for v in song["ref"].values() for t, _ in v} <= {round(h.time, 3) for h in hits}
    # パート別のステムは、ドラムのステムと同じ基準の dB（半分の大きさ ＝ 6 dB 小さい）
    head = 10 * np.log10(np.sum(10 ** (song["levels"][:, :, 1] / 10), axis=1))
    np.testing.assert_allclose(song["part_levels"]["kick"][:, 1], head - 6.0, atol=1.6)


def test_errors(tmp_path):
    stems = tmp_path / "stems"
    stems.mkdir()
    out = str(tmp_path / "x.json")
    assert sn.main([str(stems), "--model", str(tmp_path / "none.onnx"), "--out", out]) == 1
    assert sn.main([str(stems), "--model", str(MODEL), "--out", out]) == 1  # 曲が無い
    assert sn.main([str(stems), "--model", str(MODEL), "--conditions", "gain", "--out", out]) == 2
    assert not Path(out).exists()
