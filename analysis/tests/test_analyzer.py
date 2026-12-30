"""解析の参照実装（ステム 1 本 → キットと MIDI）を、合成のステムで確かめる。"""

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import Hit, load_hits, multi_resolution_stft_distance, save_hits_csv  # noqa: E402
from drumeval.analyzer import analyze, preview, save_analysis  # noqa: E402
from drumeval.extract import level_for_velocity, load_kit, render_midi  # noqa: E402
from drumeval.labels import to_coarse  # noqa: E402
from drumeval.synth import render  # noqa: E402
from tests.test_extract import _sparse_pattern  # noqa: E402

SR = 22050
SCRIPT = Path(__file__).resolve().parents[1] / "analyze_stem.py"


def _stem(tail_sec: float = 1.2) -> tuple[np.ndarray, list[Hit]]:
    truth = _sparse_pattern(8)
    x = render(truth, sr=SR, duration=max(h.time for h in truth) + tail_sec)
    return x, truth


def test_analyze_gives_a_kit_and_hits_that_play_back_like_the_stem():
    """打点（時刻と種類だけ）を渡すと、キットと、強さの付いた打点が返る。それを MIDI として鳴らすと元に近い。"""
    x, truth = _stem()
    a = analyze(x, SR, hits=[Hit(h.time, h.cls, None) for h in truth])  # 細かい種類（hihat_closed）は粗い種類に直る
    assert set(a.kit.parts) == {"kick", "snare", "hihat"}
    assert len(a.hits) == len(truth) and a.n_dropped == 0
    assert all(h.cls in a.kit.parts and 1 <= h.velocity <= 127 for h in a.hits)
    assert multi_resolution_stft_distance(x, preview(a))["total"] < 0.4
    for c in a.kit.parts:
        true_v = np.array([h.velocity for h in truth if to_coarse(h.cls) == c], dtype=float)
        est = [h for h in a.hits if h.cls == c]
        assert max(h.velocity for h in est) == 127  # 最も大きい打が 127
        # 強さから戻した音量は、元の打の音量（合成では 強さ／127 に比例）と 0.5 dB 以内で合う
        est_db = np.array([level_for_velocity(h.velocity, a.kit.level_range[c]) for h in est])
        true_db = 20 * np.log10(true_v / true_v.max())
        assert np.max(np.abs((est_db - est_db.max()) - true_db)) < 0.5
    assert set(a.timings) == {"採譜", "パート分け", "切り出しとキット"}


def test_analyze_drops_hits_where_the_part_has_no_sound():
    """採譜の誤検出のうち、そのパートに音の無い時刻のものは、MIDI にもキットにも入れない。"""
    x, truth = _stem(tail_sec=3.0)
    last = max(h.time for h in truth)
    false = [Hit(last + 1.6, "kick", None), Hit(last + 2.2, "kick", None),  # 無音の区間
             Hit(0.1 + 3.25 * 0.6, "kick", None)]  # ハイハットだけが鳴っている位置
    clean = analyze(x, SR, hits=truth)
    a = analyze(x, SR, hits=truth + false)
    assert a.n_dropped == len(false)
    assert [(round(h.time, 3), h.cls) for h in a.hits] == [(round(h.time, 3), h.cls) for h in clean.hits]
    assert multi_resolution_stft_distance(x, preview(a))["total"] < 0.4


def test_analyze_needs_a_model_or_hits_and_survives_an_empty_result():
    import pytest

    x, _ = _stem()
    with pytest.raises(ValueError):
        analyze(x, SR)
    a = analyze(np.zeros(SR), SR, hits=[])  # 打が 1 つも無い（無音のステム）
    assert a.hits == [] and a.kit.parts == {} and preview(a).size == SR


def test_save_analysis_writes_kit_midi_and_summary(tmp_path):
    """保存したキットと MIDI だけから、同じ音が鳴る（プラグインに渡すもの）。"""
    x, truth = _stem()
    a = analyze(x, SR, hits=truth)
    meta = save_analysis(a, tmp_path / "out", offset_sec=2.0)
    assert {p.name for p in (tmp_path / "out").iterdir()} >= {"kit.json", "hits.mid", "analysis.json", "kick", "snare", "hihat"}
    assert json.loads((tmp_path / "out" / "analysis.json").read_text(encoding="utf-8")) == meta
    assert meta["hits"] == {"kick": 16, "snare": 8, "hihat": 16} and meta["offset_sec"] == 2.0 and meta["dropped_silent_hits"] == 0
    assert set(meta["level_range_db"]) == set(meta["kit"]) == {"kick", "snare", "hihat"}

    kit = load_kit(tmp_path / "out")
    hits = load_hits(tmp_path / "out" / "hits.mid")  # 時刻は元のファイルの先頭から（offset_sec を足してある）
    assert [(to_coarse(h.cls), h.velocity) for h in hits] == [(h.cls, h.velocity) for h in a.hits]
    assert np.max(np.abs(np.array([h.time for h in hits]) - 2.0 - np.array([h.time for h in a.hits]))) < 0.001  # MIDI の刻みは約 1 ms
    y = render_midi([Hit(h.time - 2.0, h.cls, h.velocity) for h in hits], kit, duration=a.duration)
    assert multi_resolution_stft_distance(x, y)["total"] < 0.4


def test_analyze_stem_cli_with_given_hits(tmp_path):
    import soundfile as sf

    x, truth = _stem()
    lead = np.zeros(int(1.5 * SR))  # 頭に 1.5 秒の無音。--start で飛ばす
    sf.write(tmp_path / "drums.wav", np.concatenate([lead, x]).astype(np.float32), SR)
    save_hits_csv([Hit(h.time + 1.5, h.cls, h.velocity) for h in truth], tmp_path / "hits.csv")
    out = tmp_path / "kit"
    r = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / "drums.wav"), str(out), "--hits", str(tmp_path / "hits.csv"),
                        "--start", "1.5", "--preview"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    m = re.search(r"MIDI だけで鳴らした音と元の距離（多重解像度 STFT）: ([0-9.]+)。", r.stdout)
    assert m and float(m.group(1)) < 0.4, r.stdout
    assert {p.name for p in out.iterdir()} >= {"kit.json", "hits.mid", "analysis.json", "source.json", "preview_midi.wav", "original_cut.wav"}
    # 元のステムの場所（プラグインの「kit.json を読む」が、「元のステム」も一緒に読むための、絶対の場所）
    assert Path(json.loads((out / "source.json").read_text(encoding="utf-8"))["stem"]) == (tmp_path / "drums.wav").resolve()
    hits = load_hits(out / "hits.mid")
    assert len(hits) == len(truth)
    assert abs(hits[0].time - (truth[0].time + 1.5)) < 0.003  # MIDI の時刻は元のファイルの先頭から
    y, sr = sf.read(out / "preview_midi.wav")
    ref, _ = sf.read(out / "original_cut.wav")
    assert sr == SR and y.size == ref.size == x.size
    assert np.corrcoef(ref, y)[0, 1] > 0.9  # 聞き比べ用の 2 本は、同じ長さ・同じ位置・同じ音量（WAV は 16 bit なので、距離は標準出力の値で見る）
    assert abs(np.sqrt(np.mean(y**2)) / np.sqrt(np.mean(ref**2)) - 1.0) < 0.02


def _two_tone_stem() -> tuple[np.ndarray, list[Hit]]:
    """大きさは近いのに、余韻の長さが交互に違うスネア 16 打（強さだけで音を選ぶと、余韻の違う音が当たる打が出る）。"""
    x = np.zeros(int(9.0 * SR))
    hits = []
    for k in range(16):
        n = int(0.45 * SR)
        t = np.arange(n) / SR
        ring = 0.35 * np.exp(-t / 0.25) if k % 2 else 0.0
        a = np.random.default_rng(k).standard_normal(n) * (np.exp(-t / 0.03) + ring)
        a[:20] *= np.arange(20) / 20
        at = int((0.2 + 0.5 * k) * SR)
        x[at : at + n] += 0.5 * 10 ** (-0.2 * ((k * 7) % 16) / 20) * a / np.max(np.abs(a))
        hits.append(Hit(at / SR, "snare", None))
    return x + 1e-6 * np.random.default_rng(99).standard_normal(x.size), hits


def test_analyze_stem_cli_match_timbre_moves_only_the_velocities(tmp_path):
    """試しの選択肢 `--match-timbre`: キットの音と、打の時刻・種類は、付けない回と同じ。強さだけが、書いた幅の中で動く。"""
    import soundfile as sf

    x, truth = _two_tone_stem()
    sf.write(tmp_path / "drums.wav", x.astype(np.float32), SR)
    save_hits_csv(truth, tmp_path / "hits.csv")
    base = [sys.executable, str(SCRIPT), str(tmp_path / "drums.wav")]
    given = ["--hits", str(tmp_path / "hits.csv")]
    for name, extra in (("now", []), ("tone", ["--match-timbre", "2"])):
        r = subprocess.run([*base, str(tmp_path / name), *given, *extra], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert ("強さを動かした打" in r.stdout) == (name == "tone")
    now, tone = tmp_path / "now", tmp_path / "tone"
    files = sorted(p.relative_to(now) for p in now.rglob("*.wav"))
    assert files and files == sorted(p.relative_to(tone) for p in tone.rglob("*.wav"))
    assert all((now / f).read_bytes() == (tone / f).read_bytes() for f in [*files, Path("kit.json")])
    a, b = load_hits(now / "hits.mid"), load_hits(tone / "hits.mid")
    assert [(h.time, h.cls) for h in a] == [(h.time, h.cls) for h in b]
    lo, hi = json.loads((now / "kit.json").read_text(encoding="utf-8"))["level_range_db"]["snare"]
    moved = [abs(level_for_velocity(h.velocity, (lo, hi)) - level_for_velocity(g.velocity, (lo, hi))) for h, g in zip(a, b) if h.velocity != g.velocity]
    assert moved and max(moved) <= 2.0 + 1.5 * (hi - lo) / 126  # 幅は、打の本当の大きさから数える ＝ 強さの刻みの分だけ、余る
    meta = json.loads((tone / "analysis.json").read_text(encoding="utf-8"))
    assert meta["match_timbre_db"] == 2.0 and meta["match_timbre_moved_hits"] == len(moved)
    assert "match_timbre_db" not in json.loads((now / "analysis.json").read_text(encoding="utf-8"))
    r = subprocess.run([*base, str(tmp_path / "bad"), *given, "--match-timbre", "9"], capture_output=True, text=True)
    assert r.returncode != 0 and not (tmp_path / "bad").exists()


def test_analyze_stem_cli_with_the_transcription_model(tmp_path):
    """採譜モデル（合成データで学習した v0）から通す。モデルも打点も無ければ使い方の誤り。"""
    import pytest
    import soundfile as sf

    pytest.importorskip("onnxruntime")
    x, truth = _stem()
    sf.write(tmp_path / "drums.wav", x.astype(np.float32), SR)
    model = Path(__file__).resolve().parents[1] / "models" / "crnn_synth_v0.onnx"
    out = tmp_path / "kit"
    r = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / "drums.wav"), str(out), "--model", str(model)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    meta = json.loads((out / "analysis.json").read_text(encoding="utf-8"))
    assert meta["model"] == "crnn_synth_v0.onnx"
    assert abs(meta["hits"]["kick"] - 16) <= 2 and abs(meta["hits"]["snare"] - 8) <= 2  # 合成の音は v0 でほぼ拾える
    assert not (out / "preview_midi.wav").exists()  # --preview を付けなければ書かない
    r = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / "drums.wav"), str(out)], capture_output=True, text=True)
    assert r.returncode != 0 and "--model" in r.stderr


def test_audio_with_values_that_are_not_numbers_is_refused(tmp_path):
    """NaN や無限大の入った float の WAV は、読む所で断る（解析すると、全部の音が、数でない値になる。C++ も、同じ所で断る）。"""
    import pytest
    import soundfile as sf

    from stft_distance import load_mono

    x, _ = _stem()
    for name, value, n in (("nan", np.nan, 3), ("inf", np.inf, 1), ("minus_inf", -np.inf, 2)):
        bad = x.astype(np.float32)
        bad[1000 : 1000 + n] = value
        sf.write(tmp_path / f"{name}.wav", bad, SR, subtype="FLOAT")
        with pytest.raises(ValueError, match=f"数でない値（NaN や無限大）が {n} 個"):
            load_mono(str(tmp_path / f"{name}.wav"), None)
    stereo = np.stack([x, x], axis=1).astype(np.float32)
    stereo[500, 1] = np.nan  # 片方のチャンネルだけでも、断る（平均すると、モノラルの音も、数でない値になる）
    sf.write(tmp_path / "stereo.wav", stereo, SR, subtype="FLOAT")
    with pytest.raises(ValueError, match="1 個"):
        load_mono(str(tmp_path / "stereo.wav"), None)
    sf.write(tmp_path / "loud.wav", (8.0 * x).astype(np.float32), SR, subtype="FLOAT")  # ±1 を超える値は、数なので、読む
    y, sr = load_mono(str(tmp_path / "loud.wav"), None)
    assert sr == SR and np.isfinite(y).all() and np.max(np.abs(y)) > 1.0
    out = tmp_path / "kit"
    r = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / "nan.wav"), str(out), "--hits", str(tmp_path / "none.csv")], capture_output=True, text=True)
    assert r.returncode == 1 and "数でない値" in r.stderr and "Traceback" not in r.stderr and not out.exists()


def test_audio_with_absurdly_large_values_is_refused(tmp_path):
    """絶対値が 1000（+60 dBFS）を超える値の入った float の WAV は、読む所で断る（C++ も、同じ所で、同じ数を数えて断る）。"""
    import pytest
    import soundfile as sf

    from stft_distance import MAX_AUDIO_MAGNITUDE, load_mono

    assert MAX_AUDIO_MAGNITUDE == 1000.0  # C++ の maxAudioMagnitude と同じ値
    x, _ = _stem()
    for name, values in (("just_over", [1000.5]), ("huge", [1.0e30, -3.0e38]), ("three", [-1001.0, 2000.0, 1.0e6])):
        bad = x.astype(np.float32)
        bad[1000 : 1000 + len(values)] = values
        sf.write(tmp_path / f"{name}.wav", bad, SR, subtype="FLOAT")
        with pytest.raises(ValueError, match=f"桁外れに大きい値（±1000 を超える値）が {len(values)} 個"):
            load_mono(str(tmp_path / f"{name}.wav"), None)
    edge = x.astype(np.float32)
    edge[1000:1003] = [1000.0, -1000.0, 999.5]  # ちょうど 1000 までは、数として読む
    sf.write(tmp_path / "edge.wav", edge, SR, subtype="FLOAT")
    y, sr = load_mono(str(tmp_path / "edge.wav"), None)
    assert sr == SR and np.max(np.abs(y)) == 1000.0
    both = x.astype(np.float32)
    both[1000] = np.nan  # 数でない値もあるときは、数でない値の数を言う（C++ と同じ順）
    both[1001] = 5000.0
    sf.write(tmp_path / "both.wav", both, SR, subtype="FLOAT")
    with pytest.raises(ValueError, match="数でない値（NaN や無限大）が 1 個"):
        load_mono(str(tmp_path / "both.wav"), None)
    out = tmp_path / "kit"
    r = subprocess.run([sys.executable, str(SCRIPT), str(tmp_path / "huge.wav"), str(out), "--hits", str(tmp_path / "none.csv")], capture_output=True, text=True)
    assert r.returncode == 1 and "桁外れに大きい値" in r.stderr and "Traceback" not in r.stderr and not out.exists()


def test_kit_samples_come_from_hits_that_do_not_overlap_other_drums(tmp_path):
    """スネアと同時に鳴るハイハットからは、代表音を取らない（取り出した音の大半がスネアになる）。"""
    from tests.test_pipeline import _rock_pattern

    truth = [Hit(h.time, to_coarse(h.cls), h.velocity) for h in _rock_pattern(8)]
    x = render(truth, sr=SR)
    a = analyze(x, SR, hits=truth)
    snare_t = np.array([h.time for h in a.hits if h.cls == "snare"])
    hat = [(h, c) for h, c in zip(a.hits, a.confidence) if h.cls == "hihat"]
    assert len(a.confidence) == len(a.hits)
    under = [c for h, c in hat if np.min(np.abs(snare_t - h.time)) < 0.03]
    assert len(under) >= 8 and max(under) < 0.8  # スネアと同時のハイハットは確からしさが低い
    layer = a.kit.parts["hihat"][0]
    assert layer.samples and all(np.min(np.abs(snare_t - t)) > 0.03 for t in layer.source_times)
    assert all(c >= 0.8 for c in layer.confidences)
    meta = save_analysis(a, tmp_path / "out")
    assert meta["confidence_median"]["kick"] > 0.95 and 0.0 < meta["confidence_median"]["hihat"] <= 1.0
    assert len(a.hits) == len(truth)  # 重なった打も、打点（MIDI）には残る


def test_kit_samples_at_the_edges_of_the_stem():
    """ステムの終わりで切れた打は、キットの音にしない。頭の間際の打（立ち上がりが音の中にある）は、位置を合わせて、キットの音にする。
    どちらも、打点（MIDI）には残る。60 秒だけ解析するときは、終わりで切れる打が必ずある（2026-12-19: 曲の終わりで切れたキックの
    断片が、キットの音になっていた）。"""
    truth = _sparse_pattern(8)
    dur = max(h.time for h in truth) + 1.2
    edge = [Hit(0.004, "snare", 120), Hit(dur - 0.09, "kick", 127)]  # どちらも大きい打（選ばれれば、大きい打の全部に使われる）
    x = render(truth + edge, sr=SR, duration=dur)
    a = analyze(x, SR, hits=[Hit(h.time + 0.003, h.cls, None) for h in truth + edge])  # 採譜の時刻（3 ms ずれている）
    assert a.n_dropped == 0 and len(a.hits) == len(truth) + 2
    assert a.hits[0].cls == "snare" and abs(a.hits[0].time - 0.004) < 0.0015 and a.hits[-1].cls == "kick" and a.hits[-1].time > dur - 0.15
    sources = {c: sorted(t for layer in layers for t in layer.source_times) for c, layers in a.kit.parts.items()}
    assert sources["snare"][0] == a.hits[0].time and len(sources["snare"]) == 9  # 頭のスネアも含めた 9 打
    assert sources["kick"][-1] < dur - 0.15 and len(sources["kick"]) == 16  # 終わりのキック以外の 16 打
    assert multi_resolution_stft_distance(x, preview(a))["total"] < 0.4
