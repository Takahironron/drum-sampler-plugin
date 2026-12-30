"""曲の全体の解析と、切り出しだけの解析を、同じ区間で比べる道具（`whole_song_check.py`）。"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import whole_song_check as W  # noqa: E402
from drumeval import Hit, load_hits, multi_resolution_stft_distance, save_hits_csv  # noqa: E402
from drumeval.analyzer import analyze, preview  # noqa: E402
from drumeval.extract import Kit, Layer, render_midi  # noqa: E402
from drumeval.metrics import hit_band_balance_db  # noqa: E402
from drumeval.synth import render  # noqa: E402

SR = 22050
MODEL = Path(__file__).resolve().parents[1] / "models" / "crnn_synth_v0.onnx"
CHANGE = 30.0  # `changing_song` の、スネアの響きが変わる所（秒）
END = 40.0


@pytest.fixture(scope="module")
def changing_song() -> tuple[np.ndarray, list[Hit]]:
    """頭の 30 秒はスネアが乾いた音、終わりの 10 秒は長く響く音の、合成の曲（叩き方 ＝ 強さの散らばりは、同じ）。"""
    rng = np.random.default_rng(0)
    snares = [Hit(0.1 + 0.5 * i, "snare", int(rng.integers(60, 128))) for i in range(int((END - 0.6) / 0.5))]
    kicks = [Hit(0.35 + 2.0 * i, "kick", int(rng.integers(60, 128))) for i in range(int((END - 1.0) / 2.0))]
    hits = sorted(snares + kicks, key=lambda h: h.time)
    x = render(hits, sr=SR, duration=END)
    m = int(0.45 * SR)
    ring = np.random.default_rng(1).standard_normal(m) * np.exp(-np.arange(m) / (0.25 * SR))
    for h in snares:
        if h.time >= CHANGE:
            i = int(h.time * SR)
            x[i : i + m] += 0.08 * h.velocity / 127 * ring[: x.size - i]
    return x, hits


@pytest.fixture(scope="module")
def whole(changing_song) -> object:
    x, hits = changing_song
    return analyze(x, SR, hits=hits, kit_size=0)


def test_whole_arm_is_the_plugin_and_cut_arm_is_the_excerpt(changing_song, whole):
    """「全体」は、製品と同じキットで曲の全体を鳴らして、区間を取り出した音。「切り出し」は、区間だけを解析した再現。"""
    x, hits = changing_song
    product = analyze(x, SR, hits=hits)  # プラグインと同じ（種類ごとに 24 個まで）
    kit = W.kit_from(W.kit_candidates(whole), whole, W.KIT_SIZE)
    assert set(kit.parts) == set(product.kit.parts) == {"kick", "snare"} and kit.level_range == product.kit.level_range
    for cls, layers in product.kit.parts.items():
        assert kit.parts[cls][0].source_times == layers[0].source_times and kit.parts[cls][0].peaks_db == layers[0].peaks_db
    assert product.kit.n_samples("snare") == 24 < whole.kit.n_samples("snare")
    xw, arms = W.window_arms(x, SR, whole, 28.0, 10.0, hits=hits)
    a, b = int(28.0 * SR), int(28.0 * SR) + int(10.0 * SR)
    assert np.array_equal(xw, x[a:b]) and set(arms) == {"cut", "whole", "near", "more", "tone", "more_tone"}
    assert np.max(np.abs(arms["whole"].mix(xw.size) - preview(product)[a:b])) < 1e-12
    cut = analyze(x[a:b], SR, hits=[Hit(h.time - 28.0, h.cls, None) for h in hits if 28.0 <= h.time < 38.0])
    assert np.max(np.abs(arms["cut"].mix(xw.size) - preview(cut))) < 1e-12


def test_a_sound_from_another_section_shows_in_the_whole_arm_only(changing_song, whole):
    """スネアの響きが長くなる所では、全体のキットだと、乾いた音が当たって、尾が足りない。キットの音を区間の中から選べば、足りる。"""
    x, hits = changing_song
    xw, arms = W.window_arms(x, SR, whole, CHANGE, END - CHANGE, hits=hits)
    num = W.window_numbers(xw, SR, arms)
    n_out, n = num["whole"]["outside"]["snare"]
    assert n == sum(h.cls == "snare" and h.time >= CHANGE for h in hits) and n_out >= 0.5 * n
    assert num["cut"]["outside"]["snare"] == [0, n] and num["near"]["outside"]["snare"] == [0, n]
    tail = {a: num[a]["own"]["snare"]["尾"]["all"] for a in num}
    assert tail["whole"]["med"] < -4.0 and tail["whole"]["low"] >= 0.4
    assert abs(tail["cut"]["med"]) < 1.0 and abs(tail["near"]["med"]) < 1.0 and tail["near"]["low"] == 0.0
    assert num["whole"]["ab"]["snare"]["尾"]["all"]["med"] < -4.0  # ほかに鳴っている音が無いので、再現の全部でも同じだけ足りない
    assert abs(num["whole"]["own"]["snare"]["頭"]["all"]["med"]) < 2.0  # 頭は、尾ほど変わらない
    assert num["whole"]["stft"] > num["near"]["stft"] and num["whole"]["stft"] > num["cut"]["stft"]
    assert abs(num["whole"]["part"]["snare"]["尾"]["all"]["med"]) < 1.0 and "part" not in num["near"]  # パート分けの側では、減っていない
    # 打の強さを、2 dB まで動かして、音色の合う音に当てる（キットは、全体のまま）: 響く音が当たって、尾の不足が減る。動かすのは、強さだけ
    assert arms["tone"].kit is arms["whole"].kit and arms["more_tone"].kit is arms["more"].kit
    assert [(h.time, h.cls) for h in arms["tone"].hits] == [(h.time, h.cls) for h in arms["whole"].hits]
    lo, hi = arms["whole"].kit.level_range["snare"]
    moved = [abs(a.velocity - b.velocity) * (hi - lo) / 126 for a, b in zip(arms["tone"].hits, arms["whole"].hits) if a.cls == "snare"]
    assert max(moved) <= 2.0 + (hi - lo) / 126 and sum(m > 0 for m in moved) >= 0.4 * n
    assert tail["tone"]["med"] > tail["whole"]["med"] + 3.0 and tail["tone"]["low"] < tail["whole"]["low"]
    assert num["tone"]["stft"] < num["whole"]["stft"] and num["more_tone"]["stft"] < num["more"]["stft"]
    # 響きの変わらない所の中だけなら、全体のキットでも、差は出ない
    xq, quiet = W.window_arms(x, SR, analyze(x[: int(CHANGE * SR)], SR, hits=[h for h in hits if h.time < CHANGE], kit_size=0), 5.0, 20.0, hits=hits)
    assert abs(W.window_numbers(xq, SR, quiet)["whole"]["own"]["snare"]["尾"]["all"]["med"]) < 1.0


def test_blocks_point_at_the_section_that_lacks_ring(changing_song, whole):
    blocks = W.song_blocks(changing_song[0], SR, whole)["snare"]
    assert [b["start"] for b in blocks] == [0.0, 15.0, 30.0]
    tails = [b["own"]["尾"]["all"] for b in blocks]
    assert tails[2] == min(tails) < -4.0 and abs(tails[0]) < 1.0
    assert blocks[2]["ab"]["尾"]["all"] < -4.0


def test_kit_choice_is_the_sound_that_render_midi_plays():
    """当たる音の選び方が、鳴らす側（`render_midi`）と同じ。長さの違う音を並べて、鳴った長さで見分ける。"""
    lengths = [100, 200, 300, 400]
    layer = Layer(1, 127, samples=[np.full(n, 10 ** (p / 20)) for n, p in zip(lengths, (-20.0, -12.0, -12.0, -3.0))],
                  source_times=[1.0, 2.0, 3.0, 4.0], peaks_db=[-20.0, -12.0, -12.0, -3.0])
    kit = Kit(1000, {"kick": [layer]}, level_range={"kick": (-20.0, -3.0)})
    for v in (1, 20, 45, 64, 70, 90, 110, 127):
        hit = [Hit(0.5, "kick", v)]  # 頭から離す（音は、打点の 2 ms 前から鳴り始める）
        source = W.kit_choice(hit, kit, "kick")[0]
        played = np.count_nonzero(render_midi(hit, kit, duration=2.0))
        assert played == lengths[int(source) - 1], v
    assert np.isnan(W.kit_choice([Hit(0.0, "tom", 100)], kit, "tom")).all()


def test_views_and_windows():
    """見方のフィルタ（A 特性、4 kHz から上）と、窓の決まり（`metrics.hit_band_balance_db` と同じ打を数える）。"""
    sr = 44100
    t = np.arange(sr) / sr

    def gain(fn, f: float) -> float:
        x = np.sin(2 * np.pi * f * t)
        return 10 * np.log10(np.mean(fn(x, sr)[sr // 2 :] ** 2) / np.mean(x[sr // 2 :] ** 2))

    assert abs(gain(W.a_weighted, 1000.0)) < 0.1 and abs(gain(W.a_weighted, 100.0) + 19.1) < 0.3 and abs(gain(W.a_weighted, 4000.0) - 1.0) < 0.3
    assert gain(W.high_passed, 1000.0) < -40.0 and abs(gain(W.high_passed, 8000.0)) < 0.2
    assert not np.any(W.high_passed(np.ones(100), 8000))  # 4 kHz から上の無い音（サンプリング周波数 8 kHz）

    rng = np.random.default_rng(0)
    x = rng.standard_normal(4 * sr)
    times = np.array([0.5, 0.56, 1.0, 1.2, 1.9, 2.4, 3.0, 3.98])  # 詰まった打と、終わりの間際の打
    bands = {"全": x}
    ref, est = W.view_energy(x, sr), W.view_energy(0.5 * x, sr)
    table = hit_band_balance_db(bands, {"全": 0.5 * x}, sr, times)
    for name, w_start, w_end in W.HIT_WINDOWS:
        d, at = W.hit_diffs(ref["high"], est["high"], sr, times, w_start, w_end)
        assert d.size == at.size == (table[name]["n"] if name in table else d.size)
        assert np.allclose(d, 20 * np.log10(0.5), atol=0.1)  # 床を足す分だけ、−6.02 dB より小さい
    assert W.hit_diffs(ref["all"], est["all"], sr, np.zeros(0), 0.0, 0.1)[0].size == 0
    assert W.summarize_diffs(np.zeros(W.MIN_HITS - 1)) is None


def _write_song(folder: Path, x: np.ndarray, hits: list[Hit]) -> Path:
    import soundfile as sf

    folder.mkdir(parents=True)
    sf.write(folder / "drums.wav", (x + 1e-4 * np.random.default_rng(3).standard_normal(x.size)).astype(np.float32), SR)
    save_hits_csv(hits, folder / "hits.csv")
    return folder


def test_command_line_matches_run_eval_and_writes_files_for_listening(tmp_path, changing_song, capsys):
    """コマンドから: 「切り出し」の距離は、`run_eval.py --parts nmfd` の「MIDI だけで鳴らす」と同じ値。聞き比べ用の音は、
    `listen_diff.py` で読める。書き出した音を、次の回が、ステムと取り違えない。"""
    pytest.importorskip("onnxruntime")
    import listen_diff
    from drumeval.stems import find_stem
    from run_eval import evaluate_song

    x, hits = changing_song
    stems = tmp_path / "stems"
    song = _write_song(stems / "s01", x[int(18.0 * SR) :], [Hit(h.time - 18.0, h.cls, h.velocity) for h in hits if h.time >= 18.0])
    out, js = tmp_path / "out" / "whole.md", tmp_path / "out" / "whole.json"
    args = [str(stems), "--model", str(MODEL), "--start", "10", "--max-seconds", "12", "--more-kit", "0", "--tone", "1.5", "--render", "--out", str(out), "--json", str(js)]
    assert W.main(args) == 0
    d = json.loads(js.read_text(encoding="utf-8"))
    row = d["songs"][0]
    assert d["kit_size"] == 24 and d["tone_db"] == 1.5 and row["song"] == "s01" and row["start"] == 10.0 and abs(row["window"] - 12.0) < 0.01 and set(row["arms"]) == {"cut", "whole", "near", "tone"}
    product = evaluate_song(song, None, 12.0, model=str(MODEL), parts_mode="nmfd", start_sec=10.0)
    assert abs(product["stft_midi"] - row["arms"]["cut"]["stft"]) < 1e-9
    md = out.read_text(encoding="utf-8")
    assert "## 1. 区間での距離" in md and "### スネア" in md and "## 3. どこを聞くか" in md and "切り出し／全体／区間のキット／全体・音色" in md and "多い音 |" not in md and "多い音・音色 |" not in md
    assert find_stem(song) == song / "drums.wav"
    names = {p.name for p in song.iterdir()}
    assert {"original_cut.wav", "rerender_midi_wcut.wav", "rerender_midi_whole.wav", "rerender_midi_wnear.wav", "rerender_midi_wtone.wav", "hits_model_whole.mid", "hits_model_wtone.mid"} <= names
    assert not any("wmore" in n for n in names)
    midi = load_hits(song / "hits_model_whole.mid")
    assert len([h for h in midi if h.cls.startswith("snare")]) == row["arms"]["whole"]["outside"]["snare"][1]
    listen = tmp_path / "listen"
    assert listen_diff.main([str(stems), "--a", "whole", "--b", "wnear", "--out", str(listen)]) == 0
    assert (listen / "listen.md").exists()

    capsys.readouterr()
    assert W.main([str(tmp_path / "無い"), "--model", str(MODEL)]) == 1
    assert W.main([str(stems), "--model", str(MODEL), "--only", "s99"]) == 1
    assert W.main([str(stems), "--model", str(tmp_path / "無い.onnx")]) == 1
    err = capsys.readouterr().err
    assert "フォルダが無い" in err and "--only の曲が無い: s99" in err and "モデルが無い" in err
    with pytest.raises(SystemExit):
        W.main([str(stems), "--model", str(MODEL), "--tone", "9"])
    assert "--tone" in capsys.readouterr().err


def test_report_marks_missing_values_and_averages():
    """数の無い種類（打が少ない）は「—」、曲が 2 つ以上なら、平均・中央値の行と、悪くなった曲の数。"""
    def win(v: float) -> dict:
        return {"n": 10, "med": v, "low": 0.0}

    def row(song: str, cut: float, whole: float, tail: float) -> dict:
        cells = {"snare": {"尾": {"all": win(tail)}, "頭": {"high": win(-1.0)}}}
        arm = {"ab": cells, "own": cells, "kit": {"snare": 24}}
        part = {"kick": {"頭": {"high": win(tail / 2 - 0.5)}}}
        return {"song": song, "seconds": 200.0, "start": 65.0, "window": 60.0,
                "arms": {"cut": {"stft": cut, "outside": {"snare": [0, 10]}, **arm}, "whole": {"stft": whole, "outside": {"snare": [4, 10]}, "part": part, **arm}},
                "blocks": {"snare": [{"start": 60.0, "n": 9, "own": {"尾": {"all": tail}}, "ab": {"尾": {"all": tail / 2}}}], "kick": []}}

    md = W.report([row("a", 1.0, 1.25, -4.0), row("b", 1.5, 1.25, -2.0)], ["- モデル: `v`"])
    assert "| a | 3:20 | 1:05〜2:05 | 1.000 | 1.250 | +0.250 | —、4／10、— |" in md
    assert "| 平均 | | | 1.250 | 1.250 | +0.000（悪い 1／2 曲） | —、40%、— |" in md
    assert "| a | 10 | −4.0／−4.0 | −4.0／−4.0 | −1.0／−1.0 | −1.0／−1.0 |" in md
    assert "| 曲の中央値 | | −3.0／−3.0 | −3.0／−3.0 | −1.0／−1.0 | −1.0／−1.0 |" in md
    assert "| a | −2.5 | — | — | — | — | — |" in md and "| 曲の中央値 | −2.0 | — | — | — | — | — |" in md  # パートの音の差
    assert "| a | スネア | 1:00〜 −4.0（−2.0） | 1:00〜 −4.0（−2.0） | — | — |" in md and "### キック" not in md
