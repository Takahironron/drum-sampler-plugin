"""採譜の前に入力の音量をそろえる処理（モデルの json の `input_level`、評価の道具の `--input-level`）と、
採譜だけを音量・しきい値ごとに測る道具のテスト。"""

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import save_hits_csv  # noqa: E402
from drumeval.infer import (  # noqa: E402
    format_input_level, input_gain, level_db, model_input_level, parse_input_level, resolve_input_level, resolve_thresholds, transcribe_onnx,
)
from drumeval.synth import render  # noqa: E402
from tests.test_extract import _sparse_pattern  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1]
MODEL = TOOLS / "models" / "crnn_synth_v0.onnx"
HOP = 220


def _sine(amplitude: float, seconds: float = 1.0, sr: int = 22050) -> np.ndarray:
    """1 周期が 20 サンプルの正弦波（山がサンプルの位置に来る。1 コマ ＝ 220 サンプルは、ちょうど 11 周期）。"""
    return amplitude * np.sin(2 * np.pi * np.arange(int(seconds * sr)) / 20.0)


def test_level_measures():
    x = _sine(0.5)
    assert level_db(x, HOP, "peak") == pytest.approx(20 * math.log10(0.5), abs=0.01)
    # 同じ大きさで鳴り続ける音は、どのコマの RMS も同じ ＝ 振幅 ÷ √2
    assert level_db(x, HOP, "p95") == pytest.approx(20 * math.log10(0.5 / math.sqrt(2)), abs=0.05)
    assert level_db(np.zeros(4410), HOP, "peak") == float("-inf") and level_db(np.zeros(4410), HOP, "p95") == float("-inf")
    assert level_db(np.zeros(0), HOP, "peak") == float("-inf") and level_db(np.zeros(10), HOP, "p95") == float("-inf")  # 1 コマに満たない
    with pytest.raises(ValueError):
        level_db(x, HOP, "rms")


def test_p95_is_not_pulled_by_one_spike():
    x = _sine(0.05, seconds=2.0)
    spiked = x.copy()
    spiked[1000] = 1.0  # 1 サンプルだけの山
    assert level_db(spiked, HOP, "peak") == pytest.approx(0.0, abs=1e-9)
    assert level_db(spiked, HOP, "p95") == pytest.approx(level_db(x, HOP, "p95"), abs=0.1)


def test_parse_and_gain():
    assert parse_input_level("peak:-15") == ("peak", -15.0)
    assert parse_input_level("p95:-30.5") == ("p95", -30.5)
    for bad in ("rms:-30", "peak", "-15", "gain:-6", "peak:abc"):
        with pytest.raises(ValueError):
            parse_input_level(bad)
    x = _sine(0.5)
    g = input_gain(x, HOP, "peak:-12")
    assert level_db(x * g, HOP, "peak") == pytest.approx(-12.0, abs=1e-6)
    assert level_db(x * input_gain(x, HOP, "p95:-30"), HOP, "p95") == pytest.approx(-30.0, abs=1e-6)
    assert input_gain(np.zeros(4410), HOP, "peak:-15") == 1.0  # 音が無いときは、何もしない


def test_transcription_does_not_depend_on_input_volume_when_levelled():
    """音量をそろえてから採譜すると、同じ音を小さくして渡しても、同じ打点が出る。既定（そろえない）は、今まで通り。"""
    pytest.importorskip("onnxruntime")
    sr = 22050
    x = render(_sparse_pattern(4), sr=sr)
    loud = transcribe_onnx(x, sr, MODEL, input_level="peak:-15")
    quiet = transcribe_onnx(0.02 * x, sr, MODEL, input_level="peak:-15")  # 34 dB 小さい
    assert loud and [(h.cls, round(h.time, 6)) for h in loud] == [(h.cls, round(h.time, 6)) for h in quiet]
    plain = transcribe_onnx(x, sr, MODEL)
    assert [(h.cls, h.time) for h in plain] == [(h.cls, h.time) for h in transcribe_onnx(x, sr, MODEL, None, None)]
    assert len(transcribe_onnx(0.02 * x, sr, MODEL)) != len(plain)  # そろえないと、小さい音では打が減る（この違いを消すのが目的）
    # 44.1 kHz で渡しても、音量は、モデルが見る音（間引いた後）で測る
    x44 = render(_sparse_pattern(4), sr=44100)
    a = transcribe_onnx(x44, 44100, MODEL, input_level="p95:-30")
    b = transcribe_onnx(0.1 * x44, 44100, MODEL, input_level="p95:-30")
    assert a and [(h.cls, round(h.time, 6)) for h in a] == [(h.cls, round(h.time, 6)) for h in b]


def _model_with(tmp_path: Path, name: str = "levelled", **fields) -> Path:
    """同梱の合成音のモデルの写しを作り、json に項目を足す（値が None の項目は消す）。"""
    import json
    import shutil

    out = tmp_path / f"{name}.onnx"
    shutil.copyfile(MODEL, out)
    meta = json.loads(MODEL.with_suffix(".json").read_text(encoding="utf-8"))
    for k, v in fields.items():
        if v is None:
            meta.pop(k, None)
        else:
            meta[k] = v
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def test_model_json_can_ask_for_levelled_input(tmp_path):
    """モデルの json に input_level があれば、何も指定しなくても、音量をそろえてから採譜する（プラグインの C++ も同じ項目を読む）。"""
    pytest.importorskip("onnxruntime")
    sr = 22050
    x = render(_sparse_pattern(4), sr=sr)
    levelled = _model_with(tmp_path, input_level={"stat": "peak", "dbfs": -15.0})
    assert model_input_level(MODEL) is None and model_input_level(levelled) == "peak:-15"
    assert resolve_input_level(MODEL) is None and resolve_input_level(levelled) == "peak:-15"
    assert resolve_input_level(levelled, "none") is None and resolve_input_level(MODEL, "p95:-30") == "p95:-30"

    def key(hits):
        return [(h.cls, round(h.time, 6)) for h in hits]

    want = key(transcribe_onnx(x, sr, MODEL, input_level="peak:-15"))
    assert want and key(transcribe_onnx(x, sr, levelled)) == want
    assert key(transcribe_onnx(0.02 * x, sr, levelled)) == want  # 34 dB 小さく渡しても、同じ打点
    assert key(transcribe_onnx(0.02 * x, sr, levelled, input_level="none")) == key(transcribe_onnx(0.02 * x, sr, MODEL))  # 比べるために、そろえない
    assert key(transcribe_onnx(0.02 * x, sr, MODEL)) != want
    # json に書ける物差しは peak だけ（C++ にあるもの）。ほかの値や形は、黙って無視しない
    for i, bad in enumerate(({"stat": "p95", "dbfs": -30.0}, {"stat": "peak"}, {"stat": "peak", "dbfs": "-15"}, {"stat": "peak", "dbfs": True},
                             "peak:-15", [-15.0])):
        with pytest.raises(ValueError):
            model_input_level(_model_with(tmp_path, f"bad{i}", input_level=bad))
    # 書き方の往復
    for stat, dbfs in (("peak", -15.0), ("peak", -14.5), ("p95", -30.25), ("peak", -15.123456789012)):
        assert parse_input_level(format_input_level(stat, dbfs)) == (stat, dbfs)
    assert format_input_level("peak", -15.0) == "peak:-15"


def test_thresholds_can_be_overridden_per_class(tmp_path):
    """しきい値は、モデルの json の値が既定。種類ごとの辞書を渡すと、その種類だけを替える。"""
    pytest.importorskip("onnxruntime")
    per_class = _model_with(tmp_path, "per_class", thresholds={"kick": 0.6, "snare": 0.7, "hihat": 0.8})
    assert resolve_thresholds(per_class) == {"kick": 0.6, "snare": 0.7, "hihat": 0.8}
    assert resolve_thresholds(per_class, 0.4) == 0.4
    assert resolve_thresholds(per_class, {"hihat": 0.3}) == {"kick": 0.6, "snare": 0.7, "hihat": 0.3}
    single = _model_with(tmp_path, "single", thresholds=None, threshold=0.45)
    assert resolve_thresholds(single) == 0.45
    assert resolve_thresholds(single, {"snare": 0.9}) == {"kick": 0.45, "snare": 0.9, "hihat": 0.45}
    with pytest.raises(ValueError):
        resolve_thresholds(per_class, {"tom": 0.5})  # モデルに無い種類
    # 採譜に効く: ハイハットのしきい値だけを 1 にすると（確率は 1 を超えない）、ハイハットの打だけが消える
    sr = 22050
    x = render(_sparse_pattern(4), sr=sr)
    base = transcribe_onnx(x, sr, per_class)
    high = transcribe_onnx(x, sr, per_class, {"hihat": 1.0})
    assert [h for h in base if h.cls == "hihat"] and not [h for h in high if h.cls == "hihat"]
    assert [(h.cls, h.time) for h in high] == [(h.cls, h.time) for h in base if h.cls != "hihat"]


def _stems(tmp_path: Path) -> Path:
    """同じ演奏を、そのままの音量（s01）と 20 dB 小さく（s02）置く。s03 は、正解の無い曲。"""
    import soundfile as sf

    sr = 22050
    hits = _sparse_pattern(4)
    x = render(hits, sr=sr)
    x = 0.8 * x / np.max(np.abs(x))
    for name, gain, labeled in (("s01", 1.0, True), ("s02", 0.1, True), ("s03", 1.0, False)):
        d = tmp_path / "stems" / name
        d.mkdir(parents=True)
        sf.write(d / "drums.wav", (gain * x).astype(np.float32), sr, subtype="FLOAT")
        (d / "start.txt").write_text("0", encoding="utf-8")
        if labeled:
            save_hits_csv(hits, d / "hits.csv")
    return tmp_path / "stems"


def test_sweep_tool_writes_tables(tmp_path):
    pytest.importorskip("onnxruntime")
    import sweep_transcription

    stems = _stems(tmp_path)
    out = tmp_path / "sweep.md"
    assert sweep_transcription.main([str(MODEL), str(stems), "--out", str(out), "--conditions", "gain:-6,peak:-15", "--sweep-at", "peak:-15"]) == 0
    md = out.read_text(encoding="utf-8")
    assert "## 1. 曲ごとの音量と M0-1" in md and "## 2. 入力の音量ごとの F" in md and "### 入力: peak:-15" in md
    assert "2 曲（正解のある曲 2、疑似正解の曲 0）" in md and "| s03 |" not in md  # 正解の無い曲は数えない
    rows = {line.split("|")[1].strip(): [c.strip() for c in line.split("|")[1:-1]] for line in md.splitlines() if line.startswith("| s0")}
    heads = [c.strip() for c in next(line for line in md.splitlines() if line.startswith("| 曲 |")).split("|")[1:-1]]
    peak = heads.index("最大値（dBFS）")
    assert float(rows["s01"][peak]) == pytest.approx(-1.9, abs=0.2) and float(rows["s02"][peak]) == pytest.approx(-21.9, abs=0.2)
    # 音量をそろえた列は、20 dB 小さい曲でも同じ値になる。「そのまま」の行は、いつも出る
    levelled = heads.index("M0-1（peak:-15）")
    assert rows["s01"][levelled] == rows["s02"][levelled]
    assert "| そのまま |" in md and "| -6 dB |" in md and "| peak:-15 |" in md and "| モデルの値 |" in md
    # 表 2 の終わりの 3 つの列（キックと同じ位置のタム、オープンのハイハットの位置、クラッシュ系の位置）。このモデルは、タムを出さず、
    # 正解に、オープンのハイハットも、クラッシュも無いので、どれも、数は無い
    table = md.splitlines()
    head = table.index("| 入力 | kick | snare | hihat | M0-1 | 曲ごとの M0-1 の平均 | キックと同じ位置のタム／タムの打 | "
                       "オープンのハイハットの位置（ハイハットだけ／両方／シンバルだけ／無い。かっこの中は、続けて叩かれる打） | "
                       "クラッシュ系の位置（シンバル／ハイハットだけ／どちらも無い） |")
    assert table[head + 1].count("|") == table[head].count("|") == table[head + 2].count("|")  # 区切りの行と、中身の行の、列の数が合う
    assert all(line.endswith("| — | — | — |") for line in md.splitlines() if line.startswith(("| そのまま |", "| -6 dB |", "| peak:-15 |")))
    assert "- 「キックと同じ位置のタム」は、採譜の打のうち、キックの打と同じ位置（30 ms 以内）にあるタムの数" in md
    assert "- 「オープンのハイハットの位置」は、正解のオープンのハイハットの位置（50 ms 以内）に、採譜が出したもの" in md
    assert "- 「クラッシュ系の位置」は、正解のクラッシュ系の打（crash・splash・china）の位置（50 ms 以内）に、採譜が出したもの" in md


def test_sweep_tool_writes_json(tmp_path):
    """`--json`: 表 2 の数を、JSON でも書く（モデルどうしを比べる `model_report.py` が読む）。表の数と、同じ値。"""
    pytest.importorskip("onnxruntime")
    import json

    import sweep_transcription

    stems = _stems(tmp_path)
    out, js = tmp_path / "sweep.md", tmp_path / "sub" / "sweep.json"
    assert sweep_transcription.main([str(MODEL), str(stems), "--out", str(out), "--json", str(js), "--conditions", "peak:-15", "--sweep-at", "gain:0"]) == 0
    d = json.loads(js.read_text(encoding="utf-8"))
    assert d["model"] == MODEL.stem and d["n_songs"] == 2 and d["n_true"] == 2 and d["input_level"] is None
    assert list(d["conditions"]) == ["gain:0", "peak:-15"]  # 「そのまま」は、いつも入る
    assert set(d["thresholds"]) == set(d["classes"])
    # 曲ごとの音量と長さ（同じ演奏の、そのままの音量と、20 dB 小さい音）
    assert sorted(d["levels"]) == ["s01", "s02"] and d["levels"]["s01"]["seconds"] == d["levels"]["s02"]["seconds"] > 1.0
    for key in ("peak_db", "p95_db", "rms_db"):
        assert d["levels"]["s01"][key] - d["levels"]["s02"][key] == pytest.approx(20.0, abs=0.02)
    md = out.read_text(encoding="utf-8")
    for cond, name in (("gain:0", "そのまま"), ("peak:-15", "peak:-15")):
        c = d["conditions"][cond]
        assert c["name"] == name
        row = [x.strip() for x in next(line for line in md.splitlines() if line.startswith(f"| {name} |")).split("|")[1:-1]]
        assert row[len(d["classes"]) + 1] == f"{c['m0_pooled']:.3f}" and row[len(d["classes"]) + 2] == f"{c['m0_per_song_mean']:.3f}"
        for k, cls in enumerate(d["classes"]):
            n = c["pooled"][cls]
            assert n["ref"] > 0 and n["hit"] <= min(n["ref"], n["est"])
            assert row[1 + k].startswith(f"{c['f'][cls]:.3f}")
        # 曲ごとの数を足すと、全部の曲の数になる
        assert sorted(c["songs"]) == ["s01", "s02"]
        for cls in d["classes"]:
            assert {k: sum(c["songs"][sid][cls][k] for sid in c["songs"]) for k in ("ref", "est", "hit")} == c["pooled"][cls]
        # このモデルは、タムを出さず、正解に、オープンのハイハットも無い
        assert c["tom_at_kick"] == {"at_kick": 0, "hits": 0} and c["open_hihat"]["hits"] == 0 and c["open_hihat_run"]["hits"] == 0
        assert c["crash"] == {"hits": 0, "cymbal": 0, "hihat": 0, "none": 0}  # クラッシュ系の打も無い


def test_sweep_tally_counts_toms_at_kick_positions():
    """表 2 の「キックと同じ位置のタム」の列: 採譜の打のうち、キックと同じ位置のタム。推定の打だけで数える（正解にもラベルにも、よらない）。"""
    import sweep_transcription
    from drumeval import Hit

    classes = ("kick", "snare", "hihat", "tom", "cymbal")
    t = sweep_transcription.Tally(classes)
    assert t.tom_at_kick_cell() == "—"  # タムの打が無い
    est = [Hit(0.5, "kick"), Hit(0.52, "tom"), Hit(1.0, "kick"), Hit(1.2, "tom"), Hit(2.0, "tom"), Hit(2.01, "kick")]
    # 疑似正解の曲（ラベルは、キックだけ）: タムは、F には入らないが、この列には入る。1 回しか読めない入力でも、同じ
    t.add([Hit(0.5, "kick")], iter(est), ("kick",))
    assert t.tom_at_kick == [2, 3] and t.tom_at_kick_cell() == "2／3"
    assert t.pooled["kick"] == [1, 3, 1] and t.pooled["tom"] == [0, 0, 0]  # F の数え方は、変わらない
    t.add([], [Hit(0.3, "tom")], classes)  # キックの無い曲のタム: 同じ位置には数えない。曲をまたいで足す
    assert t.tom_at_kick == [2, 4] and t.tom_at_kick_cell() == "2／4"
    alone = sweep_transcription.Tally(classes)
    alone.add([], [Hit(0.3, "tom")], classes)
    assert alone.tom_at_kick_cell() == "0／1"  # タムはあるが、同じ位置のものは無い: 「—」ではなく、0 と書く


def test_sweep_tally_counts_what_came_out_at_crashes():
    """表 2 の欄「クラッシュ系の位置」: 曲をまたいで足す。細かい種類の無い正解の曲は、数えない。"""
    import sweep_transcription
    from drumeval import Hit

    t = sweep_transcription.Tally(("kick", "snare", "hihat", "tom", "cymbal"))
    assert t.crash_cell() == "—" and t.summary()["crash"] == {"hits": 0, "cymbal": 0, "hihat": 0, "none": 0}
    ref = [Hit(1.0, "crash", 100), Hit(2.0, "splash", 100), Hit(3.0, "china", 100), Hit(4.0, "ride", 100)]
    t.add(ref, [Hit(1.0, "cymbal", 80), Hit(2.0, "hihat", 80)], ("kick", "snare", "hihat"))
    t.add(ref[:1], [Hit(1.02, "cymbal", 80)], ("kick", "snare", "hihat"))
    t.add([Hit(1.0, "cymbal", 100)], [], ("kick", "snare", "hihat"))
    assert t.crash_cell() == "2／1／1" and t.summary()["crash"] == {"hits": 4, "cymbal": 2, "hihat": 1, "none": 1}


def test_sweep_tally_counts_what_came_out_at_open_hihats():
    """表 2 の「オープンのハイハットの位置」の列: 正解のオープンのハイハットの位置に、採譜が出したもの（ハイハットだけ／両方／シンバルだけ／無い）。曲をまたいで足す。"""
    import sweep_transcription
    from drumeval import Hit

    classes = ("kick", "snare", "hihat", "tom", "cymbal")
    t = sweep_transcription.Tally(classes)
    assert t.open_hihat_cell() == "—"
    ref = [Hit(1.0, "hihat_open"), Hit(2.0, "hihat_open"), Hit(3.0, "hihat_open"), Hit(4.0, "hihat_open"), Hit(5.0, "hihat_closed")]
    est = [Hit(1.01, "hihat"), Hit(2.0, "hihat"), Hit(2.02, "cymbal"), Hit(3.0, "cymbal"), Hit(5.0, "cymbal")]  # クローズの位置のシンバルは、数えない
    t.add(ref, iter(est), classes)
    # かっこの中は、そのうち、続けて叩かれる打（1 つ前のハイハットの打もオープンで、1 秒以内）: 2.0・3.0・4.0 は、前のオープンから、ちょうど 1 秒
    assert t.open_hihat == {"hits": 4, "hihat": 1, "both": 1, "cymbal": 1, "none": 1} and t.open_hihat_cell() == "1／1／1／1（0／1／1／1）"
    t.add([Hit(1.0, "hihat_open")], [Hit(1.0, "cymbal")], classes)
    assert t.open_hihat_cell() == "1／1／2／1（0／1／1／1）"
    t.add([Hit(1.0, "hihat")], [Hit(1.0, "cymbal")], ("kick", "snare", "hihat"))  # 細かい種類の無い正解（疑似正解）は、数えない
    assert t.open_hihat["hits"] == 5
    none = sweep_transcription.Tally(classes)
    none.add([Hit(1.0, "hihat_closed")], [Hit(1.0, "cymbal")], classes)
    assert none.open_hihat_cell() == "—"  # オープンのハイハットが無い
    assert t.open_hihat_run == {"hits": 3, "hihat": 0, "both": 1, "cymbal": 1, "none": 1}
    runs = sweep_transcription.Tally(classes)
    ref = [Hit(1.0, "hihat_open"), Hit(1.5, "hihat_open"), Hit(2.0, "hihat_open"), Hit(2.5, "hihat_closed"), Hit(3.0, "hihat_open"), Hit(4.5, "hihat_open")]
    runs.add(ref, [Hit(1.0, "hihat"), Hit(1.5, "cymbal"), Hit(2.0, "hihat"), Hit(2.0, "cymbal"), Hit(3.0, "hihat")], classes)
    # 1.5 と 2.0 が、続けて叩かれる打。3.0 は、クローズの後。4.5 は、前のオープンから 1.5 秒
    assert runs.open_hihat_run == {"hits": 2, "hihat": 0, "both": 1, "cymbal": 1, "none": 0} and runs.open_hihat_cell() == "2／1／1／1（0／1／1／0）"
    lone = sweep_transcription.Tally(classes)
    lone.add([Hit(1.0, "hihat_closed"), Hit(1.5, "hihat_open")], [Hit(1.5, "hihat")], classes)
    assert lone.open_hihat_cell() == "1／0／0／0"  # 続けて叩かれる打が無ければ、かっこは出さない


def test_sweep_tool_can_squash_the_input(tmp_path):
    """`squash:<dBFS>`: コンプとリミッターを掛けてから、最大値をそろえる（録ったままのドラムを、曲から分けたステムの音に寄せる）。"""
    pytest.importorskip("onnxruntime")
    import sweep_transcription
    from drumeval.infer import level_db

    # 大きい打（0.5 秒ごと）と、その間の小さい打
    sr = 22050
    rng = np.random.default_rng(0)
    x = np.zeros(2 * sr)
    for k in range(4):
        i, n = int((0.5 * k + 0.02) * sr), int(0.2 * sr)
        x[i: i + n] += 0.8 * np.exp(-np.arange(n) / (0.040 * sr)) * np.sin(2 * np.pi * 180 * np.arange(n) / sr)
        j, m = int((0.5 * k + 0.27) * sr), int(0.08 * sr)
        x[j: j + m] += 0.02 * rng.standard_normal(m) * np.exp(-np.arange(m) / (0.015 * sr))
    y = sweep_transcription.condition_apply(x, sr, 220, "squash:-3")
    assert abs(level_db(y, 220, "peak") + 3.0) < 1e-6

    def loud_minus_quiet(v):  # 大きい打と小さい打の、音量の差（dB）
        loud, quiet = v[int(0.02 * sr): int(0.07 * sr)], v[int(0.27 * sr): int(0.30 * sr)]
        return 10.0 * np.log10(np.mean(loud**2) / np.mean(quiet**2))

    assert loud_minus_quiet(y) < loud_minus_quiet(x) - 6.0  # 大きい打と小さい打の差が縮む
    assert np.allclose(sweep_transcription.condition_apply(x, 22050, 220, "gain:-6"), x * 10 ** (-6 / 20))  # ほかの条件は、係数を掛けるだけ
    assert sweep_transcription.condition_name("squash:0") == "圧縮して、最大値を 0 dBFS に"
    stems = _stems(tmp_path)
    out = tmp_path / "sweep.md"
    assert sweep_transcription.main([str(MODEL), str(stems), "--out", str(out), "--conditions", "squash:0,squash:-15", "--sweep-at", "squash:0"]) == 0
    md = out.read_text(encoding="utf-8")
    assert "| 圧縮して、最大値を 0 dBFS に |" in md and "| 圧縮して、最大値を -15 dBFS に |" in md and "### 入力: 圧縮して、最大値を 0 dBFS に" in md
    assert sweep_transcription.main([str(MODEL), str(stems), "--conditions", "squash:loud"]) == 2


def test_sweep_tool_rejects_bad_input(tmp_path):
    import sweep_transcription

    stems = _stems(tmp_path)
    assert sweep_transcription.main([str(MODEL), str(stems), "--conditions", "rms:-30"]) == 2
    assert sweep_transcription.main([str(MODEL), str(tmp_path / "無い")]) == 1
    empty = tmp_path / "empty"
    (empty / "s01").mkdir(parents=True)
    assert sweep_transcription.main([str(MODEL), str(empty)]) == 1


def test_run_eval_takes_input_level(tmp_path):
    pytest.importorskip("onnxruntime")
    stems = _stems(tmp_path)
    out = tmp_path / "result.md"
    script = TOOLS / "run_eval.py"
    r = subprocess.run([sys.executable, str(script), str(stems), "--model", str(MODEL), "--input-level", "peak:-15", "--only", "s01,s02", "--out", str(out)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    md = out.read_text(encoding="utf-8")
    assert md.count("crnn_synth_v0、入力 peak:-15") == 2
    # 同じ演奏なので、音量をそろえれば、20 dB 小さい曲でも同じ数の打が出る
    rows = [[c.strip() for c in line.split("|")[1:-1]] for line in md.splitlines() if line.startswith("| s0")]
    heads = [c.strip() for c in md.splitlines()[2].split("|")[1:-1]]
    counts = heads.index("推定の打（種類別）")
    assert rows[0][counts] == rows[1][counts] and rows[0][counts]
    for bad in (["--input-level", "rms:-30", "--model", str(MODEL)], ["--input-level", "peak:-15"]):  # 物差しの名前が違う、モデルが無い
        r = subprocess.run([sys.executable, str(script), str(stems), *bad], capture_output=True, text=True)
        assert r.returncode == 2 and ("--input-level" in r.stderr or "入力の音量" in r.stderr), r.stderr


def test_run_eval_follows_the_model_json_and_takes_per_class_thresholds(tmp_path):
    """既定は、モデルの json の通り（input_level があれば、そろえる）。`--input-level none` と `--thresholds` で、条件を替えて比べられる。"""
    pytest.importorskip("onnxruntime")
    stems = _stems(tmp_path)
    script = TOOLS / "run_eval.py"
    levelled = _model_with(tmp_path, input_level={"stat": "peak", "dbfs": -15.0})

    def run(*extra: str) -> tuple[str, list[str]]:
        out = tmp_path / "r.md"
        r = subprocess.run([sys.executable, str(script), str(stems), "--model", str(levelled), "--only", "s01,s02", "--out", str(out), *extra],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        md = out.read_text(encoding="utf-8")
        heads = [c.strip() for c in md.splitlines()[2].split("|")[1:-1]]
        rows = [[c.strip() for c in line.split("|")[1:-1]] for line in md.splitlines() if line.startswith("| s0")]
        return md, [row[heads.index("推定の打（種類別）")] for row in rows]

    md, counts = run()
    assert md.count("levelled、入力 peak:-15") == 2 and counts[0] == counts[1] and counts[0]  # 20 dB 小さい曲でも、同じ数の打
    md, plain = run("--input-level", "none")
    assert md.count("levelled、入力はそろえない") == 2
    assert plain[0] != plain[1]  # そろえないと、小さい曲では打の数が変わる
    md, high = run("--thresholds", "hihat=0.9999")
    assert md.count("levelled@hihat=0.9999、入力 peak:-15") == 2
    assert high[0] == high[1] and high[0] != counts[0]  # ハイハットの打が減る
    for bad in (["--thresholds", "hihat"], ["--thresholds", "hihat=1.5"], ["--thresholds", "hihat=0.5", "--threshold", "0.5"], ["--thresholds", "tom=0.5"]):
        r = subprocess.run([sys.executable, str(script), str(stems), "--model", str(levelled), "--only", "s01", *bad], capture_output=True, text=True)
        assert r.returncode != 0 and ("--thresholds" in r.stderr or "しきい値" in r.stderr), r.stderr


def test_eval_egmd_does_not_write_thresholds_with_input_level(tmp_path, capsys):
    """しきい値をモデルの設定に書くのは、プラグインと同じ条件（入力の音量は、モデルの json の通り）で選んだときだけ。"""
    import eval_egmd

    args = ["model.onnx", str(tmp_path), "--split", "validation", "--write-thresholds", "--input-level", "peak:-15"]
    assert eval_egmd.main(args) == 2 and "--input-level" in capsys.readouterr().err
    assert eval_egmd.main(["model.onnx", str(tmp_path), "--input-level", "loud"]) == 2
