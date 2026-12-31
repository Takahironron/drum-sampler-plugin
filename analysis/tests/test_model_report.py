"""採譜モデルの比べの表（`model_report.py`）のテスト。"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

TOOLS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TOOLS))

import model_report  # noqa: E402
from drumeval import save_hits_csv  # noqa: E402
from drumeval.synth import render  # noqa: E402
from tests.test_extract import _sparse_pattern  # noqa: E402

MODEL = TOOLS / "models" / "crnn_synth_v0.onnx"


def _n(ref: int, est: int, hit: int) -> dict:
    return {"ref": ref, "est": est, "hit": hit}


def _fake_model(folder: Path, name: str, thresholds: str = "{}") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.onnx").write_bytes(name.encode())
    (folder / f"{name}.json").write_text(thresholds, encoding="utf-8")
    return folder / f"{name}.onnx"


def _fake_results(work: Path, model: Path, kick_extra: int, open_both: int, rms_db: float = -20.0) -> None:
    """作業フォルダに、道具が書く形の結果を置く（StemGMD の標本と、分け直した StemGMD だけ）。"""
    work.mkdir(parents=True)
    (work / "model.json").write_text(json.dumps(model_report.fingerprint(model)), encoding="utf-8")

    def cond(extra: int, both: int) -> dict:
        songs = {"s01_bluebird_funk1": {"kick": _n(10, 10 + extra, 10), "snare": _n(10, 10, 8), "hihat": _n(20, 18, 16)},
                 "s05_heavy_funk5": {"kick": _n(10, 10, 10), "snare": _n(10, 12, 10), "hihat": _n(20, 20, 20), "tom": _n(1, 3 + extra, 1)}}
        pooled = {c: _n(*(sum(s.get(c, _n(0, 0, 0))[k] for s in songs.values()) for k in ("ref", "est", "hit")))
                  for c in ("kick", "snare", "hihat", "tom", "cymbal")}
        return {"songs": songs, "pooled": pooled, "m0_pooled": model_report.m0_of(pooled),
                "tom_at_kick": {"at_kick": 2 + extra, "hits": 3 + extra},
                "open_hihat": {"hits": 10, "hihat": 9 - both, "both": both, "cymbal": 0, "none": 1},
                "open_hihat_run": {"hits": 0, "hihat": 0, "both": 0, "cymbal": 0, "none": 0},
                "crash": {"hits": 13, "cymbal": 10 - extra, "hihat": extra, "none": 3}}

    sweep = {"model": model.stem, "n_songs": 2, "thresholds": {"kick": 0.8, "snare": 0.8, "hihat": 0.85}, "input_level": None,
             "levels": {sid: {"peak_db": -1.0, "p95_db": -12.0, "rms_db": rms_db, "seconds": 60.0} for sid in ("s01_bluebird_funk1", "s05_heavy_funk5")},
             "conditions": {"gain:0": cond(kick_extra, open_both), "peak:-15": cond(0, open_both), "squash:0": cond(2 * kick_extra, open_both)}}
    (work / "sweep_stemgmd.json").write_text(json.dumps(sweep), encoding="utf-8")
    old_tool = json.loads(json.dumps(sweep))
    for c in old_tool["conditions"].values():
        del c["crash"]  # クラッシュの欄の無い、前の版の道具が書いた結果
    (work / "sweep_sep_stemgmd.json").write_text(json.dumps(old_tool), encoding="utf-8")
    product = {"n_songs": 2, "means": {"stft_midi": 1.0 + 0.01 * kick_extra, "m0_1": 0.9},
               "pooled_midi_hits": {"kick": _n(20, 20 + kick_extra, 20), "tom": _n(1, 3 + kick_extra, 0)},
               "pooled_tom_at_kick": {"at_kick": 2 + kick_extra, "hits": 3 + kick_extra},
               "pooled_level_off": {"kick": {"off3": kick_extra, "off6": 0, "hits": 20}},
               "pooled_time_off": {"hihat": {"off5": 7, "off10": 3, "hits": 36, "songs": 2, "shifted_songs": 1, "median_shift_ms": -4.0}},
               "pooled_rise_gap": {"hihat": {"songs": 2, "over3": 1, "median_ms": 4.2}},
               "pooled_short": {"kick": {"short": 1, "hits": 20}}, "pooled_double": {"hihat": {"double": 4, "hits": 38}},
               "pooled_midi_open_hihat": {"hits": 0, "hihat": 0, "both": 0, "cymbal": 0, "none": 0},
               "pooled_midi_crash": {"hits": 13, "cymbal": 9 - kick_extra, "hihat": kick_extra, "none": 4}}
    (work / "product_stemgmd.json").write_text(json.dumps(product), encoding="utf-8")
    (work / "egmd_kit.json").write_text(json.dumps({"n_tracks": 28, "pooled": {"kick": _n(100, 110 + kick_extra, 99), "tom": _n(50, 40, 38)},
                                                   "m0_pooled": 0.9 - 0.01 * kick_extra}), encoding="utf-8")


def _row(md: str, label: str, section: str) -> list[str]:
    """`section` で始まる見出しの後の表から、最初の欄が `label` の行を、欄に分けて返す。"""
    body = md.split(f"\n## {section}", 1)[1].split("\n## ", 1)[0]
    line = next(x for x in body.splitlines() if x.startswith(f"| {label} |"))
    return [c.strip() for c in line.split("|")[1:-1]]


def test_report_puts_the_baseline_in_parentheses(tmp_path):
    """作業フォルダの結果から、表を作る。`--baseline` の数は、かっこの中。無い標本は、表の頭に書く。"""
    old, new = _fake_model(tmp_path / "m", "old"), _fake_model(tmp_path / "m", "new")
    _fake_results(tmp_path / "w_old", old, kick_extra=5, open_both=3)
    _fake_results(tmp_path / "w_new", new, kick_extra=0, open_both=0)
    data = tmp_path / "data"
    (data / "stemgmd_stems").mkdir(parents=True)
    assert model_report.main([str(new), "--work", str(tmp_path / "w_new"), "--baseline", str(tmp_path / "w_old"), "--data", str(data), "--no-run"]) == 0
    md = (tmp_path / "w_new" / "report.md").read_text(encoding="utf-8")
    assert md.startswith("# 採譜モデルの比べ: `new`（相手は `old`）") and "**かっこの中は、比べる相手（`old`）の数**" in md
    assert "相手は、同じモデル" not in md and "同じ音・同じ正解で測っていない標本" not in md and "結果の無い標本" not in md
    # 無い標本は、黙って減らさない（StemGMD の標本のフォルダだけ、作った）
    head = next(x for x in md.splitlines() if x.startswith("- **フォルダが無くて、測っていない標本**"))
    assert "分け直した StemGMD（`sep/stemgmd_master`）" in head and "StemGMD（生音のキット）（`stemgmd_stems`）" not in head

    # 1. M0-1: 余分なキックが 5 打ある相手は、低い。学習で使わないキットの曲（s01_bluebird…）だけの行も出る
    row = _row(md, "StemGMD（生音のキット）", "1. ")
    kick_new, kick_old = model_report.f_measure(_n(20, 20, 20)), model_report.f_measure(_n(20, 25, 20))
    rest = [model_report.f_measure(_n(20, 22, 18)), model_report.f_measure(_n(40, 38, 36))]
    assert row[1] == "2" and row[2] == f"{(kick_new + sum(rest)) / 3:.3f}（{(kick_old + sum(rest)) / 3:.3f}）"
    assert row[3].split("（")[0] == row[3].split("（")[1].rstrip("）")  # 音量をそろえた列は、どちらのモデルも、余分が無い
    hold = _row(md, "　うち、学習で使わないキット（bluebird、brooklyn）の曲", "1. ")
    one = [model_report.f_measure(_n(10, 10, 8)), model_report.f_measure(_n(20, 18, 16))]
    assert hold[1] == "1" and hold[2] == f"{(1.0 + sum(one)) / 3:.3f}（{(model_report.f_measure(_n(10, 15, 10)) + sum(one)) / 3:.3f}）"

    # 2. 種類ごとの「当たり／余分／取りこぼし」。打の無い種類（cymbal）は、0 が並ぶ
    row = _row(md, "StemGMD（生音のキット）", "2. ")
    assert row[1:] == ["20／0／0（20／5／0）", "18／4／2（18／4／2）", "36／2／4（36／2／4）", "1／2／0（1／7／0）", "0／0／0（0／0／0）"]
    # 3. キックと同じ位置のタム／タムの打（圧縮した音では、相手の余分が 2 倍）
    assert _row(md, "StemGMD（生音のキット）", "3. ")[1:] == ["2／3（7／8）", "2／3（2／3）", "2／3（12／13）"]
    # 4. オープンのハイハットの位置。続けて叩かれる打が無い標本は「—」
    assert _row(md, "分け直した StemGMD", "4. ")[1:] == ["9／0／0／1（6／3／0／1）", "9／0／0／1（6／3／0／1）", "—", "—"]
    # 5. 生音のキットで鳴らした E-GMD の演奏（圧縮した回は、結果が無いので、行が無い）
    row = _row(md, "そのまま", "5. ")
    assert row[1] == "28" and row[2] == f"{model_report.f_measure(_n(100, 110, 99)):.3f}（{model_report.f_measure(_n(100, 115, 99)):.3f}）"
    assert row[4] == "—" and row[-1] == "0.900（0.850）" and "| 圧縮して、最大値を 0 dBFS に | 28" not in md
    # 6. 製品の経路: 結果のある標本だけが、列になる。数の無い行は、出ない
    body = md.split("\n## 6. ", 1)[1].split("\n## ", 1)[0]
    assert "| 項目 | StemGMD（生音のキット） |" in body and "分け直した StemGMD" not in body.split("\n- 見る所")[0]
    assert _row(md, "MIDI だけの距離（曲ごとの平均）", "6. ")[1] == "1.000（1.050）"
    assert _row(md, "MIDI にする打 tom（当たり／余分／取りこぼし）", "6. ")[1] == "0／3／1（0／8／1）"
    assert _row(md, "強さの外れた打 kick（3 dB 超／6 dB 超／比べた打）", "6. ")[1] == "0／0／20（5／0／20）"
    assert _row(md, "時刻の外れた打 hihat（5 ms 超／10 ms 超／比べた打）", "6. ")[1] == "7／3／36（7／3／36）"
    assert _row(md, "立ち上がりの位置の、2 つの決め方の差が 3 ms を超える曲 hihat（曲／ひな形のある曲）", "6. ")[1] == "1／2（1／2）"
    assert "強さの外れた打 snare" not in body and "オープンのハイハットの位置（MIDI にする打" not in body
    assert _row(md, "クラッシュ系の位置（MIDI にする打。シンバル／ハイハットだけ／どちらも無い）", "6. ")[1] == "9／0／4（4／5／4）"
    # 7. クラッシュ系の位置（前の版の道具が書いた、この欄の無い結果は、飛ばす）
    assert _row(md, "StemGMD（生音のキット）", "7. ")[1:] == ["13", "10／0／3（5／5／3）", "10／0／3（10／0／3）", "10／0／3（0／10／3）", "0（0）"]
    assert "| 分け直した StemGMD |" not in md.split("\n## 7. ", 1)[1] and "\n## 8. この表に無いもの" in md

    # 相手なし: かっこが付かない。--out で、別の場所に書ける
    out = tmp_path / "alone.md"
    assert model_report.main([str(old), "--work", str(tmp_path / "w_old"), "--data", str(data), "--no-run", "--out", str(out)]) == 0
    alone = out.read_text(encoding="utf-8")
    assert "- 比べる相手は、無い" in alone and _row(alone, "StemGMD（生音のキット）", "2. ")[1] == "20／5／0"
    # 相手が、同じモデルのとき（取り違え）は、表の頭に出る
    assert model_report.main([str(old), "--work", str(tmp_path / "w_old"), "--baseline", str(tmp_path / "w_old"), "--data", str(data), "--no-run"]) == 0
    assert "**相手は、同じモデル（印が同じ）。**" in (tmp_path / "w_old" / "report.md").read_text(encoding="utf-8")


def test_report_says_when_the_baseline_measured_other_audio(tmp_path):
    """相手の結果が、別の音・別の正解を測ったものなら（標本を作り直した）、表の頭に出る。"""
    old, new = _fake_model(tmp_path / "m", "old"), _fake_model(tmp_path / "m", "new")
    _fake_results(tmp_path / "w_old", old, kick_extra=5, open_both=3, rms_db=-20.3)
    _fake_results(tmp_path / "w_new", new, kick_extra=0, open_both=0)
    (tmp_path / "w_old" / "sweep_sep_stemgmd.json").unlink()
    args = [str(new), "--work", str(tmp_path / "w_new"), "--baseline", str(tmp_path / "w_old"), "--data", str(tmp_path), "--no-run"]
    assert model_report.main(args) == 0
    md = (tmp_path / "w_new" / "report.md").read_text(encoding="utf-8")
    line = next(x for x in md.splitlines() if x.startswith("- **相手と、同じ音・同じ正解で測っていない標本"))
    assert "StemGMD（生音のキット）（音が違う（s01_bluebird_funk1: 音量 -20.00／-20.30 dBFS、長さ 60.00／60.00 秒））" in line and "分け直した" not in line
    assert "- 相手の作業フォルダに、結果の無い標本（かっこが付かない）: 分け直した StemGMD" in md
    assert _row(md, "分け直した StemGMD", "2. ")[1] == "20／0／0"

    # 音量の差が 0.1 dB 以内なら、同じ音。正解の打の数や、曲が違えば、出る
    this = json.loads((tmp_path / "w_new" / "sweep_stemgmd.json").read_text(encoding="utf-8"))
    base = json.loads(json.dumps(this))
    base["levels"]["s01_bluebird_funk1"]["rms_db"] = -20.08
    assert model_report.sample_mismatch(this, base) is None
    base["levels"]["s01_bluebird_funk1"]["seconds"] = 59.9
    assert model_report.sample_mismatch(this, base).startswith("音が違う（s01_bluebird_funk1")
    del base["levels"]  # 前の版の道具が書いた結果（音量が無い）は、曲と、正解の打の数だけを見る
    assert model_report.sample_mismatch(this, base) is None
    base["conditions"]["gain:0"]["songs"]["s05_heavy_funk5"]["snare"]["ref"] += 1
    assert model_report.sample_mismatch(this, base) == "正解の打の数が違う（s05_heavy_funk5）"
    del base["conditions"]["gain:0"]["songs"]["s05_heavy_funk5"]
    assert model_report.sample_mismatch(this, base) == "曲が違う"

    # 生音のキットで鳴らした採点も、同じ演奏でなければ、表の頭に出る（E-GMD のフォルダに、演奏を足した後など）
    assert not any("同じ演奏で測っていない" in x for x in md.splitlines())
    kit = json.loads((tmp_path / "w_old" / "egmd_kit.json").read_text(encoding="utf-8"))
    kit["n_tracks"] = 44
    (tmp_path / "w_old" / "egmd_kit.json").write_text(json.dumps(kit), encoding="utf-8")
    assert model_report.main(args) == 0
    md = (tmp_path / "w_new" / "report.md").read_text(encoding="utf-8")
    assert "- **5 節の「そのまま」は、相手と、同じ演奏で測っていない（かっこの中の数とは、比べられない）**: 演奏の数が違う（28／44）。" in md
    kit["n_tracks"] = 28
    kit["pooled"]["tom"]["ref"] += 2
    assert model_report.egmd_mismatch(json.loads((tmp_path / "w_new" / "egmd_kit.json").read_text(encoding="utf-8")), kit) == "正解の打の数が違う（tom: 50／52）"


def test_refuses_a_work_folder_of_another_model(tmp_path, capsys):
    """別のモデルの結果がある作業フォルダでは、始めない（2 つのモデルの数が、1 つの表に混ざらないように）。"""
    old = _fake_model(tmp_path / "m", "old")
    _fake_results(tmp_path / "w", old, kick_extra=1, open_both=0)
    before = sorted((p.name, p.read_bytes()) for p in (tmp_path / "w").iterdir())
    new = _fake_model(tmp_path / "m", "new")
    assert model_report.main([str(new), "--work", str(tmp_path / "w"), "--data", str(tmp_path), "--no-run"]) == 2
    assert "別のモデル（old）の結果がある" in capsys.readouterr().err
    # しきい値を選び直したモデル（.json だけが変わった）も、別のモデル
    _fake_model(tmp_path / "m", "old", thresholds='{"thresholds": {"hihat": 0.7}}')
    assert model_report.main([str(old), "--work", str(tmp_path / "w"), "--data", str(tmp_path), "--no-run"]) == 2
    assert sorted((p.name, p.read_bytes()) for p in (tmp_path / "w").iterdir()) == before  # 何も書き換えない
    # モデルが無い、相手の作業フォルダが無い、結果の無い作業フォルダ
    assert model_report.main([str(tmp_path / "none.onnx"), "--work", str(tmp_path / "w2")]) == 2
    assert model_report.main([str(new), "--work", str(tmp_path / "w2"), "--baseline", str(tmp_path / "none"), "--no-run"]) == 2
    assert model_report.main([str(new), "--work", str(tmp_path / "w3"), "--data", str(tmp_path), "--no-run"]) == 1
    # 標本のフォルダが 1 つも無ければ、何も走らせずに止まる
    assert model_report.main([str(new), "--work", str(tmp_path / "w4"), "--data", str(tmp_path / "nodata")]) == 1
    assert "標本のフォルダが、1 つも無い" in capsys.readouterr().err and not (tmp_path / "w4" / "model.json").exists()


def test_holdout_songs_are_picked_by_kit_name():
    assert model_report.is_holdout("s01_bluebird_funk1") and model_report.is_holdout("s02_brooklyn_soul4")
    assert not model_report.is_holdout("s05_heavy_funk5") and not model_report.is_holdout("e01_heavymetal_funk")
    assert not model_report.is_holdout("bluebird") and not model_report.is_holdout("e13_jazz_funk")
    assert model_report.holdout_pooled({"songs": {"s05_heavy_funk5": {"kick": _n(1, 1, 1)}}}) is None
    pooled, n = model_report.holdout_pooled({"songs": {"s01_bluebird_a": {"kick": _n(4, 5, 3)}, "s02_brooklyn_b": {"kick": _n(1, 1, 1), "tom": _n(2, 0, 0)},
                                                       "s03_roots_c": {"kick": _n(9, 9, 9)}}})
    assert n == 2 and pooled == {"kick": _n(5, 6, 4), "tom": _n(2, 0, 0)}


def test_stops_before_running_when_the_egmd_folder_has_no_audio(tmp_path, capsys):
    """MIDI だけの E-GMD（音が無い）を渡したら、何も走らせず、何も消さずに止まる（長い段の後で、生音のキットの段だけが失敗しないように）。"""
    egmd = tmp_path / "e-gmd"
    egmd.mkdir()
    (tmp_path / "data" / "stemgmd_stems").mkdir(parents=True)
    work = tmp_path / "work"
    args = [str(_fake_model(tmp_path / "m", "new")), "--work", str(work), "--data", str(tmp_path / "data"), "--egmd", str(egmd)]
    assert model_report.main(args) == 2 and "CSV が見つからない" in capsys.readouterr().err
    (egmd / "e-gmd-v1.0.0.csv").write_text("split,midi_filename,audio_filename,duration,kit_name,style\n"
                                           "test,a.midi,a.wav,1.0,Acoustic Kit,rock\ntrain,b.midi,b.wav,1.0,Acoustic Kit,rock\n", encoding="utf-8")
    for name in ("a.midi", "b.midi", "b.wav"):  # 音があるのは、学習の分割のトラックだけ
        (egmd / name).write_bytes(b"")
    (work / "egmd_kit_squash.json").write_text('{"n_tracks": 1}', encoding="utf-8")
    for extra in ([], ["--force"]):
        assert model_report.main(args + extra) == 2 and "test のトラックが無い" in capsys.readouterr().err
    assert [p.name for p in work.iterdir()] == ["egmd_kit_squash.json"]
    (egmd / "a.wav").write_bytes(b"")
    assert model_report.egmd_problem(egmd) is None


def test_runs_the_tools_and_skips_finished_steps(tmp_path, capsys):
    """通し: 合成のステム 2 曲を、標本の場所に置いて、道具を走らせる。2 回目は、済んだ段を走らせない。"""
    pytest.importorskip("onnxruntime")
    import soundfile as sf

    sr = 22050
    hits = _sparse_pattern(4)
    x = render(hits, sr=sr)
    x = 0.8 * x / np.max(np.abs(x))
    for name in ("s01_bluebird_demo", "s02_heavy_demo"):
        d = tmp_path / "data" / "stemgmd_stems" / name
        d.mkdir(parents=True)
        sf.write(d / "drums.wav", x.astype(np.float32), sr, subtype="FLOAT")
        (d / "start.txt").write_text("0", encoding="utf-8")
        save_hits_csv(hits, d / "hits.csv")
    work = tmp_path / "work"
    args = [str(MODEL), "--work", str(work), "--data", str(tmp_path / "data"), "--jobs", "2"]
    assert model_report.main(args) == 0
    assert "走らせる段 2（済んでいる段 0）" in capsys.readouterr().err
    md = (work / "report.md").read_text(encoding="utf-8")
    assert md.startswith("# 採譜モデルの比べ: `crnn_synth_v0`（") and "- 比べる相手は、無い" in md
    row = _row(md, "StemGMD（生音のキット）", "1. ")
    assert row[1] == "2" and all(0.0 < float(c) <= 1.0 for c in row[2:])
    assert _row(md, "　うち、学習で使わないキット（bluebird、brooklyn）の曲", "1. ")[1] == "1"
    assert _row(md, "曲", "6. ")[1] == "2" and float(_row(md, "MIDI だけの距離（曲ごとの平均）", "6. ")[1]) > 0.0
    assert "走らせていない（`--egmd <E-GMD のフォルダ>` を付けると、走る" in md
    sweep = json.loads((work / "sweep_stemgmd.json").read_text(encoding="utf-8"))
    assert list(sweep["conditions"]) == ["gain:0", "peak:-15", "squash:0"]
    stamp = (work / "sweep_stemgmd.json").stat().st_mtime_ns
    # 2 回目: 済んだ段は、走らせない。同じモデルを相手にすると、どの数も、かっこの中と同じ
    assert model_report.main(args + ["--baseline", str(work)]) == 0
    assert "走らせる段 0（済んでいる段 2）" in capsys.readouterr().err and (work / "sweep_stemgmd.json").stat().st_mtime_ns == stamp
    again = (work / "report.md").read_text(encoding="utf-8")
    assert "**相手は、同じモデル（印が同じ）。**" in again
    cells = _row(again, "StemGMD（生音のキット）", "2. ")[1:]
    assert cells[3:] == ["—", "—"]  # このモデルは、タムとシンバルを出さない（種類が 3 つ）
    for cell in cells[:3]:
        assert cell.split("（")[0] == cell.split("（")[1].rstrip("）")
    # 書いている途中で止まった結果（読めない JSON）は、済んだ段に数えない
    (work / "sweep_stemgmd.json").write_text('{"model": "crnn_synth_v0", "conditions": {', encoding="utf-8")
    assert model_report.main(args) == 0
    assert "走らせる段 1（済んでいる段 1）" in capsys.readouterr().err
    assert json.loads((work / "sweep_stemgmd.json").read_text(encoding="utf-8")) == sweep  # 乱数を使わない ＝ 同じ数

    # 別のモデルの結果があるフォルダ: --force は、前の結果を、全部消してから走らせる（今回は走らせない段のものも）
    (work / "model.json").write_text(json.dumps({"model": "other", "onnx_sha256": "x", "json_sha256": "y"}), encoding="utf-8")
    (work / "egmd_kit.json").write_text(json.dumps({"n_tracks": 1, "pooled": {}, "m0_pooled": 0.5}), encoding="utf-8")
    assert model_report.main(args) == 2 and "別のモデル（other）の結果がある" in capsys.readouterr().err
    assert model_report.main(args + ["--force", "--no-run"]) == 2
    assert model_report.main(args + ["--force", "--skip-product"]) == 0
    assert "走らせる段 1（済んでいる段 0）" in capsys.readouterr().err
    assert not (work / "egmd_kit.json").exists() and not (work / "product_stemgmd.json").exists()
    assert json.loads((work / "model.json").read_text(encoding="utf-8"))["model"] == "crnn_synth_v0"
    forced = (work / "report.md").read_text(encoding="utf-8")
    assert "- 走らせていない（`--skip-product` か、標本のフォルダが無い）。" in forced and "| そのまま | 1 |" not in forced
