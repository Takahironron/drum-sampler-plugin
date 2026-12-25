"""合成のステム集で run_eval が通ることを確かめる。"""

import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import save_hits_csv  # noqa: E402
from drumeval.synth import render  # noqa: E402
from tests.test_extract import _sparse_pattern  # noqa: E402


def test_run_eval_on_synthetic_set(tmp_path):
    import soundfile as sf

    sr = 22050
    for i, bleed in enumerate((0.0, 0.2)):
        d = tmp_path / "stems" / f"s{i + 1:02d}"
        d.mkdir(parents=True)
        hits = _sparse_pattern(4)
        sf.write(d / "drums.wav", render(hits, sr=sr, bleed=bleed).astype(np.float32), sr)
        if i == 0:
            save_hits_csv(hits, d / "hits.csv")
    out = tmp_path / "result.md"
    script = Path(__file__).resolve().parents[1] / "run_eval.py"
    r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems"), "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    md = out.read_text(encoding="utf-8")
    assert "| s01 |" in md and "| s02 |" in md
    assert "正解付きの曲: 1 / 2" in md
    assert "M0-1" in md


def test_pseudo_truth_from_part_stems(tmp_path):
    """パート別ステム（キック.wav など）だけがあるとき、疑似正解を作って F 値を出す。"""
    import soundfile as sf

    from drumeval import load_hits, transcription_scores
    from drumeval.labels import to_coarse
    from tests.test_pipeline import _rock_pattern

    sr = 22050
    ref = _rock_pattern(6)
    dur = max(h.time for h in ref) + 1.2
    song = tmp_path / "stems" / "a01"
    song.mkdir(parents=True)
    mix = np.zeros(int(dur * sr))
    for cls, name in (("kick", "キック"), ("snare", "スネア"), ("hihat", "ハイハット")):
        part = render([h for h in ref if to_coarse(h.cls) == cls], sr=sr, duration=dur)
        sf.write(song / f"{name}.wav", part.astype(np.float32), sr)
        mix += part
    sf.write(song / "drum.wav", (mix / np.max(np.abs(mix)) * 0.9).astype(np.float32), sr)
    sf.write(song / "ギター.wav", np.zeros(sr, dtype=np.float32), sr)  # 他のステムが並んでいても drum.wav を選ぶ

    script = Path(__file__).resolve().parents[1] / "run_eval.py"
    r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "疑似（パート別ステム）" in r.stdout
    pseudo = load_hits(song / "hits_pseudo.csv")
    s = transcription_scores(ref, pseudo)
    for c in ("kick", "snare", "hihat"):
        assert s[c].f_measure >= 0.95, (c, s[c])


def test_detect_drum_start_skips_silent_intro():
    from run_eval import detect_drum_start

    sr = 22050
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.standard_normal(sr * 8) * 1e-4, render(_sparse_pattern(6), sr=sr)])  # 8 秒の無音（微小雑音）の後にドラム
    start = detect_drum_start(x, sr)
    assert 7.0 <= start <= 9.0
    assert detect_drum_start(render(_sparse_pattern(4), sr=sr), sr) == 0.0


def test_render_tag_keeps_results_side_by_side(tmp_path):
    """--tag を付けると、書き出す WAV の名前の末尾に印が付く（モデルを替えた結果を上書きせずに並べて聞ける）。
    印の付いたファイルも、次の実行でステムやパート別ステムとして拾われない。"""
    import soundfile as sf

    from drumeval.labels import to_coarse
    from drumeval.stems import find_part_stems, find_stem
    from tests.test_pipeline import _rock_pattern

    sr = 22050
    ref = _rock_pattern(4)
    dur = max(h.time for h in ref) + 1.2
    song = tmp_path / "stems" / "a01"
    song.mkdir(parents=True)
    mix = np.zeros(int(dur * sr))
    for cls, name in (("kick", "キック"), ("snare", "スネア"), ("hihat", "ハイハット")):
        part = render([h for h in ref if to_coarse(h.cls) == cls], sr=sr, duration=dur)
        sf.write(song / f"{name}.wav", part.astype(np.float32), sr)
        mix += part
    sf.write(song / "drum.wav", (mix / np.max(np.abs(mix)) * 0.9).astype(np.float32), sr)
    script = Path(__file__).resolve().parents[1] / "run_eval.py"
    for tag in ("v5", "ft"):
        r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems"), "--parts", "nmfd-oracle", "--render", "--tag", tag],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    names = {p.name for p in song.iterdir()}
    for tag in ("v5", "ft"):
        assert {f"rerender_parts_{tag}.wav", f"rerender_self_{tag}.wav", f"rerender_midi_{tag}.wav", f"nmfd_kick_{tag}.wav",
                f"kit_parts_audition_{tag}.wav"} <= names
    assert "original_cut.wav" in names and "rerender_parts.wav" not in names
    assert find_stem(song).name == "drum.wav"
    assert {c: p.name for c, p in find_part_stems(song).items()} == {"kick": "キック.wav", "snare": "スネア.wav", "hihat": "ハイハット.wav"}
    r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems"), "--tag", "bad tag"], capture_output=True, text=True)
    assert r.returncode != 0 and "--tag" in r.stderr


def test_product_path_writes_midi_only_render_and_matching_midi(tmp_path):
    """製品の経路（--parts nmfd）: モデルの打点から、キット（--save-kit）と MIDI（hits_model.mid）を書く。
    その 2 つだけで鳴らした音（rerender_midi.wav）の距離が表に出る。採譜の誤検出のうち音の無い打は MIDI に入らない。"""
    import pytest
    import soundfile as sf

    pytest.importorskip("onnxruntime")
    from drumeval import Hit, load_hits, multi_resolution_stft_distance
    from drumeval.extract import load_kit, render_midi
    from drumeval.labels import to_coarse

    sr = 22050
    truth = _sparse_pattern(8)
    dur = max(h.time for h in truth) + 1.2
    song = tmp_path / "stems" / "s01"
    song.mkdir(parents=True)
    # 録音と同じく、薄い雑音（−80 dB）を足す。合成の音は打の間が完全な無音で、そこでは距離の対数の項が 16／24 bit の丸めにも反応する
    x = render(truth, sr=sr, duration=dur) + 1e-4 * np.random.default_rng(0).standard_normal(int(dur * sr))
    sf.write(song / "drums.wav", x.astype(np.float32), sr)
    x, _ = sf.read(song / "drums.wav")
    save_hits_csv(truth, song / "hits.csv")
    out = tmp_path / "result.md"
    script = Path(__file__).resolve().parents[1] / "run_eval.py"
    model = Path(__file__).resolve().parents[1] / "models" / "crnn_synth_v0.onnx"
    r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems"), "--model", str(model), "--parts", "nmfd", "--render",
                        "--save-kit", "kit", "--start", "0", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    md = out.read_text(encoding="utf-8")
    assert "STFT（MIDI だけで鳴らす）" in md and "MIDI だけで鳴らしたときの距離の平均" in md and "F（MIDI にした打点" in md
    assert "MIDI だけの損失の内訳" in md and "位置が 5 ms 以上ずれる打の割合" in md
    assert {"rerender_midi.wav", "rerender_midi_km.wav", "hits_model.mid", "kit"} <= {p.name for p in song.iterdir()}
    assert "STFT（MIDI だけ、k-means のキット）" in md and "MIDI だけ・k-means のキット − 元" in md
    # 保存したキットと MIDI だけで、元に近い音が鳴る（プラグインに渡すもの）
    kit = load_kit(song / "kit")
    hits = [Hit(h.time, to_coarse(h.cls), h.velocity) for h in load_hits(song / "hits_model.mid")]
    assert set(kit.level_range) == set(kit.parts) and all(1 <= h.velocity <= 127 for h in hits)
    y = render_midi(hits, kit, duration=dur)
    y *= np.sqrt(np.mean(x**2)) / np.sqrt(np.mean(y**2))
    # 表の値（メモリ上で鳴らした音の距離）と同じ音になる。違いは MIDI の時刻の刻み（約 0.5 ms）とキットの WAV（24 bit）の分だけ
    lines = md.splitlines()
    heads = [h.strip() for h in lines[2].split("|")[1:-1]]
    reported = float([v.strip() for v in lines[4].split("|")[1:-1]][heads.index("STFT（MIDI だけで鳴らす）")])
    assert abs(multi_resolution_stft_distance(x, y)["total"] - reported) < 0.1
    row = dict(zip(heads, [v.strip() for v in lines[4].split("|")[1:-1]]))
    offsets = dict((t[:2], float(t[2:])) for t in row["位置が 5 ms 以上ずれる打の割合（MIDI だけ、種類別）"].split())
    assert offsets["ki"] == 0.0 and offsets["sn"] == 0.0  # 同じ音を並べた合成のステムでは、どの打も位置が合う
    # 種類ごとの距離（MIDI だけ／方式 C／自己再現）: 同じ音を並べたキックは、MIDI だけでも方式 C と変わらずそのパートの音に近い
    col = next(h for h in heads if h.startswith("種類ごとの距離"))
    part_d = {t[:2]: [float(v) for v in t[2:].split("/")] for t in row[col].split()}
    assert set(part_d) >= {"ki", "sn"} and all(len(v) == 3 for v in part_d.values())
    assert part_d["ki"][0] < part_d["ki"][1] + 0.1 and part_d["ki"][2] < 0.2, part_d
    assert "種類ごとの距離の平均（MIDI だけ／方式 C／自己再現）" in md
    assert reported < 0.7  # 合成音の v0 は、スネアの位置にハイハットを余分に出す（その分だけ遠い）


def test_level_off_needs_truth_hits_and_true_part_recordings(tmp_path):
    """強さの外れた打（打の大きさを、本当のパート別の録音での大きさと比べる）は、正解の打と、本当のパートの録音が、両方ある曲にだけ出る。
    パート別ステムだけの曲（区分 A の形。分離の道具の出力で、本当の大きさではない）と、正解だけの曲には、出ない。
    種類ごとの距離（MIDI だけ。本当のパートの録音が相手）も、同じ条件で出る。"""
    import json

    import soundfile as sf

    from drumeval import Hit
    from drumeval.labels import to_coarse

    sr, beat = 22050, 0.6
    rng = np.random.default_rng(1)
    truth = []
    for bar in range(8):
        t0 = 0.1 + bar * 4 * beat
        truth += [Hit(t0, "kick", int(rng.integers(60, 128))), Hit(t0 + 2 * beat, "kick", int(rng.integers(60, 128)))]
        truth += [Hit(t0 + beat, "snare", int(rng.integers(40, 128))), Hit(t0 + 3 * beat, "snare", int(rng.integers(40, 128)))]
        truth += [Hit(t0 + (k + 0.5) * beat, "hihat_closed", int(rng.integers(30, 128))) for k in range(4)]  # 裏拍（ほかの打と重ならない）
    truth.sort(key=lambda h: h.time)
    dur = max(h.time for h in truth) + 1.0
    n_truth = {c: sum(1 for h in truth if to_coarse(h.cls) == c) for c in ("kick", "snare", "hihat")}

    def make(song_id: str, with_truth: bool, with_parts: bool) -> None:
        song = tmp_path / "stems" / song_id
        song.mkdir(parents=True)
        mix = np.zeros(int(dur * sr))
        for cls, name in (("kick", "キック"), ("snare", "スネア"), ("hihat", "ハイハット")):
            part = render([h for h in truth if to_coarse(h.cls) == cls], sr=sr, duration=dur)
            if with_parts:
                sf.write(song / f"{name}.wav", (0.5 * part).astype(np.float32), sr)  # パートの録音の音量は、混ざった音と違っていてよい
            mix += part
        sf.write(song / "drums.wav", (mix + 1e-4 * rng.standard_normal(mix.size)).astype(np.float32), sr)
        if with_truth:
            save_hits_csv(truth, song / "hits.csv")

    make("s01", True, True)
    make("s02", True, False)
    make("s03", False, True)
    out, summary_path = tmp_path / "r.md", tmp_path / "r.json"
    script = Path(__file__).resolve().parents[1] / "run_eval.py"
    r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems"), "--parts", "nmfd-oracle", "--start", "0", "--out", str(out),
                        "--json", str(summary_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = out.read_text(encoding="utf-8").splitlines()
    heads = [h.strip() for h in lines[2].split("|")[1:-1]]
    head = "強さの外れた打（3 dB 超／6 dB 超／比べた打。本当のパートの録音がある標本だけ）"
    cells = {}
    for ln in lines[4:7]:
        row = dict(zip(heads, [v.strip() for v in ln.split("|")[1:-1]]))
        cells[row["曲ID"]] = row[head]
    assert cells["s02"] == "" and cells["s03"] == "", cells
    got = {t[:2]: tuple(int(v) for v in t[2:].split("/")) for t in cells["s01"].split()}
    assert set(got) == {"ki", "sn", "hi"}, cells
    for short, cls in (("ki", "kick"), ("sn", "snare"), ("hi", "hihat")):
        n3, n6, m = got[short]
        assert m == n_truth[cls] and n6 <= n3 <= 0.2 * m, (cls, got)  # 正解の打から始めた、重なりの無い合成の音では、ほとんど外れない
    line = next(ln for ln in lines if ln.startswith("- 強さの外れた打（全部の曲の合計。3 dB 超／6 dB 超／比べた打）: "))
    assert f"kick {got['ki'][0]}／{got['ki'][1]}／{got['ki'][2]}（" in line and "hihat " in line and "tom" not in line
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s["pooled_level_off"] == {cls: {"off3": got[short][0], "off6": got[short][1], "hits": got[short][2]}
                                     for short, cls in (("ki", "kick"), ("sn", "snare"), ("hi", "hihat"))}
    assert s["per_song"]["s01"]["level_off3_kick"] == got["ki"][0] / got["ki"][2] and s["counts"]["level_off3_kick"] == 1
    assert s["per_song"]["s01"]["level_off6_hihat"] == got["hi"][1] / got["hi"][2]
    assert not any(k.startswith("level_off") for sid in ("s02", "s03") for k in s["per_song"][sid])
    # 種類ごとの距離（本当のパートの録音が相手）: 同じ条件の曲にだけ出る。表、まとめの行、JSON が同じ値
    head_true = "種類ごとの距離（MIDI だけ。本当のパートの録音が相手。ある標本だけ）"
    cells_true = {}
    for ln in lines[4:7]:
        row = dict(zip(heads, [v.strip() for v in ln.split("|")[1:-1]]))
        cells_true[row["曲ID"]] = row[head_true]
    assert cells_true["s02"] == "" and cells_true["s03"] == "", cells_true
    got_true = {t[:2]: float(t[2:]) for t in cells_true["s01"].split()}
    assert set(got_true) == {"ki", "sn", "hi"}, cells_true
    for short, cls in (("ki", "kick"), ("sn", "snare"), ("hi", "hihat")):
        d_true, d_own = s["per_song"]["s01"][f"part_dist_true_{cls}"], s["per_song"]["s01"][f"part_dist_midi_{cls}"]
        assert abs(d_true - got_true[short]) < 0.006 and s["counts"][f"part_dist_true_{cls}"] == 1 and s["means"][f"part_dist_true_{cls}"] == d_true
        # 重なりの無い合成の音を、正解の打から分けると、パートの音は、本当の録音と、ほぼ同じ ＝ 2 つの相手での距離も、近い
        assert 0.0 < d_true < 3.0 and abs(d_true - d_own) < 0.5, (cls, d_true, d_own)
    assert not any(k.startswith("part_dist_true") for sid in ("s02", "s03") for k in s["per_song"][sid])
    line_true = next(ln for ln in lines if ln.startswith("- 種類ごとの距離の平均（MIDI だけ。本当のパートの録音が相手）: "))
    assert f"kick {s['means']['part_dist_true_kick']:.3f}（1 曲）" in line_true and "tom" not in line_true.split("。")[0]


def test_tom_at_kick_is_counted_from_the_hits_alone(tmp_path):
    """キックと同じ位置のタム（正解の要らない数）: タムの打のある曲にだけ出る。まとめの行は、全部の曲の合計と、割合の高い曲の名前。"""
    import json

    import soundfile as sf

    from drumeval import Hit

    sr, beat = 22050, 0.6
    rng = np.random.default_rng(2)

    def groove(bars: int) -> list[Hit]:
        hits = []
        for bar in range(bars):
            t0 = 0.1 + bar * 4 * beat
            hits += [Hit(t0, "kick", 110), Hit(t0 + 2 * beat, "kick", 100), Hit(t0 + beat, "snare", 105), Hit(t0 + 3 * beat, "snare", 95)]
            hits += [Hit(t0 + (k + 0.5) * beat, "hihat_closed", 80) for k in range(4)]
        return hits

    def make(song_id: str, toms: list[Hit]) -> None:
        song = tmp_path / "stems" / song_id
        song.mkdir(parents=True)
        hits = sorted(groove(8) + toms, key=lambda h: h.time)
        dur = max(h.time for h in hits) + 1.0
        x = render(hits, sr=sr, duration=dur)
        sf.write(song / "drums.wav", (x + 1e-4 * rng.standard_normal(x.size)).astype(np.float32), sr)
        save_hits_csv(hits, song / "hits.csv")

    def at(bar: int, beats: float) -> float:
        return 0.1 + (bar * 4 + beats) * beat

    # t01: ひとりのタム 6 打（16 分の裏。ほかの打と重ならない）と、キックと同時のタム 2 打
    make("t01", [Hit(at(b, 1.25), "tom_low", 100) for b in range(6)] + [Hit(at(6, 0.0), "tom_low", 100), Hit(at(7, 2.0), "tom_low", 100)])
    make("t02", [])  # タムが無い
    make("t03", [Hit(at(b, 0.0), "tom_low", 100) for b in range(5)])  # タムの全部が、キックと同時
    out, summary_path = tmp_path / "r.md", tmp_path / "r.json"
    script = Path(__file__).resolve().parents[1] / "run_eval.py"
    r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems"), "--parts", "nmfd-oracle", "--start", "0", "--out", str(out),
                        "--json", str(summary_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = out.read_text(encoding="utf-8").splitlines()
    heads = [h.strip() for h in lines[2].split("|")[1:-1]]
    cells = {}
    for ln in lines[4:7]:
        row = dict(zip(heads, [v.strip() for v in ln.split("|")[1:-1]]))
        cells[row["曲ID"]] = row["キックと同じ位置のタム／タムの打（MIDI にする打）"]
    assert cells == {"t01": "2/8", "t02": "", "t03": "5/5"}
    line = next(ln for ln in lines if ln.startswith("- キックと同じ位置のタム（MIDI にする打。"))
    assert ": 7／13（53.8%）。" in line
    assert "その 80% 以上が、キックと同じ位置の曲: t03（5／5）。" in line  # t01（2／8）は、入らない
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s["pooled_tom_at_kick"] == {"at_kick": 7, "hits": 13}
    assert s["per_song"]["t01"]["midi_tom_at_kick"] == 0.25 and s["per_song"]["t03"]["midi_tom_at_kick"] == 1.0
    assert "midi_tom_at_kick" not in s["per_song"]["t02"] and s["counts"]["midi_tom_at_kick"] == 2


def test_tom_at_kick_line_names_songs_with_a_high_share():
    """まとめの行: 合計と、タムが 5 打以上で、その 8 割以上がキックと同じ位置の曲。タムの打のある曲が無ければ、行を出さない。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_eval

    def row(song_id: str, n_at: int, n_tom: int) -> dict:
        return {"id": song_id, "midi_tom_at_kick": f"{n_at}/{n_tom}", "midi_tom_at_kick_values": [n_at, n_tom]}

    assert run_eval.tom_at_kick_line([]) is None
    assert run_eval.tom_at_kick_line([{"id": "a00"}]) is None
    line = run_eval.tom_at_kick_line([row("a01", 1, 8), row("a02", 4, 4), row("a03", 5, 5), row("a04", 4, 5), row("a05", 3, 5), {"id": "a06"}])
    assert "30 ms 以内" in line and ": 17／27（63.0%）。" in line
    # a02 は、タムが 4 打（5 打に満たない）、a05 は 6 割 → 入らない。a04 は、ちょうど 8 割 → 入る
    assert "タムが 5 打以上で、その 80% 以上が、キックと同じ位置の曲: a03（5／5）、a04（4／5）。打点だけで数える" in line
    assert "キックと同じ位置の曲: 無い。" in run_eval.tom_at_kick_line([row("a01", 1, 8), row("a02", 4, 4)])
    s = run_eval.summary([row("a01", 1, 8), row("a03", 5, 5), {"id": "a06"}])
    assert s["pooled_tom_at_kick"] == {"at_kick": 6, "hits": 13}
    assert s["per_song"]["a01"]["midi_tom_at_kick"] == 0.125 and "midi_tom_at_kick" not in s["per_song"]["a06"]
    assert s["means"]["midi_tom_at_kick"] == 0.5625 and s["counts"]["midi_tom_at_kick"] == 2
