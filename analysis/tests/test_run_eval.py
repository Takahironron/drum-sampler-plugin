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
    # 時刻の外れた打（MIDI にする打の時刻を、正解の時刻と比べる）: 正解の打がある曲（s01、s02）に出る。本当のパートの録音は、要らない。
    # 疑似正解の曲（s03。正解の時刻が粗い）には、出ない
    head_time = "時刻の外れた打（5 ms 超／10 ms 超／比べた打（その種類の、ずれの中央値 ms）。MIDI にする打。正解の打がある標本だけ）"
    cells_time = {}
    for ln in lines[4:7]:
        row = dict(zip(heads, [v.strip() for v in ln.split("|")[1:-1]]))
        cells_time[row["曲ID"]] = row[head_time]
    assert cells_time["s03"] == "" and cells_time["s01"] and cells_time["s02"], cells_time
    pooled = {cls: [0, 0, 0] for cls in ("kick", "snare", "hihat")}
    for sid in ("s01", "s02"):
        got_time = {}
        for t in cells_time[sid].split():
            counts, shift = t[2:].rstrip("）").split("（")
            got_time[t[:2]] = (*(int(v) for v in counts.split("/")), float(shift))
        assert set(got_time) == {"ki", "sn", "hi"}, cells_time
        for short, cls in (("ki", "kick"), ("sn", "snare"), ("hi", "hihat")):
            n5, n10, m, shift = got_time[short]
            # 正解の打点から始めた、重なりの無い合成の音では、どの打も、正解の近く（立ち上がりの頭）に置かれる
            assert m == n_truth[cls] and n10 <= n5 <= 0.1 * m and abs(shift) < 3.0, (sid, cls, got_time)
            assert abs(s["per_song"][sid][f"time_shift_ms_{cls}"] - shift) < 0.051
            assert s["per_song"][sid][f"time_off5_{cls}"] == n5 / m and s["per_song"][sid][f"time_off10_{cls}"] == n10 / m
            for k, n in enumerate((n5, n10, m)):
                pooled[cls][k] += n
    assert not any(k.startswith("time_") for k in s["per_song"]["s03"])
    for cls, (n5, n10, m) in pooled.items():
        v = s["pooled_time_off"][cls]
        assert (v["off5"], v["off10"], v["hits"], v["songs"], v["shifted_songs"]) == (n5, n10, m, 2, 0), (cls, v)
    assert set(s["pooled_time_off"]) == set(pooled) and s["counts"]["time_off5_kick"] == 2
    line_time = next(ln for ln in lines if ln.startswith("- 時刻の外れた打（全部の曲の合計。5 ms 超／10 ms 超／比べた打）: "))
    assert f"kick {pooled['kick'][0]}／{pooled['kick'][1]}／{pooled['kick'][2]}（" in line_time and "3 ms を超える曲が 0／2）" in line_time
    assert "tom" not in line_time.split("。MIDI にする打の時刻")[0]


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


def test_time_off_line_adds_up_songs_and_counts_shifted_songs():
    """まとめの行「時刻の外れた打」: 種類ごとに、曲をまたいで足した数と、一定のずれ（曲ごとの、差の中央値）が 3 ms を超える曲の数。
    正解の打のある曲が無ければ、行を出さない。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_eval

    def row(song_id: str, values: dict) -> dict:
        return {"id": song_id, "time_off_values": values}

    assert run_eval.time_off_line([]) is None and run_eval.time_off_line([{"id": "a00"}]) is None
    rows = [row("a01", {"kick": [0, 0, 50, 0.4], "hihat": [58, 56, 60, -12.6]}),
            row("a02", {"kick": [1, 0, 30, 1.2], "hihat": [2, 1, 40, -0.6], "tom": [3, 1, 6, 3.5]}),
            row("a03", {"kick": [0, 0, 20, -3.1]}),
            {"id": "a04"}]
    pooled = run_eval.pooled_time_off(rows)
    assert list(pooled) == ["kick", "hihat", "tom"]  # 種類は、決まった順（kick、snare、hihat、tom、cymbal）
    assert pooled["kick"] == {"off5": 1, "off10": 0, "hits": 100, "songs": 3, "shifted_songs": 1, "median_shift_ms": 0.4}
    assert pooled["hihat"] == {"off5": 60, "off10": 57, "hits": 100, "songs": 2, "shifted_songs": 1, "median_shift_ms": -6.6}
    assert pooled["tom"]["shifted_songs"] == 1 and pooled["tom"]["songs"] == 1
    line = run_eval.time_off_line(rows)
    assert line.startswith("- 時刻の外れた打（全部の曲の合計。5 ms 超／10 ms 超／比べた打）: kick 1／0／100（1.0%／0.0%。")
    assert "hihat 60／57／100（60.0%／57.0%。一定のずれは、曲の中央が -6.6 ms、3 ms を超える曲が 1／2）" in line
    s = run_eval.summary(rows)
    assert s["pooled_time_off"] == pooled
    assert s["per_song"]["a01"]["time_off5_hihat"] == 58 / 60 and s["per_song"]["a01"]["time_shift_ms_hihat"] == -12.6
    assert s["means"]["time_shift_ms_kick"] == (0.4 + 1.2 - 3.1) / 3 and s["counts"]["time_off10_tom"] == 1
    assert not any(k.startswith("time_") for k in s["per_song"]["a04"])


def test_rise_gap_line_counts_songs_without_truth():
    """まとめの行「立ち上がりの位置の、2 つの決め方の差」: 種類ごとに、差が 3 ms を超える曲の数と、差の中央値。正解の要らない数なので、
    正解の無い曲（区分 A）でも出る。ひな形のある曲が無ければ、行を出さない。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_eval

    assert run_eval.rise_gap_line([]) is None and run_eval.rise_gap_line([{"id": "a00"}]) is None
    rows = [{"id": "a01", "rise_gap_values": {"kick": 0.1, "snare": 0.4, "hihat": 12.5}},
            {"id": "a02", "rise_gap_values": {"kick": 0.3, "hihat": 2.9, "cymbal": -4.0}},
            {"id": "a03", "rise_gap_values": {"kick": 3.5, "hihat": 7.0}},
            {"id": "a04"}]
    pooled = run_eval.pooled_rise_gap(rows)
    assert list(pooled) == ["kick", "snare", "hihat", "cymbal"]  # 種類は、決まった順
    assert pooled["kick"] == {"songs": 3, "over3": 1, "median_ms": 0.3}
    assert pooled["hihat"] == {"songs": 3, "over3": 2, "median_ms": 7.0}
    assert pooled["cymbal"] == {"songs": 1, "over3": 1, "median_ms": -4.0}  # 向きによらず、絶対値で数える
    line = run_eval.rise_gap_line(rows)
    assert line.startswith("- 立ち上がりの位置の、2 つの決め方の差（種類ごと。差が 3 ms を超える曲／その種類のひな形がある曲（差の、曲の中央））: "
                           "kick 1／3（+0.3 ms）、snare 0／1（+0.4 ms）、hihat 2／3（+7.0 ms）、cymbal 1／1（-4.0 ms）。")
    assert "3 ms を超える曲と種類: a01（hi+12.5）、a02（cy-4.0）、a03（ki+3.5 hi+7.0）。" in line
    assert "3 ms を超える曲と種類: 無い。" in run_eval.rise_gap_line([{"id": "a05", "rise_gap_values": {"kick": 0.2}}])
    s = run_eval.summary(rows)
    assert s["pooled_rise_gap"] == pooled
    assert s["per_song"]["a01"]["rise_gap_ms_hihat"] == 12.5 and s["counts"]["rise_gap_ms_snare"] == 1
    assert not any(k.startswith("rise_gap") for k in s["per_song"]["a04"])


def test_hit_bands_lines_and_table_name_songs_that_lack_a_band():
    """「打の位置での、帯域の差」: まとめの行は、種類ごとの中央値と、−3 dB より下の曲・+3 dB より上の曲（足した差か、打ごとの差の
    中央値の、どちらかが外れた所を、両方の値つきで）。表は、曲 × 種類。値の無い帯域は「—」。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_eval

    assert run_eval.hit_bands_lines([]) == [] and run_eval.hit_bands_table([{"id": "a00"}]) == [] and run_eval.pooled_hit_bands([]) == {}

    def win(n, db, low=None, med=None):
        names = ["低", "中低", "中", "高", "超高"]
        return {"n": n, "db": dict(zip(names, db)), "med": dict(zip(names, med or db)), "low": dict(zip(names, low or [0.0] * len(db)))}

    # a04 のキックの頭: 「中低」は、足した差も、打ごとの差の中央値も負（どの打でも足りない）。「中」は、足した差だけが負（少しの
    # 大きい打で足りない）。a09 の「中」は、足した差は 0 で、打ごとの差の中央値だけが負（大きい打だけ、足りている）
    rows = [{"id": "a01", "hit_bands_values": {"kick": {"頭": win(40, [0.0, -0.5, -1.0, -2.0, -1.0], [0.0, 0.05, 0.1, 0.2, 0.25]),
                                                        "胴": win(40, [0.2, -0.2, -0.4, -1.0])},
                                               "snare": {"頭": win(30, [0.0, 0.0, -0.2, -0.6, -2.0])}}},
            {"id": "a04", "hit_bands_values": {"kick": {"頭": win(50, [-0.2, -4.5, -6.0, -3.5, -1.0], med=[-0.1, -4.0, -0.3, -3.5, -1.0]),
                                                        "胴": win(50, [0.0, -5.0, -2.0, -1.0])}}},
            {"id": "a09", "hit_bands_values": {"kick": {"頭": win(20, [0.2, 0.5, 0.0, -1.0, -3.0], med=[0.2, 0.5, -3.4, -1.0, -3.0])}}},
            {"id": "a10", "hit_bands_values": {"snare": {"頭": win(25, [3.0, 4.2, 0.0, 0.0, -2.0]), "尾": win(25, [6.5, 0.0, 0.0, 0.0, 0.0])}}},
            {"id": "a00"}]
    pooled = run_eval.pooled_hit_bands(rows)
    assert pooled["median"]["kick"]["head"] == {"low": 0.0, "lowmid": -0.5, "mid": -1.0, "high": -2.0, "air": -1.0}
    assert pooled["below"]["kick"]["head"] == {"low": 0, "lowmid": 1, "mid": 1, "high": 1, "air": 0}  # −3.0 ちょうどは、数えない
    assert pooled["above"]["kick"]["head"] == {"low": 0, "lowmid": 0, "mid": 0, "high": 0, "air": 0}
    assert pooled["above"]["snare"]["head"] == {"low": 0, "lowmid": 1, "mid": 0, "high": 0, "air": 0}  # +3.0 ちょうどは、数えない
    assert pooled["above"]["snare"]["tail"]["low"] == 1 and pooled["below"]["snare"]["tail"]["low"] == 0
    assert pooled["counts"]["kick"]["body"] == {"low": 2, "lowmid": 2, "mid": 2, "high": 2} and "tail" not in pooled["median"]["kick"]
    assert pooled["counts"]["snare"]["head"]["air"] == 2 and "hihat" not in pooled["median"]
    # 打ごとの差の中央値についても、同じ 3 つ
    assert pooled["hit_median"]["kick"]["head"] == {"low": 0.0, "lowmid": -0.5, "mid": -1.0, "high": -2.0, "air": -1.0}
    assert pooled["hit_below"]["kick"]["head"] == {"low": 0, "lowmid": 1, "mid": 1, "high": 1, "air": 0}  # 中は、a09（a04 は −0.3）
    assert pooled["hit_above"]["snare"]["head"]["lowmid"] == 1 and pooled["songs"]["a04"]["kick"]["head"]["med"]["mid"] == -0.3
    lines = run_eval.hit_bands_lines(rows)
    assert len(lines) == 3  # キック、スネア、読み方
    assert "**kick** の打の所" in lines[0] and "3 曲の中央値" in lines[0]
    assert "頭 +0.0／-0.5／-1.0／-2.0／-1.0、胴 +0.1／-2.6／-1.2／-1.0／—。打ごとの差の中央値では: 頭 +0.0／-0.5／-1.0／-2.0／-1.0、胴 " in lines[0]
    assert ("−3 dB より下の曲: a04（頭の中低 -4.5［打ごとの中央 -4.0］、頭の中 -6.0［打ごとの中央 -0.3］、頭の高 -3.5［打ごとの中央 -3.5］、"
            "胴の中低 -5.0［打ごとの中央 -5.0］）、a09（頭の中 +0.0［打ごとの中央 -3.4］）。+3 dB より上の曲: 無い。") in lines[0]
    assert "**snare** の打の所" in lines[1] and "2 曲の中央値" in lines[1]
    assert "−3 dB より下の曲: 無い。+3 dB より上の曲: a10（頭の中低 +4.2［打ごとの中央 +4.2］、尾の低 +6.5［打ごとの中央 +6.5］）。" in lines[1]
    assert "大きい打 2〜3 個で決まることがある" in lines[2]
    table = run_eval.hit_bands_table(rows)
    body = [line for line in table if line.startswith("| a")]
    assert [line.split("|")[1:3] for line in body] == [[" a01 ", " kick "], [" a01 ", " snare "], [" a04 ", " kick "], [" a09 ", " kick "],
                                                       [" a10 ", " snare "]]
    assert ("| a01 | kick | +0.0／-0.5／-1.0／-2.0／-1.0（打ごとの中央 +0.0／-0.5／-1.0／-2.0／-1.0。足りない打 0／5／10／20／25%。40 打） | "
            "+0.2／-0.2／-0.4／-1.0／—（打ごとの中央 +0.2／-0.2／-0.4／-1.0／—。足りない打 0／0／0／0／—%。40 打） |  |") in body
    s = run_eval.summary(rows)
    assert s["hit_bands"] == pooled and "a00" not in s["hit_bands"]["songs"]


def test_hit_bands_mono_rows_appear_only_for_a_wide_stereo_stem(tmp_path):
    """ステレオのステム（左右が違う音）では、「打の位置での、帯域の差」に、「再現がモノラルである分」の行が出る。左右が同じ
    2 チャンネルのステムには、出ない（モノラルのステムに出ないことは、`test_level_trim_option` の表の行で見ている）。"""
    import json

    import pytest
    import soundfile as sf
    from scipy.signal import butter, sosfilt

    from drumeval import Hit

    sr, beat = 22050, 0.5
    truth = sorted([Hit(0.1 + k * beat, "kick" if k % 2 == 0 else "snare", 100) for k in range(16)]
                   + [Hit(0.1 + (k + 0.5) * beat, "hihat_closed", 80) for k in range(16)], key=lambda h: h.time)
    x = render(truth, sr=sr, duration=max(h.time for h in truth) + 1.0)
    # 左右で逆の向きの、4 kHz より上の雑音（モノラルにすると、消える ＝ 解析に渡る音は、モノラルのステムと同じ）
    side = 0.05 * sosfilt(butter(4, 4000.0, btype="highpass", fs=sr, output="sos"), np.random.default_rng(0).standard_normal(x.size))
    stems = {"s01": np.stack([x + side, x - side], axis=1), "s02": np.stack([x, x], axis=1)}
    for name, y in stems.items():
        song = tmp_path / "stems" / name
        song.mkdir(parents=True)
        sf.write(song / "drums.wav", y.astype(np.float32), sr)
        save_hits_csv(truth, song / "hits.csv")
    script = Path(__file__).resolve().parents[1] / "run_eval.py"
    out, js = tmp_path / "mono.md", tmp_path / "mono.json"
    r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems"), "--parts", "nmfd-oracle", "--start", "0",
                        "--out", str(out), "--json", str(js)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    md = out.read_text(encoding="utf-8")
    lines = md.splitlines()
    table = [line for line in lines[lines.index(next(line for line in lines if line.startswith("## 打の位置での、帯域の差"))):] if line.startswith("| s0")]
    assert [line.split("|")[1:3] for line in table] == [
        [" s01 ", " kick "], [" s01 ", " kick（モノラルの分） "], [" s01 ", " snare "], [" s01 ", " snare（モノラルの分） "],
        [" s01 ", " hihat "], [" s01 ", " hihat（モノラルの分） "],
        [" s02 ", " kick "], [" s02 ", " snare "], [" s02 ", " hihat "]]
    assert sum("「再現」がモノラルである分" in line and "ステレオのステムの 1 曲の中央値" in line for line in lines) == 1
    assert sum(line.startswith("- 「（モノラルの分）」の行は") for line in lines) == 1
    hb = json.loads(js.read_text(encoding="utf-8"))["hit_bands"]
    assert set(hb["mono_songs"]) == {"s01"} and set(hb["mono_songs"]["s01"]) == {"kick", "snare", "hihat"}
    head = hb["mono_songs"]["s01"]["kick"]["head"]
    assert head["n"] == hb["songs"]["s01"]["kick"]["head"]["n"] == 8
    assert abs(head["db"]["low"]) < 0.05 and abs(head["db"]["lowmid"]) < 0.05  # 低い帯域は、左右で同じ
    assert head["db"]["high"] < -1.0  # 4 kHz より上は、左右で逆の向きの音の分だけ、モノラルで減る
    assert all(v <= 1e-9 for c in hb["mono_songs"]["s01"].values() for w in c.values() for v in w["db"].values())
    assert hb["mono_median"]["kick"]["head"] == head["db"]
    # 解析に渡る音は同じなので、モノラルどうしの差（再現 − 元）は、2 曲とも、ほぼ同じ
    for b, v in hb["songs"]["s01"]["kick"]["head"]["db"].items():
        assert hb["songs"]["s02"]["kick"]["head"]["db"][b] == pytest.approx(v, abs=0.2)


def test_onset_rule_option(tmp_path):
    """`--onset-rule`: 知らない書き方は、始める前に止まる。first-rise の回は、表の「パートの出どころ」に、決め方が出る。"""
    import soundfile as sf

    from drumeval import Hit

    script = Path(__file__).resolve().parents[1] / "run_eval.py"
    r = subprocess.run([sys.executable, str(script), str(tmp_path), "--onset-rule", "steepest"], capture_output=True, text=True)
    assert r.returncode == 2 and "--onset-rule" in r.stderr and "steepest" in r.stderr
    r = subprocess.run([sys.executable, str(script), str(tmp_path), "--onset-rule", "valley:0.2"], capture_output=True, text=True)
    assert r.returncode == 2

    sr, beat = 22050, 0.5
    truth = sorted([Hit(0.1 + k * beat, "kick" if k % 2 == 0 else "snare", 100) for k in range(16)]
                   + [Hit(0.1 + (k + 0.5) * beat, "hihat_closed", 80) for k in range(16)], key=lambda h: h.time)
    dur = max(h.time for h in truth) + 1.0
    song = tmp_path / "stems" / "s01"
    song.mkdir(parents=True)
    sf.write(song / "drums.wav", render(truth, sr=sr, duration=dur).astype(np.float32), sr)
    save_hits_csv(truth, song / "hits.csv")
    cells = {}
    for rule in ("valley", "first-rise", "first-rise:0.2"):
        out = tmp_path / f"{rule.replace(':', '_')}.md"
        r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems"), "--parts", "nmfd-oracle", "--start", "0", "--onset-rule", rule,
                            "--out", str(out)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        lines = out.read_text(encoding="utf-8").splitlines()
        heads = [h.strip() for h in lines[2].split("|")[1:-1]]
        cells[rule] = dict(zip(heads, [v.strip() for v in lines[4].split("|")[1:-1]]))
    assert cells["valley"]["パートの出どころ"] == "nmfd-oracle"  # 既定は、何も足さない（前の結果のファイルと、同じ書き方）
    assert cells["first-rise"]["パートの出どころ"] == "nmfd-oracle、立ち上がりの位置 first-rise"
    assert cells["first-rise:0.2"]["パートの出どころ"] == "nmfd-oracle、立ち上がりの位置 first-rise:0.2"
    head_time = next(h for h in cells["valley"] if h.startswith("時刻の外れた打"))
    assert cells["valley"][head_time] and cells["first-rise"][head_time]
    # 2 つの決め方の、位置の差（正解が要らない目安）は、どの決め方の回でも、同じ値（既定の割合の first-rise − valley）
    head_gap = next(h for h in cells["valley"] if h.startswith("立ち上がりの位置の、2 つの決め方の差"))
    assert cells["valley"][head_gap] and cells["valley"][head_gap] == cells["first-rise"][head_gap] == cells["first-rise:0.2"][head_gap]
    assert [c[:2] for c in cells["valley"][head_gap].split()] == ["ki", "sn", "hi"]


def test_level_trim_option(tmp_path):
    """`--level-trim`: 範囲の外の値と、パート分けをしない回では、始める前に止まる。付けた回は、表の「パートの出どころ」に出る。"""
    import soundfile as sf

    from drumeval import Hit

    script = Path(__file__).resolve().parents[1] / "run_eval.py"
    r = subprocess.run([sys.executable, str(script), str(tmp_path), "--parts", "nmfd-oracle", "--level-trim", "25"], capture_output=True, text=True)
    assert r.returncode == 2 and "--level-trim" in r.stderr
    r = subprocess.run([sys.executable, str(script), str(tmp_path), "--level-trim", "4"], capture_output=True, text=True)
    assert r.returncode == 2 and "--parts nmfd" in r.stderr

    sr, beat = 22050, 0.5
    truth = sorted([Hit(0.1 + k * beat, "kick" if k % 2 == 0 else "snare", 100) for k in range(16)]
                   + [Hit(0.1 + (k + 0.5) * beat, "hihat_closed", 80) for k in range(16)], key=lambda h: h.time)
    song = tmp_path / "stems" / "s01"
    song.mkdir(parents=True)
    sf.write(song / "drums.wav", render(truth, sr=sr, duration=max(h.time for h in truth) + 1.0).astype(np.float32), sr)
    save_hits_csv(truth, song / "hits.csv")
    out, js = tmp_path / "trim.md", tmp_path / "trim.json"
    r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems"), "--parts", "nmfd-oracle", "--start", "0", "--level-trim", "4",
                        "--out", str(out), "--json", str(js)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = out.read_text(encoding="utf-8").splitlines()
    heads = [h.strip() for h in lines[2].split("|")[1:-1]]
    cells = dict(zip(heads, [v.strip() for v in lines[4].split("|")[1:-1]]))
    assert cells["パートの出どころ"] == "nmfd-oracle、強さの区間の終わり −4 ms"
    # 正解の要らない数「次の打の頭で、大きさが決まる打」（`extract.level_tail_hits`）: 表の欄、まとめの行、JSON に出る
    tail = cells["次の打の頭で、大きさが決まる打／比べた打（MIDI にする打。種類別。正解が要らない）"].split()
    assert [t[:2] for t in tail] == ["ki", "sn", "hi"] and all(int(t[2:].split("/")[0]) <= int(t.split("/")[1]) for t in tail)
    assert sum(line.startswith("- 次の打の頭で、大きさが決まる打") for line in lines) == 1
    import json

    summary = json.loads(js.read_text(encoding="utf-8"))
    assert set(summary["pooled_level_tail"]) == {"kick", "snare", "hihat"}
    assert all(v["hits"] > 0 and 0 <= v["tail"] <= v["hits"] for v in summary["pooled_level_tail"].values())
    assert {"level_tail_kick", "level_tail_snare", "level_tail_hihat"} <= set(summary["per_song"]["s01"])
    # 正解の要らない数「打の位置での、帯域の差」（`metrics.hit_band_balance_db`）: 曲 × 種類の表、種類ごとのまとめの行、JSON に出る
    start = lines.index("## 打の位置での、帯域の差（MIDI だけで鳴らす − 元、dB。MIDI にする打の位置。正解が要らない）")
    table = [[v.strip() for v in line.split("|")[1:-1]] for line in lines[start + 4 : start + 7]]
    assert [row[:2] for row in table] == [["s01", "kick"], ["s01", "snare"], ["s01", "hihat"]]
    assert all("打）" in row[2] and "%。" in row[2] for row in table)  # 頭の窓は、どの種類にも出る
    assert sum(line.startswith("- 打の位置での、帯域の差（**") for line in lines) == 3
    hb = summary["hit_bands"]
    assert set(hb["songs"]["s01"]) == {"kick", "snare", "hihat"}
    head = hb["songs"]["s01"]["kick"]["head"]
    assert head["n"] == 8 and set(head["db"]) <= {"low", "lowmid", "mid", "high", "air"} and "low" in head["db"]
    assert all(0.0 <= v <= 1.0 for v in head["low"].values())
    assert abs(hb["median"]["kick"]["head"]["low"] - head["db"]["low"]) < 1e-9 and hb["counts"]["kick"]["head"]["low"] == 1
    assert not any(k.startswith("hit_bands") for k in summary["means"])  # 数が多いので、平均の表には入れない


def test_match_timbre_option(tmp_path):
    """`--match-timbre`: 打の強さだけを、少し動かして、音色の合うキットの音に当てる。後の半分だけスネアが響く曲で、距離が下がる。時刻・種類・
    キット・「代表 48 音」の値は、付けない回と同じ。範囲の外の値、パート分けをしない回、`--kit-styles` と一緒のときは、始める前に止まる。"""
    import json

    import soundfile as sf

    from drumeval import Hit

    script = Path(__file__).resolve().parents[1] / "run_eval.py"
    for extra in (["--parts", "nmfd-oracle", "--match-timbre", "9"], ["--match-timbre", "2"],
                  ["--parts", "nmfd-oracle", "--match-timbre", "2", "--kit-styles", "hihat"]):
        r = subprocess.run([sys.executable, str(script), str(tmp_path), *extra], capture_output=True, text=True)
        assert r.returncode == 2 and "--match-timbre" in r.stderr, extra

    sr, beat = 22050, 0.5
    rng = np.random.default_rng(0)
    truth = sorted([Hit(0.1 + k * beat, "kick" if k % 4 == 0 else "snare", int(rng.integers(60, 128))) for k in range(80)], key=lambda h: h.time)
    end = max(h.time for h in truth) + 1.0
    x = render(truth, sr=sr, duration=end)
    m = int(0.45 * sr)
    ring = np.random.default_rng(1).standard_normal(m) * np.exp(-np.arange(m) / (0.25 * sr))
    for h in truth:
        if h.cls == "snare" and h.time >= end / 2:
            i = int(h.time * sr)
            x[i : i + m] += 0.08 * h.velocity / 127 * ring[: x.size - i]
    song = tmp_path / "stems" / "s01"
    song.mkdir(parents=True)
    sf.write(song / "drums.wav", x.astype(np.float32), sr)
    save_hits_csv(truth, song / "hits.csv")
    cells, summary, lines = {}, {}, {}
    for db in ("0", "2"):
        out, js = tmp_path / f"t{db}.md", tmp_path / f"t{db}.json"
        r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems"), "--parts", "nmfd-oracle", "--start", "0", "--match-timbre", db,
                            "--out", str(out), "--json", str(js)], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        lines[db] = out.read_text(encoding="utf-8").splitlines()
        cells[db] = dict(zip([h.strip() for h in lines[db][2].split("|")[1:-1]], [v.strip() for v in lines[db][4].split("|")[1:-1]]))
        summary[db] = json.loads(js.read_text(encoding="utf-8"))
    assert cells["0"]["パートの出どころ"] == "nmfd-oracle" and cells["2"]["パートの出どころ"] == "nmfd-oracle、音色の合う音 ±2 dB"
    assert float(cells["2"]["STFT（MIDI だけで鳴らす）"]) < float(cells["0"]["STFT（MIDI だけで鳴らす）"])
    for same in ("STFT（MIDI だけ、代表 48 音）", "音の数（MIDI 用のキット）", "推定の打（種類別）"):
        assert cells["2"][same] == cells["0"][same], same
    head = "音色で、強さを動かした打（--match-timbre。種類ごとの 動かした打/打）"
    assert cells["0"][head] in ("", "—", "-") and cells["2"][head].split()[-1].startswith("sn")
    tot = summary["2"]["pooled_timbre"]
    assert summary["0"]["pooled_timbre"] == {} and tot["snare"]["hits"] == 60 and 10 <= tot["snare"]["moved"] <= 60
    assert 0.0 < tot["snare"]["sum_db"] / tot["snare"]["moved"] <= 2.3
    assert sum(line.startswith("- **音色の合う音に当てる試し") for line in lines["2"]) == 1
    assert not any("--match-timbre" in line and line.startswith("- ") for line in lines["0"])


def test_open_hihat_outcomes_in_table_summary_and_json(tmp_path):
    """正解のオープンのハイハットの位置に、採譜が出したもの（`metrics.open_hihat_outcomes`）: 表の欄、まとめの行、JSON。オープンの
    ハイハットの無い曲には、出ない。採譜の打（モデルの出力そのまま）と、MIDI にする打の、両方で数える。"""
    import json

    import soundfile as sf

    from drumeval import Hit

    sr, beat = 22050, 0.6
    rng = np.random.default_rng(3)

    def at(bar: int, beats: float) -> float:
        return 0.1 + (bar * 4 + beats) * beat

    def groove(bars: int, open_bars: tuple[int, ...], run_bars: tuple[int, ...] = ()) -> list[Hit]:
        """`open_bars` の小節は、1.5 拍目がオープン。`run_bars` の小節は、1.5 拍目と 2.5 拍目がオープン（続けて叩く）。"""
        hits = []
        for bar in range(bars):
            hits += [Hit(at(bar, 0), "kick", 110), Hit(at(bar, 2), "kick", 100), Hit(at(bar, 1), "snare", 105), Hit(at(bar, 3), "snare", 95)]
            is_open = [(bar in open_bars and k == 1) or (bar in run_bars and k in (1, 2)) for k in range(4)]
            hits += [Hit(at(bar, k + 0.5), "hihat_open" if is_open[k] else "hihat_closed", 80) for k in range(4)]
        return hits

    def make(song_id: str, truth: list[Hit], est: list[Hit]) -> None:
        song = tmp_path / "stems" / song_id
        song.mkdir(parents=True)
        x = render(truth, sr=sr, duration=max(h.time for h in truth) + 1.0)
        sf.write(song / "drums.wav", (x + 1e-4 * rng.standard_normal(x.size)).astype(np.float32), sr)
        save_hits_csv(sorted(truth, key=lambda h: h.time), song / "hits.csv")
        (tmp_path / "est").mkdir(exist_ok=True)
        save_hits_csv(sorted(est, key=lambda h: h.time), tmp_path / "est" / f"{song_id}.csv")

    # o01: 小節 0〜3 の 1.5 拍目が、オープンのハイハット。採譜は、そこに、ハイハットだけ／ハイハットとシンバル／シンバルだけ／何も無い。
    # 小節 5 は、1.5 拍目と 2.5 拍目がオープン（2.5 拍目が「続けて叩かれる打」）。採譜は、ハイハットと、シンバルだけ
    truth = groove(8, (0, 1, 2, 3), run_bars=(5,))
    est = [h for h in truth if h.cls != "hihat_open"]
    est += [Hit(at(0, 1.5), "hihat_closed", 80), Hit(at(1, 1.5), "hihat_closed", 80), Hit(at(1, 1.5) + 0.01, "crash", 80), Hit(at(2, 1.5), "crash", 80)]
    est += [Hit(at(5, 1.5), "hihat_closed", 80), Hit(at(5, 2.5), "crash", 80)]
    make("o01", truth, est)
    # オープンのハイハットが無い: クローズの位置のシンバルは、数えない。小節 2・4・6 の頭がクラッシュで、採譜は、シンバル／ハイハットだけ／何も無い
    make("o02", groove(8, ()) + [Hit(at(bar, 0), "crash", 100) for bar in (2, 4, 6)],
         groove(8, ()) + [Hit(at(0, 1.5), "crash", 80), Hit(at(2, 0), "crash", 80), Hit(at(4, 0), "hihat_closed", 80)])
    out, summary_path = tmp_path / "r.md", tmp_path / "r.json"
    script = Path(__file__).resolve().parents[1] / "run_eval.py"
    r = subprocess.run([sys.executable, str(script), str(tmp_path / "stems"), "--est-dir", str(tmp_path / "est"), "--parts", "nmfd", "--start", "0",
                        "--out", str(out), "--json", str(summary_path)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    lines = out.read_text(encoding="utf-8").splitlines()
    heads = [h.strip() for h in lines[2].split("|")[1:-1]]
    col_est = "正解のオープンのハイハットの位置に出た打（ハイハットだけ/両方/シンバルだけ/無い。採譜の打）"
    col_midi = "正解のオープンのハイハットの位置に出た打（同じ順。MIDI にする打）"
    cells, crash_cells = {}, {}
    for ln in lines[4:6]:
        row = dict(zip(heads, [v.strip() for v in ln.split("|")[1:-1]]))
        cells[row["曲ID"]] = (row[col_est], row[col_midi])
        crash_cells[row["曲ID"]] = (row["正解のクラッシュ系の位置に出た打（シンバル/ハイハットだけ/どちらも無い。採譜の打）"],
                                   row["正解のクラッシュ系の位置に出た打（同じ順。MIDI にする打）"])
    assert cells["o01"][0] == "2/1/2/1" and cells["o02"] == ("", "")
    assert crash_cells["o01"] == ("", "") and crash_cells["o02"][0] == "1/1/1"
    crash_midi = [int(v) for v in crash_cells["o02"][1].split("/")]
    assert len(crash_midi) == 3 and sum(crash_midi) == 3
    midi = [int(v) for v in cells["o01"][1].split("/")]
    assert len(midi) == 4 and sum(midi) == 6  # MIDI にする打は、合わせ直しと、音の無い打の除外の後（数は、同じ 6 打を分ける）
    line = next(ln for ln in lines if ln.startswith("- 正解のオープンのハイハットの位置（50 ms 以内）に、採譜が出したもの"))
    assert ("採譜の打 ＝ ハイハットだけ 2、ハイハットとシンバルの両方 1、シンバルだけ 2、どちらも無い 1（6 打。シンバルが出た打 3／6 ＝ 50.0%）、"
            "うち、続けて叩かれる打 ＝ ハイハットだけ 0、両方 0、シンバルだけ 1、どちらも無い 0（1 打）。MIDI にする打 ＝ ハイハットだけ ") in line
    assert "。MIDI にする打 ＝ ハイハットだけ " in line
    line = next(ln for ln in lines if ln.startswith("- 正解のクラッシュ系の打（crash・splash・china）の位置（50 ms 以内）に、採譜が出したもの"))
    assert "採譜の打 ＝ シンバル 1、ハイハットだけ 1、どちらも無い 1（3 打。シンバルが出た打 33.3%）。MIDI にする打 ＝ シンバル " in line
    s = json.loads(summary_path.read_text(encoding="utf-8"))
    assert s["pooled_crash"] == {"hits": 3, "cymbal": 1, "hihat": 1, "none": 1}
    assert s["pooled_midi_crash"] == dict(zip(("hits", "cymbal", "hihat", "none"), [3, *crash_midi]))
    assert s["per_song"]["o02"]["crash_cymbal"] == 1 / 3 and "crash_cymbal" not in s["per_song"]["o01"] and s["counts"]["crash_cymbal"] == 1
    assert s["pooled_open_hihat"] == {"hits": 6, "hihat": 2, "both": 1, "cymbal": 2, "none": 1}
    assert s["pooled_midi_open_hihat"] == dict(zip(("hits", "hihat", "both", "cymbal", "none"), [6, *midi]))
    assert s["pooled_open_hihat_run"] == {"hits": 1, "hihat": 0, "both": 0, "cymbal": 1, "none": 0} and s["pooled_midi_open_hihat_run"]["hits"] == 1
    assert s["per_song"]["o01"]["open_hihat_cymbal"] == 0.5 and "open_hihat_cymbal" not in s["per_song"]["o02"]
    assert s["per_song"]["o01"]["open_hihat_run_hihat"] == 0.0 and "open_hihat_run_hihat" not in s["per_song"]["o02"]
    assert s["per_song"]["o01"]["midi_open_hihat_cymbal"] == (midi[1] + midi[2]) / 6 and s["counts"]["open_hihat_cymbal"] == 1


def test_crash_line_is_left_out_without_crashes():
    """まとめの行「正解のクラッシュ系の位置」: 数える打のある曲が無ければ、出さない。MIDI にする打の数が無い回は、採譜の打だけ。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_eval

    def values(cymbal: int, hihat: int, none: int) -> dict:
        return {"hits": cymbal + hihat + none, "cymbal": cymbal, "hihat": hihat, "none": none}

    assert run_eval.crash_line([]) is None and run_eval.crash_line([{"id": "a00"}]) is None and run_eval.pooled_crash([{"id": "a00"}]) == {}
    rows = [{"id": "a01", "crash_values": values(5, 1, 2)}, {"id": "a02", "crash_values": values(3, 0, 1)}, {"id": "a03"}]
    line = run_eval.crash_line(rows)
    assert "採譜の打 ＝ シンバル 8、ハイハットだけ 1、どちらも無い 3（12 打。シンバルが出た打 66.7%）" in line and "MIDI にする打 ＝" not in line
    rows[0]["midi_crash_values"] = values(4, 2, 2)
    assert "。MIDI にする打 ＝ シンバル 4、ハイハットだけ 2、どちらも無い 2（8 打。シンバルが出た打 50.0%）" in run_eval.crash_line(rows)
    s = run_eval.summary(rows)
    assert s["pooled_crash"] == values(8, 1, 3) and s["pooled_midi_crash"] == values(4, 2, 2)
    assert s["per_song"]["a01"]["crash_cymbal"] == 5 / 8 and s["per_song"]["a01"]["midi_crash_cymbal"] == 0.5 and "crash_cymbal" not in s["per_song"]["a03"]


def test_open_hihat_line_is_left_out_without_open_hihats():
    """まとめの行: 数える打のある曲が無ければ、行を出さない。MIDI にする打の数が無い回（`--parts nmfd` でない回）は、採譜の打だけ。"""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import run_eval

    def values(hihat: int, both: int, cymbal: int, none: int) -> dict:
        return {"hits": hihat + both + cymbal + none, "hihat": hihat, "both": both, "cymbal": cymbal, "none": none}

    assert run_eval.open_hihat_line([]) is None and run_eval.open_hihat_line([{"id": "a00"}]) is None
    assert run_eval.pooled_open_hihat([{"id": "a00"}]) == {}
    rows = [{"id": "a01", "open_hihat_values": values(5, 2, 1, 2)}, {"id": "a02", "open_hihat_values": values(3, 0, 0, 0)}, {"id": "a03"}]
    line = run_eval.open_hihat_line(rows)
    assert "採譜の打 ＝ ハイハットだけ 8、ハイハットとシンバルの両方 2、シンバルだけ 1、どちらも無い 2（13 打。シンバルが出た打 3／13 ＝ 23.1%）。採譜が、" in line
    assert "MIDI にする打 ＝" not in line
    rows[0]["midi_open_hihat_values"] = values(6, 2, 1, 1)
    assert "。MIDI にする打 ＝ ハイハットだけ 6、ハイハットとシンバルの両方 2、シンバルだけ 1、どちらも無い 1（10 打。" in run_eval.open_hihat_line(rows)
    # 続けて叩かれる打の数がある曲があれば、「うち、…」が付く（採譜の打と、MIDI にする打の、それぞれに）
    assert "うち、続けて叩かれる打" not in run_eval.open_hihat_line(rows)
    rows[0]["open_hihat_run_values"] = values(1, 0, 1, 1)
    line = run_eval.open_hihat_line(rows)
    assert "＝ 23.1%）、うち、続けて叩かれる打 ＝ ハイハットだけ 1、両方 0、シンバルだけ 1、どちらも無い 1（3 打）。MIDI にする打 ＝ ハイハットだけ 6、" in line
    assert line.count("うち、続けて叩かれる打") == 1
    s = run_eval.summary(rows)
    assert s["pooled_open_hihat"] == values(8, 2, 1, 2) and s["pooled_midi_open_hihat"] == values(6, 2, 1, 1)
    assert s["pooled_open_hihat_run"] == values(1, 0, 1, 1) and s["pooled_midi_open_hihat_run"] == {}
    assert s["per_song"]["a01"]["open_hihat_run_hihat"] == 1 / 3 and "open_hihat_run_hihat" not in s["per_song"]["a02"]
    assert s["per_song"]["a01"]["open_hihat_cymbal"] == 0.3 and s["per_song"]["a02"]["open_hihat_cymbal"] == 0.0
    assert "open_hihat_cymbal" not in s["per_song"]["a03"] and s["means"]["open_hihat_cymbal"] == 0.15
