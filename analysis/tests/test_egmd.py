"""E-GMD と同じ配置の小さな偽データで、読み込み → 学習 → ONNX → 評価 の通しを確かめる。torch が無ければ飛ばす。"""

import contextlib
import csv
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("onnxruntime")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import Hit  # noqa: E402
from drumeval.egmd import EGMDChunks, augment, collect_bleed_files, estimate_offset, load_audio, read_index  # noqa: E402
from drumeval.features import THRESHOLD_GRID, FeatureConfig  # noqa: E402
from drumeval.synth import render  # noqa: E402
from make_eval_midi import STYLES, build_song  # noqa: E402


def _fake_egmd(root: Path, n: int = 4, seconds: float = 12.0) -> None:
    import mido
    import soundfile as sf

    root.mkdir(parents=True)
    rows = []
    for i in range(n):
        style = STYLES[i % len(STYLES)]
        mid, _ = build_song(style, np.random.default_rng(i))
        d = root / "drummer1" / f"session{i}"
        d.mkdir(parents=True, exist_ok=True)
        midi_path = d / f"{i}.mid"
        mid.save(str(midi_path))
        # MIDI → 打点 → 合成音（44.1 kHz ステレオ、先頭 seconds 秒）
        hits = []
        t = 0.0
        for msg in mido.MidiFile(str(midi_path)):
            t += msg.time
            if msg.type == "note_on" and msg.channel == 9 and msg.velocity > 0 and t < seconds:
                from drumeval.labels import GM_DRUM_MAP

                if msg.note in GM_DRUM_MAP:
                    hits.append(Hit(t, GM_DRUM_MAP[msg.note], msg.velocity))
        x = render(hits, sr=44100, duration=seconds)
        sf.write(d / f"{i}.wav", np.stack([x, x], 1).astype(np.float32), 44100, subtype="PCM_24")
        rows.append({"drummer": "drummer1", "session": f"session{i}", "id": str(i), "style": style.name, "bpm": style.bpm,
                     "beat_type": "beat", "time_signature": "4-4", "midi_filename": f"drummer1/session{i}/{i}.mid",
                     "audio_filename": f"drummer1/session{i}/{i}.wav", "duration": seconds,
                     "split": "train" if i < n - 1 else "validation", "kit_name": f"kit{i % 2}"})
    with open(root / "e-gmd-v1.0.0.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def test_index_audio_and_chunks(tmp_path):
    root = tmp_path / "e-gmd"
    _fake_egmd(root)
    tracks = read_index(root)
    assert len(tracks) == 4 and sum(t.split == "train" for t in tracks) == 3
    cfg = FeatureConfig()
    x = load_audio(tracks[0].audio, cfg.sr, 1.0, 2.0)
    assert x.ndim == 1 and abs(x.size - 2.0 * cfg.sr) <= 2
    ds = EGMDChunks(tracks[:3], cfg, chunk_sec=4.0, chunks_per_track=2, do_augment=True)
    assert len(ds) == 6
    feat, y = ds[0]
    assert feat.shape[1] == cfg.n_mels and y.shape == (feat.shape[0], 5)
    assert y.sum() > 0
    # 音声と MIDI のずれは小さい
    hits = ds.hits_of(tracks[0])
    off = estimate_offset(load_audio(tracks[0].audio, cfg.sr, 0.0, 10.0), cfg.sr, hits, cfg)
    assert abs(off) <= 0.02


def test_augment_and_bleed(tmp_path):
    import soundfile as sf

    bleed_dir = tmp_path / "stems" / "a01"
    bleed_dir.mkdir(parents=True)
    sr = 22050
    sf.write(bleed_dir / "ベース.wav", (0.3 * np.sin(2 * np.pi * 55 * np.arange(sr * 3) / sr)).astype(np.float32), sr)
    sf.write(bleed_dir / "drum.wav", np.zeros(sr, dtype=np.float32), sr)
    files = collect_bleed_files(tmp_path / "stems")
    assert [f.name for f in files] == ["ベース.wav"]
    x = render([Hit(0.1, "kick", 100), Hit(0.6, "snare", 100)], sr=sr, duration=2.0)
    y = augment(x, sr, np.random.default_rng(3), files)
    assert y.shape == x.shape and np.max(np.abs(y)) <= 1.0 and not np.allclose(x, y)
    # 乱数をたくさん回しても落ちない（ローパスのカットオフがナイキストを超えて止まった不具合の再発防止）
    for seed in range(300):
        y = augment(x, sr, np.random.default_rng(seed), files)
        assert np.all(np.isfinite(y))


def test_train_egmd_and_eval(tmp_path):
    import json

    root = tmp_path / "e-gmd"
    _fake_egmd(root)
    # 自作の合成音のにじみ（製品に入れるモデルの作り方）と、正解の時刻のずれの一覧
    bleed = tmp_path / "bleed_synth"
    tools = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(tools / "make_bleed_set.py"), str(bleed), "--minutes", "0.5", "--seconds", "10"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run([sys.executable, str(tools / "egmd_offsets.py"), str(root), "--workers", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert (root / "label_offsets.csv").exists()
    out = tmp_path / "m.onnx"
    script = tools / "train_transcriber.py"
    r = subprocess.run([sys.executable, str(script), "--egmd", str(root), "--bleed-dir", str(bleed), "--epochs", "1", "--batch", "2", "--seconds", "3",
                        "--chunks-per-track", "1", "--workers", "0", "--hidden", "16", "--val-tracks", "1", "--val-seconds", "5",
                        "--max-tracks", "3", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert out.exists() and out.with_suffix(".json").exists() and out.with_suffix(".pt").exists()
    assert "E-GMD: 学習 3 本" in r.stdout and "にじみ用の音声 3 本" in r.stdout and "正解の時刻のずれの補正" in r.stdout
    meta = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["bleed_dir"] == str(bleed) and meta["bleed_files"] == 3 and meta["label_offsets_corrected"] == 0  # 合成の擬似データはずれていない
    ev = tools / "eval_egmd.py"
    r = subprocess.run([sys.executable, str(ev), str(out), str(root), "--split", "validation", "--seconds", "5", "--check-offset"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "M0-1" in r.stdout and "ずれの見積もり" in r.stdout and "正解の時刻のずれ: " in r.stdout
    # 曲ごとの平均（打の無い曲を 1 と数える）とは別に、打をまとめた値と、ずれの大きさで分けた M0-1 も出す
    assert "打をまとめた値" in r.stdout and "まとめた M0-1" in r.stdout and "打のある曲" in r.stdout
    assert "10 ms 以上の曲の M0-1" in r.stdout
    r = subprocess.run([sys.executable, str(ev), str(out), str(root), "--split", "validation", "--seconds", "5", "--worst", "1", "--sweep"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "M0-1 の低い曲（下位 1）" in r.stdout and "ずれ " in r.stdout
    # しきい値ごとの F は、曲ごとの平均と、打をまとめた値（P／R つき）の両方。まとめた値が最も高いしきい値も出す
    assert "しきい値ごとの F（曲ごとの平均）" in r.stdout and "しきい値ごとの F（打をまとめた値" in r.stdout
    assert "打をまとめた値が最も高いしきい値: kick " in r.stdout and "今のモデルの設定" in r.stdout
    r = subprocess.run([sys.executable, str(ev), str(out), str(root), "--split", "validation", "--seconds", "5", "--no-label-offsets"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "直さない（--no-label-offsets）" in r.stdout

    # しきい値は検証の分割で選んで、モデルの設定に書く。test の分割では書かない。学習で選んだ値は残す（2 回書いても、最初の値のまま）
    trained = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["thresholds"]
    r = subprocess.run([sys.executable, str(ev), str(out), str(root), "--split", "test", "--seconds", "5", "--write-thresholds"], capture_output=True, text=True)
    assert r.returncode == 2 and "--split validation で使う" in r.stderr
    assert json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))["thresholds"] == trained
    for _ in range(2):
        r = subprocess.run([sys.executable, str(ev), str(out), str(root), "--split", "validation", "--seconds", "5", "--write-thresholds"],
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        assert "しきい値ごとの F（打をまとめた値" in r.stdout and "モデルの設定（" in r.stdout and "thresholds_trained に残した" in r.stdout, r.stdout
    meta = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["thresholds_trained"] == trained
    assert meta["thresholds_chosen_on"]["split"] == "validation" and meta["thresholds_chosen_on"]["tracks"] == 1
    assert set(meta["thresholds"]) == set(meta["classes"]) and all(t in THRESHOLD_GRID for t in meta["thresholds"].values())
    from drumeval.infer import load_meta

    assert load_meta(out)[2] == meta["thresholds"]  # 採譜（Python。C++ も同じ項目を読む）は、書いた値を使う
    assert meta["thresholds_chosen_on"]["input_level"] == "none"  # 選んだときの入力の音量（このモデルの json には input_level が無い）
    # モデルの json に input_level があれば、採点も、しきい値を選ぶのも、その音量にそろえて行う（プラグインと同じ条件）
    meta["input_level"] = {"stat": "peak", "dbfs": -15.0}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    r = subprocess.run([sys.executable, str(ev), str(out), str(root), "--split", "validation", "--seconds", "5", "--write-thresholds"], capture_output=True, text=True)
    assert r.returncode == 0 and "入力の音量を peak:-15 にそろえた（モデルの json）" in r.stdout, r.stdout + r.stderr
    meta = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["thresholds_chosen_on"]["input_level"] == "peak:-15" and meta["input_level"] == {"stat": "peak", "dbfs": -15.0}
    r = subprocess.run([sys.executable, str(ev), str(out), str(root), "--split", "validation", "--seconds", "5", "--input-level", "none"], capture_output=True, text=True)
    assert r.returncode == 0 and "入力の音量はそろえない（--input-level none。モデルの json は peak:-15）" in r.stdout, r.stdout + r.stderr


def test_tracks_with_uncertain_label_times_are_not_used(tmp_path):
    """ずれの一覧で正解の時刻が確かでないトラック（drumeval.egmd.check_offsets）は、学習にも採点にも使わない。"""
    import json

    root = tmp_path / "egmd"
    _fake_egmd(root)
    tools = Path(__file__).resolve().parents[1]
    r = subprocess.run([sys.executable, str(tools / "egmd_offsets.py"), str(root), "--workers", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "学習と採点に使わないもの 0 本" in r.stdout
    path = root / "label_offsets.csv"
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:  # train の 1 本を、山がはっきりしないことにする
        if row["midi_filename"] == "drummer1/session0/0.mid":
            row["sharpness"] = "1.1"
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    r = subprocess.run([sys.executable, str(tools / "egmd_offsets.py"), str(root), "--workers", "1"], capture_output=True, text=True)
    assert r.returncode == 0 and "学習と採点に使わないもの 1 本（25.0%）: 山がはっきりしない 1" in r.stdout, r.stdout

    out = tmp_path / "m.onnx"
    r = subprocess.run([sys.executable, str(tools / "train_transcriber.py"), "--egmd", str(root), "--epochs", "1", "--batch", "2", "--seconds", "3",
                        "--chunks-per-track", "1", "--workers", "0", "--hidden", "16", "--val-tracks", "1", "--val-seconds", "5",
                        "--max-tracks", "3", "--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "正解の時刻が確かでないので使わない: train と検証の分割の 1 本（山がはっきりしない 1）" in r.stdout and "E-GMD: 学習 2 本" in r.stdout, r.stdout
    meta = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["label_offsets_excluded"] == 1 and meta["egmd_note_map"] == "54=hihat, 56=cymbal"
    assert meta["label_head_ramp_ms"] == 100.0  # 音の頭の打の読み方（2026-12-20 から。v6 までの json には無い）

    r = subprocess.run([sys.executable, str(tools / "eval_egmd.py"), str(out), str(root), "--split", "train", "--seconds", "5"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "正解の時刻が確かでないので採点しない: 1 本（山がはっきりしない 1）: drummer1/session0/0.mid" in r.stdout and "train 分割 2 本" in r.stdout, r.stdout


def test_training_stops_when_label_offsets_are_only_partly_measured(tmp_path):
    """ずれの一覧が途中まで（例: test 分割だけ測った）か、無いとき、学習を始めない（測っていないトラックはずれたラベルのままになる）。"""
    root = tmp_path / "egmd"
    _fake_egmd(root)
    tools = Path(__file__).resolve().parents[1]
    out = tmp_path / "m.onnx"
    train = [sys.executable, str(tools / "train_transcriber.py"), "--egmd", str(root), "--epochs", "1", "--batch", "2", "--seconds", "3",
             "--chunks-per-track", "1", "--workers", "0", "--hidden", "16", "--val-tracks", "1", "--val-seconds", "5", "--max-tracks", "3", "--out", str(out)]

    r = subprocess.run(train, capture_output=True, text=True)  # 一覧が無い
    assert r.returncode == 1 and "まだ測っていない" in r.stderr and "egmd_offsets.py" in r.stderr and not out.exists()

    r = subprocess.run([sys.executable, str(tools / "egmd_offsets.py"), str(root), "--workers", "1", "--max-tracks", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    r = subprocess.run(train, capture_output=True, text=True)  # 1 本だけ測った
    assert r.returncode == 1 and "まだ測っていない" in r.stderr and not out.exists()

    r = subprocess.run(train + ["--no-label-offsets"], capture_output=True, text=True)  # 直さないと明示すれば学習する（比較用）
    assert r.returncode == 0, r.stderr
    assert "正解の時刻のずれの補正: しない" in r.stdout and out.exists()


def test_chunks_with_v7_augment_and_sample_kits(tmp_path):
    """学習データの区間: 増強の版を選べる。生音のキット（1 打ずつの音）で、同じ演奏を鳴らした区間を混ぜられる。"""
    import torch

    from test_samplekit import fake_kits

    root = tmp_path / "e-gmd"
    _fake_egmd(root)
    tracks = [t for t in read_index(root) if t.split == "train"]
    cfg = FeatureConfig(log_scale=1e6)
    kits = fake_kits(tmp_path / "hits")
    with pytest.raises(ValueError, match="増強の版"):
        EGMDChunks(tracks, cfg, augmenter="v9")
    with pytest.raises(ValueError, match="伴奏にする音"):  # 分離のまね（試し）は、伴奏が無いと、v7 と同じになってしまう ＝ 断る
        EGMDChunks(tracks, cfg, augmenter="v7sep")
    with pytest.raises(ValueError, match="キットが見つからない"):
        EGMDChunks(tracks, cfg, sample_kits=tmp_path / "nothing", sample_kit_ratio=0.5)
    with pytest.raises(ValueError, match="キットが見つからない"):
        EGMDChunks(tracks, cfg, sample_kits=kits, sample_kit_ratio=0.5, sample_kit_names=["no_such_kit"])
    # 割合 1 なら、全部の区間が生音のキットの音。区間の位置と正解は、E-GMD の音を使うときと同じ
    kw = dict(chunk_sec=3.0, chunks_per_track=2, do_augment=False, seed=1, synthetic_ratio=1e-9)
    plain = EGMDChunks(tracks, cfg, **kw)
    kit_only = EGMDChunks(tracks, cfg, sample_kits=kits, sample_kit_ratio=1.0, sample_kit_names=["kit_b"], **kw)
    assert kit_only.sample_kit_names == ["kit_b"]
    for i in range(len(plain)):
        (fa, ya), (fb, yb) = plain[i], kit_only[i]
        assert torch.equal(ya, yb) and fa.shape == fb.shape and not torch.allclose(fa, fb) and ya.sum() > 0
    assert set(kit_only._kit_cache) == {"kit_b"}  # 使うキットだけを読む
    # 割合 0 なら、キットを指定しないときと同じ
    off = EGMDChunks(tracks, cfg, sample_kits=kits, sample_kit_ratio=0.0, **kw)
    assert torch.equal(plain[0][0], off[0][0]) and not off._kit_cache
    # 鳴らした音は、正解の時刻に合っている
    hits = kit_only.hits_of(tracks[0])
    x = kit_only.render_with_sample_kit(hits, 0.0, int(8.0 * cfg.sr), np.random.default_rng(0))
    assert x.dtype == np.float32 and abs(estimate_offset(x, cfg.sr, [h for h in hits if h.time < 8.0], cfg)) <= 0.011
    # 増強 v7 と混ぜても、同じ種・同じエポックなら同じ区間。エポックが変われば変わる
    mixed = EGMDChunks(tracks, cfg, chunk_sec=3.0, augmenter="v7", sample_kits=kits, sample_kit_ratio=0.5, synthetic_ratio=0.2, seed=2)
    mixed.set_epoch(1)
    first = [mixed[i][0] for i in range(len(mixed))]
    assert all(torch.equal(first[i], mixed[i][0]) and bool(torch.isfinite(first[i]).all()) for i in range(len(mixed)))
    mixed.set_epoch(2)
    assert not torch.equal(first[0], mixed[0][0])
    # 既定（増強 v6、キットなし）は、前と同じ道を通る
    assert EGMDChunks(tracks, FeatureConfig()).augmenter == "v6"


@pytest.mark.parametrize("context", ["fork", "spawn"])
def test_workers_get_new_chunks_every_epoch(tmp_path, context):
    """ワーカーのある DataLoader でも、エポックごとに、区間の位置と増強が変わる。

    2026-12-23 まで、学習の道具はワーカーを使い回していた（persistent_workers）。ワーカーの中のデータセットの写しには
    `set_epoch` の番号が届かないので、どのエポックも、最初のエポックと同じ区間・同じ増強だった（v6 までの学習）。
    spawn は Windows の始め方（Takahiro の PC）。
    """
    import multiprocessing

    import train_transcriber

    from test_samplekit import fake_kits

    if context not in multiprocessing.get_all_start_methods():
        pytest.skip(f"この OS には {context} が無い")
    root = tmp_path / "e-gmd"
    _fake_egmd(root)
    tracks = [t for t in read_index(root) if t.split == "train"]
    # v7 の学習と同じ組み合わせ（増強 v7、生音のキット、合成音）を、ワーカーの中で作る
    ds = EGMDChunks(tracks, FeatureConfig(log_scale=1e6), chunk_sec=3.0, chunks_per_track=2, seed=1, augmenter="v7",
                    sample_kits=fake_kits(tmp_path / "hits"), sample_kit_ratio=0.5, synthetic_ratio=0.2)
    assert len(ds) % 2 == 0  # バッチ 2 で、余りを捨てない

    def chunks_of(loader, epoch: int) -> list[float]:
        # 並ぶ順はエポックごとに変わるので、区間ごとの和を並べ替えて比べる
        ds.set_epoch(epoch)
        return sorted(float(x.double().sum()) for xb, _ in loader for x in xb)

    dl = train_transcriber.chunk_loader(ds, 2, 2, context=context)
    first, second, again = chunks_of(dl, 1), chunks_of(dl, 2), chunks_of(dl, 1)
    assert len(first) == len(ds) and first == again  # 同じエポックなら、同じ区間
    assert not set(first) & set(second)  # エポックが変われば、どの区間も変わる
    assert chunks_of(train_transcriber.chunk_loader(ds, 2, 0), 2) == second  # ワーカーなしでも、同じ区間
    # 区間ごとの乱数は、エポックと番号の組ごとに、別の並び（前の式では、エポック 2 の 0 番と、エポック 1 の 7,919 番が同じだった）
    ds.set_epoch(1)
    a, same = ds.rng_of(7919).random(4), ds.rng_of(7919).random(4)
    ds.set_epoch(2)
    assert np.array_equal(a, same) and not np.allclose(a, ds.rng_of(0).random(4)) and not np.allclose(a, ds.rng_of(7919).random(4))


def test_eval_egmd_with_a_sample_kit(tmp_path):
    """採点の道具: E-GMD の音の代わりに、演奏（MIDI）を、1 打ずつの音のキットで鳴らして採点する（`--sample-kit`）。圧縮した音でも（`--squash`）。"""
    import shutil

    import eval_egmd
    from test_samplekit import fake_kits

    root = tmp_path / "e-gmd"
    _fake_egmd(root, n=5)
    # 4 本目と同じ演奏を、別のキットの録音としてもう 1 本（E-GMD は、同じ演奏を 43 のキットで録ってある）
    lines = (root / "e-gmd-v1.0.0.csv").read_text(encoding="utf-8").splitlines()
    shutil.copy(root / "drummer1/session3/3.mid", root / "drummer1/session3/3b.mid")
    lines.append(lines[4].replace("3.mid", "3b.mid"))
    (root / "e-gmd-v1.0.0.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    kits = fake_kits(tmp_path / "hits")
    model = str(Path(__file__).resolve().parents[1] / "models" / "crnn_synth_v0.onnx")
    base = [model, str(root), "--split", "train", "--seconds", "5", "--no-label-offsets"]
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert eval_egmd.main(base) == 0
    assert "E-GMD train 分割 5 本" in out.getvalue() and "1 打ずつの音のキット" not in out.getvalue()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        assert eval_egmd.main(base + ["--sample-kit", "kit_a,kit_b", "--sample-kits-dir", str(kits), "--by-kit", "--worst", "4"]) == 0
    text = out.getvalue()
    assert "1 打ずつの音のキット（kit_a、kit_b）で鳴らしたもの" in text and "正解の時刻のずれ: 関係ない" in text
    assert "E-GMD train 分割 4 本" in text and "まとめた M0-1" in text  # 同じ演奏は、1 回だけ数える
    # キットごとの集計と、曲ごとの行に出るのは、鳴らしたキットの名前（演奏ごとに順番に使う ＝ 2 本ずつ）。E-GMD の録音のキットの名前ではない
    by_kit = text.split("キットごとの M0-1（本数）:")[1].split("\n")[1:3]
    assert sorted(line.split()[-1] for line in by_kit) == ["kit_a", "kit_b"] and all("(2)" in line for line in by_kit)
    assert text.count("鳴らしたキット kit_a") == 2 and text.count("鳴らしたキット kit_b") == 2 and "ずれ 未測定" not in text
    plain = text
    out = io.StringIO()
    js = tmp_path / "sub" / "squash.json"
    with contextlib.redirect_stdout(out):
        assert eval_egmd.main(base + ["--sample-kit", "kit_a,kit_b", "--sample-kits-dir", str(kits), "--by-kit", "--worst", "4", "--squash",
                                      "--json", str(js)]) == 0
    assert "圧縮して最大値を 0 dBFS に（--squash）" in out.getvalue() and out.getvalue() != plain
    # `--json`: 打をまとめた数を、JSON でも書く（モデルどうしを比べる道具が読む）。表の数と同じ
    d = json.loads(js.read_text(encoding="utf-8"))
    assert d["model"] == "crnn_synth_v0" and d["split"] == "train" and d["n_tracks"] == 4 and d["squash"] is True and d["sample_kit"] == ["kit_a", "kit_b"]
    assert f"まとめた M0-1: {d['m0_pooled']:.3f}" in out.getvalue()
    for c, n in d["pooled"].items():
        assert n["hit"] <= min(n["ref"], n["est"]) and 0.0 <= d["f_pooled"][c] <= 1.0
    assert sum(n["ref"] for n in d["pooled"].values()) > 0
    # 鳴らした音は、正解の時刻に打がある: 鳴らした音を、同じ時刻の正解と突き合わせると、立ち上がりが合う
    from drumeval import samplekit
    from drumeval.egmd import EGMD_NOTE_MAP
    from drumeval.labels import load_hits_midi

    hits = [h for h in load_hits_midi(root / "drummer1/session0/0.mid", note_map=EGMD_NOTE_MAP) if h.time < 5.0]
    x = samplekit.render_hits(samplekit.load_kit(kits, "kit_a", 16000), hits, 5 * 16000, 16000)
    first = min(h.time for h in hits)
    assert not np.any(x[: int(first * 16000) - 1]) and np.any(x[int(first * 16000): int(first * 16000) + 160])
    # 無いキット、しきい値の書き込みとの組み合わせは、止める
    err = io.StringIO()
    with contextlib.redirect_stderr(err):
        assert eval_egmd.main(base + ["--sample-kit", "kit_z", "--sample-kits-dir", str(kits)]) == 2
        assert eval_egmd.main(base + ["--sample-kit", "kit_a", "--sample-kits-dir", str(tmp_path / "none")]) == 2
        assert eval_egmd.main([model, str(root), "--split", "validation", "--write-thresholds", "--sample-kit", "kit_a", "--sample-kits-dir", str(kits)]) == 2
    assert "kit_z" in err.getvalue() and "fetch_stemgmd_single_hits.py" in err.getvalue() and "--sample-kit" in err.getvalue()


def test_train_egmd_with_v7_options(tmp_path):
    """学習の道具: 増強 v7、対数メルの床、生音のキット（使わないキットの指定）、前のモデルから続ける。条件はモデルの json に残る。"""
    import json

    import soundfile as sf

    from drumeval.infer import load_meta
    from test_samplekit import fake_kits

    root = tmp_path / "e-gmd"
    _fake_egmd(root)
    kits = fake_kits(tmp_path / "hits")
    tools = Path(__file__).resolve().parents[1]
    out = tmp_path / "m.onnx"
    base = [sys.executable, str(tools / "train_transcriber.py"), "--egmd", str(root), "--no-label-offsets", "--epochs", "1", "--batch", "2", "--seconds", "3",
            "--chunks-per-track", "1", "--workers", "0", "--hidden", "16", "--val-tracks", "1", "--val-seconds", "5", "--max-tracks", "3"]
    new = ["--augment", "v7", "--log-scale", "1e6", "--sample-kits", str(kits), "--sample-kit-ratio", "0.5", "--sample-kit-holdout", "kit_a"]
    r = subprocess.run(base + new + ["--out", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert "生音のキット: 1 種（kit_b）を、区間の 0.5 に使う。使わないキット: kit_a" in r.stdout
    meta = json.loads(out.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["features"]["log_scale"] == 1e6 and meta["augment"] == "v7" and meta["augment_peak_dbfs"] == [-30.0, 6.0]
    assert meta["sample_kits"] == ["kit_b"] and meta["sample_kit_ratio"] == 0.5 and "init_from" not in meta
    assert "StemGMD single hits (CC BY 4.0) 0.5" in meta["trained_on"]  # 学習の材料に、生音のキットの出どころが残る
    assert meta["new_chunks_each_epoch"] is True
    assert load_meta(out)[0].log_scale == 1e6  # 採譜（Python）は、json の値で対数メルを作る
    log = out.with_suffix(".log.txt").read_text(encoding="utf-8")
    assert "増強 v7" in log and "log_scale 1e+06" in log and "生音のキット 1 種 × 0.5" in log
    r = subprocess.run([sys.executable, str(tools / "eval_egmd.py"), str(out), str(root), "--split", "validation", "--seconds", "5", "--no-label-offsets"],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "まとめた M0-1" in r.stdout, r.stdout + r.stderr
    # 前のモデルの重みから続ける（対数メルの設定が同じときだけ）
    cont = tmp_path / "cont.onnx"
    # （この回は、ワーカー 2 つ・2 エポックで走らせる ＝ 道具の本番の道。ほかの回は、速さのためにワーカー 0）
    r = subprocess.run(base + new + ["--init-from", str(out.with_suffix(".best.pt")), "--workers", "2", "--epochs", "2", "--out", str(cont)],
                       capture_output=True, text=True)
    assert r.returncode == 0 and "初期値: " in r.stdout and "epoch 2" in cont.with_suffix(".log.txt").read_text(encoding="utf-8"), r.stdout + r.stderr
    assert json.loads(cont.with_suffix(".json").read_text(encoding="utf-8"))["init_from"] == "m.best.pt"
    r = subprocess.run(base + ["--init-from", str(out.with_suffix(".best.pt")), "--out", str(tmp_path / "bad.onnx")], capture_output=True, text=True)
    assert r.returncode == 1 and "続きから学習できない" in r.stderr and not (tmp_path / "bad.onnx").exists()
    # 分離のまね（試し。v7 の学習の条件ではない）: 伴奏の音のフォルダが無ければ、始めない。あれば、json に、版と割合が残る
    sep = ["--augment", "v7sep", "--out", str(tmp_path / "sep.onnx")]
    r = subprocess.run(base + sep, capture_output=True, encoding="utf-8")
    assert r.returncode == 2 and "--bleed-dir" in r.stderr and not (tmp_path / "sep.onnx").exists()
    band = tmp_path / "bleed" / "band.wav"
    band.parent.mkdir()
    sf.write(band, (0.1 * np.random.default_rng(0).standard_normal(44100 * 5)).astype(np.float32), 44100)
    r = subprocess.run(base + sep + ["--bleed-dir", str(band.parent)], capture_output=True, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    sep_meta = json.loads((tmp_path / "sep.json").read_text(encoding="utf-8"))
    assert sep_meta["augment"] == "v7sep" and sep_meta["augment_separation_prob"] == 0.5 and "augment_separation_prob" not in meta
    # 無い名前のキットを外そうとしたら、始めない
    r = subprocess.run(base + ["--sample-kits", str(kits), "--sample-kit-holdout", "kit_z", "--out", str(tmp_path / "bad.onnx")], capture_output=True, text=True)
    assert r.returncode == 1 and "kit_z" in r.stderr
    # おかしい設定（log_scale が 0 以下、割合の和が 1 を超える）も、始めない
    r = subprocess.run(base + ["--log-scale", "0", "--out", str(tmp_path / "bad.onnx")], capture_output=True, text=True)
    assert r.returncode == 1 and "--log-scale" in r.stderr
    r = subprocess.run(base + ["--sample-kits", str(kits), "--sample-kit-ratio", "0.9", "--out", str(tmp_path / "bad.onnx")], capture_output=True, text=True)
    assert r.returncode == 1 and "--sample-kit-ratio" in r.stderr and not (tmp_path / "bad.onnx").exists()
    # 何も付けなければ、v6 までと同じ条件（増強 v6、log_scale 1000、キットなし）
    old = tmp_path / "old.onnx"
    r = subprocess.run(base + ["--out", str(old)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    meta = json.loads(old.with_suffix(".json").read_text(encoding="utf-8"))
    assert meta["features"]["log_scale"] == 1000.0 and meta["augment"] == "v6" and "sample_kits" not in meta and "augment_peak_dbfs" not in meta
    assert "StemGMD" not in meta["trained_on"]


def test_interrupted_training_resumes_to_the_same_weights(tmp_path, monkeypatch, capsys):
    """途中で止まった学習（PC の再起動など）を、`--resume` で、次のエポックから続ける。できる重みは、止めずに走らせたときと同じ。条件が違えば、始めない。"""
    import torch

    import train_transcriber as tt

    root = tmp_path / "e-gmd"
    _fake_egmd(root)
    base = ["--egmd", str(root), "--no-label-offsets", "--epochs", "3", "--batch", "2", "--seconds", "3", "--chunks-per-track", "2", "--workers", "0",
            "--hidden", "16", "--val-tracks", "1", "--val-seconds", "5", "--max-tracks", "3", "--device", "cpu", "--augment", "v7"]
    whole, cut = tmp_path / "whole.onnx", tmp_path / "cut.onnx"
    assert tt.main([*base, "--out", str(whole)]) == 0
    assert not whole.with_suffix(".resume.pt").exists()  # 終わったら、残さない

    # 2 つ目のエポックの終わり（検証の途中）で止まる。1 つのエポックで 2 回呼ばれる（生の重みと、EMA）
    real, calls = tt.best_thresholds, []

    def stops_in_the_second_epoch(*a, **k):
        calls.append(1)
        if len(calls) > 2:
            raise KeyboardInterrupt
        return real(*a, **k)

    monkeypatch.setattr(tt, "best_thresholds", stops_in_the_second_epoch)
    with pytest.raises(KeyboardInterrupt):
        tt.main([*base, "--out", str(cut)])
    monkeypatch.setattr(tt, "best_thresholds", real)
    assert torch.load(cut.with_suffix(".resume.pt"))["epoch"] == 1

    # 条件が違う・途中の学習が無い・E-GMD の学習でない、のときは、始めない（途中の学習も、そのまま残る）
    capsys.readouterr()
    assert tt.main([*base, "--out", str(cut), "--resume", "--lr", "0.002"]) == 1
    assert "--lr: 0.001 → 0.002" in capsys.readouterr().err
    assert tt.main([*base, "--out", str(tmp_path / "none.onnx"), "--resume"]) == 1
    assert "途中の学習が見つからない" in capsys.readouterr().err and not (tmp_path / "none.log.txt").exists()
    assert tt.main(["--resume", "--out", str(cut)]) == 2

    cut.with_suffix(".log.txt").unlink()  # 付け忘れて始め直した後など、ログが無くても、前のエポックの分は戻る
    assert tt.main([*base, "--out", str(cut), "--resume"]) == 0
    a, b = torch.load(whole.with_suffix(".pt")), torch.load(cut.with_suffix(".pt"))
    assert a["epoch"] == b["epoch"] == 3
    for part in ("state_dict", "ema_state_dict"):
        assert a[part].keys() == b[part].keys() and all(torch.equal(a[part][k], b[part][k]) for k in a[part]), part
    ma, mb = (json.loads(f.with_suffix(".json").read_text(encoding="utf-8")) for f in (whole, cut))
    assert {k: v for k, v in ma.items() if k != "date"} == {k: v for k, v in mb.items() if k != "date"}
    log = cut.with_suffix(".log.txt").read_text(encoding="utf-8")
    assert log.count("E-GMD: 学習") == 1 and "続きから: エポック 2/3 から" in log and all(f"epoch {k} " in log for k in (1, 2, 3))
    assert "道具のコード" not in log
    assert not cut.with_suffix(".resume.pt").exists()

    # 続きのファイルを書けなくても、学習は止まらない（理由は出る）。学習の途中で、道具のコードが変わったら（git pull）、ログに残る
    def cannot_write(path, state):
        return "OSError: ディスクがいっぱい"

    monkeypatch.setattr(tt, "save_resume", cannot_write)
    codes = iter(["前", "前", "後", "後"])  # 始める前、エポック 1 の頭、エポック 2 の頭（変わった。読み直す）
    monkeypatch.setattr(tt, "code_digest", lambda: next(codes))
    capsys.readouterr()
    assert tt.main([*base, "--epochs", "2", "--out", str(tmp_path / "full.onnx")]) == 0
    assert "道具のコードが変わった（git pull？）。エポック 2 から" in (tmp_path / "full.log.txt").read_text(encoding="utf-8")
    assert "書けない（学習は続ける）" in capsys.readouterr().out and (tmp_path / "full.onnx").is_file()


def test_export_does_not_move_the_model(tmp_path):
    """ONNX の書き出しは、渡したモデルを、別の計算機（CPU）に移さず、学習の形（train）も変えない。

    GPU での学習では、書き出した後も、同じ EMA の重みに、GPU の重みを足し続ける。書き出しが EMA を CPU に移すと、次のエポックで止まる
    （2026-12-31 まで、その形だった。GPU の無い計算機では、止まることそのものは試せないので、「移さない」ことを確かめる）。"""
    import train_transcriber as tt
    from drumeval.model import DrumCRNN

    class Watched(DrumCRNN):
        moves = 0

        def to(self, *args, **kwargs):
            self.moves += 1  # 写しの分は、写しの側に数えられる
            return super().to(*args, **kwargs)

    cfg = FeatureConfig()
    net = Watched(cfg.n_mels, 3, hidden=8, delta=True).train()
    tt.export_onnx(net, cfg, ("kick", "snare", "hihat"), tmp_path / "m.onnx", 0.5, {"trained_on": "test"})
    assert net.moves == 0 and net.training
    assert (tmp_path / "m.onnx").is_file() and json.loads((tmp_path / "m.json").read_text(encoding="utf-8"))["threshold"] == 0.5
