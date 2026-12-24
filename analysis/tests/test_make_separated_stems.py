"""「曲から分けたステムに近い音」の評価用ステムを作る道具（make_separated_stems.py）のテスト。

分ける段（Demucs）は、ここでは走らせない（プロジェクトの環境に Demucs は無い）。混ぜた音を、そのまま「分けたステム」として置いて、
まとめる段までを通す。"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import make_separated_stems  # noqa: E402
from drumeval import save_hits_csv  # noqa: E402
from drumeval.stems import read_stem_songs  # noqa: E402
from drumeval.synth import render  # noqa: E402
from run_eval import list_songs  # noqa: E402
from tests.test_extract import _sparse_pattern  # noqa: E402

SR = 22050


def _stems(tmp_path: Path) -> Path:
    """正解つきの 2 曲（1 曲は、評価の区間が途中から始まり、正解の時刻のずれもある）と、正解の無い 1 曲。"""
    hits = _sparse_pattern(2)
    x = render(hits, sr=SR)
    x = 0.5 * x / np.max(np.abs(x))
    stems = tmp_path / "stems"
    for name, start, labeled in (("s01", None, True), ("s02", 0.5, True), ("s03", None, False)):
        d = stems / name
        d.mkdir(parents=True)
        sf.write(d / "drums.wav", x.astype(np.float32), SR, subtype="FLOAT")
        if start is not None:
            (d / "start.txt").write_text(str(start), encoding="utf-8")
            (d / "label_offset.txt").write_text("0.012", encoding="utf-8")
        if labeled:
            save_hits_csv(hits, d / "hits.csv")
    return stems


def _fake_separation(out: Path) -> None:
    """分離の道具の代わり: 混ぜた音を、そのまま、分けたステムの置き場に写す。"""
    sep = out / make_separated_stems.SEP_DIR
    sep.mkdir(parents=True, exist_ok=True)
    for p in (out / make_separated_stems.MIX_DIR).glob("*.wav"):
        shutil.copyfile(p, sep / p.name)


def test_mix_then_collect(tmp_path, capsys):
    stems = _stems(tmp_path)
    out = tmp_path / "sep"
    args = [str(stems), str(out), "--seconds", "3", "--no-separate"]

    # 1 回目: 混ぜた音だけができて、「分けるのを待っている」で終わる
    assert make_separated_stems.main(args) == make_separated_stems.WAITING
    printed = capsys.readouterr().out
    assert "分けたステムが無い曲: s01、s02" in printed and "同じコマンドをもう一度" in printed
    mixes = sorted(p.name for p in (out / make_separated_stems.MIX_DIR).iterdir())
    assert mixes == ["s01.wav", "s02.wav"]  # 正解の無い s03 は使わない
    assert not (out / "s01").exists()
    original, _ = sf.read(stems / "s01" / "drums.wav")
    for name, start in (("s01", 0.0), ("s02", 0.5)):
        mix, sr = sf.read(out / make_separated_stems.MIX_DIR / f"{name}.wav")
        assert sr == SR and mix.ndim == 2 and mix.shape[1] == 2 and np.array_equal(mix[:, 0], mix[:, 1])
        assert mix.shape[0] == int(round((start + 3.0) * SR))  # ファイルの頭から、評価の区間の終わりまで（時刻は動かない）
        assert abs(float(np.max(np.abs(mix))) - 10.0 ** (-1.0 / 20.0)) < 1e-3  # 最大値は −1 dBFS
        # 伴奏が入っている: 元のドラム（音量を合わせたもの）を引いた残りが、ドラムより大きい（+3 dB）
        d = original[: mix.shape[0]]
        gain = float(np.dot(mix[:, 0], d) / np.dot(d, d))
        rest = mix[:, 0] - gain * d
        ratio_db = 20.0 * np.log10(np.sqrt(np.mean(rest[int(start * SR):] ** 2)) / np.sqrt(np.mean((gain * d[int(start * SR):]) ** 2)))
        assert 1.5 < ratio_db < 4.5

    # 2 回目: 分けたステムを置くと、評価用のフォルダの形にまとまる。混ぜた音は、作り直さない
    stamp = (out / make_separated_stems.MIX_DIR / "s01.wav").stat().st_mtime_ns
    _fake_separation(out)
    assert make_separated_stems.main(args) == 0
    assert (out / make_separated_stems.MIX_DIR / "s01.wav").stat().st_mtime_ns == stamp
    assert sorted(p.name for p in (out / "s02").iterdir()) == ["drums.wav", "hits.csv", "label_offset.txt", "start.txt"]
    assert sorted(p.name for p in (out / "s01").iterdir()) == ["drums.wav", "hits.csv", "start.txt"]
    assert float((out / "s01" / "start.txt").read_text(encoding="utf-8")) == 0.0  # 元に無くても、混ぜた区間の頭を書く
    assert float((out / "s02" / "start.txt").read_text(encoding="utf-8")) == 0.5
    assert (out / "s02" / "label_offset.txt").read_text(encoding="utf-8") == "0.012"
    assert "学習データにしない" in (out / "README.txt").read_text(encoding="utf-8")

    # 採点の道具が読む形: 曲は 2 つだけ（途中のファイルのフォルダを、曲と数えない）で、区間と正解は、元のフォルダと同じ
    assert [s[0] for s in list_songs(out)] == ["s01", "s02"]
    before = {s.song_id: s for s in read_stem_songs(stems, None, max_seconds=3.0) if s.truth == "hits"}
    after = {s.song_id: s for s in read_stem_songs(out, None, max_seconds=3.0)}
    assert sorted(after) == ["s01", "s02"]
    for name in after:
        assert after[name].start == before[name].start and abs(after[name].seconds - before[name].seconds) < 1e-6
        assert [(h.time, h.cls) for h in after[name].hits] == [(h.time, h.cls) for h in before[name].hits]


def test_same_seed_same_mix_and_master_is_squashed(tmp_path):
    stems = _stems(tmp_path)
    read = lambda folder: sf.read(folder / make_separated_stems.MIX_DIR / "s01.wav")[0][:, 0]  # noqa: E731
    for name, extra in (("a", []), ("b", []), ("c", ["--seed", "8"]), ("m", ["--master"])):
        assert make_separated_stems.main([str(stems), str(tmp_path / name), "--seconds", "3", "--no-separate", "--only", "s01", *extra]) \
            == make_separated_stems.WAITING
    a, b, c, m = (read(tmp_path / name) for name in ("a", "b", "c", "m"))
    assert np.array_equal(a, b)  # 同じ種なら、同じ音
    assert not np.array_equal(a, c)  # 種を変えると、伴奏が変わる
    assert abs(float(np.max(np.abs(m))) - 1.0) < 1e-3  # --master は、最大値を 0 dBFS に
    crest = lambda x: 20.0 * np.log10(np.max(np.abs(x)) / np.sqrt(np.mean(x**2)))  # noqa: E731
    assert crest(m) < crest(a) - 1.0  # 圧縮した分、山と平均の差が小さい


def test_settings_are_kept_per_folder(tmp_path, capsys):
    stems = _stems(tmp_path)
    out = tmp_path / "sep"
    assert make_separated_stems.main([str(stems), str(out), "--seconds", "3", "--no-separate"]) == make_separated_stems.WAITING
    settings = json.loads((out / make_separated_stems.SETTINGS).read_text(encoding="utf-8"))
    assert settings == {"source": "stems", "master": False, "seconds": 3.0, "accomp_db": 3.0, "seed": 7}
    capsys.readouterr()
    # 同じフォルダに、別の設定で作ろうとしたら、止まる（条件の違う音が、1 つのフォルダに混ざらないように）
    assert make_separated_stems.main([str(stems), str(out), "--seconds", "3", "--no-separate", "--master"]) == 1
    assert "別の設定" in capsys.readouterr().err


def test_without_demucs_it_says_what_to_do(tmp_path, capsys, monkeypatch):
    """Demucs が入っていない環境（プロジェクトの環境がそう）では、落ちずに、何をすればよいかを言う。"""
    monkeypatch.setitem(sys.modules, "demucs", None)  # 「入っていない」ことにする（入っている環境でも、同じ結果にする）
    stems = _stems(tmp_path)
    assert make_separated_stems.main([str(stems), str(tmp_path / "sep"), "--seconds", "3", "--only", "s01"]) == make_separated_stems.WAITING
    printed = capsys.readouterr().out
    assert "Demucs が入っていない" in printed and "分けたステムが無い曲: s01" in printed
    assert "torchaudio" not in sys.modules or sys.modules["torchaudio"].__spec__ is not None  # 代わりのモジュールを、置いたままにしない


def test_stand_ins_only_when_the_real_module_is_missing(monkeypatch):
    """Demucs が import の時に名前だけ要る 2 つ（torchaudio、dora）: 無ければ代わりを置き、あれば触らない。"""
    import pytest

    names = ("torchaudio", "dora", "dora.log")
    saved = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    try:
        monkeypatch.setattr(importlib.util, "find_spec", lambda name, package=None: None)  # どちらも、入っていないことにする
        make_separated_stems._demucs_stand_ins()
        from dora.log import bold, fatal  # Demucs の pretrained.py と states.py が、この形で読む

        assert bold("x") == "x"
        with pytest.raises(SystemExit):
            fatal("止まる")
        assert sys.modules["torchaudio"].__spec__ is None  # 空の代わり

        real = sys.modules["torchaudio"] = type(sys)("torchaudio")  # 本物が、もう読み込まれているとき
        make_separated_stems._demucs_stand_ins()
        assert sys.modules["torchaudio"] is real
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


def test_missing_folder_and_no_truth(tmp_path, capsys):
    assert make_separated_stems.main([str(tmp_path / "none"), str(tmp_path / "sep")]) == 1
    assert "フォルダが無い" in capsys.readouterr().err
    stems = _stems(tmp_path)
    assert make_separated_stems.main([str(stems), str(tmp_path / "sep2"), "--only", "s03", "--no-separate"]) == 1  # 正解の無い曲だけ
    assert "正解" in capsys.readouterr().err
