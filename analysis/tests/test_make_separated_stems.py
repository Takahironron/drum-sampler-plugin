"""「曲から分けたステムに近い音」の評価用ステムを作る道具（make_separated_stems.py）のテスト。

分ける段（Demucs）は、ここでは走らせない（プロジェクトの環境に Demucs は無い）。混ぜた音を、そのまま「分けたステム」として置いて、
まとめる段までを通す。"""

import importlib.util
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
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


def _stems_with_parts(tmp_path: Path) -> tuple[Path, dict[str, np.ndarray]]:
    """正解つきの 1 曲（p01。区間は、途中から）に、パート別の録音（和が drums.wav になる）を付ける。戻り値は、フォルダと、パート別の音。"""
    hits = _sparse_pattern(2)
    duration = max(h.time for h in hits) + 1.2
    scale = 0.5 / np.max(np.abs(render(hits, sr=SR, duration=duration)))
    parts = {c: scale * render([h for h in hits if h.cls.startswith(c)], sr=SR, duration=duration) for c in ("kick", "snare", "hihat")}
    parts["hihat"][3 * SR:] = 0.0  # ハイハットの録音は、3 秒で終わる（混ぜる区間 ＝ 3.5 秒より短い。足りない分は、無音として扱う）
    d = tmp_path / "stems" / "p01"
    d.mkdir(parents=True)
    sf.write(d / "drums.wav", sum(parts.values()).astype(np.float32), SR, subtype="FLOAT")
    for c, x in parts.items():
        sf.write(d / f"{c}.wav", (x[: 3 * SR] if c == "hihat" else x).astype(np.float32), SR, subtype="FLOAT")
    (d / "start.txt").write_text("0.5", encoding="utf-8")
    save_hits_csv(hits, d / "hits.csv")
    return tmp_path / "stems", {c: x.astype(np.float32).astype(np.float64) for c, x in parts.items()}


@pytest.mark.parametrize("master", [False, True])
def test_true_parts_carry_the_gain_of_the_mix(tmp_path, capsys, master):
    """元のフォルダにパート別の録音があれば、本当のパート別の音（録音 × 混ぜた音に掛かった倍率）を書く。"""
    from drumeval.stems import find_part_stems

    stems, parts = _stems_with_parts(tmp_path)
    out = tmp_path / "sep"
    args = [str(stems), str(out), "--seconds", "3", "--no-separate"] + (["--master"] if master else [])
    assert make_separated_stems.main(args) == make_separated_stems.WAITING
    assert not (out / "p01").exists()  # 分けたステムが無いうちは、何も書かない
    _fake_separation(out)
    capsys.readouterr()
    assert make_separated_stems.main(args) == 0
    assert "p01: 本当のパート別の音を書いた（hihat、kick、snare）" in capsys.readouterr().out
    assert sorted(p.name for p in (out / "p01").iterdir()) == ["drums.wav", "hihat.wav", "hits.csv", "kick.wav", "snare.wav", "start.txt"]
    assert sorted(find_part_stems(out / "p01")) == ["hihat", "kick", "snare"]  # 採点の道具が、パート別の音として読む
    assert "本当のパート別の音" in (out / "README.txt").read_text(encoding="utf-8")

    mix, sr = sf.read(out / make_separated_stems.MIX_DIR / "p01.wav", dtype="float64")
    mix = mix[:, 0]
    n = mix.size
    assert n == int(round(3.5 * SR))
    drums = sum(parts.values())[:n]
    pre = make_separated_stems.premix(drums, SR, 0.5, "p01", 7, 3.0)  # 混ぜる前の音（ドラム ＋ 伴奏）
    ratios = []
    for c, x in parts.items():
        info = sf.info(out / "p01" / f"{c}.wav")
        assert info.subtype == "FLOAT" and info.channels == 1 and info.samplerate == SR and info.frames == n
        y, _ = sf.read(out / "p01" / f"{c}.wav", dtype="float64")
        # 書いた音 ÷ 元のパート ＝ 混ぜた音 ÷ 混ぜる前の音（どの時刻でも）。割り算を避けて、掛け算の形で比べる
        assert np.allclose(y * pre, x[:n] * mix, atol=2e-6)
        loud = np.abs(x[:n]) > 0.02
        ratios.append(20.0 * np.log10(np.abs(y[loud]) / np.abs(x[:n][loud])))
    spread = float(np.ptp(np.concatenate(ratios)))
    if master:
        assert spread > 1.0  # 圧縮の倍率は、時刻で動く（大きい所は下げ、小さい所は、相対的に上がる）
        assert max(float(np.max(np.abs(sf.read(out / "p01" / f"{c}.wav")[0]))) for c in parts) <= 1.5
    else:
        assert spread < 0.01  # 最大値をそろえるだけなら、倍率は 1 つ
    # 本当のパート別の音の和は、混ぜた音から、伴奏の分を引いたもの ＝ ドラム × 倍率
    total = sum(sf.read(out / "p01" / f"{c}.wav", dtype="float64")[0] for c in parts)
    assert np.allclose(total * pre, drums * mix, atol=4e-6)

    # もう一度打っても、書き直さない
    stamp = (out / "p01" / "kick.wav").stat().st_mtime_ns
    capsys.readouterr()
    assert make_separated_stems.main(args) == 0
    assert (out / "p01" / "kick.wav").stat().st_mtime_ns == stamp and "本当のパート別の音" not in capsys.readouterr().out
    # 1 つでも欠けていたら、書き直す
    (out / "p01" / "hihat.wav").unlink()
    assert make_separated_stems.main(args) == 0
    assert (out / "p01" / "hihat.wav").exists() and "p01: 本当のパート別の音を書いた" in capsys.readouterr().out


def test_true_parts_are_not_written_when_the_mix_cannot_be_rebuilt(tmp_path, capsys):
    """残っている混ぜた音と、作り直した混ぜた音が違う（倍率が、分けた音のものと違ってしまう）ときは、書かずに、そう言う。"""
    stems, _ = _stems_with_parts(tmp_path)
    out = tmp_path / "sep"
    args = [str(stems), str(out), "--seconds", "3", "--no-separate", "--master"]
    assert make_separated_stems.main(args) == make_separated_stems.WAITING
    mix_path = out / make_separated_stems.MIX_DIR / "p01.wav"
    mix, sr = sf.read(mix_path, dtype="float64")
    sf.write(mix_path, 0.5 * mix, sr, subtype="PCM_24")  # 別の音に入れ替える
    _fake_separation(out)
    capsys.readouterr()
    assert make_separated_stems.main(args) == 0
    assert "p01: 混ぜた音を、同じ音に作り直せない" in capsys.readouterr().out
    assert sorted(p.name for p in (out / "p01").iterdir()) == ["drums.wav", "hits.csv", "start.txt"]

    # 長さが違うときも、標本化周波数が違うときも、同じ
    for audio, rate in ((mix[:-10], sr), (mix, 2 * sr)):
        sf.write(mix_path, audio, rate, subtype="PCM_24")
        assert make_separated_stems.main(args) == 0
        assert "p01: 混ぜた音を、同じ音に作り直せない" in capsys.readouterr().out and not (out / "p01" / "kick.wav").exists()
    # 元の混ぜた音に戻せば、書く
    sf.write(mix_path, mix, sr, subtype="PCM_24")
    assert make_separated_stems.main(args) == 0
    assert "p01: 本当のパート別の音を書いた" in capsys.readouterr().out and (out / "p01" / "kick.wav").exists()


def test_true_parts_need_the_same_sample_rate(tmp_path, capsys):
    """パート別の録音の標本化周波数が、ドラムと違うときは、どの種類も書かない（一部だけ書いた形にしない）。"""
    stems, parts = _stems_with_parts(tmp_path)
    sf.write(stems / "p01" / "snare.wav", parts["snare"][::2].astype(np.float32), SR // 2, subtype="FLOAT")
    out = tmp_path / "sep"
    args = [str(stems), str(out), "--seconds", "3", "--no-separate"]
    assert make_separated_stems.main(args) == make_separated_stems.WAITING
    _fake_separation(out)
    capsys.readouterr()
    assert make_separated_stems.main(args) == 0
    assert "p01: パート別の録音（snare.wav）の標本化周波数が、ドラムと違う" in capsys.readouterr().out
    assert sorted(p.name for p in (out / "p01").iterdir()) == ["drums.wav", "hits.csv", "start.txt"]


def test_mix_gain_fills_in_where_the_input_is_silent():
    """倍率は、割り算で戻す。混ぜる前の音が 0 に近い所は、前後から補う。全部が無音なら、1 倍。"""
    pre = np.array([0.5, 0.0, -0.25, 1e-9, 0.1, 0.0])
    gain = np.array([2.0, 9.0, 4.0, 9.0, 8.0, 9.0])
    got = make_separated_stems.mix_gain(pre, pre * gain)
    assert np.allclose(got, [2.0, 3.0, 4.0, 6.0, 8.0, 8.0])  # 0 に近い所は、前後の倍率の間（端は、いちばん近い値）
    assert np.array_equal(make_separated_stems.mix_gain(np.zeros(4), np.zeros(4)), np.ones(4))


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
