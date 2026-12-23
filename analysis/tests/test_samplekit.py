"""1 打ずつ録った音のキットで、打点を鳴らす（学習に足す、生音のキットの材料）。"""

import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import Hit  # noqa: E402
from drumeval.samplekit import (CHOKE_SEC, FINE_TO_PIECE, LAYER_VELOCITIES, MAX_SAMPLE_SEC, N_LAYERS, PIECES, VELOCITY_EXPONENT,  # noqa: E402
                                find_root, kit_names, layer_and_gain, load_kit, render_hits)
from drumeval.labels import FINE_TO_COARSE  # noqa: E402

SR = 22050
LEAD = 512  # 配布物の音の頭に付いている無音（44.1 kHz で 512 サンプル刻み）


def fake_kits(root: Path, names=("kit_a", "kit_b"), sr: int = 44100, inner: bool = True) -> Path:
    """配布物と同じ形の、小さい偽のキットを作る（`<キット>/<パート>-<0〜9>.wav`。段ごとに、頭の無音の長さと音量が違う）。"""
    import soundfile as sf

    base = root / "StemGMD_single_hits" if inner else root
    for ki, name in enumerate(names):
        d = base / name
        d.mkdir(parents=True)
        for pi, piece in enumerate(PIECES):
            for layer in range(N_LAYERS):
                n = int((0.25 if piece != "hihat_open" else 0.6) * sr)
                t = np.arange(n) / sr
                tone = np.sin(2 * np.pi * (80.0 * (pi + 1) + 7.0 * ki) * t) * np.exp(-t / (0.05 if piece != "hihat_open" else 0.3))
                tone[0] = 0.5  # 0 でない最初のサンプル ＝ 打の時刻
                amp = 0.8 * 10.0 ** (-2.0 * layer / 20.0)
                x = np.concatenate([np.zeros(LEAD * (layer % 4)), amp * tone, np.zeros(sr // 2)])  # 頭の無音と、終わりの無音
                sf.write(d / f"{piece}-{layer}.wav", np.stack([x, x], 1), sr, subtype="PCM_16")
    return root


def test_kits_are_found_and_samples_are_trimmed(tmp_path):
    root = fake_kits(tmp_path / "hits")
    (find_root(root) / "broken").mkdir()
    (find_root(root) / "broken" / "kick-0.wav").write_bytes(b"")  # そろっていないキットは、数えない
    assert kit_names(root) == ["kit_a", "kit_b"] and find_root(root).name == "StemGMD_single_hits"
    flat = fake_kits(tmp_path / "flat", names=("only",), inner=False)
    assert kit_names(flat) == ["only"] and find_root(flat) == flat
    kit = load_kit(root, "kit_a", SR)
    assert set(kit.samples) == set(PIECES) and all(len(v) == N_LAYERS for v in kit.samples.values())
    for layer in range(N_LAYERS):
        s = kit.samples["kick"][layer]
        assert s.dtype == np.float32 and abs(s[0]) > 0.01  # 頭の無音（段ごとに長さが違う）は落ちて、最初のサンプルから音がある
        assert 0.15 * SR < s.size < 0.27 * SR  # 終わりの無音も落ちる（最大値より 70 dB 下まで）
    # 段 0 が強い打
    peaks = [float(np.max(np.abs(s))) for s in kit.samples["snare"]]
    assert all(a > b for a, b in zip(peaks, peaks[1:]))
    # 細かい種類は、全部どれかのパートに当たる
    assert set(FINE_TO_PIECE) == set(FINE_TO_COARSE) and set(FINE_TO_PIECE.values()) <= set(PIECES)


def test_layer_and_gain_follow_velocity():
    assert layer_and_gain(127) == (0, 1.0) and layer_and_gain(30) == (N_LAYERS - 1, 1.0)
    assert LAYER_VELOCITIES[0] == 127.0 and LAYER_VELOCITIES[-1] == 30.0
    layer, gain = layer_and_gain(15)
    assert layer == N_LAYERS - 1 and gain == pytest.approx(0.5**VELOCITY_EXPONENT)  # いちばん弱い段より下は、音量で付ける
    layers = [layer_and_gain(v)[0] for v in range(1, 128)]
    assert all(a >= b for a, b in zip(layers, layers[1:]))  # 強い打ほど、段の番号が小さい
    assert layer_and_gain(500) == (0, 1.0) and layer_and_gain(0.2)[0] == N_LAYERS - 1  # 範囲の外は、端に寄せる
    assert max(abs(20 * np.log10(layer_and_gain(v)[1])) for v in range(30, 128)) < 2.5  # 段の間の補いは、小さい（dB）


def test_render_puts_hits_at_their_times(tmp_path):
    root = fake_kits(tmp_path / "hits")
    kit = load_kit(root, "kit_a", SR)
    n = 2 * SR
    kick = kit.samples["kick"][0].astype(np.float64)
    x = render_hits(kit, [Hit(0.5, "kick", 127)], n, SR)
    at = int(round(0.5 * SR))
    assert x.dtype == np.float32 and x.size == n and not np.any(x[:at]) and abs(x[at]) > 0.01
    assert np.allclose(x[at: at + kick.size], kick, atol=1e-6) and not np.any(x[at + kick.size:])
    # 区間の始まりをずらす。前の打の余韻は入り、区間の外の分は切り落とす
    y = render_hits(kit, [Hit(0.5, "kick", 127)], n, SR, start_sec=0.5 + 100 / SR)
    assert np.allclose(y[: kick.size - 100], kick[100:], atol=1e-6) and not np.any(y[kick.size:])
    assert not np.any(render_hits(kit, [Hit(5.0, "kick", 127), Hit(-3.0, "snare", 127)], n, SR))  # 区間に掛からない打
    # 知らない種類は鳴らさない。強さの無い打は 100 で鳴らす
    assert not np.any(render_hits(kit, [Hit(0.5, "cowbell_unknown", 100)], n, SR))
    assert np.array_equal(render_hits(kit, [Hit(0.5, "snare", None)], n, SR), render_hits(kit, [Hit(0.5, "snare", 100)], n, SR))
    # 重なった打は足される。パートごとの音量と、パートごとに別のキット
    both = render_hits(kit, [Hit(0.5, "kick", 127), Hit(0.5, "snare", 127)], n, SR)
    assert np.allclose(both, x + render_hits(kit, [Hit(0.5, "snare", 127)], n, SR), atol=1e-6)
    louder = render_hits(kit, [Hit(0.5, "kick", 127)], n, SR, piece_gain_db={"kick": 6.0})
    assert np.allclose(louder, x * 10 ** (6 / 20), atol=1e-6)
    other = load_kit(root, "kit_b", SR)
    mixed = render_hits({p: (other if p == "kick" else kit) for p in PIECES}, [Hit(0.5, "kick", 127), Hit(1.0, "snare", 127)], n, SR)
    assert np.allclose(mixed, render_hits(other, [Hit(0.5, "kick", 127)], n, SR) + render_hits(kit, [Hit(1.0, "snare", 127)], n, SR), atol=1e-6)
    # 乱数を渡すと、打ごとに音量と段が揺れる。同じ種なら同じ音
    a = render_hits(kit, [Hit(0.1 * k, "snare", 90) for k in range(1, 15)], n, SR, rng=np.random.default_rng(3))
    b = render_hits(kit, [Hit(0.1 * k, "snare", 90) for k in range(1, 15)], n, SR, rng=np.random.default_rng(3))
    plain = render_hits(kit, [Hit(0.1 * k, "snare", 90) for k in range(1, 15)], n, SR)
    assert np.array_equal(a, b) and not np.allclose(a, plain, atol=1e-4)


def test_closed_hihat_chokes_the_open_one(tmp_path):
    root = fake_kits(tmp_path / "hits")
    kit = load_kit(root, "kit_a", SR)
    n = SR
    open_only = render_hits(kit, [Hit(0.1, "hihat_open", 127)], n, SR)
    closed_only = render_hits(kit, [Hit(0.3, "hihat_pedal", 100)], n, SR)
    both = render_hits(kit, [Hit(0.1, "hihat_open", 127), Hit(0.3, "hihat_pedal", 100)], n, SR)
    c = int(round(0.3 * SR))
    end = c + int(CHOKE_SEC * SR) + 2
    assert np.any(np.abs(open_only[end:]) > 1e-3)  # 開いた音は、消さなければ、まだ鳴っている
    assert np.allclose(both[:c], open_only[:c], atol=1e-6)  # 閉じる前は、そのまま
    assert np.allclose(both[end:], closed_only[end:], atol=1e-6)  # 閉じた後は、開いた音が消えて、閉じた音だけ
    # 開いた打より前の閉じた打は、消さない
    earlier = render_hits(kit, [Hit(0.05, "hihat_closed", 100), Hit(0.1, "hihat_open", 127)], n, SR)
    assert np.allclose(earlier, render_hits(kit, [Hit(0.05, "hihat_closed", 100)], n, SR) + open_only, atol=1e-6)
    # 区間より前に閉じていたら、開いた音は区間に入らない
    late = render_hits(kit, [Hit(0.1, "hihat_open", 127), Hit(0.15, "hihat_closed", 100)], n, SR, start_sec=0.3)
    assert np.allclose(late, render_hits(kit, [Hit(0.15, "hihat_closed", 100)], n, SR, start_sec=0.3), atol=1e-6)


def test_long_samples_are_cut_with_a_fade(tmp_path):
    import soundfile as sf

    d = tmp_path / "hits" / "long"
    d.mkdir(parents=True)
    sr = 8000
    for piece in PIECES:
        for layer in range(N_LAYERS):
            sf.write(d / f"{piece}-{layer}.wav", 0.5 * np.ones(int((MAX_SAMPLE_SEC + 2.0) * sr)), sr, subtype="PCM_16")
    s = load_kit(tmp_path / "hits", "long", sr).samples["ride"][0]
    assert s.size == int(MAX_SAMPLE_SEC * sr) and abs(s[-1]) < 1e-3 and abs(s[s.size // 2] - 0.5) < 1e-3  # 長い余韻は切って、終わりを消す


def test_fetch_tool_extracts_only_wavs_inside_the_folder(tmp_path):
    from fetch_stemgmd_single_hits import extract, main

    src = fake_kits(tmp_path / "src")
    good = tmp_path / "good.zip"
    with zipfile.ZipFile(good, "w") as z:
        for f in sorted(src.rglob("*.wav")):
            z.write(f, f.relative_to(src).as_posix())
        z.writestr("StemGMD_single_hits/notes.txt", "x")
    out = tmp_path / "out"
    assert main(["--out", str(out), "--zip", str(good)]) == 0  # もう落としてある zip から（取りに行かない）
    assert kit_names(out) == ["kit_a", "kit_b"] and (out / "README.txt").exists() and good.exists()
    assert not (out / "StemGMD_single_hits" / "notes.txt").exists()
    assert main(["--out", str(out), "--zip", str(tmp_path / "missing.zip")]) == 0  # もうあるときは、何もしない
    assert main(["--out", str(tmp_path / "empty"), "--zip", str(tmp_path / "missing.zip")]) == 1
    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("../outside.wav", b"RIFF")
    with pytest.raises(ValueError):
        extract(bad, tmp_path / "out2")
    assert not (tmp_path / "outside.wav").exists()


def test_every_fine_class_has_a_piece():
    """細かい種類の全部に、鳴らすパートがある。E-GMD のタム 1・2・3（皮の打のノート 48・45・43）は、高・中・低に分かれる。"""
    from drumeval.egmd import EGMD_NOTE_MAP
    from drumeval.labels import FINE_TO_COARSE
    from drumeval.samplekit import FINE_TO_PIECE, PIECES

    assert set(FINE_TO_PIECE) == set(FINE_TO_COARSE) and set(FINE_TO_PIECE.values()) == set(PIECES)
    assert [FINE_TO_PIECE[EGMD_NOTE_MAP[n]] for n in (48, 45, 43)] == ["hi_tom", "mid_tom", "low_tom"]
    # 粗い種類は変わらない（鳴らした音の正解は、元の打の種類のまま）
    coarse_of_piece = {"kick": "kick", "snare": "snare", "hihat_closed": "hihat", "hihat_open": "hihat", "hi_tom": "tom", "mid_tom": "tom",
                       "low_tom": "tom", "crash_left": "cymbal", "ride": "cymbal"}
    assert all(coarse_of_piece[piece] == FINE_TO_COARSE[fine] for fine, piece in FINE_TO_PIECE.items())
