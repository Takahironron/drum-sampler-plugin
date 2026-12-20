"""正解の打点と音の時刻のずれを測る（E-GMD の配布物のずれを直す道具）。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import Hit  # noqa: E402
from drumeval.align import EGMD_HEAD_RAMP_SEC, label_offset, shift_hits, shifted_time  # noqa: E402
from drumeval.synth import render  # noqa: E402
from tests.test_pipeline import _rock_pattern  # noqa: E402


def _shifted_audio(hits: list[Hit], sr: int, delay_ms: float, bleed: float = 0.0) -> np.ndarray:
    """打点より delay_ms だけ遅れて（負なら早く）鳴る音。"""
    lead = 0.2  # 負のずれでも頭が切れないように、全体を 0.2 秒後ろに置いてから切る
    x = render([Hit(h.time + lead + delay_ms / 1000.0, h.cls, h.velocity) for h in hits], sr=sr, bleed=bleed, reverb_tail=0.3 if bleed else 0.0)
    return x[int(lead * sr) :]


def test_label_offset_recovers_a_constant_shift():
    hits = [Hit(h.time + 0.3, h.cls, h.velocity) for h in _rock_pattern(8)]
    for sr in (22050, 44100):
        for delay in (-73.0, -33.0, 0.0, 16.0, 62.0):
            x = _shifted_audio(hits, sr, delay)
            off, sharp = label_offset(x, sr, hits)
            assert abs(off * 1000 - delay) < 2.0, (sr, delay, off * 1000)
            assert sharp > 2.0


def test_label_offset_survives_bleed_and_reverb_and_partial_labels():
    """にじみと残響があっても、打点の一部が欠けていても（採譜の取りこぼし）、ずれは測れる。"""
    hits = [Hit(h.time + 0.3, h.cls, h.velocity) for h in _rock_pattern(8)]
    x = _shifted_audio(hits, 22050, 40.0, bleed=0.3)
    rng = np.random.default_rng(0)
    kept = [h for h in hits if rng.random() < 0.6]
    off, _ = label_offset(x, 22050, kept)
    assert abs(off * 1000 - 40.0) < 3.0


def test_label_offset_needs_a_few_hits_and_shift_hits_moves_times():
    x = np.zeros(22050)
    assert label_offset(x, 22050, [Hit(0.1, "kick", 100)]) == (0.0, 0.0)
    hits = [Hit(0.01, "kick", 100), Hit(0.5, "snare", None)]
    moved = shift_hits(hits, -0.03, ramp_sec=0.0)  # 頭の決まりを使わない: ただ足す（0 未満は 0 に寄せる）
    assert [h.time for h in moved] == [0.0, 0.47] and [h.cls for h in moved] == ["kick", "snare"] and moved[0].velocity == 100
    moved = shift_hits(hits, -0.03)  # E-GMD の頭の決まり: ファイルの最初の打は動かさない
    assert [h.time for h in moved] == [0.01, 0.47] and [h.cls for h in moved] == ["kick", "snare"] and moved[0].velocity == 100


def test_first_hit_keeps_its_midi_time_and_the_offset_grows_over_the_first_100_ms():
    """E-GMD の頭の決まり: ファイルの最初の打は MIDI の時刻のまま。最初の打から 100 ms より後は、ずれの全部。その間は、直線。"""
    assert EGMD_HEAD_RAMP_SEC == 0.100
    # 音で読んだ例（drummer7/session3/53_funk_112_fill、キット 51〜58。ずれ −57.3 ms）: 24.6 ms の打は 12 ms、111.6 ms の打は 58 ms で鳴っていた
    got = [shifted_time(t, -0.0573, 0.0) for t in (0.0, 0.0246, 0.1116, 0.3)]
    assert np.allclose(got, [0.0, 0.0105, 0.0543, 0.2427], atol=5e-5)
    # 最初の打が頭から離れていても、最初の打から数える（drummer3/session1/1_rock_105_beat。最初の打 67.9 ms、ずれ −16.0 ms。
    # 76.2 ms の打は 75.5 ms で鳴っていた）
    got = [shifted_time(t, -0.016, 0.0679) for t in (0.0679, 0.0762, 0.2)]
    assert np.allclose(got, [0.0679, 0.0749, 0.184], atol=5e-5)
    # ずれが正（音が遅い）と、頭は伸びる（drummer1/session1/265_funk-purdieshuffle_130_fill、キット 51〜58。ずれ +38.7 ms。
    # 10.6 ms の打は 15 ms、50.0 ms の打は 68 ms で鳴っていた）
    got = [shifted_time(t, 0.0387, 0.0) for t in (0.0, 0.0106, 0.05, 0.1365)]
    assert np.allclose(got, [0.0, 0.0147, 0.06935, 0.1752], atol=5e-5)
    times = [0.0, 0.0339, 0.056, 0.0582, 0.0911, 0.1116, 0.3]
    for off in (-0.25, -0.12, -0.09, -0.0406, -0.004, 0.0, 0.0293, 0.088, 0.25):
        for first in (0.0, 0.0339):
            use = [t for t in times if t >= first]
            got = [shifted_time(t, off, first) for t in use]
            assert got == sorted(got) and got[0] == first  # 打の順は変わらない。最初の打は動かず、それより前にも行かない
            assert abs(got[-1] - max(use[-1] + off, first)) < 1e-12  # 最初の打から 100 ms より後は、ずれの全部
        assert [shifted_time(t, 0.0, 0.0) for t in times] == times  # ずれが無ければ、何も変わらない
    # ずれが −100 ms より大きく負のとき: 頭の打は、最初の打に寄る（それより前には動かない）
    assert shifted_time(0.05, -0.12, 0.0) == 0.0 and shifted_time(0.11, -0.12, 0.0) == 0.0
    assert abs(shifted_time(0.2, -0.12, 0.0) - 0.08) < 1e-12
    hits = [Hit(0.02, "snare", 127), Hit(0.07, "snare", 90), Hit(0.4, "kick", 100)]
    moved = shift_hits(hits, -0.04)  # 最初の打は 20 ms。70 ms の打は、その 50 ms 後なので、ずれの半分だけ動く
    assert np.allclose([h.time for h in moved], [0.02, 0.05, 0.36]) and [h.velocity for h in moved] == [127, 90, 100]
    assert shift_hits([], 0.03) == []
