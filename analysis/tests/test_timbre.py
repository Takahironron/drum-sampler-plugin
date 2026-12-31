"""打の強さを、少しだけ動かして、音色の合うキットの音に当てる試し（`drumeval.timbre`）。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import Hit  # noqa: E402
from drumeval.extract import (  # noqa: E402
    build_kit_by_level, cut_segments_from_parts, hit_segments_from_parts, level_for_velocity, level_range_for, render_midi, velocity_for_level,
)
from drumeval.timbre import (  # noqa: E402
    SECOND_SOUND_DB, SLOTS_SEC, band_profile, match_timbre, own_segments, second_sound_penalty, timbre_costs,
)

SR = 44100
DRY, WET = 0.03, 0.25  # 減衰の時定数（秒）


def _hit(decay: float, seed: int, seconds: float = 0.45, sr: int = SR) -> np.ndarray:
    """スネアに似せた 1 打: 頭の 20 ms は同じ、その後の余韻の長さだけが違う雑音。最大値は 1。"""
    n = int(seconds * sr)
    t = np.arange(n) / sr
    noise = np.random.default_rng(seed).standard_normal(n)
    env = np.exp(-t / DRY) + (0.35 * np.exp(-t / WET) if decay == WET else 0.0)
    a = noise * env
    a[:40] *= np.arange(40) / 40
    return a / np.max(np.abs(a))


def _song(kinds: list[float], levels_db: list[float], gap: float = 0.5, sr: int = SR) -> tuple[np.ndarray, list[Hit]]:
    x = np.zeros(int((len(kinds) * gap + 0.6) * sr))
    hits = []
    for k, (kind, db) in enumerate(zip(kinds, levels_db)):
        a = int((0.1 + k * gap) * sr)
        s = _hit(kind, seed=k) * 0.5 * 10 ** (db / 20)
        x[a : a + s.size] += s
        hits.append(Hit(a / sr, "snare", None))
    return x + 1e-6 * np.random.default_rng(1).standard_normal(x.size), hits


def _kit_and_velocities(x: np.ndarray, hits: list[Hit], size: int, sr: int = SR):
    parts = {"snare": (x, sr)}
    kit = build_kit_by_level(cut_segments_from_parts(parts, hits), sr, n_per_class=size)
    levels = [20.0 * np.log10(np.max(np.abs(a)) + 1e-9) for a in hit_segments_from_parts(parts, hits)]
    kit.level_range["snare"] = level_range_for(levels)
    return parts, kit, levels, [Hit(h.time, h.cls, velocity_for_level(lv, kit.level_range["snare"])) for h, lv in zip(hits, levels)]


def _sound_index(kit, velocity: int) -> int:
    peaks = np.array(kit.parts["snare"][0].peaks_db)
    return int(np.argsort(np.abs(peaks - level_for_velocity(velocity, kit.level_range["snare"])), kind="stable")[0])


def test_band_profile_puts_energy_in_the_right_slot_and_band():
    t = np.arange(int(0.2 * SR)) / SR
    low = band_profile(0.3 * np.sin(2 * np.pi * 100 * t), SR)
    high = band_profile(0.3 * np.sin(2 * np.pi * 6000 * t), SR)
    assert low.shape == (len(SLOTS_SEC), 5)
    assert low[1].argmax() == 0 and high[1].argmax() == 3
    # 振幅 1 の正弦波の 1 秒あたりのエネルギーは 0.5（ピークの 2 乗を 1 とする。大きさによらない）。区切りの端のなだらかな所の分だけ小さい
    assert 0.44 < high[1].sum() < 0.5
    assert np.allclose(band_profile(0.01 * np.sin(2 * np.pi * 6000 * t), SR), high)
    assert high[1, 0] < 1e-6  # 切り口の段が、ほかの帯域に出ない
    assert np.all(high[4:] == 0.0)  # 0.2 秒で終わる音の、0.302 秒から先
    assert np.all(band_profile(np.zeros(0), SR) == 0.0) and np.all(band_profile(np.zeros(100), SR) == 0.0)


def test_costs_are_zero_for_the_same_sound_and_ignore_level():
    a, b = _hit(DRY, 3), _hit(WET, 3)
    cost = timbre_costs([a, b], [0.1 * a, 0.7 * b], SR)
    assert np.allclose(np.diag(cost), 0.0, atol=1e-9)
    assert cost[0, 1] > 3.0 and cost[1, 0] > 3.0
    assert timbre_costs([], [a], SR).shape == (0, 1)


def test_costs_only_look_at_the_part_that_is_heard():
    """次の打が近い打では、止まった先の違いは、数えない。"""
    a, b = _hit(DRY, 3), _hit(DRY, 3)
    cut = int(0.12 * SR)
    b[cut:] = 0.5 * np.random.default_rng(9).standard_normal(b.size - cut) * np.max(np.abs(b)) * 0.5
    b = b / np.max(np.abs(b))
    assert timbre_costs([a], [b], SR)[0, 0] > 3.0
    assert timbre_costs([a[: int(0.08 * SR)]], [b], SR)[0, 0] < 1.0


def test_own_segments_start_before_the_hit_and_stop_before_the_next_one():
    x = np.arange(SR, dtype=float)
    segs = own_segments(x, SR, np.array([0.1, 0.3, 0.95]), "snare")
    lead = int(round(0.002 * SR))
    assert segs[0][0] == 4410 - lead and segs[0][-1] == 13230 - 2 * lead - 1
    assert segs[2][-1] == SR - 1  # 音の終わりまで
    assert own_segments(x, SR, np.array([0.0]), "snare")[0][0] == 0.0


def test_hits_move_to_the_sounds_with_the_same_ring():
    """前半は響かないスネア、後半は響くスネア。大きさは同じ幅で散らばっている ＝ 強さだけでは、見分けられない。"""
    n = 16
    levels = [-i * 0.9 for i in range(n)] + [-i * 0.9 - 0.45 for i in range(n)]
    x, hits = _song([DRY] * n + [WET] * n, levels)
    parts, kit, own_levels, played = _kit_and_velocities(x, hits, size=0)  # 全部の音をキットに入れてから、
    layer = kit.parts["snare"][0]
    half = hits[n].time
    # 響かない音は 1 つおき、響く音は、その間だけを残す ＝ 残らなかった音の打は、大きさの最も近い音が、反対の側の音になる
    kept = {hits[i].time for i in range(1, n, 2)} | {hits[n + i].time for i in range(0, n, 2)}
    keep = [k for k, t in enumerate(layer.source_times) if any(abs(t - u) < 0.003 for u in kept)]
    assert len(keep) == n
    layer.samples = [layer.samples[k] for k in keep]
    layer.peaks_db = [layer.peaks_db[k] for k in keep]
    layer.source_times = [layer.source_times[k] for k in keep]
    layer.features = [layer.features[k] for k in keep]

    def wrong(hs):
        return sum((h.time >= half) != (layer.source_times[_sound_index(kit, h.velocity)] >= half) for h in hs)

    moved = match_timbre(played, own_levels, kit, parts, window_db=2.0)
    assert wrong(played) >= 8
    assert wrong(moved) == 0
    assert [(h.time, h.cls) for h in moved] == [(h.time, h.cls) for h in played]
    rng = kit.level_range["snare"]
    step = (rng[1] - rng[0]) / 126.0
    for h, g, lv in zip(moved, played, own_levels):
        assert abs(level_for_velocity(h.velocity, rng) - lv) <= 2.0 + step
        if _sound_index(kit, h.velocity) == _sound_index(kit, g.velocity):
            assert h.velocity == g.velocity  # 当たる音が変わらない打は、強さも変えない

    # 鳴らすと、響くスネアの余韻が戻る（打の後ろの 150〜400 ms の大きさ）
    def tail(y):
        return np.array([np.sum(y[int((h.time + 0.15) * SR) : int((h.time + 0.40) * SR)] ** 2) for h in hits[n:]])

    ref = tail(x)
    before = 10 * np.log10(tail(render_midi(played, kit, duration=x.size / SR)) / ref + 1e-9)
    after = 10 * np.log10(tail(render_midi(moved, kit, duration=x.size / SR)) / ref + 1e-9)
    assert np.sum(before < -6.0) >= 4
    assert np.all(np.abs(after) < 6.0)


def test_nothing_changes_without_a_window_a_part_or_a_level():
    x, hits = _song([DRY, WET] * 6, [-i * 0.5 for i in range(12)])  # 大きさは、どれも違う（同じだと、片方の音には当たらない）
    parts, kit, levels, played = _kit_and_velocities(x, hits, size=0)
    assert match_timbre(played, levels, kit, parts, window_db=0.0) == played
    assert match_timbre(played, levels, kit, {}, window_db=2.0) == played
    assert match_timbre(played, [None] * len(played), kit, parts, window_db=2.0) == played
    assert match_timbre([], [], kit, parts, window_db=2.0) == []
    # 自分の音が、そのままキットに入っている打は、動かない
    assert match_timbre(played, levels, kit, parts, window_db=2.0) == played


def test_hits_too_close_to_compare_keep_their_velocity():
    x, hits = _song([DRY, WET] * 6, [-i * 0.5 for i in range(12)])  # 大きさは、どれも違う（同じだと、片方の音には当たらない）
    parts, kit, levels, played = _kit_and_velocities(x, hits, size=3)
    close = [Hit(played[0].time, "snare", played[0].velocity), Hit(played[0].time + 0.02, "snare", played[1].velocity)]
    assert match_timbre(close, levels[:2], kit, parts, window_db=3.0)[0] == close[0]


def _double(a: np.ndarray, at: float, gain: float = 0.7) -> np.ndarray:
    """`a` の `at` 秒後に、もう 1 つの短い音が入った音（採譜が取りこぼした打が、キットの音に入った形）。"""
    y = a.copy()
    k = int(at * SR)
    b = _hit(DRY, seed=99)[: y.size - k]
    y[k:] += gain * b
    return y


def test_a_sound_that_rings_twice_is_penalised_unless_the_hit_does_the_same():
    """2 つ目の音の守り: キットの音の中の 2 つ目の音が、その打の自分の音と、位置が合わないときだけ、重くする。"""
    lead = int(0.002 * SR)
    pad = lambda a: np.concatenate([np.zeros(lead), a])  # 切り出した音は、打点の 2 ms 前から始まる
    plain, at_200, at_300 = pad(_hit(WET, 1)), pad(_double(_hit(WET, 2), 0.20)), pad(_double(_hit(WET, 3), 0.30))
    sounds = [plain, at_200, at_300]
    p = second_sound_penalty([plain, at_200, plain[: int(0.21 * SR)], np.zeros(0)], sounds, SR)
    assert p[0].tolist() == [0.0, SECOND_SOUND_DB, SECOND_SOUND_DB]  # 1 つだけ鳴る打
    assert p[1].tolist() == [0.0, 0.0, SECOND_SOUND_DB]  # 自分も 0.2 秒後に鳴る打（音が 1 つの方は、重くしない ＝ 音色の差が決める）
    assert p[2].tolist() == [0.0, 0.0, 0.0]  # 0.21 秒で次の打が止める ＝ 2 つ目の音は、聞こえない
    assert p[3].tolist() == [0.0, 0.0, 0.0]
    assert not np.any(second_sound_penalty([plain], [plain, plain], SR))


def test_match_timbre_avoids_the_sound_that_rings_twice():
    """余韻の長い打に、「0.25 秒後にもう 1 度鳴る音」が当たらない（守りが無いと、余韻の区切りのエネルギーが近いので、当たりうる）。"""
    x, hits = _song([WET] * 12, [-0.25 * k for k in range(12)])
    parts, kit, levels, given = _kit_and_velocities(x, hits, 12)
    layer = kit.parts["snare"][0]
    order = np.argsort(layer.peaks_db)
    odd = int(order[5])
    layer.samples[odd] = _double(layer.samples[odd], 0.25, gain=float(np.max(np.abs(layer.samples[odd]))) * 0.7)
    base = [_sound_index(kit, h.velocity) for h in given]
    moved = [_sound_index(kit, h.velocity) for h in match_timbre(given, levels, kit, parts, 2.0)]
    pos = int(np.flatnonzero(np.argsort(np.array(layer.peaks_db)) == odd)[0])  # `_sound_index` は、入っている順の番号
    assert base.count(odd) >= 1 and moved.count(odd) == 0, (base, moved, pos)
