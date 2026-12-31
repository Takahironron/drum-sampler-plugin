"""合成音で、切り出し → 層 → 再生 の通しを確かめる。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import Hit, multi_resolution_stft_distance  # noqa: E402
from drumeval.extract import build_kit, cut_segments, estimate_velocities, load_kit, render_kit, save_kit, select_isolated_hits  # noqa: E402
from drumeval.synth import render  # noqa: E402


def _sparse_pattern(n_bars: int = 8, bpm: float = 100.0) -> list[Hit]:
    """切り出せる打が十分にある、間の空いたパターン（強さも散らす）。"""
    beat = 60.0 / bpm
    rng = np.random.default_rng(0)
    hits = []
    for bar in range(n_bars):
        t0 = 0.1 + bar * 4 * beat
        hits.append(Hit(t0, "kick", int(rng.integers(60, 128))))
        hits.append(Hit(t0 + beat, "snare", int(rng.integers(60, 128))))
        hits.append(Hit(t0 + 2 * beat, "kick", int(rng.integers(60, 128))))
        hits.append(Hit(t0 + 3 * beat, "hihat_closed", int(rng.integers(40, 128))))
        hits.append(Hit(t0 + 3.5 * beat, "hihat_closed", int(rng.integers(40, 128))))
    return hits


def test_isolated_selection_skips_overlaps():
    hits = [Hit(0.0, "kick"), Hit(0.01, "hihat"), Hit(1.0, "snare"), Hit(1.05, "kick"), Hit(2.0, "kick")]
    iso = select_isolated_hits(hits, pre_sec=0.1, post_sec=0.15)
    assert [h.time for h, _ in iso] == [2.0]


def test_extract_and_rerender_is_close_to_original():
    sr = 44100
    ref = _sparse_pattern()
    x = render(ref, sr=sr)
    segs = cut_segments(x, sr, ref)
    assert len(segs) == len(ref)  # すべて重ならない
    kit = build_kit(segs, sr, n_layers=3, round_robin=2)
    assert set(kit.parts) == {"kick", "snare", "hihat"}
    assert len(kit.parts["kick"]) == 3
    y = render_kit(ref, kit, duration=x.size / sr)
    d_same = multi_resolution_stft_distance(x, y)
    # 種類を入れ替えて鳴らしたものより明確に近い
    swapped = [Hit(h.time, {"kick": "snare", "snare": "kick"}.get(h.cls, h.cls), h.velocity) for h in ref]
    d_swapped = multi_resolution_stft_distance(x, render_kit(swapped, kit, duration=x.size / sr))
    assert d_same["total"] < 0.5 * d_swapped["total"], (d_same, d_swapped)


def test_few_hits_reduce_layers():
    sr = 22050
    ref = [Hit(0.1, "kick", 100), Hit(1.0, "kick", 60), Hit(2.0, "snare", 110)]
    x = render(ref, sr=sr)
    kit = build_kit(cut_segments(x, sr, ref), sr, n_layers=3)
    assert len(kit.parts["kick"]) == 2
    assert len(kit.parts["snare"]) == 1


def test_velocity_estimate_tracks_level():
    sr = 22050
    ref = [Hit(0.1, "kick", 40), Hit(1.0, "kick", 90), Hit(2.0, "kick", 127)]
    x = render(ref, sr=sr)
    est = estimate_velocities([Hit(h.time, h.cls, None) for h in ref], None, x, sr)
    vs = [h.velocity for h in est]
    assert vs == sorted(vs) and vs[0] == 30 and vs[-1] == 127


def test_kit_roundtrip(tmp_path):
    sr = 22050
    ref = _sparse_pattern(2)
    x = render(ref, sr=sr)
    kit = build_kit(cut_segments(x, sr, ref), sr)
    save_kit(kit, tmp_path / "kit")
    back = load_kit(tmp_path / "kit")
    assert back.sr == sr
    assert {c: back.n_samples(c) for c in back.parts} == {c: kit.n_samples(c) for c in kit.parts}
    assert (tmp_path / "kit" / "kit.json").exists()


def test_feature_kit_with_gain_and_choke_is_closer_than_3x3():
    """特徴で選ぶ代表音＋音量合わせ＋チョークは、3 層 × 3 音より元に近い（合成音）。"""
    from drumeval.extract import build_kit_by_features, hit_segments_from_parts, segment_features
    from drumeval.labels import to_coarse

    sr = 22050
    rng = np.random.default_rng(5)
    ref = _sparse_pattern(12)
    # 開いたハイハットを混ぜて奏法の違いを作る
    ref = [Hit(h.time, "hihat_open" if (h.cls == "hihat_closed" and rng.random() < 0.3) else h.cls, h.velocity) for h in ref]
    dur = max(h.time for h in ref) + 1.5
    parts = {}
    mix = np.zeros(int(dur * sr))
    for cls in ("kick", "snare", "hihat"):
        part = render([h for h in ref if to_coarse(h.cls) == cls], sr=sr, duration=dur, variation=0.0)
        parts[cls] = (part, sr)
        mix += part
    segs = cut_segments(x := mix, sr, ref)  # noqa: F841  （混合からの切り出しは使わない）
    from drumeval.extract import cut_segments_from_parts

    segs_p = cut_segments_from_parts(parts, ref)
    own = hit_segments_from_parts(parts, ref)
    levels = [20 * np.log10(np.max(np.abs(a)) + 1e-9) if a is not None else None for a in own]
    feats = [segment_features(a, sr) if a is not None else None for a in own]
    kit_a = build_kit(segs_p, sr)
    kit_c = build_kit_by_features(segs_p, sr, n_per_class=8)
    assert kit_c.n_samples("hihat") <= 8 and kit_c.feat_norm["hihat"]
    ya = render_kit(ref, kit_a, duration=dur)
    yc = render_kit(ref, kit_c, duration=dur, hit_levels_db=levels, hit_features=feats, gain_match=True, choke=True)
    da = multi_resolution_stft_distance(mix, ya)["total"]
    dc = multi_resolution_stft_distance(mix, yc)["total"]
    assert dc < da, (da, dc)
    # 保存と読み込みで特徴も残る
    import tempfile

    d = Path(tempfile.mkdtemp()) / "kit"
    save_kit(kit_c, d)
    back = load_kit(d)
    assert back.feat_norm.keys() == kit_c.feat_norm.keys()
    assert back.pick_nearest("kick", feats[0]) is not None


def test_onset_lag_handles_short_samples():
    from drumeval.extract import _onset_lag

    sr = 44100
    rng = np.random.default_rng(0)
    target = rng.standard_normal(2000)
    # 短い音（40 ms 未満）でも落ちない
    for n in (5, 16, 100, 587, 1500):
        lag = _onset_lag(target, rng.standard_normal(n), sr)
        assert isinstance(lag, int)
    # ずらした音は元の位置に戻る
    pulse = np.zeros(4000)
    pulse[1000:1100] = np.hanning(100)
    shifted = np.roll(pulse, 200)  # 200 サンプル遅れ
    assert _onset_lag(pulse, shifted, sr) == -200


def test_segment_limit_is_longer_for_cymbals():
    """区間の上限は種類ごと。シンバルは 4 秒まで取り、余韻を切らない（全種類 1.5 秒だと高域が減る）。"""
    from drumeval.extract import cut_segments_from_parts, hit_segments_from_parts, max_len_for, self_render_from_parts

    sr = 8000
    n = sr * 10
    rng = np.random.default_rng(0)
    cym = np.zeros(n)
    cym[sr : sr * 6] = rng.standard_normal(sr * 5) * np.exp(-np.arange(sr * 5) / (1.5 * sr))  # 1 秒目に打って 5 秒鳴る
    kick = np.zeros(n)
    kick[sr * 2 : sr * 5] = rng.standard_normal(sr * 3) * 0.1
    parts = {"cymbal": (cym, sr), "kick": (kick, sr)}
    hits = [Hit(1.0, "crash", 100), Hit(2.0, "kick", 100)]
    assert max_len_for("cymbal") == 4.0 and max_len_for("kick") == 1.5 and max_len_for("cymbal", 1.5) == 1.5
    own = hit_segments_from_parts(parts, hits)
    assert abs(own[0].size / sr - 4.0) < 0.01 and abs(own[1].size / sr - 1.5) < 0.01
    segs = {s.cls: s for s in cut_segments_from_parts(parts, hits)}
    assert segs["cymbal"].audio.size / sr > 3.9 and segs["kick"].audio.size / sr < 1.6
    y = self_render_from_parts(parts, hits, 10.0)
    assert np.sum(y[int(3.0 * sr) : int(4.9 * sr)] ** 2) > 0.5 * np.sum(cym[int(3.0 * sr) : int(4.9 * sr)] ** 2)  # 2〜4 秒後の余韻も鳴る
    short = self_render_from_parts(parts, hits, 10.0, max_len_sec=1.5)
    assert np.sum(short[int(3.0 * sr) : int(4.9 * sr)] ** 2) < 0.2 * np.sum(cym[int(3.0 * sr) : int(4.9 * sr)] ** 2)


def test_level_tail_hits_counts_hits_whose_level_comes_from_the_next_attack():
    """`level_tail_hits`（正解の要らない数）: 打の大きさを測る区間の終わり（次の打の立ち上がりの頭）を切ると、大きさが 3 dB を超えて
    下がる打を、種類ごとに数える。次の打で終わらない区間の打（最後の打、次の打が遠い打）は、下がらない。"""
    from drumeval.extract import LEVEL_TAIL_DB, LEVEL_TAIL_TRIM_SEC, SAMPLE_LEAD_SEC, level_tail_hits

    assert LEVEL_TAIL_TRIM_SEC == 2 * SAMPLE_LEAD_SEC and LEVEL_TAIL_DB == 3.0  # キットの音の切り出しの終わりと、同じ長さ
    sr = 8000
    x = np.zeros(sr * 4)

    def burst(at_sec: float, amp: float, lead_sec: float = 0.0) -> None:  # `lead_sec` だけ、打点より前から鳴り始める音
        a = int(round((at_sec - lead_sec) * sr))
        n = int(0.05 * sr)
        x[a : a + n] += amp * np.exp(-np.arange(n) / (0.01 * sr))

    burst(0.5, 0.05)  # 弱い打（ゴーストノート）
    burst(0.7, 1.0, 0.002)  # 強い打。音は、打点の 2 ms 前から立ち上がる ＝ 弱い打の区間の終わりに、頭が入る（26 dB 大きい）
    burst(1.0, 0.8, 0.002)  # 前の打と、ほぼ同じ大きさの打（頭が入っても、3 dB を超えては、変わらない）
    burst(3.0, 0.5)  # 離れた打
    hits = [Hit(0.5, "snare", 30), Hit(0.7, "snare", 120), Hit(1.0, "snare", 110), Hit(3.0, "snare", 100), Hit(1.5, "kick", 100)]
    parts = {"snare": (x, sr), "kick": (np.full(sr * 4, 0.3), sr)}
    assert level_tail_hits(parts, hits) == {"snare": (1, 4), "kick": (0, 1)}
    assert level_tail_hits(parts, hits, drop_db=30.0)["snare"] == (0, 4)  # 26 dB の差は、30 dB のしきい値では、数えない
    assert level_tail_hits(parts, hits, trim_sec=0.001)["snare"] == (0, 4)  # 1 ms だけ切っても、2 ms 前からの頭は、残る
    assert level_tail_hits({"snare": (x, sr)}, hits) == {"snare": (1, 4)}  # パートの音の無い種類は、数えない
    assert level_tail_hits(parts, []) == {}


def test_hit_segments_end_trim_keeps_the_next_attack_out_of_a_weak_hit():
    """`end_trim_sec`（試し）: 次の打で終わる区間を、次の打点の手前で切る。次の強い打の立ち上がりが、弱い打の区間の終わりに
    入って、弱い打が、強い打の頭の大きさで測られるのを防ぐ。既定（0）は、いまのまま。"""
    from drumeval.extract import hit_segments_from_parts, max_len_for

    sr = 8000
    x = np.zeros(sr * 4)

    def burst(at_sec: float, amp: float, lead_sec: float = 0.0) -> None:  # `lead_sec` だけ、打点より前から鳴り始める音
        a = int(round((at_sec - lead_sec) * sr))
        n = int(0.05 * sr)
        x[a : a + n] += amp * np.exp(-np.arange(n) / (0.01 * sr))

    burst(0.5, 0.05)  # 弱い打（ゴーストノート）
    burst(0.7, 1.0, 0.002)  # 強い打。音は、打点の 2 ms 前から立ち上がる（打点が、音の立ち上がりより後ろにある）
    burst(3.0, 0.5)  # 離れた打
    hits = [Hit(0.5, "snare", 30), Hit(0.7, "snare", 120), Hit(3.0, "snare", 100)]
    parts = {"snare": (x, sr)}

    def peak(seg: np.ndarray) -> float:
        return float(np.max(np.abs(seg)))

    plain = hit_segments_from_parts(parts, hits)
    assert peak(plain[0]) == 1.0  # いまの決め方: 弱い打の区間の終わりに、次の打の頭が入る ＝ 20 倍の大きさで測られる
    same = hit_segments_from_parts(parts, hits, end_trim_sec=0.0)
    assert all(np.array_equal(a, b) for a, b in zip(plain, same))
    cut = hit_segments_from_parts(parts, hits, end_trim_sec=0.004)
    assert abs(peak(cut[0]) - 0.05) < 1e-12  # 手前で切ると、弱い打の、自分の大きさ
    assert plain[0].size - cut[0].size == int(round(0.004 * sr))
    # 次の打が、区間の上限より先にある打と、最後の打は、切らない（次の打で終わる区間ではない）
    assert cut[1].size == plain[1].size == int(max_len_for("snare") * sr) and peak(cut[1]) == peak(plain[1])
    assert cut[2].size == plain[2].size and peak(cut[2]) == 0.5
    # 打の間が短くても、区間は、5 ms より短くしない
    close = [Hit(1.000, "kick", 100), Hit(1.006, "kick", 100)]
    y = np.ones(sr * 2)
    assert hit_segments_from_parts({"kick": (y, sr)}, close)[0].size == int(0.006 * sr)
    assert hit_segments_from_parts({"kick": (y, sr)}, close, end_trim_sec=0.004)[0].size == int(0.005 * sr)



# ---------------------------------------------------------------------------
# キットと MIDI の約束（強さ ↔ 音量、立ち上がりの位置、MIDI だけで鳴らす）
# ---------------------------------------------------------------------------

def test_velocity_and_level_round_trip():
    """強さ 1〜127 は、その種類の打の音量の範囲に dB で線形に対応する。往復しても 0.13 dB 以内。"""
    from drumeval.extract import level_for_velocity, level_range_for, velocity_for_level

    rng = level_range_for([-20.0, -8.0, -3.0])
    assert rng == (-33.0, -3.0)  # 上限は最も大きい打、下限は 30 dB 下
    assert velocity_for_level(-3.0, rng) == 127 and velocity_for_level(-33.0, rng) == 1 and velocity_for_level(-60.0, rng) == 1
    for level in (-30.0, -20.0, -11.3, -3.0):
        assert abs(level_for_velocity(velocity_for_level(level, rng), rng) - level) <= 30.0 / 126 / 2 + 1e-9
    assert level_range_for([-5.0, -5.0, -5.0]) == (-35.0, -5.0)  # 全部同じ大きさ（打ち込み）でも、強さを下げれば小さく鳴る
    assert level_range_for([-50.0, -5.0]) == (-50.0, -5.0)  # 30 dB より小さい打があれば、そこまで広げる
    assert level_range_for([]) == (-30.0, 0.0)
    assert level_for_velocity(None, rng) == -3.0


def test_refine_onsets_moves_hits_to_the_attack():
    """採譜の時刻がずれていても（±8 ms）、そのパートの音の立ち上がりに合わせ直す。音の無い打は動かさない。"""
    from drumeval.extract import refine_onsets

    sr = 44100
    rng = np.random.default_rng(0)
    true = [0.5, 0.9, 1.3, 1.7, 2.1]
    x = np.zeros(int(3.0 * sr))
    for i, t in enumerate(true):
        n = int(0.3 * sr)
        x[int(t * sr) : int(t * sr) + n] += rng.standard_normal(n) * np.exp(-np.arange(n) / (0.05 * sr)) * (0.8 if i % 2 == 0 else 0.3)
    jitter = [0.008, -0.007, 0.004, -0.008, 0.006]
    hits = [Hit(t + j, "snare", None) for t, j in zip(true, jitter)] + [Hit(2.7, "snare", None), Hit(1.0, "kick", None)]
    out = refine_onsets({"snare": (x, sr)}, hits)
    assert len(out) == len(hits)
    for h, t in zip(out[:5], true):
        assert abs(h.time - t) < 0.0015, (h.time, t)
    assert out[5].time == 2.7  # 音が無い（立ち上がりが無い）打はそのまま
    assert out[6].time == 1.0  # パートの無い種類はそのまま


def test_render_midi_picks_nearest_level_and_matches_gain(tmp_path):
    """MIDI だけで鳴らす: 強さから目標の音量を決め、音量の最も近い音を選び、音量を目標に合わせる。立ち上がりは打点に重なる。"""
    from drumeval.extract import SAMPLE_LEAD_SEC, Kit, Layer, level_range_for, load_kit, render_midi, save_kit, velocity_for_level

    sr = 22050
    lead = int(round(SAMPLE_LEAD_SEC * sr))
    n = int(0.2 * sr)
    t = np.arange(n) / sr

    def tone(freq: float, peak_db: float) -> np.ndarray:
        s = np.sin(2 * np.pi * freq * t) * np.exp(-t / 0.05)
        s = s / np.max(np.abs(s)) * 10 ** (peak_db / 20)
        return np.concatenate([np.zeros(lead), s])  # 切り出した音と同じく、立ち上がりは頭から lead の位置

    layer = Layer(1, 127, samples=[tone(300.0, -20.0), tone(900.0, -10.0), tone(2700.0, -3.0)], source_times=[0.0, 1.0, 2.0],
                  peaks_db=[-20.0, -10.0, -3.0])
    kit = Kit(sr, {"snare": [layer]}, level_range={"snare": level_range_for([-25.0, -12.0, -3.0])})
    targets = [(-12.0, 900.0), (-3.0, 2700.0), (-25.0, 300.0), (-12.0, 900.0)]  # (音量, 選ばれるはずの音の周波数)
    hits = [Hit(0.5 + 0.5 * i, "snare", velocity_for_level(level, kit.level_range["snare"])) for i, (level, _) in enumerate(targets)]
    y = render_midi(hits, kit, duration=3.0, choke=False)
    for h, (level, freq) in zip(hits, targets):
        a = int(round(h.time * sr))
        seg = y[a : a + n]
        assert abs(20 * np.log10(np.max(np.abs(seg))) - level) < 0.3  # 音量は目標どおり（強さの刻みは 0.24 dB）
        spec = np.abs(np.fft.rfft(seg * np.hanning(seg.size)))
        assert abs(np.fft.rfftfreq(seg.size, 1 / sr)[int(np.argmax(spec))] - freq) < 30.0  # 音量の最も近い音が選ばれる
        assert np.max(np.abs(y[max(a - lead - 5, 0) : a - 1])) < 1e-9 and np.max(np.abs(y[a : a + 40])) > 1e-3  # 立ち上がりは打点から
    # 同じ強さが続くと同じ音（neighbours=1）。2 にすると次に近い音と交互になる
    y2 = render_midi(hits, kit, duration=3.0, choke=False, neighbours=2)
    assert not np.allclose(y, y2)
    # 約束はキットと一緒に保存される
    save_kit(kit, tmp_path / "kit")
    again = load_kit(tmp_path / "kit")
    assert again.level_range == kit.level_range
    assert np.allclose(render_midi(hits, again, duration=3.0, choke=False), y, atol=1e-5)  # WAV は 24 bit


def test_silent_hits_marks_hits_far_below_the_loud_ones():
    """その種類の大きい打より 40 dB 以上小さい打（と、区間の取れない打）だけを「音の無い打」にする。種類ごとに判断する。"""
    from drumeval.extract import silent_hits

    hits = [Hit(0.1 * i, "kick", None) for i in range(6)] + [Hit(1.0, "snare", None), Hit(1.2, "snare", None), Hit(2.0, "tom", None)]
    levels = [-3.0, -6.0, -20.0, -42.0, -50.0, None, -30.0, -31.0, None]
    #          大     大     小      ゴースト 無音   区間なし  スネアは全部小さいが、スネアの中では大きい  タムは音量が 1 つも無い
    assert silent_hits(hits, levels) == [False, False, False, False, True, True, False, False, True]
    assert silent_hits(hits, levels, floor_db=-30.0)[3] is True  # 下限を上げると、小さい打も除く
    assert silent_hits([], []) == []


def test_low_confidence_segments_do_not_become_kit_samples(tmp_path):
    """分離の確からしさの低い打（他の音と重なった打）は、代表音にしない。確からしさはキットと一緒に保存される。"""
    from drumeval.extract import Segment, attach_confidence, build_kit_by_features, confident_segments, load_kit, save_kit

    sr = 22050
    rng = np.random.default_rng(0)
    t = np.arange(int(0.2 * sr)) / sr

    def seg(i: int, conf: float | None) -> Segment:
        a = rng.standard_normal(t.size) * np.exp(-t / (0.02 + 0.002 * i)) * (0.2 + 0.03 * i)
        return Segment("hihat", 0.25 * i, a, 20 * np.log10(np.max(np.abs(a))), conf)

    confs = [0.95, 0.4, 0.9, 0.3, 0.85, 0.5, 0.97, 0.2, 0.92, 0.88]
    segs = [seg(i, c) for i, c in enumerate(confs)]
    kept = confident_segments(segs)
    assert [s.confidence for s in kept] == [0.95, 0.9, 0.85, 0.97, 0.92, 0.88]  # 0.8 以上
    kit = build_kit_by_features(segs, sr, n_per_class=24)
    assert sorted(kit.parts["hihat"][0].confidences) == sorted(c for c in confs if c >= 0.8)
    assert sorted(kit.parts["hihat"][0].source_times) == sorted(0.25 * i for i, c in enumerate(confs) if c >= 0.8)
    assert kit.n_samples("hihat") == 6 and build_kit_by_features(segs, sr, n_per_class=24, min_confidence=0.0).n_samples("hihat") == 10
    # どの打も重なっている種類では、確からしい方の半分を残す（下限は、0.8 とその種類の中央値の小さい方）
    low = [seg(i, c) for i, c in enumerate([0.3, 0.5, 0.2, 0.6, 0.4, 0.1])]
    assert sorted(s.confidence for s in confident_segments(low)) == [0.4, 0.5, 0.6]
    # 確からしさの分からない区間（分離ツールのパート別ステムから切ったときなど）は、そのまま全部が候補
    unknown = [seg(i, None) for i in range(5)]
    assert confident_segments(unknown) == unknown and confident_segments([]) == []
    # 打の並びから区間に付ける
    hits = [Hit(s.time, "hihat_closed", None) for s in unknown]
    attach_confidence(unknown, hits, [0.1, 0.2, 0.3, 0.4, 0.5])
    assert [s.confidence for s in unknown] == [0.1, 0.2, 0.3, 0.4, 0.5]
    save_kit(kit, tmp_path / "kit")
    assert load_kit(tmp_path / "kit").parts["hihat"][0].confidences == kit.parts["hihat"][0].confidences


# ---------------------------------------------------------------------------
# 打点の合わせ直し（2026-11-17: 区分 A の a07 で「MIDI だけだとキックが悪い」。1 打ごとに立ち上がりを探す方法が、キックの 1 割を
# 5 ms 以上ずらしていた。種類ごとのひな形に合わせる方法に替えた）
# ---------------------------------------------------------------------------

def _kick_part(sr: int, true: list[float], gains: list[float], seed: int = 1) -> np.ndarray:
    """ゆっくり立ち上がる低い音（キックの胴）。分離の窓による前ぶれ（20 ms かけて上がる小さい雑音）と、
    3 つに 1 つは 10 ms 前に小さい音（他の太鼓の漏れ）が付く。"""
    rng = np.random.default_rng(seed)
    x = np.zeros(int((max(true) + 1.0) * sr))
    n = int(0.5 * sr)
    t = np.arange(n) / sr
    body = np.sin(2 * np.pi * 55 * t) * (1 - np.exp(-t / 0.004)) * np.exp(-t / 0.12)
    pre_n = int(0.02 * sr)
    click = rng.standard_normal(int(0.002 * sr)) * 0.08
    for k, (tt, g) in enumerate(zip(true, gains)):
        a = int(round(tt * sr))
        x[a : a + n] += body * g
        x[a - pre_n : a] += rng.standard_normal(pre_n) * np.linspace(0, 1, pre_n) ** 2 * 0.03 * g
        if k % 3 == 1:
            b = a - int(0.010 * sr)
            x[b : b + click.size] += click
    return x


def test_refine_onsets_puts_every_hit_at_the_same_point_of_its_attack():
    """同じ種類の打は、立ち上がりの同じ位置に時刻がそろう（どの音をどの打に置いても位置が合う）。
    前の打の余韻の途中の打も、手前に小さい音がある打も、採譜の時刻が ±8 ms ずれていても。"""
    from drumeval.extract import refine_onsets

    sr = 44100
    true = [0.50, 1.00, 1.22, 1.90, 2.35, 2.55, 3.20, 3.80, 4.05, 4.70, 5.30, 5.52]
    gains = [1.0, 0.6, 0.9, 1.0, 0.5, 0.8, 1.0, 0.7, 0.9, 1.0, 0.6, 0.8]
    x = _kick_part(sr, true, gains)
    jitter = np.random.default_rng(2).uniform(-0.008, 0.008, len(true))
    hits = [Hit(t + j, "kick", None) for t, j in zip(true, jitter)]
    stats: dict = {}
    out = refine_onsets({"kick": (x, sr)}, hits, stats=stats)
    err = np.array([h.time - t for h, t in zip(out, true)]) * 1000
    assert err.max() - err.min() < 1.0, err  # 打ごとのばらつきは 1 ms 未満
    assert len(stats["corr"]) == len(hits) and all(0.9 < c <= 1.0 + 1e-9 for c in stats["corr"]), stats  # 同じ形の打は、ひな形との相関が 1 に近い
    assert -0.5 < np.median(err) < 2.0, err  # 立ち上がりの頭の近く（頭より少し後ろ。切り出しは、その 2 ms 前から）
    # 正解の時刻そのものを渡しても、ばらつきを増やさない
    out0 = refine_onsets({"kick": (x, sr)}, [Hit(t, "kick", None) for t in true])
    err0 = np.array([h.time - t for h, t in zip(out0, true)]) * 1000
    assert err0.max() - err0.min() < 1.0, err0


def test_refine_onsets_does_not_pull_grace_notes_onto_the_next_hit():
    """装飾音（30 ms 後に大きい打が続く小さい打）を、次の打の立ち上がりへ動かさない。順序も変えない。"""
    from drumeval.extract import refine_onsets

    sr = 44100
    rng = np.random.default_rng(3)
    true = [0.5, 0.53, 1.0, 1.4, 1.43, 2.0, 2.5, 3.0]
    x = np.zeros(int(4 * sr))
    m = int(0.2 * sr)
    burst = rng.standard_normal(m) * np.exp(-np.arange(m) / (0.03 * sr))
    for t in true:
        a = int(round(t * sr))
        x[a : a + m] += burst * (0.4 if t in (0.5, 1.4) else 1.0)
    hits = [Hit(t + j, "snare", None) for t, j in zip(true, rng.uniform(-0.006, 0.006, len(true)))]
    out = refine_onsets({"snare": (x, sr)}, hits)
    err = (np.array([h.time for h in out]) - np.array(true)) * 1000
    assert np.max(np.abs(err)) < 2.0, err
    assert [h.time for h in out] == sorted(h.time for h in out)


def _hat_part(sr: int, true: list[float], gains: list[float], ramp: float = 0.25, seed: int = 3) -> np.ndarray:
    """鋭く立ち上がる雑音（ハイハット）。`ramp` > 0 なら、各打の 15 ms 手前から、打の大きさの `ramp` 倍まで、ゆっくり大きくなる雑音が付く
    （打の手前から鳴っている、ほかの音のにじみや、分離の前ぶれ）。"""
    rng = np.random.default_rng(seed)
    x = np.zeros(int((max(true) + 1.0) * sr))
    n, pre_n = int(0.12 * sr), int(0.015 * sr)
    for tt, g in zip(true, gains):
        a = int(round(tt * sr))
        x[a : a + n] += rng.standard_normal(n) * np.exp(-np.arange(n) / (0.03 * sr)) * g
        if ramp > 0:
            x[a - pre_n : a] += rng.standard_normal(pre_n) * np.linspace(0, 1, pre_n) * ramp * g
    return x


def test_parse_onset_rule():
    """立ち上がりの位置の決め方の書き方: valley、first-rise、first-rise:割合。知らない書き方は、黙って既定にしないで、止まる。"""
    import pytest

    from drumeval.extract import ONSET_RULES, parse_onset_rule

    assert ONSET_RULES == ("valley", "first-rise")
    assert parse_onset_rule("valley") == ("valley", None)
    assert parse_onset_rule("first-rise") == ("first-rise", None)
    assert parse_onset_rule("first-rise:0.2") == ("first-rise", 0.2)
    assert parse_onset_rule("first-rise:1") == ("first-rise", 1.0)
    for bad in ("", "rise", "valley:0.2", "first-rise:0", "first-rise:1.5", "first-rise:-0.1", "first-rise:x", "First-Rise"):
        with pytest.raises(ValueError):
            parse_onset_rule(bad)


def test_first_rise_position_skips_a_slow_ramp_before_the_attack():
    """最初の「はっきりした上がり」の位置: 打の手前の、ゆるい坂は、床に入れる（坂の途中を、立ち上がりとみなさない）。
    床が平らなら、谷から山までの 10% と、同じ位置。上がりの無いひな形では、None。"""
    from drumeval.extract import _first_rise_position

    rate, rise = 4000.0, 0.1  # 0.25 ms 刻み
    attack = np.array([0.25, 0.4375, 0.625, 0.8125, 1.0])  # 点 120〜124（1 ms で、山まで）
    tail = np.linspace(1.0, 0.6, 76)[1:]
    ramp = np.concatenate([np.zeros(60), np.linspace(0.0, 0.25, 61)[:-1], attack, tail])  # 点 60〜120 が、ゆるい坂（15 ms で 0.25 まで）
    k, f = _first_rise_position(ramp, 4, 124, rate, rise, 0.25)
    assert k == 121 and 120.0 < k + f < 120.5, (k, f)  # 坂の終わり（点 120）の、すぐ後 ＝ 鋭い上がりの頭
    assert _first_rise_position(ramp, 4, 124, rate, rise, 0.15)[0] == 121
    # 床が平ら: 0 から山までの 10% を、最初に超える位置（"valley" と同じ）
    flat = np.concatenate([np.zeros(121), [0.25, 0.5, 0.75, 1.0], tail])
    k, f = _first_rise_position(flat, 4, 124, rate, rise, 0.25)
    assert k == 121 and abs((k + f) - 120.4) < 1e-9, (k, f)
    # 割合が小さすぎると、坂を「はっきりした上がり」とみなす（坂の 2 ms の上がりは、鋭い上がりの 0.04 倍）
    k, f = _first_rise_position(ramp, 4, 124, rate, rise, 0.03)
    assert k + f < 100.0, (k, f)
    # 上がりの無いひな形、短すぎる区間
    assert _first_rise_position(np.linspace(1.0, 0.0, 200), 4, 124, rate, rise, 0.25) is None
    assert _first_rise_position(np.ones(200), 4, 124, rate, rise, 0.25) is None
    assert _first_rise_position(ramp, 120, 124, rate, rise, 0.25) is None


def test_refine_onsets_first_rise_is_not_pulled_early_by_sound_before_the_hits():
    """打の手前から音のあるパート（ライドの中のハイハット、曲から分けたステム）では、既定の決め方（"valley"）は、その種類の打を、
    まとめて早く出す。試しの決め方（"first-rise"）は、鋭い上がりの頭に置く。変わるのは、種類ごとの一定の量だけ（打ごとの合わせ方は、同じ）。"""
    from drumeval.extract import refine_onsets

    sr = 44100
    true = [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25]
    gains = [1.0, 0.6, 0.9, 0.5, 1.0, 0.7, 0.8, 0.6, 1.0, 0.5, 0.9, 0.7]
    jitter = np.random.default_rng(5).uniform(-0.008, 0.008, len(true))
    hits = [Hit(t + j, "hihat", None) for t, j in zip(true, jitter)]
    parts = {"hihat": (_hat_part(sr, true, gains), sr)}
    stats_v, stats_f = {}, {}
    valley = refine_onsets(parts, hits, stats=stats_v)
    first = refine_onsets(parts, hits, stats=stats_f, onset_rule="first-rise")
    err_v = np.array([h.time - t for h, t in zip(valley, true)]) * 1000
    err_f = np.array([h.time - t for h, t in zip(first, true)]) * 1000
    assert np.median(err_v) < -5.0, err_v  # 既定: 坂の途中（谷から山までの 10%）＝ 5 ms 以上、早い
    assert abs(np.median(err_f)) < 1.0, err_f  # 試し: 鋭い上がりの頭
    assert np.ptp(err_f - err_v) < 1e-6 and stats_v["corr"] == stats_f["corr"]  # 違いは、一定の量だけ
    assert err_f.max() - err_f.min() < 1.5, err_f
    # 既定は、"valley" と書いたときと、同じ結果（プラグインと同じ決め方）
    assert refine_onsets(parts, hits, onset_rule="valley") == valley
    # 全部の種類に同じ割合（"first-rise:0.2"）でも、同じ所
    same = refine_onsets(parts, hits, onset_rule="first-rise:0.2")
    assert abs(np.median([h.time - t for h, t in zip(same, true)])) < 0.001
    # 打の手前に音の無いパートでは、2 つの決め方は、ほぼ同じ時刻
    clean = {"hihat": (_hat_part(sr, true, gains, ramp=0.0), sr)}
    d = np.array([a.time - b.time for a, b in zip(refine_onsets(clean, hits, onset_rule="first-rise"), refine_onsets(clean, hits))]) * 1000
    assert np.max(np.abs(d)) < 0.5, d


def test_refine_onsets_first_rise_keeps_the_kick_at_its_first_small_rise():
    """キックは、頭の小さい立ち上がりの後に、低い音の大きい山が来る。試しの決め方でも、頭の方に置く（山の方へ、遅らせない）。"""
    from drumeval.extract import FIRST_RISE_SHARE, FIRST_RISE_SHARE_DEFAULT, refine_onsets

    sr = 44100
    true = [0.50, 1.00, 1.22, 1.90, 2.35, 2.55, 3.20, 3.80, 4.05, 4.70, 5.30, 5.52]
    gains = [1.0, 0.6, 0.9, 1.0, 0.5, 0.8, 1.0, 0.7, 0.9, 1.0, 0.6, 0.8]
    x = _kick_part(sr, true, gains)
    hits = [Hit(t, "kick", None) for t in true]
    err_v = np.array([h.time - t for h, t in zip(refine_onsets({"kick": (x, sr)}, hits), true)]) * 1000
    err_f = np.array([h.time - t for h, t in zip(refine_onsets({"kick": (x, sr)}, hits, onset_rule="first-rise"), true)]) * 1000
    assert FIRST_RISE_SHARE["kick"] < FIRST_RISE_SHARE_DEFAULT
    assert -0.5 < np.median(err_f) < 2.5 and abs(np.median(err_f) - np.median(err_v)) < 1.0, (err_v, err_f)


def test_refine_onsets_reports_the_gap_between_the_two_onset_rules():
    """`stats["rise_gap_ms"]`: 2 つの決め方の、立ち上がりの位置の差（first-rise − valley、ms）。正解が要らない目安。
    打の手前から音のあるパートでは大きく、無いパートでは小さい。どちらの決め方で合わせた回でも同じ値で、2 つの回の時刻の差と同じ。
    ひな形を作れない種類（打が 4 つ未満）と、パートの無い種類には、値が無い。"""
    from drumeval.extract import refine_onsets

    sr = 44100
    true = [0.50, 0.75, 1.00, 1.25, 1.50, 1.75, 2.00, 2.25, 2.50, 2.75, 3.00, 3.25]
    gains = [1.0, 0.6, 0.9, 0.5, 1.0, 0.7, 0.8, 0.6, 1.0, 0.5, 0.9, 0.7]
    hits = [Hit(t + 0.004, "hihat", None) for t in true] + [Hit(t, "snare", None) for t in true[:3]] + [Hit(1.0, "tom", None)]
    clean = _hat_part(sr, true, gains, ramp=0.0)
    parts = {"hihat": (_hat_part(sr, true, gains), sr), "snare": (clean, sr)}
    stats_v, stats_f, stats_s = {}, {}, {}
    valley = refine_onsets(parts, hits, stats=stats_v)
    first = refine_onsets(parts, hits, stats=stats_f, onset_rule="first-rise")
    refine_onsets(parts, hits, stats=stats_s, onset_rule="first-rise:0.5")
    assert set(stats_v["rise_gap_ms"]) == {"hihat"}  # スネアは 3 打（ひな形を作らない）、タムはパートが無い
    gap = stats_v["rise_gap_ms"]["hihat"]
    assert gap > 5.0, gap  # 手前の坂の分だけ、"valley" の方が手前
    assert stats_f["rise_gap_ms"] == stats_v["rise_gap_ms"] == stats_s["rise_gap_ms"]  # どの決め方の回でも、既定の割合での差
    moved = np.array([b.time - a.time for a, b in zip(valley, first) if a.cls == "hihat"]) * 1000
    assert np.allclose(moved, gap, atol=1e-6), (moved, gap)  # 2 つの回の、合わせた打の時刻の差そのもの
    # 打の手前に音の無いパートでは、差は小さい
    stats_c = {}
    refine_onsets({"hihat": (clean, sr)}, hits, stats=stats_c)
    assert abs(stats_c["rise_gap_ms"]["hihat"]) < 0.5, stats_c["rise_gap_ms"]
    # 合わせる種類が無ければ、空
    stats_e = {}
    refine_onsets({}, hits, stats=stats_e)
    assert stats_e["rise_gap_ms"] == {} and stats_e["corr"] == [None] * len(hits)


def test_refine_onsets_rejects_an_unknown_onset_rule():
    import pytest

    from drumeval.extract import refine_onsets

    with pytest.raises(ValueError):
        refine_onsets({}, [], onset_rule="steepest")


def test_refine_onsets_with_few_hits_or_nothing_to_align():
    from drumeval.extract import refine_onsets

    sr = 22050
    x = np.zeros(2 * sr)
    n = int(0.1 * sr)
    for t in (0.5, 1.2):  # 2 打だけ（ひな形を作れない）→ 1 打ごとに立ち上がりを探す
        x[int(t * sr) : int(t * sr) + n] += np.random.default_rng(0).standard_normal(n) * np.exp(-np.arange(n) / (0.02 * sr))
    out = refine_onsets({"tom": (x, sr)}, [Hit(0.507, "tom", 90), Hit(1.194, "tom", None)])
    assert abs(out[0].time - 0.5) < 0.0015 and abs(out[1].time - 1.2) < 0.0015 and out[0].velocity == 90
    silent = [Hit(0.1 * k, "kick", None) for k in range(1, 9)]
    assert refine_onsets({"kick": (np.zeros(sr), sr)}, silent) == silent  # 無音のパートでは動かさない
    assert refine_onsets({}, silent) == silent and refine_onsets({"kick": (x, sr)}, []) == []


def test_level_kit_takes_one_ordinary_sample_per_level_band(tmp_path):
    """MIDI 用のキット: 音量の順に区分し、各区分から「普通の音」を選ぶ。音色の外れた音や、余韻の切れた音は選ばない。"""
    from drumeval.extract import Segment, build_kit_by_level, load_kit, save_kit, tail_level_db

    sr = 22050
    rng = np.random.default_rng(0)
    n = int(0.3 * sr)
    t = np.arange(n) / sr

    def hit(level_db: float, kind: str = "normal") -> np.ndarray:
        body = np.sin(2 * np.pi * 180 * t) * np.exp(-t / 0.04) + 0.3 * rng.standard_normal(n) * np.exp(-t / 0.02)
        if kind == "odd":  # 他の音が混ざった打（明るく、長い）
            body = 0.3 * body + rng.standard_normal(n) * np.exp(-t / 0.15)
        if kind == "cut":  # 次の打が近く、余韻の途中で切れた打
            body = body[: int(0.03 * sr)].copy()
        a = body / np.max(np.abs(body)) * 10 ** (level_db / 20)
        a[-int(0.01 * sr):] *= np.linspace(1.0, 0.0, int(0.01 * sr))  # 切り出しと同じフェード
        return a

    segs = []
    levels = np.linspace(-30.0, -3.0, 48)
    for i, lv in enumerate(levels):
        kind = "odd" if i % 6 == 2 else "cut" if i % 6 == 4 else "normal"
        segs.append(Segment("snare", 0.5 * i, hit(float(lv), kind), float(lv)))
    odd_times = {s.time for i, s in enumerate(segs) if i % 6 == 2}
    cut_times = {s.time for i, s in enumerate(segs) if i % 6 == 4}
    assert tail_level_db(segs[4].audio, sr) > -35.0 > tail_level_db(segs[0].audio, sr)

    kit = build_kit_by_level(segs, sr, n_per_class=8)
    layer = kit.parts["snare"][0]
    assert len(layer.samples) == 8
    assert not (set(layer.source_times) & odd_times) and not (set(layer.source_times) & cut_times)
    # 音量の範囲を端から端まで覆う（8 区分。各区分は 6 打 = 約 3.4 dB の幅）
    assert layer.peaks_db == sorted(layer.peaks_db) and layer.peaks_db[0] < -26.0 and layer.peaks_db[-1] > -7.0
    assert np.max(np.diff(layer.peaks_db)) < 7.0
    # 打が少なければ全部。0 なら全部
    assert build_kit_by_level(segs[:5], sr, n_per_class=8).n_samples("snare") == 5
    assert build_kit_by_level(segs, sr, n_per_class=0).n_samples("snare") == 48
    # 分離の確からしさの低い打は候補にしない
    for i, s_ in enumerate(segs):
        s_.confidence = 0.3 if i < 24 else 0.95
    kit2 = build_kit_by_level(segs, sr, n_per_class=8)
    assert min(kit2.parts["snare"][0].source_times) >= 0.5 * 24 and all(c == 0.95 for c in kit2.parts["snare"][0].confidences)
    save_kit(kit2, tmp_path / "kit")
    assert load_kit(tmp_path / "kit").parts["snare"][0].source_times == kit2.parts["snare"][0].source_times


def test_level_kit_takes_the_longest_sample_when_every_sample_of_a_level_band_is_cut():
    """MIDI 用のキット: 切れた音しか無い区分では、最も長い音を選ぶ（同じ長さがいくつもあれば、その中の普通の音）。

    切れた音の長さは、次の同じ種類の打までの間隔。短い音を選ぶと、間隔の長い打で、余韻が途中で消える。
    次の打で止める種類だけ。シンバル（止めない）は、長さでは選ばない。"""
    from drumeval.extract import TAIL_CUT_DB, Segment, build_kit_by_level, tail_level_db

    sr = 22050
    rng = np.random.default_rng(1)

    def hit(level_db: float, seconds: float, bright: float = 0.0) -> np.ndarray:
        n = int(seconds * sr)
        t = np.arange(n) / sr
        body = np.sin(2 * np.pi * 110 * t) * np.exp(-t / 0.4) + (0.05 + bright) * rng.standard_normal(n) * np.exp(-t / 0.1)
        a = body / np.max(np.abs(body)) * 10 ** (level_db / 20)
        a[-int(0.01 * sr):] *= np.linspace(1.0, 0.0, int(0.01 * sr))  # 切り出しと同じフェード
        return a

    # 4 区分 × 6 打。余韻の長い音（0.4 秒で 1/e）を、打の間隔で切った形
    lengths = [
        [0.10, 0.12, 0.30, 0.11, 0.13, 0.12],  # 1 つだけ長い → その音
        [0.20, 0.20, 0.20, 0.20, 0.20, 0.20],  # 全部同じ長さ → 普通の音（明るい音は選ばない）
        [0.10, 0.25, 0.10, 0.25, 0.10, 0.25],  # 長い音が 3 つ → その中の普通の音
        [0.10, 0.12, 0.11, 3.00, 0.13, 0.12],  # 切れていない音がある → その音（今まで通り）
    ]
    segs = []
    levels = np.linspace(-30.0, -3.0, 24)
    for g, row in enumerate(lengths):
        for j, seconds in enumerate(row):
            i = 6 * g + j
            bright = 0.6 if (g, j) in ((1, 2), (2, 3)) else 0.0  # 音色の外れた音
            segs.append(Segment("kick", 1.0 * i, hit(float(levels[i]), seconds, bright), float(levels[i])))
    cut = [tail_level_db(s.audio, sr) > TAIL_CUT_DB for s in segs]
    assert cut == [True] * 21 + [False] + [True] * 2

    layer = build_kit_by_level(segs, sr, n_per_class=4).parts["kick"][0]
    chosen = [int(round(t)) for t in layer.source_times]
    assert len(chosen) == 4
    assert chosen[0] == 2 and chosen[3] == 21
    assert 6 <= chosen[1] < 12 and chosen[1] != 8  # 同じ長さなら、普通の音
    assert chosen[2] in (13, 17)  # 長い 3 つ（13、15、17）の中の、普通の音（15 は明るい）
    for g, k in enumerate(chosen[:3]):
        assert segs[k].audio.size == max(s.audio.size for s in segs[6 * g: 6 * g + 6])

    # シンバル（次の打で止めない種類）は、今まで通り、区分の全部から普通の音を選ぶ（長い音は、次の打の音と重なって、余韻が積み重なる）
    cymbals = [Segment("cymbal", s.time, s.audio, s.peak_db) for s in segs]
    chosen_c = [int(round(t)) for t in build_kit_by_level(cymbals, sr, n_per_class=4).parts["cymbal"][0].source_times]
    assert len(chosen_c) == 4 and chosen_c[0] != 2 and chosen_c[3] == 21
    assert chosen_c[1] == chosen[1]  # 全部が同じ長さの区分は、どちらの決まりでも同じ音


def test_short_ringing_hits_counts_hits_whose_cut_sample_ends_before_the_next_hit():
    """「短く鳴る打」: 余韻の途中で切れた音が当たり、次の同じ種類の打までの間隔が、その音より長い打だけを数える。"""
    from drumeval.extract import Kit, Layer, TAIL_CUT_DB, short_ringing_hits, tail_level_db

    sr = 22050

    def sample(seconds: float, level_db: float, ringing: bool) -> np.ndarray:
        t = np.arange(int(seconds * sr)) / sr
        a = np.sin(2 * np.pi * 110 * t) * np.exp(-t / (1.0 if ringing else 0.02)) * 10 ** (level_db / 20)
        a[-int(0.01 * sr):] *= np.linspace(1.0, 0.0, int(0.01 * sr))
        return a

    # 小さい音は、0.2 秒で切れた音（まだ鳴っている）。大きい音は、0.4 秒の、切れていない音
    quiet, loud = sample(0.2, -20.0, True), sample(0.4, -6.0, False)
    assert tail_level_db(quiet, sr) > TAIL_CUT_DB > tail_level_db(loud, sr)
    layer = Layer(1, 127)
    for a, peak, t in ((quiet, -20.0, 1.0), (loud, -6.0, 2.0)):
        layer.samples.append(a)
        layer.peaks_db.append(peak)
        layer.source_times.append(t)
    kit = Kit(sr, {"kick": [layer]}, {})
    kit.level_range["kick"] = (-20.0, -6.0)
    hits = [
        Hit(0.00, "kick", 1),    # 小さい音。次の打まで 0.15 秒 ＝ 音（0.2 秒）より短い → 数えない
        Hit(0.15, "kick", 1),    # 小さい音。次の打まで 0.85 秒 → 短く鳴る
        Hit(1.00, "kick", 127),  # 大きい音（切れていない）。間隔が長くても、数えない
        Hit(3.00, "kick", 1),    # 小さい音。最後の打 ＝ 音の終わり（3.21 秒）まで 0.21 秒 ＝ 音より、20 ms も長くない → 数えない
        Hit(0.50, "snare", 100),  # キットに無い種類は、出さない
    ]
    assert short_ringing_hits(hits, kit, 3.21) == {"kick": (1, 4)}
    assert short_ringing_hits(hits, kit, 4.0) == {"kick": (2, 4)}  # 音の終わりまでが長ければ、最後の打も短く鳴る
    assert short_ringing_hits([h for h in hits if h.cls == "snare"], kit, 4.0) == {}


def _noise_sample(sr: int, seconds: float, bursts: list[tuple[float, float]], seed: int = 0) -> np.ndarray:
    """キットの音に似せた音: 打点（`SAMPLE_LEAD_SEC`）から、減衰する雑音。`bursts` は、足す音の（打点からの秒, 大きさ）。"""
    from drumeval.extract import SAMPLE_LEAD_SEC

    rng = np.random.default_rng(seed)
    x = 1e-5 * rng.standard_normal(int(seconds * sr))
    for t, gain in [(0.0, 1.0), *bursts]:
        a = int(round((SAMPLE_LEAD_SEC + t) * sr))
        n = min(int(0.24 * sr), x.size - a)
        x[a : a + n] += gain * rng.standard_normal(n) * np.exp(-np.arange(n) / (0.03 * sr))
    return x


def test_second_onset_finds_an_audible_second_sound_in_a_kit_sample():
    """キットの音の中の 2 つ目の音の立ち上がり: 聞こえる大きさで、打点から 60 ms より後、音の終わりの 20 ms より前のものだけ。"""
    from drumeval.extract import second_onset_sec

    sr = 22050
    assert second_onset_sec(_noise_sample(sr, 0.4, []), sr) is None  # 打が 1 つだけ
    pos = second_onset_sec(_noise_sample(sr, 0.4, [(0.2, 0.5)]), sr)
    assert pos is not None and abs(pos - 0.2) < 0.01  # 打点から 0.2 秒の所の、半分の大きさの音。位置は、打点からの秒
    assert second_onset_sec(_noise_sample(sr, 0.4, [(0.2, 0.03)]), sr) is None  # 小さい音（−30 dB）は、数えない
    assert second_onset_sec(_noise_sample(sr, 0.4, [(0.2, 0.03)]), sr, floor_db=40.0) is not None  # 大きさの下限を下げれば、見つかる
    assert second_onset_sec(_noise_sample(sr, 0.4, [(0.03, 0.8)]), sr) is None  # 打点から 60 ms 以内は、最初の打のうち
    assert second_onset_sec(_noise_sample(sr, 0.4, [(0.39, 0.8)]), sr) is None  # 音の終わりの 20 ms は、見ない
    first = second_onset_sec(_noise_sample(sr, 0.6, [(0.2, 0.5), (0.4, 0.9)]), sr)
    assert first is not None and abs(first - 0.2) < 0.01  # いくつもあれば、最初のもの
    assert second_onset_sec(_noise_sample(sr, 0.05, []), sr) is None  # 短い音
    assert second_onset_sec(np.zeros(int(0.4 * sr)), sr) is None  # 無音


def test_double_sounding_hits_counts_hits_that_play_a_sample_with_a_second_sound():
    """「2 つ鳴る打」: 中に 2 つ目の音があるキットの音が当たり、次の同じ種類の打で止まる前に、それが鳴る打だけを数える（スネアとハイハット）。"""
    from drumeval.extract import Kit, Layer, double_sounding_hits

    sr = 22050
    single, double = _noise_sample(sr, 0.4, []), _noise_sample(sr, 0.4, [(0.2, 0.5)])  # 2 つ目の音は、打点から 0.2 秒

    def layer() -> Layer:  # 小さい音に、2 つ目の音がある。大きい音は、打が 1 つ
        out = Layer(1, 127)
        for a, peak, t in ((double, -20.0, 1.0), (single, -6.0, 2.0)):
            out.samples.append(a)
            out.peaks_db.append(peak)
            out.source_times.append(t)
        return out

    kit = Kit(sr, {c: [layer()] for c in ("hihat", "snare", "kick", "cymbal")}, {})
    for c in kit.parts:
        kit.level_range[c] = (-20.0, -6.0)

    def hits_of(cls: str) -> list[Hit]:
        return [
            Hit(0.00, cls, 1),    # 2 つ目のある音。次の打まで 0.15 秒 ＝ 2 つ目の音（0.2 秒）の前に止まる → 数えない
            Hit(0.15, cls, 1),    # 同じ音。次の打まで 0.85 秒 → 2 つ鳴る
            Hit(1.00, cls, 127),  # 打が 1 つの音 → 間隔が長くても、数えない
            Hit(3.00, cls, 1),    # 最後の打。次の打の代わりに、音の終わりまでの長さで見る
        ]

    hits = hits_of("hihat_closed") + hits_of("kick")
    assert double_sounding_hits(hits, kit, 3.15) == {"hihat": (1, 4)}  # キックは、数えない種類。スネアは、打が無い
    assert double_sounding_hits(hits, kit, 4.0) == {"hihat": (2, 4)}  # 音の終わりまでが長ければ、最後の打も 2 つ鳴る
    assert double_sounding_hits(hits_of("snare"), kit, 3.15) == {"snare": (1, 4)}
    assert double_sounding_hits(hits, kit, 3.15, classes=("kick",)) == {"kick": (1, 4)}  # 種類は、頼めば変えられる
    # 次の打で止めない種類（シンバル）は、間隔が短くても、2 つ目の音が鳴る
    assert double_sounding_hits(hits_of("crash"), kit, 3.15, classes=("cymbal",)) == {"cymbal": (3, 4)}
    assert double_sounding_hits([], kit, 3.15) == {}


def test_onset_lag_margin_keeps_the_midi_position_unless_another_is_clearly_better():
    """位置のずれの診断: 少しだけ相関の高い別の位置（低い音の周期ぶん滑った位置など）には動かさない。本当にずれた音は動かす。"""
    from drumeval.extract import _onset_lag

    sr = 44100
    n = int(0.05 * sr)
    t = np.arange(n) / sr

    def pulse(at_sec: float, gain: float = 1.0) -> np.ndarray:
        y = np.zeros(n)
        k = int(round(at_sec * sr))
        y[k:] = gain * np.exp(-t[: n - k] / 0.003)
        return y

    sample = pulse(0.002)
    echoed = pulse(0.002) + pulse(0.008, 1.1)  # 6 ms 後に、少しだけ大きい同じ形（相関は 6 ms ずらした位置がわずかに高い）
    assert abs(_onset_lag(echoed, sample, sr) / sr * 1000 - 6.0) < 0.5
    assert _onset_lag(echoed, sample, sr, margin=1.25) == 0
    late = pulse(0.010)  # 本当に 8 ms 遅い
    assert abs(_onset_lag(late, sample, sr, margin=1.25) / sr * 1000 - 8.0) < 0.5
    assert _onset_lag(sample, sample, sr, margin=1.25) == 0


# ---------------------------------------------------------------------------
# キットの音の候補にしない打（2026-12-19: StemGMD の標本の 1 曲で、曲の終わりで切れたキックの断片が、キットの音に選ばれて、
# 大きいキックに使われていた。v6 の打点（入力の音量をそろえた場合）で 33 ms の断片が 7 打に、正解の打点で 41 ms の断片が 6 打に。
# その打は、位置も合わせられていなかった）
# ---------------------------------------------------------------------------

def test_isolated_selection_treats_the_end_of_the_audio_like_a_next_hit():
    hits = [Hit(0.5, "kick"), Hit(1.0, "kick"), Hit(1.9, "kick")]
    assert [h.time for h, _ in select_isolated_hits(hits)] == [0.5, 1.0, 1.9]  # 音の長さを渡さなければ、これまでどおり
    assert [h.time for h, _ in select_isolated_hits(hits, duration=2.0)] == [0.5, 1.0]  # 終わりまで 0.1 秒（0.15 秒未満）
    assert [h.time for h, _ in select_isolated_hits(hits, duration=2.1)] == [0.5, 1.0, 1.9]  # 0.2 秒あれば選ぶ
    assert select_isolated_hits(hits[-1:], duration=2.0) == []


def test_cut_segments_skips_a_hit_cut_off_by_the_end_unless_it_is_the_only_one():
    """音の終わりで切れた打は、切り出さない（キットの音にしない）。その種類にそれしか無いときだけ、使う。"""
    from drumeval.extract import cut_segments_from_parts

    sr = 22050
    dur = 3.0
    kicks = [Hit(0.5, "kick", 100), Hit(1.2, "kick", 90), Hit(dur - 0.04, "kick", 127)]  # 最後の打は、40 ms で音が終わる
    crash = [Hit(dur - 0.1, "crash", 110)]  # シンバルは、終わりの間際の 1 打だけ
    parts = {"kick": (render(kicks, sr=sr, duration=dur), sr), "cymbal": (render(crash, sr=sr, duration=dur), sr)}
    assert parts["kick"][0].size == int(dur * sr)
    segs = cut_segments_from_parts(parts, kicks + crash)
    assert [s.time for s in segs if s.cls == "kick"] == [0.5, 1.2]
    assert [s.time for s in segs if s.cls == "cymbal"] == [dur - 0.1]
    # 1 本の音から切るときも同じ
    assert [s.time for s in cut_segments(parts["kick"][0], sr, kicks)] == [0.5, 1.2]
    only = cut_segments(parts["kick"][0], sr, kicks[-1:])
    assert [s.time for s in only] == [dur - 0.04] and only[0].audio.size < int(0.05 * sr)


def test_aligned_segments_keeps_only_hits_whose_position_was_matched():
    """位置を合わせられなかった打（相関が None）の区間を外す。その種類に合わせた打の区間が無ければ、外さない。"""
    from drumeval.extract import Segment, aligned_segments

    def seg(cls: str, t: float) -> Segment:
        return Segment(cls, t, np.ones(8), 0.0)

    hits = [Hit(0.004, "snare"), Hit(0.5, "snare"), Hit(1.0, "snare"), Hit(0.3, "hihat_closed"), Hit(0.8, "hihat_open"),
            Hit(0.2, "tom_mid"), Hit(1.4, "tom_mid")]
    corr = [None, 0.9, 0.4, 0.8, None, None, None]  # 相関の低さは見ない（合わせたかどうかだけ）
    segs = [seg("snare", 0.004), seg("snare", 0.5), seg("snare", 1.0), seg("hihat", 0.3), seg("hihat", 0.8),
            seg("tom", 0.2), seg("tom", 1.4), seg("kick", 2.0)]
    kept = aligned_segments(segs, hits, corr)
    assert [(s.cls, s.time) for s in kept] == [
        ("snare", 0.5), ("snare", 1.0),  # 頭のスネアを外す
        ("hihat", 0.3),                  # 細かい種類（hihat_open）の打も、粗い種類の区間と突き合わせる
        ("tom", 0.2), ("tom", 1.4),      # タムは、合わせた打が 1 つも無い → 全部残す
        ("kick", 2.0),                   # 打点の並びに無い区間は、そのまま残す
    ]
    assert aligned_segments([], hits, corr) == [] and aligned_segments(segs, [], []) == segs


def _edge_case(cut_head_sec: float, cut_end_sec: float | None = None):
    """キックが 0.5 秒おきに 6 つ鳴る音を、`cut_head_sec` から（`cut_end_sec` まで）で切ったものと、採譜の時刻（3 ms ずれている）、
    本当の立ち上がりの時刻。"""
    sr = 44100
    true = [0.50, 1.00, 1.50, 2.00, 2.50, 3.00]
    full = _kick_part(sr, true, [1.0, 0.6, 0.9, 0.7, 0.8, 1.0])
    a = int(round(cut_head_sec * sr))
    x = full[a : None if cut_end_sec is None else int(round(cut_end_sec * sr))]
    onsets = [t - a / sr for t in true]
    return sr, x, [Hit(max(t, 0.0) + 0.003, "kick", None) for t in onsets], onsets


def test_refine_onsets_aligns_hits_at_the_edges_as_if_silence_surrounds_the_audio():
    """音の頭と終わりの間際の打も、音の外を無音として、ひな形に合わせる（他の打と、立ち上がりの同じ位置に時刻が来る）。
    終わりの間際の打の音は切り出さないが、頭の間際の打の音は、キットの音の候補になる。"""
    from drumeval.extract import aligned_segments, build_kit_by_level, cut_segments_from_parts, refine_onsets

    sr, x, hits, onsets = _edge_case(0.49, 3.03)  # 最初の打は頭から 10 ms、最後の打は終わりの 30 ms 前
    stats: dict = {}
    out = refine_onsets({"kick": (x, sr)}, hits, stats=stats)
    assert all(c is not None and c > 0.9 for c in stats["corr"])
    bias = [o.time - t for o, t in zip(out, onsets)]  # 打点と、本当の立ち上がりとの差（種類の中で一定）
    assert max(bias) - min(bias) < 0.0002

    cut = cut_segments_from_parts({"kick": (x, sr)}, out)
    assert [s.time for s in cut] == [h.time for h in out[:-1]]  # 終わりで切れた打は、切り出さない
    segs = aligned_segments(cut, out, stats["corr"])
    kit = build_kit_by_level(segs, sr)
    assert sorted(kit.parts["kick"][0].source_times) == [h.time for h in out[:-1]]  # 頭の打の音も使う


def test_a_hit_at_the_very_start_gets_silence_before_it_so_its_attack_lines_up():
    """音が打の立ち上がりから始まるとき（ループを小節の頭で切ったもの）: 打点は頭から 2 ms 以内に来る。切り出した音は、足りない分を
    無音で埋めて、立ち上がりが他の音と同じ位置に来る（フェードインが立ち上がりに掛からない）。"""
    from drumeval.extract import SAMPLE_LEAD_SEC, cut_segments_from_parts, refine_onsets

    sr, x, hits, onsets = _edge_case(0.5)
    stats: dict = {}
    out = refine_onsets({"kick": (x, sr)}, hits, stats=stats)
    assert stats["corr"][0] is not None and 0.0 <= out[0].time < SAMPLE_LEAD_SEC
    bias = [o.time - t for o, t in zip(out, onsets)]
    assert max(bias) - min(bias) < 0.0002

    cut = cut_segments_from_parts({"kick": (x, sr)}, out)
    head, same_level = cut[0].audio, cut[-1].audio  # 最初と最後の打は、同じ大きさ
    filled = -int(round((out[0].time - SAMPLE_LEAD_SEC) * sr))
    assert filled > 0 and np.all(head[:filled] == 0.0) and np.any(head[filled : filled + 20] != 0.0)
    assert abs(head.size - cut[1].audio.size) < int(0.001 * sr)  # 長さは、無音で埋めた分も入れて、他の音と同じ数え方（次の打まで）
    n = int(0.05 * sr)
    lag = int(np.argmax(np.correlate(head[:n], same_level[:n], "full"))) - (n - 1)
    assert abs(lag) <= 1  # 立ち上がりの位置が、他の音と同じ（サンプル単位）


def test_a_hit_cut_off_by_the_start_of_the_audio_is_not_aligned_and_not_a_kit_sample():
    """音が打の途中から始まるとき（立ち上がりの 3 ms 後から）: 合わせると、打点が音の頭より前に来る。その打は合わせない
    （時刻はそのまま、相関は None）。その打の音は、キットの音の候補にしない。"""
    from drumeval.extract import aligned_segments, build_kit_by_level, cut_segments_from_parts, refine_onsets

    sr, x, hits, _ = _edge_case(0.503)
    stats: dict = {}
    out = refine_onsets({"kick": (x, sr)}, hits, stats=stats)
    assert stats["corr"][0] is None and all(c is not None for c in stats["corr"][1:])
    assert out[0].time == hits[0].time  # 合わせなかった打は、動かさない
    assert all(abs(o.time - h.time) > 0.001 for o, h in zip(out[1:], hits[1:]))  # 合わせた打は、立ち上がりへ動く

    cut = cut_segments_from_parts({"kick": (x, sr)}, out)
    assert [s.time for s in cut] == [h.time for h in out]
    segs = aligned_segments(cut, out, stats["corr"])
    assert [s.time for s in segs] == [h.time for h in out[1:]]
    kit = build_kit_by_level(segs, sr)
    assert sorted(kit.parts["kick"][0].source_times) == [h.time for h in out[1:]]


def test_render_kit_plays_a_hit_whose_sample_would_start_before_the_audio():
    """方式 C の鳴らし方（`render_kit` の `align`）: 音の頭から 2 ms 以内の打は、切り出した音の頭（立ち上がりの前の 2 ms）が、音の頭より
    前に出る。はみ出す分を捨てて鳴らす（2026-12-19 まで、その打を丸ごと鳴らさなかった。評価の道具だけの話で、プラグインの鳴らし方
    ＝ `render_midi` は、前からこの形）。"""
    from drumeval.extract import SAMPLE_LEAD_SEC, cut_segments_from_parts, hit_segments_from_parts, refine_onsets

    sr, x, hits, _ = _edge_case(0.5)
    out = refine_onsets({"kick": (x, sr)}, hits)
    assert out[0].time < SAMPLE_LEAD_SEC
    kit = build_kit(cut_segments_from_parts({"kick": (x, sr)}, out), sr)
    own = hit_segments_from_parts({"kick": (x, sr)}, out)
    levels = [20.0 * np.log10(np.max(np.abs(a)) + 1e-9) for a in own]
    y = render_kit(out, kit, duration=x.size / sr, hit_levels_db=levels, gain_match=True, hit_audio=own, align=True)
    n = int(0.05 * sr)
    head, ref = np.sqrt(np.mean(y[:n] ** 2)), np.sqrt(np.mean(x[:n] ** 2))
    assert 0.7 * ref < head < 1.3 * ref  # 頭の打が鳴っている（鳴らさなければ 0）
    # 位置も合っている: 元の音と重ねると、頭の 50 ms がほぼ打ち消し合う相手は、同じ形の音だけ
    lag = int(np.argmax(np.correlate(np.abs(y[:n]), np.abs(x[:n]), "full"))) - (n - 1)
    assert abs(lag) <= int(0.001 * sr)
