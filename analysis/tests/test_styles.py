"""キットを、奏法ごとに分ける試し（`drumeval.styles`）: ハイハットを、鳴りの長さで分けて、キットの音も、打も、その組の中で当てる。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import Hit  # noqa: E402
from drumeval.extract import (  # noqa: E402
    CHOKE_FADE_SEC, SAMPLE_LEAD_SEC, build_kit_by_level, cut_segments_from_parts, double_sounding_hits, level_range_for, render_midi,
    short_ringing_hits, velocity_for_level,
)
from drumeval.styles import (  # noqa: E402
    HAT_MIN_GAP_SEC, StyleKit, build_style_kit, hihat_ring_db, hihat_styles, picked_samples, render_midi_styled, short_and_double_by_style,
    styled_short_and_double,
)

SR = 44100
OPEN, HALF, CLOSED = 0.6, 0.09, 0.02  # 減衰の時定数（秒）。100〜140 ms での下がり方は、約 −1.6 dB、−10 dB、−47 dB


def _hat_part(notes: list[tuple[float, float, float]], seconds: float, sr: int = SR, seed: int = 0) -> np.ndarray:
    """ハイハットに似せたパートの音: 打ごとに、減衰する雑音。`notes` は (時刻, 減衰の時定数, 大きさ)。次の打で、前の音は止まる。"""
    x = np.zeros(int(seconds * sr))
    order = sorted(notes)
    for k, (t, decay, gain) in enumerate(order):
        a = int(round(t * sr))
        end = int(round(order[k + 1][0] * sr)) if k + 1 < len(order) else x.size
        n = min(end, x.size) - a
        rng = np.random.default_rng([seed, a])
        x[a : a + n] += gain * rng.standard_normal(n) * np.exp(-np.arange(n) / (decay * sr))
    return x + 1e-5 * np.random.default_rng(seed + 1).standard_normal(x.size)


def test_hihat_styles_follow_how_long_the_sound_rings():
    """鳴りの長い打は「開」、中くらいは「半」、すぐ消える打は「閉」。次の打がすぐ来る打は、測れないので「閉」。"""
    decays = [CLOSED, OPEN, CLOSED, HALF, OPEN, CLOSED, HALF, CLOSED]
    notes = [(0.2 + 0.5 * k, d, 1.0) for k, d in enumerate(decays)]
    want = ["closed", "open", "closed", "half", "open", "closed", "half", "closed"]
    times = [t for t, _, _ in notes]
    for sr in (44100, 48000, 22050):
        x = _hat_part(notes, 4.5, sr)
        assert hihat_styles(x, sr, times) == want, sr
        ring, peak = hihat_ring_db(x, sr, times)
        assert np.all(ring[[1, 4]] > -4.0) and np.all(ring[[0, 2, 5, 7]] < -30.0) and np.all(np.abs(ring[[3, 6]] + 10.0) < 3.0), (sr, ring)
        assert np.ptp(peak) < 3.0  # どの打も、同じ大きさで叩いた
    # 渡した順で返す（時刻の順でなくてよい）
    x = _hat_part(notes, 4.5)
    shuffled = [3, 0, 7, 1, 6, 2, 5, 4]
    assert hihat_styles(x, SR, [times[i] for i in shuffled]) == [want[i] for i in shuffled]
    assert hihat_styles(x, SR, []) == []
    # 次の打まで 150 ms 未満の打は「閉」（次の打の音が、鳴りを見る所に入る）。ちょうど 150 ms なら、測る
    close = [(0.2, OPEN, 1.0), (0.2 + HAT_MIN_GAP_SEC - 0.01, OPEN, 1.0), (1.0, OPEN, 1.0), (1.0 + HAT_MIN_GAP_SEC + 0.01, CLOSED, 1.0)]
    x = _hat_part(close, 2.0)
    assert hihat_styles(x, SR, [t for t, _, _ in close]) == ["closed", "open", "open", "closed"]
    assert np.isnan(hihat_ring_db(x, SR, [t for t, _, _ in close])[0][0])


def test_weak_hits_are_closed_unless_the_guard_is_off():
    """弱い打の守り: 頭の山が、その曲の大きい打より 12 dB 以上小さい打は「閉」（曲から分けたステムでは、後ろの雑音を「鳴り」と見てしまう）。"""
    # 閉じた打を 8 つ、その後に、開いた打（大きい、−20 dB、−10 dB）と、半分の打（−20 dB）。間に、閉じた打を挟む（前の音の余韻が、頭の山に入らないように）
    tail = [(OPEN, 1.0), (OPEN, 0.1), (OPEN, 0.3), (HALF, 0.1)]
    notes = [(0.2 + 0.5 * k, CLOSED, 1.0) for k in range(8)]
    for k, (decay, gain) in enumerate(tail):
        notes += [(4.2 + k, decay, gain), (4.7 + k, CLOSED, 1.0)]
    x = _hat_part(notes, 8.5)
    times = [t for t, _, _ in notes]
    pick = [8, 10, 12, 14]
    styles = hihat_styles(x, SR, times)
    assert [styles[i] for i in pick] == ["open", "closed", "open", "closed"]  # −20 dB の打は「閉」、−10 dB の打は、そのまま
    assert [s for i, s in enumerate(styles) if i not in pick] == ["closed"] * 12
    for kw in ({"weak_db": None}, {"weak_db": -25.0}):
        assert [hihat_styles(x, SR, times, **kw)[i] for i in pick] == ["open", "open", "open", "half"], kw
    assert [hihat_styles(x, SR, times, open_db=-12.0, weak_db=None)[i] for i in pick] == ["open"] * 4  # 境目は、動かせる


def test_without_the_band_every_hit_is_closed():
    """サンプリング周波数が低くて、6 kHz より上の帯域が無いときは、測れない ＝ どの打も「閉」（分けない）。"""
    notes = [(0.2 + 0.5 * k, OPEN if k % 2 else CLOSED, 1.0) for k in range(6)]
    x = _hat_part(notes, 3.5, 8000)
    assert hihat_styles(x, 8000, [t for t, _, _ in notes]) == ["closed"] * 6
    assert np.all(np.isnan(hihat_ring_db(x, 8000, [t for t, _, _ in notes])[0]))


def _kit_and_hits(notes: list[tuple[float, float, float]], seconds: float, kicks: tuple[float, ...] = (),
                  missed: tuple[tuple[float, float, float], ...] = ()):
    """ハイハット（と、キック）のパートの音から、製品の経路と同じ順で、キットと MIDI の打を作る。`missed` は、音にはあって、打には無い
    ハイハット（採譜の取りこぼし）。"""
    hat = _hat_part(sorted([*notes, *missed]), seconds)
    hits = [Hit(t, "hihat", None) for t, _, _ in sorted(notes)]
    parts = {"hihat": (hat, SR)}
    if kicks:
        kick = np.zeros(hat.size)
        for t in kicks:
            a = int(round(t * SR))
            n = min(int(0.4 * SR), kick.size - a)
            kick[a : a + n] += np.sin(2 * np.pi * 60 * np.arange(n) / SR) * np.exp(-np.arange(n) / (0.08 * SR))
        parts["kick"] = (kick, SR)
        hits = sorted(hits + [Hit(t, "kick", None) for t in kicks], key=lambda h: h.time)
    segs = cut_segments_from_parts(parts, hits)
    kit = build_kit_by_level(segs, SR)
    level_of = {(s.cls, s.time): s.peak_db for s in segs}
    for c in kit.parts:
        kit.level_range[c] = level_range_for([lv for (cc, _), lv in level_of.items() if cc == c])
    hm = [Hit(h.time, h.cls, velocity_for_level(level_of[(h.cls, h.time)], kit.level_range[h.cls])) for h in hits if (h.cls, h.time) in level_of]
    return parts, segs, kit, hm


def _pattern(n: int = 48, seed: int = 3) -> list[tuple[float, float, float]]:
    """8 分で刻むハイハット。4 つに 1 つが開いた打、8 つに 1 つが半分。大きさは、ばらばら。"""
    rng = np.random.default_rng(seed)
    return [(0.1 + 0.3 * k, OPEN if k % 4 == 3 else (HALF if k % 8 == 1 else CLOSED), float(rng.uniform(0.4, 1.0))) for k in range(n)]


def test_styled_render_equals_render_midi_when_nothing_is_split():
    """どの打も分けなければ、`render_midi`（プラグインの鳴らし方）と、サンプル単位で同じ音。短く鳴る打・2 つ鳴る打の数も、同じ。"""
    # 開いた音を 0.3 秒ごとに刻み、6 つに 1 つは、次の打まで 0.9 秒空ける（短い音が、間隔の長い打に当たる ＝ 短く鳴る打）。
    # 5 つに 1 つは、閉じた音で、その 0.15 秒後に、打には無い音が入る（キットの音の中に、2 つ目の音 ＝ 2 つ鳴る打）
    rng = np.random.default_rng(5)
    notes, t = [], 0.1
    for k in range(48):
        notes.append((t, CLOSED if k % 5 == 2 else OPEN, float(rng.uniform(0.4, 1.0))))
        t += 0.9 if k % 6 == 5 else 0.3
    missed = tuple((notes[k][0] + 0.15, CLOSED, 0.8) for k in range(2, 48, 5))
    seconds = notes[-1][0] + 1.0
    _, segs, kit, hm = _kit_and_hits(notes, seconds, kicks=(0.1, 1.3, 2.5, 3.1, 6.1), missed=missed)
    want = render_midi(hm, kit, duration=seconds)
    assert np.max(np.abs(want)) > 0.1
    none = [None] * len(hm)
    assert np.array_equal(render_midi_styled(hm, none, StyleKit(kit), duration=seconds), want)
    # 奏法の名前があっても、キットを分けていなければ（組が無ければ）、同じ
    named = ["open" if k % 2 else "closed" for k in range(len(hm))]
    assert np.array_equal(render_midi_styled(hm, named, StyleKit(kit), duration=seconds), want)
    # 奏法が 1 つしか無い種類は、分けない
    one = build_style_kit(segs, SR, kit, {("hihat", h.time): "closed" for h in hm if h.cls == "hihat"})
    assert one.pools == {} and one.n_samples("hihat") == {}
    assert np.array_equal(render_midi_styled(hm, ["closed" if h.cls == "hihat" else None for h in hm], one, duration=seconds), want)
    assert np.array_equal(render_midi_styled(hm, none, StyleKit(kit)), render_midi(hm, kit))  # 長さを渡さないとき
    short, double = styled_short_and_double(hm, none, StyleKit(kit), seconds)
    assert short == short_ringing_hits(hm, kit, seconds) and double == double_sounding_hits(hm, kit, seconds)
    assert set(short) == {"hihat", "kick"} and set(double) == {"hihat"}
    assert short["hihat"][0] >= 1 and double["hihat"][0] >= 3 and short["hihat"][1] == double["hihat"][1] == 48, (short, double)
    # 奏法ごとの数: 足すと、種類の数。奏法の付いていない打は、数えない。2 つ鳴る打を数えない種類（キック）は、0。音の無い種類は、空
    by = short_and_double_by_style(hm, named, StyleKit(kit), seconds, "hihat")
    assert set(by) == {"open", "closed"} and min(v[0] for v in by.values()) >= 10, by
    assert tuple(sum(v[k] for v in by.values()) for k in range(3)) == (48, short["hihat"][0], double["hihat"][0]), (by, short, double)
    half_named = [n if k % 3 else None for k, n in enumerate(named)]
    part = short_and_double_by_style(hm, half_named, StyleKit(kit), seconds, "hihat")
    assert sum(v[0] for v in part.values()) == sum(1 for h, n in zip(hm, half_named) if h.cls == "hihat" and n is not None) < 48
    assert all(part[n][k] <= by[n][k] for n in part for k in range(3))
    assert short_and_double_by_style(hm, none, StyleKit(kit), seconds, "hihat") == {}
    by_kick = short_and_double_by_style(hm, named, StyleKit(kit), seconds, "kick")
    assert (sum(v[0] for v in by_kick.values()), sum(v[1] for v in by_kick.values())) == (short["kick"][1], short["kick"][0])
    assert all(v[2] == 0 for v in by_kick.values())
    assert short_and_double_by_style(hm, named, StyleKit(kit), seconds, "snare") == {}
    try:
        render_midi_styled(hm, none[:-1], StyleKit(kit))
    except ValueError as e:
        assert "奏法の数" in str(e)
    else:
        raise AssertionError("打の数と、奏法の数が違うのに、止まらない")


def _ring_of(sample: np.ndarray) -> float:
    """キットの音の、頭の 35 ms に対する、100〜140 ms の大きさ（dB）。"""
    lead = int(SAMPLE_LEAD_SEC * SR)
    head = sample[lead : lead + int(0.035 * SR)]
    late = sample[lead + int(0.10 * SR) : lead + int(0.14 * SR)]
    return 10.0 * np.log10((np.mean(late**2) + 1e-12) / (np.mean(head**2) + 1e-12)) if late.size else -99.0


def test_each_hit_plays_a_sound_of_its_own_style():
    """分けたキットでは、開いた打に、開いた音が当たる（分けないキットでは、強さだけで選ぶので、閉じた音も当たる）。"""
    notes = _pattern()
    seconds = notes[-1][0] + 1.0
    parts, segs, kit, hm = _kit_and_hits(notes, seconds)
    styles = hihat_styles(parts["hihat"][0], SR, [h.time for h in hm])
    truth = ["open" if d == OPEN else ("half" if d == HALF else "closed") for _, d, _ in notes]
    assert styles == truth
    skit = build_style_kit(segs, SR, kit, {("hihat", h.time): s for h, s in zip(hm, styles)})
    n = skit.n_samples("hihat")
    assert set(n) == {"open", "half", "closed"} and n["closed"] == 24 and n["open"] == truth.count("open") and n["half"] == truth.count("half")
    base = picked_samples(hm, [None] * len(hm), StyleKit(kit))
    own = picked_samples(hm, styles, skit)
    is_open = [s == "open" for s in styles]
    wrong_base = sum(1 for p, o in zip(base, is_open) if (_ring_of(p[0]) > -6.0) != o)
    wrong_own = sum(1 for p, o in zip(own, is_open) if (_ring_of(p[0]) > -6.0) != o)
    assert wrong_base >= 5 and wrong_own == 0, (wrong_base, wrong_own)
    # 強さと音量の約束は、種類ごとのまま: 目標の大きさは、分けても同じ
    assert [p[2] for p in base] == [p[2] for p in own]
    # 元の音に、近くなる
    x = parts["hihat"][0]
    y0, y1 = render_midi(hm, kit, duration=seconds), render_midi_styled(hm, styles, skit, duration=seconds)

    def envelope_error(y: np.ndarray) -> float:
        win = int(0.02 * SR)
        e = lambda v: np.sqrt(np.convolve(v**2, np.ones(win) / win, "same"))[::win]  # noqa: E731
        return float(np.mean(np.abs(20 * np.log10(e(x) + 1e-4) - 20 * np.log10(e(y) + 1e-4))))

    assert envelope_error(y1) < 0.5 * envelope_error(y0), (envelope_error(y0), envelope_error(y1))
    # 短く鳴る打: 分けないキットでは、0.3 秒で切れた開いた音が、最後の打（後ろが 1 秒空く）などに当たりうる。数え方は、当たる音で決まる
    short, double = styled_short_and_double(hm, styles, skit, seconds)
    assert short["hihat"][1] == double["hihat"][1] == len(hm)
    lead = int(SAMPLE_LEAD_SEC * SR)
    last = own[-1][0]
    assert styles[-1] == "open" and short["hihat"][0] == int(last.size - lead < int(0.9 * SR))  # 最後の打だけが、後ろの空いた打
    # 奏法ごとの数: 打の数は、奏法の名前の数。足すと、種類の数。短く鳴る打は、「開」の側（最後の打）
    by = short_and_double_by_style(hm, styles, skit, seconds, "hihat")
    assert {k: v[0] for k, v in by.items()} == {name: styles.count(name) for name in ("open", "half", "closed")}
    assert (sum(v[1] for v in by.values()), sum(v[2] for v in by.values())) == (short["hihat"][0], double["hihat"][0])
    assert by["open"][1] == short["hihat"][0] and by["half"][1] == by["closed"][1] == 0


def test_the_next_hit_stops_the_sound_whatever_its_style():
    """次のハイハットの打は、奏法が違っても、前の音を止める（開いた音を、次の閉じた打が止める）。"""
    notes = _pattern()
    seconds = notes[-1][0] + 1.0
    parts, segs, kit, hm = _kit_and_hits(notes, seconds)
    styles = hihat_styles(parts["hihat"][0], SR, [h.time for h in hm])
    skit = build_style_kit(segs, SR, kit, {("hihat", h.time): s for h, s in zip(hm, styles)})
    k = styles.index("open")
    pair, pair_styles = [Hit(1.0, "hihat", hm[k].velocity), Hit(1.2, "hihat", hm[0].velocity)], ["open", "closed"]
    both = render_midi_styled(pair, pair_styles, skit, duration=3.0)
    second = render_midi_styled(pair[1:], pair_styles[1:], skit, duration=3.0)
    alone = render_midi_styled(pair[:1], pair_styles[:1], skit, duration=3.0)
    stop = int(round(1.2 * SR)) + int(CHOKE_FADE_SEC * SR)
    assert np.max(np.abs(alone[stop:])) > 0.01  # ひとりなら、鳴り続ける音
    assert np.array_equal(both[stop:], second[stop:])  # 次の打から 5 ms より後は、次の打の音だけ
    assert np.array_equal(both[: int(1.19 * SR)], alone[: int(1.19 * SR)])


def test_run_eval_kit_styles_plays_open_hats_with_open_sounds(tmp_path):
    """`run_eval.py --kit-styles hihat`: 打（時刻・種類・強さ）と、分けないキットは、そのまま。MIDI だけで鳴らした音の、ハイハットだけが変わる。"""
    import re
    import subprocess

    import soundfile as sf

    from drumeval import save_hits_csv
    from drumeval.synth import render

    sr, beat = 44100, 0.6
    rng = np.random.default_rng(0)
    truth, hats, missed = [], [], []
    for bar in range(8):
        t0 = 0.1 + bar * 4 * beat
        truth += [Hit(t0, "kick", 100), Hit(t0 + 2 * beat, "kick", 100), Hit(t0 + beat, "snare", 100), Hit(t0 + 3 * beat, "snare", 100)]
        for k in range(8):
            is_open = k in (3, 7)
            hats.append((t0 + 0.5 * k * beat, OPEN if is_open else CLOSED, float(rng.uniform(0.15, 0.3))))
            truth.append(Hit(hats[-1][0], "hihat_open" if is_open else "hihat_closed", 100))
            if k in (1, 5):  # 打には無い、閉じた音（採譜の取りこぼしの代わり）: キットの音の中に、2 つ目の音が入る ＝ 2 つ鳴る打
                missed.append((hats[-1][0] + 0.15, CLOSED, 0.25))
    truth.sort(key=lambda h: h.time)
    dur = max(h.time for h in truth) + 1.0
    drums = render([h for h in truth if not h.cls.startswith("hihat")], sr=sr, duration=dur)
    song = tmp_path / "stems" / "s01"
    song.mkdir(parents=True)
    sf.write(song / "drums.wav", (drums + _hat_part(sorted(hats + missed), dur, sr)[: drums.size]).astype(np.float32), sr)
    save_hits_csv(truth, song / "hits.csv")
    tools = Path(__file__).resolve().parents[1]
    base = [sys.executable, str(tools / "run_eval.py"), str(tmp_path / "stems"), "--start", "0"]

    def run(*extra: str) -> tuple[str, dict[str, str]]:
        out = tmp_path / "r.md"
        r = subprocess.run([*base, "--parts", "nmfd-oracle", "--out", str(out), *extra], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        lines = out.read_text(encoding="utf-8").splitlines()
        heads = [h.strip() for h in lines[2].split("|")[1:-1]]
        return "\n".join(lines), dict(zip(heads, [v.strip() for v in lines[4].split("|")[1:-1]]))

    md0, row0 = run()
    md1, row1 = run("--kit-styles", "hihat")
    cell = "奏法ごとに分けたキット（--kit-styles。打の数と、音の数・2 つ鳴る打・短く鳴る打）"
    assert row0[cell] == "" and "奏法ごとに分ける試し" not in md0
    n_open = sum(1 for h in truth if h.cls == "hihat_open")
    n_hat = sum(1 for h in truth if h.cls.startswith("hihat"))
    # 欄は「hihat 開 16／半 0／閉 48（音 16+0+24）」の形
    counts = [int(t.split()[-1]) for t in row1[cell].removeprefix("hihat ").split("（")[0].split("／")]
    assert sum(counts) == n_hat and abs(counts[0] + counts[1] - n_open) <= 2 and counts[0] >= n_open - 2, row1[cell]
    assert f"ハイハットの打 開 {counts[0]}／半 {counts[1]}／閉 {counts[2]}**（1 曲。キットを分けた曲 ＝ 2 つ以上の奏法に音がある曲は 1）" in md1
    # かっこの中の終わりに、奏法ごとの、2 つ鳴る打と短く鳴る打（開+半+閉）。足すと、種類ごとの欄の、ハイハットの数。まとめの行にも、同じ数
    m = re.search(r"。2 つ鳴る打 (\d+)\+(\d+)\+(\d+)、短く鳴る打 (\d+)\+(\d+)\+(\d+)）$", row1[cell])
    assert m, row1[cell]
    by = [int(v) for v in m.groups()]
    n_double = int(re.search(r"hi(\d+)/", row1["2 つ鳴る打／打（MIDI だけ。スネアとハイハット）"]).group(1))
    n_short = int(re.search(r"hi(\d+)/", row1["短く鳴る打／打（MIDI だけ、種類別）"]).group(1))
    assert (sum(by[:3]), sum(by[3:])) == (n_double, n_short), (row1[cell], n_double, n_short)
    # この曲では、2 つ鳴る打は「閉」の側（打に無い音は、閉じた打の後に入れた）、短く鳴る打は「開」の側。2 つの数は、違う（取り違えると、落ちる）
    assert by[2] >= 8 and by[0] == 0 and by[3] >= 1 and by[5] == 0 and sum(by[:3]) != sum(by[3:]), row1[cell]
    assert f"そのうち、2 つ鳴る打は 開 {by[0]}／半 {by[1]}／閉 {by[2]}、短く鳴る打は 開 {by[3]}／半 {by[4]}／閉 {by[5]}（正解が要らない数" in md1
    # 打と同じ細かい種類の音が当たる打: 分けない回は、開いた打の多くに、閉じた音が当たる。分けた回は、ほとんどの打で合う
    kind = "打と同じ細かい種類の音が当たる打／比べた打（MIDI だけ。正解に、細かい種類がある標本だけ）"
    same_kind = []
    for row, md in ((row0, md0), (row1, md1)):
        got = {g: (int(a), int(b)) for g, a, b in re.findall(r"(開|閉)(\d+)/(\d+)", row[kind])}
        assert set(got) == {"開", "閉"} and row[kind].startswith("hi ") and got["開"][1] == n_open and got["閉"][1] == n_hat - n_open, row[kind]
        assert f"、開 {got['開'][0]}/{got['開'][1]}" in md or f"。開 {got['開'][0]}/{got['開'][1]}" in md
        same_kind.append(got["開"][0] + got["閉"][0])
    assert same_kind[1] >= n_hat - 4 and same_kind[1] >= same_kind[0] + 5, same_kind
    changed = {"STFT（MIDI だけで鳴らす）", cell}
    same = ("推定", "推定の打（種類別）", "音の数（MIDI 用のキット）", "F（MIDI にした打点。合わせ直しと除外の後）", "STFT（C: チョーク全部）",
            "STFT（MIDI だけ、代表 48 音）", "強さの外れた打")
    for head in same:
        if head in row0:
            assert row1[head] == row0[head], head
    assert float(row1["STFT（MIDI だけで鳴らす）"]) < float(row0["STFT（MIDI だけで鳴らす）"]) - 0.05, (row0["STFT（MIDI だけで鳴らす）"], row1["STFT（MIDI だけで鳴らす）"])
    assert changed <= set(row1)
    for bad in (["--parts", "nmfd-oracle", "--kit-styles", "tom"], ["--parts", "nmfd-oracle", "--kit-styles", ","], ["--parts", "nmfd-oracle", "--kit-styles", ""],
                ["--kit-styles", "hihat"], ["--parts", "sl", "--kit-styles", "hihat"]):
        r = subprocess.run([*base, *bad], capture_output=True, text=True)
        assert r.returncode != 0 and "--kit-styles" in r.stderr, r.stderr
