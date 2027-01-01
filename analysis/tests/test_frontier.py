"""`analysis/frontier/`（フロンティア研究の実験のコード）の、数字の元になる道具の確かめ。torch は使わない。

研究の結論は、この道具の数字の上に立っている。道具が、作った通りの物を測っていることだけを確かめる（製品の解析は、ここのコードを使わない）。
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import Hit  # noqa: E402
from drumeval.analyzer import analyze, preview  # noqa: E402
from drumeval.extract import Kit, Layer, Segment, level_for_velocity, level_range_for, render_midi  # noqa: E402
from drumeval.nmfd import NMFDConfig, _stft  # noqa: E402
from drumeval.synth import render  # noqa: E402
from frontier.earrender import EarRenderer, Item  # noqa: E402
from frontier.exp3_graft import graft  # noqa: E402
from frontier.exp6_refit import refit_levels  # noqa: E402
from frontier.exp24_noself import NoSelf, render_items  # noqa: E402
from frontier.exp26_levels import errors  # noqa: E402
from frontier.exp8_select import choose  # noqa: E402
from frontier.exp9_notes import fit_notes, rand_index  # noqa: E402
from frontier.final import ordered  # noqa: E402
from frontier.kits import Built, build, masks_to_parts  # noqa: E402
from frontier.notes import build_kit_by_notes, render_notes, split_segments  # noqa: E402
from frontier.percept import compare  # noqa: E402
from frontier.polish import polish  # noqa: E402
from frontier.spread import Spread, fit_spread, items_of  # noqa: E402
from frontier.stereo import fit_gains, note_sounds, pan_and_gain, separate_stereo, split, stereo_kits  # noqa: E402
from frontier.try_on_stems import one_song  # noqa: E402

SR = 22050


def _tone(freq: float, decay: float, sec: float, amp: float = 0.5, seed: int = 0) -> np.ndarray:
    t = np.arange(int(sec * SR)) / SR
    rng = np.random.default_rng(seed)
    a = amp * np.exp(-t / decay) * (np.sin(2 * np.pi * freq * t) + 0.3 * rng.standard_normal(t.size))
    a[: int(0.001 * SR)] *= np.linspace(0, 1, int(0.001 * SR))
    return np.concatenate([np.zeros(int(0.002 * SR)), a])


def _kit(parts: dict[str, list[np.ndarray]]) -> Kit:
    out, ranges = {}, {}
    for c, smp in parts.items():
        pk = [20 * np.log10(np.max(np.abs(s))) for s in smp]
        out[c] = [Layer(1, 127, list(smp), [0.0] * len(smp), pk, [np.zeros(1)] * len(smp), [None] * len(smp))]
        ranges[c] = level_range_for(pk)
    return Kit(SR, out, {}, ranges)


@pytest.fixture(scope="module")
def song():
    """キックとスネアを、重ならない位置で交互に 12 打。"""
    kit = _kit({"kick": [_tone(60, 0.08, 0.35)], "snare": [_tone(200, 0.05, 0.3, seed=1)]})
    hits = [Hit(0.2 + 0.4 * i, "kick" if i % 2 == 0 else "snare", 127 if i % 3 else 90) for i in range(12)]
    return kit, hits, render_midi(hits, kit, duration=5.2)


def test_loudness_distance_tells_missing_from_extra(song):
    kit, hits, x = song
    same = compare(x, x, SR)
    assert same["loudness"] < 1e-9
    fewer = compare(x, render_midi(hits[:3] + hits[4:], kit, duration=5.2), SR)
    more = compare(x, render_midi(hits + [Hit(0.4, "snare", 127)], kit, duration=5.2), SR)
    assert fewer["missing"] > 5 * fewer["extra"] and fewer["less"] > 5 * fewer["more"]
    assert more["extra"] > 5 * more["missing"] and more["more"] > 5 * more["less"]
    # 全体の音量の違いは、数えない
    assert compare(x, 0.5 * x, SR)["loudness"] < 1e-3


def _items(hits, kit):
    return [Item(h.cls, h.time, level_for_velocity(h.velocity, kit.level_range[h.cls])) for h in hits]


def test_ear_renderer_follows_the_waveform_and_keeps_its_table_consistent(song):
    kit, hits, x = song
    R = EarRenderer(x, kit, SR)
    R.load(_items(hits, kit))
    assert R.distance() < 0.02  # 元の音と同じ鳴らし方なら、波形なしの計算でも、差はほとんど無い
    snare = R.items["snare"][2]
    before = R.distance()
    on, level, gain = R.try_options(snare, [(True, snare.level), (False, snare.level), (True, snare.level - 9.0)])
    assert on and gain == 0.0 and R.distance() == pytest.approx(before)
    # 消す・足すを直接に行った表と、最初から作り直した表が同じ
    for i in R.items["kick"][:2]:
        R.try_options(i, [(True, i.level - 6.0)])
    E = R.E.copy()
    R.load([i for v in list(R.items.values()) for i in v])
    assert np.max(np.abs(E - R.E)) < 1e-9 * R.E.max()


def test_refit_finds_the_levels_that_made_the_sound(song):
    """強さを 6 dB ずつ間違えて始めても、聞こえの差を減らすだけで、元の強さの 1 dB 以内に戻る。"""
    kit, hits, x = song
    R = EarRenderer(x, kit, SR)
    items = _items(hits, kit)
    truth = {(i.cls, i.time): i.level for i in items}
    for k, i in enumerate(items):
        i.level += 6.0 if k % 2 else -6.0
    R.load(items)
    far = R.distance()
    refit_levels(R)
    assert R.distance() < 0.2 * far
    assert max(abs(i.level - truth[i.cls, i.time]) for v in R.items.values() for i in v) <= 1.0
    # MIDI の強さに直しても、同じ音になる
    hs, k2 = R.result()
    assert compare(x, render_midi(hs, k2, duration=5.2), SR)["loudness"] < 0.02


def test_polish_moves_a_wrong_sample_toward_the_recording(song):
    """キットの音の高い所だけを 6 dB 下げておくと、磨き直しは、その分を戻す方へ動かす。"""
    kit, hits, x = song
    dull = {}
    for c, layers in kit.parts.items():
        Z = np.fft.rfft(layers[0].samples[0])
        f = np.fft.rfftfreq(layers[0].samples[0].size, 1 / SR)
        dull[c] = [np.fft.irfft(Z * np.where(f > 1500, 0.5, 1.0), layers[0].samples[0].size)]
    k0 = _kit(dull)
    R = EarRenderer(x, k0, SR)
    R.load(_items(hits, k0))
    k1, gains = polish(R)
    d0, d1 = (compare(x, render_midi(hits, k, duration=5.2), SR)["loudness"] for k in (k0, k1))
    assert d1 < 0.7 * d0 and len(gains) == 2


def test_graft_borrows_a_longer_tail_but_not_one_with_another_hit():
    full = [_tone(200, 0.12, 1.2, amp=0.5, seed=s) for s in range(4)]
    cut = full[0][: int(0.12 * SR)].copy()
    cut[-int(0.01 * SR) :] *= np.linspace(1, 0, int(0.01 * SR))
    seg = lambda a, t: Segment("snare", t, a, 20 * np.log10(np.max(np.abs(a))))  # noqa: E731
    kit = _kit({"snare": [cut]})
    k1, info = graft(kit, [seg(cut, 0.0)] + [seg(a, 1.0 + i) for i, a in enumerate(full[1:])], SR, np.random.default_rng(0))
    got = k1.parts["snare"][0].samples[0]
    assert info["grafted"] == 1 and got.size > 3 * cut.size
    e = lambda a, t0, t1: 10 * np.log10(np.mean(a[int(t0 * SR) : int(t1 * SR)] ** 2) + 1e-14)  # noqa: E731
    for t0, t1 in ((0.13, 0.2), (0.2, 0.3), (0.3, 0.4)):
        assert abs(e(got, t0, t1) - e(full[0], t0, t1)) < 3.0  # 切れていなければ鳴っていたはずの音量
    # 余韻の途中に、別の打が入っている音からは、継がない
    dirty = [a + np.concatenate([np.zeros(int(0.3 * SR)), a])[: a.size] for a in full[1:]]
    k2, info = graft(kit, [seg(cut, 0.0)] + [seg(a, 1.0 + i) for i, a in enumerate(dirty)], SR, np.random.default_rng(0))
    assert info["grafted"] == 0 and info["none"] == 1 and k2.parts["snare"][0].samples[0].size == cut.size


def test_shared_residual_loses_nothing():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(SR)
    cfg = NMFDConfig()
    X = _stft(x, cfg)[2]
    M = rng.random((3, *X.shape))
    M /= M.sum(axis=0)
    for share in (0.0, 0.5, 1.0):
        parts, stats = masks_to_parts(X, M, ["kick", "snare", "residual"], cfg, x.size, share)
        assert np.max(np.abs(sum(parts.values()) - x)[2048:-2048]) < 1e-9
        assert np.sum(parts["residual"] ** 2) < (1.1 - share) * np.sum(x**2)
        assert set(stats["kept"]) == {"kick", "snare", "residual"}


def test_build_is_the_same_procedure_as_the_product():
    """実験の `build` が、製品の `analyze` の後半と同じキットと打点を作る（実験の数字を、製品の数字として読めること）。"""
    hits = [Hit(0.1 + 0.5 * i, ("kick", "snare", "hihat_closed")[i % 3], 60 + 5 * i) for i in range(12)]
    x = render(hits, sr=SR, duration=7.0)
    a = analyze(x, SR, hits=[Hit(h.time, h.cls, None) for h in hits])
    b = build(a.parts, a.sep_stats, hits, SR)
    assert [(h.time, h.cls, h.velocity) for h in b.hits] == [(h.time, h.cls, h.velocity) for h in a.hits]
    assert np.array_equal(render_midi(b.hits, b.kit, duration=a.duration), preview(a))


def test_blind_page_hides_the_answer_and_reads_it_back(tmp_path, song):
    """目隠しのページ: どちらがどちらかはページに書かれず、鍵のファイルで答え合わせができる。答えは、そのフォルダのものだけを受け取る。"""
    import base64
    import json
    import re
    import subprocess

    import soundfile as sf

    x = song[2]
    d = tmp_path / "stems" / "a01"
    d.mkdir(parents=True)
    late = np.concatenate([np.zeros(int(0.03 * SR)), x])[: x.size]
    for name, y in (("original_cut", x), ("rerender_midi_good", 0.5 * x), ("rerender_midi_bad", 0.5 * late)):
        sf.write(d / f"{name}.wav", y, SR, subtype="FLOAT")
    tool = Path(__file__).resolve().parents[1] / "frontier" / "blind_page.py"
    out = tmp_path / "listen"
    run = lambda *a: subprocess.run([sys.executable, str(tool), *map(str, a)], capture_output=True, text=True, encoding="utf-8")  # noqa: E731
    r = run("make", tmp_path / "stems", "good", "bad", "--out", out, "--per-song", 2, "--seconds", 1)
    assert r.returncode == 0, r.stderr
    page, key = (out / "index.html").read_text(encoding="utf-8"), json.loads((out / "key.json").read_text(encoding="utf-8"))
    assert "good" not in page and "a01" not in page and len(key["trials"]) >= 1
    for t in key["trials"]:
        assert {t["x"], t["y"]} == {"good", "bad"}
        assert t["measures"]["good"]["loudness"] < 0.01 < t["measures"]["bad"]["loudness"]  # 音量の違いは数えず、ずれは数える
    ans = {"id": key["id"], "answers": {str(k): {"pick": "x" if t["x"] == "good" else "y", "sure": 2} for k, t in enumerate(key["trials"])}}
    (tmp_path / "answers.json").write_text(json.dumps(ans), encoding="utf-8")
    r = run("read", out, tmp_path / "answers.json")
    n = len(key["trials"])
    assert r.returncode == 0 and f"good が近い {n}、bad が近い 0" in r.stdout and f"| 聞こえ | {n} | {n} |" in r.stdout
    (tmp_path / "other.json").write_text(json.dumps({**ans, "id": "ほかのフォルダ"}), encoding="utf-8")
    assert run("read", out, tmp_path / "other.json").returncode == 1
    # 1 つのファイルにした形: 音がページに入り、終わりの画面の「答えの文字」で答え合わせができる。組を混ぜたら、組ごとに数える
    sf.write(d / "rerender_midi_best.wav", x, SR, subtype="FLOAT")
    one = tmp_path / "one"
    r = run("make", tmp_path / "stems", "good", "bad", "--also", "best:bad", "--single", "--out", one, "--per-song", 1, "--seconds", 1)
    assert r.returncode == 0, r.stderr
    page, key = (one / "index.html").read_text(encoding="utf-8"), json.loads((one / "key.json").read_text(encoding="utf-8"))
    assert page.count("data:audio/flac;base64,") == 6 and not (one / "clips").exists() and "best" not in page
    code = key["id"] + ":" + ",".join(("y" if t["x"] == "bad" else "x") + "2" + ("a" if t["pair"][0] == "best" else "") for t in key["trials"])
    r = run("read", one, code)
    assert r.returncode == 0 and "good が近い 1、bad が近い 0" in r.stdout and "best が近い 1、bad が近い 0" in r.stdout
    assert "| 打が抜けている | 0 | 1 |" in r.stdout  # best を選んだ問で、選ばなかった bad に付けた印
    # 終わりの画面の文字には、`#` の後に、答え合わせに要る分が入る。フォルダが無くても、同じ数え方ができる（途中で折り返されていても）
    sealed = base64.b64decode(re.search(r'SEAL="([^"]+)"', page).group(1)).decode("utf-8")
    alone = run("read", (code + "#" + sealed)[:40] + "\n " + (code + "#" + sealed)[40:])
    assert alone.returncode == 0 and alone.stdout == r.stdout
    for cut in (code, code + "#" + sealed[:-1], code + "#" + sealed[:20]):  # `#` の後ろが無いか、途中で切れていれば、文字だけでは数えない
        bad = run("read", cut)
        assert bad.returncode == 2 and "Traceback" not in bad.stderr
    kept = run("read", one, code + "#" + sealed[:20])  # ページのフォルダがあれば、答えの分だけで数えられる
    assert kept.returncode == 0 and kept.stdout == r.stdout


def test_notes_unsplit_is_the_same_sound_as_the_product(song):
    """奏法に分けないキットなら、`render_notes` は、製品の鳴らし方（`render_midi`）と 1 サンプルも違わない。"""
    kit, hits, x = song
    assert np.array_equal(render_notes(hits, kit, 5.2), x)


def test_notes_separate_open_from_closed_and_choke_across_them():
    """長く鳴る音と、短い音（同じ種類、同じ強さの幅）は、別のノートに分かれる。長い音は、次の短い打で止まる。強さだけの違いでは分かれない。"""
    rng = np.random.default_rng(3)
    amps = 10 ** (rng.uniform(-9, 0, 24) / 20) * 0.5
    segs = [Segment("hihat", 0.3 * i, _tone(3000, 0.15 if i % 3 == 0 else 0.02, 0.28, amp=a, seed=i), 0.0) for i, a in enumerate(amps)]
    names, info = split_segments(segs, SR)
    a, b = {names[i] for i in range(24) if i % 3 == 0}, {names[i] for i in range(24) if i % 3}
    assert a == {"hihat~1"} and b == {"hihat~0"}, info
    same = [Segment("hihat", 0.3 * i, _tone(3000, 0.02, 0.28, amp=v, seed=i), 0.0) for i, v in enumerate(amps)]
    assert set(split_segments(same, SR)[0].values()) == {"hihat"}
    kit = build_kit_by_notes(segs, names, SR)
    for c in kit.parts:
        kit.level_range[c] = (-30.0, 0.0)
    y = render_notes([Hit(0.1, "hihat~1", 120), Hit(0.2, "hihat~0", 60)], kit, 0.6)
    alone = render_notes([Hit(0.1, "hihat~1", 120)], kit, 0.6)
    tail = slice(int(0.27 * SR), int(0.35 * SR))
    assert np.sqrt(np.mean(y[tail] ** 2)) < 0.1 * np.sqrt(np.mean(alone[tail] ** 2))


def test_fit_notes_and_choose_bring_back_the_right_sounds():
    """2 つの奏法が混ざった曲を、強さだけで 1 列から選ぶと違う音が鳴る。奏法に分けて選び直すと、ほぼ元の音に戻る。"""
    rng = np.random.default_rng(5)
    kinds = [int(k) for k in rng.random(30) < 0.4]
    amps = 10 ** (rng.uniform(-9, 0, 30) / 20) * 0.5
    clips = [_tone(3000, 0.12 if k else 0.02, 0.18, amp=a, seed=i % 7 + 10 * k) for i, (k, a) in enumerate(zip(kinds, amps))]
    x = np.zeros(int(6.4 * SR))
    times = [0.1 + 0.2 * i for i in range(30)]
    for t, c in zip(times, clips):
        i = int(round(t * SR)) - int(round(0.002 * SR))
        x[i : i + c.size] += c
    segs = [Segment("hihat", t, c, 20 * np.log10(np.max(np.abs(c)))) for t, c in zip(times, clips)]
    pk = [s.peak_db for s in segs]
    kit = Kit(SR, {"hihat": [Layer(1, 127, clips[:8], times[:8], pk[:8], [np.zeros(6)] * 8, [None] * 8)]}, {}, {"hihat": level_range_for(pk)})
    lo, hi = kit.level_range["hihat"]
    from drumeval.extract import velocity_for_level

    hits = [Hit(t, "hihat", velocity_for_level(p, (lo, hi))) for t, p in zip(times, pk)]
    b = Built(hits, kit, segs, pk)
    hs, k, _ = fit_notes(x, SR, b, total=8)
    before = compare(x, render_midi(hits, kit, duration=6.4), SR)["loudness"]
    after = compare(x, render_notes(hs, k, 6.4), SR)["loudness"]
    assert after < 0.5 * before
    assert rand_index(kinds, [h.cls for h in hs]) > 0.9
    # 音の選び直しは、計算の表を壊さない（作り直しても同じ差）
    R = EarRenderer(x, kit, SR)
    R.load([Item("hihat", t, p) for t, p in zip(times, pk)])
    choose(R, kit, segs, np.random.default_rng(0))
    d = R.distance()
    R.load([i for l in R.items.values() for i in l])
    assert abs(R.distance() - d) < 1e-9


def test_table_stays_consistent_while_hits_are_added_and_removed(song):
    """打を消す・足す・戻すを繰り返しても、途中の表は、最初から作り直した表と同じ（止め合いの、前の打の余韻も含めて）。"""
    kit, hits, x = song
    R = EarRenderer(x, kit, SR, onset=1.0)
    R.load(_items(hits, kit))
    a, b = R.items["kick"][1], R.items["snare"][3]
    R.apply(a, False, a.level)
    R.apply(b, True, b.level - 5.0)
    R.apply(a, True, a.level - 2.0)
    R.apply(R.items["kick"][4], False, 0.0)
    E = R.E.copy()
    R._rebuild()
    assert np.max(np.abs(E - R.E)) < 1e-9 * R.E.max()


def test_velocity_table_reaches_a_sound_that_nearest_level_never_plays():
    """大きさが同じ 2 つの音のうち、片方は、いまの約束（一番近い大きさの音）では一度も鳴らない。段の表なら、打ごとに選べて、約束のままの写しで鳴る。"""
    short, long = _tone(3000, 0.015, 0.18), _tone(3000, 0.12, 0.18, seed=3)
    long = long * np.max(np.abs(short)) / np.max(np.abs(long))
    kit = _kit({"hihat": [short, long]})
    kinds = [0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 0]
    x = np.zeros(int(4.4 * SR))
    for i, k in enumerate(kinds):
        n = int(round((0.1 + 0.2 * i) * SR)) - int(round(0.002 * SR))
        x[n : n + short.size] += (short, long)[k]
    pk = float(20 * np.log10(np.max(np.abs(short))))
    items = [Item("hihat", 0.1 + 0.2 * i, pk) for i in range(len(kinds))]
    R = fit_spread(x, SR, kit, items)
    hs, k2 = R.result()[0], R.expanded()
    only = render_midi([Hit(i.time, "hihat", 127) for i in items], kit, duration=4.4)
    assert compare(x, render_midi(hs, k2, duration=4.4), SR)["loudness"] < 0.35 * compare(x, only, SR)["loudness"]
    # 写しのキットは、127 段のどこでも、表の通りの音と大きさで鳴る
    pool = sorted(((a, q) for a, q, _ in kit.all_samples("hihat")), key=lambda t: t[1])
    for v in (1, 40, 100, 118, 121, 124, 126, 127):
        y = render_midi([Hit(0.1, "hihat", v)], k2, duration=0.5)
        a, q = pool[R.table["hihat"][v - 1]]
        want = a * 10 ** ((level_for_velocity(v, k2.level_range["hihat"]) - q) / 20)
        n = int(round(0.1 * SR)) - int(round(0.002 * SR))
        np.testing.assert_allclose(y[n : n + a.size], want, atol=1e-9)


def test_note_left_without_hits_can_still_be_chosen():
    """MIDI の刻みに乗せる時点で打が 1 つも無いノートがあっても、止まらずに、後から選び直せる。"""
    low, high = _tone(400, 0.05, 0.5), _tone(4000, 0.05, 0.5)
    kit = _kit({"hihat~0": [low], "hihat~1": [high]})
    kit = Kit(kit.sr, kit.parts, kit.feat_norm, {})  # 奏法に分けたキットは、強さの範囲を持たずに始まる
    hits = [Hit(0.2 + 0.4 * k, "hihat~1", 100) for k in range(4)]
    lv = 20 * np.log10(np.max(np.abs(high)))
    ranged = Kit(kit.sr, kit.parts, kit.feat_norm, dict.fromkeys(kit.parts, level_range_for([lv])))
    x = render_notes(hits, ranged, 2.0)
    R = EarRenderer(x, kit, SR)
    R.load([Item("hihat~0", h.time, lv) for h in hits])
    R.snap()
    assert set(R.grid) == set(kit.parts)
    refit_levels(R, notes=True)
    assert [i.cls for i in R.items["hihat"]] == ["hihat~1"] * 4
    hs, k = R.result()
    assert compare(x, render_notes(hs, k, 2.0), SR)["loudness"] < 0.02


def test_stereo_kit_keeps_the_mono_sound_and_brings_back_the_sides(song):
    """左右の 2 本で切り出したキットは、左右を平均すると今のキットと同じ音で、左右に振った太鼓の位置が戻る。定位だけを合わせる方も、位置を当てる。"""
    from drumeval.mixer import pan_gains

    kit, hits, _ = song
    parts = note_sounds(hits, kit, 5.2)
    pans = {"kick": 0.0, "snare": 0.6}
    X = np.stack([sum(pan_gains(pans[c])[k] * y for c, y in parts.items()) for k in range(2)], axis=1)
    m = X.mean(axis=1)
    mono, stats, sides = split(X, SR, hits)
    b = build(mono, stats, hits, SR)
    left, right = stereo_kits(b.kit, sides, b.hits, SR)
    for c in b.kit.parts:
        for a, l, r in zip(b.kit.parts[c][0].samples, left.parts[c][0].samples, right.parts[c][0].samples):
            assert np.max(np.abs(a - 0.5 * (l + r))) < 1e-9
    L, R = (render_midi(b.hits, k, duration=5.2) for k in (left, right))
    center = render_midi(b.hits, b.kit, duration=5.2)
    assert np.max(np.abs(0.5 * (L + R) - center)) < 1e-9
    assert np.mean((X[:, 1] - R) ** 2) < 0.5 * np.mean((X[:, 1] - center) ** 2)
    # 音を入れ替えて大きさを合わせた席（`choose`）も、強さの段ごとの表と重ねた形も、左右の平均は、モノラルの形と同じ
    b.kit.parts["snare"][0].samples[0] = 1.3 * b.kit.parts["snare"][0].samples[0]
    T = fit_spread(m, SR, ordered(b.kit), items_of(b.hits, b.kit))
    hs, pair = T.result()[0], [render_midi(T.result()[0], T.expanded(k), duration=5.2) for k in stereo_kits(T.kit, sides, b.hits, SR)]
    assert np.max(np.abs(0.5 * (pair[0] + pair[1]) - render_midi(hs, T.expanded(), duration=5.2))) < 1e-9
    g = fit_gains(X, parts, SR)
    assert abs(pan_and_gain(*g["snare"])[0] - 0.6) < 0.1 and abs(pan_and_gain(*g["kick"])[0]) < 0.1 and compare(m, center, SR)["loudness"] < 0.1


def test_the_side_signal_helps_to_split_sounds_that_overlap():
    """真ん中のスネアと、右に振ったハイハットが、同じ時刻・同じ帯域で鳴るとき、中央と差を一緒に分解すると、どちらも本当の音に近づく。"""
    rng, n, t = np.random.default_rng(3), 6 * SR, np.arange(int(0.25 * SR)) / SR
    true, hits = {c: np.zeros((n, 2)) for c in ("snare", "hihat")}, []
    for i in range(11):
        sec, a = 0.2 + 0.5 * i, int((0.2 + 0.5 * i) * SR)
        hat = np.fft.rfft(rng.standard_normal(t.size))
        hat[np.fft.rfftfreq(t.size, 1 / SR) < 3000] = 0
        true["hihat"][a : a + t.size] += (np.fft.irfft(hat, t.size) * np.exp(-t / 0.05) * 0.15)[:, None] * [0.2, 1.0]
        hits.append(Hit(sec, "hihat", 90))
        if i % 2:
            true["snare"][a : a + t.size] += (rng.standard_normal(t.size) * np.exp(-t / 0.06) * 0.25)[:, None]
            hits.append(Hit(sec, "snare", 100))
    snr = {}
    for views in ("", "MS"):
        _, _, sides = separate_stereo(sum(true.values()), SR, hits, views=views)
        snr[views] = {c: 10 * np.log10(np.sum(y**2) / np.sum((y - np.stack([s[c] for s in sides], axis=1)) ** 2)) for c, y in true.items()}
    assert all(snr["MS"][c] > snr[""][c] + 2.0 for c in true), snr


def test_written_midi_plays_what_the_search_chose():
    """音量の近い音が並ぶキットでも、選び直しの結果を MIDI とキットに書き出して読み直した音が、探した時の音と同じ（MIDI の刻みで選ばれる音が入れ替わらない）。"""
    kit = _kit({"kick": [_tone(50 + 6 * j, 0.06 + 0.01 * j, 0.3, amp=0.5 * 10 ** (0.03 * j / 20), seed=j) for j in range(8)]})
    rng = np.random.default_rng(0)
    pool = sorted(((s, p) for s, p, _ in kit.all_samples("kick")), key=lambda t: t[1])
    pick = [int(rng.integers(8)) for _ in range(10)]
    x = np.zeros(int(4.5 * SR))
    for i, j in enumerate(pick):
        at = int((0.2 + 0.4 * i - 0.002) * SR)
        x[at : at + pool[j][0].size] += pool[j][0]
    R = EarRenderer(x, kit, SR, onset=1.0)
    R.load([Item("kick", 0.2 + 0.4 * i, pool[0][1]) for i in range(len(pick))])
    refit_levels(R)
    found = R.distance()
    hs, k = R.result()
    Q = EarRenderer(x, k, SR, onset=1.0)
    Q.load(_items(hs, k))
    assert Q.distance() == pytest.approx(found, abs=1e-6)
    chosen = lambda r: [int(np.argsort(np.abs(r.pools["kick"] - i.level), kind="stable")[0]) for i in r.items["kick"]]  # noqa: E731
    assert chosen(Q) == chosen(R)


def test_final_only_takes_steps_that_reduce_the_distance():
    """まとめた形: どの段でも、自分の基準の差が増えない。出てくるキットは、音の数が今と同じ。"""
    from frontier.final import fit

    kinds = {"kick": [_tone(60, 0.08, 0.35), _tone(60, 0.08, 0.35, amp=0.2, seed=3)], "snare": [_tone(200, 0.05, 0.3, seed=1), _tone(330, 0.09, 0.3, seed=2)]}
    rng = np.random.default_rng(1)
    hits, x, segs = [], np.zeros(int(9.0 * SR)), []
    for i in range(20):
        c = "kick" if i % 2 == 0 else "snare"
        a = kinds[c][int(rng.integers(2))] * float(rng.uniform(0.5, 1.0))
        t = 0.2 + 0.42 * i
        at = int((t - 0.002) * SR)
        x[at : at + a.size] += a[: x.size - at]
        hits.append(Hit(t, c, None))
    parts = {c: np.zeros_like(x) for c in kinds}
    for i, h in enumerate(hits):
        at = int((h.time - 0.002) * SR)
        parts[h.cls][at : at + int(0.35 * SR)] = x[at : at + int(0.35 * SR)]
    b = build(parts, None, hits, SR)
    b.hits = [Hit(h.time, h.cls, int(np.clip(h.velocity + rng.integers(-30, 30), 1, 127))) for h in b.hits]  # 強さを崩してから始める
    stages: dict = {}
    hs, kit, _ = fit(x, SR, b, stages=stages)
    now = []
    for h, k, _ in stages.values():
        R = EarRenderer(x, k, SR, onset=1.0)
        R.load(_items(h, k))
        now.append(R.distance())
    assert all(q <= p + 1e-3 for p, q in zip(now, now[1:]))
    count = lambda k, c: sum(len(l.samples) for q, ls in k.parts.items() if q.split("~")[0] == c for l in ls)  # noqa: E731
    assert {c: count(kit, c) for c in kinds} == {c: count(b.kit, c) for c in kinds}
    assert compare(x, render_notes(hs, kit, 9.0), SR)["loudness"] < 0.5 * compare(x, render_midi(b.hits, b.kit, duration=9.0), SR)["loudness"]


def test_offsets_cross_check_finds_the_far_one_and_the_ones_to_bring_back():
    """公開のずれの表との突き合わせ: 決まった分のかたより（測り方の違い）は数えず、離れている 1 本と、外したうち公開の値と合うものを拾う。"""
    from frontier.compare_offsets import report

    keys = [f"drummer1/session1/{i}_rock_120_beat_4-4_1.midi" for i in range(6)]
    own = {k: (0.010 * i + 0.0013, 5.0) for i, k in enumerate(keys)}
    own[keys[4]] = (0.239, 5.0)  # 1 周期ずれた山を選んだもの
    own[keys[5]] = (0.0513, 0.5)  # 山がはっきりしないので、外すもの
    public = {k: (0.010 * i, "group") for i, k in enumerate(keys)}
    text = report(own, public)
    assert "両方で使える 5 本" in text and "中央 +1.3 ms" in text and "10 ms より離れているもの 1 本" in text and keys[4] in text
    assert "公開の一覧に値があるもの 1 本（うち、自分たちの値も 10 ms 以内で合うもの 1 本）" in text


def test_without_its_own_sound_each_hit_borrows_another():
    """「その打自身の音」を使わせない測り方（実験 24）: どの打も、ほかの打の音で鳴る。使わせれば、書き出した MIDI とキットの音と同じ。"""
    sounds = [_tone(60 + 8 * k, 0.05 + 0.01 * k, 0.3, amp=0.4 * 0.93**k, seed=k) for k in range(8)]
    kit = _kit({"kick": sounds})
    times = [0.1 + 0.35 * k for k in range(len(sounds))]
    kit.parts["kick"][0].source_times[:] = times
    x = np.zeros(int(3.2 * SR))
    for t, a in zip(times, sounds):
        n = int(round(t * SR)) - int(round(0.002 * SR))
        x[n : n + a.size] += a
    items = lambda: [Item("kick", t, p) for t, p in zip(times, kit.parts["kick"][0].peaks_db)]  # noqa: E731
    for allow in (True, False):
        R = NoSelf(x, kit, SR, allow=allow, onset=1.0)
        R.load(items())
        R.sweep()
        R.fit_table("kick")
        R.sweep()
        own = NoSelf(x, kit, SR).own
        mine = [own["kick", round(i.time, 6)] == R.seat(i)[0] for i in R.every()]
        y = render_items(R, 3.2)
        if allow:
            assert all(mine)
            np.testing.assert_allclose(y, render_midi(R.result()[0], R.expanded(), duration=3.2), atol=1e-12)
            best = compare(x, y, SR)["loudness"]
        else:
            assert not any(mine)
            assert compare(x, y, SR)["loudness"] > 5 * best


def test_guard_keeps_a_sound_that_plays_twice_away_from_single_hits():
    """「2 つ目の音」の守り（実験 32）: 中にもう 1 つ音の入ったスネアは、その打自身の音にも同じ位置に 2 つ目がある打か、2 つ目の前に次の打で止まる打でだけ鳴る。"""
    from drumeval.extract import second_onset_sec
    from frontier.guard import Guarded, count_second

    def snare(amp, seed, second=0.0):
        r = np.random.default_rng(seed)
        y = amp * r.standard_normal(int(0.4 * SR)) * np.exp(-np.arange(int(0.4 * SR)) / (0.03 * SR))
        if second:
            n = int(0.15 * SR)
            y[n:] += second * r.standard_normal(y.size - n) * np.exp(-np.arange(y.size - n) / (0.02 * SR))
        return np.concatenate([np.zeros(int(0.002 * SR)), y])

    sounds = [snare(0.20, 1), snare(0.205, 2, 0.15), snare(0.15, 3), snare(0.10, 4)]
    assert [second_onset_sec(s, SR) is not None for s in sounds] == [False, True, False, False]
    kit = _kit({"snare": sounds})
    times, which = [0.2, 0.8, 1.4, 2.0, 2.6, 2.7, 3.3], [0, 1, 2, 3, 0, 2, 1]
    x = np.zeros(int(4.0 * SR))
    for t, j in zip(times, which):
        n = int(round(t * SR)) - int(round(0.002 * SR))
        end = int(round(2.7 * SR)) - n if t == 2.6 else sounds[j].size
        x[n : n + sounds[j].size][:end] += sounds[j][:end]
    peak = lambda j: float(20 * np.log10(np.max(np.abs(sounds[j]))))  # noqa: E731
    items = lambda: [Item("snare", t, peak(1)) for t in times]  # noqa: E731  どの打も、はじめは「2 つ鳴る音」に当たる
    k = ordered(kit)
    G = Guarded(x, k, SR, {"snare": x}, onset=1.0)
    G.load(items())
    R = Spread(x, k, SR)
    R.load(items())
    two = int(np.flatnonzero(np.isfinite(G.second["snare"]))[0])
    free = [it.time for it in G.every() if id(it) not in G.bar]
    assert free == [0.8, 2.6, 3.3]  # 自分の音にも 2 つ目がある 2 打と、0.1 秒後の次の打で止まる打
    assert count_second(R, G) == {"snare": [4, 7]}
    for _ in range(2):
        G.sweep(1e-3)
        G.fit_table("snare")
    G.sweep(1e-3)
    assert G.n_barred() == 0 and all(G.seat(i)[0] == two for i in G.every() if i.time in (0.8, 3.3))


def test_guard_keeps_a_cut_sound_away_from_hits_that_can_ring_longer():
    """「短く鳴る音」の守り（実験 32）: 余韻の途中で切れたキックは、すぐ次の打が来る打には使ってよく、長く鳴っていられる打には使わない。数え方は、本作業の「短く鳴る打」と同じ。"""
    from drumeval.extract import short_ringing_hits
    from frontier.guard import Guarded

    whole = _tone(60, 0.06, 0.6, amp=0.50)
    cut = 1.01 * whole[: int(0.14 * SR)]  # 切った所で、まだ −25 dB ほど
    kit = _kit({"kick": [whole, cut]})
    times = [0.2, 0.33, 1.0]  # 1 打目だけ、0.13 秒後に次の打が来る
    x = np.zeros(int(2.0 * SR))
    for t, a in zip(times, (cut, whole, whole)):
        n = int(round((t - 0.002) * SR))
        x[n : n + a.size] += a
    near_cut = float(20 * np.log10(np.max(np.abs(cut))))
    free, held = (Guarded(x, ordered(kit), SR, {"kick": x}, short=v, onset=1.0) for v in (False, True))
    for R in (free, held):
        R.load([Item("kick", t, near_cut) for t in times])  # どの打も、はじめは、切れた音に当たる
    short = lambda R: short_ringing_hits(R.result()[0], R.expanded(), 2.0)["kick"]  # noqa: E731
    assert not free.bar and [i.time for i in held.every() if id(i) in held.bar] == [0.33, 1.0]
    assert short(free) == (2, 3) and held.n_barred() == 2
    held.sweep(1e-3)
    assert short(held) == (0, 3) and held.n_barred() == 0


def test_chunked_order_gives_the_same_answer_however_the_chunks_are_shared():
    """`Spread.order`: 曲を 4 秒ごとに区切り、偶数番目の区間を先に直す順なら、同じ番どうしの区間を、どの順に（別々のスレッドで）計算しても、答えは同じ。"""
    rng = np.random.default_rng(5)
    kit = _kit({"snare": [_tone(180 + 15 * k, 0.08, 0.5, 0.10 * 1.2**k, k) for k in range(6)], "cymbal": [_tone(3000 + 400 * k, 0.9, 2.2, 0.10 * 1.3**k, 9 + k) for k in range(4)]})
    hits = [("snare", t) for t in np.arange(0.3, 17.5, 0.55)] + [("cymbal", t) for t in (0.3, 3.97, 4.05, 7.96, 8.02, 11.98, 12.01, 15.9)]  # 長く鳴る音を、区間の境目に
    x = np.zeros(int(19 * SR))
    for c, t in hits:
        a = kit.parts[c][0].samples[int(rng.integers(len(kit.parts[c][0].samples)))]
        n = int(round((t - 0.002) * SR))
        x[n : n + a.size] += a * 10 ** (rng.uniform(-3, 3) / 20)

    class Backwards(Spread):
        def order(self):
            part = lambda i: int(i.time // self.chunk_sec)  # noqa: E731
            return sorted(self.every(), key=lambda i: (part(i) % 2, -part(i)))

    fitted = [fit_spread(x, SR, ordered(kit), [Item(c, t, -14.0) for c, t in hits], rounds=1, stay=1e-3, chunk_sec=4.0, make=make) for make in (Spread, Backwards)]
    (a, b), part = fitted, [int(i.time // 4.0) for i in fitted[0].order()]
    assert part == sorted(part, key=lambda q: (q % 2, q)) and {0, 1, 2, 3, 4} == set(part) and a.order() != b.order()
    assert [i.level for i in a.every()] == [i.level for i in b.every()] and all(np.array_equal(a.table[c], b.table[c]) for c in a.table)
    assert len({i.level for i in a.every()}) > 5 and np.array_equal(a.E, b.E)


def test_keep_energy_restores_the_level_lost_when_parts_of_different_hits_are_mixed():
    """実験 36: 割合で分けた音を、別の打の音と足すと、重なった所の大きさが失われる。配り直した音では、失われない。波形のそろう低い帯域は、そのまま。"""
    from scipy.signal import butter, sosfiltfilt

    from frontier.energy import BAND, FLOOR, keep_energy

    rng = np.random.default_rng(3)
    mid = slice(SR // 4, -SR // 4)  # 音の端は、切れ目の雑音が入るので見ない
    power = lambda v: float(np.mean(v[mid] ** 2))  # noqa: E731
    same = lambda u, v, tol=2e-3: np.allclose(u[mid], v[mid], atol=tol)  # noqa: E731
    share = {"kick": 0.5, "hihat": 0.3, "residual": 0.2}
    only = lambda kind, hz: sosfiltfilt(butter(8, hz, kind, fs=SR, output="sos"), rng.standard_normal(2 * SR) * 0.1)  # noqa: E731
    for songs, keeps in (([only("high", 1.5 * BAND[1]) for _ in range(2)], False), ([only("low", BAND[0] / 2)] * 2, True)):  # 高い雑音（打ごとに違う）と、低い胴鳴り（毎回同じ）
        plain = [{c: m * x for c, m in share.items()} for x in songs]
        again = [keep_energy(p, SR) for p in plain]
        for c, m in share.items():
            assert same(again[0][c], plain[0][c] * (1.0 if c == "residual" or keeps else m**-0.5))
        other = lambda p: power(p[0]["kick"] + p[1]["hihat"]) / power(songs[0])  # noqa: E731, B023  # 別の打の音どうし。残差の 0.2 を除いた分が、正しい大きさ
        assert abs(other(plain) - (0.64 if keeps else 0.34)) < 0.02 and abs(other(again) - (0.64 if keeps else 0.8)) < 0.04  # 0.5² + 0.3² → 0.5 + 0.3
        assert same(keep_energy(plain[0], SR, 1.0)["kick"], plain[0]["kick"], 1e-5)  # 1 なら、そのまま
        small = {"kick": 0.95 * songs[0], "hihat": 0.05 * songs[0], "residual": np.zeros(songs[0].size)}
        assert same(keep_energy(small, SR)["hihat"], small["hihat"] * (1.0 if keeps else FLOOR**-0.5))  # 取り分の小さい所は、6 dB まで
        assert same(keep_energy(small, SR, band=None)["hihat"], small["hihat"] * FLOOR**-0.5)  # 全部の帯域で


def test_louder_cuts_the_same_sound_as_keep_energy():
    """実験 36: 製品に入れるなら、切り出す所だけを、そのパートと元の音から計算する。曲の全体で、全部のパートから計算する形と、同じ音になる（曲の頭と終わりでも）。"""
    from scipy.signal import butter, sosfiltfilt

    from frontier.energy import keep_energy, louder

    rng = np.random.default_rng(5)
    x = rng.standard_normal(2 * SR) * 0.1
    low = sosfiltfilt(butter(4, 1500, fs=SR, output="sos"), x) * (0.5 + 0.4 * np.sin(np.arange(x.size) / SR * 6))  # 取り分が、帯域と時間で変わる
    parts = {"kick": low, "residual": x - low}
    whole = keep_energy(parts, SR)["kick"]
    for lo, hi in ((0, 9000), (11_011, 32_345), (x.size - 7000, x.size)):
        y = louder(low, x, SR, lo, hi)
        assert y.size == hi - lo and np.sum((y - whole[lo:hi]) ** 2) < 1e-3 * np.sum(whole[lo:hi] ** 2)
        assert np.sum((low[lo:hi] - whole[lo:hi]) ** 2) > 1e-2 * np.sum(whole[lo:hi] ** 2)  # そのままの音とは違う
    assert np.allclose(louder(low, x, SR, 20_000, 30_000, floor=1.0), low[20_000:30_000], atol=1e-9)  # 1 なら、そのまま


def test_width_lost_in_the_mono_mix_comes_back_as_level():
    """実験 39: 左右で違う高い音は、平均すると −3 dB。左右の差を渡すと、真ん中から鳴らすまま、左右の平均の大きさに戻る。左右で同じ低い音は、そのまま。"""
    from scipy.signal import butter, sosfiltfilt

    from frontier.energy import keep_energy, louder

    rng = np.random.default_rng(7)
    only = lambda kind, hz: butter(8, hz, kind, fs=SR, output="sos")  # noqa: E731
    low = sosfiltfilt(only("low", 300), rng.standard_normal(2 * SR)) * 0.5
    left, right = (low + sosfiltfilt(only("high", 2500), rng.standard_normal(2 * SR)) * 0.1 for _ in range(2))
    mid, side = 0.5 * (left + right), 0.5 * (left - right)
    level = lambda v, kind, hz: 10 * np.log10(np.mean(sosfiltfilt(only(kind, hz), v)[SR // 4 : -SR // 4] ** 2))  # noqa: E731
    want = 10 * np.log10(0.5 * (10 ** (level(left, "high", 3000) / 10) + 10 ** (level(right, "high", 3000) / 10)))
    back = keep_energy({"x": mid}, SR, side=side)["x"]
    assert level(mid, "high", 3000) - want == pytest.approx(-3.0, abs=0.3) and level(back, "high", 3000) - want == pytest.approx(0.0, abs=0.4)
    assert abs(level(back, "low", 250) - level(mid, "low", 250)) < 0.05
    assert np.allclose(keep_energy({"x": mid}, SR, side=np.zeros(mid.size))["x"], keep_energy({"x": mid}, SR)["x"], atol=1e-6)  # モノラルなら、何もしない
    cut = louder(mid, mid, SR, 11_011, 32_345, side=side)  # 切り出す所だけを計算しても、同じ音
    assert np.sum((cut - back[11_011:32_345]) ** 2) < 1e-3 * np.sum(cut**2)


def test_louder_sounds_leave_the_midi_and_the_choice_of_sounds_alone(song):
    """実験 36: 替えるのは、キットの音の中身だけ。打点・強さ・どの打の音か・大きさの目盛りは、そのまま（配り直した音で強さを測ると、漏れた音に引かれる）。"""
    from frontier.cover import cover_kit
    from frontier.energy import keep_energy, with_sounds

    _, hits, x = song
    half = {"kick": 0.5 * x, "snare": 0.5 * x, "residual": np.zeros(x.size)}  # どこも半分ずつ重なっている分け方
    b = build(half, None, hits, SR)
    e = with_sounds(b, keep_energy(half, SR), SR)
    assert e.hits == b.hits and e.levels_db == b.levels_db and e.kit.level_range == b.kit.level_range
    for c, layers in b.kit.parts.items():
        for old, new in zip(layers, e.kit.parts[c]):
            assert new.source_times == old.source_times and new.peaks_db == old.peaks_db
            for u, v in zip(new.samples, old.samples):
                f, (p, q) = np.fft.rfftfreq(v.size, 1 / SR), (np.abs(np.fft.rfft(k)) ** 2 for k in (u, v))
                assert u.size == v.size
                for band, want in ((f < 250, 1.0), (f > 3000, 2.0)):  # 低い帯域はそのまま、高い帯域は +3 dB
                    assert q[band].sum() < 1e-3 * q.sum() or abs(p[band].sum() / q[band].sum() - want) < 0.1 * want
    for old, new in zip(b.segments, e.segments):
        assert (old.cls, old.time, old.peak_db, old.confidence) == (new.cls, new.time, new.peak_db, new.confidence)
    again = cover_kit(e, x, SR, 3)
    assert all(pk in {s.peak_db for s in b.segments} for c in again.parts for pk in again.parts[c][0].peaks_db)


def test_clean_removes_what_only_one_hit_has_and_leaves_rare_sounds_alone():
    """実験 38: 似た打の中央値より大きい所だけを下げる。1 回だけ付いてきたベースは消え、キックはそのまま。似た打の無い音（1 回だけの長い音）は、変えない。"""
    from drumeval.extract import Segment
    from frontier.clean import clean_kit

    rng = np.random.default_rng(2)
    kick = lambda amp, k: _tone(60, 0.07, 0.6, amp, k)  # noqa: E731
    n = int(0.6 * SR)
    bass = 0.12 * np.sin(2 * np.pi * 330 * np.arange(n) / SR) * np.minimum(np.arange(n) / (0.01 * SR), 1.0)
    db = lambda v: float(20 * np.log10(np.max(np.abs(v)) + 1e-12))  # noqa: E731
    plain = [kick(10 ** (rng.uniform(-14, -6) / 20), k) for k in range(14)]
    sounds = [plain[0][:n] + bass[: plain[0][:n].size], *plain[1:], _tone(60, 0.5, 1.4, 0.4, 50)]  # はじめの音にベース、最後は、1 つだけ長く伸びる音
    segs = [Segment("kick", 0.5 * k, v, db(v)) for k, v in enumerate(sounds)]
    use = [0, 3, len(sounds) - 1]
    kit = Kit(SR, {"kick": [Layer(0, 127, [segs[k].audio for k in use], [segs[k].time for k in use], [segs[k].peak_db for k in use], [[] for _ in use], [None] * 3)]}, {}, {"kick": (-20.0, 0.0)})
    got, note = clean_kit(kit, segs)
    layer = got.parts["kick"][0]
    assert layer.source_times == kit.parts["kick"][0].source_times and layer.peaks_db == kit.parts["kick"][0].peaks_db and got.level_range == kit.level_range
    power = lambda v: float(np.sum(np.asarray(v) ** 2))  # noqa: E731
    true = plain[0][:n]
    assert power(layer.samples[0] - true) < 0.1 * power(sounds[0] - true)  # ベースは 10 dB より多く減る
    assert abs(10 * np.log10(power(layer.samples[1]) / power(plain[3]))) < 0.1 and power(layer.samples[1] - plain[3]) < 0.01 * power(plain[3])  # きれいなキックは、そのまま
    assert note["kick"][round(segs[-1].time, 6)] is None and np.array_equal(layer.samples[2], sounds[-1])
    assert all(v.size == segs[k].audio.size for v, k in zip(layer.samples, use))


def test_cover_keeps_a_rare_sound_that_the_level_strata_drop():
    """代表を選ぶキット（実験 35）: 同じ大きさで、鳴り方だけが違う打が少しあるとき、音量の順の区分は「普通の音」ばかりを選ぶ。代表を選ぶ形は、違う鳴り方も 1 つ持つ。"""
    from drumeval.extract import build_kit_by_level
    from frontier.cover import choose as pick
    from frontier.cover import cover_kit

    assert sorted(pick(np.array([[0.0, 5.0, 9.0], [1.0, 5.0, 9.0], [9.0, 5.0, 0.0]]), 2)) == [0, 2]  # 1 つだけなら真ん中の列がよいが、2 つなら両端
    assert pick(np.array([[0.0, 5.0, 9.0], [1.0, 5.0, 9.0], [9.0, 5.0, 0.0]]), 1) == [0]
    times, rare = [0.2 + 0.5 * k for k in range(16)], (5, 11)
    sounds = [_tone(900, 0.25 if k in rare else 0.02, 0.45, amp=0.5 * 10 ** (0.002 * (7 * k % 16)), seed=k) for k in range(16)]
    x = np.zeros(int(8.5 * SR))
    for t, a in zip(times, sounds):
        n = int(round((t - 0.002) * SR))
        x[n : n + a.size] += a
    peaks = [float(20 * np.log10(np.max(np.abs(a)))) for a in sounds]
    segs = [Segment("hihat", t, a, p) for t, a, p in zip(times, sounds, peaks)]
    kit = build_kit_by_level(segs, SR, 2)
    kit.level_range["hihat"] = level_range_for(peaks)
    b = Built([Hit(t, "hihat", 100) for t in times], kit, segs, peaks)
    long = {times[k] for k in rare}
    got = cover_kit(b, x, SR, 2)
    assert not long & set(kit.parts["hihat"][0].source_times)
    assert len(long & set(got.parts["hihat"][0].source_times)) == 1 and got.n_samples("hihat") == 2
    assert got.level_range == kit.level_range and got.parts["hihat"][0].peaks_db == sorted(got.parts["hihat"][0].peaks_db)
    every = cover_kit(b, x, SR, 16).parts["hihat"][0]  # 候補が足りる種類は、2 音で作ったキットから始めても、候補の全部（製品の選び方と同じ並び）
    assert every.source_times == build_kit_by_level(segs, SR, 16).parts["hihat"][0].source_times and len(every.samples) == 16


def test_whole_song_mode_uses_the_stem_from_start_to_end(tmp_path):
    """`try_on_stems.py --whole`: 切り出しではなく、曲のフォルダのドラムの最初から最後までで作り、名前を分ける。書いた後も、曲のドラムの WAV は見つかる。"""
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("onnxruntime")
    from drumeval.stems import find_stem

    model = Path(__file__).resolve().parents[1] / "models" / "crnn_synth_v0.onnx"
    hits = [Hit(0.3 + 0.25 * k, ("kick", "hihat", "snare", "hihat")[k % 4], 100) for k in range(24)]
    x = render(hits, sr=SR, duration=6.8)
    x = 0.5 * x / np.max(np.abs(x))
    side = 0.2 * np.roll(x, 37)
    song = tmp_path / "a01"
    song.mkdir()
    sf.write(song / "mix_drums_take1.wav", np.stack([x + side, x - side], axis=1).astype(np.float32), SR, subtype="FLOAT")
    name, rows, sides, _ = one_song((song, model, False, False, True, False, None))
    assert name == "a01" and list(rows) == ["fw0", "fw1", "fw1t"] and {"fw1w", "fw1s", "fw1ts"} <= set(sides)
    for f in ("original_cut_whole", "original_cut_whole_stereo", *(f"rerender_midi_{t}" for t in ("fw0", "fw1", "fw1t", "fw1w", "fw1s", "fw1ts"))):
        assert abs(sf.info(str(song / f"{f}.wav")).frames - x.size) <= 1
    assert sf.info(str(song / "rerender_midi_fw1w.wav")).channels == 1 and sf.info(str(song / "rerender_midi_fw1ts.wav")).channels == 2
    assert sides["fw1ts"] < sides["fw1t"]  # 左右で違う音の元には、ステレオのキットが一番近い
    assert not list(song.glob("*_fr*.wav")) and find_stem(song).name == "mix_drums_take1.wav"
    assert rows["fw1"]["ear"] <= rows["fw0"]["ear"] + 0.02


def test_one_command_makes_the_page_and_picks_up_where_it_stopped(tmp_path):
    """`try_on_stems.py --whole --page`: 2 曲同時（Windows では spawn で起きる）に作って、ページまで書く。読めない曲があっても残りを続け、もう一度走らせると、できた曲は飛ばす。"""
    import subprocess

    sf = pytest.importorskip("soundfile")
    pytest.importorskip("onnxruntime")
    root = Path(__file__).resolve().parents[1]
    x = render([Hit(0.3 + 0.25 * k, ("kick", "hihat", "snare", "hihat")[k % 4], 100 - 3 * (k % 5)) for k in range(40)], sr=SR, duration=10.8)
    x = 0.5 * x / np.max(np.abs(x))
    for name, v in (("a01", x), ("a02", x[SR // 2 :])):
        (tmp_path / "stems" / name).mkdir(parents=True)
        sf.write(tmp_path / "stems" / name / "drum.wav", np.stack([v, 0.8 * v], axis=1), SR, subtype="FLOAT")
    (tmp_path / "stems" / "a03").mkdir()
    (tmp_path / "stems" / "a03" / "drum.wav").write_bytes(b"not a wav")
    run = lambda page: subprocess.run([sys.executable, str(root / "frontier" / "try_on_stems.py"), str(tmp_path / "stems"), "--model", str(root / "models" / "crnn_synth_v0.onnx"),  # noqa: E731
                                       "--before", str(tmp_path / "old.onnx"), "--whole", "--jobs", "2", "--page", str(tmp_path / page)], capture_output=True, text=True, encoding="utf-8")
    for end in (".onnx", ".json"):  # 「前の採譜モデル」の代わり（中身は同じ。名前だけが違う）
        (tmp_path / f"old{end}").write_bytes((root / "models" / f"crnn_synth_v0{end}").read_bytes())
    r = run("page1")
    assert r.returncode == 0, r.stderr
    assert "a03: 失敗した" in r.stdout and "できなかった曲: a03" in r.stdout and "前に作ったもの" not in r.stdout
    text = (tmp_path / "page1" / "index.html").read_text(encoding="utf-8")
    assert "a01" not in text and "fw1t" not in text and len(list((tmp_path / "page1" / "clips").glob("*_r.wav"))) >= 4
    made = {q.stem.removeprefix("rerender_midi_") for q in (tmp_path / "stems" / "a01").glob("rerender_midi_*.wav")}
    assert made == {"fw0", "fwb", "fwm", "fw1t", "fw1w", "fw1ts"}  # ページに使う形だけを作る
    second = json.loads((tmp_path / "page1_stereo" / "key.json").read_text(encoding="utf-8"))  # 元をステレオで鳴らす 2 つ目のページ
    assert {tuple(t["pair"]) for t in second["trials"]} == {("fw1t", "fw1w"), ("fw1w", "fw1ts")}
    clip, _ = sf.read(str(tmp_path / "page1_stereo" / "clips" / "001_r.wav"))
    assert clip.ndim == 2 and np.sqrt(np.mean(clip[:, 1] ** 2) / np.mean(clip[:, 0] ** 2)) == pytest.approx(0.8, abs=0.01)
    assert all(sf.info(str(q)).channels == 1 for q in (tmp_path / "page1" / "clips").glob("*_r.wav"))  # 1 つ目のページは、モノラルのまま
    key = json.loads((tmp_path / "page1" / "key.json").read_text(encoding="utf-8"))
    assert {tuple(t["pair"]) for t in key["trials"]} >= {("fw0", "fw1t"), ("fwm", "fw1t")}
    r = run("page2")
    assert r.returncode == 0 and r.stdout.count("前に作ったもの") == 2 and (tmp_path / "page2" / "index.html").exists()
    assert run("page2").returncode == 2  # もうあるページは、上書きしない


def test_one_stem_is_written_as_three_kits_the_plugin_can_read(tmp_path, monkeypatch):
    """`refit_stem.py`: いまの形（now）、直した形（refit）、付いてきた音を抑えた形（clean）。clean は、打も強さも refit と同じで、音の中身だけが違う。"""
    from frontier import refit_stem

    sf = pytest.importorskip("soundfile")
    pytest.importorskip("onnxruntime")
    rng = np.random.default_rng(0)
    x = render([Hit(0.3 + 0.25 * k, ("kick", "hihat", "snare", "hihat")[k % 4], 100 - 3 * (k % 5)) for k in range(60)], sr=SR, duration=15.6)
    t = np.arange(int(0.2 * SR)) / SR
    for k in range(12):  # 打ごとに違う高さの、ほかの楽器
        at = int((0.3 + 1.25 * k) * SR)
        x[at : at + t.size] += 0.15 * np.max(np.abs(x)) * np.sin(2 * np.pi * rng.uniform(200, 900) * t) * np.hanning(t.size)
    sf.write(tmp_path / "drum.wav", 0.5 * x / np.max(np.abs(x)), SR, subtype="FLOAT")
    model = Path(__file__).resolve().parents[1] / "models" / "crnn_synth_v0.onnx"
    monkeypatch.setattr(sys, "argv", ["refit_stem.py", str(tmp_path / "drum.wav"), str(tmp_path / "out"), "--model", str(model), "--only-levels"])
    assert refit_stem.main() == 0
    wav = lambda name, file: sf.read(str(tmp_path / "out" / name / file))[0]  # noqa: E731
    for name in ("now", "refit", "clean"):
        kit = json.loads((tmp_path / "out" / name / "kit.json").read_text(encoding="utf-8"))
        assert kit["parts"] and np.max(np.abs(wav(name, "preview_midi.wav"))) > 0.01 and np.max(np.abs(wav(name, "solo_kick.wav"))) > 0.01
    assert (tmp_path / "out" / "refit" / "hits.mid").read_bytes() == (tmp_path / "out" / "clean" / "hits.mid").read_bytes()
    assert np.sum(wav("clean", "solo_kick.wav") ** 2) < 1.001 * np.sum(wav("refit", "solo_kick.wav") ** 2)


def test_commands_in_the_readme_match_the_tools(monkeypatch, capsys):
    """研究の README のコマンド（Takahiro が、そのまま PowerShell に貼る）の引数が、いまの道具に合っているか。見るのは、引数を読む所まで。"""
    import argparse
    import re
    import runpy
    import shlex

    root = Path(__file__).resolve().parents[2]
    text = (root / "docs" / "research" / "フロンティア研究" / "README.md").read_text(encoding="utf-8")
    commands = [c for c in re.findall(r"^ *python \.\./drum-frontier/(analysis/frontier/\w+\.py) (.*)$", text, re.M) if "<" not in c[1]]  # 「<…>」で省いた書き方は、そのままでは走らない
    assert len(commands) >= 6  # 拾い方が壊れて、何も見ていない、を防ぐ
    real = argparse.ArgumentParser.parse_args

    class Parsed(Exception):
        pass

    def stop_after_parsing(self, args=None, namespace=None):
        real(self, args, namespace)
        raise Parsed

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", stop_after_parsing)
    bad = []
    for script, args in commands:
        monkeypatch.setattr(sys, "argv", [script, *shlex.split(args)])
        try:
            runpy.run_path(str(root / script), run_name="__main__")
            bad.append((script, args, "引数を読まずに終わった"))
        except Parsed:
            pass
        except SystemExit:
            bad.append((script, args, capsys.readouterr().err[-300:]))
    assert not bad, bad


def test_level_errors_count_only_matched_hits_and_ignore_a_common_offset():
    """強さの外れた打（実験 26）: 当たった打だけを比べ、種類ごとの全体のずれは数えず、同時に鳴った打で分ける。"""
    n = int(6.0 * SR)
    parts = {"kick": np.zeros(n), "hihat": np.zeros(n)}
    truth, est = [], []
    for k in range(8):
        t = 0.3 + 0.6 * k
        truth.append(Hit(t, "hihat", 100))
        db = -10.0 - k
        parts["hihat"][int(round(t * SR)) : int(round(t * SR)) + 400] = 10 ** (db / 20)
        est.append(("hihat", t + 0.01, db - 7.0 + (5.0 if k == 2 else 0.0)))  # 全体に 7 dB 小さく測る。3 打目だけ、5 dB 大きすぎる
        if k % 2 == 0:
            truth.append(Hit(t, "kick", 100))
            parts["kick"][int(round(t * SR)) : int(round(t * SR)) + 400] = 0.5
            est.append(("kick", t, -6.0))
    est.append(("hihat", 0.6, 0.0))  # 正解の無い所の打は、比べない
    e = errors(truth, parts, est, SR)
    assert set(e) == {"hihat"}  # キックは 4 打しか無く、中央値が決まらないので、出さない
    d = np.array([q for q, _ in e["hihat"]])
    assert d.size == 8 and abs(d[2] - 5.0) < 0.05 and np.max(np.abs(np.delete(d, 2))) < 0.05
    assert [g for _, g in e["hihat"]] == ["キックと同時", "ひとり"] * 4
