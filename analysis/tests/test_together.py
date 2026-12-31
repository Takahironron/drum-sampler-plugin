"""キットを、一緒に鳴る打ごとに分ける試し（`drumeval.styles.together_groups`、`run_eval.py --kit-together`）のテスト。"""

import re
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import Hit  # noqa: E402
from drumeval.extract import (  # noqa: E402
    build_kit_by_level, cut_segments_from_parts, level_range_for, velocity_for_level,
)
from drumeval.metrics import hits_at_same_position  # noqa: E402
from drumeval.styles import (  # noqa: E402
    TOGETHER_NAMES, TOGETHER_ORDER, TOGETHER_SEC, StyleKit, build_style_kit, picked_samples, render_midi_styled, together_groups,
)

SR = 44100


def test_groups_follow_the_order_and_the_width():
    """打ごとに、30 ms 以内の、ほかの種類の 1 つ。いくつもあれば、決めた順で先のもの。渡した順で返す。"""
    hits = [
        Hit(1.0, "hihat_closed", 80), Hit(1.0, "kick", 100),  # ハイハットとキック
        Hit(2.0, "hihat_open", 80), Hit(2.01, "snare", 100), Hit(1.99, "kick", 100),  # 3 つが同じ位置: ハイハットは、スネアが先。スネアは、キックが先
        Hit(3.0, "hihat_closed", 80),  # ひとり
        Hit(4.0, "ride", 80), Hit(4.0 + TOGETHER_SEC, "hihat_pedal", 60),  # ちょうど 30 ms は、一緒
        Hit(5.0, "crash", 100), Hit(5.0 + TOGETHER_SEC + 0.001, "kick", 100),  # 31 ms は、一緒でない
        Hit(6.0, "tom_low", 100), Hit(6.0, "kick", 100),  # タムは、キックと。キックは、タムを数えない ＝ ひとり
        Hit(7.0, "snare", 90), Hit(7.005, "snare", 90),  # 同じ種類の打は、一緒に鳴る打にしない
    ]
    want = ["kick", "hihat", "snare", "kick", "snare", "alone", "hihat", "cymbal", "alone", "alone", "kick", "alone", "alone", "alone"]
    assert together_groups(hits) == want
    order = np.random.default_rng(0).permutation(len(hits))
    assert together_groups([hits[i] for i in order]) == [want[i] for i in order]
    assert together_groups([]) == []
    assert set(TOGETHER_NAMES) >= {"alone", *TOGETHER_ORDER} and all(c not in v for c, v in TOGETHER_ORDER.items())
    # 「一緒」の幅は、`hits_at_same_position`（キックと同じ位置のタム）と、同じ数え方
    rng = np.random.default_rng(1)
    many = [Hit(float(t), "tom", 80) for t in rng.uniform(0, 20, 60)] + [Hit(float(t), "kick", 80) for t in rng.uniform(0, 20, 60)]
    n = sum(1 for h, g in zip(many, together_groups(many)) if h.cls == "tom" and g == "kick")
    assert (n, 60) == hits_at_same_position(many, "tom", "kick") and 0 < n < 60


def _burst(n: int, seed: int, gain: float) -> np.ndarray:
    return gain * np.random.default_rng(seed).standard_normal(n) * np.exp(-np.arange(n) / (0.02 * SR))


def test_hits_play_sounds_of_hits_with_the_same_company():
    """パート分けが、同時の打の音の半分を、もう片方のパートに入れる形（マスクで分け合う形）を作る: ハイハットの音の半分は、同時のスネアの
    パートにある。組を分けたキットでは、ひとりのハイハットに、ひとりの打の音が、同時の打に、同時の打の音が当たって、足すと元に戻る。
    強さだけで選ぶ、分けないキットでは、半分の大きさの音が、ひとりの打にも当たる（強い打の半分と、弱い打の全部が、同じ大きさのため）。"""
    beat, n_len = 0.25, int(0.2 * SR)
    rng = np.random.default_rng(5)
    hat, snare = np.zeros(int(17.0 * SR)), np.zeros(int(17.0 * SR))
    hits = []
    for k in range(64):
        t = 0.1 + k * beat
        a = int(round(t * SR))
        loud = float(rng.uniform(0.35, 0.5))
        with_snare = k % 4 == 2
        s = _burst(n_len, 100 + k, loud if with_snare else loud * 0.5)  # ひとりの打は、半分の大きさ ＝ 同時の打の、ハイハットのパートに残る分と同じ
        hits.append(Hit(t, "hihat", 80))
        if with_snare:
            hits.append(Hit(t, "snare", 100))
            body = 0.6 * np.sin(2 * np.pi * 190 * np.arange(n_len) / SR) * np.exp(-np.arange(n_len) / (0.05 * SR))
            hat[a : a + n_len] += 0.5 * s
            snare[a : a + n_len] += 0.5 * s + body
        else:
            hat[a : a + n_len] += s
    hits.sort(key=lambda h: (h.time, h.cls))
    parts = {"hihat": (hat, SR), "snare": (snare, SR)}
    segs = cut_segments_from_parts(parts, hits)
    kit = build_kit_by_level(segs, SR, n_per_class=24)
    peak = {(s.cls, s.time): s.peak_db for s in segs}
    for c in ("hihat", "snare"):
        kit.level_range[c] = level_range_for(np.array([v for (cc, _), v in peak.items() if cc == c]))
    hits = [Hit(h.time, h.cls, velocity_for_level(peak[(h.cls, h.time)], kit.level_range[h.cls])) for h in hits]
    groups = together_groups(hits)
    assert groups.count("snare") == 16 and groups.count("hihat") == 16 and groups.count("alone") == 48
    tkit = build_style_kit(segs, SR, kit, {(h.cls, h.time): g for h, g in zip(hits, groups)})
    assert set(tkit.n_samples("hihat")) == {"alone", "snare"} and tkit.n_samples("snare") == {}  # スネアは、組が 1 つ ＝ 分けない
    # 音 → その音の元の打の組（切り出した区間の、頭の時刻で引く）
    group_of = {(h.cls, h.time): g for h, g in zip(hits, groups)}
    cut_at = {id(s.audio): (s.cls, s.time) for s in segs}
    hats = [i for i, h in enumerate(hits) if h.cls == "hihat"]

    def wrong(styles: list, k: StyleKit) -> int:
        picks = picked_samples(hits, styles, k)
        return sum(1 for i in hats if group_of[cut_at[id(picks[i][0])]] != groups[i])

    assert wrong(groups, tkit) == 0 and wrong([None] * len(hits), StyleKit(kit)) >= 8
    # 分離の確からしさ: 同時のハイハット（スネアの組）だけが低い曲では、その打を、組の候補にも使わない（種類の全体の下限で外す）。
    # その組の打は、分けないキットの音で鳴る。組ごとの下限（奏法で分けるときの形）だと、低い打どうしの中央値で、半分が残る
    for s in segs:
        s.confidence = 0.4 if group_of[(s.cls, s.time)] == "snare" else 0.95
    key = dict(group_of)
    strict = build_style_kit(segs, SR, kit, key, confident_in_class=True)
    loose = build_style_kit(segs, SR, kit, key)
    assert set(strict.n_samples("hihat")) == {"alone"} and set(loose.n_samples("hihat")) == {"alone", "snare"}
    picks = picked_samples(hits, groups, strict)
    base_ids = {id(smp) for smp, _, _ in kit.all_samples("hihat")}
    assert all((id(picks[i][0]) in base_ids) == (groups[i] == "snare") or groups[i] == "alone" for i in hats)
    # 打の数も、時刻も、強さも変わらない。鳴らした音だけが変わる
    seconds = hat.size / SR
    y0, y1 = render_midi_styled(hits, [None] * len(hits), StyleKit(kit), duration=seconds), render_midi_styled(hits, groups, tkit, duration=seconds)
    assert y0.shape == y1.shape and not np.array_equal(y0, y1)


def test_run_eval_kit_together(tmp_path):
    """`run_eval.py --kit-together`: 打（時刻・種類・強さ）と、分けないキットは、そのまま。欄・まとめの行・JSON に、組ごとの打の数が出る。"""
    import json

    import soundfile as sf

    from drumeval import save_hits_csv
    from drumeval.synth import render

    sr, beat = 44100, 0.5
    truth = []
    for bar in range(8):
        t0 = 0.1 + bar * 4 * beat
        truth += [Hit(t0, "kick", 100), Hit(t0 + 2 * beat, "kick", 90), Hit(t0 + beat, "snare", 100), Hit(t0 + 3 * beat, "snare", 90)]
        truth += [Hit(t0 + 0.5 * k * beat, "hihat_closed", 100 if k % 2 == 0 else 70) for k in range(8)]
    truth.sort(key=lambda h: h.time)
    song = tmp_path / "stems" / "s01"
    song.mkdir(parents=True)
    sf.write(song / "drums.wav", render(truth, sr=sr, duration=truth[-1].time + 1.0).astype(np.float32), sr)
    save_hits_csv(truth, song / "hits.csv")
    tools = Path(__file__).resolve().parents[1]
    base = [sys.executable, str(tools / "run_eval.py"), str(tmp_path / "stems"), "--start", "0"]

    def run(name: str, *extra: str) -> tuple[str, dict[str, str], dict]:
        out, js = tmp_path / f"{name}.md", tmp_path / f"{name}.json"
        r = subprocess.run([*base, "--parts", "nmfd-oracle", "--out", str(out), "--json", str(js), *extra], capture_output=True, encoding="utf-8")
        assert r.returncode == 0, r.stderr
        lines = out.read_text(encoding="utf-8").splitlines()
        heads = [h.strip() for h in lines[2].split("|")[1:-1]]
        return "\n".join(lines), dict(zip(heads, [v.strip() for v in lines[4].split("|")[1:-1]])), json.loads(js.read_text(encoding="utf-8"))

    md0, row0, js0 = run("a")
    md1, row1, js1 = run("b", "--kit-together")
    cell = "一緒に鳴る打ごとに分けたキット（--kit-together。打の数と、かっこの中は音の数）"
    assert row0[cell] == "" and "一緒に鳴る打ごとに分ける試し" not in md0 and js0["pooled_kit_together"] == {}
    got = js1["pooled_kit_together"]
    # キックとスネアの打には、どれも、ハイハットが重なる ＝ 組が 1 つ（分けない）。ハイハットは、ひとり 32、スネアと 16、キックと 16
    assert got["hihat"]["hits"] == {"alone": 32, "kick": 16, "snare": 16} and got["kick"]["hits"] == {"hihat": 16} and got["snare"]["hits"] == {"hihat": 16}, got
    assert re.search(r"hi ひとり32\(\d+\)・キックと16\(\d+\)・スネアと16\(\d+\)", row1[cell]) and "、分けない)" in row1[cell], row1[cell]
    assert "hihat ひとり 32／キックと 16／スネアと 16（音 " in md1
    for head in ("推定", "推定の打（種類別）", "音の数（MIDI 用のキット）", "F（MIDI にした打点。合わせ直しと除外の後）", "STFT（C: チョーク全部）",
                 "STFT（MIDI だけ、代表 48 音）", "強さの外れた打"):
        if head in row0:
            assert row1[head] == row0[head], head
    assert row1["STFT（MIDI だけで鳴らす）"] != row0["STFT（MIDI だけで鳴らす）"]
    for bad in (["--kit-together"], ["--parts", "nmfd-oracle", "--kit-together", "--kit-styles", "hihat"],
                ["--parts", "nmfd-oracle", "--kit-together", "--match-timbre", "2"]):
        r = subprocess.run([*base, *bad], capture_output=True, encoding="utf-8")
        assert r.returncode != 0 and "--kit-together" in r.stderr, r.stderr
