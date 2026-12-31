"""採譜の 2 段目（試し）: 取りこぼした打を、パートの音の立ち上がりで確かめて足す（`drumeval.second_pass`）。"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval import Hit  # noqa: E402
from drumeval.second_pass import MIN_GAP_SEC, MIN_HITS, second_pass_hits  # noqa: E402

SR = 22050


def _burst(x: np.ndarray, time: float, gain: float = 1.0, decay_sec: float = 0.03, seed: int = 0) -> None:
    """ハイハットに似せた音（減衰する雑音）を、`time` から足す。"""
    n = int(8 * decay_sec * SR)
    a = int(round(time * SR))
    rng = np.random.default_rng([seed, a])
    x[a : a + n] += gain * (rng.standard_normal(n) * np.exp(-np.arange(n) / (decay_sec * SR)))[: x.size - a]


def _part(times: list[float], seconds: float = 4.5, **kw) -> np.ndarray:
    x = 1e-4 * np.random.default_rng(1).standard_normal(int(seconds * SR))
    for t in times:
        _burst(x, t, **kw)
    return x


def test_adds_only_candidates_with_a_rise_in_the_part():
    times = [0.2 + 0.25 * i for i in range(16)]
    missed = [times[3], times[8], times[12]]
    hits = [Hit(t, "hihat_closed") for t in times if t not in missed]  # 細かい種類の名前でも、粗い種類で数える
    candidates = (
        [Hit(t + 0.007, "hihat") for t in missed]  # 取りこぼした打（採譜の時刻は、約 10 ms 刻み）
        + [Hit(times[5] + 0.125, "hihat")]  # 打の無い所（前の打の余韻だけ）
        + [Hit(times[6] + 0.03, "hihat")]  # 元の打に近すぎる
        + [Hit(times[3], "snare")]  # 頼んでいない種類
        + [Hit(t, "hihat") for t in times if t not in missed]  # 元の打そのもの（低いしきい値の候補には、元の打も入っている）
    )
    added = second_pass_hits({"hihat": (_part(times), SR)}, hits, candidates)
    assert [(round(h.time, 6), h.cls, h.velocity) for h in added] == [(round(t + 0.007, 6), "hihat", None) for t in missed]
    # スネアも頼めば、スネアのパートで確かめる（ここでは、パートが無いので足さない）
    assert second_pass_hits({"hihat": (_part(times), SR)}, hits, candidates, classes=("snare",)) == []


def test_small_or_slow_rises_are_not_added():
    times = [0.2 + 0.25 * i for i in range(16)]
    hits = [Hit(t, "hihat") for t in times]
    x = _part(times)
    quiet, masked = times[4] + 0.17, 4.3
    _burst(x, quiet, gain=10 ** (-30 / 20))  # 元の打より 30 dB 小さい音（前の打の余韻は、ここでは −49 dB まで下がっている）
    _burst(x, masked - 0.08, gain=1.0, decay_sec=0.2)  # 長い余韻の途中の、少しだけ大きい音（立ち上がりが小さい）
    _burst(x, masked, gain=0.9)
    candidates = [Hit(quiet, "hihat"), Hit(masked, "hihat")]
    parts = {"hihat": (x, SR)}
    assert second_pass_hits(parts, hits, candidates) == []
    assert [h.time for h in second_pass_hits(parts, hits, candidates, floor_db=40.0)] == [quiet]
    assert [h.time for h in second_pass_hits(parts, hits, candidates, rise_db=2.0)] == [masked]


def test_needs_enough_first_pass_hits_and_the_part():
    times = [0.2 + 0.25 * i for i in range(MIN_HITS)]
    x = _part(times)
    candidates = [Hit(times[-1], "hihat")]
    assert second_pass_hits({"hihat": (x, SR)}, [Hit(t, "hihat") for t in times[:-1]], candidates) == []  # 元の打が 3 つ
    assert second_pass_hits({"kick": (x, SR)}, [Hit(t, "hihat") for t in times], candidates) == []  # その種類のパートが無い
    assert second_pass_hits({"hihat": (x, SR)}, [], candidates) == []


def test_gap_is_kept_from_first_pass_and_added_hits():
    times = [0.2 + 0.25 * i for i in range(8)]
    x = _part(times)
    hits = [Hit(t, "hihat") for t in times]
    # 元の打から、ちょうど 50 ms（採譜の刻みで 5 コマ）の候補は、丸めの向き（0.35 − 0.3 は 0.05 より僅かに小さい）によらず、足せる
    near = [round(times[0] + MIN_GAP_SEC, 2), round(times[1] + MIN_GAP_SEC, 2)]
    for t in near:
        _burst(x, t - 0.002)
    assert (near[0] - times[0] < MIN_GAP_SEC) or (near[1] - times[1] < MIN_GAP_SEC)  # どちらかは、丸めで 0.05 を下回る
    added = second_pass_hits({"hihat": (x, SR)}, hits, [Hit(t, "hihat") for t in near])
    assert [h.time for h in added] == near
    # 足した打から 50 ms より近い候補は、足さない（1 つの立ち上がりから、2 つ足さない）
    t = times[4] + 0.12
    _burst(x, t)
    added = second_pass_hits({"hihat": (x, SR)}, hits, [Hit(t, "hihat"), Hit(t + 0.015, "hihat")])
    assert [h.time for h in added] == [t]


def test_run_eval_second_pass_recovers_missed_hihats(tmp_path):
    """`run_eval.py --second-pass hihat`: 採譜が取りこぼしたハイハット（ここでは、しきい値を上げて落とした打）を、パート分けの後で拾い直す。
    採譜の打（「推定の打」、M0-1）は変わらず、MIDI にする打だけが増える。"""
    import subprocess

    import pytest
    import soundfile as sf

    pytest.importorskip("onnxruntime")
    from drumeval import save_hits_csv
    from drumeval.synth import render

    sr, beat = 22050, 0.6
    rng = np.random.default_rng(0)
    truth = []
    for bar in range(8):
        t0 = 0.1 + bar * 4 * beat
        truth += [Hit(t0, "kick", 100), Hit(t0 + 2 * beat, "kick", 100), Hit(t0 + beat, "snare", 100), Hit(t0 + 3 * beat, "snare", 100)]
        truth += [Hit(t0 + 0.5 * k * beat, "hihat_closed", int(rng.integers(15, 128))) for k in range(8)]
    truth.sort(key=lambda h: h.time)
    dur = max(h.time for h in truth) + 1.0
    song = tmp_path / "stems" / "s01"
    song.mkdir(parents=True)
    sf.write(song / "drums.wav", (render(truth, sr=sr, duration=dur) + 1e-4 * rng.standard_normal(int(dur * sr))).astype(np.float32), sr)
    save_hits_csv(truth, song / "hits.csv")
    tools = Path(__file__).resolve().parents[1]
    base = [sys.executable, str(tools / "run_eval.py"), str(tmp_path / "stems"), "--model", str(tools / "models" / "crnn_synth_v0.onnx"), "--start", "0"]

    def run(*extra: str) -> tuple[str, dict[str, str]]:
        out = tmp_path / "r.md"
        # キック・スネアと重なるハイハットは、モデルの出力が少し低い（0.94〜0.96）。しきい値を 0.97 にして、取りこぼさせる
        r = subprocess.run([*base, "--parts", "nmfd", "--thresholds", "hihat=0.97", "--out", str(out), *extra], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
        lines = out.read_text(encoding="utf-8").splitlines()
        heads = [h.strip() for h in lines[2].split("|")[1:-1]]
        return "\n".join(lines), dict(zip(heads, [v.strip() for v in lines[4].split("|")[1:-1]]))

    def f_midi(row: dict[str, str]) -> dict[str, float]:
        return {t[:2]: float(t[2:]) for t in row["F（MIDI にした打点。合わせ直しと除外の後）"].split()}

    md0, row0 = run()
    md1, row1 = run("--second-pass", "hihat")
    n_truth = sum(1 for h in truth if h.cls.startswith("hihat"))
    n_first = int(dict((t[:2], t[2:]) for t in row0["推定の打（種類別）"].split())["hi"])
    assert n_first < n_truth - 4  # 1 段目は、取りこぼす
    assert row0["2 段目で足した打（--second-pass）"] == "" and "で足した打:" not in md0
    assert row1["推定の打（種類別）"] == row0["推定の打（種類別）"] and row1["M0-1"] == row0["M0-1"]  # 採譜の打は、そのまま
    assert row1["推定"] == row0["推定"] + "、2 段目 hihat"
    # 表の欄は「hi10（ほかの種類の打と同時 10）」の形。ここで取りこぼすのは、キック・スネアと重なる打なので、足した打の全部が「同時」
    cell = row1["2 段目で足した打（--second-pass）"]
    n_added = int(cell.removeprefix("hi").split("（")[0])
    assert n_added >= 5 and cell == f"hi{n_added}（ほかの種類の打と同時 {n_added}）"
    assert f"で足した打: {n_added}**（1 曲。そのうち、ほかの種類の採譜の打と同時 ＝ 30 ms 以内のものが {n_added}、どの打からも離れたものが 0）" in md1
    assert f_midi(row1)["hi"] > f_midi(row0)["hi"] + 0.03 and f_midi(row1)["hi"] > 0.97, (f_midi(row0), f_midi(row1))
    assert f_midi(row1)["ki"] == f_midi(row0)["ki"] and f_midi(row1)["sn"] == f_midi(row0)["sn"]  # ほかの種類の打は、動かない
    # 「2 つ鳴る打」（音だけで数える。`extract.double_sounding_hits`）: 取りこぼした打は、前の打のキットの音の中で鳴っている。足すと、無くなる
    def doubles(row: dict[str, str]) -> dict[str, tuple[int, int]]:
        return {t[:2]: (int(t[2:].split("/")[0]), int(t[2:].split("/")[1])) for t in row["2 つ鳴る打／打（MIDI だけ。スネアとハイハット）"].split()}

    assert set(doubles(row0)) == {"sn", "hi"} and doubles(row0)["hi"][1] == n_first and doubles(row1)["hi"][1] == n_first + n_added
    assert doubles(row0)["hi"][0] >= 3 and doubles(row1)["hi"][0] == 0 and doubles(row0)["sn"][0] == 0, (doubles(row0), doubles(row1))
    double_line = next(ln for ln in md0.splitlines() if ln.startswith("- MIDI だけで鳴らしたときの「2 つ鳴る打」"))
    assert f"hihat {doubles(row0)['hi'][0]}／{n_first}（" in double_line and "snare 0／" in double_line and "kick" not in double_line
    # まとめの行: MIDI にする打の数（足した後）。採譜の打の行は、足す前のまま
    midi_line = next(ln for ln in md1.splitlines() if "**MIDI にする打**" in ln)
    est_line = next(ln for ln in md1.splitlines() if ln.startswith("- 正解に対する、打をまとめた数"))
    assert f"hihat {n_first}／0／{n_truth - n_first}" in est_line
    assert f"hihat {n_first + n_added}／" in midi_line
    for bad in (["--parts", "nmfd", "--second-pass", "ride"], ["--parts", "nmfd", "--second-pass", ","], ["--parts", "nmfd", "--second-pass", ""],
                ["--second-pass", "hihat"],
                ["--parts", "nmfd-oracle", "--second-pass", "hihat"]):
        r = subprocess.run([*base, *bad], capture_output=True, text=True)
        assert r.returncode != 0 and "--second-pass" in r.stderr, r.stderr
    r = subprocess.run([sys.executable, str(tools / "run_eval.py"), str(tmp_path / "stems"), "--parts", "nmfd", "--second-pass", "hihat"],
                       capture_output=True, text=True)
    assert r.returncode != 0 and "--second-pass" in r.stderr  # モデルが無い


def test_added_with_other_class_counts_hits_at_the_time_of_another_class():
    from drumeval.second_pass import SAME_TIME_SEC, added_with_other_class

    hits = [Hit(1.0, "snare"), Hit(2.0, "kick"), Hit(3.0, "hihat_closed"), Hit(4.0, "tom_high")]
    added = [
        Hit(1.0 + SAME_TIME_SEC - 0.001, "hihat"),  # スネアと同時
        Hit(2.0 - SAME_TIME_SEC + 0.001, "hihat"),  # キックと同時（前の側）
        Hit(3.0 + 0.01, "hihat"),  # 同じ種類の打の近くは、数えない
        Hit(4.0 + SAME_TIME_SEC + 0.001, "hihat"),  # 幅の外
        Hit(5.0, "hihat"),  # どの打からも離れている
    ]
    assert added_with_other_class(added, hits) == 2
    assert added_with_other_class([], hits) == 0 and added_with_other_class(added, []) == 0
