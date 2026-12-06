"""エンジンの一致の検査（engine_parity.py）そのものを確かめる。C++ の出力の代わりに、Python の音を遅らせたものを使う。

本物の C++ との比較は CI の build と engine-parity（`engine_parity.py run`。`KitRenderTest --events` を呼ぶ）で行う。
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import engine_parity  # noqa: E402
import make_demo_kit  # noqa: E402
from drumeval.extract import SAMPLE_LEAD_SEC, load_kit  # noqa: E402
from drumeval.labels import COARSE_TO_NOTE  # noqa: E402


def test_make_and_check(tmp_path, capsys):
    import soundfile as sf

    kit_dir, work = tmp_path / "kit", tmp_path / "work"
    assert make_demo_kit.main([str(kit_dir), "--sr", "22050"]) == 0
    kit = load_kit(kit_dir)
    assert set(kit.level_range) == set(kit.parts)  # デモのキットにも、強さと音量の対応が入る
    assert engine_parity.main(["make", str(kit_dir), str(work), "--seconds", "4"]) == 0

    events = [tuple(int(v) for v in line.split(",")) for line in (work / "events.csv").read_text().splitlines() if not line.startswith("#")]
    assert events == sorted(events, key=lambda e: e[0])  # 位置の順（同じ位置の打は書いた順のまま）
    assert {note for _, note, _ in events} == {COARSE_TO_NOTE[c] for c in kit.parts}
    assert {1, 127} <= {vel for _, _, vel in events} and all(1 <= vel <= 127 for _, _, vel in events)
    assert any(a[0] == b[0] and a[1] == b[1] for a, b in zip(events, events[1:]))  # 同じ位置・同じ種類の重なりも試す

    py, sr = sf.read(work / "python.wav", dtype="float64")
    lead = int(round(SAMPLE_LEAD_SEC * sr))
    assert np.max(np.abs(py)) > 0.1

    # ミキサーの設定ごとの音（ステレオ）。C++ の出力の代わりに、同じだけ遅らせたものを置く
    names = list(engine_parity.mix_cases())
    assert names == ["a", "b", "c"]
    mixes = {name: sf.read(work / f"python_mix_{name}.wav", dtype="float64")[0] for name in names}

    def write_mix(name: str, cpp: np.ndarray) -> None:
        sf.write(work / f"cpp_mix_{name}.wav", cpp.astype(np.float32), sr, subtype="FLOAT")

    def delayed_mix(name: str) -> np.ndarray:
        return np.concatenate([np.zeros((lead, 2)), mixes[name]])

    for name in names:
        assert mixes[name].shape == (py.size, 2)
        write_mix(name, delayed_mix(name))

    def check(cpp: np.ndarray) -> int:
        sf.write(work / "cpp.wav", cpp.astype(np.float32), sr, subtype="FLOAT")
        code = engine_parity.main(["check", str(kit_dir), str(work)])
        capsys.readouterr()
        return code

    delayed = np.concatenate([np.zeros(lead), py])  # エンジンは音を頭から鳴らすので、立ち上がりは lead だけ後に来る
    assert check(delayed) == 0
    assert check(delayed + 1e-6 * np.random.default_rng(0).standard_normal(delayed.size)) == 0  # float の丸めの程度の差は通す
    assert check(py) == 1  # 遅れが無い（立ち上がりの位置が違う）
    assert check(np.concatenate([np.zeros(lead + 1), py])) == 1  # 1 サンプルのずれ
    assert check(delayed * 1.01) == 1  # 音量が 0.1 dB 違う
    assert check(np.zeros_like(delayed)) == 1  # 無音

    # ミキサーの側の違いも落とす
    for name in names:
        good = delayed_mix(name)
        bads = [good * 1.01, good[1:], np.zeros_like(good), good[:, :1]]  # 音量、1 サンプルのずれ、無音、モノラル
        if name != "b":  # b は全部の種類が中央で、左右が同じ音
            bads.append(good[:, ::-1])  # 左右が逆
        for bad in bads:
            write_mix(name, bad)
            assert check(delayed) == 1
        (work / f"cpp_mix_{name}.wav").unlink()  # C++ の出力が無い
        assert check(delayed) == 1
        write_mix(name, good)
    assert check(delayed) == 0


def test_mix_cases_exercise_the_mixer(tmp_path):
    """検査に使う設定が、ミキサーの機能を実際に通っていること（既定の設定と同じ音になっていないこと）。"""
    import soundfile as sf

    kit_dir, work = tmp_path / "kit", tmp_path / "work"
    assert make_demo_kit.main([str(kit_dir), "--sr", "22050"]) == 0
    assert engine_parity.main(["make", str(kit_dir), str(work), "--seconds", "4"]) == 0
    py, _ = sf.read(work / "python.wav", dtype="float64")
    out = {name: sf.read(work / f"python_mix_{name}.wav", dtype="float64")[0] for name in ("a", "b", "c")}
    for name, stereo in out.items():
        assert np.max(np.abs(stereo[:, 0] - py)) > 0.05 and np.max(np.abs(stereo[:, 1] - py)) > 0.05, name
        assert np.max(np.abs(stereo), axis=0).min() > 0.05, name  # どちらのチャンネルにも音がある
    assert np.max(np.abs(out["a"][:, 0] - out["a"][:, 1])) > 0.05  # a と c は定位を振っている
    assert np.array_equal(out["b"][:, 0], out["b"][:, 1])  # b は中央のまま
    assert np.max(np.abs(out["c"][:, 0] - out["c"][:, 1])) > 0.05

    cases = engine_parity.mix_cases()
    mix_a, mix_b, mix_c = cases["a"][0], cases["b"][0], cases["c"][0]
    from dataclasses import fields

    from drumeval import mixer

    # a は、全部の項目を、どこかの種類で既定値から変えている（ミュートとソロは c）
    changed = {f.name for cls, s in mix_a.items() for f in fields(s) if getattr(s, f.name) != getattr(mixer.defaults_for(cls), f.name)}
    assert changed == {f.name for f in fields(mixer.StripSettings)} - {"mute", "solo"}
    assert any(s.mute for s in mix_c.values()) and any(s.solo for s in mix_c.values())
    assert mixer.audible_classes(mix_c) == {"kick", "hihat"}
    # b は、既定値と違う項目だけを書く（C++ が、書いていない項目を自分の既定値で埋める）。EQ の周波数は書かない
    assert cases["b"][1] is True and cases["a"][1] is False
    written = json.loads((work / "mix_b.json").read_text(encoding="utf-8"))
    for cls, s in mix_b.items():
        assert s.eq_on and s.comp_on
        assert set(written[cls]) == {"eq_on", "low_gain_db", "mid_gain_db", "high_gain_db", "comp_on", "threshold_db"}
