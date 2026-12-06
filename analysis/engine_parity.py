#!/usr/bin/env python3
"""プラグインのエンジン（C++ の `SampleEngine` と `Mixer`）が、Python の参照実装と同じ音を出すかを確かめる。

キット（`kit.json`）と MIDI（打点の時刻・種類・強さ）から鳴る音が、解析（Python）と音源（C++）で同じであることが、
「解析の結果を聞いて確かめたとおりにプラグインで鳴る」ことの保証になる。CI（`.github/workflows/build.yml`）で毎回確かめる。

比べるもの:

- 鳴らし方（`drumeval.extract.render_midi`）: ミキサーが既定の設定のときのメインの出力。`python.wav` と `cpp.wav`（モノラル）。
- 種類ごとのチャンネル（`drumeval.mixer.render_mix`。音量・定位・EQ・コンプ・ミュート・ソロ）: `MIX_CASES` の設定ごとに、
  `mix_<名前>.json`、`python_mix_<名前>.wav`、`cpp_mix_<名前>.wav`（ステレオ）。

使い方::

    python engine_parity.py run   キットのフォルダ 作業フォルダ --tool KitRenderTest の場所     # 下の 3 つを続けて行う

    python engine_parity.py make  キットのフォルダ 作業フォルダ      # 打点のリスト（events.csv）、設定（mix_*.json）、Python で鳴らした音を書く
    KitRenderTest キットのフォルダ/kit.json 作業フォルダ/cpp.wav --events 作業フォルダ/events.csv
    KitRenderTest キットのフォルダ/kit.json 作業フォルダ/cpp_mix_a.wav --events 作業フォルダ/events.csv --mix 作業フォルダ/mix_a.json    # b、c も同じ
    python engine_parity.py check キットのフォルダ 作業フォルダ      # C++ の音と Python の音を比べる（違えば終了コード 1）

- 打点のリストは、キットにある種類を使った乱数のパターン（強さ 1〜127、同時の打、16 分の連打、同じ位置の重なり）。
- C++ のエンジンは音を頭から鳴らす（立ち上がりは `lead_sec` 後）。プラグインはこの長さを遅れとしてホストに伝え、ホストが補正する。
  ここでは C++ の出力を同じ長さだけ前にずらして比べる。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drumeval import Hit  # noqa: E402
from drumeval.extract import SAMPLE_LEAD_SEC, Kit, load_kit, render_midi  # noqa: E402
from drumeval.labels import COARSE_TO_NOTE  # noqa: E402
from drumeval.mixer import Mix, default_mix, load_mix, render_mix, save_mix  # noqa: E402

TOLERANCE = 1e-4  # 1 サンプルごとの差の上限（振幅）。C++ は 32 bit float で足し合わせるので、丸めの分だけ違う


def make_events(kit: Kit, seconds: float = 8.0, seed: int = 0) -> list[tuple[int, int, int]]:
    """(サンプル位置, ノート番号, 強さ) の並び。プラグインに来るノートオンと同じ形。"""
    rng = np.random.default_rng(seed)
    sr = kit.sr
    step = int(round(0.125 * sr))  # 120 BPM の 16 分
    n_steps = int(seconds * sr) // step
    events: list[tuple[int, int, int]] = []
    for cls in kit.parts:
        note = COARSE_TO_NOTE[cls]
        p = {"kick": 0.3, "snare": 0.2, "hihat": 0.7, "tom": 0.15, "cymbal": 0.06}.get(cls, 0.2)
        for k in range(n_steps):
            if rng.random() < p:
                jitter = int(rng.integers(-40, 41))  # 格子から少し外す（サンプル単位の位置を試す）
                events.append((max(k * step + jitter, 0), note, int(rng.integers(1, 128))))
        events.append((0, note, 127))  # 先頭の打（頭の切れ方）と、強さの両端
        events.append((3 * step, note, 1))
        events.append((5 * step, note, 127))
        events.append((5 * step, note, 64))  # 同じ位置に同じ種類の打が重なる
        events.append((5 * step + 30, note, 90))  # フェードの途中で次の打が来る
    events.sort(key=lambda e: e[0])  # 同じ位置の打は、上で足した順のまま（C++ も同じ順に処理する）
    return events


def mix_cases() -> dict[str, tuple[Mix, bool]]:
    """ミキサーの検査に使う設定。名前 → (設定, 既定値と違う項目だけを書くか)。

    - a: ふつうの設定（EQ の全部の帯、コンプ、音量、定位）。全部の項目をファイルに書く。
    - b: 既定値と違う項目だけを書く（書いていない項目は、C++ が自分の既定値で埋める。既定値が Python と同じかの検査）。
    - c: ソロとミュート、端までの定位、極端な値（周波数は、サンプリング周波数の半分の手前で止まる）。
    """
    a = default_mix()
    a["kick"] = replace(a["kick"], gain_db=-1.5, eq_on=True, low_cut_hz=30.0, low_gain_db=4.0, low_freq=70.0, mid_gain_db=-5.0, mid_freq=350.0,
                        mid_q=1.4, high_gain_db=3.0, high_freq=4500.0, comp_on=True, threshold_db=-14.0, ratio=4.0, attack_ms=12.0,
                        release_ms=90.0, makeup_db=3.0)
    a["snare"] = replace(a["snare"], gain_db=1.0, pan=-0.25, eq_on=True, low_cut_hz=110.0, low_gain_db=-2.0, low_freq=220.0, mid_gain_db=3.5,
                         mid_freq=2500.0, mid_q=0.8, high_gain_db=4.0, high_freq=7000.0, comp_on=True, threshold_db=-20.0, ratio=6.0,
                         attack_ms=3.0, release_ms=150.0, makeup_db=4.0)
    a["hihat"] = replace(a["hihat"], gain_db=-4.0, pan=0.55, eq_on=True, low_cut_hz=400.0)  # ローカットだけ（ほかの帯は 0 dB）
    a["tom"] = replace(a["tom"], pan=-0.7, comp_on=True, threshold_db=-24.0, ratio=2.5, attack_ms=25.0, release_ms=300.0, makeup_db=2.0)
    a["cymbal"] = replace(a["cymbal"], gain_db=-6.0, pan=0.9, eq_on=True, high_gain_db=-3.0, high_freq=9000.0)  # ローカットは通さない

    b = default_mix()
    for cls, (low, mid, high, threshold) in {"kick": (6.0, -4.0, 3.0, -12.0), "snare": (-3.0, 2.0, 5.0, -16.0), "hihat": (-6.0, 1.5, 2.0, -22.0),
                                             "tom": (4.0, -3.0, 2.5, -15.0), "cymbal": (-4.0, -1.0, 3.0, -25.0)}.items():
        b[cls] = replace(b[cls], eq_on=True, low_gain_db=low, mid_gain_db=mid, high_gain_db=high, comp_on=True, threshold_db=threshold)

    c = default_mix()
    c["kick"] = replace(c["kick"], solo=True, pan=-1.0, comp_on=True, threshold_db=-30.0, ratio=20.0, attack_ms=0.1, release_ms=10.0, makeup_db=12.0)
    c["snare"] = replace(c["snare"], solo=True, mute=True)  # ミュートはソロより強い
    c["hihat"] = replace(c["hihat"], solo=True, pan=1.0, eq_on=True, low_cut_hz=500.0, low_gain_db=15.0, mid_gain_db=-15.0, mid_freq=6000.0,
                         mid_q=8.0, high_gain_db=15.0, high_freq=16000.0)
    c["tom"] = replace(c["tom"], gain_db=12.0)  # ソロでないので鳴らない
    return {"a": (a, False), "b": (b, True), "c": (c, False)}


def hits_for(kit: Kit, events: list[tuple[int, int, int]]) -> list[Hit]:
    note_to_cls = {n: c for c, n in COARSE_TO_NOTE.items()}
    return [Hit(pos / kit.sr, note_to_cls[note], vel) for pos, note, vel in events]


def reference(kit: Kit, events: list[tuple[int, int, int]], seconds: float) -> np.ndarray:
    return render_midi(hits_for(kit, events), kit, duration=seconds)


def cmd_make(kit_dir: Path, work: Path, seconds: float, seed: int) -> int:
    import soundfile as sf

    kit = load_kit(kit_dir)
    events = make_events(kit, seconds, seed)
    work.mkdir(parents=True, exist_ok=True)
    with open(work / "events.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("# sample,note,velocity\n")
        for pos, note, vel in events:
            f.write(f"{pos},{note},{vel}\n")
    longest = max(s.size for c in kit.parts for s, _, _ in kit.all_samples(c)) / kit.sr
    total = events[-1][0] / kit.sr + longest + 0.5
    y = reference(kit, events, total)
    sf.write(work / "python.wav", y.astype(np.float32), kit.sr, subtype="FLOAT")
    print(f"書き出した: {work / 'events.csv'}（打 {len(events)}）、{work / 'python.wav'}（{total:.2f} 秒、ピーク {np.max(np.abs(y)):.3f}）")
    cases = mix_cases()
    for name, (mix, sparse) in cases.items():
        save_mix(work / f"mix_{name}.json", mix, sparse=sparse)
        # ファイルに書いた設定を読み直して鳴らす（C++ が読むのと同じもの）
        stereo = render_mix(hits_for(kit, events), kit, load_mix(work / f"mix_{name}.json"), duration=total)
        sf.write(work / f"python_mix_{name}.wav", stereo.astype(np.float32), kit.sr, subtype="FLOAT")
        print(f"書き出した: {work / f'mix_{name}.json'}、{work / f'python_mix_{name}.wav'}（ピーク 左 {np.max(np.abs(stereo[:, 0])):.3f}、"
              f"右 {np.max(np.abs(stereo[:, 1])):.3f}）")
    (work / "parity.json").write_text(json.dumps({"seconds": total, "events": len(events), "sr": kit.sr, "mix_cases": list(cases)}), encoding="utf-8")
    return 0


def compare(py: np.ndarray, cpp: np.ndarray, lead: int) -> dict:
    """C++ の出力を lead サンプルだけ前にずらして比べる。モノラル（1 次元）でも、(サンプル数, チャンネル数) でもよい。"""
    cpp = cpp[lead:]
    n = min(len(py), len(cpp))
    diff = np.abs(py[:n] - cpp[:n])
    tail = max(float(np.max(np.abs(py[n:]))) if len(py) > n else 0.0, float(np.max(np.abs(cpp[n:]))) if len(cpp) > n else 0.0)
    per_sample = diff.reshape(n, -1).max(axis=1) if n else diff
    worst = int(np.argmax(per_sample)) if n else 0
    # ピークは、チャンネルごとの最大のうち小さい方（どのチャンネルにも音があることを確かめるため）
    peaks = np.max(np.abs(py.reshape(len(py), -1)), axis=0) if len(py) else np.zeros(1)
    return {"n": n, "max_diff": float(diff.max()) if n else 0.0, "worst_sample": worst, "rms_diff": float(np.sqrt(np.mean(diff**2))) if n else 0.0,
            "peak": float(peaks.min()), "tail": tail}


def check_pair(label: str, py_wav: Path, cpp_wav: Path, lead_sec: float, stereo: bool) -> bool:
    import soundfile as sf

    if not cpp_wav.exists():
        print(f"{label}: C++ の出力が無い: {cpp_wav}")
        return False
    py, sr = sf.read(py_wav, dtype="float64", always_2d=True)
    cpp, sr2 = sf.read(cpp_wav, dtype="float64", always_2d=True)
    if sr != sr2:
        print(f"{label}: サンプリング周波数が違う: Python {sr}、C++ {sr2}")
        return False
    if stereo and (py.shape[1] != 2 or cpp.shape[1] != 2):
        print(f"{label}: ステレオでない: Python {py.shape[1]} チャンネル、C++ {cpp.shape[1]} チャンネル")
        return False
    lead = int(round(lead_sec * sr))
    r = compare(py, cpp, lead) if stereo else compare(py[:, 0], cpp[:, 0], lead)
    ok = r["max_diff"] <= TOLERANCE and r["tail"] <= TOLERANCE and r["peak"] > 0.01
    print(f"{label}: 比べた長さ {r['n'] / sr:.2f} 秒、ピーク {r['peak']:.3f}、差の最大 {r['max_diff']:.2e}（{r['worst_sample'] / sr:.4f} 秒の位置）、"
          f"差の RMS {r['rms_diff']:.2e}、はみ出した部分の最大 {r['tail']:.2e} → " + ("一致" if ok else f"不一致（上限 {TOLERANCE:g}）"))
    return ok


def cmd_check(kit_dir: Path, work: Path, cpp_wav: Path | None) -> int:
    meta = json.loads((kit_dir / "kit.json").read_text(encoding="utf-8"))
    lead_sec = float(meta.get("lead_sec", SAMPLE_LEAD_SEC))
    ok = check_pair("鳴らし方", work / "python.wav", cpp_wav or work / "cpp.wav", lead_sec, stereo=False)
    for name in json.loads((work / "parity.json").read_text(encoding="utf-8")).get("mix_cases", []):
        ok = check_pair(f"ミキサー {name}", work / f"python_mix_{name}.wav", work / f"cpp_mix_{name}.wav", lead_sec, stereo=True) and ok
    print("一致" if ok else "不一致")
    return 0 if ok else 1


def cmd_run(kit_dir: Path, work: Path, tool: Path, seconds: float, seed: int) -> int:
    """make → KitRenderTest（鳴らし方と、ミキサーの設定ごと）→ check。"""
    import subprocess

    tool = tool.resolve()
    if not tool.is_file() and tool.with_suffix(".exe").is_file():  # Windows で .exe を省いたとき
        tool = tool.with_suffix(".exe")
    if not tool.is_file():
        print(f"KitRenderTest が無い: {tool}")
        return 1
    code = cmd_make(kit_dir, work, seconds, seed)
    if code != 0:
        return code
    renders = [(work / "cpp.wav", None)] + [(work / f"cpp_mix_{name}.wav", work / f"mix_{name}.json") for name in mix_cases()]
    for out, mix in renders:
        out.unlink(missing_ok=True)
        cmd = [str(tool), str(kit_dir / "kit.json"), str(out), "--events", str(work / "events.csv")] + (["--mix", str(mix)] if mix else [])
        r = subprocess.run(cmd, stdout=subprocess.DEVNULL)
        if r.returncode != 0:
            print(f"KitRenderTest が失敗した（終了コード {r.returncode}）: {' '.join(cmd)}")
            return 1
    return cmd_check(kit_dir, work, None)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("make", "check", "run"))
    ap.add_argument("kit_dir", help="kit.json のあるフォルダ")
    ap.add_argument("work_dir", help="events.csv、mix_*.json、python*.wav、cpp*.wav を置くフォルダ")
    ap.add_argument("--seconds", type=float, default=8.0, help="打点を置く長さ（make、run）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpp", default=None, help="鳴らし方の C++ の出力（check。省略すると 作業フォルダ/cpp.wav）")
    ap.add_argument("--tool", default=None, help="KitRenderTest の場所（run）")
    args = ap.parse_args(argv)
    if args.command == "make":
        return cmd_make(Path(args.kit_dir), Path(args.work_dir), args.seconds, args.seed)
    if args.command == "run":
        if not args.tool:
            ap.error("run には --tool（KitRenderTest の場所）が要る")
        return cmd_run(Path(args.kit_dir), Path(args.work_dir), Path(args.tool), args.seconds, args.seed)
    return cmd_check(Path(args.kit_dir), Path(args.work_dir), Path(args.cpp) if args.cpp else None)


if __name__ == "__main__":
    raise SystemExit(main())
