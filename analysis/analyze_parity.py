#!/usr/bin/env python3
"""プラグイン側の解析（C++: パート分け）が、Python の参照実装（`drumeval.nmfd.separate`）と同じ結果を出すかを確かめる。

解析（パート分け、切り出し、キット）は Python で作り、区分 A の聞き比べと回帰テストで確かめてきた。プラグインで同じ結果を
出せなければ、確かめた音は製品に移らない。CI（`.github/workflows/analyze-parity.yml`）で毎回確かめる。
変えるときは Python と C++ の両方を変える。

使い方::

    python analyze_parity.py make  作業フォルダ        # 検査用のステム（合成音）と打点、Python の結果を書く
    AnalyzeTest 作業フォルダ/<名前>.wav 作業フォルダ/<名前>_hits.csv 作業フォルダ/cpp_<名前>     # ステムごとに
    python analyze_parity.py check 作業フォルダ        # 比べる（違えば終了コード 1）
    python analyze_parity.py run   作業フォルダ --tool <AnalyzeTest の実行ファイル>     # 上の 3 つを続けて行う

- 検査用のステムは合成音の 3 本: 44.1 kHz（タムのパートあり）、48 kHz（タムの打が 4 つ未満 = タムのパート無し）、22.05 kHz（窓 1024）。
  打点は、正解に時刻の揺れ・取りこぼし・誤検出を足したもの（採譜の結果に似せる）。32 bit float の WAV と CSV なので、
  Python と C++ は同じ値を読む。
- `--stems-dir data/egmd_stems`（`drums.wav` と `hits.mid` のあるフォルダの集まり）を付けると、本物の録音でも比べる
  （`--max-stems` 本、頭から `--stem-seconds` 秒）。
- 比べるもの: パート別の波形（残差を含む）、分離の確からしさの材料（`kept`／`claimed`）。倍精度どうしで、差は丸めの分だけのはず。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drumeval import Hit  # noqa: E402
from drumeval.labels import COARSE_CLASSES, load_hits, load_hits_csv, to_coarse  # noqa: E402
from drumeval.nmfd import config_for, parts_for_hits, separate  # noqa: E402
from drumeval.synth import random_pattern, render  # noqa: E402
from stft_distance import load_mono  # noqa: E402

WAVE_TOLERANCE = 1e-9  # 波形の差の上限（振幅 1 に対して）。丸めの順の違いは 1e-12 程度
STATS_TOLERANCE = 1e-8  # kept／claimed の差の上限（その曲の最大値に対する比）
SYNTH_STEMS = (("toms_44100", 20.0), ("fewtoms_48000", 12.0), ("small_22050", 9.0))  # (名前_サンプリング周波数, 秒)


def make_stem(name: str, seconds: float, seed: int) -> tuple[np.ndarray, int, list[Hit]]:
    """合成のドラムのステムと、採譜の結果に似せた打点。"""
    kind, sr_text = name.split("_")
    sr = int(sr_text)
    rng = np.random.default_rng(seed)
    truth: list[Hit] = []
    t = 0.0
    while t < seconds - 1.0:  # テンポの違う区間をつなぐ
        seg = random_pattern(rng, min(6.0, seconds - t))
        truth += [Hit(h.time + t, h.cls, h.velocity) for h in seg]
        t += 6.5
    if kind == "fewtoms":  # タムの打を 2 つだけ残す（4 つ未満ならタムのパートを作らない）
        toms = [h for h in truth if to_coarse(h.cls) == "tom"]
        truth = [h for h in truth if to_coarse(h.cls) != "tom"] + toms[:2]
    elif sum(1 for h in truth if to_coarse(h.cls) == "tom") < 6:  # タムのパートができるだけの打を足す
        truth += [Hit(float(rng.uniform(0.5, seconds - 1.0)), "tom_mid", int(rng.integers(60, 128))) for _ in range(6)]
    truth.sort(key=lambda h: h.time)
    x = render(truth, sr=sr, duration=seconds, variation=0.6, seed=seed + 1)
    x = x + 1e-4 * rng.standard_normal(x.size)  # 録音と同じく、薄い雑音を足す
    x = 0.5 * x / (np.max(np.abs(x)) + 1e-9)
    x = x[: x.size - (seed % 89)]  # 長さを 1 本ずつ変える（STFT の端の扱いを通す）
    # 採譜の結果に似せる: 時刻の揺れ（±6 ms）、取りこぼし（5%）、誤検出（3%）
    hits = [Hit(float(h.time + rng.uniform(-0.006, 0.006)), to_coarse(h.cls), None) for h in truth if rng.random() >= 0.05]
    for _ in range(max(len(truth) * 3 // 100, 1)):
        hits.append(Hit(float(rng.uniform(0.0, seconds - 0.2)), str(rng.choice(["kick", "snare", "hihat", "cymbal"])), None))
    hits = [h for h in hits if 0.0 <= h.time < x.size / sr]
    hits.sort(key=lambda h: h.time)
    return x, sr, hits


def write_inputs(work: Path, name: str, x: np.ndarray, sr: int, hits: list[Hit]) -> None:
    import soundfile as sf

    sf.write(work / f"{name}.wav", x.astype(np.float32), sr, subtype="FLOAT")
    with open(work / f"{name}_hits.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("time_sec,class\n")
        for h in hits:
            f.write(f"{h.time!r},{to_coarse(h.cls)}\n")  # repr は、読み戻すと同じ値になる桁数で書く


def python_reference(work: Path, name: str) -> dict:
    """C++ のプログラムと同じ入力（WAV と CSV）を読んで、Python の参照実装で分ける。"""
    x, sr = load_mono(str(work / f"{name}.wav"), None)
    hits = load_hits_csv(work / f"{name}_hits.csv")
    hits = sorted((Hit(h.time, to_coarse(h.cls), None) for h in hits if 0.0 <= h.time < x.size / sr and to_coarse(h.cls) in COARSE_CLASSES),
                  key=lambda h: h.time)
    parts = parts_for_hits(hits)
    stats: dict = {}
    sep = separate(x, sr, hits, config_for(sr), parts=parts, stats=stats)
    names = list(parts) + ["residual"]
    return {"sr": sr, "names": names, "parts": np.stack([sep[n] for n in names]),
            "kept": np.stack([stats["kept"][n] for n in parts]), "claimed": np.stack([stats["claimed"][n] for n in parts]), "n_hits": len(hits)}


def cmd_make(work: Path, seed: int, stems_dir: Path | None, max_stems: int, stem_seconds: float) -> int:
    work.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for i, (name, seconds) in enumerate(SYNTH_STEMS):
        x, sr, hits = make_stem(name, seconds, seed + 10 * i + 3)
        write_inputs(work, name, x, sr, hits)
        names.append(name)
    if stems_dir is not None:  # 本物の録音（評価用のステムのフォルダ）
        for d in sorted(p for p in stems_dir.iterdir() if (p / "drums.wav").exists() and (p / "hits.mid").exists())[:max_stems]:
            x, sr = load_mono(str(d / "drums.wav"), None)
            x = x[: int(stem_seconds * sr)]
            hits = [h for h in load_hits(d / "hits.mid") if 0.0 <= h.time < x.size / sr and to_coarse(h.cls) in COARSE_CLASSES]
            if not hits:
                continue
            write_inputs(work, d.name, x, sr, hits)
            names.append(d.name)
    for name in names:
        ref = python_reference(work, name)
        np.savez(work / f"python_{name}.npz", parts=ref["parts"], kept=ref["kept"], claimed=ref["claimed"], names=np.array(ref["names"]))
        print(f"書き出した: {name}（{ref['parts'].shape[1] / ref['sr']:.1f} 秒、{ref['sr']} Hz、打 {ref['n_hits']}、パート {'／'.join(ref['names'])}）")
    (work / "stems.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    return 0


def compare(work: Path, name: str) -> tuple[bool, str]:
    ref = np.load(work / f"python_{name}.npz")
    cpp_dir = work / f"cpp_{name}"
    if not (cpp_dir / "info.json").exists():
        return False, f"{name}: C++ の出力が無い（{cpp_dir}）"
    info = json.loads((cpp_dir / "info.json").read_text(encoding="utf-8"))
    names = [str(n) for n in ref["names"]]
    if info["names"] != names:
        return False, f"{name}: パートの並びが違う（C++ {info['names']}、Python {names}）"
    problems = []
    parts = np.fromfile(cpp_dir / "parts.f64", dtype=np.float64)
    if parts.size != ref["parts"].size:
        return False, f"{name}: 波形の長さが違う（C++ {parts.size}、Python {ref['parts'].shape}）"
    parts = parts.reshape(ref["parts"].shape)
    d_wave = float(np.max(np.abs(parts - ref["parts"])))
    if not d_wave <= WAVE_TOLERANCE:
        worst = names[int(np.argmax(np.max(np.abs(parts - ref["parts"]), axis=1)))]
        problems.append(f"波形の差 {d_wave:.2e} > {WAVE_TOLERANCE:g}（{worst}）")
    d_stats = 0.0
    for key in ("kept", "claimed"):
        got = np.fromfile(cpp_dir / f"{key}.f64", dtype=np.float64)
        if got.size != ref[key].size:
            return False, f"{name}: {key} の形が違う（C++ {got.size}、Python {ref[key].shape}）"
        d = float(np.max(np.abs(got.reshape(ref[key].shape) - ref[key])) / (np.max(np.abs(ref[key])) + 1e-30))
        d_stats = max(d_stats, d)
        if not d <= STATS_TOLERANCE:
            problems.append(f"{key} の差 {d:.2e} > {STATS_TOLERANCE:g}")
    ms = info.get("milliseconds", {})
    line = (f"{name}: {info['seconds']:.1f} 秒、打 {info['hits']}、パート {len(names)}、波形の差の最大 {d_wave:.2e}、kept／claimed の差の最大（比） {d_stats:.2e}"
            f"  C++ の所要: 準備 {ms.get('prepare', 0) / 1000:.2f} 秒、更新 {ms.get('iterate', 0) / 1000:.2f} 秒、逆変換 {ms.get('synthesize', 0) / 1000:.2f} 秒"
            f"（{info.get('threads', '?')} スレッド）")
    return not problems, line + ("" if not problems else "  ← " + "、".join(problems))


def stem_names(work: Path) -> list[str]:
    return json.loads((work / "stems.json").read_text(encoding="utf-8"))


def cmd_check(work: Path) -> int:
    ok = True
    for name in stem_names(work):
        good, line = compare(work, name)
        print(line)
        ok &= good
    print("一致" if ok else "不一致")
    return 0 if ok else 1


def cmd_run(work: Path, tool: Path, seed: int, stems_dir: Path | None, max_stems: int, stem_seconds: float, threads: int) -> int:
    """make → C++ のプログラム → check を続けて行う。"""
    import subprocess

    if cmd_make(work, seed, stems_dir, max_stems, stem_seconds) != 0:
        return 1
    for name in stem_names(work):
        cmd = [str(tool), str(work / f"{name}.wav"), str(work / f"{name}_hits.csv"), str(work / f"cpp_{name}")]
        if threads > 0:
            cmd += ["--threads", str(threads)]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"{tool.name} が失敗した（{name}、終了コード {r.returncode}）")
            return 1
    return cmd_check(work)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("make", "check", "run"))
    ap.add_argument("work_dir", help="検査用のステムと、Python・C++ の結果を置くフォルダ")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tool", default=None, help="AnalyzeTest の実行ファイル（run）")
    ap.add_argument("--threads", type=int, default=0, help="AnalyzeTest のスレッドの数（run。0 ならコアの数）")
    ap.add_argument("--stems-dir", default=None, help="本物の録音でも比べるときの、評価用のステムのフォルダ（例: data/egmd_stems）")
    ap.add_argument("--max-stems", type=int, default=3)
    ap.add_argument("--stem-seconds", type=float, default=45.0)
    args = ap.parse_args(argv)
    work = Path(args.work_dir)
    stems_dir = Path(args.stems_dir) if args.stems_dir else None
    if args.command == "make":
        return cmd_make(work, args.seed, stems_dir, args.max_stems, args.stem_seconds)
    if args.command == "run":
        if not args.tool:
            ap.error("run には --tool が要る")
        return cmd_run(work, Path(args.tool), args.seed, stems_dir, args.max_stems, args.stem_seconds, args.threads)
    return cmd_check(work)


if __name__ == "__main__":
    raise SystemExit(main())
