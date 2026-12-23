#!/usr/bin/env python3
"""ドラムのステム 1 本を解析し、鳴らした音で直したキットを、いまのプラグインでそのまま読める形で書く（製品のコードは変えない）。

    python analysis/frontier/refit_stem.py ドラム.wav 出力フォルダ --model analysis/models/crnn_egmd_v6.onnx [--start 秒] [--seconds 秒]

出力フォルダの中:
    now/    いまの解析のまま（analyze_stem.py と同じもの）
    refit/  打の強さ、キットに入れる音、余韻、音の混ざりを、「鳴らした音」と「元の音」の聞こえの差が減るように直したもの
どちらも kit.json・hits.mid・analysis.json・preview_midi.wav。プラグインの「kit.json を読む」で開き、「再現」を聞き比べる。
キットと MIDI の約束（種類ごと 24 音、時刻・種類・強さ）は変わらない。打点の時刻と種類も同じ。

時間: 3 分の曲で数分（最適化していない Python、1 コア）。`--only-levels` なら、強さだけを直す（一番効く段だけ。速い）。
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from drumeval.analyzer import Analysis, analyze, save_analysis  # noqa: E402
from drumeval.extract import render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from frontier.compare_renders import measure  # noqa: E402
from frontier.final import fit  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.try_on_stems import level_to  # noqa: E402
from stft_distance import load_mono  # noqa: E402


def main() -> int:
    import soundfile as sf

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seconds", type=float, default=0.0, help="0 で最後まで")
    ap.add_argument("--only-levels", action="store_true", help="強さだけを直す")
    a = ap.parse_args()
    x, sr = load_mono(str(a.wav), None)
    x = np.asarray(x, dtype=np.float64)[int(a.start * sr) :]
    if a.seconds > 0:
        x = x[: int(a.seconds * sr)]
    t0 = time.time()
    raw = transcribe_onnx(x, sr, a.model)
    now = analyze(x, sr, hits=raw)
    now.model = str(a.model)
    t1 = time.time()
    b = build(now.parts, now.sep_stats, raw, sr)
    hs, kit, info = fit(x, sr, b, steps=() if a.only_levels else ("音", "継ぐ", "磨く"))
    t2 = time.time()
    done = Analysis(sr, now.duration, hs, [None] * len(hs), kit, {}, {**now.timings, "鳴らした音で直す": t2 - t1}, now.model, now.n_dropped)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"解析 {t1 - t0:.0f} 秒、直し {t2 - t1:.0f} 秒（{x.size / sr:.0f} 秒の音、{len(hs)} 打）" + (f"。入れ替えた音 {info.get('入れ替え', 0)}、磨いた音 {info.get('磨いた', 0)}" if not a.only_levels else ""))
    for name, r in (("now", now), ("refit", done)):
        save_analysis(r, a.out_dir / name, offset_sec=a.start)
        y = render_midi(r.hits, r.kit, duration=r.duration)
        sf.write(a.out_dir / name / "preview_midi.wav", level_to(x, y, sr), sr)
        m = measure(x, y, sr)
        print(f"{name:6s} 耳 {m['ear']:.3f}（聞こえ {m['loudness']:.3f}、抜け {m['missing']:.3f}、余分 {m['extra']:.3f}）  STFT {m['stft']:.3f}")
    sf.write(a.out_dir / "original_cut.wav", x.astype(np.float32), sr)
    print(f"書き出した: {a.out_dir}（now/kit.json と refit/kit.json を、プラグインで読んで聞き比べる）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
