#!/usr/bin/env python3
"""ドラムのステム 1 本を解析し、鳴らした音で直したキットを、いまのプラグインでそのまま読める形で書く（製品のコードは変えない）。

    python analysis/frontier/refit_stem.py ドラム.wav 出力フォルダ --model analysis/models/crnn_egmd_v6.onnx [--start 秒] [--seconds 秒]

出力フォルダの中:
    now/    いまの解析のまま（analyze_stem.py と同じもの）
    refit/  打の強さを、「鳴らした音」と「元の音」の聞こえの差が減るように選び直し、強さの段ごとに「どの音を鳴らすか」の表を持たせたもの
            （`try_on_stems.py --whole` の fw1t と同じ直し方。キットの音は種類ごとに 48 で、曲の打をひととおり代表するように選び、ほかの太鼓と重なった所でも
            大きさが保たれるように切り出す）
    clean/  refit/ と打も強さも同じで、キットの音から、似た打の多くに出てこない音（一緒に切り出された、ほかの楽器やほかの太鼓）を抑えたもの（`clean.py`）。
            全部を鳴らすと違いは小さく、1 つだけ鳴らすと（プラグインの Solo、下の solo_kick.wav・solo_snare.wav）分かる
どれも kit.json・hits.mid・analysis.json・preview_midi.wav・solo_kick.wav・solo_snare.wav。プラグインの「kit.json を読む」で開き、「再現」を聞き比べる。
キットと MIDI の約束（1 種類に 1 ノート、強さに一番近い大きさの音が鳴る）は変わらない。打点の時刻と種類も同じ。段の表は、大きさを合わせた音の写しとして
書くので、WAV の数は増える（種類ごとに 24 → 100 前後）。

時間: 3 分の曲で数分（最適化していない Python、1 コア）。`--only-levels` なら、強さだけを直す（一番効く段だけ。速い。WAV の数も 24 のまま）。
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
from frontier.blind_page import gain_to  # noqa: E402
from frontier.clean import clean_kit  # noqa: E402
from frontier.compare_renders import measure  # noqa: E402
from frontier.cover import cover_kit  # noqa: E402
from frontier.energy import keep_energy, with_sounds  # noqa: E402
from frontier.exp6_refit import KEEP  # noqa: E402
from frontier.final import ordered  # noqa: E402
from frontier.guard import fit_guarded  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.spread import items_of  # noqa: E402
from frontier.try_on_stems import SOUNDS  # noqa: E402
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
    ap.add_argument("--sounds", type=int, default=SOUNDS, help="表を持たせるときの、種類ごとの音の数")
    ap.add_argument("--stay", type=float, default=KEEP, help="強さが、測った大きさから離れる罰（既定は、製品に入れるときの値。2026-12-25 までの記録の数字は 0.0001）")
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
    parts = keep_energy(now.parts, sr)
    b = with_sounds(build(now.parts, now.sep_stats, raw, sr), parts, sr)
    k = ordered(b.kit if a.only_levels else cover_kit(b, x, sr, a.sounds))
    R = fit_guarded(x, sr, k, items_of(b.hits, k), parts, a.stay, rounds=0 if a.only_levels else 2)
    hs = R.result()[0]
    t2 = time.time()
    done = lambda kit: Analysis(sr, now.duration, hs, [None] * len(hs), kit, {}, {**now.timings, "鳴らした音で直す": t2 - t1}, now.model, now.n_dropped)  # noqa: E731
    a.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"解析 {t1 - t0:.0f} 秒、直し {t2 - t1:.0f} 秒（{x.size / sr:.0f} 秒の音、{len(hs)} 打）")
    for name, r in (("now", now), ("refit", done(R.expanded())), ("clean", done(R.expanded(clean_kit(R.kit, b.segments)[0])))):
        save_analysis(r, a.out_dir / name, offset_sec=a.start)
        y = render_midi(r.hits, r.kit, duration=r.duration)
        g = min(gain_to(x, y, sr), 0.99 / (np.max(np.abs(y)) + 1e-9))  # 音量は元にそろえる。1 つだけの音も、同じ倍率で
        sf.write(a.out_dir / name / "preview_midi.wav", (g * y).astype(np.float32), sr)
        for c in ("kick", "snare"):
            sf.write(a.out_dir / name / f"solo_{c}.wav", (g * render_midi([h for h in r.hits if h.cls == c], r.kit, duration=r.duration)).astype(np.float32), sr)
        m = measure(x, y, sr)
        print(f"{name:6s} 耳 {m['ear']:.3f}（聞こえ {m['loudness']:.3f}、抜け {m['missing']:.3f}、余分 {m['extra']:.3f}）  STFT {m['stft']:.3f}")
    sf.write(a.out_dir / "original_cut.wav", x.astype(np.float32), sr)
    print(f"書き出した: {a.out_dir}（now・refit・clean の kit.json を、プラグインで読んで聞き比べる）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
