#!/usr/bin/env python3
"""実験 40: 分離の道具を通したステムから作ったキットで鳴らした音は、「分離する前の、本当のドラム」に近づいているか。

いままでの「近さ」は、解析したステムと比べていた。分離したステムには、ほかの楽器の音が残っているので、それごとまねても近くなる。ここでは、曲のドラムだけの録音が
別にある本物の曲（MDB Drums。採点にだけ使う）で、全部の楽器の曲から分離の道具で取り出したドラムを解析し、鳴らした音を、両方と比べる。

    FRONTIER_MODEL=…/crnn_egmd_v7.onnx python frontier/exp40_truth.py <分離したドラムのフォルダ> <ドラムだけの録音のフォルダ> [--seconds 60]

ドラムだけの録音は、曲の中のドラムと、音色の仕上げ（EQ）が違う。比べる前に、ドラムが大きく鳴っている所の帯域ごとの比（中央値）で、1 つの EQ を掛けてそろえる。
（決めた EQ を掛けた音で確かめると、「耳」の差は 0.239 → 0.004 になり、正しくそろう。）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from frontier.clean import clean_kit  # noqa: E402
from frontier.common import WORK, pmap  # noqa: E402
from frontier.compare_renders import measure, read  # noqa: E402
from frontier.cover import cover_kit  # noqa: E402
from frontier.energy import keep_energy, with_sounds  # noqa: E402
from frontier.exp6_refit import KEEP  # noqa: E402
from frontier.final import ordered  # noqa: E402
from frontier.guard import fit_guarded  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.spread import items_of  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402

FORMS = ("いま", "いま → くり返し", "直した形", "直した形 → くり返し")


def same_tone(t: np.ndarray, x: np.ndarray, sr: int) -> np.ndarray:
    """`t`（ドラムだけの録音）に、`x`（曲から取り出したドラム）と同じ音色の仕上げを掛ける。1/3 オクターブごと、`t` の大きい 2 割のコマでの比の中央値。"""
    n, hop = 2048, 512
    at = np.arange(0, min(t.size, x.size) - n, hop)[:, None] + np.arange(n)
    P = [np.abs(np.fft.rfft(v[at] * np.hanning(n), axis=1)) ** 2 for v in (t, x)]
    f, c = np.fft.rfftfreq(n, 1 / sr), 50.0 * 2.0 ** (np.arange(0, 25) / 3)
    g = []
    for k in c:
        m = (f >= k * 2 ** (-1 / 6)) & (f < k * 2 ** (1 / 6))
        if not m.any():
            m = np.arange(f.size) == np.argmin(np.abs(f - k))
        a, b = P[0][:, m].sum(axis=1), P[1][:, m].sum(axis=1)
        loud = a >= np.percentile(a, 80)
        g.append(np.median(10 * np.log10((b[loud] + 1e-12) / (a[loud] + 1e-12))))
    F = np.fft.rfftfreq(t.size, 1 / sr)
    return np.fft.irfft(np.fft.rfft(t) * 10 ** (np.interp(np.log2(np.maximum(F, 1.0)), np.log2(c), g) / 20), t.size)


def one(arg):
    d, truth, seconds, model = arg
    x, sr = read(d / "drums.wav")
    t, st = read(truth)
    if st != sr:
        raise ValueError(f"{d.name}: サンプリング周波数が違う")
    n = min(x.size, t.size, int(seconds * sr))
    x, t = x[:n], same_tone(t[:n], x[:n], sr)
    raw = transcribe_onnx(x, sr, model)
    a = analyze(x, sr, hits=raw)
    parts, size = keep_energy(a.parts, sr), int(np.clip(round(0.4 * n / sr), 48, 127))
    now = build(a.parts, a.sep_stats, raw, sr)
    b = with_sounds(build(a.parts, a.sep_stats, raw, sr, kit_size=size), parts, sr)
    k = ordered(cover_kit(b, x, sr, size))
    R = fit_guarded(x, sr, k, items_of(now.hits, k), {c: v for c, v in parts.items() if c != "residual"}, stay=KEEP)
    played = (now.hits, now.kit), (now.hits, clean_kit(now.kit, now.segments)[0]), (R.result()[0], R.expanded()), (R.result()[0], R.expanded(clean_kit(R.kit, b.segments)[0]))
    out = {"ステムそのもの": {"本当": {q: v for q, v in measure(t, x, sr).items() if isinstance(v, float)}}}
    for f, (h, q) in zip(FORMS, played):
        y = render_midi(h, q, duration=n / sr)
        y = y[:n] if y.size >= n else np.concatenate([y, np.zeros(n - y.size)])
        out[f] = {lab: {q: v for q, v in measure(r, y, sr).items() if isinstance(v, float)} for lab, r in (("ステム", x), ("本当", t))}
    print(d.name, " ".join(f"{f} {out[f]['ステム']['ear']:.3f}／{out[f]['本当']['ear']:.3f}" for f in FORMS), f"ステムそのもの {out['ステムそのもの']['本当']['ear']:.3f}", flush=True)
    return d.name, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("separated", type=Path)
    ap.add_argument("truth", type=Path)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    jobs = [(d, a.truth / f"MusicDelta_{d.name}_Drum.wav", a.seconds, os.environ["FRONTIER_MODEL"]) for d in sorted(a.separated.iterdir()) if (d / "drums.wav").exists()]
    res = pmap(one, [j for j in jobs if j[1].exists()], a.workers)
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    (WORK / "results" / "exp40_truth.json").write_text(json.dumps(res, ensure_ascii=False, default=float), encoding="utf-8")
    print(f"\n{len(res)} 曲。「耳」と STFT。解析したステムと／本当のドラムと\n\n| 形 | 耳 | STFT | 本当のドラムに、いまより近い曲（耳／STFT） |\n|---|---|---|---|")
    for f in FORMS:
        v = lambda r, k: np.mean([q[f][r][k] for _, q in res])  # noqa: E731, B023
        w = "—" if f == "いま" else "、".join(f"{sum(q[f]['本当'][k] < q['いま']['本当'][k] for _, q in res)}／{len(res)}" for k in ("ear", "stft"))
        print(f"| {f} | {v('ステム', 'ear'):.3f}／{v('本当', 'ear'):.3f} | {v('ステム', 'stft'):.3f}／{v('本当', 'stft'):.3f} | {w} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
