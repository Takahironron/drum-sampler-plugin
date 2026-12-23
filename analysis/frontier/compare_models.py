#!/usr/bin/env python3
"""採譜モデル（または、その使い方）を、本物の曲を分離したドラム 50 曲で比べる。正解の打点は使わない。

    python analysis/frontier/fetch_bakeoff.py --only-songs          （はじめに 1 回。評価にだけ使う音。コミットしない）
    python analysis/frontier/compare_models.py v6=…/crnn_egmd_v6.onnx v7=…/crnn_egmd_v7.onnx [--refit] [--limit 10]

区分 A（CD 曲のステム、10 曲）に一番近い、クラウドで使える材料（`exp11_real.py`）。モデルごとに「採譜 → いまの解析 → MIDI だけで鳴らした音」を作り、
入力のステムとの差を並べる。1 つ目のモデルとの差は、曲ごとの組で比べ、良くなった曲の数と、符号検定の p（両側）、平均の差の 95% の幅（曲を引き直す）を出す。

- `名前=モデル@peak:-15` のように書くと、入力の音量をそろえる（`run_eval.py --input-level` と同じ書き方）。`@none` で、json にあってもそろえない。
- `名前=モデル@hihat=0.7,cymbal=0.6` のように書くと、種類ごとのしきい値を替える（`@peak:-15,hihat=0.7` のように、音量と一緒にも書ける）。
- `--refit` で、打の強さを鳴らした音で直した後（`final.fit` の最初の段）でも比べる。鳴らし方の誤差が減る分、採譜の違いが見えやすい。
- 打の抜けと余分は、向きが逆に動くことが多い。合計（耳）だけで決めず、抜けが増えたモデルは、聞くまで決めない。
"""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from frontier.common import WORK, pmap  # noqa: E402
from frontier.compare_renders import measure  # noqa: E402
from frontier.exp1_bakeoff import files, read  # noqa: E402
from frontier.final import fit  # noqa: E402
from frontier.kits import build  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import binomtest  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.labels import COARSE_CLASSES  # noqa: E402

NAMES = (("ear", "耳"), ("loudness", "聞こえ"), ("missing", "抜け"), ("extra", "余分"), ("stft", "STFT"))


def one(arg):
    track, path, models, again = arg
    X, sr = read(Path(path))
    x = X.mean(axis=1)
    dur, out = x.size / sr, {}
    for name, model, level, thr in models:
        raw = transcribe_onnx(x, sr, model, threshold=thr, input_level=level)
        a = analyze(x, sr, hits=raw)
        b = build(a.parts, a.sep_stats, raw, sr)
        r = {"いまの鳴らし方": measure(x, render_midi(b.hits, b.kit, duration=dur), sr)}
        if again:
            hs, kit, _ = fit(x, sr, b, steps=())
            r["強さを直した後"] = measure(x, render_midi(hs, kit, duration=dur), sr)
        out[name] = {"差": r, "数": {c: sum(h.cls == c for h in b.hits) for c in COARSE_CLASSES}}
    return track, out


def spread(d: np.ndarray, n: int = 4000) -> tuple[float, float]:
    """平均の差の 95% の幅（曲を引き直す）。"""
    i = np.random.default_rng(0).integers(0, d.size, (n, d.size))
    lo, hi = np.percentile(d[i].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="+", help="名前=モデル.onnx[@入力の音量,種類=しきい値]")
    ap.add_argument("--refit", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None, help="曲ごとの値を書く JSON")
    a = ap.parse_args()
    models = []
    for m in a.models:
        name, _, rest = m.partition("=")
        path, _, how = rest.partition("@")
        words = [w for w in how.split(",") if w]
        thr = {k: float(v) for k, _, v in (w.partition("=") for w in words if "=" in w)}
        level = next((w for w in words if "=" not in w), None)
        if not Path(path).exists():
            ap.error(f"モデルが無い: {path or m}")
        models.append((name, path, level, thr or None))
    songs = [(t, str(p)) for (t, m), p in sorted(files().items()) if m == "htdemucs_ft"][: a.limit]
    if not songs:
        ap.error("曲が無い（先に python analysis/frontier/fetch_bakeoff.py --only-songs）")
    t0 = time.time()
    res = pmap(one, [(t, p, models, a.refit) for t, p in songs], workers=a.workers)
    first = models[0][0]
    print(f"{len(res)} 曲、{time.time() - t0:.0f} 秒")
    for state in res[0][1][first]["差"]:
        v = {n: {k: np.array([r[1][n]["差"][state][k] for r in res]) for k, _ in NAMES} for n, *_ in models}
        print(f"\n### {state}\n\n| | " + " | ".join(label for _, label in NAMES) + " |\n" + "|---" * (len(NAMES) + 1) + "|")
        for n, *_ in models:
            print(f"| {n} | " + " | ".join(f"{v[n][k].mean():.4f}" for k, _ in NAMES) + " |")
        for n, *_ in models[1:]:
            cells = []
            for k, _ in NAMES:
                d = v[n][k] - v[first][k]
                w, m = int((d < -1e-9).sum()), int((np.abs(d) > 1e-9).sum())
                lo, hi = spread(d)
                cells.append(f"{w}/{m} 曲で良い（p {binomtest(w, m).pvalue if m else 1.0:.2f}）、差 {d.mean():+.4f}（{lo:+.4f}〜{hi:+.4f}）")
            print(f"| {n} と {first} | " + " | ".join(cells) + " |")
    print("\n| 打の数 | " + " | ".join(COARSE_CLASSES) + " |\n" + "|---" * (len(COARSE_CLASSES) + 1) + "|")
    for n, *_ in models:
        print(f"| {n} | " + " | ".join(str(sum(r[1][n]["数"][c] for r in res)) for c in COARSE_CLASSES) + " |")
    if a.out or (WORK / "results").exists():
        out = a.out or WORK / "results" / "compare_models.json"
        out.write_text(json.dumps(res, ensure_ascii=False, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
