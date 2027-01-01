#!/usr/bin/env python3
"""実験 33: 種類ごとの音色（なめらかな EQ。頭と胴で別々にもできる）を、鳴らした音で合わせる。**効かなかった**（記録 5 の 6.7）。

MIDI で鳴らした音は、元より高い帯域が少し足りない（4〜8 kHz の差の 3〜4 割が、同じ向き）。種類ごとに 1 本の EQ を「鳴らした音」と「元の音」の聞こえの
差が減るように決めて、キットの音に焼き込む。計画書の ⑥（パートごとの EQ を、合成による分析で当てはめる）の、いちばん小さい形。

    python frontier/exp33_tone.py <曲のフォルダが並ぶ所> [--seconds 60] [--limit 12] [--workers 2]     `exp29_whole.py` が置いた採譜とパート分けを使う

- 帯域は、耳の帯域（1 ERB ごと、約 38 本）。倍率は、隣の帯域となめらかにつなぎ、0 dB から離れるほど罰を掛け、±`LIMIT_DB` まで。
- 頭（打点から `HEAD_SEC` まで）と胴を、別に決められる。当たる音だけが足りないときに、胴に入った漏れまで持ち上げないため。
- 混ざった音のパワーは、種類ごとのパワーの和（`EarRenderer` と同じ近似）なので、差は帯域ごとに別々に計算できる。種類 × 頭・胴 の倍率を、1 つずつ動かす。
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from frontier.common import WORK, pmap  # noqa: E402
from frontier.compare_renders import measure, read  # noqa: E402
from frontier.earrender import EarRenderer  # noqa: E402
from frontier.exp29_whole import KEEP_PARTS, middle  # noqa: E402
from frontier.exp6_refit import KEEP  # noqa: E402
from frontier.final import ordered  # noqa: E402
from frontier.guard import fit_guarded  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.percept import band_centers, erb_number  # noqa: E402
from frontier.spread import Spread, items_of  # noqa: E402

import numpy as np  # noqa: E402
from scipy.ndimage import correlate1d, maximum_filter1d  # noqa: E402

from drumeval.extract import SAMPLE_LEAD_SEC, Kit, Layer, render_midi  # noqa: E402
from drumeval.labels import Hit  # noqa: E402
from drumeval.stems import find_stem  # noqa: E402

HEAD_SEC = 0.020
LIMIT_DB = 9.0
STEPS = (-3.0, -1.0, -0.5, 0.5, 1.0, 3.0)
AWAY = 1e-4  # 1 つの帯域の倍率が 0 dB から離れる罰（6 dB で、この値。差と同じ単位）
ROUGH = 1e-3  # 隣の帯域との違いの罰（6 dB で、この値）


def class_powers(R: EarRenderer, head_sec: float = HEAD_SEC) -> dict[tuple[str, str], np.ndarray]:
    """(種類, 頭か胴) → いまの打で鳴る音のパワー [帯域, コマ]。`head_sec` が 0 なら、分けずに ("種類", "全部")。"""
    out: dict[tuple[str, str], np.ndarray] = {}
    h = int(round((SAMPLE_LEAD_SEC + head_sec) / R.dt)) if head_sec > 0 else 0
    for c, lst in R.items.items():
        on = [i for i in lst if i.on]
        for k, it in enumerate(on):
            f0, P = R.contribution(it, on[k + 1].time if k + 1 < len(on) else None)
            for name, a, b in ((("頭", 0, h), ("胴", h, P.shape[1])) if h else (("全部", 0, P.shape[1]),)):
                if (c, name) not in out:
                    out[c, name] = np.zeros((R.E.shape[0], R.T))
                R._add(out[c, name], 0, f0 + a, P[:, a:b], 1.0)
    return out


def fit_tone(R: EarRenderer, head_sec: float = HEAD_SEC, away: float = AWAY, rough: float = ROUGH, sweeps: int = 4) -> dict[tuple[str, str], np.ndarray]:
    """(種類, 頭か胴) → 帯域ごとの倍率（dB）。"""
    P = class_powers(R, head_sec)
    keys = [k for k in P if P[k].any()]
    B = R.E.shape[0]
    G = {k: np.zeros(B) for k in keys}
    lag = max(int(round(R.cfg.onset_lag_sec / R.cfg.hop_sec)), 1)
    c0, c1 = np.broadcast_to(R._c0, (B, 1)), np.broadcast_to(R._c1, (B, 1))

    def cost(b: int, e: np.ndarray) -> float:
        n = np.maximum(((np.maximum(e, 0.0).astype(np.float32) * c1[b, 0] + np.float32(0.5)) ** np.float32(R.cfg.exponent) - np.float32(1.0)) * c0[b, 0], np.float32(0.0))
        s = correlate1d(n, R.smooth[::-1], mode="constant", cval=0.0, origin=R.pad - R.smooth.size // 2)
        v = float(np.abs(s - R.target[b]).sum()) / R.unit
        f = np.zeros_like(n)
        f[lag:] = np.maximum(n[lag:] - n[:-lag], 0.0)
        return v + float(np.maximum(R.rise[b] - maximum_filter1d(f, R.tol), 0.0).sum() + np.maximum(f - R.rise_near[b], 0.0).sum()) / R.rise_unit

    def pull(k, b: int, g: float) -> float:
        near = [G[k][q] for q in (b - 1, b + 1) if 0 <= q < B]
        return away * (g / 6.0) ** 2 + rough * sum(((g - q) / 6.0) ** 2 for q in near)

    for _ in range(sweeps):
        moved = 0
        for b in range(B):
            e = sum(10.0 ** (G[k][b] / 10.0) * P[k][b] for k in keys)
            now = cost(b, e)
            for k in keys:
                best = (now + pull(k, b, G[k][b]), G[k][b], now, e)
                for d in STEPS:
                    g = float(np.clip(G[k][b] + d, -LIMIT_DB, LIMIT_DB))
                    if g == G[k][b]:
                        continue
                    q = e + (10.0 ** (g / 10.0) - 10.0 ** (G[k][b] / 10.0)) * P[k][b]
                    v = cost(b, q)
                    if v + pull(k, b, g) < best[0] - 1e-9:
                        best = (v + pull(k, b, g), g, v, q)
                if best[1] != G[k][b]:
                    G[k][b], now, e = best[1], best[2], best[3]
                    moved += 1
        if moved < 0.02 * B * len(keys):
            break
    return G


def min_phase(gain_db: np.ndarray, fc: np.ndarray, sr: int, n: int = 4096) -> np.ndarray:
    """帯域ごとの倍率（dB）→ 最小位相の FIR（前に音がにじまない）。"""
    f = np.fft.rfftfreq(n, 1.0 / sr)
    h = np.interp(erb_number(np.maximum(f, 1.0)), erb_number(fc), gain_db) * np.log(10.0) / 20.0
    c = np.fft.irfft(h, n)  # 対数振幅の、ケプストラム
    w = np.zeros(n)
    w[0], w[1 : n // 2], w[n // 2] = 1.0, 2.0, 1.0
    out = np.fft.irfft(np.exp(np.fft.rfft(c * w)), n)[: n // 2]
    fade = np.ones(out.size)
    fade[-out.size // 4 :] = np.linspace(1, 0, out.size // 4)
    return out * fade


def toned(kit: Kit, G: dict[tuple[str, str], np.ndarray], fc: np.ndarray, head_sec: float = HEAD_SEC, cross_sec: float = 0.004) -> Kit:
    """音色を焼き込んだキット。`peaks_db` は、元の音の大きさのまま（打の強さと音の対応を変えないため。本当のピークとは、倍率の分だけ違う）。"""
    from scipy.signal import fftconvolve

    parts = {}
    for c, layers in kit.parts.items():
        H = {n: min_phase(g, fc, kit.sr) for (k, n), g in G.items() if k == c.split("~")[0]}
        parts[c] = []
        for l in layers:
            new = []
            for s in l.samples:
                if not H:
                    new.append(s)
                    continue
                y = {n: fftconvolve(s, h)[: s.size] for n, h in H.items()}
                if "全部" in y:
                    new.append(y["全部"])
                    continue
                zero = np.zeros(s.size)
                t = np.arange(s.size) / kit.sr - SAMPLE_LEAD_SEC - head_sec
                u = np.clip(t / cross_sec + 0.5, 0.0, 1.0)
                new.append(y.get("頭", zero) * (1 - u) + y.get("胴", y.get("頭", zero)) * u)
            parts[c].append(Layer(l.vel_lo, l.vel_hi, new, list(l.source_times), list(l.peaks_db), list(l.features), list(l.confidences)))
    return Kit(kit.sr, parts, kit.feat_norm, kit.level_range)


def one(arg) -> tuple[str, dict]:
    d, tag, seconds = arg
    x, sr = read(find_stem(d))
    raw, parts, stats = pickle.loads((KEEP_PARTS / f"{tag}_{d.name}.pkl").read_bytes())
    i, j = middle(x, sr, seconds)  # 分けたパートは、曲の全体で 1 回に分けたもの。その真ん中の所だけで、キットを作って鳴らす
    x, parts = x[i:j], {c: v[i:j] for c, v in parts.items()}
    raw = [Hit(h.time - i / sr, h.cls, h.velocity) for h in raw if 0.0 <= h.time - i / sr < (j - i) / sr - 0.5]
    b = build(parts, stats, raw, sr)
    small, big = ordered(b.kit), ordered(build(parts, stats, raw, sr, kit_size=48).kit)
    R = Spread(x, small, sr, onset=1.0)
    R.load(items_of(b.hits, small))
    Q = fit_guarded(x, sr, big, items_of(b.hits, big), parts, KEEP)
    out = {}
    for label, r, hs, kit in (("いま", R, b.hits, b.kit), ("①②③＋守り", Q, Q.result()[0], Q.expanded())):
        for name, h in (("", None), ("＋EQ", 0.0), ("＋EQ（頭と胴）", HEAD_SEC)):
            k = kit if h is None else toned(kit, fit_tone(r, h), band_centers(r.cfg, sr), h)
            m = measure(x, render_midi(hs, k, duration=x.size / sr)[: x.size], sr)
            out[label + name] = {"ear": float(m["ear"]), "stft": float(m["stft"])}
    return d.name, out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", type=Path)
    ap.add_argument("--tag", default="v7")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    dirs = [d for d in sorted(a.songs.iterdir()) if (KEEP_PARTS / f"{a.tag}_{d.name}.pkl").exists()][: a.limit]
    res = pmap(one, [(d, a.tag, a.seconds) for d in dirs], workers=a.workers)
    (WORK / "results" / "exp33_tone.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"{len(res)} 曲の、真ん中の {a.seconds:.0f} 秒\n\n| 形 | 耳 | STFT | EQ 無しより良い曲（耳／STFT） |\n|---|---|---|---|")
    for n in res[0][1]:
        base = n.split("＋EQ")[0]
        w = [sum(r[n][k] < r[base][k] - 5e-4 for _, r in res) for k in ("ear", "stft")]
        print(f"| {n} | {np.mean([r[n]['ear'] for _, r in res]):.4f} | {np.mean([r[n]['stft'] for _, r in res]):.4f} | {'—' if n == base else f'{w[0]}／{w[1]}'} |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
