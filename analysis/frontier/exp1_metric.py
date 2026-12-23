#!/usr/bin/env python3
"""実験 1: 物差しは、耳に聞こえる違いを、聞こえない違いより大きく数えるか。

元の演奏 x と、「同じ演奏をもう一度録ったもの」 y0（別の録音の音に入れ替え。音量は同じ）を作り、y0 に決めた量の劣化を足す。
良い物差しは、x と y0 の距離（自然な揺れ）が小さく、聞こえる劣化を足すと、揺れの幅よりはっきり大きくなる。

    感度 d' = （劣化ありの距離 − 劣化なしの距離）の平均 ÷ 劣化なしの距離どうしの差の標準偏差

d' が 1 に届かない物差しでは、1 曲の比較で、その劣化があるかどうかを言えない。

    python analysis/frontier/exp1_metric.py [--seeds 3] [--out 結果.json]
"""
import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import match_rms, pmap  # noqa: E402
from frontier.percept import compare  # noqa: E402
from frontier.takes import KITS, SR, Event, another_take, bank, grooves, performance, render  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.metrics import multi_resolution_stft_distance  # noqa: E402

DUR = 24.0


# ---------------------------------------------------------------- 劣化

def drop(ev, rng, sel, n):
    idx = [i for i, e in enumerate(ev) if sel(e)]
    kill = set(rng.choice(idx, size=min(n, len(idx)), replace=False).tolist()) if idx else set()
    return [e for i, e in enumerate(ev) if i not in kill], len(kill)


def add_kicks(ev, rng, n, rel_db, where):
    kicks = [e for e in ev if e.cls == "kick"]
    kt = np.array([e.time for e in kicks])
    at = np.array(sorted({e.time for e in ev}))
    ref = kicks[len(kicks) // 2]
    level = float(np.median([e.level_db for e in kicks]))
    if where == "hits":  # 他の打（ハイハット、スネア）と同じ時刻
        cand = [t for t in at if np.min(np.abs(kt - t)) > 0.08]
    else:  # どの打からも 50 ms 以上離れた所
        cand = [t for t in rng.uniform(0.2, DUR - 0.5, 4000) if np.min(np.abs(at - t)) > 0.05 and np.min(np.abs(kt - t)) > 0.08]
    pick = rng.choice(np.array(cand), size=min(n, len(cand)), replace=False) if len(cand) else []
    return ev + [replace(ref, time=float(t), level_db=level + rel_db) for t in pick], len(pick)


def jitter(ev, rng, ms):
    return [replace(e, shift=float(rng.normal(0, ms / 1000.0))) for e in ev]


def level_noise(ev, rng, db):
    return [replace(e, level_db=e.level_db + float(rng.normal(0, db))) for e in ev]


def other_kit(ev, cls, kit):
    """その種類だけ、別のキットの音にする（1 打ごとの音量は同じ）。"""
    k2 = KITS[(KITS.index(kit) + 3) % len(KITS)]
    return [replace(e, kit=k2) if e.cls == cls else e for e in ev]


def shelf(y, f0, db, kind):
    """1 次の棚型 EQ（周波数領域で掛ける）。"""
    f = np.fft.rfftfreq(y.size, 1.0 / SR)
    a = 10.0 ** (db / 20.0)
    r = (f / f0) ** 2
    h = np.sqrt((1.0 + a * a * r) / (1.0 + r)) if kind == "high" else np.sqrt((a * a + r) / (1.0 + r))
    return np.fft.irfft(np.fft.rfft(y) * h, y.size)


def reverb(y, rng, rt60, wet_db):
    n = int(rt60 * SR)
    ir = rng.standard_normal(n) * 10.0 ** (-3.0 * np.arange(n) / n)
    ir /= np.sqrt(np.sum(ir**2))
    N = 2 ** int(np.ceil(np.log2(y.size + n)))
    w = np.fft.irfft(np.fft.rfft(y, N) * np.fft.rfft(ir, N), N)[: y.size]
    return y + w * 10.0 ** (wet_db / 20.0)


LOUD, GHOST = 64, 40
CONDITIONS = {
    # 名前: (説明, 打点の劣化, 波形の劣化, 音量の劣化, 余韻)
    "snare_miss2": ("大きいスネアを 2 打抜く", lambda ev, r, k: drop(ev, r, lambda e: e.cls == "snare" and e.velocity >= LOUD, 2)),
    "snare_miss4": ("大きいスネアを 4 打抜く", lambda ev, r, k: drop(ev, r, lambda e: e.cls == "snare" and e.velocity >= LOUD, 4)),
    "ghost_miss4": ("小さいスネア（強さ 40 未満）を 4 打抜く", lambda ev, r, k: drop(ev, r, lambda e: e.cls == "snare" and e.velocity < GHOST, 4)),
    "ghost_miss_all": ("小さいスネアを全部抜く", lambda ev, r, k: drop(ev, r, lambda e: e.cls == "snare" and e.velocity < GHOST, 999)),
    "hat_miss4": ("ハイハット・シンバルを 4 打抜く", lambda ev, r, k: drop(ev, r, lambda e: e.cls in ("hihat", "cymbal"), 4)),
    "hat_miss20": ("ハイハット・シンバルを 20 打抜く", lambda ev, r, k: drop(ev, r, lambda e: e.cls in ("hihat", "cymbal"), 20)),
    "kick_miss4": ("キックを 4 打抜く", lambda ev, r, k: drop(ev, r, lambda e: e.cls == "kick", 4)),
    "kick_extra4_hits_m6": ("余分なキック 4 打（他の打と同時、−6 dB）", lambda ev, r, k: add_kicks(ev, r, 4, -6.0, "hits")),
    "kick_extra4_gaps_m6": ("余分なキック 4 打（隙間、−6 dB）", lambda ev, r, k: add_kicks(ev, r, 4, -6.0, "gaps")),
    "kick_extra4_hits_m12": ("余分なキック 4 打（他の打と同時、−12 dB）", lambda ev, r, k: add_kicks(ev, r, 4, -12.0, "hits")),
    "kick_extra4_gaps_m12": ("余分なキック 4 打（隙間、−12 dB）", lambda ev, r, k: add_kicks(ev, r, 4, -12.0, "gaps")),
    "kick_extra10_hits_m12": ("余分なキック 10 打（他の打と同時、−12 dB）", lambda ev, r, k: add_kicks(ev, r, 10, -12.0, "hits")),
    "jitter3": ("時刻を 3 ms ばらつかせる", lambda ev, r, k: (jitter(ev, r, 3.0), 0)),
    "jitter10": ("時刻を 10 ms ばらつかせる", lambda ev, r, k: (jitter(ev, r, 10.0), 0)),
    "jitter20": ("時刻を 20 ms ばらつかせる", lambda ev, r, k: (jitter(ev, r, 20.0), 0)),
    "level2": ("音量を打ごとに 2 dB ばらつかせる", lambda ev, r, k: (level_noise(ev, r, 2.0), 0)),
    "level4": ("音量を打ごとに 4 dB ばらつかせる", lambda ev, r, k: (level_noise(ev, r, 4.0), 0)),
    "tail100": ("余韻を 0.1 秒で切る", lambda ev, r, k: ([replace(e, max_sec=0.10) for e in ev], 0)),
    "tail250": ("余韻を 0.25 秒で切る", lambda ev, r, k: ([replace(e, max_sec=0.25) for e in ev], 0)),
    "snare_m3": ("スネアだけ −3 dB", {"snare": -3.0}),
    "snare_m6": ("スネアだけ −6 dB", {"snare": -6.0}),
    "hat_m3": ("ハイハットだけ −3 dB", {"hihat": -3.0}),
    "hat_m6": ("ハイハットだけ −6 dB", {"hihat": -6.0}),
    "kick_m3": ("キックだけ −3 dB", {"kick": -3.0}),
    "snare_other": ("スネアを別のキットの音にする", lambda ev, r, k: (other_kit(ev, "snare", k), 0)),
    "hat_other": ("ハイハットを別のキットの音にする", lambda ev, r, k: (other_kit(ev, "hihat", k), 0)),
    "high_m3": ("5 kHz より上を −3 dB（少しこもる）", lambda y, r: shelf(y, 5000.0, -3.0, "high"), "wave"),
    "high_m6": ("5 kHz より上を −6 dB（こもる）", lambda y, r: shelf(y, 5000.0, -6.0, "high"), "wave"),
    "low_m3": ("150 Hz より下を −3 dB", lambda y, r: shelf(y, 150.0, -3.0, "low"), "wave"),
    "reverb": ("残響を足す（0.8 秒、−18 dB）", lambda y, r: reverb(y, r, 0.8, -18.0), "wave"),
}


# ---------------------------------------------------------------- 物差し

def mel_distance(x, y, sr=SR):
    """多重解像度の対数メルの L1（音声の合成でよく使う形。窓 2048/1024/512、メル 128/64/32、床 1e-5）。"""
    from drumeval.features import FeatureConfig, mel_filterbank

    tot = 0.0
    for n, m in ((2048, 128), (1024, 64), (512, 32)):
        fb = mel_filterbank(FeatureConfig(sr=sr, n_fft=n, hop=n // 4, n_mels=m, f_min=30.0, f_max=16000.0))
        win = np.hanning(n + 1)[:-1]
        lm = []
        for z in (x, y):
            fr = np.lib.stride_tricks.sliding_window_view(np.pad(z, n // 2), n)[:: n // 4]
            lm.append(np.log10(np.abs(np.fft.rfft(fr * win, axis=1)) @ fb.T + 1e-5))
        tot += float(np.mean(np.abs(lm[0] - lm[1])))
    return tot / 3.0


def metrics(x, y) -> dict[str, float]:
    yr = match_rms(y, x)
    d = multi_resolution_stft_distance(x, yr)
    out = {"stft": d["total"], "stft_収束": d["spectral_convergence"], "stft_対数": d["log_magnitude"], "mel": mel_distance(x, yr)}
    c = compare(x, y, SR)
    out |= {"聞こえ": c["loudness"], "立ち上がり": c["onset"], "抜け": c["missing"], "余分": c["extra"]}
    return out


def one(arg):
    song, kit, hits, seed = arg
    perf = performance(hits, kit)
    x = render(perf, DUR).mix
    rng = np.random.default_rng(1000 * seed + 7)
    take2 = another_take(perf, rng)
    rows = {"base": (metrics(x, render(take2, DUR).mix), 0)}
    for name, spec in CONDITIONS.items():
        r = np.random.default_rng(1000 * seed + 11)
        n = 0
        if isinstance(spec[1], dict):
            y = render(take2, DUR, class_gain_db=spec[1]).mix
        elif len(spec) == 3:
            y = spec[1](render(take2, DUR).mix, r)
        else:
            ev, n = spec[1](take2, r, kit)
            y = render(ev, DUR).mix
        rows[name] = (metrics(x, y), n)
    return song, seed, rows


def summarize(results) -> dict:
    songs = sorted({r[0] for r in results})
    names = list(results[0][2]["base"][0])
    base = {m: {s: [r[2]["base"][0][m] for r in results if r[0] == s] for s in songs} for m in names}
    out = {"base": {}, "cond": {}, "sigma": {}}
    for m in names:
        out["base"][m] = float(np.mean([np.mean(v) for v in base[m].values()]))
        var = np.mean([np.var(v, ddof=1) for v in base[m].values()])
        out["sigma"][m] = float(np.sqrt(2.0 * var))  # 2 つの「揺れ」の差の標準偏差
    for c in CONDITIONS:
        out["cond"][c] = {"説明": CONDITIONS[c][0], "打": float(np.mean([r[2][c][1] for r in results]))}
        for m in names:
            d = [r[2][c][0][m] - r[2]["base"][0][m] for r in results]
            out["cond"][c][m] = {"diff": float(np.mean(d)), "dprime": float(np.mean(d) / (out["sigma"][m] + 1e-12)),
                                 "up": float(np.mean(np.array(d) > 0))}
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--songs", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    t0 = time.time()
    gs = grooves(DUR)[: a.songs or None]
    res = pmap(one, [(s, k, h, sd) for sd in range(a.seeds) for s, k, h in gs])
    sm = summarize(res)
    names = list(sm["base"])
    print(f"{len(gs)} 曲 × {a.seeds} 回、{time.time() - t0:.0f} 秒")
    print("劣化なし（別の録音に入れ替えただけ）の距離: " + "  ".join(f"{m} {sm['base'][m]:.3f}" for m in names))
    print("揺れの幅（2 回の差の標準偏差）:             " + "  ".join(f"{m} {sm['sigma'][m]:.4f}" for m in names))
    print(f"{'条件':34s}" + "".join(f"{m:>12s}" for m in names) + "   （感度 d'）")
    for c, v in sm["cond"].items():
        print(f"{v['説明']:34s}" + "".join(f"{v[m]['dprime']:12.1f}" for m in names))
    if a.out:
        Path(a.out).write_text(json.dumps({"summary": sm, "raw": [(s, sd, {c: v[0] | {"n": v[1]} for c, v in rows.items()}) for s, sd, rows in res]},
                                          ensure_ascii=False, indent=1), encoding="utf-8")
