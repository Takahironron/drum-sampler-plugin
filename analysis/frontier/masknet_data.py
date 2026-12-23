#!/usr/bin/env python3
"""実験 5（1/3）: パート分けの仕上げの網の学習データを作る。

StemGMD の 1 打ずつの音（CC BY 4.0）を、Groove MIDI の演奏（CC BY 4.0。学習用の分割だけ）で鳴らし、パートごとの正解と、混ざった音に対する
いまの NMFD の答え（入力）を、帯域ごとの表にして置く。評価に使う演奏（eval_session ＝ test）は使わない。キットは、評価の曲のキットと
重ならないように、半分ずつに分ける（`FOLDS`）。

増強: パートごとに別のキットを混ぜる、高さと長さ（±3 半音）、音量、EQ、残響、全体のコンプと歪み（混ざった音で決まる倍率を、全部のパートに
同じだけ掛けるので、和は保たれる）、自作の合成のにじみ（正解では「残差」）、打点の誤り（時刻のばらつき、抜け、余分）。

    python frontier/masknet_data.py --fold 0 --n 400
"""
import argparse
import csv
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import DATA, WORK, pmap  # noqa: E402
from frontier.takes import COARSE, FINE_TO_INSTRUMENT, INSTRUMENTS, KITS, LEAD, SR, bank  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.bleed import render_bleed  # noqa: E402
from drumeval.labels import Hit, load_hits_midi  # noqa: E402
from drumeval.nmfd import compute_masks, config_for, parts_for_hits  # noqa: E402

CLASSES = ("kick", "snare", "hihat", "tom", "cymbal", "residual")
FOLDS = (("bluebird", "detroit_garage", "heavy", "portland", "roots"), ("brooklyn", "east_bay", "motown_revisited", "retro_rock", "socal"))
SECONDS = 15.0
N_FFT, HOP, N_BANDS = 2048, 512, 80
POWER = 0.7  # 誤差の重み: 混ざった音の大きさの 0.7 乗に比例（大きい低域だけで決まらないようにする）


def band_index(n_bins: int = N_FFT // 2 + 1, n_bands: int = N_BANDS, linear: int = 24) -> np.ndarray:
    """周波数の点 → 帯域。低い所（約 500 Hz まで）は 1 点ずつ、上は対数の刻み。"""
    edges = np.unique(np.round(np.geomspace(linear, n_bins, n_bands - linear + 1)).astype(int))
    while edges.size < n_bands - linear + 1:  # 低い側で重なった刻みを、1 点ずつ押し広げる
        edges = np.unique(np.concatenate([edges, [edges[np.argmax(np.diff(edges))] + np.max(np.diff(edges)) // 2]]))
    idx = np.zeros(n_bins, int)
    idx[:linear] = np.arange(linear)
    for b in range(n_bands - linear):
        idx[edges[b] : edges[b + 1]] = linear + b
    return idx


BAND = band_index()


def band_sum(P: np.ndarray) -> np.ndarray:
    """[..., 周波数, コマ] → [..., 帯域, コマ]"""
    out = np.zeros(P.shape[:-2] + (N_BANDS, P.shape[-1]))
    for b in range(N_BANDS):
        out[..., b, :] = P[..., BAND == b, :].sum(axis=-2)
    return out


def onset_rolls(hits, T: int, sr: int = SR) -> np.ndarray:
    """打点の表 [10, コマ]: 種類ごとの、打点のコマ（1）と、打点からの減衰（0.25 秒）。"""
    out = np.zeros((10, T), dtype=np.float32)
    fr = sr / HOP
    for h in hits:
        c = CLASSES.index(COARSE_OF(h.cls)) if COARSE_OF(h.cls) in CLASSES[:5] else None
        t = int(round(h.time * fr))
        if c is None or not 0 <= t < T:
            continue
        out[c, t] = 1.0
        n = np.arange(T - t)
        out[5 + c, t:] = np.exp(-n / (0.25 * fr))  # 次の打が来れば、そこで 1 に戻る（時刻の順に書く）
    return out


def COARSE_OF(cls: str) -> str:
    from drumeval.labels import to_coarse

    return to_coarse(cls)


def features(X: np.ndarray, masks: np.ndarray, names: list[str], hits) -> np.ndarray:
    """網の入力 [18, 帯域, コマ]: 混ざった音の対数の大きさ 2 通り、NMFD のマスク 6 つ（対数）、打点の表 10。"""
    P = np.abs(X) ** 2
    E = band_sum(P)
    ref = np.percentile(E.sum(axis=0), 95) + 1e-12
    lev = np.log10(E / ref + 1e-8) / 4.0 + 1.0
    peak = np.percentile(E, 98, axis=1, keepdims=True) + 1e-12
    rel = np.log10(E / peak + 1e-5) / 2.5 + 1.0
    M = np.full((6,) + E.shape, 1e-3)
    for k, n in enumerate(names):
        M[CLASSES.index(n)] = np.clip(band_sum(masks[k] * P) / (E + 1e-20), 1e-3, 1.0)
    rolls = onset_rolls(sorted(hits, key=lambda h: h.time), E.shape[1])
    return np.concatenate([lev[None], rel[None], np.log(M) / 3.45 + 1.0, np.repeat(rolls[:, None], N_BANDS, axis=1)]).astype(np.float32)


# ---- 合成 ----

def _eq(x: np.ndarray, rng, amount: float) -> np.ndarray:
    n = 2 ** int(np.ceil(np.log2(x.size + 4096)))
    f = np.fft.rfftfreq(n, 1 / SR)
    pts = np.log2(np.array([20, 80, 250, 800, 2500, 8000, 22050.0]))
    g = np.interp(np.log2(np.maximum(f, 20.0)), pts, rng.normal(0, amount, pts.size))
    return np.fft.irfft(np.fft.rfft(x, n) * 10 ** (g / 20), n)[: x.size]


def _reverb(x: np.ndarray, rng) -> np.ndarray:
    t60 = np.exp(rng.uniform(np.log(0.15), np.log(1.5)))
    n = int(min(t60, 1.2) * SR)
    ir = rng.standard_normal(n) * 10 ** (-3.0 * np.arange(n) / (t60 * SR))
    ir[: int(rng.uniform(0, 0.02) * SR)] = 0.0
    ir = _eq(ir, rng, 4.0)
    ir /= np.sqrt(np.sum(ir**2)) + 1e-12
    m = 2 ** int(np.ceil(np.log2(x.size + n)))
    return np.fft.irfft(np.fft.rfft(x, m) * np.fft.rfft(ir, m), m)[: x.size]


def _bus_gain(mix: np.ndarray, rng) -> np.ndarray:
    """混ざった音で決まる倍率（コンプと、軽い歪み）。"""
    from scipy.signal import lfilter

    g = np.ones(mix.size)
    ref = np.max(np.abs(mix)) + 1e-9
    if rng.random() < 0.6:
        rel = np.exp(-1.0 / (rng.uniform(0.03, 0.3) * SR))
        att = np.exp(-1.0 / (rng.uniform(0.001, 0.02) * SR))
        e = lfilter([1 - rel], [1, -rel], np.abs(mix) / ref)
        e = np.maximum(e, 1e-5)
        thr, ratio = rng.uniform(-35, -15), rng.uniform(1.5, 6)
        over = np.maximum(20 * np.log10(e) - thr, 0.0)
        g *= 10 ** (lfilter([1 - att], [1, -att], -over * (1 - 1 / ratio)) / 20)
    if rng.random() < 0.4:
        d = 10 ** (rng.uniform(0, 12) / 20)
        u = mix * g
        u = d * u / (np.max(np.abs(u)) + 1e-9)
        g *= np.where(np.abs(u) > 1e-4, np.tanh(u) / np.where(np.abs(u) > 1e-4, u, 1.0), 1.0)
    return g


def _one_shots(kit: str, inst: str, semis: float) -> list[np.ndarray]:
    from scipy.signal import resample

    out = []
    for t in bank(kit, inst):
        a = t.audio
        if abs(semis) > 0.05:
            a = resample(a, max(int(a.size / 2 ** (semis / 12)), 64))
        out.append(a)
    return out


def synth(rng, kits: tuple[str, ...], midi: list[Path]) -> tuple[np.ndarray, dict[str, np.ndarray], list[Hit]]:
    n = int(SECONDS * SR)
    for _ in range(50):
        hits = load_hits_midi(midi[int(rng.integers(len(midi)))])
        if not hits:
            continue
        end = max(h.time for h in hits)
        t0 = rng.uniform(0, max(end - SECONDS, 0.0))
        hits = [Hit(h.time - t0 + 0.05, h.cls, h.velocity) for h in hits if t0 <= h.time < t0 + SECONDS - 0.1 and h.cls in FINE_TO_INSTRUMENT]
        if len(hits) >= 12:
            break
    home = kits[int(rng.integers(len(kits)))]
    mixed = rng.random() < 0.6
    kit_of, semis = {}, {}
    for c in CLASSES[:5]:
        kit_of[c] = kits[int(rng.integers(len(kits)))] if mixed else home
        semis[c] = rng.uniform(-3, 3) if rng.random() < 0.7 else 0.0
    shots: dict[str, list[np.ndarray]] = {}
    parts = {c: np.zeros(n) for c in CLASSES}
    crush = rng.uniform(0.3, 1.0)  # 強さの幅を縮める割合（録音の演奏は、MIDI より強弱の幅が狭いことがある）
    ev = sorted(hits, key=lambda h: h.time)
    for k, h in enumerate(ev):
        inst = FINE_TO_INSTRUMENT[h.cls]
        c = COARSE[inst]
        if inst not in shots:
            shots[inst] = _one_shots(kit_of[c], inst, semis[c])
        pos = float(np.clip((127 - int(h.velocity or 100)) / 12.7, 0.0, 9.0))
        i = int(np.clip(round(pos + rng.uniform(-1, 1)), 0, 9))
        a = shots[inst][i]
        lv = [t.level_db for t in bank(kit_of[c], inst)]
        want = np.interp(pos * crush, np.arange(10), lv)
        g = 10 ** ((want - lv[i] + (-4.0 if h.cls == "hihat_pedal" else 0.0)) / 20)
        s = int(round(h.time * SR)) - LEAD
        m = min(a.size, n - max(s, 0))
        if c == "hihat":
            nx = next((q for q in ev[k + 1 :] if COARSE[FINE_TO_INSTRUMENT[q.cls]] == "hihat"), None)
            if nx is not None:
                m = min(m, max(int(round(nx.time * SR)) - s, 64))
        if m <= 0 or s < 0:
            continue
        seg = a[:m] * g
        if m < a.size:
            f = min(220, m)
            seg = seg.copy()
            seg[-f:] *= np.linspace(1, 0, f)
        parts[c][s : s + m] += seg
    wet = rng.random() < 0.5
    for c in CLASSES[:5]:
        x = _eq(parts[c], rng, 4.0) * 10 ** (rng.normal(0, 3.5) / 20)
        if wet:
            x = x + _reverb(x, rng) * 10 ** (rng.uniform(-30, -8) / 20)
        parts[c] = x
    mix = sum(parts[c] for c in CLASSES[:5])
    if rng.random() < 0.5:
        b = np.asarray(render_bleed(SECONDS, SR, rng), dtype=np.float64)[:n]
        b = np.pad(b, (0, n - b.size))
        parts["residual"] = b * np.sqrt(np.mean(mix**2) / (np.mean(b**2) + 1e-12)) * 10 ** (rng.uniform(-35, -10) / 20)
        mix = mix + parts["residual"]
    g = _bus_gain(mix, rng)
    g = g * 0.9 / (np.max(np.abs(mix * g)) + 1e-9)
    return mix * g, {c: p * g for c, p in parts.items()}, [Hit(h.time, h.cls, None) for h in ev]


def corrupt(hits: list[Hit], rng) -> list[Hit]:
    """採譜の誤りをまねる: 3 割の曲は正解のまま、残りは、時刻のばらつき・抜け・余分を足す。"""
    if rng.random() < 0.3:
        return hits
    miss, extra, jit = rng.uniform(0, 0.15), rng.uniform(0, 0.08), rng.uniform(0, 0.006)
    out = [Hit(max(h.time + rng.normal(0, jit), 0.0), h.cls, None) for h in hits if rng.random() >= miss]
    for _ in range(rng.binomial(len(hits), extra)):
        ref = hits[int(rng.integers(len(hits)))]
        out.append(Hit(ref.time + rng.normal(0, 0.003), ("kick", "snare", "hihat", "tom", "cymbal")[int(rng.integers(5))], None))
    return sorted(out, key=lambda h: h.time)


def stats(X: np.ndarray, S: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """誤差の計算に要る帯域ごとの表: A[帯域, コマ] = Σ w|X|²、B[種類, 帯域, コマ] = Σ w Re(X* S)。w は |X|^(POWER−2)。"""
    a = np.abs(X)
    w = np.maximum(a, a.max() * 1e-5) ** (POWER - 2.0)
    return band_sum(w * a**2), np.stack([band_sum(w * np.real(np.conj(X) * S[c])) for c in CLASSES])


def make(arg) -> str:
    fold, i, midi, out = arg
    path = out / f"{i:05d}.npz"
    if path.exists():
        return path.name
    rng = np.random.default_rng([20261223, fold, i])
    mix, parts, hits = synth(rng, FOLDS[fold], midi)
    est = corrupt(hits, rng)
    cfg = config_for(SR)
    X, masks, names = compute_masks(mix, SR, est, cfg, parts_for_hits(est))
    from scipy.signal import stft

    S = {c: stft(p, nperseg=N_FFT, noverlap=N_FFT - HOP, window="hann", padded=True, boundary="zeros")[2] for c, p in parts.items()}
    A, B = stats(X, S)
    s = A.mean() + 1e-12
    np.savez(path, x=features(X, masks, names, est).astype(np.float16), a=(A / s).astype(np.float32), b=(B / s).astype(np.float32))
    return path.name


def midi_files(split: str) -> list[Path]:
    root = DATA / "groove_midi" / "groove"
    with open(root / "info.csv", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == split and r["beat_type"] == "beat" and float(r["duration"]) > 8.0]
    return [root / r["midi_filename"] for r in rows]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--split", default="train")
    a = ap.parse_args()
    out = WORK / "masknet" / f"fold{a.fold}_{a.split}"
    out.mkdir(parents=True, exist_ok=True)
    for k in FOLDS[a.fold]:
        for inst in INSTRUMENTS:
            bank(k, inst)
    t0 = time.time()
    midi = midi_files(a.split)
    assert not any("eval_session" in str(m) for m in midi) or a.split == "test"
    done = pmap(make, [(a.fold, i, midi, out) for i in range(a.start, a.start + a.n)])
    print(f"fold {a.fold} {a.split}: {len(done)} 本（演奏 {len(midi)} 個から）、{time.time() - t0:.0f} 秒")
