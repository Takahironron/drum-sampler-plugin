#!/usr/bin/env python3
"""実験 1-4: 物差しは、人の耳の点と合うか。分離したドラムのステムに人が点を付けた公開データ（2025 Metrics Bake-off。50 曲）で確かめる。

データ（評価にだけ使う。リポジトリには入れない）:
  評定と 3 つの分離器の音: Jaffe & Burgoyne 2025, https://zenodo.org/records/15843081（README は CC BY-NC-SA 4.0、Zenodo の欄は CC BY 4.0）
  本物のドラムと IRM1・REP1: SiSEC18-MUS 30s Excerpts, https://zenodo.org/records/1256003

点は 0〜100（隠した本物を含めて並べて聞く MUSHRA の形）。曲 × 方式ごとに、決まりを破っていない聴取者の平均を取り、物差しとの順位相関を出す。
"""
import csv
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import DATA, WORK, match_rms, pmap  # noqa: E402
from frontier.percept import compare  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.metrics import multi_resolution_stft_distance  # noqa: E402

ROOT = DATA / "bakeoff"
METHODS = ("IRM1", "REP1", "Open-UMix", "SCNet-large", "htdemucs_ft")


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def read(p: Path):
    import soundfile as sf

    x, sr = sf.read(str(p), dtype="float64", always_2d=True)
    return x, sr


def files() -> dict[tuple[str, str], Path]:
    out = {}
    for m in ("IRM1", "REP1"):
        for p in (ROOT / "sisec" / m).glob("*.wav"):
            out[p.stem, m] = p
    for p in (ROOT / "sota").rglob("*.wav"):
        parts = [norm(q) for q in p.parts]
        m = next((k for k in METHODS if any(norm(k) in q for q in parts)), None)
        if m is None or "drums" not in norm(p.name):
            continue
        t = next((r.stem for r in (ROOT / "ref").glob("*.wav") if any(r.stem in q for q in parts)), None)
        if t:
            out[t, m] = p
    return out


def one(arg):
    (track, method), path = arg
    X, sr = read(ROOT / "ref" / f"{track}.wav")
    Y, sr2 = read(Path(path))
    assert sr == sr2, (track, method, sr, sr2)
    n = min(len(X), len(Y))
    X, Y = X[:n], Y[:n]
    x, y = X.mean(axis=1), Y.mean(axis=1)
    m = multi_resolution_stft_distance(x, y)
    c = compare(x, y, sr, gain="none")
    sdr = 10 * np.log10((np.sum(X**2) + 1e-9) / (np.sum((X - Y) ** 2) + 1e-9))
    return track, method, {"stft": m["total"], "聞こえ": c["loudness"], "足りない": c["less"], "多い": c["more"], "抜け": c["missing"], "余分": c["extra"],
                           "立ち上がり": c["onset"], "−SDR": -sdr}


def ratings() -> dict[tuple[str, str], tuple[float, int]]:
    acc: dict[tuple[str, str], list[float]] = {}
    with open(ROOT / "raw.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["stem type"] != "drums" or int(float(r["violation_total"] or 0)) > 0:
                continue
            for m in METHODS:
                if r[m] not in ("", None):
                    acc.setdefault((norm(r["track"]), m), []).append(float(r[m]))
    return {k: (float(np.mean(v)), len(v)) for k, v in acc.items()}


def rank(v):
    from scipy.stats import rankdata

    return rankdata(v)


def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return float(np.corrcoef(a, b)[0, 1]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else np.nan


if __name__ == "__main__":
    t0 = time.time()
    R, F = ratings(), files()
    todo = [((t, m), str(p)) for (t, m), p in sorted(F.items()) if (t, m) in R]
    print(f"評定のある組 {len(R)}、音のある組 {len(F)}、両方 {len(todo)}", flush=True)
    res = pmap(one, todo)
    (WORK / "results" / "exp1_bakeoff.json").write_text(json.dumps([[t, m, d, *R[t, m]] for t, m, d in res], ensure_ascii=False), encoding="utf-8")
    y = np.array([R[t, m][0] for t, m, _ in res])
    print(f"{len(res)} 組（1 組あたりの聴取者 {np.mean([R[t, m][1] for t, m, _ in res]):.1f} 人）、{time.time() - t0:.0f} 秒")
    for m in METHODS:
        v = [R[t, mm][0] for t, mm, _ in res if mm == m]
        if v:
            print(f"  {m:12s} {len(v):3d} 曲、点の平均 {np.mean(v):.1f}")
    rng = np.random.default_rng(0)
    tr = np.array([t for t, _, _ in res])
    print("耳の点との順位相関（符号を反転。1 に近いほど、耳と合う）。[ ] は曲を引き直した 95% の幅。右は、曲の中での順位の一致（曲ごとの相関の平均）")
    for k in res[0][2]:
        d = np.array([r[2][k] for r in res])
        s = -corr(rank(d), rank(y))
        boot = []
        U = np.unique(tr)
        for _ in range(500):
            idx = np.concatenate([np.flatnonzero(tr == u) for u in rng.choice(U, U.size)])
            boot.append(-corr(rank(d[idx]), rank(y[idx])))
        within = np.nanmean([-corr(rank(d[tr == u]), rank(y[tr == u])) for u in U if np.sum(tr == u) >= 3])
        print(f"  {k:10s} 順位 {s:5.2f} [{np.percentile(boot, 2.5):.2f}, {np.percentile(boot, 97.5):.2f}]   直線 {-corr(d, y):5.2f}   曲の中 {within:5.2f}")
