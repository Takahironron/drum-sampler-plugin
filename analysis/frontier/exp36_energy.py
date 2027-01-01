#!/usr/bin/env python3
"""実験 36: 分けた音を、大きさ（パワー）の合計が保たれるように配ると、キットで鳴らした音は良くなるか（`energy.py`。記録 2 の 8）。

    python frontier/exp36_energy.py loss <曲のフォルダが並ぶ所>     # 別の打の音どうしを足すと失われるはずの大きさ（実験 29 が置いたパートから）
    FRONTIER_MODEL=…/crnn_egmd_v7.onnx python frontier/exp36_energy.py solo [--seconds 60]     # StemGMD の 12 曲。単独の録音がある
    python frontier/exp36_energy.py same <曲のフォルダが並ぶ所>     # 同じ種類の別の打どうしで、波形がどこまでそろうか（帯域ごと）
    python frontier/exp36_energy.py cpp <曲のフォルダが並ぶ所>      # C++ の下書き（`cpp/energy.hpp`）と、Python の `louder` が同じか

- loss: 打の頭（0〜30 ms）と尾（50〜200 ms）で、パートごとのエネルギーの和 ÷ 全部を足した音のエネルギー（dB。打ごとの中央値）。0 なら、重なりが無い
- solo: 混ざった音の近さ（耳、STFT）と、楽器を 1 つだけ鳴らしたときの、単独の録音との差（大きさの誤差、聞こえの距離、元に無い音 ＝「多い分」と「余分」）、
  打の強さが、単独の録音での大きさから 3 dB を超えて外れた打（実験 26 と同じ数え方）

曲の全体での値は、実験 29（`exp29_whole.py`）の「大きさ＋…」の形で測る。
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import pickle
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from frontier.common import WORK, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.cover import cover_kit  # noqa: E402
from frontier.compare_renders import read  # noqa: E402
from frontier.energy import BAND, FLOOR, keep_energy, louder, with_sounds  # noqa: E402
from frontier.exp12_final import ear  # noqa: E402
from frontier.exp23_solo import CLASSES, solo  # noqa: E402
from frontier.exp26_levels import errors, played  # noqa: E402
from frontier.exp6_refit import KEEP  # noqa: E402
from frontier.final import ordered  # noqa: E402
from frontier.guard import fit_guarded  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.notes import render_notes  # noqa: E402
from frontier.spread import items_of  # noqa: E402

import numpy as np  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.nmfd import config_for  # noqa: E402
from drumeval.stems import find_stem  # noqa: E402

BANDS = (("150 Hz まで", None, 150.0), ("150〜800 Hz", 150.0, 800.0), ("0.8〜4 kHz", 800.0, 4000.0), ("4 kHz から上", 4000.0, None))
WHEN = (("頭", 0.0, 0.03), ("尾", 0.05, 0.2))
SHARES = (("分けたまま", 1.0, BAND), ("高い帯域だけ、1/4 まで", FLOOR, BAND), ("全部の帯域、1/4 まで", FLOOR, None), ("高い帯域だけ、√m まで", 0.0, BAND))
EDGES = (40, 150, 400, 1000, 2500, 6000, 16000)


def band_filter(lo, hi, sr):
    return butter(4, hi if lo is None else lo if hi is None else [lo, hi], "low" if lo is None else "high" if hi is None else "band", fs=sr, output="sos")


def loss(arg):
    """{帯域: {種類と頭・尾: 中央値 dB}}。"""
    keep, sr = arg
    raw, parts, stats = pickle.loads(Path(keep).read_bytes())
    hits = build(parts, stats, raw, sr).hits
    out = {}
    for name, lo, hi in BANDS:
        f = [sosfiltfilt(band_filter(lo, hi, sr), v.astype(np.float64)) for c, v in parts.items() if c != "residual"]
        total, each = (np.concatenate([[0.0], np.cumsum(v)]) for v in (sum(f) ** 2, sum(v**2 for v in f)))
        out[name] = {}
        for c in CLASSES:
            t = np.array([h.time for h in hits if h.cls == c])
            for w, a, b in WHEN:
                i, j = (np.clip(((t + q) * sr).astype(int), 0, total.size - 1) for q in (a, b))
                e, s = total[j] - total[i], each[j] - each[i]
                ok = e > 1e-9 * max(e.max(initial=0.0), 1e-20)
                if ok.sum() >= 8:
                    out[name][f"{c} {w}"] = float(np.median(10 * np.log10(s[ok] / e[ok])))
    return Path(keep).stem, out


def same(arg):
    """{種類: 帯域ごとの相関（打の組の中央値）}。大きさが ±1.5 dB の中の別の打と、打点をそろえて重ねたとき（打点の 5 ms 前から 60 ms）。"""
    keep, sr = arg
    raw, parts, stats = pickle.loads(Path(keep).read_bytes())
    b, rng, out = build(parts, stats, raw, sr), np.random.default_rng(0), {}
    w, n_fft = np.ones(int(0.065 * sr)), 4096
    w[:88], w[-800:] = np.linspace(0, 1, 88), np.linspace(1, 0, 800)
    f = np.fft.rfftfreq(n_fft, 1 / sr)
    for c in CLASSES:
        h = np.array([(q.time, l) for q, l in zip(b.hits, b.levels_db) if q.cls == c and l is not None])
        if len(h) < 20:
            continue
        pad = np.concatenate([np.zeros(w.size), parts[c].astype(np.float64), np.zeros(w.size)])
        head = lambda k: np.fft.rfft(pad[(i := int(round((h[k, 0] - 0.005) * sr)) + w.size) : i + w.size] * w, n_fft)  # noqa: E731, B023
        rows = []
        for k in rng.permutation(len(h))[:150]:
            near = np.flatnonzero((np.abs(h[:, 1] - h[k, 1]) < 1.5) & (np.arange(len(h)) != k))
            if near.size:
                P, Q = head(k), head(rng.choice(near))
                rows.append([float(np.real(np.vdot(Q[m], P[m])) / (np.linalg.norm(P[m]) * np.linalg.norm(Q[m]) + 1e-20)) for m in ((f >= lo) & (f < hi) for lo, hi in zip(EDGES, EDGES[1:]))])
        out[c] = np.median(rows, axis=0).tolist()
    return Path(keep).stem, out


def solos(arg):
    d, seconds, few, many = arg
    s = load_song("stemgmd", Path(d), seconds)
    x, sr = s.x, s.sr
    raw = transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"])
    a, rows = analyze(x, sr, hits=raw), {}

    def row(hits, kit):
        off = {c: [float(d) for d, _ in v] for c, v in errors(s.truth, s.parts, played(hits, kit), sr).items()}
        return {**ear(x, render_notes(hits, kit, s.duration), sr), "単独": solo(s, hits, kit, raw), "強さ": off}

    small, large = (build(a.parts, a.sep_stats, raw, sr, kit_size=n) for n in (few, many))
    for label, floor, band in SHARES:
        parts = a.parts if floor == 1.0 else keep_energy(a.parts, sr, floor, band)
        rows[f"{label}、いま"] = row(small.hits, with_sounds(small, parts, sr).kit)
        b = with_sounds(large, parts, sr)
        kit = ordered(cover_kit(b, x, sr, many))
        R = fit_guarded(x, sr, kit, items_of(b.hits, kit), {c: v for c, v in parts.items() if c != "residual"}, stay=KEEP)
        rows[f"{label}、直した形"] = row(R.result()[0], R.expanded())
    return s.id, rows


def cpp(song: Path, keep: Path) -> str:
    """その曲のキットの音の全部を、C++ と Python で切り出して比べる。"""
    here, cxx, tool = Path(__file__).resolve().parent / "cpp", os.environ.get("CXX", "g++"), WORK / "louder"
    fft = here.parents[2] / "plugin" / "Source" / "Analysis"
    subprocess.run([cxx, "-std=c++20", "-O3", "-Wall", "-Wextra", str(here / "louder.cpp"), f"-I{fft}", str(fft / "Fft.cpp"), "-o", str(tool)], check=True)
    import soundfile as sf

    X, sr = sf.read(str(find_stem(song)), dtype="float64", always_2d=True)
    x = X.mean(axis=1)
    sides = [None] + ([0.5 * (X[:, 0] - X[:, 1])] if X.shape[1] == 2 else [])  # 左右を平均して消えた分も戻す形（実験 39）も
    raw, parts, stats = pickle.loads(keep.read_bytes())
    cfg, n, gap, sec = config_for(sr), 0, 0.0, [0.0, 0.0]
    for side, (c, layers) in itertools.product(sides, build(parts, stats, raw, sr).kit.parts.items()):
        part = parts[c].astype(np.float64)
        first = [(max(int(round(t * sr)), 0), len(s)) for l in layers for t, s in zip(l.source_times, l.samples)]
        at = [(lo, min(lo + k, x.size)) for lo, k in first]
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            src, out = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
            src.write_bytes(struct.pack("<6q", cfg.n_fft, cfg.hop, x.size, len(at), sr, side is not None) + part.tobytes() + x.astype("<f8").tobytes() + (b"" if side is None else side.astype("<f8").tobytes()) + np.array(at, "<i8").tobytes())
            sec[0] += float(subprocess.run([str(tool), str(src), str(out)], check=True, capture_output=True, text=True).stdout)
            y = np.fromfile(out, "<f8")
        t0 = time.process_time()
        z = np.concatenate([louder(part, x, sr, lo, hi, side=side) for lo, hi in at])
        sec[1] += time.process_time() - t0
        n, gap = n + len(at), max(gap, float(np.max(np.abs(y - z))))
    return f"{song.name}: {n} 音、差の最大 {gap:.1e}、C++（{cxx}）{sec[0]:.2f} 秒、Python {sec[1]:.2f} 秒"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("loss", "same", "solo", "cpp"))
    ap.add_argument("songs", type=Path, nargs="?")
    ap.add_argument("--tag", default="v7")
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--few", type=int, default=8, help="「いま」の音の数。60 秒に 8 は、4 分の曲の 24 音ほど")
    ap.add_argument("--many", type=int, default=24, help="直した形の音の数（`try_on_stems.py --whole` と同じ、1 秒に 0.4）")
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.what == "cpp":
        for d in sorted(a.songs.iterdir()):
            if (keep := WORK / "exp29" / f"{a.tag}_{d.name}.pkl").exists():
                print(cpp(d, keep), flush=True)
        return 0
    if a.what == "same":
        keep = [WORK / "exp29" / f"{a.tag}_{d.name}.pkl" for d in sorted(a.songs.iterdir())]
        res = pmap(same, [(str(k), a.sr) for k in keep if k.exists()], workers=a.workers)
        print(f"{len(res)} 曲の中央値（いちばん小さい曲〜いちばん大きい曲）\n| 種類 | " + " | ".join(f"{lo}〜{hi} Hz" for lo, hi in zip(EDGES, EDGES[1:])) + " |\n" + "|---" * len(EDGES) + "|")
        for c in CLASSES:
            v = np.array([r[c] for _, r in res if c in r])
            print(f"| {c}（{len(v)} 曲） | " + " | ".join(f"{np.median(q):.2f}（{q.min():.2f}〜{q.max():.2f}）" for q in v.T) + " |")
    elif a.what == "loss":
        keep = [WORK / "exp29" / f"{a.tag}_{d.name}.pkl" for d in sorted(a.songs.iterdir())]
        res = pmap(loss, [(str(k), a.sr) for k in keep if k.exists()], workers=a.workers)
        keys = [f"{c} {w}" for c in CLASSES for w, _, _ in WHEN]
        print(f"{len(res)} 曲の、曲ごとの中央値の平均（いちばん大きい曲）\n| 帯域 | " + " | ".join(keys) + " |\n" + "|---" * (len(keys) + 1) + "|")
        for name, _, _ in BANDS:
            v = [[r[name][k] for _, r in res if k in r[name]] for k in keys]
            print(f"| {name} | " + " | ".join(f"{np.mean(q):+.1f}（{min(q):+.1f}）" if q else "-" for q in v) + " |")
    else:
        res = pmap(solos, [(str(d), a.seconds, a.few, a.many) for _, d in list_song_dirs(("stemgmd",))], workers=a.workers)
        print(f"{len(res)} 曲、{a.seconds:g} 秒まで\n| 形 | 耳 | STFT | " + " | ".join(f"{c}: 大きさ dB／距離／多い／余分" for c in CLASSES) + " | キックの 2 kHz より上 | 強さの外れた打 |\n" + "|---" * (len(CLASSES) + 5) + "|")
        for f in res[0][1]:
            cells = []
            for c in CLASSES:
                q = [r[f]["単独"][c] for _, r in res if c in r[f]["単独"]]
                cells.append("／".join(f"{np.mean([v[k] for v in q]):.{n}f}" for k, n in (("大きさ", 2), ("距離", 3), ("多い分", 3), ("余分", 3))) if q else "-")
            high = np.concatenate([r[f]["単独"]["kick"]["高い帯域"]["なし"] for _, r in res if "kick" in r[f]["単独"]])
            off = [np.abs([d for _, r in res for d in r[f]["強さ"].get(c, [])]) for c in CLASSES]
            print(f"| {f} | {np.mean([r[f]['耳'] for _, r in res]):.3f} | {np.mean([r[f]['stft'] for _, r in res]):.3f} | " + " | ".join(cells)
                  + f" | {np.median(high):+.1f} dB | " + "、".join(f"{c} {int(np.sum(v > 3))}／{v.size}" for c, v in zip(CLASSES, off) if v.size) + " |")
    (WORK / "results" / f"exp36_{a.what}.json").write_text(json.dumps(res, ensure_ascii=False, default=float), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
