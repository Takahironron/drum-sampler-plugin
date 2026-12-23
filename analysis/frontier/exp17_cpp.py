#!/usr/bin/env python3
"""実験 17: 「強さの直し」を C++ で書いたときの、計算時間と、Python との一致（試し。製品のコードではない）。

    python frontier/exp17_cpp.py [stemgmd,egmdci] [曲の数]     30 秒ほどの標本で、Python と C++ の答えと時間を比べる
    python frontier/exp17_cpp.py --long 180                    3 分の音（標本をつないだもの）で、C++ の時間だけを測る

C++ は `cpp/refit_bench.cpp`（外のライブラリなし。g++ か clang++ でその場でビルドする）。Python が、帯域のパワーの型までを作って渡すので、
C++ の時間は「1 打ずつ試す」部分だけ。型を作る部分（キットの音 1 つにつき 5 通りの STFT）の時間は、Python の値を別に出す。
"""
import argparse
import os
import struct
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song  # noqa: E402
from frontier.earrender import EarRenderer, Item  # noqa: E402
from frontier.exp6_refit import refit_levels  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import SAMPLE_LEAD_SEC, level_for_velocity  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402

HERE = Path(__file__).resolve().parent


FLAGS = {"速い設定": ("-O3", "-march=x86-64-v3", "-ffast-math"), "ふつうの設定": ("-O2",)}  # 後の方は、AVX2 も、計算の順の入れ替えも使わない（プラグインの今のビルドに近い）


def build_tool(kind: str = "速い設定") -> Path:
    src, out = HERE / "cpp" / "refit_bench.cpp", WORK / f"refit_bench{list(FLAGS).index(kind)}"
    if not out.exists() or out.stat().st_mtime < src.stat().st_mtime:
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++20", *FLAGS[kind], "-Wall", "-Wextra", str(src), "-o", str(out)], check=True)
    return out


def dump(R: EarRenderer, items: list[Item], path: Path) -> None:
    names = list(R.pools)
    arr = lambda a, t: np.ascontiguousarray(np.asarray(a).T, dtype=t).tobytes()  # noqa: E731  行 ＝ コマ
    with path.open("wb") as f:
        w = lambda fmt, *v: f.write(struct.pack("<" + fmt, *v))  # noqa: E731
        w("6i", R.E.shape[0], R.T, R.pad, R.tol, max(int(round(R.cfg.onset_lag_sec / R.cfg.hop_sec)), 1), R.window)
        w("5d", R.dt, SAMPLE_LEAD_SEC, R.unit, R.rise_unit, R.cfg.exponent)
        f.write(R._c0.ravel().astype("<f4").tobytes() + R._c1.ravel().astype("<f4").tobytes())
        w("i", R.smooth.size)
        f.write(R.smooth.astype("<f4").tobytes())
        for a in (R.target, R.rise, R.rise_near):
            f.write(arr(a, "<f4"))
        w("i", R.release.size)
        f.write(R.release.astype("<f8").tobytes())
        w("i", len(names))
        for c in names:
            w("2i", int(c in R.choked), len(R.pools[c]))
            f.write(np.asarray(R.pools[c], "<f8").tobytes())
            for pat in R.pat[c]:
                for P in pat:
                    w("i", P.shape[1])
                    f.write(arr(P, "<f8"))
        w("i", len(items))
        for it in items:
            w("i2d", names.index(it.cls), it.time, it.level)


def prepare(x, sr, a):
    """いまの解析の結果 → (音の型を作った計算器, 打)。型を作る時間も返す。"""
    t0 = time.perf_counter()
    R = EarRenderer(x, a.kit, sr, onset=1.0)
    R.onset = 0.0  # `final.fit` と同じ: まず大きさだけ、次に立ち上がりも
    sec = time.perf_counter() - t0
    items = [Item(h.cls, h.time, level_for_velocity(h.velocity, a.kit.level_range[h.cls])) for h in a.hits if h.cls in a.kit.parts]
    return R, sorted(items, key=lambda i: i.time), sec


def run(tool: Path, R, items) -> tuple[np.ndarray, list[float]]:
    src, out = WORK / "refit_in.bin", WORK / "refit_out.bin"
    dump(R, items, src)
    r = subprocess.run([str(tool), str(src), str(out)], check=True, capture_output=True, text=True).stdout.split()
    lv = np.fromfile(out, dtype="<f8")
    src.unlink()
    out.unlink()
    return lv, [float(v) for v in r]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="?", default="stemgmd,egmdci")
    ap.add_argument("limit", nargs="?", type=int, default=3)
    ap.add_argument("--long", type=float, default=0.0)
    a = ap.parse_args()
    tools = {k: build_tool(k) for k in FLAGS}
    songs = [s for c in a.sets.split(",") for s in list_song_dirs((c,))[: a.limit]]
    if a.long:
        parts, sr, n = [], 0, 0
        for c, d in list_song_dirs(tuple(a.sets.split(","))):
            s = load_song(c, d)
            sr = sr or s.sr
            if s.sr == sr and n < a.long * sr:
                parts.append(s.x / (np.max(np.abs(s.x)) + 1e-9) * 0.9)
                n += s.x.size
        x = np.concatenate(parts)[: int(a.long * sr)]
        t0 = time.perf_counter()
        now = analyze(x, sr, hits=transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"]))
        t1 = time.perf_counter()
        R, items, sec = prepare(x, sr, now)
        print(f"{x.size / sr:.0f} 秒の音、{len(items)} 打。いまの解析（Python）{t1 - t0:.0f} 秒、音の型（Python）{sec:.1f} 秒")
        for k, tool in tools.items():
            lv, r = run(tool, R, items)
            print(f"C++（{k}）: 試した回数 {r[1]:.0f}、CPU {r[3]:.1f} 秒（1 回 {1e6 * r[3] / r[1]:.0f} μs）、耳 {r[5]:.5f}", flush=True)
        return 0
    for c, d in songs:
        s = load_song(c, d)
        R, items, sec = prepare(s.x, s.sr, base_analysis(s, "v6"))
        got = {k: run(t, R, items) for k, t in tools.items()}
        R.load(items)
        t0 = time.process_time()
        refit_levels(R)
        R.onset = 1.0
        refit_levels(R)
        py = time.process_time() - t0
        mine = np.array([i.level for i in items])
        print(f"{s.id[:24]:24s} {len(items):4d} 打  Python {py:5.1f} 秒（音の型 {sec:.1f} 秒）耳 {R.distance():.5f}" + "".join(
            f"  | C++（{k}）{r[3]:5.2f} 秒、同じ強さ {np.mean(np.abs(lv - mine) < 1e-6) * 100:.1f}%、耳 {r[5]:.5f}" for k, (lv, r) in got.items()), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
