#!/usr/bin/env python3
"""実験 17: 「強さの直し」を C++ で書いたときの、計算時間と、Python との一致（試し。製品のコードではない）。

    python frontier/exp17_cpp.py [stemgmd,egmdci] [曲の数]     30 秒ほどの標本で、Python と C++ の答えと時間を比べる
    python frontier/exp17_cpp.py --long 180                    3 分の音（標本をつないだもの）で、C++ の時間だけを測る
    どちらも、--whole を付けると、元の音・キット・打だけを渡して、全部を C++ で計算する（下）。さらに --table で、強さの段ごとの表（`spread.py`）も。--size 48 で、キットの音の数を替える
    --stay 0.001（--whole のとき）で、強さを動かしにくくする（製品に入れるときの値。`exp6_refit.KEEP`）
    --chunk 4 --threads 4（--table のとき）で、曲を 4 秒ごとに区切って、4 本のスレッドで。1 本のときと、Python と、同じ答えになる

C++ は 2 つ（g++ か clang++ でその場でビルドする）:
- `cpp/refit_bench.cpp`: Python が帯域のパワーの型までを作って渡す。C++ の時間は「1 打ずつ試す」部分だけ
- `cpp/refit_whole.cpp`: 耳の物差しも、キットの音の型も C++ で作る（`cpp/ear.hpp`。FFT は製品の `plugin/Source/Analysis/Fft.*`）。
  出てくるのは、直した MIDI の強さと、強さの範囲（`kit.level_range`）。製品に入れるときの下書き
"""
import argparse
import os
import struct
import subprocess
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song  # noqa: E402
from frontier.cover import cover_kit  # noqa: E402
from frontier.earrender import EarRenderer, Item  # noqa: E402
from frontier.exp6_refit import STAY, refit_levels  # noqa: E402
from frontier.guard import fit_guarded  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.spread import fit_spread  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import CHOKE_CLASSES, DOUBLE_SOUND_CLASSES, SAMPLE_LEAD_SEC, confident_segments, level_for_velocity, max_len_for, velocity_for_level  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402

HERE = Path(__file__).resolve().parent


FLAGS = {"速い設定": ("-O3", "-march=x86-64-v3", "-ffast-math"), "ふつうの設定": ("-O3",)}  # 後の方は、AVX2 も、計算の順の入れ替えも使わない（CMake の Release と同じ。プラグインの今のビルドに近い）


def build_tool(kind: str = "速い設定", name: str = "refit_bench") -> Path:
    cxx, fft = os.environ.get("CXX", "g++"), HERE.parents[1] / "plugin" / "Source" / "Analysis"
    src, out = HERE / "cpp" / f"{name}.cpp", WORK / f"{name}{list(FLAGS).index(kind)}_{Path(cxx).name}"
    if not out.exists() or out.stat().st_mtime < max(f.stat().st_mtime for f in (HERE / "cpp").iterdir()):
        more = [f"-I{fft}", str(fft / "Fft.cpp")] if name == "refit_whole" else []
        subprocess.run([cxx, "-std=c++20", "-pthread", *FLAGS[kind], "-Wall", "-Wextra", str(src), *more, "-o", str(out)], check=True)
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
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:  # 同時に走らせても、ファイルを取り合わないように
        src, out = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        dump(R, items, src)
        r = subprocess.run([str(tool), str(src), str(out)], check=True, capture_output=True, text=True).stdout.split()
        return np.fromfile(out, dtype="<f8"), [float(v) for v in r]


def whole(tool: Path, x, sr, a, table: bool = False, stay: float = STAY, guard: bool = False, cover: int = 0, segments: list = (),
          threads: int = 1, chunk: float = 0.0) -> tuple[np.ndarray, dict, list[float], dict]:
    """元の音・いまの解析のキット・打だけを渡して、全部を C++ で。返り値: (打ごとの強さ, 種類ごとの強さの範囲, 時間など, 段の表)。打は時刻の順。
    `cover` が n なら、キットではなく、打から切り出した音の全部（`segments`）を渡し、種類ごとに n 音を C++ で選ぶ（`cover.py`。返り値の終わりに、選んだ音の時刻を足す）。"""
    names, hits = list(a.kit.parts), sorted((h for h in a.hits if h.cls in a.kit.parts), key=lambda h: h.time)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        src, out = Path(tmp) / "in.bin", Path(tmp) / "out.bin"
        with src.open("wb") as f:
            w = lambda fmt, *v: f.write(struct.pack("<" + fmt, *v))  # noqa: E731
            w("idi", sr, SAMPLE_LEAD_SEC, cover)
            w("q", x.size)
            f.write(np.asarray(x, "<f8").tobytes())
            w("i", len(names))
            for c in names:
                if cover:  # 打の音の全部と、候補の印
                    every = [s for s in segments if s.cls == c]
                    cand = {id(s) for s in confident_segments(every)}
                    w("i2di", int(c in CHOKE_CLASSES), *a.kit.level_range[c], len(every))
                    for s in every:
                        w("didq", s.time, int(id(s) in cand), s.peak_db, len(s.audio))
                        f.write(np.asarray(s.audio, "<f8").tobytes())
                    continue
                pool = sorted(((s, p) for s, p, _ in a.kit.all_samples(c)), key=lambda t: t[1])
                w("i2di", int(c in CHOKE_CLASSES), *a.kit.level_range[c], len(pool))
                for s, p in pool:
                    w("dq", p, len(s))
                    f.write(np.asarray(s, "<f8").tobytes())
            w("i", len(hits))
            for h in hits:
                w("idi", names.index(h.cls), h.time, h.velocity)
            w("i", int(guard))
            for c in names if guard else ():
                part = np.asarray(a.parts[c], "<f8") if c in DOUBLE_SOUND_CLASSES else np.zeros(0)
                w("dq", max_len_for(c), part.size)
                f.write(part.tobytes())
        r = subprocess.run([str(tool), str(src), str(out), "table" if table else "levels", repr(stay), str(threads), repr(chunk)], check=True, capture_output=True, text=True).stdout.split()
        raw = out.read_bytes()
    v = np.frombuffer(raw, "<i4", len(hits))
    g = np.frombuffer(raw, "<f8", 2 * len(names), 4 * len(hits)).reshape(-1, 2)
    at = 4 * len(hits) + 16 * len(names)
    t = np.frombuffer(raw, "<i4", 127 * len(names), at).reshape(-1, 127) if table else []
    out = v, {c: tuple(q) for c, q in zip(names, g.tolist())}, [float(q) for q in r], dict(zip(names, t))
    if not cover:
        return out
    picked, picks = list(np.frombuffer(raw, "<i4", -1, at + 4 * 127 * len(names))), {}
    for c in names:
        every = [s for s in segments if s.cls == c]
        n = min(len(confident_segments(every)), cover)
        picks[c], picked = [every[j].time for j in picked[:n]], picked[n:]
    return *out, picks


def by_python(x, sr, a, table: bool = False, stay: float = STAY, guard: bool = False, chunk: float = 0.0) -> tuple[np.ndarray, dict, float, float, dict]:
    """`whole` と同じものを Python で。時間は（型を作る, 直す）。"""
    if table:
        t0 = time.process_time()
        items = [Item(h.cls, h.time, level_for_velocity(h.velocity, a.kit.level_range[h.cls])) for h in sorted(a.hits, key=lambda h: h.time) if h.cls in a.kit.parts]
        R = fit_guarded(x, sr, a.kit, items, a.parts, stay, chunk_sec=chunk) if guard else fit_spread(x, sr, a.kit, items, stay=stay, chunk_sec=chunk)
        return np.array([velocity_for_level(i.level, R.grid[i.cls]) for i in items]), R.grid, 0.0, time.process_time() - t0, R.table
    R, items, sec = prepare(x, sr, a)
    R.load(items)
    t0 = time.process_time()
    refit_levels(R, stay=stay)
    R.onset = 1.0
    refit_levels(R, stay=stay)
    return np.array([velocity_for_level(i.level, R.grid[i.cls]) for i in items]), R.grid, sec, time.process_time() - t0, {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sets", nargs="?", default="stemgmd,egmdci")
    ap.add_argument("limit", nargs="?", type=int, default=3)
    ap.add_argument("--long", type=float, default=0.0)
    ap.add_argument("--whole", action="store_true")
    ap.add_argument("--table", action="store_true", help="--whole で、強さの段ごとの表も作る")
    ap.add_argument("--guard", action="store_true", help="--table で、「1 回叩くと 2 つ鳴る音」と「短く鳴る音」を避ける守り（`guard.py`）も")
    ap.add_argument("--cover", action="store_true", help="--table で、キットの音も、曲の打を代表するように選び直す（`cover.py`）")
    ap.add_argument("--size", type=int, default=24, help="キットの音の数（種類ごと）")
    ap.add_argument("--stay", type=float, default=STAY, help="--whole で、強さが、測った大きさから離れる罰")
    ap.add_argument("--chunk", type=float, default=0.0, help="--table で、曲をこの秒数ごとに区切った順に直す（`spread.Spread.order`。スレッドで分けても、答えは同じ）")
    ap.add_argument("--threads", type=int, default=1, help="--chunk と一緒に、C++ のスレッドの数")
    a = ap.parse_args()
    if (a.chunk or a.threads > 1) and not (a.table and a.chunk > 3.5):
        ap.error("--threads は、--table --chunk 4（3.5 より長い秒数）と一緒に")
    if a.stay != STAY and not a.whole:
        ap.error("--stay は、--whole と一緒に")
    if a.guard and not (a.whole and a.table):
        ap.error("--guard は、--whole --table と一緒に")
    if a.cover and not (a.whole and a.table):
        ap.error("--cover は、--whole --table と一緒に")
    tools = {k: build_tool(k, "refit_whole" if a.whole else "refit_bench") for k in FLAGS}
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
        now = analyze(x, sr, hits=transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"]), kit_size=a.size)
        t1 = time.perf_counter()
        if a.whole:
            segs = build(now.parts, now.sep_stats, transcribe_onnx(x, sr, os.environ["FRONTIER_MODEL"]), sr).segments if a.cover else ()
            print(f"{x.size / sr:.0f} 秒の音、{len(now.hits)} 打。いまの解析（Python）{t1 - t0:.0f} 秒")
            for k, tool in tools.items():
                r = whole(tool, x, sr, now, a.table, a.stay, a.guard, a.size * a.cover, segs, a.threads, a.chunk)[2]
                print(f"C++（{k}）: 音を選ぶ {r[6]:.1f} 秒 ＋ 型を作る {r[2]:.1f} 秒 ＋ 直す {r[3]:.1f} 秒（CPU。壁時計で {sum(r[7:10]):.1f} 秒）、耳 {r[4]:.4f} → {r[5]:.4f}", flush=True)
            return 0
        R, items, sec = prepare(x, sr, now)
        print(f"{x.size / sr:.0f} 秒の音、{len(items)} 打。いまの解析（Python）{t1 - t0:.0f} 秒、音の型（Python）{sec:.1f} 秒")
        for k, tool in tools.items():
            lv, r = run(tool, R, items)
            print(f"C++（{k}）: 試した回数 {r[1]:.0f}、CPU {r[3]:.1f} 秒（1 回 {1e6 * r[3] / r[1]:.0f} μs）、耳 {r[5]:.5f}", flush=True)
        return 0
    for c, d in songs:
        s = load_song(c, d)
        if a.whole:
            raw = transcribe_onnx(s.x, s.sr, os.environ["FRONTIER_MODEL"]) if a.cover or a.size != 24 else None
            now = base_analysis(s, "v6") if raw is None else analyze(s.x, s.sr, hits=raw, kit_size=a.size)
            b = build(now.parts, now.sep_stats, raw, s.sr, kit_size=a.size) if a.cover else None
            t0 = time.process_time()
            kit = cover_kit(b, s.x, s.sr, a.size) if a.cover else now.kit
            sec = time.process_time() - t0
            mine, rng, t0, t1, tab = by_python(s.x, s.sr, replace(now, kit=kit), a.table, a.stay, a.guard, a.chunk)
            line = f"{s.id[:24]:24s} {mine.size:4d} 打  Python{f' 選ぶ {sec:.1f} ＋' if a.cover else ''} 型 {t0:.1f} ＋ 直す {t1:.1f} 秒"
            for k, tool in tools.items():
                v, g, r, t, *picks = whole(tool, s.x, s.sr, now, a.table, a.stay, a.guard, a.size * a.cover, b.segments if b else (), a.threads, a.chunk)
                far = max(abs(g[c][i] - rng[c][i]) for c in rng if c in {h.cls for h in now.hits} for i in (0, 1))
                same = lambda c: [round(q, 6) for q in picks[0][c]] == [round(q, 6) for q in kit.parts[c][0].source_times]  # noqa: E731
                line += (f"  | C++（{k}）{f'選ぶ {r[6]:.1f} ＋ ' if a.cover else ''}型 {r[2]:.1f} ＋ 直す {r[3]:.1f} 秒、違う打 {int(np.sum(v != mine))}"
                         + (f"、表の違う段 {sum(int(np.sum(t[c] != tab[c])) for c in tab)}" if a.table else "") + (f"、選んだ音の違う種類 {sum(not same(c) for c in kit.parts)}" if a.cover else "")
                         + f"、範囲の差 {far:.1e} dB、耳 {r[4]:.4f} → {r[5]:.4f}")
            print(line, flush=True)
            continue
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
