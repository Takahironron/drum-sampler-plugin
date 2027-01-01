#!/usr/bin/env python3
"""実験 39: 再現は、モノラルで真ん中から鳴る。ステレオの元と比べて、それだけで、どれだけくもるか。キットの音の大きさで、どこまで戻せるか（`energy.py` の `side`）。

    FRONTIER_MODEL=…/crnn_egmd_v7.onnx python frontier/exp39_wide.py <曲のフォルダが並ぶ所> [--workers 2]     # 実験 29 を先に（パートと、直した形の打・キットを使う）
    FRONTIER_MODEL=…/crnn_egmd_v7.onnx python frontier/exp39_wide.py <StemGMD をステレオのまま取った標本> --solo   # 1 つだけ鳴らしたとき、余計な音が増えないか（`fetch_stemgmd_stereo.py`）
    python frontier/exp39_wide.py <曲のフォルダが並ぶ所> --level                                              # ステムだけを読んで、帯域ごとに小さくなる分（1 曲 1 秒。解析は要らない）

左の音の後ろに右の音をつないで測る（`stereo.joined`。音量は、左右に共通の 1 つの倍率でそろえる）。再現は、「ステレオ」と付いた形のほかはモノラルで、同じ音を両方から鳴らす。曲の真ん中の 60 秒で。
これまでの物差しは、左右を平均した元と比べていたので、この差は出なかった。「広がり」を付けた形は、キットに入れる音の中身だけが違う（打も、強さも、どの打の音を使うかも同じ）。
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from frontier.blind_page import gain_to  # noqa: E402
from frontier.common import WORK, pmap  # noqa: E402
from frontier.compare_renders import measure  # noqa: E402
from frontier.energy import keep_energy, with_sounds  # noqa: E402
from frontier.exp29_whole import KEEP_PARTS, analysed, middle  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.percept import compare  # noqa: E402
from frontier.stereo import joined  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import Kit, render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.stems import find_stem  # noqa: E402

OUT = WORK / "results" / "exp39"
EDGES = (40, 200, 1000, 4000, 10000, 16000)
FORMS = ("元をモノラルに", "元をモノラルに、広がり", "いま", "大きさ＋いま", "大きさ・広がり＋いま", "大きさ・ステレオ＋いま", "大きさ＋直した形", "大きさ・広がり＋直した形", "大きさ・ステレオ＋直した形")


def stereo(d: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    a, sr = sf.read(str(find_stem(d)), dtype="float64", always_2d=True)
    return (a if a.shape[1] > 1 else np.repeat(a, 2, axis=1))[:, :2], sr


def bands(left: np.ndarray, right: np.ndarray, sr: int) -> np.ndarray:
    """左右の平均のエネルギー（帯域ごと）。"""
    from scipy.signal import welch

    w, L = welch(left, sr, nperseg=4096)
    R = welch(right, sr, nperseg=4096)[1]
    return np.array([0.5 * (L + R)[(w >= lo) & (w < hi)].sum() for lo, hi in zip(EDGES, EDGES[1:])])


def recut(kit: Kit, old, new) -> Kit:
    """置いてある「直した形」のキット（段ごとの写し ＝ ある打の音 × 倍率）を、切り直した音で作り直す。どの打の音かは、波形から探す。"""
    parts = {}
    for c, layers in kit.parts.items():
        pool = {}
        for a, b in zip(old, new):
            if a.cls == c and a.audio.size:
                k = int(np.argmax(np.abs(a.audio)))
                pool.setdefault((a.audio.size, k), []).append((a.audio, b.audio))

        def swap(y: np.ndarray) -> np.ndarray:
            k = int(np.argmax(np.abs(y)))
            for a, b in pool.get((y.size, k), ()):  # noqa: B023
                g = y[k] / a[k]
                if np.allclose(y, g * a, atol=1e-4 * abs(y[k])):
                    return g * b
            raise ValueError(f"{c}: 元の音が見つからない（実験 29 を、いまの形で走らせ直す）")

        parts[c] = [replace(l, samples=[swap(np.asarray(y)) for y in l.samples]) for l in layers]
    return Kit(kit.sr, parts, kit.feat_norm, kit.level_range)


def one(arg):
    d, model, tag = arg
    note = OUT / f"{tag}_{d.name}.json"
    rows = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}  # 済んだ形は、置いてある結果を使う
    if all(f in rows for f in FORMS):
        return d.name, rows
    X, sr = stereo(d)
    x, side = X.mean(axis=1), 0.5 * (X[:, 0] - X[:, 1])
    raw, parts, stats = analysed(d, tag, x, sr, model, 0.0)
    parts = {c: np.asarray(v, np.float64) for c, v in parts.items()}
    hs, fixed = pickle.loads((KEEP_PARTS / f"{tag}_{d.name}_fit.pkl").read_bytes())
    now = build(parts, stats, raw, sr)
    loud = with_sounds(now, keep_energy(parts, sr), sr)
    lo, hi = middle(x, sr)
    ref, level = joined(X[lo:hi], sr), bands(X[:, 0], X[:, 1], sr)

    def put(name: str, *ys: np.ndarray) -> None:  # 1 本なら真ん中から、2 本なら左右から鳴らす
        L, R = ys[0][: x.size], ys[-1][: x.size]
        rows[name] = {**measure(ref, joined(np.stack([L[lo:hi], R[lo:hi]], axis=1), sr), sr), "帯域": (10 * np.log10(bands(L, R, sr) / level)).tolist()}

    def play(before: str, builds: list) -> None:
        for name, h, kit in ((f"{before}＋いま", now.hits, now.kit), (f"{before}＋直した形", hs, fixed)):
            if name not in rows:
                put(name, *(render_midi(h, b.kit if kit is now.kit else recut(kit, loud.segments, b.segments), duration=x.size / sr) for b in builds))

    if FORMS[0] not in rows:
        put(FORMS[0], x)
        put(FORMS[1], keep_energy({"x": x}, sr, side=side)["x"])
        put(FORMS[2], render_midi(now.hits, now.kit, duration=x.size / sr))
    play("大きさ", [loud])
    if "大きさ・広がり＋いま" not in rows:
        play("大きさ・広がり", [with_sounds(now, keep_energy(parts, sr, side=side), sr)])
    play("大きさ・ステレオ", [with_sounds(now, keep_energy(parts, sr, onto=X[:, k]), sr) for k in range(2)])
    note.parent.mkdir(parents=True, exist_ok=True)
    note.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    print(f"{d.name} 済", flush=True)
    return d.name, rows


def alone(arg):
    """種類ごとに 1 つだけ鳴らした音と、本当の単独の録音（ステレオ）の差。キットは、いまの形（24 音）のまま、音の中身だけを替える。"""
    d, model = arg
    X, sr = stereo(d)
    x, side = X.mean(axis=1), 0.5 * (X[:, 0] - X[:, 1])
    raw = transcribe_onnx(x, sr, model)
    a = analyze(x, sr, hits=raw)
    now = build(a.parts, a.sep_stats, raw, sr)
    ups = {"いま": [a.parts], "大きさ": [keep_energy(a.parts, sr)], "大きさ・広がり": [keep_energy(a.parts, sr, side=side)], "大きさ・ステレオ": [keep_energy(a.parts, sr, onto=X[:, k]) for k in range(2)]}
    rows = {}
    for name, up in ups.items():
        kits = [with_sounds(now, u, sr).kit for u in up]
        play = lambda hits: np.stack([render_midi(hits, k, duration=x.size / sr)[: x.size] for k in (kits[0], kits[-1])], axis=1)  # noqa: E731, B023
        ref, mix = joined(X, sr), joined(play(now.hits), sr)
        g, r = gain_to(ref, mix, sr), measure(ref, mix, sr)
        rows[name] = {"混ざった音": [r["ear"], r["stft"]]}
        for c in ("kick", "snare", "hihat", "tom", "cymbal"):
            f = d / f"{c}.wav"
            mine = [h for h in now.hits if h.cls == c]
            if len(mine) < 8 or not f.exists():
                continue
            import soundfile as sf

            T = sf.read(str(f), dtype="float64", always_2d=True)[0][: x.size, :2]
            q = compare(joined(T, sr), g * joined(play(mine), sr), sr, gain="none")
            rows[name][c] = [q["loudness"], q["less"], q["more"], q["extra"]]
    return d.name, rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("songs", type=Path)
    ap.add_argument("--only", default="", help="曲の名前（コンマで並べる）")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--level", action="store_true", help="ステムだけを読んで、モノラルにすると小さくなる分を出す")
    ap.add_argument("--solo", action="store_true", help="1 つだけ鳴らした音を、ステレオの単独の録音と比べる")
    a = ap.parse_args()
    dirs = [d for d in sorted(a.songs.iterdir()) if d.is_dir() and find_stem(d) is not None and (not a.only or d.name in a.only.split(","))]
    names = ["〜200 Hz", "〜1 kHz", "〜4 kHz", "〜10 kHz", "〜16 kHz"]
    if a.level:
        print("左右を平均して、真ん中から鳴らしたときに、小さくなる分（dB）\n\n| 曲 | " + " | ".join(names) + " |\n" + "|---" * (len(names) + 1) + "|")
        rows = []
        for d in dirs:
            X, sr = stereo(d)
            m = X.mean(axis=1)
            rows.append(10 * np.log10(bands(m, m, sr) / bands(X[:, 0], X[:, 1], sr)))
            print(f"| {d.name} | " + " | ".join(f"{v:.1f}" for v in rows[-1]) + " |", flush=True)
        print("| 中央値 | " + " | ".join(f"{v:.1f}" for v in np.median(rows, axis=0)) + " |\n| いちばん小さい | " + " | ".join(f"{v:.1f}" for v in np.min(rows, axis=0)) + " |")
        return 0
    model = os.environ["FRONTIER_MODEL"]
    if a.solo:
        res = pmap(alone, [(d, model) for d in dirs], a.workers)
        OUT.mkdir(parents=True, exist_ok=True)
        (OUT / "solo.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        ja = {"kick": "キック", "snare": "スネア", "hihat": "ハイハット", "tom": "タム", "cymbal": "シンバル"}
        have = {c: [r for _, r in res if c in r["いま"]] for c in ja}
        print(f"{len(res)} 曲\n\n| 形 | 混ざった音（耳／STFT） | " + " | ".join(f"{v}（{len(have[c])} 曲） 距離／足りない／多い" for c, v in ja.items()) + " |\n|---" + "|---" * (len(ja) + 1) + "|")
        for f in res[0][1]:
            both = np.mean([r[f]["混ざった音"] for _, r in res], axis=0)
            print(f"| {f} | {both[0]:.3f}／{both[1]:.3f} | " + " | ".join("／".join(f"{v:.3f}" for v in np.mean([r[f][c][:3] for r in have[c]], axis=0)) if have[c] else "—" for c in ja) + " |")
        return 0
    tag = "v7" if "v7" in Path(model).name else "v6"
    dirs = [d for d in dirs if (KEEP_PARTS / f"{tag}_{d.name}_fit.pkl").exists()]
    res = pmap(one, [(d, model, tag) for d in dirs], a.workers)
    print(f"\n{len(res)} 曲（真ん中の 60 秒。左右を別々に。かっこは、1 つ前の行より良い曲）\n\n| 形 | 耳 | STFT | 帯域ごとの大きさ（元のステレオとの差 dB。曲の中央値。" + "／".join(names) + "） |\n|---|---|---|---|")
    for i, f in enumerate(FORMS):
        v = {k: np.array([r[1][f][k] for r in res]) for k in ("ear", "stft", "帯域")}
        last = None if f in ("元をモノラルに", "いま") else res and {k: np.array([r[1][FORMS[i - 1]][k] for r in res]) for k in ("ear", "stft")}
        better = lambda k: "" if last is None else f"（{int(np.sum(v[k] < last[k] - 1e-9))}／{len(res)}）"  # noqa: E731, B023
        print(f"| {f} | {v['ear'].mean():.3f}{better('ear')} | {v['stft'].mean():.3f}{better('stft')} | " + "／".join(f"{q:+.1f}" for q in np.median(v["帯域"], axis=0)) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
