#!/usr/bin/env python3
"""実験 30: 人が打点を付けた、本物のドラムの録音（MDB Drums++、23 曲）で、採譜モデルの F を測る。

E-GMD・StemGMD の標本は、どれも学習データと同じ系統の音。こちらは、学習と関係の無い録音で、正解の打点を人が付けてある。

    python frontier/exp30_mdb.py --fetch                                                   # はじめに 1 回（116 MB）
    python frontier/exp30_mdb.py v6=…/crnn_egmd_v6.onnx v7=…/crnn_egmd_v7.onnx [v6c=…/crnn_egmd_v6.onnx@peak:-1]
    python frontier/exp30_mdb.py v6=… v7=… --stems <分離し直したステムの所>                     # <曲の名前>/drums.wav。正解は、同じものを使う

**CC BY-NC-SA 4.0 ＝ 非商用。採点にだけ使う（学習にも、しきい値を選ぶのにも使わない）。コミットしない。**
元の MDB Drums は Southall ほか（ISMIR 2017、MedleyDB の一部）、`++` はその打点の付け直し（Hugging Face の xavriley/MDBDrumsPlusPlus）。

採点はプロジェクトと同じ（`drumeval.transcription_scores`、±50 ms、粗い 5 種類）。打をまとめた F は、全曲の当たり・正解・出した打の数を足してから出す。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from frontier.common import DATA, pmap  # noqa: E402

import numpy as np  # noqa: E402

from drumeval import transcription_scores  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit, load_hits_midi, to_coarse  # noqa: E402

HOME = DATA / "mdb"
REPO = "https://huggingface.co/datasets/xavriley/MDBDrumsPlusPlus"
LATE = {"Disco": 1.73}  # 配布物の MIDI が、音より、この秒数だけ遅い（キックの 113／119 打、スネアの 147／147 打が、このずれで合う。ほかの曲は 20 ms 以内）
JAZZ = ("Bebop", "CoolJazz", "FreeJazz", "FunkJazz", "FusionJazz", "LatinJazz", "ModalJazz", "SwingJazz")


def fetch() -> None:
    import urllib.request

    HOME.mkdir(parents=True, exist_ok=True)
    get = lambda path: urllib.request.urlopen(f"{REPO}/resolve/main/{path}", timeout=120).read()  # noqa: E731
    (HOME / "metadata.csv").write_bytes(get("metadata.csv"))
    for r in csv.DictReader((HOME / "metadata.csv").open(encoding="utf-8")):
        for path in (r["audio_path"], r["midi_path"]):
            out = HOME / Path(path).name
            if not out.exists():
                out.write_bytes(get(path))
    print(f"{HOME} に置いた")


def songs() -> list[tuple[str, Path, list[Hit]]]:
    out = []
    for r in csv.DictReader((HOME / "metadata.csv").open(encoding="utf-8")):
        name = r["track_id"].split("_", 1)[1]
        ref = [Hit(h.time - LATE.get(name, 0.0), h.cls, h.velocity) for h in load_hits_midi(HOME / Path(r["midi_path"]).name, channel=None)]
        out.append((name, HOME / Path(r["audio_path"]).name, ref))
    return out


def one(arg):
    import soundfile as sf

    name, wav, ref, models = arg
    x, sr = sf.read(str(wav), dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    ref = [h for h in ref if 0.0 <= h.time < x.size / sr]
    return name, ref, {m: transcribe_onnx(x, sr, path, input_level=level) for m, path, level in models}


def tally(rows, m) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """種類ごとの (当たり, 正解, 出した打) の合計と、曲ごとの F。"""
    tot, per = {c: np.zeros(3) for c in COARSE_CLASSES}, []
    for _, ref, est in rows:
        a = np.zeros(3)
        for c, s in transcription_scores(ref, est[m]).items():
            v = np.array([round(s.recall * s.n_ref), s.n_ref, s.n_est])
            tot[c] += v
            a += v
        per.append(f_of(a))
    return tot, np.array(per)


def f_of(t) -> float:
    return float(2 * t[0] / max(t[1] + t[2], 1))


def where(rows, m, cls: str, other: str) -> int:
    """`cls` の余分な打のうち、その位置（±50 ms）の正解が `other`（と、ほかの種類）で、`cls` でないものの数。"""
    import mir_eval

    n = 0
    for _, ref, est in rows:
        a, b = (np.array(sorted(h.time for h in hs if to_coarse(h.cls) == cls)) for hs in (ref, est[m]))
        hit = {j for _, j in mir_eval.util.match_events(a, b, 0.05)} if a.size and b.size else set()
        o = np.array([h.time for h in ref if to_coarse(h.cls) == other])
        n += sum(1 for j, t in enumerate(b) if j not in hit and o.size and np.min(np.abs(o - t)) <= 0.05)
    return n


def report(res, names) -> None:
    from scipy.stats import binomtest

    for title, rows in (("全部", res), ("ジャズを除く", [r for r in res if r[0] not in JAZZ]), ("ジャズ", [r for r in res if r[0] in JAZZ])):
        if not rows:
            continue
        print(f"\n### {title}（{len(rows)} 曲）\n\n| モデル | 打をまとめた F | 適合 | 再現 | 曲の平均 | " + " | ".join(COARSE_CLASSES) + " | キックの位置の余分なスネア／タム | 1 つ目より良い曲 |\n" + "|---" * 12 + "|")
        first = None
        for m in names:
            tot, per = tally(rows, m)
            T = sum(tot.values())
            first = per if first is None else first
            w, k = int((per > first + 1e-9).sum()), int((np.abs(per - first) > 1e-9).sum())
            print(f"| {m} | {f_of(T):.3f} | {T[0] / max(T[2], 1):.3f} | {T[0] / T[1]:.3f} | {per.mean():.3f} | " + " | ".join(f"{f_of(tot[c]):.3f}" for c in COARSE_CLASSES)
                  + f" | {where(rows, m, 'snare', 'kick')}／{where(rows, m, 'tom', 'kick')} | " + (f"{w}／{k}（p {binomtest(w, k).pvalue:.3f}）" if k else "—") + " |")
        print("\n正解の打: " + "、".join(f"{c} {n}" for c, n in Counter(to_coarse(h.cls) for _, ref, _ in rows for h in ref).most_common()))
    print("\n| 曲 | " + " | ".join(names) + " |\n" + "|---" * (len(names) + 1) + "|")
    V = {m: tally(res, m)[1] for m in names}
    for i, r in enumerate(res):
        print(f"| {r[0]} | " + " | ".join(f"{V[m][i]:.3f}" for m in names) + " |")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("models", nargs="*", help="名前=モデル.onnx[@入力の音量]")
    ap.add_argument("--fetch", action="store_true")
    ap.add_argument("--stems", type=Path, default=None, help="同じ曲を分離し直したステム（<曲の名前>/drums.wav）で測る")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=Path, default=None, help="打点を書く JSON")
    a = ap.parse_args()
    if a.fetch:
        fetch()
    if not a.models:
        return 0
    models = []
    for m in a.models:
        name, _, rest = m.partition("=")
        path, _, level = rest.partition("@")
        if not Path(path).exists():
            ap.error(f"モデルが無い: {path or m}")
        models.append((name, path, level or None))
    rows = [(n, a.stems / n / "drums.wav" if a.stems else w, ref, models) for n, w, ref in songs()]
    res = pmap(one, [r for r in rows if r[1].exists()], workers=a.workers)
    report(res, [m for m, *_ in models])
    if a.out:
        a.out.write_text(json.dumps([[n, [(h.time, h.cls) for h in ref], {m: [(h.time, h.cls, h.velocity) for h in e] for m, e in est.items()}] for n, ref, est in res]), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
