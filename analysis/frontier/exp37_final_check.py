#!/usr/bin/env python3
"""実験 37: 区分 A で聞く形（守り・代表・音の大きさまで入れた、最後の形）を、正解のある標本で確かめる。

直しは、混ざった音の「耳」を下げるように選ぶので、「耳」が下がるだけでは、確かめにならない。実験 19・23・26 が、2026-12-25 の形で確かめたことを、最後の形と、
本作業の試し（72 音 ＋ 音色）で、測り直す。StemGMD の 12 曲（採譜モデルの知らない、生音のキット。種類ごとの単独の録音がある）:

- 1 つだけ鳴らした音が、本当の単独の録音に近いか。余計な音（ほかの太鼓）が付いていないか（`exp23_solo.solo`）
- MIDI に書いた強さが、本当の大きさから外れていないか（`exp26_levels.errors`）
- 直しに一度も使っていない、別の種類の物差しでも、元に近いか（`exp19_unused.unused`）

    FRONTIER_MODEL=…/crnn_egmd_v7.onnx python frontier/exp37_final_check.py [--seconds 60] [--workers 2] [--read]

形の作り方は、実験 29 と同じ関数（`exp29_whole.form`）。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from frontier.common import WORK, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp19_unused import NAMES, unused  # noqa: E402
from frontier.exp23_solo import CLASSES, solo  # noqa: E402
from frontier.exp26_levels import errors, played  # noqa: E402
from frontier.exp29_whole import form  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402

FORMS = ("いま", "72＋音色", "①＋守り", "代表＋①②③＋守り", "大きさ＋代表＋①②③＋守り")
JA = {"kick": "キック", "snare": "スネア", "hihat": "ハイハット"}


def one(arg):
    d, seconds, model = arg
    s = load_song("stemgmd", Path(d), seconds)
    raw = transcribe_onnx(s.x, s.sr, model)
    a = analyze(s.x, s.sr, hits=raw)
    rows, ys = {}, {}
    for name in FORMS:
        hs, kit, _, _ = form(name, s.x, s.sr, raw, a.parts, a.sep_stats)
        rows[name] = {"単独": solo(s, hs, kit, raw), "強さ": {c: [e for e, _ in v] for c, v in errors(s.truth, s.parts, played(hs, kit), s.sr).items()}}
        ys[name] = render_midi(hs, kit, duration=s.duration)
    for name, v in unused(s.x, s.sr, ys, model).items():
        rows[name]["物差し"] = v
    return s.id, rows


def report(res) -> None:
    head = lambda *c: "| 形 | " + " | ".join(c) + " |\n" + "|---" * (len(c) + 1) + "|"  # noqa: E731
    print(f"{len(res)} 曲\n\n1 つだけ鳴らした音と、本当の単独の録音（かっこは、いまより良い曲）\n" + head(*(f"{JA[c]} {k}" for c in CLASSES for k in ("距離", "多い分", "大きさの誤差 dB"))))
    for f in FORMS:
        row = []
        for c in CLASSES:
            q = [(r[f]["単独"][c], r["いま"]["単独"][c]) for _, r in res if c in r[f]["単独"] and c in r["いま"]["単独"]]
            row += [f"{np.mean([a[k] for a, _ in q]):.{n}f}" + ("" if f == "いま" else f"（{sum(a[k] < b[k] - 1e-9 for a, b in q)}／{len(q)}）") for k, n in (("距離", 3), ("多い分", 3), ("大きさ", 2))]
        print(f"| {f} | " + " | ".join(row) + " |")
    print("\nMIDI の強さが、本当の大きさから外れた打（3 dB 超／6 dB 超。かっこは、いまより減った曲・増えた曲）\n"
          + head(*(f"{JA[c]}（{sum(len(r['いま']['強さ'].get(c, [])) for _, r in res)} 打）" for c in CLASSES), "真ん中の打の外れ dB"))
    n = lambda v, lim: int(np.sum(np.abs(v) > lim))  # noqa: E731
    for f in FORMS:
        row = []
        for c in CLASSES:
            v = np.concatenate([r[f]["強さ"][c] for _, r in res if c in r[f]["強さ"]])
            own = [(n(r[f]["強さ"][c], 3), n(r["いま"]["強さ"][c], 3)) for _, r in res if c in r[f]["強さ"] and c in r["いま"]["強さ"]]
            row.append(f"{n(v, 3)}／{n(v, 6)}" + ("" if f == "いま" else f"（{sum(a < b for a, b in own)}・{sum(a > b for a, b in own)}）"))
        mid = [np.median(np.abs(np.concatenate([r[f]["強さ"][c] for _, r in res if c in r[f]["強さ"]]))) for c in CLASSES]
        print(f"| {f} | " + " | ".join(row) + " | " + "・".join(f"{m:.2f}" for m in mid) + " |")
    print("\n直しに使っていない物差し（どれも 0 が「同じ」。かっこは、いまより良い曲）\n| 物差し | " + " | ".join(FORMS) + " |\n" + "|---" * (len(FORMS) + 1) + "|")
    for k, name in NAMES.items():
        v = {f: np.array([r[f]["物差し"][k] for _, r in res]) for f in FORMS}
        print(f"| {name} | " + " | ".join(f"{v[f].mean():.3f}" + ("" if f == "いま" else f"（{(v[f] < v['いま']).sum()}／{len(res)}）") for f in FORMS) + " |")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--read", action="store_true", help="書いてある結果を読んで、表だけを出す")
    a = ap.parse_args()
    model = os.environ["FRONTIER_MODEL"]
    note = WORK / "results" / f"exp37_{Path(model).stem}_{a.seconds:g}.json"
    if a.read:
        res = json.loads(note.read_text(encoding="utf-8"))
    else:
        songs = list_song_dirs(("stemgmd",))
        res = pmap(one, [(str(d), a.seconds, model) for _, d in songs[: a.limit or None]], workers=a.workers)
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(json.dumps(res, ensure_ascii=False, default=float), encoding="utf-8")
    report(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
