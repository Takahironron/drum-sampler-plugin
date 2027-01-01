#!/usr/bin/env python3
"""実験 38: キットの音に付いてきた「ほかの音」を、くり返しを手がかりに抑えると、単独の録音に近づくか（`clean.py`）。

    FRONTIER_MODEL=…/crnn_egmd_v7.onnx python frontier/exp38_clean.py sounds [--bleed -18] [--seconds 60]     # キットの音 1 つずつを、本当の単独の録音の同じ所と比べる
    FRONTIER_MODEL=…/crnn_egmd_v7.onnx python frontier/exp38_clean.py play [--bleed -18]                      # キットで鳴らして、混ざった音と、1 つだけ鳴らした音を測る

StemGMD の 12 曲（種類ごとの単独の録音がある）。--bleed で、ほかの楽器（ベース、ギター、鍵盤、声。自作の合成音 `drumeval/bleed.py`）を、ドラムに対してその大きさ（dB）で混ぜた音を解析する。
比べる相手は、いつも、混ぜる前の単独の録音。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from frontier.clean import clean_kit  # noqa: E402
from frontier.common import WORK, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.cover import cover_kit  # noqa: E402
from frontier.energy import keep_energy, with_sounds  # noqa: E402
from frontier.exp12_final import ear  # noqa: E402
from frontier.exp23_solo import CLASSES, solo  # noqa: E402
from frontier.exp2_kit import add_bleed  # noqa: E402
from frontier.exp6_refit import KEEP  # noqa: E402
from frontier.final import ordered  # noqa: E402
from frontier.guard import fit_guarded  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.percept import compare  # noqa: E402
from frontier.spread import items_of  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import cut_segments_from_parts, render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402

JA = {"kick": "キック", "snare": "スネア", "hihat": "ハイハット", "tom": "タム", "cymbal": "シンバル"}


def strip(sounds: list[np.ndarray], sr: int) -> np.ndarray:
    """音を、0.1 秒ずつあけて 1 列に並べる。"""
    gap = np.zeros(int(0.1 * sr))
    return np.concatenate([v for s in sounds for v in (np.asarray(s, np.float64), gap)])


def prepare(arg):
    d, seconds, bleed = arg
    s = load_song("stemgmd", Path(d), seconds)
    x = s.x if bleed is None else add_bleed(s.x, s.sr, bleed, zlib.crc32(s.id.encode()))
    raw = transcribe_onnx(x, s.sr, os.environ["FRONTIER_MODEL"])
    return s, x, raw, analyze(x, s.sr, hits=raw)


def sounds(arg):
    """{形: {種類: [距離, 足りない, 多い, 余分, 音の数, [音ごとの、減ったエネルギー dB か None]]}}"""
    s, x, raw, a = prepare(arg)
    sr, out = s.sr, {}
    b = build(a.parts, a.sep_stats, raw, sr, kit_size=int(np.clip(round(0.4 * s.duration), 48, 127)))
    up = with_sounds(b, keep_energy(a.parts, sr), sr)
    true = {(q.cls, round(q.time, 6)): q.audio for q in cut_segments_from_parts({c: (s.parts[c], sr) for c in {q.cls for q in b.segments} if c in s.parts}, b.hits)}
    kit, note = clean_kit(up.kit, up.segments)
    for name, k in zip(SOUNDS, (b.kit, up.kit, kit)):
        out[name] = {}
        for c, layers in k.parts.items():
            got = [(true.get((c, round(t, 6))), y) for l in layers for t, y in zip(l.source_times, l.samples)]
            got = [(t, y) for t, y in got if t is not None and np.max(np.abs(t)) > 1e-4]  # 本当に鳴っていた打だけ（採譜の余分な打は除く）
            if len(got) >= 5:
                r = compare(strip([t for t, _ in got], sr), strip([y for _, y in got], sr), sr, gain="none")
                out[name][c] = [r["loudness"], r["less"], r["more"], r["extra"], len(got), list(note[c].values())]
    return s.id, out


def play(arg):
    """{形: {"耳"・"stft"（解析したステムとの差）, "にじみの無い元": 同じものを、ほかの楽器を混ぜる前のドラムと, "単独": 実験 23 と同じ}}。

    「→ くり返し」は、音も、強さと段の表も選び終えた後で、きれいにする（打も、鳴る音の選びも、前と同じ）。「くり返し → 直し」は、代表を選んだ後、強さと段の表を選ぶ前に。"""
    s, x, raw, a = prepare(arg)
    sr, n, parts = s.sr, int(np.clip(round(0.4 * s.duration), 48, 127)), keep_energy(a.parts, s.sr)
    now = build(a.parts, a.sep_stats, raw, sr)
    b = with_sounds(build(a.parts, a.sep_stats, raw, sr, kit_size=n), parts, sr)
    kit = ordered(cover_kit(b, x, sr, n))
    tidy, audio = clean_kit(kit, b.segments)[0], {c: v for c, v in parts.items() if c != "residual"}
    R, Q = (fit_guarded(x, sr, k, items_of(now.hits, k), audio, stay=KEEP) for k in (kit, tidy))
    played = (now.hits, now.kit), (now.hits, clean_kit(now.kit, now.segments)[0]), (R.result()[0], R.expanded()), (R.result()[0], R.expanded(tidy)), (Q.result()[0], Q.expanded())
    out = {}
    for name, (h, k) in zip(PLAYS, played):
        y = render_midi(h, k, duration=s.duration)
        out[name] = {**ear(x, y, sr), "にじみの無い元": ear(s.x, y, sr), "単独": solo(s, h, k, raw)}
    return s.id, out


SOUNDS = ("いま", "大きさ", "大きさ → くり返し")
PLAYS = ("いま", "いま → くり返し", "直した形", "直した形 → くり返し", "くり返し → 直した形")


def report_sounds(res) -> None:
    print("キットの音と、単独の録音の同じ所（距離 ＝ 足りない ＋ 多い、余分な立ち上がり。0 が同じ。かっこは、上の行より良い曲）\n\n| 音 | 形 | 距離 | 足りない | 多い | 余分 |\n|---|---|---|---|---|---|")
    for c, ja in JA.items():
        last = None
        for n in SOUNDS:
            v = np.array([r[1][n][c][:4] for r in res if c in r[1][n]])
            if len(v):
                better = "" if last is None else f"（{int(np.sum(v[:, 0] < last - 1e-9))}／{len(v)}）"
                print(f"| {ja}（{len(v)} 曲） | {n} | {v[:, 0].mean():.3f}{better} | {v[:, 1].mean():.3f} | {v[:, 2].mean():.3f} | {v[:, 3].mean():.3f} |")
                last = v[:, 0]
        cut = [q for r in res if c in r[1][SOUNDS[-1]] for q in r[1][SOUNDS[-1]][c][5]]
        kept = [q for q in cut if q is not None]
        if kept:
            print(f"|  | （変えた音 {len(kept)}／{len(cut)}。エネルギーの変わり 中央 {np.median(kept):+.2f} dB、下の 1 割 {np.percentile(kept, 10):+.2f} dB） |  |  |  |  |")


def report_play(res) -> None:
    print("耳と STFT は、解析したステムとの差／ほかの楽器を混ぜる前のドラムとの差\n\n| 形 | 耳 | STFT | " + " | ".join(f"{JA[c]} 距離／多い／余分" for c in CLASSES) + " |\n|---|---|---" + "|---" * len(CLASSES) + "|")
    for n in PLAYS:
        v = [r[1][n] for r in res]
        solos = [[q["単独"][c] for q in v if c in q["単独"]] for c in CLASSES]
        print(f"| {n} | " + " | ".join(f"{np.mean([q[k] for q in v]):.3f}／{np.mean([q['にじみの無い元'][k] for q in v]):.3f}" for k in ("耳", "stft")) + " | "
              + " | ".join("／".join(f"{np.mean([q[k] for q in w]):.3f}" for k in ("距離", "多い分", "余分")) for w in solos) + " |")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("sounds", "play"))
    ap.add_argument("--bleed", type=float)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--limit", type=int, default=99)
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    songs = [(str(d), a.seconds, a.bleed) for _, d in list_song_dirs(("stemgmd",))[: a.limit]]
    res = pmap(sounds if a.what == "sounds" else play, songs, a.workers)
    (WORK / "results").mkdir(parents=True, exist_ok=True)
    (WORK / "results" / f"exp38_{a.what}_{'clean' if a.bleed is None else f'{a.bleed:g}'}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"{len(res)} 曲、{a.seconds:g} 秒まで、にじみ {'なし' if a.bleed is None else f'{a.bleed:g} dB'}\n")
    (report_sounds if a.what == "sounds" else report_play)(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
