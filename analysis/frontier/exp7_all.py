#!/usr/bin/env python3
"""実験 7: 効いた直しを積み上げる。どれも、いまの製品の経路（NMFD → キット → MIDI だけで鳴らす）の中に入る、学習の要らない処理。

印（組み合わせて書く）:
  s  捨てていた残差の音を、そこにいるパートへ配り直す（`kits.masks_to_parts` の share=1）
  g  途切れた余韻を、同じ種類のもっと長い打から継ぐ（`exp3_graft.graft`）
  r  打の強さを、聞こえの差が減るように選び直す（`exp6_refit.refit_levels`）
  k  キットの音も、聞こえの差が減るように選び直す（`exp8_select.fit`。r を含む）。g があれば、選んだ後に継いで、強さをもう一度合わせる
打点: oracle（正解）、v6、adapt（曲ごとに最後の層を合わせた v6。`exp4_adapt.adapt`）
"""
import argparse
import json
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.earrender import EarRenderer, Item  # noqa: E402
from frontier.exp2_kit import add_bleed, split  # noqa: E402
from frontier.exp3_graft import graft  # noqa: E402
from frontier.exp4_threshold import match  # noqa: E402
from frontier.exp6_refit import refit_levels  # noqa: E402
from frontier.exp8_select import fit  # noqa: E402
from frontier.kits import build, measure  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.extract import level_for_velocity, render_midi  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit  # noqa: E402

STEPS = ("", "s", "g", "r", "sg", "sr", "gr", "sgr")


def refit(x, sr, hits, kit):
    R = EarRenderer(x, kit, sr)
    R.load([Item(h.cls, h.time, level_for_velocity(h.velocity, kit.level_range[h.cls])) for h in hits if h.cls in kit.parts])
    refit_levels(R)
    return R.result()


def adapted(x, sr, a) -> list[Hit]:
    """1 回目の解析 `a` のキットで、採譜の最後の層を合わせ直し、もう一度採譜した打点（時刻と種類）。"""
    from drumeval.features import pick_hits
    from frontier.exp4_adapt import adapt, hidden, network, sigmoid

    _, cfg, classes, thr = network()
    W, _, t = adapt(a, sr, ADAPT[0])
    H = hidden(x, sr)
    est = pick_hits(sigmoid(np.concatenate([H, np.ones((H.shape[0], 1))], axis=1) @ W.T), cfg, classes, t if ADAPT[1] else thr)
    return [Hit(h.time, h.cls, None) for h in est]


ADAPT = (300.0, True)  # 罰の強さ、しきい値も選び直すか


def one(arg):
    corpus, d, modes, steps, bleed = arg
    s = load_song(corpus, d)
    x = s.x if bleed is None else add_bleed(s.x, s.sr, bleed, zlib.crc32(s.id.encode()))  # 解析に渡す音。比べる相手は、にじみの無い元の音
    rows = {}
    for mode in modes:
        a = base_analysis(s, "oracle" if mode == "oracle" else "v6")
        hits = s.truth if mode == "oracle" else adapted(x, s.sr, a) if mode == "adapt" else [Hit(h.time, h.cls, None) for h in a.hits]
        built = {}
        for st in steps:
            t0 = time.time()
            sh = "s" in st
            if sh not in built:
                sep, stats = split(x, s.sr, hits, "base+share1" if sh else "base", a.parts)
                built[sh] = build(sep, stats, hits, s.sr)
            b = built[sh]
            hs, kit = b.hits, b.kit
            if "k" in st:
                hs, kit, _ = fit(x, s.sr, hs, kit, b.segments)
            if "g" in st:
                kit, _ = graft(kit, b.segments, s.sr, np.random.default_rng(0))
            if "r" in st or ("k" in st and "g" in st):
                hs, kit = refit(x, s.sr, hs, kit)
            r = measure(s.x, render_midi(hs, kit, duration=s.duration), s.sr)
            hr, _ = match(s.truth, hs)
            r["数"] = {c: [sum(h.cls == c for h in s.truth), sum(h.cls == c for h in hs), sum(s.truth[i].cls == c for i in hr)] for c in COARSE_CLASSES}
            r["秒"] = time.time() - t0
            rows[f"{mode}:{st or '今'}"] = r
    return corpus, s.id, rows


def table(res, corpora):
    for c in corpora:
        rs = [r[2] for r in res if r[0] == c]
        if not rs:
            continue
        print(f"== {c}（{len(rs)} 曲）")
        for k in rs[0]:
            base = k.split(":")[0] + ":今"
            f = {}
            for q in COARSE_CLASSES:
                n = np.sum([r[k]["数"][q] for r in rs], axis=0)
                if n[0] >= 20:
                    f[q] = (2 * n[2] / max(n[0] + n[1], 1), n[2] / max(n[1], 1), n[2] / n[0])
            g = lambda m: int(np.sum([r[k][m] < r[base][m] - 1e-9 for r in rs])) if base in rs[0] else 0  # noqa: E731
            print(f"{k:14s} " + " ".join(f"{m} {np.mean([r[k][m] for r in rs]):.4f}" for m in ("聞こえ", "足りない", "多い", "抜け", "余分", "stft"))
                  + f" | 良い曲 聞こえ {g('聞こえ')}/{len(rs)}・STFT {g('stft')}/{len(rs)} | F {np.mean([v[0] for v in f.values()]):.3f}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="oracle,v6")
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--corpora", default="stemgmd,egmdci")
    ap.add_argument("--bleed", type=float, default=None, help="合成のにじみを、この大きさ（dB。元の音の RMS に対して）で足した音を解析する")
    ap.add_argument("--out", default="exp7_all.json")
    a = ap.parse_args()
    t0 = time.time()
    corpora = tuple(a.corpora.split(","))
    res = pmap(one, [(c, d, a.modes.split(","), a.steps.split(","), a.bleed) for c, d in list_song_dirs(corpora)])
    (WORK / "results" / a.out).write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    table(res, corpora)
    print(f"{time.time() - t0:.0f} 秒")
