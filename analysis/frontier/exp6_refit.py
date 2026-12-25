#!/usr/bin/env python3
"""実験 6: 打の強さと、打の有無を、聞こえの差が減る方へ選び直す（合成による分析）。

- `強さ`: 打点はそのまま。各打の強さを ±6 dB の中で動かして、近くの聞こえの差が最も小さい値にする（3 回まわす）。
- `打も`: v6 の確率の低い候補（0.05 以上の山）も並べて、足す・消すも選ぶ。罰は、しきい値からの対数オッズの差に比例（`lam`）。
比べる物差しのうち、聞こえは、直しの目的そのものなので良くなって当たり前。直しに使っていない STFT の距離と、採譜の F も見る。
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.earrender import EarRenderer, Item, base_class  # noqa: E402
from frontier.exp4_threshold import match, probabilities  # noqa: E402
from frontier.kits import measure  # noqa: E402

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from drumeval.analyzer import preview  # noqa: E402
from drumeval.extract import level_for_velocity, render_midi  # noqa: E402
from drumeval.features import pick_hits  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit  # noqa: E402

STEPS = (-6.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 6.0)


FINE = (-0.5, -0.25, 0.25, 0.5)  # 刻み 1〜2 つ分。音量の近い音が並ぶキットでは、これで別の音に替わる
STAY = 1e-4  # はじめの強さから離れる罰（0 だと、打の強さが、正解の MIDI の強さから離れる種類が出る）
KEEP = 1e-3  # 製品に入れるときの罰（10 倍）。鳴らした音の近さはほとんど減らずに、MIDI の強さの正しさが、どの種類でも、いまより悪くならない（実験 26）


# 測った強さがもともと正確な種類（単独の録音との誤差が 0.2〜0.4 dB。`exp6_truth.py`）は、離れる罰を重くする
FIRM = {"kick": 1e-3, "snare": 1e-3, "tom": 1e-3, "hihat": 1e-4, "cymbal": 1e-4}


def refit_levels(R: EarRenderer, passes: int = 3, stay: float | dict[str, float] = STAY, only: set[str] | None = None, notes: bool = False) -> int:
    """強さの直し（`notes` なら、奏法に分けたノートも一緒に選び直す）。1 打ずつ、いくつかの強さを試して、差の小さいものにする。

    `stay` は、はじめの強さ（測ったピーク）から離れる罰: 6 dB で `stay`、離れた幅の 2 乗に比例（差と同じ単位 ＝ 元の大きさの和に対する割合）。
    種類ごとの表でもよい。`only` を渡すと、その種類だけ選び直す。最後に、MIDI の強さの刻みに乗せて（`EarRenderer.snap`）、その上で 1 周仕上げる。
    """
    items = sorted((i for l in R.items.values() for i in l if i.on and (only is None or base_class(i.cls) in only)), key=lambda i: i.time)
    for i in items:
        i.info.setdefault("s0", i.level)
    moved = 0

    def sweep(steps) -> int:
        n = 0
        for it in items:
            s0 = it.info["s0"]
            opts = [(True, float(np.clip(it.level + d, s0 - 9.0, s0 + 9.0))) for d in steps if d]
            if notes:
                opts += [(True, it.level, c) for c in R.pools if base_class(c) == base_class(it.cls) and c != it.cls]
            w = stay[base_class(it.cls)] if isinstance(stay, dict) else stay
            _, _, gain = R.try_options(it, opts, None if w == 0 else lambda v, s0=s0, w=w: w * ((v - s0) / 6.0) ** 2)
            n += gain > 0
        return n

    if R.grid is None:
        for _ in range(passes):
            n = sweep(STEPS)
            moved += n
            if n < 0.02 * len(items):
                break
        R.snap()
        passes = 1
    for _ in range(passes):
        n = sweep(STEPS + FINE)
        moved += n
        if n < 0.02 * len(items):
            break
    return moved


def candidates(s, a, R, lam: float, low: float = 0.05) -> list[Item]:
    """1 回目の打（消してもよい）と、確率の低い候補（足してもよい）。候補の強さは、分けたパートの、その時刻の音のピーク。"""
    prob, cfg, classes, thr = probabilities(s.x, s.sr, os.environ["FRONTIER_MODEL"])
    lg = lambda p: float(np.log(p / (1 - p)))  # noqa: E731
    weak = pick_hits(prob, cfg, classes, {c: low for c in classes})
    out = []
    for h in a.hits:
        c = classes.index(h.cls)
        i = int(round(h.time * cfg.frame_rate))
        p = float(np.clip(prob[max(i - 3, 0) : i + 4, c].max(), 1e-3, 1 - 1e-3))
        out.append(Item(h.cls, h.time, level_for_velocity(h.velocity, a.kit.level_range[h.cls]), True, lam * (lg(thr[h.cls]) - lg(p))))
    have = {c: np.array([h.time for h in a.hits if h.cls == c]) for c in classes}
    for h in weak:
        if h.cls not in a.kit.parts or h.cls not in a.parts:
            continue
        if have[h.cls].size and np.min(np.abs(have[h.cls] - h.time)) < 0.045:
            continue
        i = int(round(h.time * cfg.frame_rate))
        p = float(np.clip(prob[i, classes.index(h.cls)], 1e-3, 1 - 1e-3))
        q = a.parts[h.cls][max(int((h.time - 0.005) * s.sr), 0) : int((h.time + 0.04) * s.sr)]
        lv = 20 * np.log10(np.max(np.abs(q)) + 1e-9) if q.size else -120.0
        lo, hi = a.kit.level_range[h.cls]
        if lv < hi - 45:
            continue
        # 合わせ直した打点は、採譜の時刻より平均で少し動いている。候補も同じだけ動かす
        out.append(Item(h.cls, h.time, float(np.clip(lv, lo, hi)), False, lam * (lg(thr[h.cls]) - lg(p))))
    return out


def pairs(ref, est, tol: float = 0.05) -> list[list[int]]:
    """当たった打の組の、[正解の強さ, 推定の強さ]。"""
    from mir_eval.util import match_events

    if not ref or not est:
        return []
    return [[ref[a].velocity, est[b].velocity] for a, b in match_events(np.array([h.time for h in ref]), np.array([h.time for h in est]), tol)]


def agreement(rs, k) -> str:
    """推定した強さと、正解の MIDI の強さの、順位相関（曲ごと、種類ごとに求めて、20 打以上ある組の平均）。直しに使っていない、独立な確かめ。"""
    out = []
    for c in COARSE_CLASSES:
        v = []
        for r in rs:
            p = np.array(r[k]["強さ"][c], dtype=float)
            if len(p) >= 20 and np.std(p[:, 0]) > 0 and np.std(p[:, 1]) > 0:
                v.append(spearmanr(p[:, 0], p[:, 1]).statistic)
        if len(v) >= 3:
            out.append(f"{c[:2]} {np.mean(v):.3f}")
    return " ".join(out)


STAYS = (0.0, 1e-4, 3e-4)


def one(arg):
    corpus, d, lams = arg
    s = load_song(corpus, d)
    rows = {}

    def put(name, hits, kit, dt=0.0):
        r = measure(s.x, render_midi(hits, kit, duration=s.duration), s.sr)
        hr, _ = match(s.truth, hits)
        r["強さ"] = {c: pairs([h for h in s.truth if h.cls == c], [h for h in hits if h.cls == c]) for c in COARSE_CLASSES}
        r["数"] = {c: [sum(h.cls == c for h in s.truth), sum(h.cls == c for h in hits), sum(s.truth[i].cls == c for i in hr)] for c in COARSE_CLASSES}
        r["秒"] = dt
        rows[name] = r

    for mode in ("oracle", "v6"):
        a = base_analysis(s, mode)
        put(mode, a.hits, a.kit)
        assert np.max(np.abs(preview(a) - render_midi(a.hits, a.kit, duration=s.duration))) == 0
        t0 = time.time()
        R = EarRenderer(s.x, a.kit, s.sr)
        ready = time.time() - t0
        for stay in STAYS:
            t0 = time.time()
            R.load([Item(h.cls, h.time, level_for_velocity(h.velocity, a.kit.level_range[h.cls])) for h in a.hits if h.cls in a.kit.parts])
            if stay == STAYS[0]:
                rows[f"{mode}:近似の差"] = R.distance()
            refit_levels(R, stay=stay)
            put(f"{mode}+強さ:{stay:g}", *R.result(), ready + time.time() - t0)
        if mode == "v6":
            for lam in lams:
                t0 = time.time()
                items = candidates(s, a, R, lam)
                R.load(items)
                every = sorted(items, key=lambda i: i.time)
                start = {id(i): i.level for i in every}
                for _ in range(3):
                    n = 0
                    for it in every:
                        s0 = start[id(it)]
                        lv = [float(np.clip(it.level + d, s0 - 9.0, s0 + 9.0)) for d in (-4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)]
                        opts = [(not it.on, it.level)] + [(True, v) for v in lv]
                        _, _, g = R.try_options(it, opts, lambda v, s0=s0: STAY * ((v - s0) / 6.0) ** 2)
                        n += g > 0
                    if n < 0.02 * len(every):
                        break
                put(f"v6+打も:{lam:g}", *R.result(), time.time() - t0)
    return corpus, s.id, rows


if __name__ == "__main__":
    t0 = time.time()
    corpora = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("stemgmd", "egmdci")
    lams = tuple(float(v) for v in sys.argv[2].split(",")) if len(sys.argv) > 2 else (3e-5, 1e-4, 3e-4)
    res = pmap(one, [(c, d, lams) for c, d in list_song_dirs(corpora)])
    (WORK / "results" / "exp6_refit.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    for c in corpora:
        rs = [r[2] for r in res if r[0] == c]
        print(f"== {c}（{len(rs)} 曲、{time.time() - t0:.0f} 秒）")
        for k in rs[0]:
            if k.endswith("近似の差"):
                print(f"{k:16s} {np.mean([r[k] for r in rs]):.4f}")
                continue
            f = {}
            for q in COARSE_CLASSES:
                n = np.sum([r[k]["数"][q] for r in rs], axis=0)
                if n[0] >= 20:
                    f[q] = (2 * n[2] / max(n[0] + n[1], 1), n[2] / max(n[1], 1), n[2] / n[0])
            print(f"{k:16s} " + " ".join(f"{m} {np.mean([r[k][m] for r in rs]):.4f}" for m in ("聞こえ", "足りない", "多い", "抜け", "余分", "stft"))
                  + f" | F {np.mean([v[0] for v in f.values()]):.3f} " + " ".join(f"{q[:2]} {v[0]:.3f}({v[1]:.2f}/{v[2]:.2f})" for q, v in f.items())
                  + f" | 強さの順位相関 {agreement(rs, k)} | {np.mean([r[k]['秒'] for r in rs]):.0f} 秒", flush=True)
