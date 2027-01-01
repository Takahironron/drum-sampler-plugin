#!/usr/bin/env python3
"""実験 13: 採譜を、鳴らした音で確かめ直す（打の足し引きと、種類の入れ替え）。

採譜（v6）の確率と、「その打を鳴らしたときと鳴らさないときの、聞こえの差（立ち上がりの抜け・余分も）」を足して、1 打ずつ決める。
- 1 回目の打は、消してもよい。確率 0.05 以上の弱い候補は、足してもよい。罰は λ ×（しきい値の対数オッズ − 確率の対数オッズ）。λ が大きいほど、採譜のまま。
- 種類の入れ替え: 鳴っている打を消して、同じ時刻の別の種類の候補を鳴らす（1 つずつでは、間に「どちらも無い」か「両方ある」を通るので、まとめて試す）。

採点は、打をまとめた F（正解と ±50 ms）と、MIDI だけで鳴らした音の距離（強さだけ選び直した形）。

    python frontier/exp13_hits.py [stemgmd,egmdci,egmd] [1e-4,3e-4,1e-3]
    python frontier/exp13_hits.py mdb 3e-4                                  本物の録音に、人が打点を付けたもの（`exp30_mdb.py`。採点にだけ使う ＝ λ を、これで選ばない）
    python frontier/exp13_hits.py mdb:<分離し直したステムの所> 3e-4              同じ曲を、分離し直したもの
どれも、採譜モデルは `FRONTIER_MODEL`。環境変数 `FRONTIER_WORKERS` で、同時に走らせる数。
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, Song, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.earrender import EarRenderer, Item  # noqa: E402
from frontier.exp4_threshold import match, probabilities  # noqa: E402
from frontier.exp6_refit import STAY, agreement, pairs, refit_levels  # noqa: E402
from frontier.kits import build, measure  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import level_for_velocity, render_midi  # noqa: E402
from drumeval.features import pick_hits  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit, to_coarse  # noqa: E402

LEVELS = (-6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0)
RESPLIT = os.environ.get("FRONTIER_RESPLIT", "1") == "1"


def logit(p: float) -> float:
    return float(np.log(p / (1 - p)))


def candidates(x, sr, a, prob, cfg, classes, thr, lam: float, low: float = 0.05) -> list[Item]:
    """1 回目の打（鳴っている）と、弱い候補（鳴っていない）。`cost` は、採譜の確率から来る罰。候補の強さは、分けたパートの、その時刻のピーク。"""
    out = []
    usual = {c: [float(np.quantile(v, q)) for q in (0.1, 0.3, 0.5, 0.7, 0.9)] for c in a.kit.parts
             if (v := [level_for_velocity(h.velocity, a.kit.level_range[c]) for h in a.hits if h.cls == c])}
    near = lambda c, i, r: float(np.clip(prob[max(i - r, 0) : i + r + 1, c].max(), 1e-3, 1 - 1e-3))  # noqa: E731
    for h in a.hits:
        c = classes.index(h.cls)
        out.append(Item(h.cls, h.time, level_for_velocity(h.velocity, a.kit.level_range[h.cls]), True,
                        lam * (logit(thr[h.cls]) - logit(near(c, int(round(h.time * cfg.frame_rate)), 3)))))
    have = {c: np.array([h.time for h in a.hits if h.cls == c]) for c in classes}
    for h in pick_hits(prob, cfg, classes, {c: low for c in classes}):
        if h.cls not in a.kit.parts or h.cls not in a.parts or (have[h.cls].size and np.min(np.abs(have[h.cls] - h.time)) < 0.045):
            continue
        q = a.parts[h.cls][max(int((h.time - 0.005) * sr), 0) : int((h.time + 0.04) * sr)]
        lv = 20 * np.log10(np.max(np.abs(q)) + 1e-9) if q.size else -120.0
        lo, hi = a.kit.level_range[h.cls]
        if h.cls not in usual:
            continue
        it = Item(h.cls, h.time, float(np.clip(lv, lo, hi)), False, lam * (logit(thr[h.cls]) - logit(near(classes.index(h.cls), int(round(h.time * cfg.frame_rate)), 1))))
        # 1 回目に見つからなかった打の音は、別のパートか残差に入っている。測った大きさだけでなく、その種類のふつうの強さも試す
        it.info["強さ"] = sorted({it.level, *usual[h.cls]})
        out.append(it)
    return out


def value(R: EarRenderer, its: list[Item]) -> float:
    """その打たちの近くの差 ＋ 罰。"""
    a = max(int(min(i.time for i in its) / R.dt) - 2, 0)
    b = min(int(max(i.time for i in its) / R.dt) + R.window, R.T)
    return R.distance(a, b) + sum(i.cost + STAY * ((i.level - i.info["s0"]) / 6.0) ** 2 for i in its if i.on)


def decide(R: EarRenderer, items: list[Item], passes: int = 3, swap: bool = True) -> dict:
    """打の足し引き・入れ替えを、差 ＋ 罰が減る限り行う。`R` には `items` が読み込んであること。"""
    every = sorted(items, key=lambda i: i.time)
    for i in every:
        i.info.setdefault("s0", i.level)
    first = {id(i): i.on for i in every}
    for _ in range(passes):
        n = 0
        for it in every:
            s0 = it.info["s0"]
            opts = [(False, it.level)] + ([(True, float(np.clip(it.level + d, s0 - 9.0, s0 + 9.0))) for d in LEVELS] if it.on else [(True, v) for v in it.info.get("強さ", [it.level])])
            _, _, g = R.try_options(it, opts, None if "強さ" in it.info else lambda v, s0=s0: STAY * ((v - s0) / 6.0) ** 2)
            if it.on and "強さ" in it.info:
                it.info["s0"] = it.level  # 足した打は、決まった強さを、はじめの強さとみなす
            n += g > 0
        if swap:
            for it in every:
                if not it.on:
                    continue
                for ot in every:
                    if ot.on or ot.cls == it.cls or abs(ot.time - it.time) > 0.03 or not it.on:
                        continue
                    before, keep = value(R, [it, ot]), (it.level, ot.level)
                    R.apply(it, False, it.level)
                    R.try_options(ot, [(True, v) for v in ot.info.get("強さ", [ot.level])])
                    if ot.on and value(R, [it, ot]) < before - 1e-7:
                        n += 1
                        continue
                    if ot.on:
                        R.apply(ot, False, keep[1])
                    ot.level = keep[1]
                    R.apply(it, True, keep[0])
        if n < 0.02 * len(every):
            break
    return {"足した": sum(i.on and not first[id(i)] for i in every), "消した": sum(first[id(i)] and not i.on for i in every)}


def revise(x, sr, a, model, lam: float = 3e-4) -> list[Hit]:
    """1 回目の解析 `a` → 打の足し引きと入れ替えをした打点（強さは無し。パート分けからやり直して使う）。"""
    prob, cfg, classes, thr = probabilities(x, sr, model)
    R = EarRenderer(x, a.kit, sr, onset=1.0)
    R.load(candidates(x, sr, a, prob, cfg, classes, thr, lam))
    R.onset = 0.0
    refit_levels(R)
    R.onset, R.grid = 1.0, None
    decide(R, [i for l in R.items.values() for i in l])
    return [Hit(h.time, h.cls, None) for h in R.result()[0]]


def mdb_dirs(where: str) -> list[tuple[str, Path]]:
    """MDB Drums++ の曲。`where` が空なら配られた録音、そうでなければ `<where>/<曲>/drums.wav`。"""
    from frontier.exp30_mdb import songs

    F = [(n, Path(where) / n / "drums.wav" if where else w) for n, w, _ in songs()]
    return [(f"mdb{'sep' if where else ''}", w) for _, w in F if w.exists()]


def load(corpus: str, d: Path) -> Song:
    if not corpus.startswith("mdb"):
        return load_song(corpus, d)
    from frontier.compare_renders import read
    from frontier.exp30_mdb import songs

    name, ref = next((n, r) for n, w, r in songs() if d in (w, d.parent.parent / n / "drums.wav"))
    x, sr = read(d)
    return Song(f"{corpus}_{name}", corpus, d.parent, x, sr, sorted((Hit(h.time, to_coarse(h.cls), h.velocity) for h in ref if 0 <= h.time < x.size / sr), key=lambda h: h.time))


def one(arg):
    corpus, d, lams = arg
    s = load(corpus, d)
    a = base_analysis(s, Path(os.environ["FRONTIER_MODEL"]).stem.split("_")[-1])  # 「v6」「v7」
    prob, cfg, classes, thr = probabilities(s.x, s.sr, os.environ["FRONTIER_MODEL"])
    rows = {}

    def put(name, hits, kit, info=None, dt=0.0):
        r = measure(s.x, render_midi(hits, kit, duration=s.duration), s.sr)
        r["耳"] = r["聞こえ"] + r["抜け"] + r["余分"]
        hr, _ = match(s.truth, hits)
        r["数"] = {c: [sum(h.cls == c for h in s.truth), sum(h.cls == c for h in hits), sum(s.truth[i].cls == c for i in hr)] for c in COARSE_CLASSES}
        r["強さ"] = {c: pairs([h for h in s.truth if h.cls == c], [h for h in hits if h.cls == c]) for c in COARSE_CLASSES}
        rows[name] = {**r, **(info or {}), "秒": dt}

    put("今", a.hits, a.kit)
    R = EarRenderer(s.x, a.kit, s.sr, onset=1.0)
    for name, lam, low, swap in [("強さだけ", None, 0, False)] + [(f"λ{v:g}{'' if w else '（入れ替え無し）'}", v, 0.05, w) for v in lams for w in (True,)]:
        t0 = time.time()
        R.grid = None
        items = candidates(s.x, s.sr, a, prob, cfg, classes, thr, lam or 0.0, low or 0.05)
        if lam is None:
            items = [i for i in items if i.on]
        R.load(items)
        R.onset = 0.0
        refit_levels(R)
        R.onset = 1.0
        info = {}
        if lam is not None:
            R.grid = None
            info = decide(R, [i for l in R.items.values() for i in l], swap=swap)
        refit_levels(R)
        hs, kit = R.result()
        put(name, hs, kit, info, time.time() - t0)
        if lam is not None and RESPLIT:  # 決めた打で、パート分けからやり直す（足した打の音が、自分のパートに入る）
            b = again(s.x, s.sr, hs)
            Q = EarRenderer(s.x, b.kit, s.sr, onset=1.0)
            Q.load([Item(h.cls, h.time, level_for_velocity(h.velocity, b.kit.level_range[h.cls])) for h in b.hits if h.cls in b.kit.level_range])
            Q.onset = 0.0
            refit_levels(Q)
            Q.onset = 1.0
            refit_levels(Q)
            put(name + "→分け直し", *Q.result(), info, time.time() - t0)
    return corpus, s.id, rows


def again(x, sr, hits):
    """打点を決め直した後の、パート分けからキットまで。"""
    raw = [Hit(h.time, h.cls, None) for h in hits]
    a = analyze(x, sr, hits=raw)
    return build(a.parts, a.sep_stats, raw, sr)


def table(res) -> None:
    for c in dict.fromkeys(r[0] for r in res):
        rs = [r[2] for r in res if r[0] == c]
        print(f"== {c}（{len(rs)} 曲）")
        for k in rs[0]:
            n = np.sum([[r[k]["数"][q] for q in COARSE_CLASSES] for r in rs], axis=0).astype(float)
            t = n.sum(axis=0)
            cells = " ".join(f"{q[:2]} {2 * v[2] / (v[0] + v[1]):.3f}({v[2] / max(v[1], 1):.2f}/{v[2] / v[0]:.2f})" if v[0] >= 20 else f"{q[:2]} 余分{int(v[1] - v[2])}" for q, v in zip(COARSE_CLASSES, n))
            f = [2 * sum(r[k]["数"][q][2] for q in COARSE_CLASSES) / sum(r[k]["数"][q][0] + r[k]["数"][q][1] for q in COARSE_CLASSES) for r in rs]
            f0 = [2 * sum(r["今"]["数"][q][2] for q in COARSE_CLASSES) / sum(r["今"]["数"][q][0] + r["今"]["数"][q][1] for q in COARSE_CLASSES) for r in rs]
            print(f"{k:16s} 全打 F {2 * t[2] / (t[0] + t[1]):.3f}（良い曲 {sum(p > q + 1e-9 for p, q in zip(f, f0))}・悪い曲 {sum(p < q - 1e-9 for p, q in zip(f, f0))}） {cells} | "
                  + " ".join(f"{m} {np.mean([r[k][m] for r in rs]):.4f}" for m in ("耳", "聞こえ", "抜け", "余分", "stft"))
                  + (f" | 足した {np.mean([r[k]['足した'] for r in rs]):.1f} 消した {np.mean([r[k]['消した'] for r in rs]):.1f}" if "足した" in rs[0][k] else "") + f" | 強さの順位相関 {agreement(rs, k)} | {np.mean([r[k]['秒'] for r in rs]):.0f} 秒", flush=True)


if __name__ == "__main__":
    t0 = time.time()
    want = (sys.argv[1] if len(sys.argv) > 1 else "stemgmd,egmdci,egmd").split(",")
    lams = tuple(float(v) for v in sys.argv[2].split(",")) if len(sys.argv) > 2 else (1e-4, 3e-4, 1e-3)
    dirs = [q for c in want for q in (mdb_dirs(c.partition(":")[2]) if c.startswith("mdb") else list_song_dirs((c,)))][: int(sys.argv[3]) if len(sys.argv) > 3 else None]
    res = pmap(one, [(c, d, lams) for c, d in dirs], int(os.environ.get("FRONTIER_WORKERS", 4)))
    tag = "" if want[0] in ("stemgmd", "egmdci", "egmd") else f"_{dirs[0][0]}"
    (WORK / "results" / f"exp13_hits{tag}_{Path(os.environ['FRONTIER_MODEL']).stem.split('_')[-1]}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print(f"{time.time() - t0:.0f} 秒")
    table(res)
