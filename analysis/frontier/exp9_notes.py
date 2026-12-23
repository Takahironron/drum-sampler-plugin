#!/usr/bin/env python3
"""実験 9: 同じ種類の打を、音色で奏法（別のノート）に自動で分けて鳴らす。

いまのキット（種類ごと 24 音を、強さだけで選ぶ）と、同じ数の音を奏法ごとの列に分けたキットを、MIDI だけで鳴らして比べる。
各打のノートは、切り出したときの分け方から始めて、聞こえの差が減るように、強さと一緒に選び直す。

正解の細かい種類（開いた／閉じたハイハット、タムの高さ、クラッシュとライド）がある曲では、分け方がそれに合うか（調整ランド指数。0 ＝ でたらめ、1 ＝ 一致）も見る。

    python frontier/exp9_notes.py [egmdci,egmd,stemgmd] [oracle,v6]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap, read_label_offset, read_start_override, truth_hits_in_window  # noqa: E402
from frontier.earrender import EarRenderer, Item, base_class  # noqa: E402
from frontier.exp6_refit import STAY, STEPS, refit_levels  # noqa: E402
from frontier.exp7_all import refit  # noqa: E402
from frontier.exp8_select import choose, fit  # noqa: E402
from frontier.kits import build, measure  # noqa: E402
from frontier.notes import build_kit_by_notes, render_notes, split_segments  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.extract import level_for_velocity, render_midi  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit, load_hits, to_coarse  # noqa: E402


def rand_index(a, b) -> float:
    """調整ランド指数（2 つの分け方の一致。偶然なら 0）。"""
    a, b = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    T = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(T, (a, b), 1)
    c2 = lambda v: float((v * (v - 1) / 2).sum())  # noqa: E731
    s, sa, sb, n = c2(T), c2(T.sum(axis=1)), c2(T.sum(axis=0)), c2(np.array([len(a)]))
    e, m = sa * sb / n, 0.5 * (sa + sb)
    return 1.0 if m == e else (s - e) / (m - e)


def fine_truth(d: Path, x_size: int, sr: int) -> list[Hit]:
    start = read_start_override(d) or 0.0
    p = next(q for q in (d / "hits.csv", d / "hits.mid") if q.exists())
    return truth_hits_in_window(load_hits(p), start, x_size / sr, read_label_offset(d))


def refit_notes(R: EarRenderer, passes: int = 3, stay: float = STAY) -> None:
    """強さとノートを一緒に選び直す（`exp6_refit.refit_levels` に、ノートの入れ替えを足した形）。"""
    items = sorted((i for l in R.items.values() for i in l if i.on), key=lambda i: i.time)
    start = {id(i): i.level for i in items}
    for r in range(passes):
        n = 0
        for it in items:
            s0 = start[id(it)]
            others = [c for c in R.pools if base_class(c) == base_class(it.cls) and c != it.cls]
            opts = [(True, float(np.clip(it.level + d, s0 - 9.0, s0 + 9.0))) for d in STEPS if d] + [(True, it.level, c) for c in others]
            _, _, g = R.try_options(it, opts, lambda v, s0=s0: stay * ((v - s0) / 6.0) ** 2)
            n += g > 0
        if n < 0.02 * len(items):
            break


def fit_notes(x, sr, b, total: int = 24, sounds: bool = True, seed: int = 0):
    """`build` の結果 → 奏法に分けたキットで、強さ・ノート（・音）を選び直したもの。返り値: (打, キット, 分け方の記録)。"""
    names, info = split_segments(b.segments, sr, seed=seed)
    kit = build_kit_by_notes(b.segments, names, sr, total)
    at = {(s.cls, round(s.time, 6)): names[i] for i, s in enumerate(b.segments)}
    R = EarRenderer(x, kit, sr)
    items = []
    for h in b.hits:
        if h.cls not in b.kit.level_range:
            continue
        n = at.get((h.cls, round(h.time, 6)), h.cls)
        if n not in R.pools:
            n = next((c for c in R.pools if base_class(c) == h.cls), None)
        if n is not None:
            items.append(Item(n, h.time, level_for_velocity(h.velocity, b.kit.level_range[h.cls])))
    R.load(items)
    refit_notes(R)
    if sounds:
        segs = [type(s)(**{**s.__dict__, "cls": names[i]}) for i, s in enumerate(b.segments)]
        rng = np.random.default_rng(seed)
        for _ in range(2):
            kit, n = choose(R, kit, segs, rng)
            refit_notes(R)
            if n == 0:
                break
        R.kit = kit
    hs, k = R.result()
    return hs, k, info


def one(arg):
    corpus, d, modes = arg
    s = load_song(corpus, d)
    fine = fine_truth(d, s.x.size, s.sr)
    rows, agree = {}, {}
    for mode in modes:
        a = base_analysis(s, mode)
        b = build(a.parts, a.sep_stats, s.truth if mode == "oracle" else [Hit(h.time, h.cls, None) for h in a.hits], s.sr)
        rows[f"{mode}:今"] = measure(s.x, render_midi(b.hits, b.kit, duration=s.duration), s.sr)
        rows[f"{mode}:強さ"] = measure(s.x, render_midi(*refit(s.x, s.sr, b.hits, b.kit), duration=s.duration), s.sr)
        hs, k, _ = fit(s.x, s.sr, b.hits, b.kit, b.segments)
        rows[f"{mode}:強さ＋音"] = measure(s.x, render_midi(hs, k, duration=s.duration), s.sr)
        for label, sounds in (("奏法", False), ("奏法＋音", True)):
            t0 = time.time()
            hs, k, info = fit_notes(s.x, s.sr, b, sounds=sounds)
            rows[f"{mode}:{label}"] = {**measure(s.x, render_notes(hs, k, s.duration), s.sr), "秒": time.time() - t0}
            for c in COARSE_CLASSES:
                pairs = []
                for f in (q for q in fine if to_coarse(q.cls) == c):
                    near = min((h for h in hs if base_class(h.cls) == c), key=lambda h: abs(h.time - f.time), default=None)
                    if near is not None and abs(near.time - f.time) < 0.03:
                        pairs.append((f.cls, near.cls))
                kinds = {q for q, _ in pairs if sum(p == q for p, _ in pairs) >= 4}
                pairs = [p for p in pairs if p[0] in kinds]
                if pairs:
                    agree[f"{mode}:{label}", c] = {"正解の種類": len(kinds), "ノート": len({n for _, n in pairs}), "打": len(pairs),
                                                  "一致": rand_index(*zip(*pairs)) if len(kinds) > 1 else None,
                                                  "表": {f"{p}/{n}": sum(q == (p, n) for q in pairs) for p, n in set(pairs)}}
    return corpus, s.id, rows, {"|".join(k): v for k, v in agree.items()}


if __name__ == "__main__":
    t0 = time.time()
    corpora = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("egmdci", "egmd", "stemgmd")
    modes = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("oracle", "v6")
    res = pmap(one, [(c, d, modes) for c, d in list_song_dirs(corpora)])
    (WORK / "results" / f"exp9_notes_{'_'.join(corpora)}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    for c in corpora:
        rs = [r[2] for r in res if r[0] == c]
        print(f"== {c}（{len(rs)} 曲、{time.time() - t0:.0f} 秒）")
        for k in rs[0]:
            ref = k.rsplit(":", 1)[0] + ":強さ＋音"
            print(f"{k:16s} " + " ".join(f"{m} {np.mean([r[k][m] for r in rs]):.4f}" for m in ("聞こえ", "足りない", "多い", "抜け", "余分", "stft"))
                  + f" | 強さ＋音 より良い曲 聞こえ {sum(r[k]['聞こえ'] < r[ref]['聞こえ'] - 1e-6 for r in rs)}・STFT {sum(r[k]['stft'] < r[ref]['stft'] - 1e-6 for r in rs)}"
                  + (f" | {np.mean([r[k]['秒'] for r in rs]):.0f} 秒" if "秒" in rs[0][k] else ""), flush=True)
        for mode in modes:
            for q in COARSE_CLASSES:
                v = [r[3].get(f"{mode}:奏法|{q}") for r in res if r[0] == c]
                v = [u for u in v if u]
                m = [u for u in v if u["一致"] is not None]
                if v:
                    print(f"  {mode} {q}: 分けた曲 {sum(u['ノート'] > 1 for u in v)}/{len(v)}。正解も 2 種類以上の曲 {len(m)}"
                          + (f"、一致 {np.mean([u['一致'] for u in m]):.2f}（{', '.join(f'{u["一致"]:.2f}' for u in m)}）" if m else "")
                          + f"。正解が 1 種類なのに分けた曲 {sum(u['ノート'] > 1 and u['一致'] is None for u in v)}")
