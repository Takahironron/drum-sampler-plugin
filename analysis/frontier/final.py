"""効いた直しをまとめた形（実験用）: 打点とパート → 奏法に分けたキットと、選び直した強さ。

いまの経路（種類ごと 24 音、強さ ＝ 分けたパートのピーク）の後に、次の順で直す。どの段も、「キットを鳴らした音」と「元の音」の、聞こえの差
（`EarRenderer.distance`。`onset` があれば、立ち上がりの抜けと余分も）が減るときだけ採る。

1. 奏法に分ける（`notes.split_segments`）。音の数は、種類ごとに今と同じ
2. 強さとノートの選び直し（`exp9_notes.refit_notes`）
3. キットの音の選び直し（`exp8_select.choose`）。2 と交互に 2 回
4. 途切れた余韻を、同じ曲の別の打から継ぐ（`exp3_graft.graft`）。席ごとに、良くなるときだけ
5. キットの音の磨き直し（`polish`）。席ごとに、良くなるときだけ
"""

from __future__ import annotations

import time

import numpy as np

from drumeval.extract import Kit, level_for_velocity

from .earrender import EarRenderer, Item, base_class
from .exp3_graft import graft
from .exp8_select import choose, in_order, seat_use, swap, swap_gain
from .exp6_refit import STAY
from .exp9_notes import refit_notes
from .notes import build_kit_by_notes, split_segments
from .percept import band_centers
from .polish import apply_gain, polish

STEPS = ("奏法", "音", "継ぐ", "磨く")


def ordered(kit: Kit) -> Kit:
    """どの種類の音も、音量の順に並べた写し（席の番号を `EarRenderer` とそろえる）。"""
    return Kit(kit.sr, {c: [in_order(l) for l in layers] for c, layers in kit.parts.items()}, kit.feat_norm, kit.level_range)


def adopt(R: EarRenderer, kit: Kit, options: dict[tuple[str, int], list[np.ndarray]]) -> tuple[Kit, int]:
    """席ごとの候補の音（ピークは同じ）を、その音が鳴る全部の場所の差が減るときだけ採る。返り値: (新しいキット, 替えた数)。"""
    kit, n = ordered(kit), 0
    for c, layers in kit.parts.items():
        for j, hits in seat_use(R, c).items():
            before = [R.contribution(it, stop) for it, stop in hits]
            best = (1e-7, None, None)
            for a in options.get((c, j), []):
                pat = R.pattern(a)
                gain = swap_gain(R, c, j, hits, before, pat)
                if gain > best[0]:
                    best = (gain, a, pat)
            if best[1] is not None:
                swap(R, c, j, hits, before, best[2])
                layers[0].samples[j] = best[1]
                n += 1
    return kit, n


def with_tails(kit: Kit, segments, sr: int, seed: int = 0) -> dict[tuple[str, int], list[np.ndarray]]:
    """余韻を継いだ音の候補。"""
    k, _ = graft(kit, segments, sr, np.random.default_rng(seed))
    return {(c, j): [b] for c in kit.parts for j, (a, b) in enumerate(zip(kit.parts[c][0].samples, k.parts[c][0].samples)) if b.size != a.size}


def polished(R: EarRenderer, kit: Kit, strengths=(1.0, 0.5)) -> dict[tuple[str, int], list[np.ndarray]]:
    """磨き直した音の候補（全部の強さと、半分の強さ）。"""
    R.kit = kit
    _, info = polish(R)
    fc, out = band_centers(R.cfg, R.sr), {}
    for (c, j), G in info.items():
        a = kit.parts[c][0].samples[j]
        for s in strengths:
            y = apply_gain(a, R.sr, G**s, fc, R.dt)
            out.setdefault((c, j), []).append(y * (np.max(np.abs(a)) + 1e-12) / (np.max(np.abs(y)) + 1e-12))
    return out


def fit(x: np.ndarray, sr: int, b, steps=STEPS, onset: float = 1.0, total: int = 24, seed: int = 0, stages: dict | None = None,
        notes: dict[str, int] | None = None, stay: float = STAY):
    """`kits.build` の結果 → (打, キット, 記録)。`stages` に辞書を渡すと、段ごとの（打, キット, 秒）も入れる。

    `notes`（種類 → 数）を渡すと、奏法の数を音のまとまりで決めずに、必ずその数に分ける。
    `stay` は、強さが、測った大きさから離れる罰（`exp6_refit.STAY`。製品に入れるなら、10 倍の `KEEP`）。
    """
    t0 = time.time()
    if not any(h.cls in b.kit.level_range for h in b.hits):  # 鳴らす打が無い（無音、打が 1 つも採れなかった）
        if stages is not None:
            stages.update({k: ([], b.kit, 0.0) for k in ("強さ", *steps)})
        return [], b.kit, {}
    if "奏法" in steps:
        names, info = split_segments(b.segments, sr, notes, seed=seed, force=notes is not None)
        kit = ordered(build_kit_by_notes(b.segments, names, sr, total, 4 if notes is None else 2))
    else:
        names, info, kit = [s.cls for s in b.segments], {}, ordered(b.kit)
    segs = [type(s)(**{**s.__dict__, "cls": names[i]}) for i, s in enumerate(b.segments)]
    at = {(s.cls, round(s.time, 6)): names[i] for i, s in enumerate(b.segments)}
    R = EarRenderer(x, kit, sr, onset=onset)
    items = []
    for h in b.hits:
        if h.cls not in b.kit.level_range:
            continue
        n = at.get((h.cls, round(h.time, 6)), h.cls)
        n = n if n in R.pools else next((c for c in R.pools if base_class(c) == h.cls), None)
        if n is not None:
            items.append(Item(n, h.time, level_for_velocity(h.velocity, b.kit.level_range[h.cls])))
    R.load(items)

    def keep(label):
        R.kit = kit
        if stages is not None:
            stages[label] = (*R.result(), time.time() - t0)

    if onset:  # まず大きさだけで合わせ、それから立ち上がりも見る（はじめから両方を見ると、1 打ずつ動かす探し方が途中で止まる）
        R.onset = 0.0
        refit_notes(R, stay=stay)
        R.onset = onset
    refit_notes(R, stay=stay)
    keep("奏法" if "奏法" in steps else "強さ")
    rng = np.random.default_rng(seed)
    if "音" in steps:
        for _ in range(2):
            kit, n = choose(R, kit, segs, rng)
            info["入れ替え"] = info.get("入れ替え", 0) + n
            refit_notes(R, stay=stay)
            if n == 0:
                break
        keep("音")
    if "継ぐ" in steps:
        kit, info["継いだ"] = adopt(R, kit, with_tails(kit, segs, sr, seed))
        refit_notes(R, passes=1)
        keep("継ぐ")
    if "磨く" in steps:
        info["磨いた"] = 0
        for _ in range(2):
            kit, n = adopt(R, kit, polished(R, kit))
            info["磨いた"] += n
            refit_notes(R, passes=1)
        keep("磨く")
    R.kit = kit
    hs, k = R.result()
    return hs, k, info
