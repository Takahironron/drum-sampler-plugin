"""同じ種類の打を、音色で「奏法」（別のノート）に自動で分ける（実験用。学習も、細かい種類の採譜も要らない）。

いまのキットは、種類ごとに 24 音を 1 列に並べ、MIDI の強さだけで選ぶ。だから、閉じたハイハットと開いたハイハット、高いタムと低いタム、
クラッシュとライドが同じ列に混ざり、強さが近いだけの別の太鼓が鳴る。MIDI のノート番号は種類ごとに 1 つでなくてよいので、
曲の中の音を音色で分けて、別のノートにする。名前は "hihat~1" の形（`earrender.base_class` で元の種類に戻る）。
"""

from __future__ import annotations

import numpy as np

from drumeval.extract import (
    CHOKE_CLASSES, CHOKE_FADE_SEC, MAX_BOOST_DB, SAMPLE_LEAD_SEC, Kit, Segment, build_kit_by_level, confident_segments, level_for_velocity,
)
from drumeval.labels import Hit

from .earrender import base_class
from .percept import EarConfig, band_centers, excitation, frame_sec, specific_loudness, temporal_window

WINDOWS = ((0.0, 0.02), (0.02, 0.05), (0.05, 0.10), (0.10, 0.17), (0.17, 0.30))
MAX_NOTES = {"kick": 2, "snare": 3, "hihat": 3, "tom": 4, "cymbal": 4}
# General MIDI の打楽器の表にある、種類ごとのノートの数: 35・36／37・38・40／42・44・46／41・43・45・47・48・50／49・51・52・53・55・57・59
GM_NOTES = {"kick": 2, "snare": 3, "hihat": 3, "tom": 6, "cymbal": 7}


def timbre(audio: np.ndarray, sr: int, cfg: EarConfig = EarConfig()) -> np.ndarray:
    """音色のベクトル [時間の窓, 帯域]: ピークをそろえた音の、窓ごとの大きさ（聞こえのモデル）。音が途中で終わる窓は NaN。"""
    a = np.asarray(audio, dtype=float)
    a = a / (np.max(np.abs(a)) + 1e-9)
    ref = 10 ** (100.0 / 10)  # ピーク 1 の音を、大きめの音圧で聞いたことにする（最小可聴値に隠れないように）
    n = int(WINDOWS[-1][1] * sr) + 1
    e = temporal_window(excitation(np.pad(a[:n], (0, max(n - a.size, 0) + 512)), sr, cfg) * ref, cfg)
    loud = specific_loudness(e, sr, cfg)
    dt = frame_sec(cfg, sr)
    out = np.full((len(WINDOWS), loud.shape[0]), np.nan)
    for k, (t0, t1) in enumerate(WINDOWS):
        if (t1 + SAMPLE_LEAD_SEC) * sr <= a.size or k == 0:
            i, j = int(round((t0 + SAMPLE_LEAD_SEC) / dt)), int(round((t1 + SAMPLE_LEAD_SEC) / dt))
            out[k] = loud[:, i : max(j, i + 1)].mean(axis=1)
    return out


def _kmeans(X: np.ndarray, k: int, rng: np.random.Generator, tries: int = 6, rounds: int = 40) -> tuple[np.ndarray, float]:
    best = None
    for _ in range(tries):
        c = [X[rng.integers(len(X))]]
        for _ in range(1, k):  # k-means++ の置き方
            d = np.min([((X - q) ** 2).sum(axis=1) for q in c], axis=0)
            c.append(X[rng.choice(len(X), p=d / d.sum())] if d.sum() > 0 else X[rng.integers(len(X))])
        C = np.array(c)
        for _ in range(rounds):
            D = ((X[:, None] - C[None]) ** 2).sum(axis=2)
            lab = D.argmin(axis=1)
            new = np.array([X[lab == j].mean(axis=0) if np.any(lab == j) else C[j] for j in range(k)])
            if np.allclose(new, C):
                break
            C = new
        cost = float(((X - C[lab]) ** 2).sum())
        if best is None or cost < best[1]:
            best = (lab, cost)
    return best


def _silhouette(X: np.ndarray, lab: np.ndarray) -> float:
    D = np.sqrt(((X[:, None] - X[None]) ** 2).sum(axis=2))
    s = []
    for i in range(len(X)):
        same = lab == lab[i]
        if same.sum() < 2:
            s.append(0.0)
            continue
        a = D[i, same].sum() / (same.sum() - 1)
        b = min(D[i, lab == j].mean() for j in set(lab.tolist()) if j != lab[i])
        s.append((b - a) / max(a, b))
    return float(np.mean(s))


def split_segments(segments: list[Segment], sr: int, max_notes: dict[str, int] | None = None, min_score: float = 0.25, min_size: int = 4,
                   seed: int = 0, force: bool = False) -> tuple[dict[int, str], dict]:
    """切り出した音を、種類ごとに奏法へ分ける。返り値: (音の番号（`segments` の順）→ 名前, 種類ごとの記録)。

    分ける数は、まとまりの良さ（シルエット係数）で決める。`force` なら、まとまりに関わらず `max_notes` の数に分ける（音の数が足りなければ、その分だけ少なく）。
    """
    limit = {**MAX_NOTES, **(max_notes or {})}
    if force:
        min_score, min_size = -2.0, 2
    names: dict[int, str] = {}
    info: dict[str, dict] = {}
    rng = np.random.default_rng(seed)
    for c in dict.fromkeys(s.cls for s in segments):
        idx = [i for i, s in enumerate(segments) if s.cls == c]
        ok = {id(s) for s in confident_segments([segments[i] for i in idx])}
        good = [i for i in idx if id(segments[i]) in ok]
        for i in idx:
            names[i] = c
        if len(good) < 2 * min_size or limit.get(c, 1) < 2:
            continue
        V = np.array([timbre(segments[i].audio, sr) for i in good])  # [打, 窓, 帯域]
        lv = np.array([20 * np.log10(np.max(np.abs(segments[i].audio)) + 1e-9) for i in good])
        for k in range(V.shape[1]):  # 途切れて分からない窓は、その種類の真ん中の値に
            v = V[:, k]
            v[np.isnan(v[:, 0])] = np.nanmedian(v, axis=0) if np.any(~np.isnan(v[:, 0])) else 0.0
        X = V.reshape(len(V), -1)
        X = X - X.mean(axis=0)
        U, S, _ = np.linalg.svd(X, full_matrices=False)
        X = (U * S)[:, : min(6, U.shape[1])]
        z = lv - lv.mean()
        best = (min_score, 1, np.zeros(len(X), int), X)
        score = {}
        top = min(limit[c], len(X) // min_size)
        for k in range(top if force else 2, top + 1):
            Y = X
            lab, _ = _kmeans(X, k, rng)
            for _ in range(3):
                # 強さで動く分（強く叩くと明るくなる）を引く。傾きは、まとまりの中だけで測る（奏法の違いと、強さの偶然の相関を混ぜない）
                zc, Xc = z.copy(), X.copy()
                for j in range(k):
                    m = lab == j
                    if m.any():
                        zc[m] -= z[m].mean()
                        Xc[m] -= X[m].mean(axis=0)
                Y = X - z[:, None] * ((zc[:, None] * Xc).sum(axis=0) / (np.sum(zc**2) + 1e-6 * len(z)))[None]
                new, _ = _kmeans(Y, k, rng)
                done = np.array_equal(new, lab)
                lab = new
                if done:
                    break
            if np.min(np.bincount(lab, minlength=k)) < (1 if force else min_size):
                continue
            score[k] = _silhouette(Y, lab)
            if score[k] > best[0]:
                best = (score[k], k, lab, Y)
        _, k, lab, X = best
        info[c] = {"ノート": k, "まとまりの良さ": score}
        if k > 1:
            order = np.argsort(-np.bincount(lab, minlength=k))  # 打の多い順に 0, 1, …
            rank = {int(o): r for r, o in enumerate(order)}
            C = np.array([X[lab == int(o)].mean(axis=0) for o in order])
            for i, l in zip(good, lab):
                names[i] = f"{c}~{rank[int(l)]}"
            for i in idx:  # 確からしさの低い音は、一番多いノートに入れておく（後で、聞こえの差で選び直す）
                if i not in good:
                    names[i] = f"{c}~0"
            info[c]["中心"] = C
    return names, info


def build_kit_by_notes(segments: list[Segment], names: dict[int, str], sr: int, total: int = 24, least: int = 4) -> Kit:
    """奏法ごとの列を持つキット。種類ごとの音の数の合計は `total`（打の数に比例して分ける。1 列に最低 `least` 音）。"""
    parts, norm, ranges = {}, {}, {}
    count: dict[str, int] = {}
    for n in names.values():
        count[n] = count.get(n, 0) + 1
    for n in count:
        c = base_class(n)
        k = sum(v for m, v in count.items() if base_class(m) == c)
        size = total if n == c else max(int(round(total * count[n] / k)), least)
        segs = [s for i, s in enumerate(segments) if names[i] == n]
        kit = build_kit_by_level(segs, sr, n_per_class=size)
        if c in kit.parts:
            parts[n], norm[n] = kit.parts[c], kit.feat_norm[c]
            ranges[n] = kit.level_range.get(c)
    return Kit(sr, parts, norm, {k: v for k, v in ranges.items() if v is not None})


def render_notes(hits: list[Hit], kit: Kit, duration: float) -> np.ndarray:
    """`extract.render_midi` と同じ鳴らし方を、奏法に分けたキットで。止め合いは種類で見る（開いたハイハットは、閉じた打で止まる）。
    奏法に分けたタムだけは、同じノートの次の打でだけ止める（高さの違う太鼓は止め合わない）。分けていなければ `render_midi` と同じ音。"""
    sr, n = kit.sr, int(duration * kit.sr)
    out = np.zeros(n)
    split = {base_class(c) for c in kit.parts if "~" in c}
    order = sorted((i for i in range(len(hits)) if hits[i].cls in kit.parts), key=lambda i: hits[i].time)
    group = lambda c: c if base_class(c) == "tom" and "tom" in split else base_class(c)  # noqa: E731
    pos = {i: int(round(hits[i].time * sr)) for i in order}
    nxt, last = {}, {}
    for i in order:
        g = group(hits[i].cls)
        if g in last:
            nxt[last[g]] = pos[i]
        last[g] = i
    fade = max(int(CHOKE_FADE_SEC * sr), 1)
    ramp = 1.0 - np.arange(fade) / fade
    lead = int(round(SAMPLE_LEAD_SEC * sr))
    pools = {c: sorted(((s, p) for s, p, _ in kit.all_samples(c)), key=lambda t: t[1]) for c in kit.parts}
    for i in order:
        h = hits[i]
        pool = pools[h.cls]
        peaks = np.array([p for _, p in pool])
        target = level_for_velocity(h.velocity, kit.level_range[h.cls])
        s, pk = pool[int(np.argsort(np.abs(peaks - target), kind="stable")[0])]
        seg = s * 10 ** (min(target - pk, MAX_BOOST_DB) / 20)
        if base_class(h.cls) in CHOKE_CLASSES and i in nxt:
            stop = nxt[i] - pos[i] + lead
            if stop < seg.size:
                k = min(fade, seg.size - stop)
                seg[stop : stop + k] *= ramp[:k]
                seg = seg[: stop + k]
        start = pos[i] - lead
        skip, start = max(-start, 0), max(start, 0)
        m = min(seg.size - skip, n - start)
        if m > 0:
            out[start : start + m] += seg[skip : skip + m]
    return out
