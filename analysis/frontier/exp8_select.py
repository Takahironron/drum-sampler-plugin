#!/usr/bin/env python3
"""実験 8: キットの音（種類ごと 24 音）を、混ざった音の聞こえの差が減るように選び直す（合成による分析のキット版）。

いまの選び方（`build_kit_by_level`）は、音量の区分ごとに「音色が真ん中に近い音」を選ぶ。その音が、実際に使われる打の場所で元の音に合うかは見ていない。
ここでは、キットの席 1 つずつについて、音量の近い別の打の音に入れ替えてみて、その席の音が鳴る全部の場所の聞こえの差が減るなら、入れ替える。
席の音量（ピーク）は変えないので、MIDI の約束（強さ → 音の選び方）はそのまま。強さの選び直し（実験 6）と交互に回す。

    python frontier/exp8_select.py [stemgmd,egmdci] [oracle,v6]
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.earrender import SUB, EarRenderer, Item, base_class  # noqa: E402
from frontier.exp6_refit import refit_levels  # noqa: E402
from frontier.kits import build, measure  # noqa: E402
from frontier.percept import excitation, temporal_window  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.extract import Kit, Layer, confident_segments, level_for_velocity, render_midi  # noqa: E402
from drumeval.labels import Hit  # noqa: E402


def pattern(R: EarRenderer, audio: np.ndarray, max_sec: float = 2.0) -> list[np.ndarray]:
    """`EarRenderer` の中と同じ、音 1 つの帯域ごとのパワーの型（位置のずらし `SUB` 通り）。"""
    hop = int(round(R.dt * R.sr))
    s = audio[: int(max_sec * R.sr)]
    return [temporal_window(excitation(np.concatenate([np.zeros(o * hop // SUB), s, np.zeros(hop * 8)]), R.sr, R.cfg), R.cfg) * R.ref for o in range(SUB)]


def spans(R: EarRenderer, places: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """(始まり, 長さ) の並び → 重なりをまとめたコマの区間。"""
    out: list[list[int]] = []
    for a, n in sorted(places):
        a, b = max(a - 1, 0), min(a + n + 1, R.T)
        if b - a < 2:
            continue
        if out and a <= out[-1][1] + 2 * R.pad + 2:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [(a, b) for a, b in out]


def choose(R: EarRenderer, kit: Kit, segments, rng: np.random.Generator, tries: int = 10, near_db: float = 3.0) -> tuple[Kit, int]:
    """席を 1 つずつ見て、入れ替えて良くなれば入れ替える。`R` には、いまの打（強さつき）が読み込んであること。返り値: (新しいキット, 入れ替えた数)。"""
    parts, swapped = {}, 0
    for c, layers in kit.parts.items():
        assert len(layers) == 1
        old = layers[0]
        order = sorted(range(len(old.samples)), key=lambda j: old.peaks_db[j])
        new = Layer(old.vel_lo, old.vel_hi, [old.samples[j] for j in order], [old.source_times[j] for j in order], [old.peaks_db[j] for j in order],
                    [old.features[j] for j in order], [old.confidences[j] for j in order])
        pool = [s for s in confident_segments([s for s in segments if s.cls == c]) if s.audio.size > int(0.02 * R.sr)]
        peak = np.array([20 * np.log10(np.max(np.abs(s.audio)) + 1e-9) for s in pool])
        cache: dict[int, list[np.ndarray]] = {}
        on = [i for i in R.items.get(base_class(c), []) if i.on]
        use: dict[int, list[tuple[Item, float | None]]] = {}
        for k, it in enumerate(on):
            if it.cls != c:
                continue
            j = int(np.argsort(np.abs(R.pools[c] - it.level), kind="stable")[0])
            use.setdefault(j, []).append((it, on[k + 1].time if k + 1 < len(on) else None))
        for j, hits in use.items():
            p = R.pools[c][j]
            taken = {round(t, 6) for t in new.source_times}
            near = [i for i in np.flatnonzero(np.abs(peak - p) <= near_db) if round(pool[i].time, 6) not in taken]
            own = [i for i in near if any(abs(pool[i].time - it.time) < 0.02 for it, _ in hits)]
            rest = [i for i in near if i not in own]
            rng.shuffle(own)
            rng.shuffle(rest)
            cand = (own + rest)[:tries]
            if not cand:
                continue
            before = [R.contribution(it, stop) for it, stop in hits]
            keep = R.pat[c][j]
            best = (1e-7, None, None)
            for i in cand:
                g = 10 ** ((p - peak[i]) / 20)
                if i not in cache:
                    cache[i] = pattern(R, pool[i].audio)
                R.pat[c][j] = [P * g * g for P in cache[i]]
                after = [R.contribution(it, stop) for it, stop in hits]
                gain = 0.0
                for a, b in spans(R, [(f0, max(P.shape[1], Q.shape[1])) for (f0, P), (_, Q) in zip(before, after)]):
                    lo, hi = max(a - R.pad - 1, 0), min(b + R.pad + 1, R.T)
                    E = R.E[:, lo:hi].copy()
                    for (f0, P), (f1, Q) in zip(before, after):
                        R._add(E, lo, f0, P, -1.0)
                        R._add(E, lo, f1, Q, 1.0)
                    gain += R.distance(a, b) - R.distance(a, b, E)
                if gain > best[0]:
                    best = (gain, i, g)
            R.pat[c][j] = keep
            if best[1] is not None:
                i, g = best[1], best[2]
                for f0, P in before:
                    R._add(R.E, 0, f0, P, -1.0)
                R.pat[c][j] = [P * g * g for P in cache[i]]
                for it, stop in hits:
                    R._add(R.E, 0, *R.contribution(it, stop), 1.0)
                new.samples[j], new.source_times[j], new.confidences[j] = pool[i].audio * g, pool[i].time, pool[i].confidence
                swapped += 1
        parts[c] = [new]
    return Kit(kit.sr, parts, kit.feat_norm, kit.level_range), swapped


def fit(x, sr, hits, kit, segments, rounds: int = 2, tries: int = 10, seed: int = 0):
    """強さ → 音 → 強さ → … の順に選び直す。返り値: (打, キット, 入れ替えた数)。"""
    R = EarRenderer(x, kit, sr)
    R.load([Item(h.cls, h.time, level_for_velocity(h.velocity, kit.level_range[h.cls])) for h in hits if h.cls in kit.parts])
    rng, total = np.random.default_rng(seed), 0
    refit_levels(R)
    for _ in range(rounds):
        kit, n = choose(R, kit, segments, rng, tries)
        total += n
        refit_levels(R)
        if n == 0:
            break
    R.kit = kit
    hs, k = R.result()
    return hs, k, total


def one(arg):
    corpus, d, modes = arg
    s = load_song(corpus, d)
    from frontier.exp7_all import refit

    rows = {}
    for mode in modes:
        a = base_analysis(s, mode)
        b = build(a.parts, a.sep_stats, s.truth if mode == "oracle" else [Hit(h.time, h.cls, None) for h in a.hits], s.sr)
        rows[f"{mode}:今"] = measure(s.x, render_midi(b.hits, b.kit, duration=s.duration), s.sr)
        rows[f"{mode}:強さ"] = measure(s.x, render_midi(*refit(s.x, s.sr, b.hits, b.kit), duration=s.duration), s.sr)
        t0 = time.time()
        hs, k, n = fit(s.x, s.sr, b.hits, b.kit, b.segments)
        rows[f"{mode}:強さ＋音"] = {**measure(s.x, render_midi(hs, k, duration=s.duration), s.sr), "入れ替え": n, "秒": time.time() - t0}
    return corpus, s.id, rows


if __name__ == "__main__":
    t0 = time.time()
    corpora = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("stemgmd", "egmdci")
    modes = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("oracle", "v6")
    res = pmap(one, [(c, d, modes) for c, d in list_song_dirs(corpora)])
    (WORK / "results" / "exp8_select.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    for c in corpora:
        rs = [r[2] for r in res if r[0] == c]
        print(f"== {c}（{len(rs)} 曲、{time.time() - t0:.0f} 秒）")
        for k in rs[0]:
            ref = k.rsplit(":", 1)[0] + (":強さ" if k.endswith("音") else ":今")
            print(f"{k:16s} " + " ".join(f"{m} {np.mean([r[k][m] for r in rs]):.4f}" for m in ("聞こえ", "足りない", "多い", "抜け", "余分", "stft"))
                  + f" | {ref} より良い曲 聞こえ {sum(r[k]['聞こえ'] < r[ref]['聞こえ'] - 1e-6 for r in rs)}・STFT {sum(r[k]['stft'] < r[ref]['stft'] - 1e-6 for r in rs)}"
                  + (f" | 入れ替え {np.mean([r[k]['入れ替え'] for r in rs]):.0f}、{np.mean([r[k]['秒'] for r in rs]):.0f} 秒" if "秒" in rs[0][k] else ""), flush=True)
