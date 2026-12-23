#!/usr/bin/env python3
"""実験 3-2: 途切れた余韻を、同じ曲の中の、もっと長く鳴っている打から継ぐ（曲の再現での効き）。

キットの音のうち、余韻の途中で切れているもの（`tail_level_db` ≥ −35 dB）に、同じ種類の、もっと長い区間の後ろを、つなぎ目の帯域ごとの音量を
合わせて継ぐ（`tails.extend` の donor）。継いだ先でもまだ切れていれば、さらに長い打から継ぐ（3 回まで）。長い打が無ければ、そのまま。

測るもの:
- 曲全体の聞こえの距離（MIDI だけで鳴らした音と、元）
- 「穴」の所だけの過不足: 鳴らした音がその打の途中で切れて、次の同じ種類の打までの間が空く所（いまのキットで決める。どの版も同じ所で測る）
"""
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.kits import build, measure, play  # noqa: E402
from frontier.percept import EarConfig, frame_sec, loudness_maps  # noqa: E402
from frontier.tails import HOP, N_FFT, band_levels, extend  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.extract import SAMPLE_LEAD_SEC, TAIL_CUT_DB, Kit, Layer, confident_segments, level_for_velocity, max_len_for, tail_level_db  # noqa: E402

FADE = 0.010  # 切り出しの終わりのフェード


def _tail_shape(a, sr, cut):
    w = N_FFT + 3 * HOP
    return 10 * np.log10(np.mean(10 ** (band_levels(a, sr, max(cut - w, 0), cut)[0] / 10), axis=0) + 1e-14)


def decays(x: np.ndarray, y: np.ndarray, sr: int, cut: int, rise_db: float = 3.0) -> bool:
    """継いだ音 y の `cut` より後ろが、継ぐ前の音 x のつなぎ目の手前より `rise_db` を超えて大きくならないか（借りた余韻の中に、別の打が入っていないか）。"""
    w = int(0.02 * sr)
    lv = lambda a, i: float(np.mean(a[max(i, 0) : i + w] ** 2)) + 1e-14  # noqa: E731
    before = max(lv(x, cut - 2 * w), lv(x, cut - w))
    after = max((lv(y, i) for i in range(cut, max(y.size - w, cut + 1), w // 2)), default=0.0)
    return after <= before * 10 ** (rise_db / 10)


def graft(kit: Kit, segments, sr: int, rng, rounds: int = 3, tries: int = 8, skip: tuple[str, ...] = ("cymbal",)) -> tuple[Kit, dict]:
    """切れた音に余韻を継いだキットを返す。`skip` の種類は触らない（シンバルは、次の打で止めずに重ねて鳴らすので、継ぐと、
    切り出しの中にもう入っている前の打の余韻を、二重に鳴らすことになる）。"""
    parts, info = {}, {"cut": 0, "grafted": 0, "none": 0}
    for cls, layers in kit.parts.items():
        pool = confident_segments([s for s in segments if s.cls == cls])
        base = cls.split("~")[0]  # 奏法に分けたノート（"hihat~1"）は、もとの種類の決まりに従う
        limit = max_len_for(base)
        parts[cls] = []
        for l in layers:
            new = Layer(l.vel_lo, l.vel_hi, [], list(l.source_times), list(l.peaks_db), list(l.features), list(l.confidences))
            for smp in l.samples:
                a = smp
                was_cut = base not in skip and tail_level_db(a, sr) >= TAIL_CUT_DB and a.size < limit * sr - int(0.05 * sr)
                info["cut"] += was_cut
                done = 0
                for _ in range(rounds if was_cut else 0):
                    cut = a.size - int(FADE * sr) - 1
                    cand = [s for s in pool if s.audio.size > a.size + int(0.05 * sr)]
                    if not cand or cut < int(0.03 * sr):
                        break
                    A = _tail_shape(a, sr, cut)
                    w = 10 ** ((A - A.max()) / 20)
                    pk = 20 * np.log10(np.max(np.abs(a)) + 1e-9)

                    def cost(s):
                        D = _tail_shape(s.audio, sr, cut) - A
                        D = D - np.sum(w * D) / w.sum()  # 全体の音量の差は、つなぎ目で合わせるので数えない
                        return (float(np.sum(w * np.abs(D)) / w.sum()) + 0.1 * abs(s.peak_db - pk)
                                + (0.0 if tail_level_db(s.audio, sr) < TAIL_CUT_DB else 3.0) + 2.0 * max(0.0, 0.3 - (s.audio.size - a.size) / sr))

                    longer = None
                    for best in sorted(cand, key=cost)[:tries]:  # 借りた余韻の中に別の打が入っているものは、使わない
                        y = extend(a, sr, cut, best.audio.size - cut, "donor", rng, donor=best.audio)
                        if decays(a, y, sr, cut):
                            longer = y
                            break
                    if longer is None:
                        break
                    a = longer
                    done += 1
                    if tail_level_db(a, sr) < TAIL_CUT_DB:
                        break
                info["grafted"] += done > 0
                info["none"] += was_cut and done == 0
                new.samples.append(a)
            parts[cls].append(new)
    return Kit(kit.sr, parts, kit.feat_norm, kit.level_range), info


def holes(hits, kit: Kit, duration: float) -> list[tuple[str, float, float]]:
    """鳴らした音が途中で切れて、次の同じ種類の打までの間が空く所（種類, 始まり, 終わり）。50 ms 以上のものだけ。"""
    out = []
    for cls in kit.parts:
        own = sorted((h for h in hits if h.cls == cls), key=lambda h: h.time)
        pool = sorted(((s, p) for s, p, _ in kit.all_samples(cls)), key=lambda t: t[1])
        pk = np.array([p for _, p in pool])
        for i, h in enumerate(own):
            s = pool[int(np.argsort(np.abs(pk - level_for_velocity(h.velocity, kit.level_range[cls])), kind="stable")[0])][0]
            end = h.time - SAMPLE_LEAD_SEC + s.size / kit.sr
            nxt = min(own[i + 1].time if i + 1 < len(own) else duration, h.time + max_len_for(cls), duration)
            if nxt - end >= 0.05 and tail_level_db(s, kit.sr) >= TAIL_CUT_DB:
                out.append((cls, end, min(nxt, end + 0.5)))
    return out


def at_holes(x, y, sr, hs) -> tuple[float, float, float]:
    """穴の所の（差の絶対値, 足りない分, 元の大きさ）の和。"""
    _, _, a, b = loudness_maps(x, y, sr)
    m, dt = np.zeros(a.shape[1], bool), frame_sec(EarConfig(), sr)
    for _, t0, t1 in hs:
        m[int(t0 / dt) : int(t1 / dt) + 1] = True
    d = b[:, m] - a[:, m]
    return float(np.abs(d).sum()), float(np.maximum(-d, 0).sum()), float(a[:, m].sum())


def one(arg):
    corpus, d = arg
    s = load_song(corpus, d)
    a = base_analysis(s, "oracle")
    rows = {}
    todo = {"NMFD": (a.parts, a.sep_stats)}
    if s.parts:
        todo["本当のパート"] = (dict(s.parts), None)
    for k, (sep, stats) in todo.items():
        b = build(sep, stats, s.truth, s.sr)
        hs = holes(b.hits, b.kit, s.duration)
        y0, kit0 = play(b, s.duration), b.kit
        rows[k] = {"前": measure(s.x, y0, s.sr), "穴の前": at_holes(s.x, y0, s.sr, hs), "穴の数": {c: sum(h[0] == c for h in hs) for c in kit0.parts},
                   "打の数": {c: sum(h.cls == c for h in b.hits) for c in kit0.parts}, "穴の秒": sum(h[2] - h[1] for h in hs)}
        for name, skip in (("後", ("cymbal",)), ("シンバルも", ())):
            b.kit, info = graft(kit0, b.segments, s.sr, np.random.default_rng(0), skip=skip)
            y1 = play(b, s.duration)
            rows[k][name] = measure(s.x, y1, s.sr)
            rows[k][f"穴の{name}"] = at_holes(s.x, y1, s.sr, hs)
            rows[k][f"数の{name}"] = info
    return corpus, s.id, rows


if __name__ == "__main__":
    t0 = time.time()
    corpora = tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("stemgmd", "egmdci", "egmd")
    res = pmap(one, list_song_dirs(corpora))
    (WORK / "results" / "exp3_graft.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    for c in corpora:
        for k in ("NMFD", "本当のパート"):
            v = [r[2][k] for r in res if r[0] == c and k in r[2]]
            if not v:
                continue
            f = lambda w, m: np.mean([r[w][m] for r in v])  # noqa: E731
            n = {q: (sum(r["穴の数"].get(q, 0) for r in v), sum(r["打の数"].get(q, 0) for r in v)) for q in ("kick", "snare", "hihat", "tom", "cymbal")}
            print(f"== {c}・{k}（{len(v)} 曲、{time.time() - t0:.0f} 秒）")
            print("   穴になる打 " + "  ".join(f"{q} {a}/{b}" for q, (a, b) in n.items() if b) + f"   穴の長さ {sum(r['穴の秒'] for r in v):.0f} 秒")
            for w, label in (("後", "シンバル以外を継ぐ"), ("シンバルも", "シンバルも継ぐ")):
                dd = np.array([r[w]["聞こえ"] - r["前"]["聞こえ"] for r in v])
                h0, h1 = np.sum([r["穴の前"] for r in v], axis=0), np.sum([r[f"穴の{w}"] for r in v], axis=0)
                g = {q: sum(r[f"数の{w}"][q] for r in v) for q in ("cut", "grafted", "none")}
                print(f"  {label}: 切れている音 {g['cut']}、継いだ {g['grafted']}、継ぐ相手が無い {g['none']}")
                print("     曲全体  " + "  ".join(f"{m} {f('前', m):.4f}→{f(w, m):.4f}" for m in v[0]["前"]) + f"   良くなった曲 {int(np.sum(dd < -1e-6))}、悪くなった曲 {int(np.sum(dd > 1e-6))}、最も悪い曲 {dd.max():+.4f}")
                if h0[2] > 0:
                    print(f"     穴の所  差 ÷ 元の大きさ {h0[0] / h0[2]:.3f}→{h1[0] / h1[2]:.3f}、足りない分 {h0[1] / h0[2]:.3f}→{h1[1] / h1[2]:.3f}", flush=True)
