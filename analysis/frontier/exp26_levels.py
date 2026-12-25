#!/usr/bin/env python3
"""実験 26: 選び直した強さは、正しい強さに近づくか、遠ざかるか（StemGMD の 12 曲。種類ごとの単独の録音がある）。

本作業の決まり（2026-12-25、`docs/phase0/結果/2026-12-25_打の強さの正しさ.md`）: 強さの決め方を変える直しは、鳴らした音の距離では決めない。キットの音の元になった打が、
自分の音で鳴る分を、距離が大きく数えるから。代わりに、**強さの外れた打**（MIDI の強さが表す大きさと、本当の単独の録音での同じ打の大きさの差が、3 dB／6 dB を超える打。
種類ごとの中央値は引く）を数える。研究の直し（強さ、段の表、48 音）も、同じ数え方で確かめる。

数え方は、向こうの `drumeval/metrics.py` の `hit_level_errors` と同じ（同じ種類で 30 ms 以内の打を 1 対 1 で。本当の大きさは、正解の打の 3 ms 手前から、次の同じ種類の
正解の打までの最大値）。「いま」の行が、向こうの記録の値（12 曲で、キック 36／19／729、スネア 14／7／622、ハイハット 255／108／1401）と合うことで、同じ数え方だと確かめる。

    python frontier/exp26_levels.py --now       # 「いま」だけ（数え方の確かめ。1 分ほど）
    python frontier/exp26_levels.py             # 全部の形（4 プロセスで 5 分ほど）
    python frontier/exp26_levels.py --stay 0.001            # 強さを動かしにくくする（製品に入れるなら、こちら）
    python frontier/exp26_levels.py --noself --seconds 30   # どの打も「その打自身の音」を使えない条件（実験 24）で直した強さ
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp6_refit import STAY  # noqa: E402
from frontier.exp24_noself import NoSelf  # noqa: E402
from frontier.final import fit, ordered  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.spread import fit_spread, items_of  # noqa: E402

import mir_eval  # noqa: E402
import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import level_for_velocity, max_len_for  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402

MATCH_SEC, LEAD_SEC, SILENT_DB, MIN_HITS = 0.030, 0.003, -80.0, 5
MAIN = ("kick", "snare", "hihat")
GROUPS = ("ひとり", "キックと同時", "スネアと同時", "そのほか")


def group(t: float, others: dict[str, np.ndarray]) -> str:
    near = {c for c, v in others.items() if v.size and np.min(np.abs(v - t)) <= MATCH_SEC}
    return "ひとり" if not near else "キックと同時" if near == {"kick"} else "スネアと同時" if near == {"snare"} else "そのほか"


def errors(truth, parts, est, sr) -> dict[str, list]:
    """種類 → [(誤差 dB（中央値を引いた値）, 同時に鳴った正解の打)]。`est` は (種類, 秒, 大きさ dB) の並び。"""
    out = {}
    T = {c: np.array(sorted(h.time for h in truth if h.cls == c)) for c in {h.cls for h in truth}}
    for c in MAIN:
        e = sorted((t, lv) for k, t, lv in est if k == c and lv is not None)
        ref = T.get(c, np.zeros(0))
        if c not in parts or not ref.size or not e:
            continue
        p, limit, rows = parts[c], int(max_len_for(c) * sr), []
        for i, j in sorted(mir_eval.util.match_events(ref, np.array([t for t, _ in e]), MATCH_SEC)):
            a = max(0, int(round((ref[i] - LEAD_SEC) * sr)))
            b = int(round((ref[i + 1] - LEAD_SEC) * sr)) if i + 1 < ref.size else p.size
            seg = p[a: min(b, a + limit, p.size)]
            true = 20 * np.log10(float(np.max(np.abs(seg))) + 1e-9) if seg.size else -np.inf
            if true >= SILENT_DB:
                rows.append((e[j][1] - true, group(ref[i], {k: v for k, v in T.items() if k != c})))
        if len(rows) >= MIN_HITS:
            m = float(np.median([d for d, _ in rows]))
            out[c] = [(d - m, g) for d, g in rows]
    return out


def played(hits, kit) -> list[tuple]:
    return [(h.cls, h.time, level_for_velocity(h.velocity, kit.level_range[h.cls])) for h in hits if h.cls in kit.level_range]


def without_self(x, sr, b, stay: float) -> dict[str, list[tuple]]:
    """自分の音を使えない条件で、強さだけ（24 音）・段の表まで（渡したキットの音の数）を直したときの、打ごとの大きさ（`exp24_noself.one` と同じ順）。"""
    kit, out = ordered(b.kit), {}
    R = NoSelf(x, kit, sr, onset=1.0)
    R.load(items_of(b.hits, kit))
    for w in (0.0, 1.0):
        R.onset = w
        for _ in range(2):
            if R.sweep(stay) < 0.02 * max(len(R.every()), 1):
                break
    out["強さ"] = [(i.cls, i.time, i.level) for i in R.every()]
    for _ in range(2):
        n = sum(R.fit_table(c) for c in R.pools)
        R.sweep(stay)
        if n == 0:
            break
    out["強さ＋表"] = [(i.cls, i.time, i.level) for i in R.every()]
    return out


def one(arg):
    d, seconds, now, noself, stay = arg
    s = load_song("stemgmd", Path(d), seconds)
    a = analyze(s.x, s.sr, hits=transcribe_onnx(s.x, s.sr, os.environ["FRONTIER_MODEL"]))
    rows = {"いま": errors(s.truth, s.parts, [(h.cls, h.time, lv) for h, lv in zip(a.hits, a.levels_db)], s.sr)}
    if now:
        return s.id, rows
    for size in (24, 48):
        b = build(a.parts, a.sep_stats, a.hits, s.sr, kit_size=size)
        if noself:
            rows.update({f + ("＋48 音" if size == 48 else ""): errors(s.truth, s.parts, v, s.sr) for f, v in without_self(s.x, s.sr, b, stay).items()})
            continue
        if size == 24:
            rows["強さ"] = errors(s.truth, s.parts, played(*fit(s.x, s.sr, b, steps=(), stay=stay)[:2]), s.sr)
        kit = ordered(b.kit)
        R = fit_spread(s.x, s.sr, kit, items_of(b.hits, kit), stay=stay)
        rows["強さ＋表" + ("＋48 音" if size == 48 else "")] = errors(s.truth, s.parts, played(R.result()[0], R.expanded()), s.sr)
    return s.id, rows


def report(res) -> None:
    forms = list(res[0][1])
    print(f"強さの外れた打（{len(res)} 曲。3 dB 超／6 dB 超／比べた打。最後のかっこは、いまより外れが減った曲・増えた曲）")
    count = lambda v, lim: int(np.sum(np.abs([d for d, _ in v]) > lim))  # noqa: E731
    for f in forms:
        line = []
        for c in MAIN:
            v = [q for _, r in res for q in r[f].get(c, [])]
            e = np.abs([d for d, _ in v])
            own = [(count(r[f][c], 3), count(r["いま"][c], 3)) for _, r in res if c in r[f] and c in r["いま"]]
            line.append(f"{c} {count(v, 3)}／{count(v, 6)}／{len(v)}（{count(v, 3) / len(v):.1%}。真ん中 {np.median(e):.2f}、上から 1 割 {np.percentile(e, 90):.1f} dB。{sum(x < y for x, y in own)}・{sum(x > y for x, y in own)}）")
        print(f"{f:12s} " + "  ".join(line))
    print("\nハイハットを、同時に鳴った正解の打で分ける（3 dB 超の割合。打の数は「いま」のもの。大きすぎ・小さすぎ）")
    for f in forms:
        line = []
        for g in GROUPS:
            d = np.array([q for _, r in res for q, k in r[f].get("hihat", []) if k == g])
            line.append(f"{g}（{d.size}）{np.mean(np.abs(d) > 3):.0%}（{np.mean(d > 3):.0%}・{np.mean(d < -3):.0%}）" if d.size else f"{g} —")
        print(f"{f:12s} " + "  ".join(line))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--now", action="store_true", help="「いま」だけ")
    ap.add_argument("--noself", action="store_true", help="どの打も「その打自身の音」を使えない条件で直す")
    ap.add_argument("--stay", type=float, default=STAY, help="強さが、測った大きさから離れる罰（製品に入れるなら 0.001）")
    a = ap.parse_args()
    res = sorted(pmap(one, [(str(d), a.seconds, a.now, a.noself, a.stay) for _, d in list_song_dirs(("stemgmd",))]))
    report(res)
    if not a.now:
        out = WORK / "results"
        out.mkdir(parents=True, exist_ok=True)
        (out / f"exp26_levels{'_noself' if a.noself else ''}{'' if a.stay == STAY else f'_{a.stay:g}'}.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
