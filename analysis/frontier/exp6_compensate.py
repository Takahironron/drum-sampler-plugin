#!/usr/bin/env python3
"""実験 6-3: 強さの選び直しは、採譜の誤り（取りこぼし・余分な打）を、別の種類の音量で埋め合わせていないか（StemGMD。製品の採譜 v6）。

混ざった音の聞こえの差だけを見て強さを決めるので、「取りこぼしたスネアの分だけ、同時のハイハットを大きくする」ことが起こりうる。
種類ごとの単独の録音で、打ごとの大きさの誤差（再現 − 本当、dB）を、近く（±50 ms）に採譜の誤りがある打と、無い打に分けて見る。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp4_threshold import match  # noqa: E402
from frontier.exp6_truth import hit_db  # noqa: E402
from frontier.exp7_all import refit  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.percept import excitation, reference_gain, robust_gain  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.extract import level_for_velocity, render_midi  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit  # noqa: E402


def one(arg):
    s = load_song(*arg)
    a = base_analysis(s, "v6")
    b = build(a.parts, a.sep_stats, [Hit(h.time, h.cls, None) for h in a.hits], s.sr)
    after = refit(s.x, s.sr, b.hits, b.kit)
    got_t, got_e = match(s.truth, b.hits)
    missed = [h.time for i, h in enumerate(s.truth) if i not in got_t]
    extra = {i for i in range(len(b.hits)) if i not in got_e}
    rows, moves = [], []
    ref = reference_gain(s.x, s.sr)
    err = {}
    for name, (hs, kit) in {"今": (b.hits, b.kit), "強さ": after}.items():
        y = {c: render_midi([h for h in hs if h.cls == c], kit, duration=s.duration) for c in kit.parts}
        mix = sum(y.values(), np.zeros(int(s.duration * s.sr)))
        g = float(np.sqrt(robust_gain(excitation(s.x, s.sr) * ref, excitation(mix, s.sr) * ref)))
        for c in COARSE_CLASSES:
            if c in y and c in s.parts:
                n = min(s.parts[c].size, y[c].size)
                T = [h.time for i, h in enumerate(s.truth) if h.cls == c and i in got_t]
                if T:
                    err[name, c] = (T, hit_db(g * y[c][:n], T, s.sr) - hit_db(s.parts[c][:n], T, s.sr))
    for c in COARSE_CLASSES:
        if ("今", c) not in err:
            continue
        T, e0 = err["今", c]
        _, e1 = err["強さ", c]
        for t, p, q in zip(T, e0, e1):
            other = [h for i, h in enumerate(s.truth) if i not in got_t and abs(h.time - t) < 0.05]
            rows.append((c, bool(other), float(p), float(q)))
    lv = {id(h): level_for_velocity(h.velocity, b.kit.level_range[h.cls]) for h in b.hits}
    new = {(h.cls, round(h.time, 6)): level_for_velocity(h.velocity, after[1].level_range[h.cls]) for h in after[0]}
    for i, h in enumerate(b.hits):
        if (h.cls, round(h.time, 6)) in new:
            moves.append((h.cls, i in extra, new[h.cls, round(h.time, 6)] - lv[id(h)]))
    return s.id, rows, moves, len(missed)


if __name__ == "__main__":
    res = pmap(one, list_song_dirs(("stemgmd",)))
    (WORK / "results" / "exp6_compensate.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    print("打ごとの大きさの誤差（再現 − 本当、dB）の中央値と散らばり。「そばに取りこぼし」＝ 50 ms 以内に、採譜が落とした別の打がある")
    for c in COARSE_CLASSES:
        for near in (False, True):
            v = np.array([(p, q) for _, rows, _, _ in res for k, o, p, q in rows if k == c and o == near])
            if len(v) >= 5:
                sd = lambda x: (np.percentile(x, 75) - np.percentile(x, 25)) / 1.349  # noqa: E731
                print(f"{c:7s} {'そばに取りこぼし' if near else 'ふつうの打　　　　'} {len(v):5d} 打  今 {np.median(v[:, 0]):+5.2f}（{sd(v[:, 0]):.2f}）  強さを直した後 {np.median(v[:, 1]):+5.2f}（{sd(v[:, 1]):.2f}）")
    print("強さの動き（dB）: 正しい打と、余分な打")
    for c in COARSE_CLASSES:
        for ex in (False, True):
            v = np.array([d for _, _, moves, _ in res for k, e, d in moves if k == c and e == ex])
            if len(v) >= 5:
                print(f"{c:7s} {'余分な打' if ex else '正しい打'} {len(v):5d} 打  中央値 {np.median(v):+5.2f}  下位 25% {np.percentile(v, 25):+5.2f}  上位 25% {np.percentile(v, 75):+5.2f}")
