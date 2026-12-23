#!/usr/bin/env python3
"""実験 6-2: 強さの選び直しは、種類を取り違えずに、本当の強さへ近づいたか（StemGMD。種類ごとの単独の録音がある 12 曲）。

強さは「混ざった音の聞こえの差」だけを見て選び直した。ここでは、直しに使っていない単独の録音と突き合わせる:
- 打ごとの大きさの誤差: 打の頭から 80 ms の、聞こえの大きさ（dB にしたエネルギー）を、本当のパートと、再現（その種類だけを鳴らした音）で比べる。
  中央値（かたより）を引いた後の散らばり（四分位範囲 ÷ 1.35 ＝ 正規分布なら標準偏差）と、かたより。
- 種類ごとの単独の距離: その種類だけの再現と、本当のパートの、聞こえの距離（混ざった音で決めた音量のまま、そろえ直さない）。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK, base_analysis, list_song_dirs, load_song, pmap  # noqa: E402
from frontier.exp7_all import refit  # noqa: E402
from frontier.exp8_select import fit  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.percept import compare, excitation, reference_gain, robust_gain  # noqa: E402

import numpy as np  # noqa: E402

from drumeval.extract import render_midi  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit  # noqa: E402

WINDOW = 0.08


def hit_db(part: np.ndarray, times, sr: int) -> np.ndarray:
    c = np.concatenate([[0.0], np.cumsum(part**2)])
    a = np.clip((np.asarray(times) * sr).astype(int), 0, part.size - 1)
    b = np.minimum(a + int(WINDOW * sr), part.size)
    return 10 * np.log10((c[b] - c[a]) / np.maximum(b - a, 1) + 1e-12)


def spread(d: np.ndarray) -> float:
    q = np.percentile(d, [25, 75])
    return float((q[1] - q[0]) / 1.349)


def one(arg):
    s = load_song(*arg)
    out = {}
    for mode in ("oracle", "v6"):
        a = base_analysis(s, mode)
        hits = s.truth if mode == "oracle" else [Hit(h.time, h.cls, None) for h in a.hits]
        b = build(a.parts, a.sep_stats, hits, s.sr)
        for name, (hs, kit) in {f"{mode}:今": (b.hits, b.kit), f"{mode}:強さ": refit(s.x, s.sr, b.hits, b.kit),
                                f"{mode}:強さ＋音": fit(s.x, s.sr, b.hits, b.kit, b.segments)[:2]}.items():
            y = {c: render_midi([h for h in hs if h.cls == c], kit, duration=s.duration) for c in kit.parts}
            mix = sum(y.values(), np.zeros(int(s.duration * s.sr)))
            ref = reference_gain(s.x, s.sr)
            g = float(np.sqrt(robust_gain(excitation(s.x, s.sr) * ref, excitation(mix, s.sr) * ref)))  # 音量は、混ざった音で 1 回だけそろえる
            r = {}
            for c in COARSE_CLASSES:
                if c not in y or c not in s.parts:
                    continue
                n = min(s.parts[c].size, y[c].size)
                true, got = s.parts[c][:n], g * y[c][:n]
                times = [h.time for h in s.truth if h.cls == c]
                # 突き合わせられる打だけ（再現にも、同じ種類の打が 50 ms 以内にある）
                mine = np.array([h.time for h in hs if h.cls == c])
                ok = [t for t in times if mine.size and np.min(np.abs(mine - t)) < 0.05]
                if len(ok) < 8:
                    continue
                e = hit_db(got, ok, s.sr) - hit_db(true, ok, s.sr)
                r[c] = {"誤差": e.tolist(), "単独": compare(true, got, s.sr, gain="none")["loudness"], "数": [len(times), len(ok)]}
            out[name] = r
    return s.id, out


if __name__ == "__main__":
    res = pmap(one, list_song_dirs(("stemgmd",)))
    (WORK / "results" / "exp6_truth.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    names = list(res[0][1])
    print("打ごとの大きさの誤差（dB）: 曲ごとの散らばりの平均 ／ かたより（中央値）の絶対値の平均。単独 ＝ 種類ごとの聞こえの距離")
    print(f"{'':14s}" + "".join(f"{c:>26s}" for c in COARSE_CLASSES))
    for n in names:
        cells = []
        for c in COARSE_CLASSES:
            v = [r[n][c] for _, r in res if c in r[n]]
            if not v:
                cells.append(f"{'—':>26s}")
                continue
            sd = np.mean([spread(np.array(q["誤差"])) for q in v])
            bias = np.mean([abs(np.median(q["誤差"])) for q in v])
            cells.append(f"{sd:9.2f} /{bias:5.2f}  {np.mean([q['単独'] for q in v]):.3f}({len(v)})")
        print(f"{n:14s}" + "".join(f"{q:>26s}" for q in cells), flush=True)
    for mode in ("oracle", "v6"):
        for c in COARSE_CLASSES:
            d = [(spread(np.array(r[f"{mode}:強さ"][c]["誤差"])) - spread(np.array(r[f"{mode}:今"][c]["誤差"])), r[f"{mode}:強さ"][c]["単独"] - r[f"{mode}:今"][c]["単独"])
                 for _, r in res if c in r[f"{mode}:強さ"] and c in r[f"{mode}:今"]]
            if d:
                d = np.array(d)
                print(f"{mode} {c}: 散らばりが減った曲 {int((d[:, 0] < 0).sum())}/{len(d)}、単独の距離が減った曲 {int((d[:, 1] < 0).sum())}/{len(d)}")
