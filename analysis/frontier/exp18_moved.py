#!/usr/bin/env python3
"""実験 18: 強さの直しで、MIDI の強さはどれだけ動き、鳴る音はどれだけ入れ替わるか（採譜 v6、いまのキットのまま）。

    python frontier/exp18_moved.py [stemgmd,egmdci]        80 秒ほど（C++ の試し ＝ exp17_cpp.py で直す）
"""
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import base_analysis, list_song_dirs, load_song  # noqa: E402
from frontier.exp17_cpp import build_tool, prepare, run  # noqa: E402

import numpy as np  # noqa: E402


def nearest(pool: np.ndarray, level: float) -> int:
    return int(np.argmin(np.abs(pool - level)))


if __name__ == "__main__":
    tool, moved = build_tool(), defaultdict(list)
    for c, d in list_song_dirs(tuple((sys.argv[1] if len(sys.argv) > 1 else "stemgmd,egmdci").split(","))):
        s = load_song(c, d)
        R, items, _ = prepare(s.x, s.sr, base_analysis(s, "v6"))
        before = [i.level for i in items]
        after, _ = run(tool, R, items)
        for it, a, b in zip(items, before, after):
            moved[c, it.cls].append((b - a, nearest(R.pools[it.cls], a) == nearest(R.pools[it.cls], b)))
    for (c, k), v in sorted(moved.items()):
        e, same = np.array([q[0] for q in v]), np.mean([q[1] for q in v])
        print(f"{c:8s} {k:7s} {len(v):5d} 打  動いた量 中央 {np.median(np.abs(e)):.1f} dB、9 割は {np.percentile(np.abs(e), 90):.1f} dB 以内、6 dB 以上 {np.mean(np.abs(e) >= 6) * 100:.0f}%"
              f"  平均 {e.mean():+.2f} dB  別の音に替わった打 {100 - same * 100:.0f}%")
