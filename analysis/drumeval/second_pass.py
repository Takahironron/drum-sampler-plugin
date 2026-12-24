"""採譜の 2 段目（試し）: 採譜が取りこぼした打を、パート分けの後で、そのパートの音で確かめて拾う。

**評価の道具だけの試し**（`run_eval.py --second-pass hihat`）。プラグインと `analyzer.analyze`（C++ と一致させてある経路）には無い。
入れるかどうかは、区分 A の聞き比べで決める（採譜を変える直しは、距離の平均と曲の数だけで決めない）。

仕組み:

1. 採譜モデルの出力を、もう一度、低いしきい値（`SECOND_PASS_THRESHOLD`）で拾う（候補）。モデルの json のしきい値で拾った打（元の打）は
   そのまま。候補のうち、元の打から `MIN_GAP_SEC` 以上離れたものだけを見る。
2. 候補の時刻に、その種類のパートの音（NMFD で分けた音）の立ち上がりがあれば、打として足す。立ち上がりは、「後 5 ms のパワー ÷ 前 15 ms の
   パワー」が `rise_db` 以上（候補の前後 20 ms の中の最大）で、その後の 30 ms の最大値が、元の打の大きさ（中央値）より `floor_db` 以上
   小さくないこと。

しきい値を下げるだけ（`--thresholds hihat=0.7`）と違って、足す打は、パート分けが「その種類の音」と見た立ち上がりのある所だけ。パートの音は、
元の打の窓（打から、次の同じ種類の打の手前まで。上限は、ハイハットで 1 秒。`nmfd.onset_windows`）の中でしか鳴らないので、足せるのは、
その中の打だけ。パート分けは、元の打のまま（足した打で、やり直さない。やり直すと、MIDI だけの距離が、標本の 5 組とも悪くなる）。

足した打は、元の打と同じに、後の段（強さ、合わせ直し、音の無い打を除く、切り出し、キット）を通る。足した打で、前の打の区間が切れるので、
キットの音の中に、取りこぼした打が入る（1 つの打で、2 つ鳴る。Phase 1 の作業順の持ち越し 19）のも、その分だけ減る。

クラウドでの比べ（v6。きれいな標本 34 曲と、分け直したステム 34 曲）は `docs/phase0/結果/2026-12-24_採譜の2段目_ハイハットの取りこぼし.md`。
"""

from __future__ import annotations

import numpy as np

from .labels import Hit, to_coarse

SECOND_PASS_THRESHOLD = 0.3  # 候補を拾う、低いしきい値（モデルの出力の山の高さ）
SECOND_PASS_RISE_DB = 9.0  # 立ち上がり（後 5 ms ÷ 前 15 ms のパワー）の下限
SECOND_PASS_FLOOR_DB = 20.0  # 元の打の大きさ（中央値）より、これ以上小さい候補は足さない
MIN_GAP_SEC = 0.05  # 元の打（と、先に足した打）から、これより近い候補は足さない（`features.pick_hits` の最小間隔と同じ）
GAP_SLACK_SEC = 1e-6  # ちょうど `MIN_GAP_SEC` 離れた候補（採譜の刻みで 5 コマ）は、丸めの向きによらず、足せる側にする
MIN_HITS = 4  # 元の打が、これより少ない種類には足さない（大きさの中央値が当てにならない。ひな形も作れない）
SEARCH_SEC = 0.02  # 候補の時刻の前後、この幅の中で立ち上がりを探す（採譜の時刻は約 10 ms 刻み）
AFTER_SEC, BEFORE_SEC = 0.005, 0.015  # 立ち上がりを測る窓（後、前）
LEVEL_LEAD_SEC, LEVEL_WINDOW_SEC = 0.005, 0.03  # 打の大きさ: 時刻の 5 ms 前から 30 ms の最大値


def _level_db(p: np.ndarray, sr: int, time: float) -> float:
    lo = max(int(round((time - LEVEL_LEAD_SEC) * sr)), 0)
    hi = min(lo + int(LEVEL_WINDOW_SEC * sr), p.size)
    return 20.0 * float(np.log10(np.max(np.abs(p[lo:hi])) + 1e-9)) if hi > lo else -180.0


def _rise_db(p: np.ndarray, sr: int, ref_db: float) -> np.ndarray:
    """各サンプルの位置の、後 5 ms と前 15 ms のパワーの比（dB）。無音どうしの比で動かないように、打の大きさの −60 dB の床を足す。"""
    n_after, n_before = max(int(AFTER_SEC * sr), 1), max(int(BEFORE_SEC * sr), 1)
    cum = np.concatenate([[0.0], np.cumsum(p * p)])
    n = np.arange(p.size)
    after = (cum[np.minimum(n + n_after, p.size)] - cum[n]) / n_after
    before = (cum[n] - cum[np.maximum(n - n_before, 0)]) / n_before
    floor = 10.0 ** ((ref_db - 60.0) / 10.0)
    return 10.0 * np.log10((after + floor) / (before + floor))


def second_pass_hits(parts: dict[str, tuple[np.ndarray, int]], hits: list[Hit], candidates: list[Hit], classes: tuple[str, ...] = ("hihat",),
                     rise_db: float = SECOND_PASS_RISE_DB, floor_db: float = SECOND_PASS_FLOOR_DB) -> list[Hit]:
    """採譜が取りこぼした打（足す打）を返す。`hits` は元の打、`candidates` は低いしきい値で拾った打、`parts` は種類 → (パートの音, sr)。

    返す打は、時刻が候補のまま（約 10 ms 刻み）で、強さは無い。元の打と合わせて、後の段（`estimate_velocities`、`refine_onsets`）に渡す。
    """
    added: list[Hit] = []
    for cls in classes:
        if cls not in parts:
            continue
        p, sr = parts[cls]
        p = np.asarray(p, dtype=np.float64)
        own = np.array(sorted(h.time for h in hits if to_coarse(h.cls) == cls))
        if own.size < MIN_HITS:
            continue
        ref_db = float(np.median([_level_db(p, sr, t) for t in own]))
        rise = _rise_db(p, sr, ref_db)
        taken = own
        for h in sorted((h for h in candidates if to_coarse(h.cls) == cls), key=lambda h: h.time):
            if np.min(np.abs(taken - h.time)) < MIN_GAP_SEC - GAP_SLACK_SEC:
                continue
            lo, hi = max(int((h.time - SEARCH_SEC) * sr), 0), min(int((h.time + SEARCH_SEC) * sr), p.size)
            if hi <= lo or float(rise[lo:hi].max()) < rise_db or _level_db(p, sr, h.time) < ref_db - floor_db:
                continue
            added.append(Hit(h.time, cls, None))
            taken = np.append(taken, h.time)
    return added
