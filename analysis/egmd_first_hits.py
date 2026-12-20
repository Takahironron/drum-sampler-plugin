#!/usr/bin/env python3
"""E-GMD の、音の頭の打の時刻を調べる（ファイルごとの正解のずれは、音の頭の打には当てはまらない）。

E-GMD の正解の MIDI と音は、ファイルごとに一定量ずれているものがある（`egmd_offsets.py` が測って `label_offsets.csv` に書く）。
ところが、ずれのあるファイルでも、音の頭の打（頭から数十 ms の中の打）は、直す前の MIDI の時刻で鳴っている（2026-12-19、クラウドにある
E-GMD の一部 ＝ 378 の「演奏 × 録音のまとまり」で確かめた）。ずれを全部の打に足すと、頭の打の正解だけが、ずれの分だけ間違う。
この道具は、それを全部のデータで確かめる:

（2026-12-20 に追記）全部のデータで走らせた結果（2,089 のまとまり）と、頭の音を 1 つずつ見た結果、形は「境目」ではなかった:
ファイルの最初の打は MIDI の時刻のまま鳴り、そこから約 100 ms の間の打は、ずれの一部だけ動いている。正解の読み方は、この形に直してある
（`drumeval.align.shifted_time`。記録は `docs/phase0/結果/2026-12-20_採譜v6_区分Aでの結果と頭の打の正解.md` の 4）。
この道具の 2 と 3 は、「打は、MIDI の時刻か、ずれを足した時刻の、どちらかで鳴る」「境目が 1 つある」と置いた測り方なので、
頭に打がいくつもある演奏では、近くの別の打の山を取り違える。表 1（音を読まない）と、頭に打が 1 つだけの演奏の結果は、そのまま使える。

1. ずれと、最初の打の時刻の関係（MIDI と `label_offsets.csv` だけで出る。音は読まない）。クラウドの一部では、ずれが 5 ms 以上あるのは、
   最初の打が頭から 50 ms 以内にある演奏だけだった。
2. ずれが大きい演奏で、頭から 300 ms の打が、「MIDI の時刻」「ずれを足した時刻」「その間」のどこで鳴っているか（音を読む）。
3. 「頭から T ms より前の打は MIDI の時刻のまま、後の打はずれた時刻」と置いたとき、音に合う演奏の数を、T ごとに数える
   （どこまでの打が MIDI の時刻のままなのか ＝ 境目を見る）。

使い方::

    python egmd_first_hits.py D:\\data\\e-gmd-v1.0.0 [--out data\\results\\first_hits.md] [--workers 4] [--min-offset-ms 10] [--no-audio]
        先に egmd_offsets.py で、ずれの一覧（label_offsets.csv）を作っておく。結果は画面に出る（貼れる大きさ。--out を付けると、
        同じものを UTF-8 のファイルにも書く）。打ごとの値と、立ち上がりの山は、E-GMD のフォルダの first_hits.json に書く。
        時間の目安: 表 1 は数十秒（MIDI を、まとまりごとに 1 本読む）。表 2・3 は、ずれが 10 ms 以上のトラック（全体の 2 割弱）の頭 0.6 秒を
        読むだけなので、数分。

測り方（2 と 3）:

- 同じ演奏・同じ録音のまとまり（`drumeval.egmd.recording_group`。キットが違うだけで、打の時刻は同じ）のキットをまたいで、
  音の立ち上がりの強さ（`onset_novelty`）の中央値を取る。キットごとの余韻の細かい山は消えて、どのキットにもある立ち上がりだけが残る。
- 打（同じ時刻の打は 1 つにまとめる）ごとに、MIDI の時刻の周り、ずれを足した時刻の周り、その間の 3 つの区間で、その山の高さを比べる。
  ほかの打の候補の時刻（MIDI の時刻か、ずれを足した時刻。場所が決まった打は、その場所だけ）が近くにある区間は、どの打の音か
  分からないので、使わない。
- 音の頭より前（ずれを足した時刻が負）は、見えない。最初の打が 0 ms でずれが負のときは、「音が頭から鳴っている」ことしか分からないので、
  分けて数える（表の「頭（0 ms）」）。
- 3 の表は、ほかの打が近くにあっても使える測り方にしてある（`boundary_scores`）: 境目を 1 つ置くと、頭の打の全部の時刻が決まる。
  その時刻の近くにある山を、1 打に 1 つずつ割り当てて、「合った山の高さの和 −（余った山の高さの和）」を得点にする。得点が最も高い
  境目（と、それに近い得点の境目）が、その演奏の音に合う境目。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

SR = 22050  # `egmd_offsets.py` と同じ
LOOK_SEC = 0.30  # この時刻までの打を調べる
READ_SEC = 0.60  # 音を頭から読む長さ（調べる打の時刻 ＋ ずれの最大 ＋ 余白）
MERGE_SEC = 0.0025  # これ以内の打は、1 つにまとめる（同時に叩いた打）
TOL_SEC = 0.006  # 区間の半分の幅の上限（立ち上がりの山は、打の時刻の前後 3 ms ほどに出る）
MIN_HEIGHT = 0.12  # 山の高さ（頭の区間の最大に対する比）がこれ未満なら、音が弱くて分からない
HOP = 32  # 立ち上がりの強さのフレームの間隔（22.05 kHz で 1.45 ms。`drumeval.align.onset_strength` と同じ）
PAD_HOPS = 14  # 音の頭の前に足す無音（フレーム数。約 20 ms）。音の頭から鳴っている打も、立ち上がりとして見えるようにする
MIN_KITS = 3  # まとまりの中で使えるキットがこれ未満なら、調べない

# 表の区切り（ms）。46.4 ms は、44.1 kHz の 2,048 サンプル
FIRST_NOTE_EDGES_MS = (0.0, 0.05, 10.0, 30.0, 50.0, 100.0, 300.0, 1000.0, float("inf"))
NOTE_EDGES_MS = (0.0, 10.0, 20.0, 30.0, 46.4, 60.0, 80.0, 110.0, 150.0, 200.0, 300.0)
BOUNDARY_GRID_MS = (0.0, 5.0, 10.0, 20.0, 30.0, 40.0, 46.4, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 130.0, 150.0, 200.0, 300.0)
VOTE_SLACK = 0.1  # 最も良い境目の得点から、これ以内なら「音に合う」
VOTE_SPREAD = 0.3  # 境目による得点の幅がこれ未満の演奏は、手がかりが無いので数えない
LABELS = ("MIDI の時刻", "頭（0 ms）", "間", "ずれた時刻", "弱い", "分からない", "混ざる")


def note_groups(hits: list) -> list[tuple[float, int, str]]:
    """打を時刻の順に並べ、`MERGE_SEC` 以内の打を 1 つにまとめる。返り値: (最初の打の時刻, 最大の velocity, 種類の頭文字を + でつないだもの)。"""
    out: list[list] = []
    for h in sorted(hits, key=lambda h: h.time):
        if out and h.time - out[-1][0] <= MERGE_SEC:
            out[-1][1] = max(out[-1][1], int(h.velocity))
            out[-1][2].append(h.cls[0])
        else:
            out.append([float(h.time), int(h.velocity), [h.cls[0]]])
    return [(t, v, "+".join(c)) for t, v, c in out]


def onset_novelty(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """音の立ち上がりの強さ。返り値: (フレームごとの値, 1 秒あたりのフレーム数)。フレーム k は、時刻 k × `HOP` ÷ sr。

    対数で圧縮した振幅スペクトルが、1〜2 フレーム前（周波数の隣も含めた最大）より増えた分の和。1 フレーム前との差を足すだけ
    （`drumeval.align.onset_strength`）だと、スネアの響き線やシンバルの余韻の細かい揺れが山になって、弱い打と見分けられない。
    音の頭の前には無音を足して測る（頭から鳴っている打も、立ち上がりになる）。
    """
    from scipy.ndimage import maximum_filter1d
    from scipy.signal import stft

    x = np.concatenate([np.zeros(PAD_HOPS * HOP), np.asarray(x, dtype=np.float64).ravel()])
    n_fft = 8 * HOP
    _, _, z = stft(x, nperseg=n_fft, noverlap=n_fft - HOP, window="hann", boundary="zeros", padded=True)
    mag = np.log1p(100.0 * np.abs(z) / (np.max(np.abs(z)) + 1e-12))
    ref = maximum_filter1d(mag, size=3, axis=0, mode="nearest")
    ref = np.maximum(ref[:, :-2], ref[:, 1:-1])  # フレーム k に対して、k−2 と k−1
    f = np.concatenate([[0.0, 0.0], np.maximum(mag[:, 2:] - ref, 0.0).sum(axis=0)])
    return f[PAD_HOPS:], sr / HOP


def consensus_onsets(audios: list[np.ndarray], sr: int) -> tuple[np.ndarray, float]:
    """キットをまたいだ、音の立ち上がりの強さの中央値（最大が 1）。返り値: (フレームごとの値, 1 秒あたりのフレーム数)。

    キットごとに、立ち上がりの強さを最大で割り、前後 1 フレームの最大に置き換えてから（キットで立ち上がりの形が少し違う）、
    フレームごとに中央値を取る。
    """
    from scipy.ndimage import maximum_filter1d

    curves = []
    rate = sr / HOP
    for x in audios:
        f, rate = onset_novelty(x, sr)
        peak = float(f.max()) if f.size else 0.0
        if peak <= 0.0:
            continue
        curves.append(maximum_filter1d(f / peak, size=3, mode="constant"))
    if not curves:
        return np.zeros(0), rate
    n = min(c.size for c in curves)
    med = np.median(np.stack([c[:n] for c in curves]), axis=0)
    top = float(med.max())
    return (med / top if top > 0.0 else med), rate


def classify_note(peaks: list[tuple[float, float]], end: float, u: float, off: float, others: list[float]) -> tuple[str, float]:
    """1 つの打が、どこで鳴っているか。返り値: (`LABELS` のどれか, 山の位置 −（MIDI の時刻）を、ずれで割った値。決まらなければ nan)。

    `peaks` は立ち上がりの山（`_peaks`）、`end` は見えている音の長さ（秒）、`u` は MIDI の時刻（秒）、`off` はファイルのずれ（秒）、
    `others` は、ほかの打が鳴っているかもしれない時刻。
    MIDI の時刻の区間と、ずれた時刻の区間の両方が見えている（ほかの打の候補が近くに無い）ときだけ、決める。ずれた時刻が音の頭より
    前のときは、MIDI の時刻の区間（と、間の区間）だけで見る。そのとき、MIDI の時刻の区間が音の頭にかかっていれば「頭（0 ms）」。
    """
    tol = min(TOL_SEC, 0.4 * abs(off))
    a, b = u, u + off
    zones = {"MIDI の時刻": (a - tol, a + tol), "ずれた時刻": (b - tol, b + tol)}
    lo, hi = min(a, b) + tol, max(a, b) - tol
    if hi > lo:
        zones["間"] = (lo, hi)
    seen: dict[str, tuple[float, float]] = {}  # 区間 → (山の高さ, 山の時刻)
    for name, (z0, z1) in zones.items():
        if z1 < 0.0:
            continue  # 音の頭より前。見えない
        if z0 > end or any(z0 - tol <= t <= z1 + tol for t in others):  # ほかの打も、候補の時刻の前後 tol で鳴りうる
            if name == "間":
                continue  # 間の区間が見えなくても、両端で決められる
            return "混ざる", float("nan")  # ほかの打の音かもしれない
        inside = [(h, t) for t, h in peaks if z0 <= t <= z1 and (name != "間" or z0 < t < z1)]
        seen[name] = max(inside) if inside else (0.0, 0.5 * (z0 + z1))
    if "MIDI の時刻" not in seen:
        return "分からない", float("nan")
    best = max(seen, key=lambda name: seen[name][0])
    height, t = seen[best]
    if height < MIN_HEIGHT:
        return "弱い", float("nan")
    if any(name != best and h * 2.0 > height for name, (h, _) in seen.items()):
        return "分からない", float("nan")
    r = (t - a) / off
    if best == "MIDI の時刻" and "ずれた時刻" not in seen and a - tol <= HOP / SR:
        # ずれた時刻は音の頭より前で、MIDI の時刻の区間は音の頭にかかっている。頭が切れた音も、音の頭で立ち上がる ＝ 音が頭から
        # 鳴っていることしか分からない
        return "頭（0 ms）", r
    return best, r


def classify_group(peaks: list[tuple[float, float]], end: float, notes: list[tuple[float, int, str]], off: float) -> list[dict]:
    """まとまりの頭の打（`LOOK_SEC` まで）を、1 つずつ調べる。

    ほかの打が鳴っているかもしれない時刻は、はじめは「MIDI の時刻」と「ずれを足した時刻」の両方。場所が決まった打は、その場所だけに
    する（決まるものが増えなくなるまで、繰り返す）。
    """
    n = sum(1 for u, _, _ in notes if u <= LOOK_SEC)
    where: list[list[float]] = [[u, u + off] for u, _, _ in notes]
    labels: list[tuple[str, float]] = [("混ざる", float("nan"))] * n
    for _ in range(n + 1):
        changed = False
        for i in range(n):
            if len(where[i]) == 1:
                continue
            u = notes[i][0]
            others = [t for j, ts in enumerate(where) if j != i for t in ts]
            label, r = classify_note(peaks, end, u, off, others)
            labels[i] = (label, r)
            if label in ("MIDI の時刻", "頭（0 ms）", "間", "ずれた時刻"):
                where[i] = [u + r * off]
                changed = True
        if not changed:
            break
    return [{"u_ms": round(notes[i][0] * 1000.0, 1), "vel": notes[i][1], "cls": notes[i][2], "label": labels[i][0],
             "r": None if np.isnan(labels[i][1]) else round(labels[i][1], 2)} for i in range(n)]


def _peaks(curve: np.ndarray, rate: float) -> list[tuple[float, float]]:
    """立ち上がりの山（時刻 秒, 高さ）。高さが `MIN_HEIGHT` 以上のもの。"""
    from scipy.signal import find_peaks

    padded = np.concatenate([[0.0], curve, [0.0]])  # 端の山も拾う
    idx, _ = find_peaks(padded, height=MIN_HEIGHT)
    return [((int(k) - 1) / rate, float(padded[k])) for k in idx]


def boundary_scores(peaks: list[tuple[float, float]], notes: list[tuple[float, int, str]], off: float) -> tuple[list[float], list[float]]:
    """「最初の k 打は MIDI の時刻のまま、残りはずれた時刻」と置いたときの得点を、k = 0〜（頭の打の数）について返す。

    返り値: (頭の打の時刻（秒）, 得点)。得点は、置いた時刻の近くにあった山の高さの和 −（どの打にも使われなかった山の高さの和）。
    山は 1 つの打にだけ使う（時刻の順に、近い山から）。置いた時刻が音の頭より前になる打は、音の頭で鳴り始めるものとして数える
    （頭が切れていても、切れていなくても、音は頭から鳴る ＝ その打では、差が付かない）。
    """
    tol = min(TOL_SEC, 0.4 * abs(off))
    times = [u for u, _, _ in notes if u <= LOOK_SEC]
    peaks = [(t, h) for t, h in peaks if t <= LOOK_SEC + max(off, 0.0) + tol]
    scores = []
    for k in range(len(times) + 1):
        used: set[int] = set()
        matched = 0.0
        for pos in sorted(max(u if i < k else u + off, 0.0) for i, u in enumerate(times)):
            near = [(abs(t - pos), j) for j, (t, _) in enumerate(peaks) if j not in used and abs(t - pos) <= tol]
            if near:
                j = min(near)[1]
                used.add(j)
                matched += peaks[j][1]
        scores.append(matched - sum(h for j, (_, h) in enumerate(peaks) if j not in used))
    return times, scores


def boundary_table(results: list[dict]) -> list[str]:
    """表 3: 境目 T ごとの、音に合うまとまりの数。手がかりのあるまとまり（境目による得点の幅が `VOTE_SPREAD` 以上）だけを数える。"""
    useful = [g for g in results if g.get("scores") and max(g["scores"]) - min(g["scores"]) >= VOTE_SPREAD]
    lines = [f"手がかりのあるまとまり: {len(useful)}", "", "| 境目 T（ms） | 音に合うまとまり | 合わない |", "|---|---|---|"]
    for t_ms in BOUNDARY_GRID_MS:
        ok = sum(1 for g in useful if _fits(g, t_ms))
        lines.append(f"| {_edge(t_ms)} | {ok} | {len(useful) - ok} |")
    return lines


def _fits(g: dict, t_ms: float) -> bool:
    k = sum(1 for n in g["notes"] if n["u_ms"] < t_ms)
    return g["scores"][k] >= max(g["scores"]) - VOTE_SLACK


def misfit_list(results: list[dict], t_ms: float, limit: int = 40) -> list[str]:
    """境目 `t_ms` に合わないまとまりの一覧（打ごとの時刻と、そこまでを MIDI の時刻のままと置いたときの得点）。"""
    rows = [g for g in results if g.get("scores") and max(g["scores"]) - min(g["scores"]) >= VOTE_SPREAD and not _fits(g, t_ms)]
    lines = []
    for g in rows[:limit]:
        steps = " ".join(f"{n['u_ms']:.0f}:{s:+.2f}" for n, s in zip(g["notes"], g["scores"][1:]))
        lines.append(f"  ずれ {g['offset_ms']:+6.1f}  キット {g['kits']:2d}  {g['performance'][-44:]} {g['recording']}  "
                     f"全部ずれた時刻:{g['scores'][0]:+.2f}  ここまで MIDI の時刻（打の時刻:得点）  {steps}")
    if len(rows) > limit:
        lines.append(f"  …ほか {len(rows) - limit} まとまり")
    return lines


def _measure_group(args: tuple) -> dict | None:
    name, rec, off, audios, notes = args
    from drumeval.egmd import load_audio

    xs = []
    for path in audios:
        try:
            x = load_audio(path, SR, 0.0, READ_SEC)
        except Exception as e:  # noqa: BLE001  壊れたファイルで全体を止めない
            print(f"読めない: {path}（{e}）", file=sys.stderr)
            continue
        if x.size >= int(SR * (LOOK_SEC + max(off, 0.0) + 0.02)):
            xs.append(x)
    if len(xs) < MIN_KITS:
        return None
    curve, rate = consensus_onsets(xs, SR)
    if curve.size == 0:
        return None
    peaks = _peaks(curve, rate)
    _, scores = boundary_scores(peaks, notes, off)
    return {"performance": name, "recording": rec, "offset_ms": round(off * 1000.0, 1), "kits": len(xs),
            "notes": classify_group(peaks, (curve.size - 1) / rate, notes, off), "scores": [round(v, 3) for v in scores],
            "peaks": [[round(t * 1000.0, 1), round(h, 3)] for t, h in peaks]}  # 立ち上がりの山（時刻 ms, 高さ）。後から見直せるように


def _bin(value: float, edges: tuple[float, ...]) -> int:
    for i in range(len(edges) - 1):
        if edges[i] <= value < edges[i + 1]:
            return i
    return -1


def _edge(v: float) -> str:
    return "∞" if v == float("inf") else (f"{v:.2f}" if 0 < v < 1 else f"{v:g}")


def first_note_table(groups: list[tuple[float, float]]) -> list[str]:
    """表 1: 最初の打の時刻ごとの、ずれの大きさ。`groups` は、まとまりごとの (最初の打の時刻 秒, ずれの中央値 秒)。"""
    lines = ["| 最初の打の時刻（ms） | まとまり | ずれ 5 ms 以上 | 10 ms 以上 | 20 ms 以上 | 50 ms 以上 | ずれの絶対値の中央（ms） |", "|---|---|---|---|---|---|---|"]
    for i in range(len(FIRST_NOTE_EDGES_MS) - 1):
        a = np.array([abs(off) * 1000.0 for u0, off in groups if _bin(u0 * 1000.0, FIRST_NOTE_EDGES_MS) == i])
        if a.size == 0:
            continue
        lines.append(f"| {_edge(FIRST_NOTE_EDGES_MS[i])}〜{_edge(FIRST_NOTE_EDGES_MS[i + 1])} | {a.size} | {int((a >= 5).sum())} | {int((a >= 10).sum())} | "
                     f"{int((a >= 20).sum())} | {int((a >= 50).sum())} | {np.median(a):.1f} |")
    return lines


def late_first_note_list(groups: list[tuple[float, float, str, str, int]], limit: int = 20) -> list[str]:
    """最初の打が頭から 50 ms 以上なのに、ずれが 5 ms 以上あるまとまりの一覧（クラウドの一部では、1 つも無かった）。

    `groups` は、まとまりごとの (最初の打の時刻 秒, ずれ 秒, 演奏, 録音のまとまり, 本数)。
    """
    rows = sorted((abs(off), u0, off, perf, rec, n) for u0, off, perf, rec, n in groups if u0 >= 0.050 and abs(off) >= 0.005)
    rows.reverse()
    lines = [f"  最初の打 {u0 * 1000:7.1f} ms  ずれ {off * 1000:+6.1f}  {n:2d} 本  {perf[-48:]} {rec}" for _, u0, off, perf, rec, n in rows[:limit]]
    if len(rows) > limit:
        lines.append(f"  …ほか {len(rows) - limit} まとまり")
    return lines or ["  無し"]


def note_table(results: list[dict]) -> list[str]:
    """表 2: 打の時刻ごとの、鳴っている場所。まとまり × 打で数える。"""
    counts = np.zeros((len(NOTE_EDGES_MS) - 1, len(LABELS)), dtype=int)
    for g in results:
        for n in g["notes"]:
            i = _bin(n["u_ms"], NOTE_EDGES_MS)
            if i >= 0:
                counts[i, LABELS.index(n["label"])] += 1
    lines = ["| 打の時刻（MIDI、ms） | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for i in range(len(NOTE_EDGES_MS) - 1):
        lines.append(f"| {_edge(NOTE_EDGES_MS[i])}〜{_edge(NOTE_EDGES_MS[i + 1])} | " + " | ".join(str(int(c)) for c in counts[i]) + " |")
    return lines


def between_list(results: list[dict], limit: int = 60) -> list[str]:
    """「間」と、境目のあたり（30〜150 ms）の打の一覧。r は、山の位置 −（MIDI の時刻）を、ずれで割った値（0 なら MIDI の時刻、1 ならずれた時刻）。"""
    rows = []
    for g in results:
        for n in g["notes"]:
            if n["r"] is not None and (n["label"] == "間" or 30.0 <= n["u_ms"] < 150.0):
                rows.append((n["u_ms"], g["offset_ms"], n["r"], n["label"], n["vel"], n["cls"], g["kits"], g["performance"], g["recording"]))
    rows.sort()
    lines = [f"  {u:6.1f} ms  ずれ {off:+6.1f}  r={r:+.2f}  {label}  vel {vel:3d} {cls}  キット {kits:2d}  {perf[-44:]} {rec}"
             for u, off, r, label, vel, cls, kits, perf, rec in rows[:limit]]
    if len(rows) > limit:
        lines.append(f"  …ほか {len(rows) - limit} 件（first_hits.json に全部ある）")
    return lines


def impact_lines(stats: list[tuple[float, int, list[float]]], min_offset: float) -> list[str]:
    """ずれを全部の打に足しているために、正解の時刻が間違っている打の数の見積もり。`stats` は、まとまりごとの (ずれ 秒, 本数, 打の時刻の一覧)。"""
    tracks = sum(n for _, n, _ in stats)
    notes = sum(n * len(ts) for _, n, ts in stats)
    big = [(off, n, ts) for off, n, ts in stats if abs(off) >= min_offset]
    big_tracks = sum(n for _, n, _ in big)
    head = sum(n * sum(1 for t in ts if t < 0.050) for _, n, ts in big)
    mid = sum(n * sum(1 for t in ts if 0.050 <= t < 0.110) for _, n, ts in big)
    big_notes = sum(n * len(ts) for _, n, ts in big)
    if not tracks or not notes:
        return []
    return [f"使うトラック {tracks} 本（打 {notes}）のうち、ずれが {min_offset * 1000:.0f} ms 以上のもの {big_tracks} 本（{100.0 * big_tracks / tracks:.1f}%、打 {big_notes}）。",
            f"その中で、頭から 50 ms 未満の打 {head}（1 本あたり {head / max(big_tracks, 1):.2f}）、50〜110 ms の打 {mid}（1 本あたり {mid / max(big_tracks, 1):.2f}）。"
            f"全部の打に対して {100.0 * head / notes:.2f}% と {100.0 * mid / notes:.2f}%。"]


def run(root: Path, workers: int, min_offset: float, use_audio: bool, out_path: Path | None = None) -> int:
    from concurrent.futures import ProcessPoolExecutor

    from drumeval.egmd import EGMD_NOTE_MAP, OFFSETS_CSV, find_index_csv, read_index, read_offsets, recording_group
    from drumeval.labels import load_hits_midi

    base = find_index_csv(root).parent
    measured = read_offsets(base)
    if not measured:
        print(f"ずれの一覧（{base / OFFSETS_CSV}）が無い。先に egmd_offsets.py で測る", file=sys.stderr)
        return 1
    groups: dict[tuple[str, str], list] = {}
    for t in read_index(root):
        if not t.offset_note and t.key in measured:  # 正解の時刻が確かなものだけ。一覧に無い（まだ測っていない）トラックは、数えない
            groups.setdefault(recording_group(t.key), []).append(t)
    info = []  # (まとまり, ずれの中央値, トラック, 打のまとまり)
    for key, tracks in sorted(groups.items()):
        off = float(np.median([t.offset for t in tracks]))
        try:
            notes = note_groups(load_hits_midi(tracks[0].midi, note_map=EGMD_NOTE_MAP))
        except Exception as e:  # noqa: BLE001  壊れたファイルで全体を止めない
            print(f"読めない: {tracks[0].midi}（{e}）", file=sys.stderr)
            continue
        if notes:
            info.append((key, off, tracks, notes))
    if not info:
        print("使えるトラックが無い", file=sys.stderr)
        return 1

    report: list[str] = []

    def emit(lines: list[str] | str = "") -> None:
        for line in [lines] if isinstance(lines, str) else lines:
            print(line, flush=True)
            report.append(line)

    emit(f"## 1. 最初の打の時刻と、ずれ（{len(info)} まとまり ＝ 演奏 × 録音のまとまり。{sum(len(i[2]) for i in info)} 本）")
    emit()
    emit(first_note_table([(notes[0][0], off) for _, off, _, notes in info]))
    emit()
    emit("最初の打が頭から 50 ms 以上で、ずれが 5 ms 以上あるまとまり:")
    emit(late_first_note_list([(notes[0][0], off, key[0], key[1], len(tracks)) for key, off, tracks, notes in info]))
    emit()
    emit(impact_lines([(off, len(tracks), [u for u, _, _ in notes]) for _, off, tracks, notes in info], min_offset))
    results: list[dict] = []
    if use_audio:
        todo = [(key[0], key[1], off, [str(t.audio) for t in tracks], notes) for key, off, tracks, notes in info
                if abs(off) >= min_offset and len(tracks) >= MIN_KITS]
        print(f"音を読む: ずれが {min_offset * 1000:.0f} ms 以上の {len(todo)} まとまり（{sum(len(t[3]) for t in todo)} 本の頭 {READ_SEC} 秒。"
              f"{workers} プロセス）", file=sys.stderr, flush=True)
        pool = ProcessPoolExecutor(workers) if workers > 1 and todo else None
        try:
            for i, res in enumerate(pool.map(_measure_group, todo, chunksize=4) if pool else map(_measure_group, todo), 1):
                if res is not None:
                    results.append(res)
                if i % 50 == 0 or i == len(todo):
                    print(f"  {i} / {len(todo)}", file=sys.stderr, flush=True)
        finally:
            if pool:
                pool.shutdown(wait=False, cancel_futures=True)
        emit()
        emit(f"## 2. 頭の打が鳴っている場所（ずれが {min_offset * 1000:.0f} ms 以上の {len(results)} まとまり。まとまり × 打で数える）")
        emit()
        emit(note_table(results))
        emit()
        emit("「間」の打と、30〜150 ms の打（r: 0 なら MIDI の時刻、1 ならずれた時刻）:")
        emit(between_list(results) or ["  無し"])
        emit()
        emit("## 3. 境目（頭から T ms より前の打は MIDI の時刻のまま、後の打はずれた時刻、と置いたとき）")
        emit()
        emit(boundary_table(results))
        emit()
        emit("境目 50 ms に合わないまとまり:")
        emit(misfit_list(results, 50.0) or ["  無し"])
        details = base / "first_hits.json"
        details.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
        emit()
        emit(f"打ごとの値: {details}")
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("\n".join(report) + "\n", encoding="utf-8")
        print(f"書き出し: {out_path}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("egmd", help="E-GMD のフォルダ（e-gmd-v1.0.0.csv と label_offsets.csv のあるところ）")
    ap.add_argument("--out", default=None, help="画面に出すものを、このファイル（Markdown、UTF-8）にも書く")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--min-offset-ms", type=float, default=10.0, help="音を読んで調べるのは、ずれがこれ以上のまとまり（既定 10）")
    ap.add_argument("--no-audio", action="store_true", help="1 の表（最初の打の時刻と、ずれ）だけを出す。音は読まない")
    args = ap.parse_args(argv)
    return run(Path(args.egmd), args.workers, args.min_offset_ms / 1000.0, not args.no_audio, Path(args.out) if args.out else None)


if __name__ == "__main__":
    raise SystemExit(main())
