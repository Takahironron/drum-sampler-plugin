#!/usr/bin/env python3
"""標本のフォルダで、採譜だけを、入力の音量としきい値を変えて測る（パート分けも音の書き出しもしないので、速い）。

採譜モデルは、音量をそろえずに対数メルを見る。E-GMD（学習に使った音）は小さく録ってあり（最大値の中央が −15 dBFS、
約 10 ms ごとの RMS の上から 5% の値の中央が −30 dBFS）、学習の増強は −12〜+6 dB。音の大きいステムでは、音量を下げてから
採譜した方が合うことがある（2026-12-19。`docs/phase0/結果/2026-12-19_採譜v6_生音の標本と入力の音量.md`）。この道具は、手元の
ステムで、その効き方を表にする::

    python sweep_transcription.py models/crnn_egmd_v6.onnx data/stems --out data/results/2026-12-19_v6_sweep.md

- 標本は `run_eval.py` と同じ形（`<曲ID>/drums.wav` と、正解 `hits.mid`／`hits.csv` か、疑似正解 `hits_pseudo.csv`）。
  疑似正解は、`run_eval.py` が、パート別ステムのある曲のフォルダに書く。疑似正解の曲では、パート別ステムのある種類だけを数える。
- 区間も `run_eval.py` と同じ（`start.txt` か疑似正解の CSV に書いてある位置から、最大 `--max-seconds` 秒）。
- 数え方は `eval_egmd.py` と同じ: 打をまとめた値（全部の曲の打を足して数える）を主に見る。曲ごとの平均も出す。

出す表:
1. 曲ごとの音量（最大値、p95 ＝ 約 10 ms ごとの RMS の上から 5% の値）と、M0-1（そのまま／音量をそろえたとき）。
2. 入力の条件ごとの F（モデルのしきい値）。条件は、そのまま、一律に下げる（`gain:-12`）、最大値をそろえる（`peak:-15`）、
   p95 をそろえる（`p95:-30`）。`--conditions` で変えられる。終わりの 3 つの列は、(a) 採譜の打のうち、キックと同じ位置のタムの数
   （`metrics.hits_at_same_position`。正解が要らない。採譜が、1 つの音を、キックとタムの両方として出している疑い。2026-12-25）、(b) 正解のオープンのハイハットの
   位置に、採譜が出したもの（`metrics.open_hihat_outcomes`。細かい種類のある正解の曲だけ。かっこの中は、そのうち、続けて叩かれる打 ＝ 1 つ前の
   ハイハットの打もオープンで、1 秒以内。2026-12-25）、(c) 正解のクラッシュ系の位置に、採譜が出したもの（`metrics.crash_outcomes`。
   細かい種類のある正解の曲だけ。シンバル／ハイハットだけ ＝ 取り違え／どちらも無い ＝ 取りこぼし。2026-12-31）。
   `squash:0` は、コンプとリミッターを掛けてから、最大値を 0 dBFS に
   そろえる（録ったままのドラムを、曲から分けたステムの音に寄せる。正解つきの標本で、圧縮した音での崩れ方を見る。2026-12-23）。
   `floor:-50` は、対数メルにする前に、音の最大値より 50 dB 小さい白色雑音と同じだけの、一定の床を足す（`drumeval.infer.input_floor_mel`。
   床の低いモデル ＝ v7 が、分離で残ったごく小さい音を、打として拾うのを抑える試し。2026-12-31。プラグインには無い）。
3. しきい値ごとの F（`--sweep-at` の条件ごと。既定は、そのまま・`peak:-15`・`p95:-30`）。

入力の音量をそろえる処理は、モデルの `.json` の `input_level`（最大値をそろえる。`drumeval.infer`）で、プラグインにも入っている
（2026-12-20）。この道具は、条件を自分で並べて比べるので、json の値には従わない（json の値は、結果の頭に書く）。

`--json` を付けると、表 2 の数（入力の条件ごとの、種類ごとの「正解／出した打／当たり」、M0-1、キックと同じ位置のタム、オープンの
ハイハットの位置に出たもの、クラッシュ系の位置に出たもの ＝ `crash`）と、曲ごとの音量と長さ（`levels`。2 つのモデルが、同じ音を測ったかを、後から確かめるため）を、JSON にも
書く（モデルどうしを比べる `model_report.py` が読む。2026-12-27）。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drumeval import transcription_scores  # noqa: E402
from drumeval.augment import squash  # noqa: E402
from drumeval.features import THRESHOLD_GRID, log_mel, pick_hits  # noqa: E402
from drumeval.infer import (check_input_floor, import_onnxruntime, input_floor_mel, input_gain, level_db, load_meta, model_input_level,  # noqa: E402
                            parse_input_level, resample_to)
from drumeval.labels import M0_CLASSES  # noqa: E402
from drumeval.metrics import OPEN_HIHAT_RUN_SEC, crash_outcomes, hits_at_same_position, open_hihat_outcomes  # noqa: E402
from drumeval.stems import read_stem_songs  # noqa: E402
from stft_distance import load_mono  # noqa: E402

DEFAULT_CONDITIONS = ("gain:0", "gain:-6", "gain:-12", "gain:-18", "peak:-9", "peak:-12", "peak:-15", "peak:-18", "peak:-21",
                      "p95:-24", "p95:-27", "p95:-30", "p95:-33")
DEFAULT_SWEEP_AT = ("gain:0", "peak:-15", "p95:-30")
# `squash:<dBFS>` の条件の圧縮（コンプ ＋ リミッター）の中身は、`drumeval.augment.SQUASH`（`eval_egmd.py --squash` と同じもの）


def condition_gain(x: np.ndarray, hop: int, cond: str) -> float:
    """条件（`gain:-12`、`peak:-15`、`p95:-30`）から、音に掛ける係数を出す。形が違えば ValueError。"""
    kind, sep, value = cond.partition(":")
    if kind == "gain" and sep:
        return 10.0 ** (float(value) / 20.0)
    if condition_floor(cond) is not None:
        return 1.0
    parse_input_level(cond)
    return input_gain(x, hop, cond)


def condition_floor(cond: str) -> float | None:
    """`floor:-50` の条件なら、床の高さ（音の最大値から何 dB か）。ほかの条件は None。範囲の外なら ValueError。"""
    kind, sep, value = cond.partition(":")
    return check_input_floor(float(value)) if kind == "floor" and sep else None


def condition_apply(x: np.ndarray, sr: int, hop: int, cond: str) -> np.ndarray:
    """条件を掛けた音を返す。`squash:0` は、圧縮（`drumeval.augment.SQUASH`）してから、最大値を 0 dBFS にそろえる。ほかは、係数を掛けるだけ。"""
    kind, sep, value = cond.partition(":")
    if kind == "squash" and sep:
        return squash(x, sr, float(value))
    return x * condition_gain(x, hop, cond)


def condition_name(cond: str) -> str:
    kind, _, value = cond.partition(":")
    if kind == "gain":
        return "そのまま" if float(value) == 0.0 else f"{float(value):+g} dB"
    if kind == "squash":
        return f"圧縮して、最大値を {float(value):g} dBFS に"
    if kind == "floor":
        return f"床を、最大値の {float(value):g} dB に"
    return cond


class Tally:
    """種類ごとに、打をまとめた数（正解、推定、対応の付いた打）と、曲ごとの F を持つ。"""

    def __init__(self, classes: tuple[str, ...]):
        self.classes = classes
        self.pooled = {c: [0, 0, 0] for c in classes}
        self.per_song: list[dict[str, float]] = []  # 曲ごとの {種類: F}（ラベルのある種類だけ）
        self.per_song_counts: list[dict[str, list[int]]] = []  # 曲ごとの {種類: [正解, 出した打, 当たり]}（ラベルのある種類だけ）
        self.tom_at_kick = [0, 0]  # キックと同じ位置のタム、タムの打（推定の打だけで数える。正解もラベルも要らない）
        # 正解のオープンのハイハットの位置に出たもの（`metrics.open_hihat_outcomes`。細かい種類のある正解だけ）
        self.open_hihat = {"hits": 0, "hihat": 0, "both": 0, "cymbal": 0, "none": 0}
        self.open_hihat_run = dict(self.open_hihat)  # そのうち、続けて叩かれる打（1 つ前のハイハットの打もオープンで、`OPEN_HIHAT_RUN_SEC` 以内）
        # 正解のクラッシュ系（crash・splash・china）の位置に出たもの（`metrics.crash_outcomes`。細かい種類のある正解だけ）
        self.crash = {"hits": 0, "cymbal": 0, "hihat": 0, "none": 0}

    def add(self, ref, est, labeled: tuple[str, ...]) -> None:
        est = list(est)
        n_at, n_tom = hits_at_same_position(est)
        self.tom_at_kick[0] += n_at
        self.tom_at_kick[1] += n_tom
        for k, n in open_hihat_outcomes(ref, est).items():
            self.open_hihat[k] += n
        for k, n in open_hihat_outcomes(ref, est, after_open_sec=OPEN_HIHAT_RUN_SEC).items():
            self.open_hihat_run[k] += n
        for k, n in crash_outcomes(ref, est).items():
            self.crash[k] += n
        st = transcription_scores(ref, est, self.classes)
        f, counts = {}, {}
        for c in self.classes:
            if c not in labeled:
                continue
            f[c] = st[c].f_measure
            n_hit = int(round(st[c].recall * st[c].n_ref)) if st[c].n_ref and st[c].n_est else 0
            self.pooled[c][0] += st[c].n_ref
            self.pooled[c][1] += st[c].n_est
            self.pooled[c][2] += n_hit
            counts[c] = [st[c].n_ref, st[c].n_est, n_hit]
        self.per_song.append(f)
        self.per_song_counts.append(counts)

    def prf(self, c: str) -> tuple[float, float, float]:
        n_ref, n_est, n_hit = self.pooled[c]
        p = n_hit / n_est if n_est else 0.0
        r = n_hit / n_ref if n_ref else 0.0
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    def m0_pooled(self) -> float:
        return float(np.mean([self.prf(c)[2] for c in M0_CLASSES if c in self.classes]))

    def m0_per_song(self) -> list[float]:
        return [float(np.mean([f[c] for c in M0_CLASSES if c in f])) if any(c in f for c in M0_CLASSES) else float("nan") for f in self.per_song]

    def cells(self) -> list[str]:
        out = []
        for c in self.classes:
            p, r, f = self.prf(c)
            out.append(f"{f:.3f}（{p:.2f}／{r:.2f}）" if self.pooled[c][0] or self.pooled[c][1] else "—")
        return out

    def tom_at_kick_cell(self) -> str:
        n_at, n_tom = self.tom_at_kick
        return f"{n_at}／{n_tom}" if n_tom else "—"

    def summary(self, song_ids: list[str] | None = None) -> dict:
        """表 2 の 1 行の数を、JSON に書く形で返す（`--json`。`model_report.py` が読む）。`song_ids`（`add` した順）があれば、曲ごとの数も。"""
        songs = {}
        if song_ids is not None:
            songs = {"songs": {sid: {c: {"ref": n[0], "est": n[1], "hit": n[2]} for c, n in counts.items()}
                               for sid, counts in zip(song_ids, self.per_song_counts)}}
        return {**songs, "pooled": {c: {"ref": n[0], "est": n[1], "hit": n[2]} for c, n in self.pooled.items()},
                "f": {c: self.prf(c)[2] for c in self.classes},
                "m0_pooled": self.m0_pooled(),
                "m0_per_song_mean": float(np.nanmean(self.m0_per_song())) if self.per_song else float("nan"),
                "tom_at_kick": {"at_kick": self.tom_at_kick[0], "hits": self.tom_at_kick[1]},
                "open_hihat": dict(self.open_hihat), "open_hihat_run": dict(self.open_hihat_run), "crash": dict(self.crash)}

    def open_hihat_cell(self) -> str:
        """「ハイハットだけ／両方／シンバルだけ／無い」。続けて叩かれる打があれば、その分を、かっこの中に。数える打が無ければ「—」。"""
        def text(oh: dict[str, int]) -> str:
            return f"{oh['hihat']}／{oh['both']}／{oh['cymbal']}／{oh['none']}"

        if not self.open_hihat["hits"]:
            return "—"
        return text(self.open_hihat) + (f"（{text(self.open_hihat_run)}）" if self.open_hihat_run["hits"] else "")

    def crash_cell(self) -> str:
        """「シンバル／ハイハットだけ／どちらも無い」。数える打が無ければ「—」。"""
        return f"{self.crash['cymbal']}／{self.crash['hihat']}／{self.crash['none']}" if self.crash["hits"] else "—"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="ONNX の採譜モデル（同じ名前の .json が隣に要る）")
    ap.add_argument("stems_dir", help="標本のフォルダ（run_eval.py と同じ形）")
    ap.add_argument("--out", default=None, help="Markdown の出力先。省略時は標準出力")
    ap.add_argument("--max-seconds", type=float, default=60.0, help="1 曲で使う長さ（秒）")
    ap.add_argument("--only", default=None, help="曲 ID をコンマ区切りで指定すると、その曲だけ測る（例: a01,a07）")
    ap.add_argument("--conditions", default=",".join(DEFAULT_CONDITIONS),
                    help="表 2 の入力の条件（コンマ区切り）。gain:-12 = 一律に 12 dB 下げる、peak:-15 = 最大値を −15 dBFS に、p95:-30 = p95 を −30 dBFS に、"
                         "squash:0 = 圧縮（コンプ ＋ リミッター）してから、最大値を 0 dBFS に、floor:-50 = 最大値より 50 dB 小さい雑音と同じ床を足す")
    ap.add_argument("--sweep-at", default=",".join(DEFAULT_SWEEP_AT), help="表 3（しきい値ごとの F）を出す入力の条件（コンマ区切り）")
    ap.add_argument("--json", default=None, help="表 2 の数（入力の条件ごと）を、JSON でも書く先（model_report.py が読む）")
    args = ap.parse_args(argv)

    conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
    sweep_at = [c.strip() for c in args.sweep_at.split(",") if c.strip()]
    if "gain:0" not in conditions:
        conditions.insert(0, "gain:0")  # 「そのまま」は、いつも出す（比べる相手）
    try:
        for c in (*conditions, *sweep_at):
            condition_apply(np.ones(4), 100, 2, c)
    except ValueError as e:
        print(f"条件の書き方が違う: {e}", file=sys.stderr)
        return 2
    stems_dir = Path(args.stems_dir)
    if not stems_dir.is_dir():
        print(f"フォルダが無い: {stems_dir.resolve()}", file=sys.stderr)
        return 1
    ids = [w.strip() for w in args.only.split(",") if w.strip()] if args.only else None
    songs = read_stem_songs(stems_dir, ids, max_seconds=args.max_seconds)
    if not songs:
        print(f"正解（hits.mid／hits.csv）か疑似正解（hits_pseudo.csv）のある曲が無い: {stems_dir.resolve()}\n"
              "  疑似正解は、python analysis/run_eval.py <フォルダ> を 1 回走らせると、パート別ステムのある曲のフォルダに書かれる", file=sys.stderr)
        return 1

    ort = import_onnxruntime()
    cfg, classes, thr = load_meta(args.model)
    thr_of = (lambda c: thr.get(c, 0.5)) if isinstance(thr, dict) else (lambda c: thr)
    sess = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    audio: list[np.ndarray] = []
    for s in songs:
        print(f"{s.song_id} ...", file=sys.stderr)
        x_full, sr = load_mono(str(s.audio), None)
        x = x_full[int(s.start * sr):][: int(s.seconds * sr)]
        audio.append(np.asarray(resample_to(x, sr, cfg.sr), dtype=np.float64))

    def probabilities(cond: str) -> list[np.ndarray]:
        return [sess.run(None, {in_name: log_mel(condition_apply(x, cfg.sr, cfg.hop, cond), cfg,
                                                 input_floor_mel(x, cfg, condition_floor(cond)))[None]})[0][0] for x in audio]

    def tally(probs: list[np.ndarray], threshold) -> Tally:
        t = Tally(classes)
        for s, prob in zip(songs, probs):
            t.add(s.hits, [h for h in pick_hits(prob, cfg, classes, threshold) if h.time < s.seconds], s.labeled)
        return t

    probs: dict[str, list[np.ndarray]] = {}
    for cond in dict.fromkeys((*conditions, *sweep_at)):
        print(f"入力 {condition_name(cond)} ...", file=sys.stderr)
        probs[cond] = probabilities(cond)
    at_model = {cond: tally(probs[cond], thr) for cond in conditions}

    n_true = sum(1 for s in songs if s.truth == "hits")
    lines = [f"# 採譜だけを、入力の音量としきい値を変えて測った結果（{date.today().isoformat()}）", ""]
    model_level = model_input_level(args.model)
    lines += [f"- モデル: `{Path(args.model).stem}`、しきい値 " + "／".join(f"{c} {thr_of(c):g}" for c in classes)
              + (f"、入力の音量（モデルの json。プラグインが使う条件）は `{model_level}`" if model_level
                 else "、入力の音量は、そろえない（モデルの json に input_level が無い。プラグインが使う条件は「そのまま」）"),
              f"- 標本: `{stems_dir}` の {len(songs)} 曲（正解のある曲 {n_true}、疑似正解の曲 {len(songs) - n_true}）。1 曲 最大 {args.max_seconds:g} 秒",
              "- F は、打をまとめた値（かっこは、適合率／再現率）。M0-1 は、キック・スネア・ハイハットの F の平均。疑似正解の曲では、パート別ステムのある種類だけを数える",
              "- 音量は、モデルが見る音（モノラル、" + f"{cfg.sr:,} Hz）で測る。p95 は、約 10 ms ごとの RMS の、上から 5% の値",
              "- 学習に使った E-GMD の音は、最大値の中央が −15 dBFS、p95 の中央が −30 dBFS（test の 37 本で測った値）", ""]

    # 1. 曲ごとの音量
    show = [c for c in ("gain:0", "peak:-15", "p95:-30") if c in at_model]
    per_song = {c: at_model[c].m0_per_song() for c in show}
    lines += ["## 1. 曲ごとの音量と M0-1", "",
              "| 曲 | 正解 | 最大値（dBFS） | p95（dBFS） | RMS（dBFS） | " + " | ".join(f"M0-1（{condition_name(c)}）" for c in show) + " |",
              "|---|---|---|---|---|" + "---|" * len(show)]
    peaks, p95s = [], []
    levels: dict[str, dict[str, float]] = {}  # 曲ごとの音量と長さ（`--json`。同じ音を測ったかを、後から確かめられるように）
    for i, (s, x) in enumerate(zip(songs, audio)):
        peak, p95 = level_db(x, cfg.hop, "peak"), level_db(x, cfg.hop, "p95")
        rms = 10.0 * np.log10(max(float(np.mean(x**2)), 1e-30))
        peaks.append(peak)
        p95s.append(p95)
        levels[s.song_id] = {"peak_db": round(float(peak), 2), "p95_db": round(float(p95), 2), "rms_db": round(float(rms), 2),
                             "seconds": round(x.size / cfg.sr, 3)}
        lines.append(f"| {s.song_id} | {'正解' if s.truth == 'hits' else '疑似正解'} | {peak:.1f} | {p95:.1f} | {rms:.1f} | "
                     + " | ".join(f"{per_song[c][i]:.3f}" for c in show) + " |")
    lines += ["", f"- 最大値の中央 {np.median(peaks):.1f} dBFS（{min(peaks):.1f}〜{max(peaks):.1f}）、p95 の中央 {np.median(p95s):.1f} dBFS（{min(p95s):.1f}〜{max(p95s):.1f}）", ""]

    # 2. 入力の条件ごとの F
    lines += ["## 2. 入力の音量ごとの F（モデルのしきい値）", "",
              "| 入力 | " + " | ".join(classes) + " | M0-1 | 曲ごとの M0-1 の平均 | キックと同じ位置のタム／タムの打 | オープンのハイハットの位置（ハイハットだけ／両方／シンバルだけ／無い。かっこの中は、続けて叩かれる打） | クラッシュ系の位置（シンバル／ハイハットだけ／どちらも無い） |", "|---|" + "---|" * (len(classes) + 5)]
    for cond in conditions:
        t = at_model[cond]
        lines.append(f"| {condition_name(cond)} | " + " | ".join(t.cells()) + f" | {t.m0_pooled():.3f} | {np.nanmean(t.m0_per_song()):.3f} | {t.tom_at_kick_cell()} | {t.open_hihat_cell()} | {t.crash_cell()} |")
    lines += ["", "- 数えた正解の打: " + "、".join(f"{c} {at_model['gain:0'].pooled[c][0]}" for c in classes),
              "- 「キックと同じ位置のタム」は、採譜の打のうち、キックの打と同じ位置（30 ms 以内）にあるタムの数（全部の曲の合計。打点だけで数える ＝ 正解が要らない。"
              "疑似正解の曲でも、全部の打を数える）。本物の演奏では、少ない（E-GMD の正解で、タムが 5 打以上の演奏の 9 割が、タムの 36% 以下）。"
              "多いときは、採譜が、1 つの音を、キックとタムの両方として出している疑いがある（音の大きいステムで出やすい ＝ 入力の音量で、数が変わるかを見る。"
              "`docs/phase0/結果/2026-12-25_打の強さの正しさ.md` の 16）",
              "- 「オープンのハイハットの位置」は、正解のオープンのハイハットの位置（50 ms 以内）に、採譜が出したもの（全部の曲の合計。"
              "ハイハットだけ／ハイハットとシンバルの両方／シンバルだけ／どちらも無い。正解に、シンバルが同じ位置にある打は、数えない。"
              "正解に、細かい種類のある曲だけ ＝ 疑似正解の曲は、入らない）。シンバルが出ると、書き出した MIDI では、その位置に、シンバルの"
              "ノートがある。v6 は、生音のキットで出す。かっこの中は、そのうち、続けて叩かれる打（1 つ前のハイハットの打もオープンで、"
              f"{OPEN_HIHAT_RUN_SEC:g} 秒以内 ＝ オープンで刻む所。v6 は、E-GMD の録音では、ほとんどを、ハイハットとして出す）"
              "（`docs/phase0/結果/2026-12-25_パート分けの調べ_打の音の行き先と直せる範囲.md` の 10.4）",
              "- 「クラッシュ系の位置」は、正解のクラッシュ系の打（crash・splash・china）の位置（50 ms 以内）に、採譜が出したもの（全部の曲の合計。"
              "シンバル／ハイハットだけ ＝ 取り違え／どちらも無い ＝ 取りこぼし。正解のハイハットも同じ位置にある打は、取り違えに数えない。正解に、細かい種類の"
              "ある曲だけ）。2 つ目と 3 つ目は、音量としきい値の置き方でも動くので、cymbal の適合率（余分）と、合わせて読む"
              "（`docs/phase0/結果/2026-12-31_シンバルの取りこぼし_クラウドの標本での測定.md`）", ""]

    # 3. しきい値ごとの F
    lines += ["## 3. しきい値ごとの F", ""]
    for cond in sweep_at:
        lines += [f"### 入力: {condition_name(cond)}", "", "| しきい値 | " + " | ".join(classes) + " | M0-1 |", "|---|" + "---|" * (len(classes) + 1)]
        best = {c: (-1.0, 0.0) for c in classes}
        for th in THRESHOLD_GRID:
            t = tally(probs[cond], th)
            lines.append(f"| {th:g} | " + " | ".join(t.cells()) + f" | {t.m0_pooled():.3f} |")
            for c in classes:
                f = t.prf(c)[2]
                if f > best[c][0]:
                    best[c] = (f, th)
        t = tally(probs[cond], thr)
        lines.append("| モデルの値 | " + " | ".join(t.cells()) + f" | {t.m0_pooled():.3f} |")
        lines += ["", "- F が最も高いしきい値: " + "、".join(f"{c} {best[c][1]:g}（{best[c][0]:.3f}）" for c in classes), ""]

    if args.json:
        summary = {"model": Path(args.model).stem, "stems_dir": str(stems_dir), "n_songs": len(songs), "n_true": n_true,
                   "max_seconds": args.max_seconds, "classes": list(classes), "thresholds": {c: float(thr_of(c)) for c in classes},
                   "input_level": str(model_level) if model_level else None, "levels": levels,
                   "conditions": {cond: {"name": condition_name(cond), **at_model[cond].summary([s.song_id for s in songs])} for cond in conditions}}
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"書き出した: {args.json}", file=sys.stderr)

    text = "\n".join(lines) + "\n"
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"書き出した: {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
