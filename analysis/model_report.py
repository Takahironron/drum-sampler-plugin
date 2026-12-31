#!/usr/bin/env python3
"""採譜モデルを変えたときに、標本で、前のモデルと比べる数を、1 つの表にまとめる（2026-12-27）。

採譜モデルを変えると（v6 → v7）、比べる所が多い（`CLAUDE.md` の「採譜モデルを変えたら…」）: 入力の音量と圧縮での崩れ方、生音の
キットで出る余分なタム、キックと同じ位置のタム、オープンのハイハットの位置のシンバル、オープンで刻む所、分け直したステムでの
ハイハットの余分、製品の経路での打の強さと時刻。これを、1 つのコマンドで走らせて、1 つの表にする（前は、道具ごとの出力から、
数を拾っていた）。

使い方（標本は `data/` に取ってあること。作り方は `docs/phase0/評価用ステム一覧.md` の「クラウドでも使える標本」）::

    python analysis/model_report.py <前のモデル.onnx> --work data/results/model_report_v6
    python analysis/model_report.py <新しいモデル.onnx> --work data/results/model_report_v7 --baseline data/results/model_report_v6

- 走らせるもの（どれも、リポジトリの道具を、そのまま呼ぶ。出力は、作業フォルダ `--work` に残る）:
  1. 標本ごとに、採譜だけ（`sweep_transcription.py`。入力は、そのまま／最大値を −15 dBFS に／圧縮して、最大値を 0 dBFS に）。
  2. 製品の経路（`run_eval.py --parts nmfd`）を、StemGMD の標本と、それを分け直したステムで（`--skip-product` で省ける）。
  3. `--egmd <E-GMD のフォルダ>` を付けたときだけ: E-GMD の test の演奏（MIDI）を、学習に使っていない生音のキット（bluebird、brooklyn）で
     鳴らした採点（`eval_egmd.py --sample-kit`。そのままと、`--squash`）。タムとシンバルの打の多い試験。E-GMD は、目録（csv）、MIDI、音
     （WAV）のそろったフォルダ（音は鳴らさないが、`eval_egmd.py` は、音と MIDI の両方があるトラックだけを使う）。MIDI だけの配布物を
     渡すと、何も走らせずに止まる。
- 済んだ段（作業フォルダに、結果の JSON がある段）は、走らせ直さない（`--force` で、作業フォルダの前の結果を消して、全部を
  走らせ直す）。作業フォルダには、モデルのファイルの中身の印（sha256）を書いておき、**別のモデルの結果があるフォルダでは、始めずに
  止まる**（2 つのモデルの数が、1 つの表に混ざらないように。しきい値を選び直したモデル ＝ `.json` が変わったモデル、も、別のモデル
  として扱う）。
- `--baseline <前のモデルの作業フォルダ>` を付けると、どの数にも、前のモデルの数を、かっこの中に並べる。**前のモデルも、同じ標本
  （いまの `data/`）で、この道具を走らせたもの**であること: 標本は、取り直す・作り直すと、変わりうる（分け直したステムは、作るたびに、
  音が少し違う）。曲、正解の打の数、曲ごとの音量と長さが、相手と違う標本は、表の頭に出る。
- 標本のフォルダが無いときは、その標本を飛ばして、表の頭に書く（黙って減らさない）。1 つも無ければ、止まる。
- `--no-run` は、何も走らせずに、作業フォルダにある結果から、表だけを作り直す。
- `make_kit_render_set.py` の既定の標本（タムとシンバルの多い 20 曲）は、入れていない: 選ばれる演奏の多くが、E-GMD の学習の分割で、v7 からは、
  生音のキットで鳴らした音も、学習で見る ＝ 採譜モデルどうしの比べには、使わない（`analysis/README.md`）。クラッシュの多い標本
  （`egmd_crash`）は、同じ道具で、test の演奏 × 学習に使わないキットで作ったもの ＝ 比べに使える。
- **この表は、クラウドの標本での数。区分 A では、何も測らない。聞いて確かめることの代わりには、ならない**（採譜を変える直しは、
  距離の平均と曲の数だけで決めない ＝ `CLAUDE.md`）。Python と C++ の一致（`pipeline_parity.py real`）も、別に走らせる。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from drumeval.console import keep_printing  # noqa: E402

keep_printing()  # 日本語の Windows で、出力をファイルやパイプに向けても、書けない字で止まらないように（ほかの道具は、drumeval の import で入る）

CLASSES = ("kick", "snare", "hihat", "tom", "cymbal")
M0_CLASSES = ("kick", "snare", "hihat")
# 採譜だけを測るときの、入力の条件（`sweep_transcription.py --conditions`）と、表での名前
CONDITIONS = (("gain:0", "そのまま"), ("peak:-15", "最大値を −15 dBFS に"), ("squash:0", "圧縮して、最大値を 0 dBFS に"))
# v7 の学習で使わないキット（`train_transcriber.py --sample-kit-holdout`）。StemGMD の標本の曲の名前は `s01_<キット>_<演奏>`
HOLDOUT_KITS = ("bluebird", "brooklyn")
EGMD_STEPS = (("egmd_kit", "そのまま", ()), ("egmd_kit_squash", "圧縮して、最大値を 0 dBFS に", ("--squash",)))


@dataclass(frozen=True)
class SampleSet:
    key: str        # 作業フォルダの中のファイルの名前に使う
    folder: str     # `--data` からの場所
    name: str       # 表での名前
    product: bool   # 製品の経路（`run_eval.py --parts nmfd`）も走らせるか
    stemgmd: bool = False  # 曲の名前が `s01_<StemGMD のキット>_<演奏>` の標本（学習で使わないキットの曲だけの行を出す）


SETS = (
    SampleSet("stemgmd", "stemgmd_stems", "StemGMD（生音のキット）", True, True),
    SampleSet("stemgmd_extra", "stemgmd_extra", "StemGMD の、別の曲", False, True),
    SampleSet("egmd", "egmd_stems", "E-GMD の録音", False),
    SampleSet("openhat", "egmd_openhat", "E-GMD の、オープンで刻む演奏", False),
    SampleSet("sep_stemgmd", "sep/stemgmd_master", "分け直した StemGMD", True, True),
    SampleSet("sep_stemgmd_extra", "sep/stemgmdx_master", "分け直した、StemGMD の別の曲", False, True),
    SampleSet("sep_egmd", "sep/egmd_master", "分け直した E-GMD", False),
    SampleSet("sep_openhat", "sep/egmd_openhat_master", "分け直した、オープンで刻む演奏", False),
    # `make_kit_render_set.py --pick crash --split test --kit-names bluebird,brooklyn --each-kit --seconds 60`（E-GMD の test の演奏 × 学習に使わないキット）
    SampleSet("crash", "egmd_crash", "クラッシュの多い演奏（生音のキット）", False),
    SampleSet("sep_crash", "sep/egmd_crash_master", "分け直した、クラッシュの多い演奏", False),
)


@dataclass(frozen=True)
class Step:
    name: str
    cmd: tuple[str, ...]
    result: Path    # この JSON が読めれば、済んだ段
    log: Path


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(model: Path) -> dict:
    """モデルの印: 名前と、`.onnx`・`.json` の中身の sha256（しきい値を選び直すと、`.json` が変わる）。"""
    meta = model.with_suffix(".json")
    return {"model": model.stem, "onnx_sha256": _sha256(model), "json_sha256": _sha256(meta) if meta.exists() else None}


def plan(model: Path, data: Path, work: Path, egmd: Path | None, kits_dir: Path | None, product: bool) -> tuple[list[Step], list[SampleSet]]:
    """走らせる段と、フォルダの無い標本を返す。製品の経路（長い）を先に並べる。"""
    py = sys.executable
    steps: list[Step] = []
    missing = [s for s in SETS if not (data / s.folder).is_dir()]
    present = [s for s in SETS if s not in missing]
    if product:
        for s in present:
            if s.product:
                steps.append(Step(f"product_{s.key}", (py, str(HERE / "run_eval.py"), str(data / s.folder), "--model", str(model), "--parts", "nmfd",
                                                       "--out", str(work / f"product_{s.key}.md"), "--json", str(work / f"product_{s.key}.json")),
                                  work / f"product_{s.key}.json", work / f"product_{s.key}.log"))
    if egmd is not None:
        for name, _, extra in EGMD_STEPS:
            cmd = [py, str(HERE / "eval_egmd.py"), str(model), str(egmd), "--split", "test", "--seconds", "60",
                   "--sample-kit", ",".join(HOLDOUT_KITS), *extra, "--json", str(work / f"{name}.json")]
            if kits_dir is not None:
                cmd += ["--sample-kits-dir", str(kits_dir)]
            steps.append(Step(name, tuple(cmd), work / f"{name}.json", work / f"{name}.log"))
    for s in present:
        steps.append(Step(f"sweep_{s.key}", (py, str(HERE / "sweep_transcription.py"), str(model), str(data / s.folder),
                                             "--conditions", ",".join(c for c, _ in CONDITIONS), "--sweep-at", "gain:0",
                                             "--out", str(work / f"sweep_{s.key}.md"), "--json", str(work / f"sweep_{s.key}.json")),
                          work / f"sweep_{s.key}.json", work / f"sweep_{s.key}.log"))
    return steps, missing


def run_steps(steps: list[Step], jobs: int) -> list[Step]:
    """段を、`jobs` 本ずつ並べて走らせる。失敗した段（終了コードが 0 でない、か、結果の JSON が無い）を返す。"""
    env = dict(os.environ)
    env.setdefault("PYTHONUTF8", "1")  # 出力をファイルに向けるので、OS の文字コードで書けない字（—）で止まらないように
    if jobs > 1:
        for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env.setdefault(name, "1")  # 並べて走らせるときは、段ごとの計算を 1 スレッドに（取り合いで、遅くなるので）

    def one(step: Step) -> tuple[Step, int]:
        print(f"{step.name} ...", file=sys.stderr, flush=True)
        with open(step.log, "w", encoding="utf-8") as log:
            code = subprocess.run(step.cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        print(f"{step.name}: 終了コード {code}", file=sys.stderr, flush=True)
        return step, code

    with ThreadPoolExecutor(max_workers=max(jobs, 1)) as pool:
        done = list(pool.map(one, steps))
    return [step for step, code in done if code != 0 or _read_json(step.result) is None]


def _read_json(path: Path):
    """JSON を読む。無いか、読めない（書いている途中で止まった）ときは None。"""
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def result_files(work: Path) -> list[Path]:
    """この道具が、作業フォルダに書く結果の JSON の、全部の場所（標本のフォルダが無い段、`--egmd` を付けていない段のものも）。"""
    return ([work / f"{kind}_{s.key}.json" for s in SETS for kind in ("sweep", "product")]
            + [work / f"{name}.json" for name, _, _ in EGMD_STEPS])


def load_results(work: Path) -> dict:
    """作業フォルダにある結果を読む。無い段は、入らない。"""
    read = _read_json

    out = {"model": read(work / "model.json") or {}, "sweep": {}, "product": {}, "egmd": {}}
    for s in SETS:
        for kind in ("sweep", "product"):
            d = read(work / f"{kind}_{s.key}.json")
            if d is not None:
                out[kind][s.key] = d
    for name, _, _ in EGMD_STEPS:
        d = read(work / f"{name}.json")
        if d is not None:
            out["egmd"][name] = d
    return out


# ---- 数の出し方 ----

def f_measure(n: dict) -> float:
    p = n["hit"] / n["est"] if n["est"] else 0.0
    r = n["hit"] / n["ref"] if n["ref"] else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def m0_of(pooled: dict) -> float | None:
    """打をまとめた M0-1（キック・スネア・ハイハットの F の平均）。"""
    vals = [f_measure(pooled[c]) for c in M0_CLASSES if c in pooled]
    return sum(vals) / len(vals) if vals else None


def is_holdout(song_id: str) -> bool:
    """StemGMD の標本の曲（`s01_bluebird_funk1`）が、v7 の学習で使わないキットの曲か。"""
    parts = song_id.split("_")
    return len(parts) >= 3 and parts[1].startswith(HOLDOUT_KITS)


def holdout_pooled(cond: dict) -> tuple[dict, int] | None:
    """入力の条件 1 つの結果から、学習で使わないキットの曲だけを足した数と、その曲の数。そういう曲が無ければ None。"""
    songs = {sid: v for sid, v in (cond.get("songs") or {}).items() if is_holdout(sid)}
    if not songs:
        return None
    pooled = {}
    for v in songs.values():
        for c, n in v.items():
            t = pooled.setdefault(c, {"ref": 0, "est": 0, "hit": 0})
            for k in t:
                t[k] += n[k]
    return pooled, len(songs)


def sample_mismatch(this: dict, base: dict) -> str | None:
    """2 つのモデルの、同じ標本の結果（`sweep_<標本>.json`）が、同じ音と同じ正解を測ったものかを確かめる。違えば、理由の文を返す。

    標本は、取り直す・作り直すと、変わりうる（分け直したステムは、作るたびに、音が少し違う）。見るのは、曲の名前、曲ごとの正解の打の数、
    曲ごとの音量（RMS。0.1 dB まで）と長さ（0.01 秒まで）。音量と長さは、前の版の道具が書いた結果には無い（無ければ、見ない）。
    """
    songs_t = (this.get("conditions", {}).get("gain:0") or {}).get("songs") or {}
    songs_b = (base.get("conditions", {}).get("gain:0") or {}).get("songs") or {}
    if set(songs_t) != set(songs_b):
        return "曲が違う"
    for sid in songs_t:
        if {c: n["ref"] for c, n in songs_t[sid].items()} != {c: n["ref"] for c, n in songs_b[sid].items()}:
            return f"正解の打の数が違う（{sid}）"
    lv_t, lv_b = this.get("levels"), base.get("levels")
    if lv_t and lv_b:
        for sid in songs_t:
            a, b = lv_t.get(sid), lv_b.get(sid)
            if a is None or b is None:
                continue
            if abs(a["rms_db"] - b["rms_db"]) > 0.1 or abs(a["seconds"] - b["seconds"]) > 0.01:
                return f"音が違う（{sid}: 音量 {a['rms_db']:.2f}／{b['rms_db']:.2f} dBFS、長さ {a['seconds']:.2f}／{b['seconds']:.2f} 秒）"
    return None


def egmd_mismatch(this: dict, base: dict) -> str | None:
    """生音のキットで鳴らした採点（`eval_egmd.py --sample-kit` の json）が、2 つのモデルで、同じ演奏・同じ正解かを確かめる。違えば理由の文、同じなら None。

    この採点は、渡した E-GMD のフォルダにある test の演奏を、全部使う ＝ フォルダの中身が増えると、演奏も、演奏ごとのキットの割り当ても変わる
    （クラウドの E-GMD は一部で、足すことがある。2026-12-23 は 28 の演奏、2026-12-27 は 44）。
    """
    for key, label in (("n_tracks", "演奏の数"), ("seconds", "長さの上限"), ("sample_kit", "キット"), ("split", "分割")):
        if this.get(key) != base.get(key):
            return f"{label}が違う（{this.get(key)}／{base.get(key)}）"
    for c in CLASSES:
        a, b = _get(this, "pooled", c, "ref"), _get(base, "pooled", c, "ref")
        if a != b:
            return f"正解の打の数が違う（{c}: {a}／{b}）"
    return None


def _cond(results: dict | None, key: str, cond: str) -> dict | None:
    return ((results or {}).get("sweep", {}).get(key) or {}).get("conditions", {}).get(cond)


def pair(this, base, fmt) -> str:
    """「このモデルの数（比べる相手の数）」。無い数は「—」、相手が無ければ、かっこを付けない。"""
    if this is None:
        return "—"
    return fmt(this) + (f"（{fmt(base)}）" if base is not None else "")


def _f3(v: float) -> str:
    return f"{v:.3f}"


def _counts(n: dict) -> str:
    """当たり／余分／取りこぼし。"""
    return f"{n['hit']}／{n['est'] - n['hit']}／{n['ref'] - n['hit']}"


def _crash(n: dict) -> str:
    """クラッシュ系の位置に出たもの: シンバル／ハイハットだけ／どちらも無い。"""
    return f"{n['cymbal']}／{n['hihat']}／{n['none']}"


def _open(oh: dict) -> str:
    return f"{oh['hihat']}／{oh['both']}／{oh['cymbal']}／{oh['none']}"


def _get(d, *keys):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


# ---- 表 ----

def render(this: dict, base: dict | None, missing: list[SampleSet], egmd_asked: bool) -> list[str]:
    name = this["model"].get("model", "?")
    base_name = base["model"].get("model", "?") if base else None
    any_sweep = next(iter(this["sweep"].values()), None)
    lines = [f"# 採譜モデルの比べ: `{name}`" + (f"（相手は `{base_name}`）" if base else "") + f"（{date.today().isoformat()}）", ""]
    lines.append(f"- モデル: `{name}`" + ("、しきい値 " + "／".join(f"{c} {v:g}" for c, v in any_sweep["thresholds"].items())
                                       + ("、入力の音量（json）は `" + any_sweep["input_level"] + "`" if any_sweep.get("input_level") else "、入力の音量は、そろえない")
                                       if any_sweep else ""))
    if base:
        lines.append(f"- **かっこの中は、比べる相手（`{base_name}`）の数**（同じ標本、同じ道具）。"
                     + ("**相手は、同じモデル（印が同じ）。**" if base["model"].get("onnx_sha256") == this["model"].get("onnx_sha256")
                        and base["model"].get("json_sha256") == this["model"].get("json_sha256") else ""))
    else:
        lines.append("- 比べる相手は、無い（`--baseline <前のモデルの作業フォルダ>` を付けると、かっこの中に並ぶ）。")
    if base:
        differ = [(s, sample_mismatch(this["sweep"][s.key], base["sweep"][s.key])) for s in SETS if s.key in this["sweep"] and s.key in base["sweep"]]
        differ = [(s, why) for s, why in differ if why]
        if differ:
            lines.append("- **相手と、同じ音・同じ正解で測っていない標本（かっこの中の数とは、比べられない）**: "
                         + "、".join(f"{s.name}（{why}）" for s, why in differ)
                         + "。標本を取り直した・作り直したときは、相手のモデルも、いまの標本で、走らせ直す（別の作業フォルダで）。")
        for key, label, _ in EGMD_STEPS:
            t, b = this["egmd"].get(key), base["egmd"].get(key)
            why = egmd_mismatch(t, b) if t and b else None
            if why:
                lines.append(f"- **5 節の「{label}」は、相手と、同じ演奏で測っていない（かっこの中の数とは、比べられない）**: {why}。"
                             "E-GMD のフォルダの中身を変えたときは、相手のモデルも、いまのフォルダで、走らせ直す（別の作業フォルダで）。")
        absent = [s.name for s in SETS if s.key in this["sweep"] and s.key not in base["sweep"]]
        if absent:
            lines.append("- 相手の作業フォルダに、結果の無い標本（かっこが付かない）: " + "、".join(absent))
    if missing:
        lines.append("- **フォルダが無くて、測っていない標本**: " + "、".join(f"{s.name}（`{s.folder}`）" for s in missing)
                     + "。作り方は `docs/phase0/評価用ステム一覧.md` の「クラウドでも使える標本」。")
    lines += ["- 数は、クラウドの標本でのもの。区分 A では、何も測っていない。聞いて確かめることの代わりには、ならない。", ""]

    sets = [s for s in SETS if s.key in this["sweep"]]

    # 1. 採譜（打をまとめた M0-1）
    lines += ["## 1. 採譜: 打をまとめた M0-1（キック・スネア・ハイハットの F の平均）", "",
              "| 標本 | 曲 | " + " | ".join(n for _, n in CONDITIONS) + " |", "|---|---|" + "---|" * len(CONDITIONS)]
    for s in sets:
        d = this["sweep"][s.key]
        lines.append(f"| {s.name} | {d['n_songs']} | " + " | ".join(
            pair(_get(_cond(this, s.key, c), "m0_pooled"), _get(_cond(base, s.key, c), "m0_pooled"), _f3) for c, _ in CONDITIONS) + " |")
        hold = {c: holdout_pooled(_cond(this, s.key, c) or {}) if s.stemgmd else None for c, _ in CONDITIONS}
        if any(hold.values()):
            n_hold = next(v[1] for v in hold.values() if v)
            cells = []
            for c, _ in CONDITIONS:
                hb = holdout_pooled(_cond(base, s.key, c) or {})
                cells.append(pair(m0_of(hold[c][0]) if hold[c] else None, m0_of(hb[0]) if hb else None, _f3))
            lines.append(f"| 　うち、学習で使わないキット（{'、'.join(HOLDOUT_KITS)}）の曲 | {n_hold} | " + " | ".join(cells) + " |")
    lines += ["", "- v6 は、音の大きい生音のキットで、音量をそろえると上がり（そのまま < 最大値を −15 dBFS に）、圧縮した音で、大きく崩れる。"
              "新しいモデルは、3 つの列が、平らなことを見る（`結果/2026-12-23_採譜v7の準備_圧縮した音と対数メルの床と生音のキット.md`）。",
              "- 分け直したステムの「圧縮して…」の列は、参考（分け直した音を、さらに圧縮した音）。", ""]

    # 2. 種類ごとの数（そのまま）
    lines += ["## 2. 採譜: 種類ごとの「当たり／余分／取りこぼし」（入力は、そのまま）", "",
              "| 標本 | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for s in sets:
        lines.append(f"| {s.name} | " + " | ".join(
            pair(_get(_cond(this, s.key, "gain:0"), "pooled", c), _get(_cond(base, s.key, "gain:0"), "pooled", c), _counts) for c in CLASSES) + " |")
    lines += ["", "- 見る所: 生音のキット（StemGMD）の、タムとキックの「余分」（v6 は、1 つの音を、キックとタムの両方として出す）。"
              "分け直したステムの、ハイハットの「余分」（v7 の条件の小さいモデルは、当たりも余分も増えた ＝ 多ければ、学習し直す前に、"
              "しきい値を試す: `run_eval.py --thresholds hihat=0.9`）。スネアとキックの「当たり」が、減っていないか。", ""]

    # 3. キックと同じ位置のタム
    lines += ["## 3. 採譜: キックと同じ位置のタム／タムの打（採譜の打だけで数える ＝ 正解が要らない）", "",
              "| 標本 | " + " | ".join(n for _, n in CONDITIONS) + " |", "|---|" + "---|" * len(CONDITIONS)]

    def at_kick(n: dict) -> str:
        return f"{n['at_kick']}／{n['hits']}"

    for s in sets:
        lines.append(f"| {s.name} | " + " | ".join(
            pair(_get(_cond(this, s.key, c), "tom_at_kick"), _get(_cond(base, s.key, c), "tom_at_kick"), at_kick) for c, _ in CONDITIONS) + " |")
    lines += ["", "- 本物の演奏では、少ない（E-GMD の正解で、タムが 5 打以上の演奏の 9 割が、タムの 36% 以下）。多いときは、取り違えの疑い"
              "（`結果/2026-12-25_打の強さの正しさ.md` の 16）。", ""]

    # 4. オープンのハイハット
    lines += ["## 4. 採譜: 正解のオープンのハイハットの位置に出たもの（ハイハットだけ／両方／シンバルだけ／無い）", "",
              "| 標本 | そのまま | 圧縮 | 続けて叩かれる打（そのまま） | 続けて叩かれる打（圧縮） |", "|---|---|---|---|---|"]
    for s in sets:
        cells = []
        for field in ("open_hihat", "open_hihat_run"):
            for c in ("gain:0", "squash:0"):
                t, b = _get(_cond(this, s.key, c), field), _get(_cond(base, s.key, c), field)
                cells.append(pair(t if t and t["hits"] else None, b if b and b["hits"] else None, _open))
        lines.append(f"| {s.name} | " + " | ".join(cells) + " |")
    lines += ["", "- 「両方」と「シンバルだけ」は、書き出した MIDI で、その位置に、シンバルのノートがある打。「両方」が多ければ、学習し直す前に、"
              "シンバルのしきい値を試す（`run_eval.py --thresholds cymbal=0.7`）。",
              "- 「続けて叩かれる打」は、オープンで刻む所（1 つ前のハイハットの打もオープンで、1 秒以内）。v6 は、E-GMD の録音では、ほとんどを"
              "「ハイハットだけ」で出すが、圧縮した音と、分け直したステムでは、崩れる。新しいモデルが、ここで崩れていたら、まず、学習の"
              "データに、オープンで刻む演奏が入っているかを見る（`結果/2026-12-25_パート分けの調べ_打の音の行き先と直せる範囲.md` の 12 節）。", ""]

    # 5. 生音のキットで鳴らした E-GMD の演奏
    if this["egmd"]:
        lines += [f"## 5. 採譜: E-GMD の test の演奏（MIDI）を、学習で使わないキット（{'、'.join(HOLDOUT_KITS)}）で鳴らした音", "",
                  "| 入力 | 演奏 | " + " | ".join(CLASSES) + " | M0-1 |", "|---|---|" + "---|" * (len(CLASSES) + 1)]
        for key, label, _ in EGMD_STEPS:
            t, b = this["egmd"].get(key), (base or {}).get("egmd", {}).get(key)
            if t is None:
                continue
            lines.append(f"| {label} | {t['n_tracks']} | " + " | ".join(
                pair(_get(t, "pooled", c), _get(b, "pooled", c), lambda n: f"{f_measure(n):.3f}") for c in CLASSES)
                + f" | {pair(t.get('m0_pooled'), _get(b, 'm0_pooled'), _f3)} |")
        lines += ["", "- 打をまとめた F。タムとシンバルの打の多い試験（StemGMD の標本には、タムが 1〜2 打しか無い）。正解は、MIDI の時刻そのもの。", ""]
    elif egmd_asked:
        lines += ["## 5. 採譜: E-GMD の演奏を、生音のキットで鳴らした音", "", "- 結果が無い（段が失敗した。作業フォルダの `egmd_kit.log` を見る）。", ""]
    else:
        lines += ["## 5. 採譜: E-GMD の演奏を、生音のキットで鳴らした音", "",
                  "- 走らせていない（`--egmd <E-GMD のフォルダ>` を付けると、走る。E-GMD は、音と MIDI のそろったフォルダ）。", ""]

    # 6. 製品の経路
    psets = [s for s in SETS if s.key in this["product"]]
    lines += ["## 6. 製品の経路（`run_eval.py --parts nmfd`。採譜 → パート分け → 合わせ直し → キット → MIDI だけで鳴らす）", ""]
    if not psets:
        lines += ["- 走らせていない（`--skip-product` か、標本のフォルダが無い）。", ""]
    else:
        lines += ["| 項目 | " + " | ".join(s.name for s in psets) + " |", "|---|" + "---|" * len(psets)]

        def row(label: str, getter, fmt) -> None:
            cells = [pair(getter(this["product"][s.key]), getter((base or {}).get("product", {}).get(s.key)), fmt) for s in psets]
            if any(c != "—" for c in cells):
                lines.append(f"| {label} | " + " | ".join(cells) + " |")

        row("曲", lambda d: _get(d, "n_songs"), str)
        row("M0-1（曲ごとの平均。採譜の打）", lambda d: _get(d, "means", "m0_1"), _f3)
        row("MIDI だけの距離（曲ごとの平均）", lambda d: _get(d, "means", "stft_midi"), _f3)
        for c in CLASSES:
            row(f"MIDI にする打 {c}（当たり／余分／取りこぼし）", lambda d, c=c: _get(d, "pooled_midi_hits", c), _counts)
        row("キックと同じ位置のタム／タムの打（MIDI にする打）", lambda d: _get(d, "pooled_tom_at_kick"), at_kick)
        for c in M0_CLASSES:
            row(f"強さの外れた打 {c}（3 dB 超／6 dB 超／比べた打）", lambda d, c=c: _get(d, "pooled_level_off", c),
                lambda n: f"{n['off3']}／{n['off6']}／{n['hits']}")
        for c in M0_CLASSES:
            row(f"時刻の外れた打 {c}（5 ms 超／10 ms 超／比べた打）", lambda d, c=c: _get(d, "pooled_time_off", c),
                lambda n: f"{n['off5']}／{n['off10']}／{n['hits']}")
        for c in CLASSES:
            row(f"立ち上がりの位置の、2 つの決め方の差が 3 ms を超える曲 {c}（曲／ひな形のある曲）", lambda d, c=c: _get(d, "pooled_rise_gap", c),
                lambda n: f"{n['over3']}／{n['songs']}")
        for c in CLASSES:
            row(f"短く鳴る打 {c}（短く鳴る打／打）", lambda d, c=c: _get(d, "pooled_short", c), lambda n: f"{n['short']}／{n['hits']}")
        for c in ("snare", "hihat"):
            row(f"2 つ鳴る打 {c}（2 つ鳴る打／打）", lambda d, c=c: _get(d, "pooled_double", c), lambda n: f"{n['double']}／{n['hits']}")
        row("オープンのハイハットの位置（MIDI にする打。ハイハットだけ／両方／シンバルだけ／無い）",
            lambda d: (lambda oh: oh if oh and oh["hits"] else None)(_get(d, "pooled_midi_open_hihat")), _open)
        row("クラッシュ系の位置（MIDI にする打。シンバル／ハイハットだけ／どちらも無い）", lambda d: _get(d, "pooled_midi_crash") or None, _crash)
        lines += ["", "- 見る所: タムの「余分」と、キックの「強さの外れた打」（v6 は、キックの位置に、元に無いタムを出して、キックが小さくなる）。"
                  "分け直したステムの、強さの外れた打は、スネアとハイハットで、比べた打の数も見る（当たりが増えると、弱い打が、比べる打に入って、"
                  "割合は上がりうる。`結果/2026-12-25_打の強さの正しさ.md` の 17）。",
                  "- **距離の平均だけで、決めない**（余分な打が減った分を大きく数え、抜けた打を小さく数える）。スネアとキックの当たりが減っていたら、"
                  "聞くまで決めない（`結果/2026-12-23_採譜v6_聞き比べの結果と決めたこと.md` の 5）。", ""]

    # 7. クラッシュ系の位置に出たもの
    lines += ["## 7. 採譜: 正解のクラッシュ系の打（crash・splash・china）の位置に出たもの（シンバル／ハイハットだけ／どちらも無い）", ""]
    csets = [s for s in sets if (_get(_cond(this, s.key, "gain:0"), "crash", "hits") or 0)]
    if not csets:
        lines += ["- 数える打のある標本が無い（`data/egmd_crash` の作り方は、`make_kit_render_set.py` の頭の「クラッシュの多い標本」）。", ""]
    else:
        lines += ["| 標本 | 正解の打 | " + " | ".join(n for _, n in CONDITIONS) + " | 余分なシンバル（そのまま） |", "|---|---|" + "---|" * (len(CONDITIONS) + 1)]

        def extra(n: dict) -> str:
            return str(n["est"] - n["hit"])

        for s in csets:
            cells = [pair(_get(_cond(this, s.key, c), "crash"), _get(_cond(base, s.key, c), "crash"), _crash) for c, _ in CONDITIONS]
            lines.append(f"| {s.name} | {_get(_cond(this, s.key, 'gain:0'), 'crash', 'hits')} | " + " | ".join(cells) + " | "
                         + pair(_get(_cond(this, s.key, "gain:0"), "pooled", "cymbal"), _get(_cond(base, s.key, "gain:0"), "pooled", "cymbal"), extra) + " |")
        lines += ["", "- 「どちらも無い」は取りこぼし（その位置では、ほかのパートの音だけが鳴る）、「ハイハットだけ」は取り違え（書き出した MIDI では、ハイハットの"
                  "ノート。正解のハイハットも同じ位置にある打は、取り違えに数えない）。見る所は、分け直したステムの行: v6 は取りこぼしが多い。v7 の条件の小さい"
                  "モデルは、取りこぼしが減って、取り違えが増えた。**シンバルのしきい値を下げるだけでも「どちらも無い」は減るので、余分なシンバルの数と、"
                  "合わせて読む**（`結果/2026-12-31_シンバルの取りこぼし_クラウドの標本での測定.md`）。",
                  "- 打が 10 個ほどしか無い標本の行は、参考。", ""]

    lines += ["## 8. この表に無いもの", "",
              "- E-GMD の test の録音での数（`eval_egmd.py`。全部のデータは、Takahiro の PC）。",
              "- 区分 A（CD 曲のステム。Takahiro の PC）での結果と、聞き比べ。",
              "- Python と C++ の解析の全体の一致（`pipeline_parity.py real`。プラグインで使う前に）。", ""]
    return lines


def egmd_problem(root: Path) -> str | None:
    """`--egmd` のフォルダが、採点に使えない理由の文（使えるなら None）。

    `eval_egmd.py` は、生音のキットで鳴らすときも、音（WAV）と MIDI の両方があるトラックだけを使う（`drumeval.egmd.read_index`）。MIDI だけの
    配布物を渡すと、ほかの長い段が終わった後で、生音のキットの段だけが「トラックが無い」で失敗する（2026-12-31）ので、始める前に確かめる。
    """
    from drumeval.egmd import read_index

    try:
        tracks = read_index(root)
    except FileNotFoundError as e:
        return str(e)
    if any(t.split == "test" for t in tracks):
        return None
    return f"E-GMD のフォルダに、音（WAV）と MIDI の両方がある、test のトラックが無い: {root}（MIDI だけの配布物では、走らない）"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="ONNX の採譜モデル（同じ名前の .json が隣に要る）")
    ap.add_argument("--work", required=True, help="作業フォルダ（段ごとの結果と、表 report.md を書く。モデルごとに、別のフォルダ）")
    ap.add_argument("--baseline", default=None, help="比べる相手のモデルの作業フォルダ（この道具で作ったもの）")
    ap.add_argument("--data", default=str(HERE.parent / "data"), help="標本のフォルダの親（既定は、リポジトリの data/）")
    ap.add_argument("--egmd", default=None, help="E-GMD のフォルダ（目録、MIDI、音）。付けると、生音のキットで鳴らした採点も走らせる")
    ap.add_argument("--sample-kits-dir", default=None, help="StemGMD の「1 打ずつの音」の場所（--egmd のとき。既定は eval_egmd.py と同じ）")
    ap.add_argument("--jobs", type=int, default=min(4, os.cpu_count() or 1), help="並べて走らせる段の数")
    ap.add_argument("--skip-product", action="store_true", help="製品の経路（run_eval.py。長い）を走らせない")
    ap.add_argument("--no-run", action="store_true", help="何も走らせずに、作業フォルダにある結果から、表だけを作り直す")
    ap.add_argument("--force", action="store_true",
                    help="作業フォルダの前の結果を消して、全部を走らせ直す（別のモデルの結果があるフォルダでも、始める）")
    ap.add_argument("--out", default=None, help="表（Markdown）の出力先。省略時は、作業フォルダの report.md")
    args = ap.parse_args(argv)

    model, work, data = Path(args.model), Path(args.work), Path(args.data)
    if args.force and args.no_run:
        print("--force（走らせ直す）と --no-run（走らせない）は、一緒に使えない", file=sys.stderr)
        return 2
    if not model.is_file():
        print(f"モデルが無い: {model}", file=sys.stderr)
        return 2
    base = None
    if args.baseline:
        if not (Path(args.baseline) / "model.json").is_file():
            print(f"比べる相手の作業フォルダに、model.json が無い: {args.baseline}（先に、相手のモデルで、この道具を走らせる）", file=sys.stderr)
            return 2
        base = load_results(Path(args.baseline))
    mark = fingerprint(model)
    work.mkdir(parents=True, exist_ok=True)
    mark_path = work / "model.json"
    if mark_path.exists():
        old = json.loads(mark_path.read_text(encoding="utf-8"))
        same = all(old.get(k) == mark[k] for k in ("onnx_sha256", "json_sha256"))
        if not same and not args.force:
            print(f"作業フォルダ {work} には、別のモデル（{old.get('model')}）の結果がある（.onnx か .json の中身が違う）。"
                  "別のフォルダを指すか、--force で、全部を走らせ直す", file=sys.stderr)
            return 2
    steps, missing = plan(model, data, work, Path(args.egmd) if args.egmd else None,
                          Path(args.sample_kits_dir) if args.sample_kits_dir else None, not args.skip_product)
    if not args.no_run:
        if not any(s.name.startswith("sweep_") for s in steps):
            print(f"標本のフォルダが、1 つも無い: {data}（{'、'.join(s.folder for s in SETS)}）", file=sys.stderr)
            return 1
        if args.egmd and any(s.name.startswith("egmd_") and (args.force or _read_json(s.result) is None) for s in steps):
            why = egmd_problem(Path(args.egmd))
            if why:
                print(why, file=sys.stderr)
                return 2
        mark_path.write_text(json.dumps(mark, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        if args.force:
            # 前の結果を、全部消す（今回は走らせない段のものも ＝ 別のモデルの数が、表に残らないように。失敗した段の、前の結果も）
            for path in result_files(work):
                path.unlink(missing_ok=True)
        todo = [s for s in steps if _read_json(s.result) is None]
        print(f"走らせる段 {len(todo)}（済んでいる段 {len(steps) - len(todo)}）、並べる数 {args.jobs}", file=sys.stderr)
        failed = run_steps(todo, args.jobs)
        if failed:
            for s in failed:
                print(f"失敗した段: {s.name}（出力は {s.log}）", file=sys.stderr)
            return 1
    elif not mark_path.exists():
        print(f"作業フォルダに、結果が無い: {work}", file=sys.stderr)
        return 1
    this = load_results(work)
    if not this["sweep"]:
        print(f"作業フォルダに、採譜の結果（sweep_*.json）が無い: {work}", file=sys.stderr)
        return 1
    text = "\n".join(render(this, base, missing, args.egmd is not None)) + "\n"
    out = Path(args.out) if args.out else work / "report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text, encoding="utf-8")
    print(f"書き出した: {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
