#!/usr/bin/env python3
"""プラグイン側の解析（C++: パート分け → 打点の合わせ直し → 切り出し → キット → 強さ）が、Python の参照実装
（`drumeval.analyzer.analyze`）と同じ結果を出すかを確かめる。

解析は Python で作り、区分 A の聞き比べと回帰テストで確かめてきた。プラグインで同じ結果を出せなければ、確かめた音は製品に
移らない。CI（`.github/workflows/analyze-parity.yml`）で毎回確かめる。変えるときは Python と C++ の両方を変える。

使い方::

    python analyze_parity.py make  作業フォルダ        # 検査用のステム（合成音）と打点、Python の結果を書く
    AnalyzeTest 作業フォルダ/<名前>.wav 作業フォルダ/<名前>_hits.csv 作業フォルダ/cpp_<名前>     # ステムごとに
    python analyze_parity.py check 作業フォルダ        # 比べる（違えば終了コード 1）
    python analyze_parity.py run   作業フォルダ --tool <AnalyzeTest の実行ファイル>     # 上の 3 つを続けて行う

- 検査用のステムは合成音の 5 本: 44.1 kHz（タムのパートあり）、48 kHz（タムの打が 4 つ未満 = タムのパート無し）、22.05 kHz（窓 1024）、
  音の端に打のあるもの（`EDGE_HITS`。音の外を無音として位置を合わせる所と、キットの音の候補の決まりを通す）、
  キックが、余韻の消える前に次の打が来る間隔で並ぶもの（`CUT_GAPS`。キットの音の選び方の「切れた音しか無い区分では、最も長い音」を
  通す。他の 4 本は、この分岐を 1 区分しか通らない）。最も長い音が、同じ長さ（サンプル数）でいくつもある区分（その中の普通の音を選ぶ）も、
  このステムが通す（本物の録音では、ほとんど出来ない: クラウドの標本の 34 曲に、1 区分も無い。合わせ直した時刻が、打ごとに少しずつ違う
  ため。このステムは、間隔を 2 通りにして、同じ長さの音が出来やすくしてある）。どちらの区分も、足りているかを、検査の中で数える
  （`check_cut_groups`）。
  打点は、正解に時刻の揺れ・取りこぼし・誤検出を足したもの（採譜の結果に似せる）。32 bit float の WAV と CSV なので、
  Python と C++ は同じ値を読む。
- `--stems-dir data/egmd_stems`（`drums.wav` と `hits.mid` のあるフォルダの集まり）を付けると、本物の録音でも比べる
  （`--max-stems` 本、頭から `--stem-seconds` 秒）。
- 比べるもの:
    - パート別の波形（残差を含む）と、分離の確からしさの材料（`kept`／`claimed`）
    - 打点: 数、種類、強さ（1〜127。同じ値）、時刻、ピーク（dB）、分離の確からしさ、音が無くて除いた打の数
    - キット: 選んだ音（元の時刻）、波形（丸める前の値）、ピーク、特徴、特徴の平均と標準偏差、強さの範囲、
      書き出したファイル（`kit.json` と 24 bit の WAV。C++ の `saveKit` と Python の `save_kit`）
    - 打点の MIDI（`hits.mid`。バイト列が同じか。C++ の `hitsToMidi` と Python の `save_hits_midi`）と、まとめ（`analysis.json`）
  倍精度どうしで、差は丸めの分だけのはず（足す順や、対数・三角関数の最後の桁の違い）。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drumeval import Hit  # noqa: E402
from drumeval.analyzer import analyze, save_analysis  # noqa: E402
from drumeval.extract import TAIL_CUT_DB, confident_segments, segment_features, tail_level_db  # noqa: E402
from drumeval.labels import COARSE_CLASSES, load_hits, load_hits_csv, to_coarse  # noqa: E402
from drumeval.synth import random_pattern, render  # noqa: E402
from stft_distance import load_mono  # noqa: E402

WAVE_TOLERANCE = 1e-9  # 波形の差の上限（振幅 1 に対して）。丸めの順の違いは 1e-12 程度
STATS_TOLERANCE = 1e-8  # kept／claimed の差の上限（その曲の最大値に対する比）
TIME_TOLERANCE = 1e-9  # 打点の時刻の差の上限（秒）
VALUE_TOLERANCE = 1e-8  # ピーク（dB）、分離の確からしさ、特徴、強さの範囲の差の上限
MIDI_OFFSETS = {"fewtoms_48000": 1.25}  # hits.mid の時刻に足す秒数（解析した区間がファイルの途中から始まるとき）。書いていないステムは 0
SYNTH_STEMS = (("toms_44100", 20.0), ("fewtoms_48000", 12.0), ("small_22050", 9.0), ("ends_44100", 8.0),
               ("cuts_44100", 24.0))  # (名前_サンプリング周波数, 秒)
# 「cuts」のステムの、キックの打の間隔（秒。この 2 つから乱数で選ぶ）。合成のキックの余韻（−35 dB まで下がるのに、0.3〜1.2 秒。打ごとに違う）
# より短いものが多いので、切り出したキックの音は、ほとんどが、余韻の途中で切れる（＝ キットの音の候補が、切れた音しか無い区分ばかりになる）。
# 間隔が 2 通りなので、同じ区分（音量が近い。3 打ほど）の中に、長い音と短い音が混ざり、長い音が同じ長さで 2 つ以上ある区分も出来る
# （間隔を 3〜4 通りにすると、同じ長さの音のある区分が、種によっては 1 つも出来ない）
CUT_GAPS = (0.2, 0.33)
# 「cuts」のステムのキックの 24 区分のうち、これより少なければ、ステムの作りが悪い（検査が、選び方の分岐を通っていない）:
MIN_CUT_GROUPS = 10  # 切れた音しか無く、長さの違う音のある区分（いまの種で 22）
MIN_TIE_GROUPS = 2  # そのうち、最も長い音が、同じ長さで 2 つ以上ある区分（いまの種で 4）
# 「ends」のステムの、音の端の打（秒。負の値は、終わりからの秒数）:
#   頭のキック = 音の外を無音として位置を合わせ、切り出しの頭を無音で埋めて、キットの音にする打（合わせた時刻が、頭から 2 ms 以内に
#     来る位置に置く。このステムのキックは、パート分けの前ぶれの分、立ち上がりの約 3 ms 前が打点になる）
#   頭のスネア = 合わせると打点が音の頭より前に来る（同じく、前ぶれの分）ので、合わせない打。キットの音にしない
#   終わりの間際のハイハット（終わりまで 30 ms）= 位置は合わせるが、切り出さない打
#   終わりの間際のキック（終わりまで 90 ms）= 切り出さない打
#   終わりの間際にしか無いシンバル = それでも使う打
EDGE_HITS = ((0.0035, "kick"), (0.004, "snare"), (-0.03, "hihat_closed"), (-0.09, "kick"), (-0.12, "crash"))
EDGE_HIT_SHIFT = 0.003  # 端の打の、採譜の時刻のずれ（採譜の刻みのぶん）


def make_stem(name: str, seconds: float, seed: int) -> tuple[np.ndarray, int, list[Hit]]:
    """合成のドラムのステムと、採譜の結果に似せた打点。"""
    kind, sr_text = name.split("_")
    sr = int(sr_text)
    rng = np.random.default_rng(seed)
    truth: list[Hit] = []
    t = 0.0
    while t < seconds - 1.0:  # テンポの違う区間をつなぐ
        seg = random_pattern(rng, min(6.0, seconds - t))
        truth += [Hit(h.time + t, h.cls, h.velocity) for h in seg]
        t += 6.5
    if kind == "fewtoms":  # タムの打を 2 つだけ残す（4 つ未満ならタムのパートを作らない）
        toms = [h for h in truth if to_coarse(h.cls) == "tom"]
        truth = [h for h in truth if to_coarse(h.cls) != "tom"] + toms[:2]
    elif sum(1 for h in truth if to_coarse(h.cls) == "tom") < 6:  # タムのパートができるだけの打を足す
        truth += [Hit(float(rng.uniform(0.5, seconds - 1.0)), "tom_mid", int(rng.integers(60, 128))) for _ in range(6)]
    if kind == "ends":  # 音の端の打だけを端に置く（他の打は端から離す。シンバルは、終わりの間際の 1 打だけにする）
        truth = [h for h in truth if 0.3 < h.time < seconds - 0.5 and to_coarse(h.cls) != "cymbal"]
        truth += [Hit(t if t >= 0 else seconds + t, cls, 110) for t, cls in EDGE_HITS]
    if kind == "cuts":  # キックを、余韻が消える前に次の打が来る間隔で並べ直す（間隔は何通りか）
        truth = [h for h in truth if to_coarse(h.cls) != "kick"]
        t = 0.4
        while t < seconds - 1.0:
            truth.append(Hit(t, "kick", int(rng.integers(50, 128))))
            t = round(t + float(rng.choice(CUT_GAPS)), 2)
    truth.sort(key=lambda h: h.time)
    x = render(truth, sr=sr, duration=seconds, variation=0.6, seed=seed + 1)
    x = x + 1e-4 * rng.standard_normal(x.size)  # 録音と同じく、薄い雑音を足す
    x = 0.5 * x / (np.max(np.abs(x)) + 1e-9)
    x = x[: x.size - (seed % 89)]  # 長さを 1 本ずつ変える（STFT の端の扱いを通す）
    # 採譜の結果に似せる: 時刻の揺れ（±6 ms）、取りこぼし（5%）、誤検出（3%）
    hits = [Hit(float(h.time + rng.uniform(-0.006, 0.006)), to_coarse(h.cls), None) for h in truth if rng.random() >= 0.05]
    for _ in range(max(len(truth) * 3 // 100, 1)):
        hits.append(Hit(float(rng.uniform(0.0, seconds - 0.2)), str(rng.choice(["kick", "snare", "hihat", "cymbal"])), None))
    if kind == "ends":  # 端の打は、取りこぼしにも誤検出にも任せず、決まった時刻で入れる（採譜の刻みのぶん、少しずらす）
        hits = [h for h in hits if 0.2 < h.time < seconds - 0.4 and h.cls != "cymbal"]
        hits += [Hit((t if t >= 0 else seconds + t) + EDGE_HIT_SHIFT, to_coarse(cls), None) for t, cls in EDGE_HITS]
    hits = [h for h in hits if 0.0 <= h.time < x.size / sr]
    hits.sort(key=lambda h: h.time)
    return x, sr, hits


def write_inputs(work: Path, name: str, x: np.ndarray, sr: int, hits: list[Hit]) -> None:
    import soundfile as sf

    sf.write(work / f"{name}.wav", x.astype(np.float32), sr, subtype="FLOAT")
    with open(work / f"{name}_hits.csv", "w", encoding="utf-8", newline="\n") as f:
        f.write("time_sec,class\n")
        for h in hits:
            f.write(f"{h.time!r},{to_coarse(h.cls)}\n")  # repr は、読み戻すと同じ値になる桁数で書く


def _or_nan(values: list) -> np.ndarray:
    return np.array([np.nan if v is None else float(v) for v in values], dtype=np.float64)


def analyze_keeping_candidates(x: np.ndarray, sr: int, hits: list[Hit]):
    """`analyze` の結果と、そのときキットの音の候補になった区間（`build_kit_by_level` に渡ったもの）。検査用のステムの確かめに使う。"""
    import drumeval.analyzer as analyzer

    candidates: list = []
    build = analyzer.build_kit_by_level

    def keep(segments, *args, **kwargs):
        candidates.extend(segments)
        return build(segments, *args, **kwargs)

    analyzer.build_kit_by_level = keep
    try:
        return analyze(x, sr, hits=hits), candidates
    finally:
        analyzer.build_kit_by_level = build


def check_cut_groups(name: str, a, candidates: list) -> None:
    """「cuts」のステムが、キットの音の選び方の「切れた音しか無い区分では、最も長い音を選ぶ」を通っていることを確かめる
    （通っていなければ、検査用のステムの作りが悪い）。区分けは `build_kit_by_level` と同じ（音量の順に、同じ数ずつ）。"""
    segs = confident_segments([s for s in candidates if s.cls == "kick"])
    layers = a.kit.parts.get("kick", [])
    chosen = set(layers[0].source_times) if layers else set()
    problems = []
    if not chosen or len(segs) <= len(chosen):
        problems.append(f"キックの候補が、キットの音の数より多くない（候補 {len(segs)}、キットの音 {len(chosen)}）")
    else:
        peaks = np.array([segment_features(s.audio, a.sr)[0] for s in segs])
        n_cut = n_mixed = n_ties = 0
        for group in np.array_split(np.argsort(peaks, kind="stable"), len(chosen)):
            if any(tail_level_db(segs[i].audio, a.sr) < TAIL_CUT_DB for i in group):
                continue
            sizes = sorted(segs[i].audio.size for i in group)
            picked = [segs[i].audio.size for i in group if segs[i].time in chosen]
            if picked != [sizes[-1]]:
                problems.append(f"切れた音しか無い区分で、最も長い音が選ばれていない（長さ {sizes}、選ばれた音 {picked}）")
            n_cut += 1
            n_mixed += sizes[0] != sizes[-1]
            n_ties += sizes[0] != sizes[-1] and sizes.count(sizes[-1]) > 1
        if n_mixed < MIN_CUT_GROUPS:
            problems.append(f"切れた音しか無く、長さの違う音のある区分が少ない（{n_mixed}。{MIN_CUT_GROUPS} 以上のはず）")
        if n_ties < MIN_TIE_GROUPS:
            problems.append(f"最も長い音が、同じ長さで 2 つ以上ある区分が少ない（{n_ties}。{MIN_TIE_GROUPS} 以上のはず）")
        print(f"{name}: キックの {len(chosen)} 区分のうち、切れた音しか無い区分 {n_cut}（そのうち、長さの違う音のある区分 {n_mixed}、"
              f"最も長い音が同じ長さで 2 つ以上ある区分 {n_ties}）")
    if problems:
        raise SystemExit(f"{name}: " + "／".join(problems))


def python_reference(work: Path, name: str) -> dict:
    """C++ のプログラムと同じ入力（WAV と CSV）を読んで、Python の参照実装で解析する。結果を `python_<名前>.npz` などに書く。"""
    x, sr = load_mono(str(work / f"{name}.wav"), None)
    a, candidates = analyze_keeping_candidates(x, sr, load_hits_csv(work / f"{name}_hits.csv"))
    parts = [n for n in a.parts if n != "residual"]
    names = parts + ["residual"]
    kit_samples = [s for layers in a.kit.parts.values() for layer in layers for s in layer.samples]
    np.savez(
        work / f"python_{name}.npz",
        parts=np.stack([a.parts[n] for n in names]), names=np.array(names),
        kept=np.stack([a.sep_stats["kept"][n] for n in parts]), claimed=np.stack([a.sep_stats["claimed"][n] for n in parts]),
        hit_times=np.array([h.time for h in a.hits], dtype=np.float64), hit_classes=np.array([h.cls for h in a.hits]),
        hit_velocities=np.array([h.velocity for h in a.hits], dtype=np.int64),
        hit_levels=_or_nan(a.levels_db), hit_confidence=_or_nan(a.confidence),
        kit_samples=np.concatenate(kit_samples) if kit_samples else np.zeros(0),
    )
    # キット・MIDI・まとめ（製品の形式）。MIDI の時刻に足す秒数は、1 本だけ 0 でない値にする（その経路も通す）
    midi_offset = MIDI_OFFSETS.get(name, 0.0)
    save_analysis(a, work / f"python_kit_{name}", offset_sec=midi_offset)
    meta = {"sr": sr, "seconds": a.duration, "names": names, "hits": len(a.hits), "dropped": a.n_dropped, "midi_offset": midi_offset,
            "kit_lengths": {c: [int(s.size) for layer in layers for s in layer.samples] for c, layers in a.kit.parts.items()},
            "timings_sec": a.timings}
    (work / f"python_{name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if name.startswith("ends_"):
        check_edge_hits(name, a)
    if name.startswith("cuts_"):
        check_cut_groups(name, a, candidates)
    return meta


def check_edge_hits(name: str, a) -> None:
    """「ends」のステムが、端の打の決まりを全部通っていることを確かめる（通っていなければ、検査用のステムの作りが悪い）。"""
    sources = {c: [(t, s) for layer in layers for t, s in zip(layer.source_times, layer.samples)] for c, layers in a.kit.parts.items()}
    times = {c: sorted(t for t, _ in v) for c, v in sources.items()}
    at_head = {c: [h.time for h in a.hits if h.cls == c and h.time < 0.05] for c in ("kick", "snare")}
    at_end = {c: [h.time for h in a.hits if h.cls == c and h.time > a.duration - 0.15] for c in ("kick", "hihat")}
    problems = []
    head_kick = [s for t, s in sources.get("kick", []) if t < 0.05]
    if not (len(at_head["kick"]) == 1 and at_head["kick"][0] < 0.002 and len(head_kick) == 1):
        problems.append(f"頭のキックが、位置を合わせてキットの音になっていない: 打 {at_head['kick']}、キットの音 {times.get('kick', [])[:2]}")
    elif not (np.all(head_kick[0][:20] == 0.0) and np.any(head_kick[0][:200] != 0.0)):
        problems.append("頭のキックの音の頭が、無音で埋まっていない")
    if not (len(times.get("snare", [])) >= 4 and times["snare"][0] > 0.05 and at_head["snare"] == [0.004 + EDGE_HIT_SHIFT]):
        problems.append(f"頭のスネア（合わせない打）が、動いているか、キットの音になっている: 打 {at_head['snare']}、キットの音 {times.get('snare', [])[:2]}")
    if not (len(at_end["hihat"]) == 1 and abs(at_end["hihat"][0] - (a.duration - 0.03)) < 0.01 and at_end["hihat"][0] not in times.get("hihat", [])
            and len(times.get("hihat", [])) >= 2 and times["hihat"][-1] < a.duration - 0.15):
        problems.append(f"終わりの間際のハイハットが、合わせ直されていないか、キットの音になっている: 打 {at_end['hihat']}、キットの音 {times.get('hihat', [])[-2:]}")
    if not (len(at_end["kick"]) == 1 and len(times.get("kick", [])) >= 2 and times["kick"][-1] < a.duration - 0.15):
        problems.append(f"終わりの間際のキックが、キットの音になっている: 打 {at_end['kick']}、キットの音 {times.get('kick', [])[-2:]}")
    if not (len(times.get("cymbal", [])) == 1 and times["cymbal"][0] > a.duration - 0.15):
        problems.append(f"終わりの間際にしか無いシンバルが、キットの音になっていない: {times.get('cymbal')}")
    if problems:
        raise SystemExit(f"{name}: " + "／".join(problems))


def cmd_make(work: Path, seed: int, stems_dir: Path | None, max_stems: int, stem_seconds: float) -> int:
    work.mkdir(parents=True, exist_ok=True)
    names: list[str] = []
    for i, (name, seconds) in enumerate(SYNTH_STEMS):
        x, sr, hits = make_stem(name, seconds, seed + 10 * i + 3)
        write_inputs(work, name, x, sr, hits)
        names.append(name)
    if stems_dir is not None:  # 本物の録音（評価用のステムのフォルダ）
        for d in sorted(p for p in stems_dir.iterdir() if (p / "drums.wav").exists() and (p / "hits.mid").exists())[:max_stems]:
            x, sr = load_mono(str(d / "drums.wav"), None)
            x = x[: int(stem_seconds * sr)]
            hits = [h for h in load_hits(d / "hits.mid") if 0.0 <= h.time < x.size / sr and to_coarse(h.cls) in COARSE_CLASSES]
            if not hits:
                continue
            write_inputs(work, d.name, x, sr, hits)
            names.append(d.name)
    for name in names:
        meta = python_reference(work, name)
        n_kit = sum(len(v) for v in meta["kit_lengths"].values())
        print(f"書き出した: {name}（{meta['seconds']:.1f} 秒、{meta['sr']} Hz、打 {meta['hits']}（除いた打 {meta['dropped']}）、"
              f"パート {'／'.join(meta['names'])}、キットの音 {n_kit}）")
    (work / "stems.json").write_text(json.dumps(names, ensure_ascii=False), encoding="utf-8")
    return 0


def _max_diff(got, want) -> float:
    """2 つの並びの差の最大。値の無い所（NaN／None）が食い違えば無限大。"""
    got, want = (np.array([np.nan if v is None else v for v in np.asarray(a, dtype=object).ravel()], dtype=np.float64) for a in (got, want))
    if got.shape != want.shape or np.any(np.isnan(got) != np.isnan(want)):
        return float("inf")
    both = ~np.isnan(got)
    return float(np.max(np.abs(got[both] - want[both]))) if np.any(both) else 0.0


def _read_cpp_hits(path: Path) -> dict:
    times, classes, velocities, levels, confidence = [], [], [], [], []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            times.append(float(row["time_sec"]))
            classes.append(row["class"])
            velocities.append(int(row["velocity"]))
            levels.append(float(row["level_db"]) if row["level_db"] else None)
            confidence.append(float(row["confidence"]) if row["confidence"] else None)
    return {"times": times, "classes": classes, "velocities": velocities, "levels": levels, "confidence": confidence}


def _compare_hits(ref, cpp_dir: Path, info: dict, meta: dict) -> tuple[list[str], str]:
    problems: list[str] = []
    got = _read_cpp_hits(cpp_dir / "hits.csv")
    if info.get("dropped") != meta["dropped"]:
        problems.append(f"音が無くて除いた打の数が違う（C++ {info.get('dropped')}、Python {meta['dropped']}）")
    if got["classes"] != [str(c) for c in ref["hit_classes"]]:
        return problems + [f"打の数か種類の並びが違う（C++ {len(got['classes'])}、Python {ref['hit_classes'].size}）"], ""
    n_velocity = int(np.sum(np.asarray(got["velocities"], dtype=np.int64) != ref["hit_velocities"]))
    if n_velocity:
        problems.append(f"強さの違う打が {n_velocity}")
    d_time = _max_diff(got["times"], ref["hit_times"])
    if not d_time <= TIME_TOLERANCE:
        problems.append(f"時刻の差 {d_time:.2e} 秒 > {TIME_TOLERANCE:g}")
    d_value = max(_max_diff(got["levels"], ref["hit_levels"]), _max_diff(got["confidence"], ref["hit_confidence"]))
    if not d_value <= VALUE_TOLERANCE:
        problems.append(f"ピークか確からしさの差 {d_value:.2e} > {VALUE_TOLERANCE:g}")
    return problems, f"打 {len(got['times'])}（除いた打 {info.get('dropped')}）: 時刻の差の最大 {d_time:.2e} 秒、ピーク・確からしさの差の最大 {d_value:.2e}、強さは同じ"


def compare_kit_folders(py_dir: Path, cpp_kit_dir: Path) -> tuple[list[str], str]:
    """書き出したキット（`kit.json` と 24 bit の WAV）を、フォルダどうしで比べる。返り値は (食い違いの一覧, 1 行の要約)。"""
    import soundfile as sf

    problems: list[str] = []
    if not (cpp_kit_dir / "kit.json").exists():
        return [f"kit.json が無い（{cpp_kit_dir}）"], ""
    want = json.loads((py_dir / "kit.json").read_text(encoding="utf-8"))
    got = json.loads((cpp_kit_dir / "kit.json").read_text(encoding="utf-8"))
    if got.get("sr") != want["sr"] or got.get("lead_sec") != want["lead_sec"]:
        problems.append("kit.json の sr か lead_sec が違う")
    if list(got["parts"]) != list(want["parts"]):
        return problems + [f"キットの種類が違う（C++ {list(got['parts'])}、Python {list(want['parts'])}）"], ""
    d_time = d_value = 0.0
    n_samples = n_wav = n_wav_diff = 0
    for cls, layers in want["parts"].items():
        if len(got["parts"][cls]) != len(layers):
            return problems + [f"{cls}: 層の数が違う"], ""
        for a, b in zip(got["parts"][cls], layers):
            if a["files"] != b["files"] or (a["vel_lo"], a["vel_hi"]) != (b["vel_lo"], b["vel_hi"]):
                return problems + [f"{cls}: 音の数（C++ {len(a['files'])}、Python {len(b['files'])}）か、ファイルの並び・強さの範囲が違う"], ""
            d_time = max(d_time, _max_diff(a["source_times"], b["source_times"]))
            d_value = max(d_value, _max_diff(a["peaks_db"], b["peaks_db"]), _max_diff(a["features"], b["features"]),
                          _max_diff(a["confidence"], b["confidence"]))
            for f in b["files"]:  # 書き出した 24 bit の WAV。丸める前の差は 1e-12 程度なので、まず同じ値になる
                x_got, x_want = (sf.read(d / f, dtype="int32")[0] >> 8 for d in (cpp_kit_dir, py_dir))
                if x_got.shape != x_want.shape or np.max(np.abs(x_got - x_want), initial=0) > 1:
                    problems.append(f"WAV が違う（{f}）")
                else:
                    n_wav_diff += int(np.sum(x_got != x_want))
                    n_wav += x_want.size
                n_samples += 1
        d_value = max(d_value, _max_diff(got["feat_norm"][cls], want["feat_norm"][cls]),
                      _max_diff(got["level_range_db"][cls], want["level_range_db"][cls]))
    if not d_time <= TIME_TOLERANCE:
        problems.append(f"キットの音の元の時刻の差 {d_time:.2e} 秒 > {TIME_TOLERANCE:g}（違う音を選んでいる）")
    if not d_value <= VALUE_TOLERANCE:
        problems.append(f"キットのピーク・特徴・強さの範囲の差 {d_value:.2e} > {VALUE_TOLERANCE:g}")
    if n_wav_diff > max(n_wav // 100000, 2):  # 丸めの境目をまたぐのは、あっても数個
        problems.append(f"24 bit の WAV で値の違うサンプルが {n_wav_diff} / {n_wav}")
    return problems, (f"キットの音 {n_samples}: 元の時刻の差の最大 {d_time:.2e} 秒、ピーク・特徴・強さの範囲の差の最大 {d_value:.2e}、"
                      f"24 bit の WAV で値の違うサンプル {n_wav_diff} / {n_wav}")


def _compare_kit(work: Path, name: str, ref, cpp_dir: Path, info: dict, meta: dict) -> tuple[list[str], str]:
    if info.get("kit_lengths") != meta["kit_lengths"]:
        return [f"キットの種類か、音の数・長さが違う（C++ {info.get('kit_lengths')}、Python {meta['kit_lengths']}）"], ""
    problems, line = compare_kit_folders(work / f"python_kit_{name}", cpp_dir / "kit")
    if not line:
        return problems, ""
    raw = np.fromfile(cpp_dir / "kit_samples.f64", dtype=np.float64)  # 丸める前の値
    d_wave = float(np.max(np.abs(raw - ref["kit_samples"]), initial=0.0)) if raw.size == ref["kit_samples"].size else float("inf")
    if not d_wave <= WAVE_TOLERANCE:
        problems.append(f"キットの波形の差 {d_wave:.2e} > {WAVE_TOLERANCE:g}")
    return problems, f"{line}、丸める前の波形の差の最大 {d_wave:.2e}"


def compare_result_files(py_dir: Path, cpp_kit_dir: Path) -> tuple[list[str], str]:
    """`hits.mid`（バイト列が同じか）と `analysis.json`（所要時間のほかの値が同じか）を、フォルダどうしで比べる。"""
    problems: list[str] = []
    want_mid, got_mid = (py_dir / "hits.mid").read_bytes(), (cpp_kit_dir / "hits.mid").read_bytes() if (cpp_kit_dir / "hits.mid").exists() else b""
    if got_mid != want_mid:
        n_diff = sum(a != b for a, b in zip(got_mid, want_mid)) + abs(len(got_mid) - len(want_mid))
        problems.append(f"hits.mid が違う（C++ {len(got_mid)} バイト、Python {len(want_mid)} バイト、違うバイト {n_diff}）")
    if not (cpp_kit_dir / "analysis.json").exists():
        return problems + ["analysis.json が無い"], ""
    want = json.loads((py_dir / "analysis.json").read_text(encoding="utf-8"))
    got = json.loads((cpp_kit_dir / "analysis.json").read_text(encoding="utf-8"))
    if set(got) != set(want):
        problems.append(f"analysis.json の項目が違う（C++ {sorted(got)}、Python {sorted(want)}）")
    for key in ("sr", "offset_sec", "model", "hits", "dropped_silent_hits", "kit"):
        if got.get(key) != want[key]:
            problems.append(f"analysis.json の {key} が違う（C++ {got.get(key)}、Python {want[key]}）")
    if abs(got.get("seconds", -1.0) - want["seconds"]) > 1e-12:
        problems.append("analysis.json の seconds が違う")
    # 丸めた値（確からしさの中央値は小数 3 桁、強さの範囲は 2 桁）。丸める前の差は 1e-9 程度なので、まず同じ値になる
    for key, step in (("confidence_median", 0.001), ("level_range_db", 0.01)):
        if set(got.get(key, {})) != set(want[key]):
            problems.append(f"analysis.json の {key} の種類が違う")
        elif (d := max((_max_diff(got[key][c], want[key][c]) for c in want[key]), default=0.0)) > step + 1e-9:
            problems.append(f"analysis.json の {key} の差 {d:.3g}")
    if set(got.get("timings_sec", {})) != set(want["timings_sec"]):
        problems.append(f"analysis.json の timings_sec の項目が違う（C++ {sorted(got.get('timings_sec', {}))}）")
    return problems, f"hits.mid {len(want_mid)} バイト: {'同じ' if got_mid == want_mid else '違う'}、analysis.json: {'同じ' if not problems else '違う'}"


def _compare_files(work: Path, name: str, cpp_dir: Path) -> tuple[list[str], str]:
    return compare_result_files(work / f"python_kit_{name}", cpp_dir / "kit")


def compare(work: Path, name: str) -> tuple[bool, str]:
    ref = np.load(work / f"python_{name}.npz")
    meta = json.loads((work / f"python_{name}.json").read_text(encoding="utf-8"))
    cpp_dir = work / f"cpp_{name}"
    if not (cpp_dir / "info.json").exists():
        return False, f"{name}: C++ の出力が無い（{cpp_dir}）"
    info = json.loads((cpp_dir / "info.json").read_text(encoding="utf-8"))
    names = [str(n) for n in ref["names"]]
    if info["names"] != names:
        return False, f"{name}: パートの並びが違う（C++ {info['names']}、Python {names}）"
    problems = []
    parts = np.fromfile(cpp_dir / "parts.f64", dtype=np.float64)
    if parts.size != ref["parts"].size:
        return False, f"{name}: 波形の長さが違う（C++ {parts.size}、Python {ref['parts'].shape}）"
    parts = parts.reshape(ref["parts"].shape)
    d_wave = float(np.max(np.abs(parts - ref["parts"])))
    if not d_wave <= WAVE_TOLERANCE:
        worst = names[int(np.argmax(np.max(np.abs(parts - ref["parts"]), axis=1)))]
        problems.append(f"波形の差 {d_wave:.2e} > {WAVE_TOLERANCE:g}（{worst}）")
    d_stats = 0.0
    for key in ("kept", "claimed"):
        got = np.fromfile(cpp_dir / f"{key}.f64", dtype=np.float64)
        if got.size != ref[key].size:
            return False, f"{name}: {key} の形が違う（C++ {got.size}、Python {ref[key].shape}）"
        d = float(np.max(np.abs(got.reshape(ref[key].shape) - ref[key])) / (np.max(np.abs(ref[key])) + 1e-30))
        d_stats = max(d_stats, d)
        if not d <= STATS_TOLERANCE:
            problems.append(f"{key} の差 {d:.2e} > {STATS_TOLERANCE:g}")
    lines = [f"{name}: {info['seconds']:.1f} 秒、パート {len(names)}: 波形の差の最大 {d_wave:.2e}、kept／claimed の差の最大（比） {d_stats:.2e}"]
    for found, line in (_compare_hits(ref, cpp_dir, info, meta), _compare_kit(work, name, ref, cpp_dir, info, meta),
                        _compare_files(work, name, cpp_dir)):
        problems += found
        if line:
            lines.append("    " + line)
    ms, py = info.get("milliseconds", {}), meta.get("timings_sec", {})
    lines.append(f"    所要: C++ パート分け {(ms.get('prepare', 0) + ms.get('iterate', 0) + ms.get('synthesize', 0)) / 1000:.2f} 秒"
                 f"（準備 {ms.get('prepare', 0) / 1000:.2f}、更新 {ms.get('iterate', 0) / 1000:.2f}、逆変換 {ms.get('synthesize', 0) / 1000:.2f}。"
                 f"{info.get('threads', '?')} スレッド）、合わせ直し〜キット {ms.get('extract', 0) / 1000:.2f} 秒／"
                 f"Python パート分け {py.get('パート分け', 0):.2f} 秒、合わせ直し〜キット {py.get('切り出しとキット', 0):.2f} 秒")
    if problems:
        lines.append("    ← " + "、".join(problems))
    return not problems, "\n".join(lines)


def stem_names(work: Path) -> list[str]:
    return json.loads((work / "stems.json").read_text(encoding="utf-8"))


def cmd_check(work: Path) -> int:
    ok = True
    for name in stem_names(work):
        good, line = compare(work, name)
        print(line)
        ok &= good
    print("一致" if ok else "不一致")
    return 0 if ok else 1


def cmd_run(work: Path, tool: Path, seed: int, stems_dir: Path | None, max_stems: int, stem_seconds: float, threads: int) -> int:
    """make → C++ のプログラム → check を続けて行う。"""
    import subprocess

    if cmd_make(work, seed, stems_dir, max_stems, stem_seconds) != 0:
        return 1
    for name in stem_names(work):
        cmd = [str(tool), str(work / f"{name}.wav"), str(work / f"{name}_hits.csv"), str(work / f"cpp_{name}")]
        if MIDI_OFFSETS.get(name):
            cmd += ["--midi-offset", repr(MIDI_OFFSETS[name])]
        if threads > 0:
            cmd += ["--threads", str(threads)]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"{tool.name} が失敗した（{name}、終了コード {r.returncode}）")
            return 1
    return cmd_check(work)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("make", "check", "run"))
    ap.add_argument("work_dir", help="検査用のステムと、Python・C++ の結果を置くフォルダ")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tool", default=None, help="AnalyzeTest の実行ファイル（run）")
    ap.add_argument("--threads", type=int, default=0, help="AnalyzeTest のスレッドの数（run。0 ならコアの数）")
    ap.add_argument("--stems-dir", default=None, help="本物の録音でも比べるときの、評価用のステムのフォルダ（例: data/egmd_stems）")
    ap.add_argument("--max-stems", type=int, default=3)
    ap.add_argument("--stem-seconds", type=float, default=45.0)
    args = ap.parse_args(argv)
    work = Path(args.work_dir)
    stems_dir = Path(args.stems_dir) if args.stems_dir else None
    if args.command == "make":
        return cmd_make(work, args.seed, stems_dir, args.max_stems, args.stem_seconds)
    if args.command == "run":
        if not args.tool:
            ap.error("run には --tool が要る")
        return cmd_run(work, Path(args.tool), args.seed, stems_dir, args.max_stems, args.stem_seconds, args.threads)
    return cmd_check(work)


if __name__ == "__main__":
    raise SystemExit(main())
