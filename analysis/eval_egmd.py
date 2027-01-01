#!/usr/bin/env python3
"""ONNX の採譜モデルを E-GMD の分割（既定 test）で測る。正解は MIDI なので、これが本当の F 値（電子ドラムの音に対して）。

使い方::

    python eval_egmd.py models/crnn_egmd_v1.onnx D:\\data\\e-gmd-v1.0.0 [--split test] [--max-tracks 60] [--seconds 30] [--no-label-offsets]
                        [--by-kit] [--worst 10] [--diagnose] [--sweep] [--min-velocity 40] [--input-level peak:-15]
    python eval_egmd.py models/crnn_egmd_v6.onnx D:\\data\\e-gmd-v1.0.0 --split validation --max-tracks 160 --write-thresholds
    python eval_egmd.py models/crnn_egmd_v7.onnx D:\\data\\e-gmd-v1.0.0 --sample-kit bluebird,brooklyn [--squash]

E-GMD の正解の MIDI は、ファイルごとに音とずれていることがある（test 分割の 9% が 50 ms 以上 = 採点の許容を超える）。
`egmd_offsets.py` で測った一覧（`label_offsets.csv`）が E-GMD のフォルダにあれば、ずれを直した正解で採点する。
`--no-label-offsets` で直さない（v5 までの数字はこの状態）。両方を出して比べると、ずれの影響が分かる
（v5: 直さない正解で M0-1 0.773、直した正解で 0.819）。
正解の時刻が確かでないトラック（`drumeval.egmd.check_offsets`）は、選んだ後に外す（「採点しない」と出る。2026-12-18 から）。
正解の打は `drumeval.egmd.EGMD_NOTE_MAP` で読む（タンバリン 54 はハイハット、カウベル 56 はシンバル。2026-12-18 から。それより前の数字は数えていない）。

出力:
- 種類ごとの P／R／F（曲ごとの値の平均。正解にも推定にも打の無い曲は 1 と数えるので、タムやシンバルは高く出る）と M0-1。
- 打をまとめた値（全部の曲の打を足して数える）と、正解の打の数、打のある曲の数。
- 正解のずれが 10 ms 以上の曲と 10 ms 未満の曲の M0-1（直した後も「10 ms 以上」の側だけ低ければ、直し方が合っていない疑い）。
- `--worst N`: M0-1 の低い曲を N 本、ずれ・確かさ・キットと一緒に。`--by-kit`: キットごとの M0-1。
- `--write-thresholds`（検証の分割でだけ）: 種類ごとに、打をまとめた F が最も高いしきい値（0.3〜0.95）を選び、モデルの `.json` の
  `thresholds` に書く（2026-12-18 から。学習が選ぶ値は曲ごとの平均で選ぶので、適合率の側に寄る）。学習で選んだ値は `thresholds_trained` に
  残す（何度書いても、最初の値を残す。戻すときは、その値を `thresholds` に書き戻す）。Python も C++ も `thresholds` だけを読む。
- `--input-floor dB`（試し。2026-12-31）: 音の最大値から何 dB か（例: -50）の所に、一定の床を足してから採譜する（`drumeval.infer.input_floor_mel`。
  プラグインには無い）。
- `--input-level 物差し:dBFS`（試し。2026-12-19）: 採点する区間の音量をそろえてから採譜する（`peak:-15` = 最大値を −15 dBFS に）。
  モデルは音量をそろえずに対数メルを見るので、学習した音量から外れた音で、答えが変わる。プラグインには、まだ無い。
- `--sample-kit キット[,キット…]`（2026-12-23）: E-GMD の音の代わりに、その演奏（MIDI）を、StemGMD の「1 打ずつの音」のキット
  （`fetch_stemgmd_single_hits.py` で取る。場所は `--sample-kits-dir`）で鳴らした音を採点する ＝ **生音のキットでの採譜**。タムとシンバルの
  打が多いので、StemGMD の標本（タムは 1 打、シンバルは、ほぼ 1 曲のライドだけ）より、種類ごとの数字が読める。鳴らした音は、最大値を
  −1 dBFS にそろえる（StemGMD の音と同じ）。同じ演奏（MIDI の中身が同じ）は、1 回だけ数える。キットを 2 つ以上書くと、演奏ごとに順番に使う。
  学習に使わなかったキット（`--sample-kit-holdout` で外したもの）を書けば、知らないキットでの数字になる。
  `--squash` を付けると、圧縮（コンプ ＋ リミッター。`sweep_transcription.py` の `squash:0` と同じ）して、最大値を 0 dBFS にしてから採譜する。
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
from drumeval import samplekit  # noqa: E402
from drumeval.align import MIN_SHARPNESS  # noqa: E402
from drumeval.augment import set_peak, squash  # noqa: E402
from drumeval.egmd import EGMD_NOTE_MAP, estimate_offset, find_index_csv, load_audio, read_index, read_offsets, track_hits  # noqa: E402
from drumeval.features import THRESHOLD_GRID, log_mel, pick_hits  # noqa: E402
from drumeval.infer import (check_input_floor, import_onnxruntime, input_floor_mel, input_gain, load_meta, model_input_level,  # noqa: E402
                            parse_input_level, resolve_input_level)
from drumeval.labels import M0_CLASSES, load_hits_midi  # noqa: E402


def _drop_quiet(ref, est, min_velocity: int, tol: float = 0.05):
    """velocity が min_velocity 未満の正解の打と、それに対応する（同じ種類で ±tol 秒の）推定の打を外す。"""
    if min_velocity <= 0:
        return ref, est
    from drumeval.labels import to_coarse

    quiet = [h for h in ref if (h.velocity or 127) < min_velocity]
    keep_ref = [h for h in ref if (h.velocity or 127) >= min_velocity]
    keep_est = [g for g in est if not any(to_coarse(q.cls) == to_coarse(g.cls) and abs(q.time - g.time) <= tol for q in quiet)]
    return keep_ref, keep_est


def _diagnose(ref, est, diag: dict, tol: float = 0.05) -> None:
    from drumeval.labels import to_coarse

    ref_by = {}
    for h in ref:
        ref_by.setdefault(to_coarse(h.cls), []).append(h)
    est_by = {}
    for h in est:
        est_by.setdefault(to_coarse(h.cls), []).append(h)
    for c, d in diag.items():
        r = sorted(ref_by.get(c, []), key=lambda h: h.time)
        e = sorted(est_by.get(c, []), key=lambda h: h.time)
        d["n_ref"] += len(r)
        d["n_est"] += len(e)
        used = set()
        matched_ref = set()
        for i, h in enumerate(r):  # 貪欲な対応付け
            best, best_j = tol + 1, None
            for j, g in enumerate(e):
                if j in used:
                    continue
                dt = abs(g.time - h.time)
                if dt <= tol and dt < best:
                    best, best_j = dt, j
            if best_j is not None:
                used.add(best_j)
                matched_ref.add(i)
        others = [h for k, hs in ref_by.items() if k in ("kick", "snare") and k != c for h in hs]
        for i, h in enumerate(r):
            if i in matched_ref:
                continue
            if (h.velocity or 127) < 40:
                d["fn_quiet"] += 1
            else:
                d["fn_loud"] += 1
            if any(abs(o.time - h.time) <= 0.03 for o in others):
                d["fn_masked"] += 1
            else:
                d["fn_free"] += 1
        for j, g in enumerate(e):
            if j in used:
                continue
            near = [k for k, hs in ref_by.items() if k != c and any(abs(o.time - g.time) <= tol for o in hs)]
            if near:
                d["fp_other"][near[0]] = d["fp_other"].get(near[0], 0) + 1
            else:
                d["fp_none"] += 1


def write_thresholds(model: str | Path, chosen: dict[str, float], note: dict) -> tuple[Path, dict]:
    """モデルの `.json` の `thresholds` を `chosen` で書き換える（`chosen` に無い種類は今の値のまま）。
    学習で選んだ値は、最初に書くときだけ `thresholds_trained` に残す。返り値は json のパスと、学習で選んだ値。"""
    path = Path(model).with_suffix(".json")
    meta = json.loads(path.read_text(encoding="utf-8"))
    current = meta.get("thresholds") or {c: float(meta.get("threshold", 0.5)) for c in meta["classes"]}
    meta.setdefault("thresholds_trained", current)
    new = {c: float(chosen.get(c, current.get(c, 0.5))) for c in meta["classes"]}
    meta["thresholds"] = new
    meta["threshold"] = float(np.mean(list(new.values())))  # 種類別の辞書に無い種類があったときの値（学習の書き出しと同じく平均）
    meta["thresholds_chosen_on"] = note
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return path, meta["thresholds_trained"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("egmd")
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-tracks", type=int, default=60)
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--check-offset", action="store_true", help="音声と MIDI のずれの見積もりも出す（粗い測り方。正確な一覧は egmd_offsets.py）")
    ap.add_argument("--no-label-offsets", action="store_true", help="正解の時刻のずれ（label_offsets.csv）を直さずに採点する（比較用）")
    ap.add_argument("--by-kit", action="store_true", help="キットごとの M0-1 も出す（電子系のキットが弱いかを見る）")
    ap.add_argument("--worst", type=int, default=0, metavar="N", help="M0-1 の低い曲を N 本、ずれ・確かさ・キットと一緒に出す（ずれの直し方が合っていない曲を探す）")
    ap.add_argument("--diagnose", action="store_true", help="ハイハットとシンバルの取りこぼし・誤検出の内訳（小さい打か、同時の打か、混同か）を出す")
    ap.add_argument("--sweep", action="store_true", help="しきい値 0.3〜0.95 で種類ごとの F を出す（曲ごとの平均と、打をまとめた値）。しきい値を選ぶのは検証の分割で（--split validation）")
    ap.add_argument("--min-velocity", type=int, default=0, help="この velocity 未満の正解の打を評価から外す（例: 40。ゴーストノートを除いた F 値）。"
                    "外した打に対応する推定（±50 ms）も数えない")
    ap.add_argument("--write-thresholds", action="store_true",
                    help="種類ごとに、打をまとめた F が最も高いしきい値を、モデルの .json に書く（--sweep を含む。--split validation でだけ使える）")
    ap.add_argument("--input-level", default=None, metavar="物差し:dBFS",
                    help="音量をそろえてから採譜する（例: peak:-15 = 採点する区間の最大値を −15 dBFS に。p95:-30 = 約 10 ms ごとの RMS の上から 5%% の値を"
                         " −30 dBFS に。none = そろえない）。既定は、モデルの json の input_level の通り（無ければ、そろえない）＝ プラグインと同じ")
    ap.add_argument("--input-floor", type=float, default=None, metavar="dB",
                    help="採譜の入力の床（試し。プラグインには無い）: 音の最大値から、この dB だけ小さい白色雑音と同じ、一定の床を足してから採譜する（例: -50）")
    ap.add_argument("--sample-kit", default=None, metavar="キット[,キット…]",
                    help="E-GMD の音の代わりに、演奏（MIDI）を、1 打ずつの音のキットで鳴らして採点する（生音のキットでの採譜。例: bluebird,brooklyn）")
    ap.add_argument("--sample-kits-dir", default=str(Path(__file__).resolve().parents[1] / "data" / "stemgmd_single_hits"),
                    help="1 打ずつの音のフォルダ（既定は data/stemgmd_single_hits。fetch_stemgmd_single_hits.py が置く場所）")
    ap.add_argument("--squash", action="store_true", help="圧縮（コンプ ＋ リミッター）して、最大値を 0 dBFS にしてから採譜する（sweep_transcription.py の squash:0 と同じ）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", default=None, help="打をまとめた数（種類ごとの 正解／出した打／当たり）と M0-1 を、JSON でも書く先（model_report.py が読む）")
    args = ap.parse_args(argv)
    if args.input_level and args.input_level != "none":
        try:
            parse_input_level(args.input_level)
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2
    if args.input_floor is not None:
        try:
            check_input_floor(args.input_floor)
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2
    if args.write_thresholds:
        # しきい値は検証の分割で選ぶ（test で選ぶと、test の数字が良く見えるだけで、本当の良さが分からなくなる）。
        # ゴーストノートを外した採点や、ずれを直さない正解では選ばない。入力の音量は、モデルの json の通りで選ぶ（プラグインと同じ条件。
        # --input-level で替えた条件では選ばない）
        if (args.split != "validation" or args.min_velocity > 0 or args.no_label_offsets or args.input_level or args.sample_kit or args.squash
                or args.input_floor is not None):
            print("--write-thresholds は --split validation で使う（--min-velocity、--no-label-offsets、--input-level、--input-floor、--sample-kit、--squash とは一緒に使わない）",
                  file=sys.stderr)
            return 2
        args.sweep = True
    try:
        level = resolve_input_level(args.model, args.input_level)  # そろえないなら None
        level_from_model = model_input_level(args.model)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2

    ort = import_onnxruntime()

    cfg, classes, thr = load_meta(args.model)
    thr = args.threshold if args.threshold is not None else thr
    sess = ort.InferenceSession(args.model, providers=["CPUExecutionProvider"])
    tracks = [t for t in read_index(args.egmd, use_offsets=not args.no_label_offsets) if t.split == args.split]
    rng = np.random.default_rng(args.seed)
    rng.shuffle(tracks)  # type: ignore[arg-type]
    tracks = tracks[: args.max_tracks]
    # 正解の時刻が確かでないトラック（drumeval.egmd.check_offsets）は採点しない。選んだ後に外す（外す前と同じ曲の並びの部分集合になり、
    # これまでの数字と比べやすい）。--no-label-offsets のときも外す（直す前と後を、同じ曲で比べる）
    skipped = [t for t in tracks if t.offset_note]
    tracks = [t for t in tracks if not t.offset_note]
    if not tracks:
        print("トラックが無い", file=sys.stderr)
        return 1
    # --sample-kit: E-GMD の音の代わりに、演奏（MIDI）を、1 打ずつの音のキットで鳴らす。正解は、MIDI の時刻そのもの（ずれは、E-GMD の音の話）。
    # E-GMD は、同じ演奏を 43 のキットで録ってあるので、同じ演奏（MIDI の中身が同じ）は 1 回だけ数える
    kits: list = []
    kit_hits: dict[str, list] = {}
    if args.sample_kit:
        names = [n.strip() for n in args.sample_kit.split(",") if n.strip()]
        try:
            known = samplekit.kit_names(args.sample_kits_dir)
        except (FileNotFoundError, NotADirectoryError):
            known = []
        missing = [n for n in names if n not in known]
        if missing or not names:
            print(f"キットが無い: {'、'.join(missing) or '（名前が空）'}（{args.sample_kits_dir} にあるのは: {'、'.join(known) or '無し'}）。"
                  "1 打ずつの音は、python analysis/fetch_stemgmd_single_hits.py で取る", file=sys.stderr)
            return 2
        kits = [samplekit.load_kit(args.sample_kits_dir, n, cfg.sr) for n in names]
        seen: set = set()
        unique = []
        for t in tracks:
            hits_midi = [h for h in load_hits_midi(t.midi, note_map=EGMD_NOTE_MAP) if h.time < args.seconds]
            sig = tuple((round(h.time, 3), h.cls) for h in hits_midi)
            if not hits_midi or sig in seen:
                continue
            seen.add(sig)
            kit_hits[t.key] = hits_midi
            unique.append(t)
        tracks = unique
        if not tracks:
            print("トラックが無い", file=sys.stderr)
            return 1

    # ずれの一覧は、採点に使わないとき（--no-label-offsets）も読む（ずれの大きかった曲と小さかった曲に分けて見るため）
    measured = read_offsets(find_index_csv(args.egmd).parent)
    per_class = {c: {"p": [], "r": [], "f": []} for c in classes}
    pooled = {c: {"ref": 0, "est": 0, "hit": 0, "tracks": 0} for c in classes}  # 全部の曲の打を足した数（hit は対応の付いた打）
    by_offset: dict[str, list[float]] = {"shifted": [], "aligned": []}
    per_track: list[tuple[float, str]] = []
    offsets = []
    by_kit: dict[str, list[float]] = {}
    sweep: dict[float, dict[str, list[float]]] = {t: {c: [] for c in classes} for t in THRESHOLD_GRID}
    sweep_pooled = {t: {c: [0, 0, 0] for c in classes} for t in sweep}  # 正解の打、推定の打、対応の付いた打
    by_type: dict[str, list[float]] = {"beat": [], "fill": []}
    diag = {c: {"fn_quiet": 0, "fn_loud": 0, "fn_masked": 0, "fn_free": 0, "fp_other": {}, "fp_none": 0, "n_ref": 0, "n_est": 0} for c in ("hihat", "cymbal", "snare")}
    for i_track, tr in enumerate(tracks):
        kit_name = tr.kit or "?"  # キットごとの集計と、曲ごとの行に出す名前。鳴らした音なら、鳴らしたキット（E-GMD の録音のキットではない）
        if kits:
            kit = kits[i_track % len(kits)]
            kit_name = kit.name
            dur = min(tr.duration, args.seconds) if tr.duration > 0 else min(kit_hits[tr.key][-1].time + 2.0, args.seconds)
            x = set_peak(samplekit.render_hits(kit, kit_hits[tr.key], int(round(dur * cfg.sr)), cfg.sr), -1.0)
        else:
            x = load_audio(tr.audio, cfg.sr, 0.0, args.seconds)
        if args.squash:
            x = squash(x, cfg.sr, 0.0)
        if level:
            x = x * input_gain(x, cfg.hop, level)
        # 正解: E-GMD の音なら、ずれの一覧で直した時刻。キットで鳴らした音なら、MIDI の時刻そのもの
        hits_all = [h for h in (kit_hits[tr.key] if kits else track_hits(tr)) if h.time < x.size / cfg.sr]
        prob = sess.run(None, {sess.get_inputs()[0].name: log_mel(x, cfg, input_floor_mel(x, cfg, args.input_floor))[None]})[0][0]
        est_all = pick_hits(prob, cfg, classes, thr)
        hits, est = _drop_quiet(hits_all, est_all, args.min_velocity)
        if args.sweep:
            for t in sweep:
                s_t = transcription_scores(hits, pick_hits(prob, cfg, classes, t), classes)
                for c in classes:
                    sweep[t][c].append(s_t[c].f_measure)
                    sweep_pooled[t][c][0] += s_t[c].n_ref
                    sweep_pooled[t][c][1] += s_t[c].n_est
                    if s_t[c].n_ref and s_t[c].n_est:
                        sweep_pooled[t][c][2] += int(round(s_t[c].recall * s_t[c].n_ref))
        if args.diagnose:
            _diagnose(hits, est, diag)
        s = transcription_scores(hits, est, classes)
        for c in classes:
            per_class[c]["p"].append(s[c].precision)
            per_class[c]["r"].append(s[c].recall)
            per_class[c]["f"].append(s[c].f_measure)
            pooled[c]["ref"] += s[c].n_ref
            pooled[c]["est"] += s[c].n_est
            pooled[c]["tracks"] += int(s[c].n_ref > 0)
            if s[c].n_ref and s[c].n_est:
                pooled[c]["hit"] += int(round(s[c].recall * s[c].n_ref))
        m0_track = float(np.mean([s[c].f_measure for c in M0_CLASSES if c in s]))
        by_kit.setdefault(kit_name, []).append(m0_track)
        for kind in by_type:  # E-GMD のファイル名: …_<テンポ>_<beat か fill>_<拍子>_<キット番号>.midi
            if f"_{kind}_" in tr.key:
                by_type[kind].append(m0_track)
        off_ms, sharp = (measured[tr.key][0] * 1000.0, measured[tr.key][1]) if tr.key in measured else (None, 0.0)
        if off_ms is not None and sharp >= MIN_SHARPNESS and not kits:
            by_offset["shifted" if abs(off_ms) >= 10.0 else "aligned"].append(m0_track)
        per_track.append((m0_track, f"鳴らしたキット {kit_name}  {tr.key}" if kits else
                          f"ずれ {'未測定' if off_ms is None else f'{off_ms:+.0f} ms（確かさ {sharp:.1f}）'}  {kit_name}  {tr.key}"))
        if args.check_offset:
            offsets.append(estimate_offset(x, cfg.sr, hits, cfg))

    n_shifted = sum(1 for t in tracks if abs(t.offset) >= 0.005)
    if kits:
        print("音: E-GMD の演奏（MIDI）を、1 打ずつの音のキット（" + "、".join(k.name for k in kits) + "）で鳴らしたもの（最大値 −1 dBFS。"
              "同じ演奏は 1 回だけ数える。正解は、MIDI の時刻そのもの）")
    print("正解の時刻のずれ: " + ("関係ない（鳴らした時刻が正解）" if kits else "直さない（--no-label-offsets）" if args.no_label_offsets else
                           f"{n_shifted} / {len(tracks)} 本を 5 ms 以上直した（label_offsets.csv）" if n_shifted else
                           "直していない（label_offsets.csv が無い。python analysis/egmd_offsets.py <E-GMD のフォルダ> で作る）"))
    if skipped:
        reasons: dict[str, int] = {}
        for t in skipped:
            reasons[t.offset_note] = reasons.get(t.offset_note, 0) + 1
        print(f"正解の時刻が確かでないので採点しない: {len(skipped)} 本（"
              + "、".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])) + "）: "
              + "、".join(t.key for t in skipped[:10]) + (f" ほか {len(skipped) - 10} 本" if len(skipped) > 10 else ""))
    print(f"E-GMD {args.split} 分割 {len(tracks)} 本 × {args.seconds:.0f} 秒、しきい値 {thr}（特徴量: {cfg.n_mels} メル）"
          + (f"、velocity {args.min_velocity} 未満の打を除く" if args.min_velocity > 0 else "")
          + ("、圧縮して最大値を 0 dBFS に（--squash）" if args.squash else "")
          + (f"、入力の音量を {level} にそろえた（{'--input-level' if args.input_level else 'モデルの json'}）" if level
             else "、入力の音量はそろえない（--input-level none。モデルの json は " + level_from_model + "）" if level_from_model else "")
          + (f"、入力の床 {args.input_floor:g} dB（--input-floor）" if args.input_floor is not None else ""))
    print(f"{'種類':8s} {'P':>6s} {'R':>6s} {'F':>6s}")
    for c in classes:
        print(f"{c:8s} {np.mean(per_class[c]['p']):6.3f} {np.mean(per_class[c]['r']):6.3f} {np.mean(per_class[c]['f']):6.3f}")
    m0 = float(np.mean([np.mean(per_class[c]["f"]) for c in M0_CLASSES if c in per_class]))
    print(f"M0-1（kick/snare/hihat の F の平均）: {m0:.3f}  目安 0.85")
    # 上の表は曲ごとの値の平均で、正解にも推定にも打の無い曲は 1 と数える（タムやシンバルは、打の無い曲が大半を占める）。
    # 下は全部の曲の打を足して数えた値
    print("打をまとめた値（全部の曲の打を足して数える。打の無い曲を 1 と数えない）:")
    print(f"{'種類':8s} {'P':>6s} {'R':>6s} {'F':>6s}  正解の打  打のある曲")
    pooled_f = {}
    for c in classes:
        d = pooled[c]
        pp = d["hit"] / d["est"] if d["est"] else 0.0
        rr = d["hit"] / d["ref"] if d["ref"] else 0.0
        pooled_f[c] = 2 * pp * rr / (pp + rr) if pp + rr > 0 else 0.0
        print(f"{c:8s} {pp:6.3f} {rr:6.3f} {pooled_f[c]:6.3f}  {d['ref']:8d}  {d['tracks']:4d} / {len(tracks)}")
    m0_pooled = float(np.mean([pooled_f[c] for c in M0_CLASSES if c in pooled_f]))
    print(f"まとめた M0-1: {m0_pooled:.3f}")
    if args.json:
        # モデルどうしを比べる道具（`model_report.py`）が読む。数は、上の「打をまとめた値」の表と同じ
        summary = {"model": Path(args.model).stem, "split": args.split, "n_tracks": len(tracks), "seconds": args.seconds,
                   "sample_kit": [k.name for k in kits], "squash": bool(args.squash), "input_level": str(level) if level else None,
                   "input_floor_db": args.input_floor,
                   "pooled": {c: {"ref": int(pooled[c]["ref"]), "est": int(pooled[c]["est"]), "hit": int(pooled[c]["hit"]),
                                  "tracks": int(pooled[c]["tracks"])} for c in classes},
                   "f_pooled": {c: float(pooled_f[c]) for c in classes}, "m0_pooled": m0_pooled, "m0_per_track_mean": m0}
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(summary, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if by_offset["shifted"] or by_offset["aligned"]:
        def _mean(v: list[float]) -> str:
            return f"{np.mean(v):.3f}（{len(v)} 本）" if v else "（0 本）"

        print(f"正解のずれ（label_offsets.csv）が 10 ms 以上の曲の M0-1: {_mean(by_offset['shifted'])}、10 ms 未満の曲: {_mean(by_offset['aligned'])}"
              "  ← 直した後も「10 ms 以上」の側だけ低ければ、ずれの直し方が合っていない疑い（--worst 10 で曲を見る）")
    if by_type["beat"] and by_type["fill"]:
        # フィル（数秒の短い曲）は打が少なく、その種類の打が無いことも多い。曲ごとの平均は、こういう曲の 0／1 の点に引かれる
        print(f"ビートの曲の M0-1: {np.mean(by_type['beat']):.3f}（{len(by_type['beat'])} 本）、フィルの曲: {np.mean(by_type['fill']):.3f}（{len(by_type['fill'])} 本）")
    if args.worst > 0:
        print(f"M0-1 の低い曲（下位 {args.worst}）:")
        for v, text in sorted(per_track, key=lambda t: t[0])[: args.worst]:
            print(f"  {v:.3f}  {text}")
    if offsets:
        print(f"音声と MIDI のずれの見積もり: 中央値 {np.median(offsets) * 1000:.1f} ms（正なら音声が遅い）")
    if args.by_kit:
        print("キットごとの M0-1（本数）:")
        for kit, vals in sorted(by_kit.items(), key=lambda kv: np.mean(kv[1])):
            print(f"  {np.mean(vals):.3f}  ({len(vals)})  {kit}")
    if args.sweep:
        print("しきい値ごとの F（曲ごとの平均）:")
        for t, d in sweep.items():
            print(f"  thr {t:g}: " + " ".join(f"{c} {np.mean(d[c]):.3f}" for c in classes))

        def _pooled_f(counts: list[int]) -> float:
            ref_n, est_n, hit_n = counts
            pp = hit_n / est_n if est_n else 0.0
            rr = hit_n / ref_n if ref_n else 0.0
            return 2 * pp * rr / (pp + rr) if pp + rr > 0 else 0.0

        # 打をまとめた値は、打の無い曲での 0／1 の点に引かれない。曲ごとの平均は、打の無い曲で誤検出を 1 つ出すと 0 点になるので、
        # 高いしきい値（誤検出が少ない方）に寄る
        print("しきい値ごとの F（打をまとめた値。P／R は種類の後ろのかっこの中）:")
        for t, d in sweep_pooled.items():
            print(f"  thr {t:g}: " + " ".join(
                f"{c} {_pooled_f(d[c]):.3f}（{(d[c][2] / d[c][1] if d[c][1] else 0.0):.2f}／{(d[c][2] / d[c][0] if d[c][0] else 0.0):.2f}）" for c in classes))
        best = {c: max(sweep_pooled, key=lambda t: _pooled_f(sweep_pooled[t][c])) for c in classes}
        print("打をまとめた値が最も高いしきい値: " + " ".join(f"{c} {best[c]:g}" for c in classes)
              + "（今のモデルの設定: " + (" ".join(f"{c} {thr.get(c, 0.5):g}" for c in classes) if isinstance(thr, dict) else f"{thr:g}") + "）")
        if args.write_thresholds:
            # 正解の打が 1 つも無い種類は、F で選べないので今の値のまま
            chosen = {c: float(best[c]) for c in classes if sweep_pooled[best[c]][c][0] > 0}
            note = {"split": args.split, "tracks": len(tracks), "seconds": args.seconds, "seed": args.seed,
                    "rule": f"種類ごとに、打をまとめた F が最も高いしきい値（{THRESHOLD_GRID[0]:g}〜{THRESHOLD_GRID[-1]:g}）",
                    "pooled_f": {c: round(_pooled_f(sweep_pooled[best[c]][c]), 4) for c in chosen}, "date": date.today().isoformat(),
                    "input_level": level or "none"}  # 選んだときの入力の音量（モデルの json の通り）
            path, trained = write_thresholds(args.model, chosen, note)
            kept = [c for c in classes if c not in chosen]
            print(f"モデルの設定（{path}）のしきい値を書き換えた: " + " ".join(f"{c} {best[c]:g}" for c in chosen)
                  + (f"（正解の打が無いので今のまま: {', '.join(kept)}）" if kept else "")
                  + "。学習で選んだ値（" + " ".join(f"{c} {float(v):g}" for c, v in trained.items()) + "）は thresholds_trained に残した")
    if args.diagnose:
        print("誤りの内訳（正解は MIDI。小さい打 = velocity < 40、同時 = 30 ms 以内にキックかスネア）:")
        for c, d in diag.items():
            fn = d["fn_quiet"] + d["fn_loud"]
            fp = sum(d["fp_other"].values()) + d["fp_none"]
            print(f"  {c}: 正解 {d['n_ref']} 打、推定 {d['n_est']} 打、取りこぼし {fn}（小さい打 {d['fn_quiet']}、大きい打 {d['fn_loud']}；"
                  f"同時の打 {d['fn_masked']}、単独 {d['fn_free']}）、誤検出 {fp}（"
                  + ", ".join(f"{k} の打点と重なる {v}" for k, v in sorted(d["fp_other"].items(), key=lambda kv: -kv[1])) + f", 何も無い {d['fp_none']}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
