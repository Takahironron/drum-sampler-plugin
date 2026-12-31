#!/usr/bin/env python3
"""評価用ステムの集まり（`data/stems/<曲ID>/`）に対して、M0 の3指標をまとめて出す（回帰テスト）。

使い方::

    python run_eval.py data/stems [--out data/results/YYYY-MM-DD.md] [--est-dir 推定の置き場] [--max-seconds 60]
                       [--model analysis/models/crnn_synth_v0.onnx] [--render] [--kit-size 12] [--choke all|hihat|none] [--only a01,a07]

各曲のフォルダ:
    drums.wav | .flac    分離済みのドラムのステム（必須。フォルダ内の音声ファイルが 1 つなら名前は問わない）
    hits.csv | hits.mid  打点の正解（あれば M0-1 を出す）
    キック.wav スネア.wav ハイハット.wav （シンバル.wav）
                         分離ツールが出すパート別ステム。正解が無いときは、これの打点検出を「疑似正解」にして F 値の目安を出す
                         （song フォルダに hits_pseudo.csv を書く）
フォルダを作らず `data/stems/a01.wav` のように音声ファイルを直接並べてもよい（曲ID はファイル名）。

採譜の推定は、`--est-dir` に `<曲ID>.csv` があればそれを使い、無ければ基準値（`baseline_transcribe`）で作る。
出力は Markdown の表（曲ごとの F 値、切り出せた打の数と層、再現との STFT 距離）。
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drumeval import Hit, band_balance_db, load_hits, multi_resolution_stft_distance, part_stft_distance, transcription_scores  # noqa: E402
from drumeval.baseline import onsets_from_part, transcribe  # noqa: E402
from drumeval.extract import (  # noqa: E402
    aligned_segments, attach_confidence, build_kit, build_kit_by_features, build_kit_by_level, cut_segments, cut_segments_from_parts, double_sounding_hits,
    estimate_velocities,
    head_embedding,
    hit_segments_from_parts,
    LEVEL_TAIL_DB, LEVEL_TAIL_TRIM_SEC, level_tail_hits,
    SAMPLE_LEAD_SEC, _onset_lag, level_for_velocity, level_range_for, parse_onset_rule, refine_onsets, render_kit, render_midi, segment_features,
    self_render_from_parts, short_ringing_hits, silent_hits, velocity_for_level,
)
from drumeval.labels import COARSE_CLASSES, M0_CLASSES, save_hits_midi as write_hits_midi, to_coarse  # noqa: E402
from drumeval.metrics import (  # noqa: E402
    BAND_KEYS,
    BANDS,
    HIT_BANDS_HIT_OFF_DB,
    HIT_BANDS_OFF_DB,
    HIT_WINDOW_KEYS,
    HIT_WINDOWS,
    LEVEL_OFF_DB,
    ONSET_TOLERANCE_SEC,
    OPEN_HIHAT_RUN_SEC,
    SAME_POSITION_MIN_HITS,
    SAME_POSITION_SEC,
    SAME_POSITION_SHARE,
    TIME_OFF_SEC,
    TIME_SHIFT_SEC,
    crash_outcomes,
    hit_band_balance_db,
    hit_band_mono_loss_db,
    hit_level_errors,
    hit_time_errors,
    hits_at_same_position,
    open_hihat_outcomes,
    same_type_hits,
    split_bands,
    stereo_is_wide,
)
from drumeval.second_pass import SECOND_PASS_THRESHOLD, added_with_other_class, second_pass_hits  # noqa: E402
from drumeval.styles import (  # noqa: E402
    HAT_BAND_HZ, HAT_HALF_DB, HAT_LATE_SEC, HAT_OPEN_DB, HAT_STYLE_NAMES, HAT_STYLES, STYLE_CLASSES, TOGETHER_NAMES, TOGETHER_SEC, StyleKit,
    build_style_kit, hihat_styles, picked_samples, render_midi_styled, short_and_double_by_style, styled_short_and_double, together_groups,
)
from drumeval.timbre import LEVEL_WEIGHT as TIMBRE_LEVEL_WEIGHT, match_timbre  # noqa: E402
from stft_distance import load_mono  # noqa: E402


from drumeval.stems import (  # noqa: E402,F401  (find_stem などは drumeval.stems に移した。ここからも使える)
    AUDIO_EXT, PART_NAMES, detect_drum_start, find_part_stems, find_stem, read_label_offset, read_start_override, resolve_start,
    truth_hits_in_window,
)


def pseudo_truth_from_parts(parts: dict[str, Path], max_seconds: float, sr_target: int | None, start_sec: float = 0.0,
                            levels_out: dict[str, np.ndarray] | None = None) -> list[Hit]:
    """パート別ステムの打点検出を「疑似的な正解」にする。分離の誤りはそのまま残るので目安。時刻は start_sec からの相対。

    `levels_out` を渡すと、種類ごとの打の大きさ（大きい打を 0 dB とした相対値）を入れる（小さい打が多いステムは漏れを疑う）。
    """
    hits: list[Hit] = []
    for cls, path in parts.items():
        x, sr = load_mono(str(path), sr_target)
        x = x[int(start_sec * sr) :]
        if max_seconds and x.size > max_seconds * sr:
            x = x[: int(max_seconds * sr)]
        times, levels = onsets_from_part(x, sr, cls=cls, return_levels=True)
        if levels_out is not None:
            levels_out[cls] = levels
        for t in times:
            hits.append(Hit(float(t), cls, None))
    hits.sort(key=lambda h: h.time)
    return hits


def list_songs(stems_dir: Path) -> list[tuple[str, Path, Path]]:
    """(曲ID, フォルダ, ステムのファイル) の一覧。フォルダごとでも、音声ファイルが直接並んでいてもよい。"""
    songs = []
    for p in sorted(stems_dir.iterdir()):
        if p.is_dir():
            f = find_stem(p)
            if f:
                songs.append((p.name, p, f))
        elif p.suffix.lower() in AUDIO_EXT:
            songs.append((p.stem, stems_dir, p))
    return songs


def timeline(x: np.ndarray, renders: dict[str, np.ndarray], hits: list[Hit], sr: int, win_sec: float = 2.0, hop_sec: float = 1.0) -> list[dict]:
    """2 秒の窓ごとの距離（各再現 vs 元）と、窓の中の種類別の打数。どの区間が悪いかを見る。"""
    from collections import Counter

    n_win = max(int((x.size / sr - win_sec) / hop_sec) + 1, 1)
    rows = []
    for k in range(n_win):
        t0 = k * hop_sec
        a, b = int(t0 * sr), int((t0 + win_sec) * sr)
        if b - a < int(0.5 * sr):
            break
        row = {"start": t0, "end": t0 + win_sec}
        for name, y in renders.items():
            row[name] = multi_resolution_stft_distance(x[a:b], y[a:b])["total"]
        if "self" in renders:
            e_x = float(np.sum(x[a:b] ** 2)) + 1e-12
            e_res = float(np.sum((x[a:b] - renders["self"][a:b]) ** 2)) + 1e-12
            row["unexplained_db"] = 10.0 * np.log10(e_res / e_x)  # 0 dB に近いほど、打点で説明できない音が多い
        c = Counter(to_coarse(h.cls) for h in hits if t0 <= h.time < t0 + win_sec)
        for cls in ("kick", "snare", "hihat", "tom", "cymbal"):
            row[cls] = c.get(cls, 0)
        rows.append(row)
    return rows


def write_audition(kit, path: Path, max_len_sec: float = 0.6, gap_sec: float = 0.25) -> None:
    """切り出した音を種類 → 層（弱→強）→ ラウンドロビンの順に並べた試聴用 WAV。切り出しそのものの質を耳で確かめる。"""
    import soundfile as sf

    sr = kit.sr
    pieces = []
    for cls in ("kick", "snare", "hihat", "tom", "cymbal"):
        for layer in kit.parts.get(cls, []):
            for smp in layer.samples:
                pieces.append(smp[: int(max_len_sec * sr)])
                pieces.append(np.zeros(int(gap_sec * sr)))
        if cls in kit.parts:
            pieces.append(np.zeros(int(0.6 * sr)))
    if not pieces:
        return
    y = np.concatenate(pieces)
    sf.write(path, (y / (np.max(np.abs(y)) + 1e-9) * 0.9).astype(np.float32), sr)


def _match_rms(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """y の RMS を x に合わせる（全体の音量差で STFT 距離が膨らまないようにする）。"""
    rx = np.sqrt(np.mean(x**2)) + 1e-9
    ry = np.sqrt(np.mean(y**2)) + 1e-9
    return y * (rx / ry)


def _fmt_bands(d: dict[str, float]) -> str:
    """帯域ごとの差（dB）を 1 つの欄に: 「低+0.1 中低-0.2 中-1.0 高-4.2 超高-6.5」。"""
    return " ".join(f"{k}{v:+.1f}" for k, v in d.items())


def _counts(hits: list[Hit]) -> str:
    from collections import Counter

    c = Counter(to_coarse(h.cls) for h in hits)
    return " ".join(f"{k[:2]}{c[k]}" for k in ("kick", "snare", "hihat", "tom", "cymbal") if c.get(k))


CHOKE_POLICIES: dict[str, bool | set[str]] = {"all": True, "hihat": {"hihat"}, "none": False}
# 「種類ごとの距離（本当のパートの録音が相手）」で、本当のパートの録音を、無音（その種類が鳴っていない）とみなす RMS
TRUE_PART_MIN_RMS = 1e-4


def parse_kit_size(text: str) -> dict[str, int]:
    """'24' か 'kick=48,snare=24,hihat=24,cymbal=24,tom=24' を 種類 → 数 にする（書いていない種類は既定）。'all' なら全部。"""
    out = {c: 24 for c in ("kick", "snare", "hihat", "tom", "cymbal")}
    if text.strip().lower() == "all":
        return {c: 0 for c in out}
    if "=" not in text:
        return {c: int(text) for c in out}
    for pair in text.split(","):
        if pair.strip():
            k, v = pair.split("=")
            out[k.strip()] = int(v)
    return out


def match_counts(score) -> tuple[int, int, int]:
    """種類ごとの採点の結果（`ClassScore`）から、（正解の打、推定の打、対応の付いた打）。`eval_egmd.py`、`sweep_transcription.py` と同じ数え方。"""
    hit = int(round(score.recall * score.n_ref)) if score.n_ref and score.n_est else 0
    return int(score.n_ref), int(score.n_est), hit


def pooled_counts(rows: list[dict], key: str = "match_counts") -> dict[str, tuple[int, int, int]]:
    """曲をまたいで足した、種類ごとの（正解の打、推定の打、対応の付いた打）。その種類を数えた曲が無ければ、入れない。

    `key` は、数える打: `match_counts` は採譜の打（モデルの出力そのまま）、`midi_match_counts` は MIDI にする打（合わせ直し、音の無い打の
    除外、採譜の 2 段目の後。`--parts nmfd` のときだけある）。
    """
    out: dict[str, list[int]] = {}
    for r in rows:
        for c, (n_ref, n_est, hit) in (r.get(key) or {}).items():
            a = out.setdefault(c, [0, 0, 0])
            a[0] += n_ref
            a[1] += n_est
            a[2] += hit
    return {c: (v[0], v[1], v[2]) for c, v in out.items()}


def pooled_counts_text(rows: list[dict], key: str = "match_counts") -> str:
    """まとめの行の文: 種類ごとに「当たり／余分／取りこぼし（適合率／再現率）」。数えた種類が無ければ、空の文字列。"""
    counts = pooled_counts(rows, key)
    parts = []
    for c in COARSE_CLASSES:
        if c not in counts:
            continue
        n_ref, n_est, hit = counts[c]
        p = hit / n_est if n_est else 0.0
        r = hit / n_ref if n_ref else 0.0
        parts.append(f"{c} {hit}／{n_est - hit}／{n_ref - hit}（{p:.2f}／{r:.2f}）")
    return "、".join(parts)


def load_stereo_window(wav: Path, start: float, n: int, sr: int) -> tuple[np.ndarray, np.ndarray] | None:
    """ステムが 2 チャンネルで、左右が違う音なら、評価の区間（`start` 秒から `n` サンプル。モノラルにした音 `x` と同じ区間）の、
    左と右。それ以外（モノラル、3 チャンネル以上、左右が同じ音）は None。「再現がモノラルである分」
    （`metrics.hit_band_mono_loss_db`）に使う。"""
    import soundfile as sf

    info = sf.info(str(wav))
    if info.channels != 2 or info.samplerate != sr:
        return None
    y, _ = sf.read(str(wav), dtype="float64", always_2d=True, start=int(start * sr), frames=n)
    if y.shape[0] < n:
        y = np.pad(y, ((0, n - y.shape[0]), (0, 0)))
    left, right = np.ascontiguousarray(y[:, 0]), np.ascontiguousarray(y[:, 1])
    return (left, right) if stereo_is_wide(left, right) else None


def evaluate_song(song_dir: Path, est_csv: Path | None, max_seconds: float, song_id: str | None = None, wav: Path | None = None,
                  model: str | None = None, render: bool = False, threshold: float | dict[str, float] | None = None, kit_size: str = "24",
                  choke: str = "all", start_sec: float | None = None, fit_fx: bool = False, fit_seconds: float = 20.0,
                  parts_mode: str = "sl", save_kit_dir: str | None = None, nmfd_residual: bool = True, nmfd_options: dict | None = None,
                  nmfd_legacy: bool = False, tag: str = "", input_level: str | None = None, second_pass: tuple[str, ...] = (),
                  kit_styles: tuple[str, ...] = (), onset_rule: str = "valley", level_trim_sec: float = 0.0,
                  match_timbre_db: float = 0.0, kit_together: bool = False, input_floor: float | None = None) -> dict:
    wav = wav or find_stem(song_dir)

    def out_path(name: str) -> Path:
        """書き出すファイルの置き場。`tag` があれば名前の末尾に付ける（rerender_parts_v5.wav）。モデルを替えた結果を並べて聞ける。"""
        base, ext = name.rsplit(".", 1)
        return song_dir / (f"{base}_{tag}.{ext}" if tag else name)

    x_full, sr = load_mono(str(wav), None)
    # 評価の開始位置: start.txt → --start → ドラムが鳴り始める位置の自動検出（キックとスネアのパート別ステムがあればその合計で）
    start = resolve_start(song_dir, x_full, sr, start_sec, load=lambda path, target_sr: load_mono(str(path), target_sr)[0])
    x = x_full[int(start * sr) :]
    if max_seconds and x.size > max_seconds * sr:
        x = x[: int(max_seconds * sr)]
    row: dict = {"id": song_id or song_dir.name, "start": start, "seconds": x.size / sr}

    second_candidates: list[Hit] | None = None
    if est_csv and est_csv.exists():
        est = load_hits(est_csv)
        row["est_source"] = est_csv.name
    elif model:
        from drumeval.infer import model_input_level, resolve_input_level, transcribe_onnx

        est = transcribe_onnx(x, sr, model, threshold, input_level, input_floor)
        if second_pass:
            # 採譜の 2 段目（試し）の候補: 同じモデルの出力を、その種類だけ、低いしきい値で拾い直す（`drumeval.second_pass`）
            second_candidates = [h for h in transcribe_onnx(x, sr, model, second_pass_thresholds(model, threshold, second_pass), input_level,
                                                            input_floor) if h.time < x.size / sr]
        # 既定は、モデルの json の通り（種類別のしきい値と、入力の音量）。しきい値を替えた回（--threshold、--thresholds）と、
        # 入力の音量をそろえた回は、名前に書く（json に input_level があるモデルで、そろえなかった回も）
        thr_text = ("" if threshold is None else "@" + "・".join(f"{c}={v:g}" for c, v in threshold.items()) if isinstance(threshold, dict)
                    else f"@{threshold:g}")
        level = resolve_input_level(model, input_level)
        level_text = f"、入力 {level}" if level else "、入力はそろえない" if model_input_level(model) else ""
        level_text += f"、入力の床 {input_floor:g} dB" if input_floor is not None else ""
        row["est_source"] = Path(model).stem + thr_text + level_text + (f"、2 段目 {'・'.join(second_pass)}" if second_pass else "")
    else:
        est = transcribe(x, sr)
        row["est_source"] = "baseline"
    est = [h for h in est if h.time < x.size / sr]
    row["est_counts"] = _counts(est)

    truth_path = next((p for p in (song_dir / "hits.csv", song_dir / "hits.mid", song_dir / "hits.midi") if p.exists()), None)
    parts = find_part_stems(song_dir)
    ref: list[Hit] | None = None
    labeled: tuple[str, ...] = ()  # 打をまとめて数える種類（正解のある種類）
    if truth_path:
        # 正解の時刻はファイルの先頭から。評価の区間（start から）の相対時刻に直す。label_offset.txt があれば、正解と音のずれも直す
        label_off = read_label_offset(song_dir)
        ref = truth_hits_in_window(load_hits(truth_path), start, x.size / sr, label_off)
        row["truth"] = "正解" + (f"（時刻を {label_off * 1000:+.0f} ms 直した）" if abs(label_off) >= 0.0005 else "")
    elif all(c in parts for c in M0_CLASSES):
        levels: dict[str, np.ndarray] = {}
        ref = pseudo_truth_from_parts(parts, x.size / sr, sr, start, levels_out=levels)  # シンバル・タムのステムがあればそれも含める
        row["truth"] = "疑似（パート別ステム）"
        # 種類ごとの打の大きさの分布: 0〜−10 ／ −10〜−20 ／ −20〜−30 dB の数。小さい側が多いステムは、漏れを打として数えている恐れがある
        row["pseudo_levels"] = " ".join(
            f"{c[:2]}{int(np.sum(v > -10))}/{int(np.sum((v <= -10) & (v > -20)))}/{int(np.sum(v <= -20))}"
            for c, v in ((c, levels[c]) for c in ("kick", "snare", "hihat", "tom", "cymbal") if c in levels))
        from drumeval import save_hits_csv

        # 先頭のコメント行に区間とラベルのあるパートを書く（微調整 `train_transcriber.py --finetune-stems` が読む）
        save_hits_csv(ref, song_dir / "hits_pseudo.csv",
                      meta={"start_sec": f"{start:.3f}", "seconds": f"{x.size / sr:.3f}", "parts": ",".join(sorted(parts))})
    if ref is not None:
        row["ref_counts"] = _counts(ref)
        scores = transcription_scores(ref, est)
        for c in M0_CLASSES:
            row[f"f_{c}"] = scores[c].f_measure
        row["m0_1"] = float(np.mean([scores[c].f_measure for c in M0_CLASSES]))
        # 打をまとめて数えるための数（まとめの行に出す）: 種類ごとの（正解の打、推定の打、対応の付いた打）。
        # 疑似正解の曲では、パート別ステムのある種類だけ（ステムの無い種類は、正解が無いので、推定の打を余分と数えない）
        labeled = COARSE_CLASSES if truth_path else tuple(c for c in COARSE_CLASSES if c in parts)
        row["match_counts"] = {c: match_counts(scores[c]) for c in labeled}
        _put_open_hihat(row, "open_hihat", ref, est)
        _put_crash(row, "crash", ref, est)
    row["parts"] = ",".join(sorted(parts)) if parts else ""

    # 切り出し (1): 混ざったドラムから、推定した打点で
    hits = estimate_velocities(est, None, x, sr) if any(h.velocity is None for h in est) else est
    segs = cut_segments(x, sr, hits)
    kit = build_kit(segs, sr)
    row["n_hits"] = len(hits)
    row["n_isolated"] = len(segs)
    row["layers"] = ", ".join(f"{c}:{len(ls)}/{kit.n_samples(c)}" for c, ls in kit.parts.items())
    if kit.parts:
        y = _match_rms(render_kit(hits, kit, duration=x.size / sr), x)
        row["stft_rerender"] = multi_resolution_stft_distance(x, y)["total"]
        if render:
            import soundfile as sf

            sf.write(out_path("rerender_mix.wav"), (y / (np.max(np.abs(y)) + 1e-9) * 0.9).astype(np.float32), sr)

    # 切り出し (2): パート別ステムから、パートごとの打点で
    #   parts_mode="sl":   分離ツール（SpectraLayers）のパート別ステムと、その打点検出（疑似正解）
    #   parts_mode="nmfd": 推定の打点（モデル）を初期値にした NMFD で自前に分けたパート（製品の経路）
    sl_parts: dict[str, tuple[np.ndarray, int]] = {}
    if parts:
        for c, path in parts.items():
            px, psr = load_mono(str(path), sr)
            px = px[int(start * psr) :]
            sl_parts[c] = (px[: x.size], psr)
    part_audio: dict[str, tuple[np.ndarray, int]] = {}
    ref_v: list[Hit] = []
    nmfd_hits = None
    nmfd_stats: dict = {}
    if parts_mode == "nmfd" and est:
        nmfd_hits = est  # 製品の経路: モデルの打点
    elif parts_mode == "nmfd-oracle" and ref is not None:
        nmfd_hits = ref  # NMFD の上限: 疑似正解の打点（分離の質だけを見る）
    if nmfd_hits:
        from drumeval.nmfd import LEGACY, PARTS, config_for, hit_confidence, parts_for_hits, separate, snr_db

        if nmfd_legacy:  # 2026-11-15 より前の設定（比較用）: 係数が累積する縛り方、短い窓、4 パート
            ncfg = config_for(sr, residual=nmfd_residual, **LEGACY)
            nmfd_parts = PARTS
        else:
            ncfg = config_for(sr, residual=nmfd_residual, **(nmfd_options or {}))
            nmfd_parts = parts_for_hits(nmfd_hits)  # タムの打が十分あればタムのパートも作る
        sep = separate(x, sr, nmfd_hits, ncfg, parts=nmfd_parts, stats=nmfd_stats)
        part_audio = {c: (sep[c], sr) for c in nmfd_parts}
        if second_pass and second_candidates is not None and parts_mode == "nmfd":
            # 採譜の 2 段目（試し）: 取りこぼした打を、そのパートの音で確かめて足す。パート分けは、元の打のまま（やり直さない）
            added = second_pass_hits(part_audio, nmfd_hits, second_candidates, second_pass)
            # 足した打のうち、ほかの種類の採譜の打と同時のもの（スネアやキックの位置に足した打。正解が要らない内訳）
            row["second_pass_with_other"] = added_with_other_class(added, nmfd_hits)
            row["second_pass"] = f"{_counts(added)}（ほかの種類の打と同時 {row['second_pass_with_other']}）" if added else "0"
            row["second_pass_n"] = len(added)
            nmfd_hits = sorted(nmfd_hits + added, key=lambda h: h.time)
        if sl_parts:
            # パート別ステム（分離ツールか、本当のパート）を基準にした SN 比。基準が無音の種類は出さない
            row["nmfd_snr"] = " ".join(f"{c[:2]}{snr_db(sl_parts[c][0], sep[c]):+.1f}" for c in part_audio
                                       if c in sl_parts and np.sqrt(np.mean(sl_parts[c][0] ** 2)) > 1e-4)
        for c, (px, psr) in part_audio.items():
            own_hits = [h for h in nmfd_hits if to_coarse(h.cls) == c]
            if own_hits:
                ref_v += estimate_velocities(own_hits, None, px, psr)
        ref_v.sort(key=lambda h: h.time)
        if render:
            import soundfile as sf

            for c, (px, psr) in part_audio.items():
                sf.write(out_path(f"nmfd_{c}.wav"), px.astype(np.float32), psr)
            if "residual" in sep:
                sf.write(out_path("nmfd_residual.wav"), sep["residual"].astype(np.float32), sr)
    elif parts and ref is not None:
        part_audio = {c: v for c, v in sl_parts.items() if np.sqrt(np.mean(v[0] ** 2)) > 1e-5}  # 無音のパートは除く
        for c, (px, psr) in part_audio.items():
            own_hits = [h for h in ref if to_coarse(h.cls) == c]
            if own_hits:
                ref_v += estimate_velocities(own_hits, None, px, psr)
        ref_v.sort(key=lambda h: h.time)
    if part_audio and ref_v:
        # 打点を、各パートの音の立ち上がりに合わせ直す（採譜の時刻は約 10 ms 刻み。切り出す音の頭と MIDI の時刻がそろう）
        refine_stats: dict = {}
        ref_v = refine_onsets(part_audio, ref_v, stats=refine_stats, onset_rule=onset_rule)
        corr_v = refine_stats["corr"]  # ひな形との相関（`ref_v` と同じ順）。合わせられなかった打は None
        # 立ち上がりの位置の、2 つの決め方の差（first-rise − valley、ms。ひな形のある種類ごと。正解が要らない ＝ 区分 A でも出る）
        gaps = refine_stats.get("rise_gap_ms") or {}
        if gaps:
            row["rise_gap_values"] = {c: float(gaps[c]) for c in COARSE_CLASSES if c in gaps}
            row["rise_gap"] = " ".join(f"{c[:2]}{g:+.1f}" for c, g in row["rise_gap_values"].items())
        if parts_mode == "nmfd":
            # 製品の経路（`drumeval.analyzer` と同じ）: そのパートに音の無い打（採譜の誤検出）を、MIDI とキットから除く
            own0 = hit_segments_from_parts(part_audio, ref_v, end_trim_sec=level_trim_sec)
            drop = silent_hits(ref_v, [20.0 * np.log10(np.max(np.abs(a)) + 1e-9) if a is not None else None for a in own0])
            if any(drop):
                row["dropped"] = _counts([h for h, d in zip(ref_v, drop) if d])
                ref_v = [h for h, d in zip(ref_v, drop) if not d]
                corr_v = [c for c, d in zip(corr_v, drop) if not d]
            if ref is not None:  # MIDI にする打点（合わせ直しと除外の後）の F 値
                sc = transcription_scores(ref, ref_v)
                row["f_midi"] = " ".join(f"{c[:2]}{sc[c].f_measure:.3f}" for c in M0_CLASSES)
                row["midi_match_counts"] = {c: match_counts(sc[c]) for c in labeled}
                _put_open_hihat(row, "midi_open_hihat", ref, ref_v)
                _put_crash(row, "midi_crash", ref, ref_v)
        if truth_path and ref is not None:
            # 時刻の外れた打: MIDI にする打の時刻を、正解の時刻と比べる（正解の打がある標本だけ。疑似正解は、時刻が粗いので、出さない）。
            # 種類ごとの値は（5 ms 超の数, 10 ms 超の数, 比べた打, 差の中央値 ms ＝ その種類の一定のずれ）
            row["time_off_values"] = {
                c: [int(np.sum(np.abs(e) > TIME_OFF_SEC[0])), int(np.sum(np.abs(e) > TIME_OFF_SEC[1])), int(e.size), float(np.median(e)) * 1000.0]
                for c, e in hit_time_errors(ref, ref_v).items()}
            row["time_off"] = " ".join(f"{c[:2]}{n5}/{n10}/{m}（{med:+.1f}）" for c, (n5, n10, m, med) in row["time_off_values"].items())
        # 位置を合わせられなかった打（音の頭や終わりの間際）は、キットの音の候補にしない（`drumeval.analyzer` と同じ）
        segs_p = aligned_segments(cut_segments_from_parts(part_audio, ref_v), ref_v, corr_v)
        if nmfd_stats:
            # 分離の確からしさ（0〜1）。他の音と重なった打（低い値）からは、方式 C の代表音を取らない（`drumeval.analyzer` と同じ）
            conf = hit_confidence(nmfd_stats, ref_v, sr)
            attach_confidence(segs_p, ref_v, conf)
            row["confidence"] = " ".join(
                f"{c[:2]}{np.median(v):.2f}" for c in ("kick", "snare", "hihat", "tom", "cymbal")
                if (v := [cf for h, cf in zip(ref_v, conf) if to_coarse(h.cls) == c and cf is not None]))
        total = np.zeros_like(x)
        for c, (px, psr) in part_audio.items():
            total[: px.size] += px
        row["stft_parts_sum"] = multi_resolution_stft_distance(x, _match_rms(total, x))["total"]  # 分離の整合性（0 に近いほどパートの和が元に等しい）
        # 帯域ごとの差（dB）。パートの和は絶対的な差（残差に落ちた分）、再現は音量をそろえた後の差（高域が負なら「こもる」）
        row["bands_sum_db"] = band_balance_db(x, total, sr, match_rms=False)
        row["bands_sum"] = _fmt_bands(row["bands_sum_db"])
        row["parts_mode"] = parts_mode + ("" if nmfd_residual or not parts_mode.startswith("nmfd") else "（残差なし）") + (
            "（従来の設定）" if nmfd_legacy and parts_mode.startswith("nmfd") else "") + (
            f"、立ち上がりの位置 {onset_rule}" if onset_rule != "valley" else "") + (
            f"、強さの区間の終わり −{level_trim_sec * 1000:g} ms" if level_trim_sec > 0.0 else "") + (
            f"、音色の合う音 ±{match_timbre_db:g} dB" if match_timbre_db > 0.0 else "")
        ys = _match_rms(self_render_from_parts(part_audio, ref_v, x.size / sr), x)
        row["stft_self"] = multi_resolution_stft_distance(x, ys)["total"]  # 自己再現: 打点の誤りと区間の切り方だけの損失
        row["bands_self_db"] = band_balance_db(x, ys, sr)
        row["bands_self"] = _fmt_bands(row["bands_self_db"])
        # 各打の「自分の区間」から、元の音量と特徴（音量・減衰・明るさ）を取る
        own = hit_segments_from_parts(part_audio, ref_v, end_trim_sec=level_trim_sec)
        levels = [20.0 * np.log10(np.max(np.abs(a)) + 1e-9) if a is not None else None for a in own]
        feats = [segment_features(a, sr) if a is not None else None for a in own]
        # 次の打の頭で、大きさが決まる打: 区間の終わり（次の打の立ち上がりの頭）を切ると、大きさが 3 dB を超えて下がる打（音と打点だけで数える）
        tail = level_tail_hits(part_audio, ref_v)
        if tail:
            row["level_tail_values"] = {c: [n, m] for c, (n, m) in tail.items()}
            row["level_tail"] = " ".join(f"{c[:2]}{n}/{m}" for c, (n, m) in tail.items())
        def count_level_off(used: list[float | None]) -> None:
            """強さの外れた打: 打の大きさ（MIDI の強さの元）を、本当のパート別の録音での、同じ打の大きさと比べる。正解の打と、
            本当のパートの録音がある標本だけ（区分 A のパート別ステムは、分離の道具の出力 ＝ 本当の大きさではないので、出さない）。"""
            if not (nmfd_hits and truth_path and ref is not None and sl_parts):
                return
            errs = hit_level_errors(ref, {c: px for c, (px, _) in sl_parts.items()}, ref_v, used, sr)
            row["level_off_values"] = {c: [int(np.sum(np.abs(e) > LEVEL_OFF_DB[0])), int(np.sum(np.abs(e) > LEVEL_OFF_DB[1])), int(e.size)]
                                       for c, e in errs.items()}
            row["level_off"] = " ".join(f"{c[:2]}{n3}/{n6}/{m}" for c, (n3, n6, m) in row["level_off_values"].items())

        count_level_off(levels)
        row["n_isolated_parts"] = len(segs_p)
        # A: 3 層 × 3 音（従来）
        kit_p = build_kit(segs_p, sr)
        row["layers_parts"] = ", ".join(f"{c}:{len(ls)}/{kit_p.n_samples(c)}" for c, ls in kit_p.parts.items())
        if kit_p.parts:
            yp = _match_rms(render_kit(ref_v, kit_p, duration=x.size / sr), x)
            row["stft_rerender_parts"] = multi_resolution_stft_distance(x, yp)["total"]
            # B: 3 層 × 3 音 ＋ 打ごとの音量合わせ ＋ チョーク
            yb = _match_rms(render_kit(ref_v, kit_p, duration=x.size / sr, hit_levels_db=levels, gain_match=True, choke=True), x)
            row["stft_parts_gain_choke"] = multi_resolution_stft_distance(x, yb)["total"]
            # C: 特徴で選んだ代表 kit_size 音 ＋ 特徴の近い音を選ぶ ＋ 音量合わせ ＋ チョーク（方針 3 通り）
            kit_f = build_kit_by_features(segs_p, sr, n_per_class=parse_kit_size(kit_size))
            row["kit_features"] = ", ".join(f"{c}:{kit_f.n_samples(c)}" for c in kit_f.parts)
            renders_c = {}
            for name, policy in CHOKE_POLICIES.items():
                y_ = _match_rms(render_kit(ref_v, kit_f, duration=x.size / sr, hit_levels_db=levels, hit_features=feats, gain_match=True, choke=policy,
                                           hit_audio=own, align=True), x)
                renders_c[name] = y_
                row[f"stft_parts_features_{name}"] = multi_resolution_stft_distance(x, y_)["total"]
            row["stft_parts_features"] = row[f"stft_parts_features_{choke}"]
            yc = renders_c[choke]
            row["bands_c_db"] = band_balance_db(x, yc, sr)
            row["bands_c"] = _fmt_bands(row["bands_c_db"])
            # MIDI だけで鳴らす（プラグインの鳴らし方）: 強さ 1〜127 を各種類の打の音量の範囲に対応させ、音量の最も近い代表音を選ぶ。
            # 方式 C は打ごとに元の音の特徴で音を選ぶので、MIDI には無い情報を使っている。DAW で実際に鳴るのはこちら。
            # キットは MIDI 用（製品のキット）: 音量の順に区分し、各区分から普通の音を選ぶ（`build_kit_by_level`）
            kit_m = build_kit_by_level(segs_p, sr, n_per_class=parse_kit_size(kit_size))
            row["kit_midi"] = ", ".join(f"{c}:{kit_m.n_samples(c)}" for c in kit_m.parts)
            for c in kit_m.parts:
                kit_m.level_range[c] = level_range_for([lv for lv, h in zip(levels, ref_v) if lv is not None and to_coarse(h.cls) == c])
            hits_midi = [Hit(h.time, h.cls, velocity_for_level(lv, kit_m.level_range[to_coarse(h.cls)])
                             if lv is not None and to_coarse(h.cls) in kit_m.level_range else h.velocity) for h, lv in zip(ref_v, levels)]
            # 音色の合う音に当てる試し（`--match-timbre`。`drumeval.timbre`。評価の道具だけ）: 打の強さを、少しだけ動かして、その打の音色に
            # 近いキットの音に当てる。キットと鳴らし方は、そのまま。下の「代表 48 音」「k-means のキット」は、キットの音が違うので、動かす前の強さ
            hits_level = hits_midi
            if match_timbre_db > 0.0 and parts_mode.startswith("nmfd"):
                hits_midi = match_timbre(hits_level, levels, kit_m, part_audio, match_timbre_db)
                shift = [level_for_velocity(b.velocity, kit_m.level_range[to_coarse(a.cls)]) - level_for_velocity(a.velocity, kit_m.level_range[to_coarse(a.cls)])
                         if to_coarse(a.cls) in kit_m.level_range else 0.0 for a, b in zip(hits_level, hits_midi)]
                row["timbre_values"] = {c: [sum(1 for d in v if d != 0.0), len(v), float(np.sum(np.abs(v)))] for c in kit_m.parts
                                        if (v := [d for d, h in zip(shift, hits_level) if to_coarse(h.cls) == c])}
                row["timbre"] = " ".join(f"{c[:2]}{n}/{m}" for c, (n, m, _) in row["timbre_values"].items())
                count_level_off([lv + d if lv is not None else None for lv, d in zip(levels, shift)])
            # キットを、奏法ごとに分ける試し（`--kit-styles`。`drumeval.styles`。評価の道具だけ）: ハイハットの打を、パートの音の鳴りの長さで
            # 「開・半・閉」に分けて、キットの音も、打も、その組の中で当てる。打（時刻・種類・強さ）と、保存するキット・MIDI は、そのまま
            kit_s = None
            styles_m: list[str | None] = [None] * len(hits_midi)
            if kit_styles and parts_mode.startswith("nmfd"):
                style_of: dict[tuple[str, float], str] = {}
                if "hihat" in kit_styles and "hihat" in part_audio and "hihat" in kit_m.parts:
                    sel = [i for i, h in enumerate(hits_midi) if to_coarse(h.cls) == "hihat"]
                    for i, name in zip(sel, hihat_styles(part_audio["hihat"][0], part_audio["hihat"][1], [hits_midi[i].time for i in sel])):
                        styles_m[i] = name
                        style_of[("hihat", hits_midi[i].time)] = name
                kit_s = build_style_kit(segs_p, sr, kit_m, style_of, n_per_class=parse_kit_size(kit_size))
                n_hat = {name: sum(1 for v in styles_m if v == name) for name in HAT_STYLES}
                n_smp = kit_s.n_samples("hihat")
                row["kit_styles_values"] = {"hihat": {"hits": n_hat, "samples": {name: n_smp.get(name, 0) for name in HAT_STYLES}}}
                row["kit_styles"] = "hihat " + "／".join(f"{HAT_STYLE_NAMES[name]} {n_hat[name]}" for name in HAT_STYLES) + (
                    "（音 " + "+".join(str(n_smp.get(name, 0)) for name in HAT_STYLES) + "）" if n_smp else "（分けない: 奏法が 1 つ）")
            # キットを、一緒に鳴る打ごとに分ける試し（`--kit-together`。`drumeval.styles` の `together_groups`。評価の道具だけ）: 同じ位置で、ほかの
            # どの種類が鳴っているかで、全部の種類の音の組を分けて、打も、その組の中で当てる。打と、保存するキット・MIDI は、そのまま
            if kit_together and parts_mode.startswith("nmfd"):
                styles_m = list(together_groups(hits_midi))
                kit_s = build_style_kit(segs_p, sr, kit_m, {(to_coarse(h.cls), h.time): g for h, g in zip(hits_midi, styles_m)},
                                        n_per_class=parse_kit_size(kit_size), confident_in_class=True)
                row["kit_together_values"] = {}
                for c in kit_m.parts:
                    own_g = [g for h, g in zip(hits_midi, styles_m) if to_coarse(h.cls) == c]
                    n_smp = kit_s.n_samples(c)  # 組が 1 つしか無い種類は、分けない（空）
                    row["kit_together_values"][c] = {"hits": {g: own_g.count(g) for g in TOGETHER_NAMES if g in own_g},
                                                     "samples": n_smp or {"all": len(kit_m.all_samples(c))}}
                row["kit_together"] = " ".join(
                    f"{c[:2]} " + "・".join(f"{TOGETHER_NAMES[g]}{n}" + (f"({v['samples'].get(g, 0)})" if "all" not in v["samples"] else "") for g, n in v["hits"].items())
                    + (f"({v['samples']['all']}、分けない)" if "all" in v["samples"] else "") for c, v in row["kit_together_values"].items() if v["hits"])

            def midi_render(sel_idx: list[int] | None = None) -> np.ndarray:
                """MIDI だけで鳴らす（`sel_idx` を渡すと、その打だけ）。`--kit-styles`・`--kit-together` の回は、打の組から音を選ぶ。"""
                sel_hits = hits_midi if sel_idx is None else [hits_midi[i] for i in sel_idx]
                if kit_s is None:
                    return render_midi(sel_hits, kit_m, duration=x.size / sr)
                sel_styles = styles_m if sel_idx is None else [styles_m[i] for i in sel_idx]
                return render_midi_styled(sel_hits, sel_styles, kit_s, duration=x.size / sr)

            y_midi = midi_render()
            ym = _match_rms(y_midi, x)
            row["stft_midi"] = multi_resolution_stft_distance(x, ym)["total"]
            # 打の位置での帯域の差（再現 − 元。音と打点だけで数える ＝ 正解が要らない）: その種類の打の所（頭・胴・尾の窓）だけで、MIDI だけで
            # 鳴らした音（音量は、そろえない ＝ プラグインで鳴る大きさ）と、元のステムを、帯域ごとに比べる。全区間の帯域の差
            # （「帯域の差 dB: MIDI だけで鳴らす − 元」）では、キックの所だけのこもり、スネアの余韻だけの不足は、ほかの音に埋もれる
            x_bands, y_bands = split_bands(x, sr), split_bands(y_midi, sr)
            hit_bands = {c: hit_band_balance_db(x_bands, y_bands, sr, [h.time for h in hits_midi if to_coarse(h.cls) == c])
                         for c in M0_CLASSES if c in kit_m.parts}
            hit_bands = {c: v for c, v in hit_bands.items() if v}
            if hit_bands:
                row["hit_bands_values"] = hit_bands
                # 「再現」がモノラルである分: プラグインの「元のステム」は、ファイルのチャンネルのまま鳴り、「再現」は、モノラルの音が
                # 中央で鳴る。元のステムを、モノラルにすると、同じ窓の中で、帯域ごとに、どれだけ減るか（解析と関係なく決まる分）
                pair = load_stereo_window(wav, start, x.size, sr)
                if pair is not None:
                    l_bands, r_bands = split_bands(pair[0], sr), split_bands(pair[1], sr)
                    mono = {c: hit_band_mono_loss_db(l_bands, r_bands, sr, [h.time for h in hits_midi if to_coarse(h.cls) == c])
                            for c in hit_bands}
                    mono = {c: v for c, v in mono.items() if v}
                    if mono:
                        row["hit_bands_mono_values"] = mono
            # 短く鳴る打: 余韻の途中で切れたキットの音が当たり、次の同じ種類の打までの間隔が、その音より長い打（正解が要らない数え方）
            if kit_s is not None:
                short, double_s = styled_short_and_double(hits_midi, styles_m, kit_s, x.size / sr)
                if kit_styles:
                    # 奏法ごとの、短く鳴る打と 2 つ鳴る打（正解が要らない）: 「開」と出た打に、2 つ鳴る打が多い曲は、その位置を聞く
                    by_style = short_and_double_by_style(hits_midi, styles_m, kit_s, x.size / sr, "hihat")
                    hat_v = row["kit_styles_values"]["hihat"]
                    hat_v["short"] = {name: by_style.get(name, (0, 0, 0))[1] for name in HAT_STYLES}
                    hat_v["double"] = {name: by_style.get(name, (0, 0, 0))[2] for name in HAT_STYLES}
                    row["kit_styles"] = (row["kit_styles"][:-1] + "。2 つ鳴る打 " + "+".join(str(hat_v["double"][name]) for name in HAT_STYLES)
                                         + "、短く鳴る打 " + "+".join(str(hat_v["short"][name]) for name in HAT_STYLES) + "）")
            else:
                short, double_s = short_ringing_hits(hits_midi, kit_m, x.size / sr), None
            row["midi_short"] = " ".join(f"{c[:2]}{n}/{m}" for c, (n, m) in short.items())
            row["midi_short_values"] = {c: [n, m] for c, (n, m) in short.items()}
            # 2 つ鳴る打: 中に 2 つ目の音の立ち上がりがあるキットの音が当たり、次の同じ種類の打で止まる前に、それが鳴る打（音だけで数える。スネアとハイハット）
            double = double_s if double_s is not None else double_sounding_hits(hits_midi, kit_m, x.size / sr)
            row["midi_double"] = " ".join(f"{c[:2]}{n}/{m}" for c, (n, m) in double.items())
            row["midi_double_values"] = {c: [n, m] for c, (n, m) in double.items()}
            # 打の細かい種類（開いた／閉じたハイハット、タムの高さ、ライド／クラッシュ、スネアの打面／リム）と、当たるキットの音の細かい種類が、
            # 同じ打（正解に、細かい種類がある標本だけ）。音の選び方は `render_midi` と同じ ＝ 打の強さだけ（`--kit-styles`・`--kit-together` の回は、組の中で）
            picked = picked_samples(hits_midi, styles_m, kit_s if kit_s is not None else StyleKit(kit_m))
            if ref is not None:
                cut_at = {id(s.audio): s.time for s in segs_p}
                src = [cut_at.get(id(p[0])) if p is not None else None for p in picked]
                same = {c: same_type_hits(ref, hits_midi, src, c) for c in kit_m.parts}
                same = {c: v for c, v in same.items() if v}
                if same:
                    row["same_type_values"] = {c: {g: [n, m] for g, (n, m) in v.items()} for c, v in same.items()}
                    row["same_type"] = " ".join(f"{c[:2]} " + "・".join(f"{g}{n}/{m}" for g, (n, m) in v.items()) for c, v in same.items())
            # キックと同じ位置のタム: 本物の演奏では、少ない。多い曲は、採譜が、1 つの音を、キックとタムの両方として出している疑い（打点だけで数える）
            n_at_kick, n_tom = hits_at_same_position(hits_midi, "tom", "kick")
            if n_tom:
                row["midi_tom_at_kick"] = f"{n_at_kick}/{n_tom}"
                row["midi_tom_at_kick_values"] = [n_at_kick, n_tom]
            row["bands_midi_db"] = band_balance_db(x, ym, sr)
            row["bands_midi"] = _fmt_bands(row["bands_midi_db"])
            # MIDI だけの損失の内訳: その種類だけ自己再現に置き換えたときの距離の下がり幅（どの種類が MIDI だけだと遠いか）
            y_by_cls = {c: midi_render([i for i, h in enumerate(hits_midi) if to_coarse(h.cls) == c])
                        for c in sorted(part_audio) if c in kit_m.parts}
            total_m = sum(y_by_cls.values())
            shares_m = []
            for c, y_c in y_by_cls.items():
                y_self_c = self_render_from_parts({c: part_audio[c]}, [h for h in ref_v if to_coarse(h.cls) == c], x.size / sr)
                d_alt = multi_resolution_stft_distance(x, _match_rms(total_m - y_c + y_self_c, x))["total"]
                shares_m.append((c, row["stft_midi"] - d_alt))
            row["loss_shares_midi"] = " ".join(f"{c[:2]}{v:+.2f}" for c, v in sorted(shares_m, key=lambda t: -t[1]))
            # 位置の確かさ: MIDI の時刻に置いた代表音を、その打の元の音と相互相関で合わせ直すと何 ms 動くか。5 ms を超える打の割合
            # （打点の時刻と、切り出した音の頭がそろっていれば 0 に近い。方式 C は打ごとに合わせ直すので、ずれていても隠れる）。
            # 目安: 正解の時刻で確かめると、本当に 5 ms 以上ずれた打の 4〜8 割を拾い、ずれていない打の 0.2〜1.5%（ハイハットは 1〜7%）を
            # 誤って数える。低い音のキックは周期ぶん滑った位置でも相関が高いので、MIDI の位置より 1.25 倍以上良い位置だけを数える
            lead_n = int(round(SAMPLE_LEAD_SEC * sr))
            off_by = {}
            for c in kit_m.parts:
                px = part_audio[c][0]
                lags = []
                for i_h, (h, a) in enumerate(zip(hits_midi, own)):
                    if to_coarse(h.cls) != c or a is None or picked[i_h] is None:
                        continue
                    smp = picked[i_h][0]
                    start_h = max(int(round(h.time * sr)) - lead_n, 0)  # キットの音と同じ切り方（打点の 2 ms 前から、その打の区間の終わりまで）
                    lags.append(_onset_lag(px[start_h : start_h + lead_n + a.size], smp, sr, margin=1.25) / sr * 1000.0)
                if lags:
                    off_by[c] = float(np.mean(np.abs(np.array(lags)) > 5.0))
            row["midi_offsets"] = " ".join(f"{c[:2]}{v:.2f}" for c, v in off_by.items())
            row["midi_offsets_values"] = off_by
            # 代表音を 48 音に増やしたとき（既定の音の数を決める材料。MIDI は同じ）
            kit_48 = build_kit_by_level(segs_p, sr, n_per_class=48)
            kit_48.level_range = dict(kit_m.level_range)
            ym48 = _match_rms(render_midi(hits_level, kit_48, duration=x.size / sr), x)
            row["stft_midi_48"] = multi_resolution_stft_distance(x, ym48)["total"]
            # 2026-11-17 までのキット（方式 C と同じ、特徴の k-means の代表）を、同じ MIDI で鳴らしたとき（キットの選び方の聞き比べ用）。
            # MIDI 用のキットは各音量帯の「普通の音」を選ぶので、開いたハイハットなどの明るい打の分が抜けて、超高域が少し下がる
            kit_km = replace(kit_f, level_range=dict(kit_m.level_range))
            ykm = _match_rms(render_midi(hits_level, kit_km, duration=x.size / sr), x)
            row["stft_midi_km"] = multi_resolution_stft_distance(x, ykm)["total"]
            row["bands_midi_km_db"] = band_balance_db(x, ykm, sr)
            if parts_mode == "nmfd":
                write_hits_midi(hits_midi, out_path("hits_model.mid"))  # モデルの打点（強さは上の約束。保存したキットと合わせて DAW で鳴らせる）
            elif row.get("truth", "").startswith("疑似"):
                write_hits_midi(hits_midi, song_dir / "hits_pseudo.mid")  # 疑似正解（本当の正解がある曲では書かない）
            if render:
                import soundfile as sf

                sf.write(out_path("rerender_midi.wav"), (ym / (np.max(np.abs(ym)) + 1e-9) * 0.9).astype(np.float32), sr)
                sf.write(out_path("rerender_midi_k48.wav"), (ym48 / (np.max(np.abs(ym48)) + 1e-9) * 0.9).astype(np.float32), sr)
                sf.write(out_path("rerender_midi_km.wav"), (ykm / (np.max(np.abs(ykm)) + 1e-9) * 0.9).astype(np.float32), sr)
            # 上限: 全部の切り出し音を代表にし、自分自身だけ除いて最も近い音を選ぶ（特徴による選び方の天井）
            kit_all = build_kit_by_features(segs_p, sr, n_per_class=0, min_confidence=0.0)
            y_all = _match_rms(render_kit(ref_v, kit_all, duration=x.size / sr, hit_levels_db=levels, hit_features=feats, gain_match=True,
                                          choke=CHOKE_POLICIES[choke], hit_audio=own, align=True, leave_one_out=True), x)
            row["stft_parts_ceiling"] = multi_resolution_stft_distance(x, y_all)["total"]
            # D: 埋め込み（先頭 0.25 秒の対数メル）で代表を選び、各打に最も近い音を選ぶ ＋ 音量合わせ ＋ 位置合わせ ＋ チョーク
            embs = [head_embedding(a, sr) if a is not None else None for a in own]
            kit_e = build_kit_by_features(segs_p, sr, n_per_class=parse_kit_size(kit_size), feature_fn=head_embedding)
            yd = _match_rms(render_kit(ref_v, kit_e, duration=x.size / sr, hit_levels_db=levels, hit_features=embs, gain_match=True,
                                       choke=CHOKE_POLICIES[choke], hit_audio=own, align=True), x)
            row["stft_parts_embed"] = multi_resolution_stft_distance(x, yd)["total"]
            kit_e_all = build_kit_by_features(segs_p, sr, n_per_class=0, feature_fn=head_embedding)
            yd_all = _match_rms(render_kit(ref_v, kit_e_all, duration=x.size / sr, hit_levels_db=levels, hit_features=embs, gain_match=True,
                                           choke=CHOKE_POLICIES[choke], hit_audio=own, align=True, leave_one_out=True), x)
            row["stft_parts_embed_ceiling"] = multi_resolution_stft_distance(x, yd_all)["total"]
            if render:
                import soundfile as sf

                sf.write(out_path("rerender_parts_embed.wav"), (yd / (np.max(np.abs(yd)) + 1e-9) * 0.9).astype(np.float32), sr)
            # M0-3 を実ステムで: 疑似正解の打点を合成の汎用キットで鳴らした音を「乾いた音」とし、固定チェーンを元のステムに当てはめる
            if fit_fx:
                from drumeval.fx import apply_chain, fit_chain
                from drumeval.synth import render as render_synth

                dry = render_synth(ref_v, sr=sr, duration=x.size / sr, variation=0.0)
                params, log = fit_chain(dry, x, sr, max_seconds=fit_seconds, maxiter=3)
                wet = apply_chain(dry, sr, params)
                row["fx_before"] = multi_resolution_stft_distance(x, _match_rms(dry, x))["total"]
                row["fx_after"] = multi_resolution_stft_distance(x, _match_rms(wet, x))["total"]
                row["fx_params"] = (f"gain {params.gain_db:+.1f}dB low {params.low_shelf_db:+.1f} peak {params.peak_hz:.0f}Hz{params.peak_db:+.1f} "
                                    f"high {params.high_shelf_db:+.1f} rt60 {params.reverb_rt60:.2f}s mix {params.reverb_mix:.2f}")
                if render:
                    import soundfile as sf

                    sf.write(song_dir / "synthkit_dry.wav", (dry / (np.max(np.abs(dry)) + 1e-9) * 0.9).astype(np.float32), sr)
                    sf.write(song_dir / "synthkit_fx.wav", (wet / (np.max(np.abs(wet)) + 1e-9) * 0.9).astype(np.float32), sr)
            # 時間軸の診断: どの区間で C が悪いか、そこで自己再現も悪いか（打点側の問題か、代表音の不足か）
            tl = timeline(x, {"self": ys, "C": yc}, ref_v, sr)
            worst = sorted(tl, key=lambda r: -r["C"])[:5]
            row["worst_windows"] = "; ".join(
                f"{r['start']:.0f}-{r['end']:.0f}s C {r['C']:.2f} 自己 {r['self']:.2f} 未説明 {r['unexplained_db']:.0f}dB (ki{r['kick']} sn{r['snare']} hi{r['hihat']} cy{r['cymbal']})" for r in worst)
            # 種類ごとの損失の内訳: その種類だけ自己再現に置き換えたときの距離の下がり幅
            d_c = row["stft_parts_features"]
            shares = []
            for c in sorted(part_audio):
                keep = [i for i, h in enumerate(ref_v) if to_coarse(h.cls) != c]
                # 残りの種類は、元の方式 C と同じ鳴らし方（位置を相互相関で合わせる）。2026-11-17 まで、ここだけ位置を合わせずに
                # 鳴らしていたので、内訳が全部の種類で負になることがあった
                y_rest = render_kit([ref_v[i] for i in keep], kit_f, duration=x.size / sr, hit_levels_db=[levels[i] for i in keep],
                                    hit_features=[feats[i] for i in keep], gain_match=True, choke=CHOKE_POLICIES[choke],
                                    hit_audio=[own[i] for i in keep], align=True)
                y_self_c = self_render_from_parts({c: part_audio[c]}, [h for h in ref_v if to_coarse(h.cls) == c], x.size / sr)
                d = multi_resolution_stft_distance(x, _match_rms(y_rest + y_self_c, x))["total"]
                shares.append((c, d_c - d))
            row["loss_shares"] = " ".join(f"{c[:2]}{v:+.2f}" for c, v in sorted(shares, key=lambda t: -t[1]))
            # 種類ごとの距離: その種類だけを鳴らした音と、そのパートの音（キットを切り出した元）との距離。MIDI だけ／方式 C／自己再現。
            # 混ざった音の距離では、キックやスネアの違いはハイハットやシンバルの差に埋もれる（区分 A の a07 で、MIDI だけだと
            # キックが方式 C より悪いと聞こえたが、混ざった音の内訳ではキックの分は小さかった）
            part_d: dict[str, tuple[float, float, float]] = {}
            for c, y_c in y_by_cls.items():
                sel = [i for i, h in enumerate(ref_v) if to_coarse(h.cls) == c]
                ref_c = part_audio[c][0]
                if not sel or c not in kit_f.parts or np.sqrt(np.mean(ref_c**2)) < 1e-5:
                    continue
                y_cc = render_kit([ref_v[i] for i in sel], kit_f, duration=x.size / sr, hit_levels_db=[levels[i] for i in sel],
                                  hit_features=[feats[i] for i in sel], gain_match=True, choke=CHOKE_POLICIES[choke],
                                  hit_audio=[own[i] for i in sel], align=True)
                y_sc = self_render_from_parts({c: part_audio[c]}, [ref_v[i] for i in sel], x.size / sr)
                part_d[c] = (part_stft_distance(ref_c, y_c), part_stft_distance(ref_c, y_cc), part_stft_distance(ref_c, y_sc))
            row["part_dist_values"] = part_d
            row["part_dist"] = " ".join(f"{c[:2]}{m:.2f}/{cc:.2f}/{sf_:.2f}" for c, (m, cc, sf_) in part_d.items())
            if nmfd_hits and truth_path and ref is not None and sl_parts:
                # 種類ごとの距離（本当のパートの録音が相手）: 上の距離は、相手が、その回のパートの音（キットを切り出した元）なので、
                # パート分けや採譜を変えると、相手も変わる ＝ 2 つの回の数字の差は、「元の音に、どちらが近いか」を表さない（2026-12-25 に、
                # パート分けを差し替えた比べで、向きが逆に出た）。こちらは、同じ「その種類だけを MIDI で鳴らした音」を、本当のパート別の
                # 録音と比べる（相手が変わらない）。条件は「強さの外れた打」と同じ（正解の打と、本当のパートの録音がある標本だけ）。
                part_true = {c: part_stft_distance(sl_parts[c][0], y_by_cls[c]) for c in part_d
                             if c in sl_parts and np.sqrt(np.mean(sl_parts[c][0] ** 2)) >= TRUE_PART_MIN_RMS}
                row["part_dist_true_values"] = part_true
                row["part_dist_true"] = " ".join(f"{c[:2]}{v:.2f}" for c, v in part_true.items())
            if render:
                import csv as _csv

                with open(out_path("timeline.csv"), "w", newline="", encoding="utf-8") as f:
                    w = _csv.DictWriter(f, fieldnames=list(tl[0].keys()))
                    w.writeheader()
                    w.writerows(tl)
            if render:
                import soundfile as sf

                sf.write(out_path("rerender_parts_3x3.wav"), (yp / (np.max(np.abs(yp)) + 1e-9) * 0.9).astype(np.float32), sr)
                sf.write(out_path("rerender_parts.wav"), (yc / (np.max(np.abs(yc)) + 1e-9) * 0.9).astype(np.float32), sr)
                sf.write(out_path("rerender_self.wav"), (ys / (np.max(np.abs(ys)) + 1e-9) * 0.9).astype(np.float32), sr)
                write_audition(kit_m, out_path("kit_parts_audition.wav"))  # 製品のキット（MIDI 用）の音を、種類 → 弱→強 の順に
            if save_kit_dir:
                from drumeval.extract import save_kit

                save_kit(kit_m, song_dir / save_kit_dir)  # 製品のキット（MIDI 用）。hits_model.mid と合わせてプラグインで鳴らせる
                row["kit_saved"] = str(song_dir / save_kit_dir / "kit.json")
    if render:
        import soundfile as sf

        sf.write(song_dir / "original_cut.wav", x.astype(np.float32), sr)  # 同じ長さに切った元（聞き比べ用）
    return row


def resolve_model_path(model: str | None, song_id: str) -> str | None:
    """`--model` に `{id}` があれば曲 ID に置き換える（leave-one-out で曲ごとに別のモデルを使う: `crnn_ft_{id}.onnx`）。"""
    if not model:
        return None
    return model.replace("{id}", song_id)


def second_pass_thresholds(model: str, threshold: float | dict[str, float] | None, classes: tuple[str, ...]) -> dict[str, float]:
    """採譜の 2 段目の候補を拾うしきい値: `classes` の種類だけ `SECOND_PASS_THRESHOLD`（1 段目の方が低ければ、1 段目の値）、ほかは 1 段目と同じ。"""
    from drumeval.infer import load_meta, resolve_thresholds

    first = resolve_thresholds(model, threshold)
    names = load_meta(model)[1]
    base = {c: float(first[c]) if isinstance(first, dict) else float(first) for c in names}
    unknown = [c for c in classes if c not in base]
    if unknown:
        raise ValueError(f"--second-pass の種類がモデルに無い: {'、'.join(unknown)}（モデルの種類: {'、'.join(names)}）")
    return {**base, **{c: min(SECOND_PASS_THRESHOLD, base[c]) for c in classes}}


def parse_thresholds(spec: str) -> dict[str, float]:
    """`"hihat=0.7,snare=0.75"` → `{"hihat": 0.7, "snare": 0.75}`。形が違えば ValueError。"""
    out: dict[str, float] = {}
    for item in spec.split(","):
        name, sep, value = item.strip().partition("=")
        try:
            out[name.strip()] = float(value)
        except ValueError:
            sep = ""
        if not sep or not name.strip() or not 0.0 < out.get(name.strip(), 0.0) < 1.0:
            raise ValueError(f"--thresholds は「種類=値」をコンマで並べる（値は 0 と 1 の間。例: hihat=0.7,snare=0.75）: {spec}")
    return out


OPEN_HIHAT_KEYS = ("hihat", "both", "cymbal", "none")  # 表の欄の順: ハイハットだけ／両方／シンバルだけ／どちらも無い


def _put_open_hihat(row: dict, key: str, ref: list[Hit], hits: list[Hit]) -> None:
    """正解のオープンのハイハットの位置に、`hits` が出したもの（`metrics.open_hihat_outcomes`）を、行に書く。数える打が無ければ、書かない
    （細かい種類の無い正解 ＝ 疑似正解と、オープンのハイハットの無い曲）。"""
    oh = open_hihat_outcomes(ref, hits)
    if oh["hits"]:
        row[key] = "/".join(str(oh[k]) for k in OPEN_HIHAT_KEYS)
        row[f"{key}_values"] = oh
        # そのうち、続けて叩かれる打（1 つ前のハイハットの打もオープンで、OPEN_HIHAT_RUN_SEC 以内 ＝ オープンで刻む所）。無ければ、書かない
        run = open_hihat_outcomes(ref, hits, after_open_sec=OPEN_HIHAT_RUN_SEC)
        if run["hits"]:
            row[f"{key}_run_values"] = run


def pooled_open_hihat(rows: list[dict], key: str = "open_hihat_values") -> dict[str, int]:
    """`open_hihat_outcomes` の数を、曲をまたいで足す。数のある曲が無ければ、空。"""
    vals = [r[key] for r in rows if r.get(key)]
    return {k: sum(v[k] for v in vals) for k in ("hits", *OPEN_HIHAT_KEYS)} if vals else {}


def open_hihat_line(rows: list[dict]) -> str | None:
    """まとめの行「正解のオープンのハイハットの位置に、採譜が出したもの」。数える打のある曲が無ければ None。"""
    def text(p: dict[str, int]) -> str:
        with_cymbal = p["both"] + p["cymbal"]
        return (f"ハイハットだけ {p['hihat']}、ハイハットとシンバルの両方 {p['both']}、シンバルだけ {p['cymbal']}、どちらも無い {p['none']}"
                f"（{p['hits']} 打。シンバルが出た打 {with_cymbal}／{p['hits']} ＝ {100.0 * with_cymbal / p['hits']:.1f}%）")

    def with_run(key: str) -> str:
        """全部の打の数と、そのうち、続けて叩かれる打の数（あれば）。"""
        run = pooled_open_hihat(rows, f"{key}_run_values")
        return text(pooled_open_hihat(rows, f"{key}_values")) + (
            f"、うち、続けて叩かれる打 ＝ ハイハットだけ {run['hihat']}、両方 {run['both']}、シンバルだけ {run['cymbal']}、どちらも無い {run['none']}"
            f"（{run['hits']} 打）" if run else "")

    if not pooled_open_hihat(rows):
        return None
    midi = pooled_open_hihat(rows, "midi_open_hihat_values")
    return (f"- 正解のオープンのハイハットの位置（{1000 * ONSET_TOLERANCE_SEC:g} ms 以内）に、採譜が出したもの（全部の曲の合計。正解に、シンバルが"
            f"同じ位置にある打は、数えない）: 採譜の打 ＝ {with_run('open_hihat')}" + (f"。MIDI にする打 ＝ {with_run('midi_open_hihat')}" if midi else "")
            + "。採譜が、オープンのハイハットに、シンバルを出すと、書き出した MIDI では、その位置に、シンバルのノートがある（か、何も無い）。"
            "切り出したキットのまま鳴らす分には、パート分けが、その音を、打のあるパートに入れるので、鳴る ＝ 距離には、出にくい。"
            "v6 は、生音のキットで出す（StemGMD の 20 曲で、96 打のうち、両方 22、シンバルだけ 6）。E-GMD の音では、出さない。"
            f"「続けて叩かれる打」は、1 つ前のハイハットの打もオープンで、{OPEN_HIHAT_RUN_SEC:g} 秒以内のもの（オープンで刻む所。v6 は、E-GMD の録音では、"
            "174 打のうち 163 が、ハイハットだけ）。採譜モデルどうしを比べる数（正解に、細かい種類がある標本だけ。区分 A には、出ない）。")


CRASH_KEYS = ("cymbal", "hihat", "none")  # 表の欄の順: シンバル／ハイハットだけ（取り違え）／どちらも無い（取りこぼし）


def _put_crash(row: dict, key: str, ref: list[Hit], hits: list[Hit]) -> None:
    """正解のクラッシュ系の打の位置に、`hits` が出したもの（`metrics.crash_outcomes`）を、行に書く。数える打が無ければ、書かない
    （細かい種類の無い正解 ＝ 疑似正解と、クラッシュ系の打の無い曲）。"""
    v = crash_outcomes(ref, hits)
    if v["hits"]:
        row[key] = "/".join(str(v[k]) for k in CRASH_KEYS)
        row[f"{key}_values"] = v


def pooled_crash(rows: list[dict], key: str = "crash_values") -> dict[str, int]:
    """`crash_outcomes` の数を、曲をまたいで足す。数のある曲が無ければ、空。"""
    vals = [r[key] for r in rows if r.get(key)]
    return {k: sum(v[k] for v in vals) for k in ("hits", *CRASH_KEYS)} if vals else {}


def crash_line(rows: list[dict]) -> str | None:
    """まとめの行「正解のクラッシュ系の位置に、採譜が出したもの」。数える打のある曲が無ければ None。"""
    def text(p: dict[str, int]) -> str:
        return (f"シンバル {p['cymbal']}、ハイハットだけ {p['hihat']}、どちらも無い {p['none']}"
                f"（{p['hits']} 打。シンバルが出た打 {100.0 * p['cymbal'] / p['hits']:.1f}%）")

    est, midi = pooled_crash(rows), pooled_crash(rows, "midi_crash_values")
    if not est:
        return None
    return (f"- 正解のクラッシュ系の打（crash・splash・china）の位置（{1000 * ONSET_TOLERANCE_SEC:g} ms 以内）に、採譜が出したもの（全部の曲の合計。"
            f"正解のハイハットも同じ位置にある打は、ハイハットだけが出ていても「どちらも無い」に数える）: 採譜の打 ＝ {text(est)}"
            + (f"。MIDI にする打 ＝ {text(midi)}" if midi else "")
            + "。「ハイハットだけ」は、取り違え ＝ 書き出した MIDI では、ハイハットのノートになる。「どちらも無い」は、取りこぼし ＝ その位置では、"
            "ほかのパートの音だけが鳴る。余分なシンバル（上の、打をまとめた数）と、合わせて読む。採譜モデルどうしを比べる数（正解に、細かい種類が"
            "ある標本だけ。区分 A には、出ない。`docs/phase0/結果/2026-12-31_シンバルの取りこぼし_クラウドの標本での測定.md`）。")


def pooled_kit_styles(rows: list[dict]) -> dict[str, dict[str, int]]:
    """`--kit-styles` の回の、種類 → 奏法ごとの打の数（全部の曲の合計）と、曲の数（`songs`）、キットを分けた曲の数（`split_songs`）。

    奏法ごとの、短く鳴る打（`short_<奏法>`）と、2 つ鳴る打（`double_<奏法>`）の数も入る。
    """
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        for c, v in (r.get("kit_styles_values") or {}).items():
            tot = out.setdefault(c, {"songs": 0, "split_songs": 0})
            tot["songs"] += 1
            tot["split_songs"] += int(sum(1 for n in v["samples"].values() if n) >= 2)
            for name, n in v["hits"].items():
                tot[name] = tot.get(name, 0) + n
            for key in ("short", "double"):
                for name, n in (v.get(key) or {}).items():
                    tot[f"{key}_{name}"] = tot.get(f"{key}_{name}", 0) + n
    return out


def kit_styles_line(rows: list[dict]) -> str | None:
    """まとめの行「キットを、奏法ごとに分ける試し」（`--kit-styles` の回だけ）。"""
    hat = pooled_kit_styles(rows).get("hihat")
    if not hat:
        return None
    return ("- **キットを、奏法ごとに分ける試し（`--kit-styles`）: ハイハットの打 " + "／".join(f"{HAT_STYLE_NAMES[k]} {hat.get(k, 0)}" for k in HAT_STYLES)
            + f"**（{hat['songs']} 曲。キットを分けた曲 ＝ 2 つ以上の奏法に音がある曲は {hat['split_songs']}）。"
            + "そのうち、2 つ鳴る打は " + "／".join(f"{HAT_STYLE_NAMES[k]} {hat.get('double_' + k, 0)}" for k in HAT_STYLES)
            + "、短く鳴る打は " + "／".join(f"{HAT_STYLE_NAMES[k]} {hat.get('short_' + k, 0)}" for k in HAT_STYLES)
            + "（正解が要らない数。「開」と出た打に、2 つ鳴る打が多ければ、「開」の組は、長く鳴る打ではなく、音の中に別の音が入っている打を"
            "集めている疑い ＝ その位置を聞く。曲ごとの数は、表の欄のかっこの中）。ハイハットの打を、パートの音の鳴りの長さ"
            f"（{HAT_BAND_HZ / 1000:g} kHz より上の帯域が、打の後 {1000 * HAT_LATE_SEC[0]:g}〜{1000 * HAT_LATE_SEC[1]:g} ms で、頭の山から何 dB 下がるか）で、"
            f"開（{-HAT_OPEN_DB:g} dB 以内）・半（{-HAT_HALF_DB:g} dB 以内）・閉に分けて、キットの音も、打も、その組の中で当てる（`drumeval/styles.py`）。"
            "評価の道具だけの試しで、プラグインには無い。打（時刻・種類・強さ）と、書き出す MIDI・保存するキットは、分けない回と同じ。変わるのは、"
            "MIDI だけで鳴らした音（`rerender_midi.wav`、「STFT（MIDI だけで鳴らす）」、種類ごとの距離、位置のずれる打、短く鳴る打、2 つ鳴る打）。"
            "奏法ごとに `--kit-size` 個まで選ぶので、ハイハットの音の数は、分けない回より多い ＝ 距離は、音が増えただけでも良くなる（対照は、"
            "`--kit-styles` を付けずに `--kit-size hihat=72` を付けた回。分けたキットより、音が多い対照なので、音の数の効きを、多めに見る）。"
            "「開・半・閉」は、鳴りの長さに付けた名前で、叩き方そのものではない。")


def pooled_same_type(rows: list[dict]) -> dict[str, dict[str, list[int]]]:
    """種類 → 細かい種類の組 → [同じ組の音が当たった打, 比べた打]（`metrics.same_type_hits` を、曲をまたいで足した数）。"""
    out: dict[str, dict[str, list[int]]] = {}
    for r in rows:
        for c, groups in (r.get("same_type_values") or {}).items():
            for g, (n, m) in groups.items():
                tot = out.setdefault(c, {}).setdefault(g, [0, 0])
                tot[0] += n
                tot[1] += m
    return out


def same_type_line(rows: list[dict]) -> str | None:
    """まとめの行「打と同じ細かい種類の音が当たる打」。細かい種類のある正解の曲が無ければ None。"""
    tot = pooled_same_type(rows)
    if not tot:
        return None

    def text(c: str, groups: dict[str, list[int]]) -> str:
        n, m = sum(v[0] for v in groups.values()), sum(v[1] for v in groups.values())
        songs = sum(1 for r in rows if c in (r.get("same_type_values") or {}))
        return f"{c} {n}/{m}（{100.0 * n / m:.0f}%、{songs} 曲。" + "、".join(f"{g} {a}/{b}" for g, (a, b) in groups.items()) + "）"

    return ("- 打と同じ細かい種類の、キットの音が当たる打（MIDI にする打のうち、正解の細かい種類 ＝ 開いた／閉じたハイハット、タムの高さ、ライド／クラッシュ、"
            "スネアの打面／リム、の分かる打）: " + "、".join(text(c, v) for c, v in sorted(tot.items()))
            + "。プラグインは、キットの音を、打の強さだけで選ぶ ＝ 1 つの種類の中に、違う音が混ざっていると、開いたハイハットの打で、閉じた音が鳴ることがある"
            f"（音の種類は、その音を切り出した打の、正解の細かい種類。{1000 * SAME_POSITION_SEC:g} ms 以内）。その種類の打が、細かい種類 1 つだけの曲は、数えない。"
            "正解に、細かい種類がある標本だけ（区分 A には、出ない）。")


def pooled_timbre(rows: list[dict]) -> dict[str, dict[str, float]]:
    """`--match-timbre` の回の、種類 → 強さを動かした打の数（`moved`）、打の数（`hits`）、動いた幅の合計（`sum_db`。動かさなかった打は 0）。"""
    out: dict[str, dict[str, float]] = {}
    for r in rows:
        for c, (n, m, total) in (r.get("timbre_values") or {}).items():
            tot = out.setdefault(c, {"moved": 0, "hits": 0, "sum_db": 0.0})
            tot["moved"] += n
            tot["hits"] += m
            tot["sum_db"] += total
    return out


def timbre_line(rows: list[dict]) -> str | None:
    """まとめの行「音色の合う音に当てる試し」（`--match-timbre` の回だけ）。"""
    tot = pooled_timbre(rows)
    if not tot:
        return None
    return ("- **音色の合う音に当てる試し（`--match-timbre`）で、強さを動かした打: "
            + "、".join(f"{c} {int(v['moved'])}/{int(v['hits'])}" + (f"（動いた打の平均 {v['sum_db'] / v['moved']:.1f} dB）" if v["moved"] else "")
                        for c, v in tot.items())
            + "**。MIDI で鳴らすときは、強さだけで音を選ぶので、大きさが近くて、響きや明るさの違う音が当たることがある。打の強さを、書いた幅の中で"
            "動かして、その打の音色（パートの音の、頭・胴・余韻 × 5 つの帯域）に、最も近いキットの音に当てる（`drumeval/timbre.py`。強さを 1 dB 動かすのは、"
            f"音色の差 {TIMBRE_LEVEL_WEIGHT:g} dB と同じ重さ。スネアとハイハットでは、その打に無い、2 つ目の音が入っている音は、避ける）。"
            "評価の道具だけの試しで、プラグインには無い。変わるのは、打の強さだけ（時刻・種類・キット・鳴らし方は、付けない回と同じ）＝ 書き出す MIDI の"
            "強さも変わる。「強さの外れた打」は、動かした後の強さで数える。")


def pooled_time_off(rows: list[dict]) -> dict[str, dict[str, float]]:
    """時刻の外れた打を、曲をまたいで足す: 種類 → `off5`・`off10`・`hits`（打の数）、`songs`（その種類を比べた曲）、`shifted_songs`
    （一定のずれ ＝ 曲ごとの、差の中央値、の絶対値が `TIME_SHIFT_SEC` を超える曲）、`median_shift_ms`（一定のずれの、曲をまたいだ中央値）。"""
    out: dict[str, dict[str, float]] = {}
    for c in COARSE_CLASSES:
        vals = [r["time_off_values"][c] for r in rows if c in (r.get("time_off_values") or {})]
        if vals:
            shifts = np.array([v[3] for v in vals])
            out[c] = {"off5": int(sum(v[0] for v in vals)), "off10": int(sum(v[1] for v in vals)), "hits": int(sum(v[2] for v in vals)),
                      "songs": len(vals), "shifted_songs": int(np.sum(np.abs(shifts) > TIME_SHIFT_SEC * 1000.0)),
                      "median_shift_ms": float(np.median(shifts))}
    return out


def time_off_line(rows: list[dict]) -> str | None:
    """まとめの行「時刻の外れた打」（`metrics.hit_time_errors`）。正解の打のある曲が無ければ None。"""
    pooled = pooled_time_off(rows)
    if not pooled:
        return None
    txt = [f"{c} {v['off5']}／{v['off10']}／{v['hits']}（{100.0 * v['off5'] / v['hits']:.1f}%／{100.0 * v['off10'] / v['hits']:.1f}%。"
           f"一定のずれは、曲の中央が {v['median_shift_ms']:+.1f} ms、{TIME_SHIFT_SEC * 1000:g} ms を超える曲が {v['shifted_songs']}／{v['songs']}）"
           for c, v in pooled.items()]
    return (f"- 時刻の外れた打（全部の曲の合計。{TIME_OFF_SEC[0] * 1000:g} ms 超／{TIME_OFF_SEC[1] * 1000:g} ms 超／比べた打）: " + "、".join(txt) + "。"
            "MIDI にする打の時刻（合わせ直しの後）と、正解の時刻の差。比べるのは、正解の打と 30 ms 以内で対応の付いた打だけ（余分な打、"
            "取りこぼした打は、入らない）。「一定のずれ」は、曲と種類ごとの、差の中央値（その種類の打が、まとめて早いか遅いか）。"
            "プラグインの中の再生では、一定のずれは、音の位置に出ない（切り出した音の頭も、同じだけずれる）。書き出した MIDI を、ほかの音源で"
            "鳴らすときと、キットを、ほかの MIDI で鳴らすときに、種類の間のずれになる。MIDI だけで鳴らした音の距離では、見えない。"
            "正解の打がある標本だけに出る（正解の時刻が、音と合っている標本で読む）。")


def pooled_rise_gap(rows: list[dict]) -> dict[str, dict[str, float]]:
    """立ち上がりの位置の、2 つの決め方の差（`refine_onsets` の `stats["rise_gap_ms"]`）を、曲をまたいで数える: 種類 → `songs`
    （その種類のひな形がある曲）、`over3`（差の絶対値が `TIME_SHIFT_SEC` を超える曲）、`median_ms`（差の、曲をまたいだ中央値）。"""
    out: dict[str, dict[str, float]] = {}
    for c in COARSE_CLASSES:
        vals = np.array([r["rise_gap_values"][c] for r in rows if c in (r.get("rise_gap_values") or {})])
        if vals.size:
            out[c] = {"songs": int(vals.size), "over3": int(np.sum(np.abs(vals) > TIME_SHIFT_SEC * 1000.0)), "median_ms": float(np.median(vals))}
    return out


def rise_gap_line(rows: list[dict]) -> str | None:
    """まとめの行「立ち上がりの位置の、2 つの決め方の差」（正解が要らない）。ひな形のある曲が無ければ None。"""
    pooled = pooled_rise_gap(rows)
    if not pooled:
        return None
    limit = TIME_SHIFT_SEC * 1000.0
    txt = [f"{c} {v['over3']}／{v['songs']}（{v['median_ms']:+.1f} ms）" for c, v in pooled.items()]
    many = [f"{r['id']}（" + " ".join(f"{c[:2]}{g:+.1f}" for c, g in r["rise_gap_values"].items() if abs(g) > limit) + "）"
            for r in rows if any(abs(g) > limit for g in (r.get("rise_gap_values") or {}).values())]
    return (f"- 立ち上がりの位置の、2 つの決め方の差（種類ごと。差が {limit:g} ms を超える曲／その種類のひな形がある曲（差の、曲の中央））: "
            + "、".join(txt) + f"。{limit:g} ms を超える曲と種類: " + ("、".join(many) if many else "無い") + "。"
            "打点の合わせ直しの最後に、ひな形の立ち上がりの位置を決める 2 つの決め方（いまの valley と、試しの first-rise ＝ `--onset-rule`）の、"
            "位置の差（first-rise − valley、ms。正なら、いまの決め方の方が、手前）。音と打点だけで数える（正解が要らない）。差の大きい種類は、"
            "いまの決め方が、打の手前の音（ほかの種類の音の残り、分離のにじみ）の坂を、立ち上がりとみなして、その種類の打を、まとめて早く"
            f"出している疑いがある（クラウドの標本では、差が {limit:g} ms を超えた（曲 × 種類）の 9 割あまりで、いまの決め方の時刻が、正解から "
            f"{limit:g} ms を超えてずれていた）。どちらの決め方で合わせた回でも、同じ値が出る。")


def tom_at_kick_line(rows: list[dict]) -> str | None:
    """まとめの行「キックと同じ位置のタム」（`metrics.hits_at_same_position`。打点だけで数える）。タムの打のある曲が無ければ None。"""
    tkv = [(str(r["id"]), *r["midi_tom_at_kick_values"]) for r in rows if r.get("midi_tom_at_kick_values")]
    if not tkv:
        return None
    n, m = sum(v[1] for v in tkv), sum(v[2] for v in tkv)
    many = [f"{i}（{a}／{b}）" for i, a, b in tkv if b >= SAME_POSITION_MIN_HITS and a >= SAME_POSITION_SHARE * b]
    return (f"- キックと同じ位置のタム（MIDI にする打。全部の曲の合計。キックと同じ位置（{1000 * SAME_POSITION_SEC:g} ms 以内）のタム／タムの打）: "
            f"{n}／{m}（{100.0 * n / m:.1f}%）。タムが {SAME_POSITION_MIN_HITS} 打以上で、その {100 * SAME_POSITION_SHARE:g}% 以上が、キックと同じ位置の曲: "
            + ("、".join(many) if many else "無い") + "。打点だけで数える（正解が要らない）。本物の演奏（E-GMD の正解。タムが 5 打以上の 582 の演奏）では、"
            "この割合は、中央が 0、9 割の演奏で 0.36 以下で、0.8 以上は 0.7%。割合の高い曲は、採譜が、1 つの音を、キックとタムの両方として出している疑いがある"
            "（キックの位置にタムを出す、か、タムの位置にキックを出す）: パート分けは、その音を、キックとタムに分けるので、書き出した MIDI では、"
            "キックの位置にタムのノートがあり、どちらの強さも、小さく出る。本当に、タムとキックを一緒に叩く曲もあるので、数だけでは、決まらない。")


def pooled_level_tail(rows: list[dict]) -> dict[str, dict[str, int]]:
    """「次の打の頭で、大きさが決まる打」を、曲をまたいで足した数。種類 → その打の数（`tail`）と、比べた打の数（`hits`）。"""
    out: dict[str, dict[str, int]] = {}
    for c in COARSE_CLASSES:
        vals = [r["level_tail_values"][c] for r in rows if c in (r.get("level_tail_values") or {})]
        if vals:
            out[c] = {"tail": int(sum(v[0] for v in vals)), "hits": int(sum(v[1] for v in vals))}
    return out


def level_tail_line(rows: list[dict]) -> str | None:
    """まとめの行「次の打の頭で、大きさが決まる打」（`extract.level_tail_hits`。正解が要らない）。パートの音のある曲が無ければ None。"""
    pooled = pooled_level_tail(rows)
    if not pooled:
        return None
    txt = [f"{c} {v['tail']}／{v['hits']}（{100.0 * v['tail'] / v['hits']:.1f}%）" for c, v in pooled.items()]
    return ("- 次の打の頭で、大きさが決まる打（MIDI にする打。全部の曲の合計。その打／比べた打）: " + "、".join(txt) + "。"
            "打の大きさ（MIDI の強さの元）は、打点から、次の同じ種類の打点までの区間の最大値。その最大値が、区間の終わりの "
            f"{1000 * LEVEL_TAIL_TRIM_SEC:g} ms（次の打の立ち上がりの頭）にあって、そこを切ると {LEVEL_TAIL_DB:g} dB を超えて下がる打を数える"
            "（音と打点だけで数える。正解が要らない）。そういう打は、自分の音ではなく、次の打の頭の大きさで、強さが決まっている"
            "（弱い打の次に、強い打が来ると、弱い打が、大きすぎる強さになる）。区間の終わりを切って測る試しは `--level-trim 4`"
            "（付けた回でも、この行は、切る前と比べた数を出す）。")


def _hit_bands_cell(v: dict | None) -> str:
    """打の位置での帯域の差の、1 つの窓の欄:
    「-0.0／-0.5／-0.8／-1.2／—（打ごとの中央 -0.0／-0.1／-0.3／-0.9／—。足りない打 0／6／15／21／—%。43 打）」。値の無い帯域は「—」。"""
    if not v:
        return ""
    names = [name for name, _, _ in BANDS]
    db = "／".join(f"{v['db'][name]:+.1f}" if name in v["db"] else "—" for name in names)
    med = "／".join(f"{v['med'][name]:+.1f}" if name in v["med"] else "—" for name in names)
    low = "／".join(f"{100.0 * v['low'][name]:.0f}" if name in v["low"] else "—" for name in names)
    return f"{db}（打ごとの中央 {med}。足りない打 {low}%。{v['n']} 打）"


def _mono_cell(v: dict | None) -> str:
    """「再現がモノラルである分」の、1 つの窓の欄: 「-0.0／-0.3／-1.2／-2.5／-3.0」。値の無い帯域は「—」。"""
    if not v:
        return ""
    return "／".join(f"{v['db'][name]:+.1f}" if name in v["db"] else "—" for name, _, _ in BANDS)


def pooled_hit_bands(rows: list[dict]) -> dict:
    """打の位置での帯域の差（`metrics.hit_band_balance_db`）を、`--json` の形に: `songs`（曲 → 種類 → 窓 → `n`・`db`・`med`・`low`）と、
    `median`（種類 → 窓 → 帯域 → 曲をまたいだ、差 ＝ `db` の中央値）、`below`（同じ形で、差が −`HIT_BANDS_OFF_DB` より下の曲の数）、
    `above`（同じ形で、差が +`HIT_BANDS_OFF_DB` より上の曲の数）、`counts`（同じ形で、値のある曲の数）。打ごとの差の中央値（`med`）
    についても、同じ 3 つ: `hit_median`・`hit_below`・`hit_above`。窓と帯域の名前は、英字（`HIT_WINDOW_KEYS`・`BAND_KEYS`）。
    値のある曲が無ければ、空。ステレオのステムの曲があれば、「再現がモノラルである分」（`metrics.hit_band_mono_loss_db`）も:
    `mono_songs`（曲 → 種類 → 窓 → `n`・`db`）と `mono_median`（種類 → 窓 → 帯域 → 中央値）。"""
    songs: dict[str, dict] = {}
    for r in rows:
        hv = r.get("hit_bands_values")
        if hv:
            songs[str(r["id"])] = {c: {HIT_WINDOW_KEYS[w]: {"n": v["n"], **{key: {BAND_KEYS[b]: d for b, d in v[key].items()}
                                                                         for key in ("db", "med", "low")}}
                                       for w, v in by_w.items()} for c, by_w in hv.items()}
    if not songs:
        return {}
    out: dict[str, dict] = {"songs": songs}
    for key, names in (("db", ("median", "below", "above")), ("med", ("hit_median", "hit_below", "hit_above"))):
        median, below, above = ({} for _ in range(3))
        for c in M0_CLASSES:
            for w in HIT_WINDOW_KEYS.values():
                for b in BAND_KEYS.values():
                    vals = [v[c][w][key][b] for v in songs.values() if b in v.get(c, {}).get(w, {}).get(key, {})]
                    if vals:
                        median.setdefault(c, {}).setdefault(w, {})[b] = float(np.median(vals))
                        below.setdefault(c, {}).setdefault(w, {})[b] = int(sum(1 for d in vals if d < -HIT_BANDS_OFF_DB))
                        above.setdefault(c, {}).setdefault(w, {})[b] = int(sum(1 for d in vals if d > HIT_BANDS_OFF_DB))
        out.update(zip(names, (median, below, above)))
    out["counts"] = {c: {w: {b: sum(1 for v in songs.values() if b in v.get(c, {}).get(w, {}).get("db", {})) for b in by_b}
                         for w, by_b in by_w.items()} for c, by_w in out["median"].items()}
    mono_songs: dict[str, dict] = {}
    for r in rows:
        mv = r.get("hit_bands_mono_values")
        if mv:
            mono_songs[str(r["id"])] = {c: {HIT_WINDOW_KEYS[w]: {"n": v["n"], "db": {BAND_KEYS[b]: d for b, d in v["db"].items()}}
                                            for w, v in by_w.items()} for c, by_w in mv.items()}
    if mono_songs:
        mono_median: dict[str, dict] = {}
        for c in M0_CLASSES:
            for w in HIT_WINDOW_KEYS.values():
                for b in BAND_KEYS.values():
                    vals = [v[c][w]["db"][b] for v in mono_songs.values() if b in v.get(c, {}).get(w, {}).get("db", {})]
                    if vals:
                        mono_median.setdefault(c, {}).setdefault(w, {})[b] = float(np.median(vals))
        out["mono_songs"] = mono_songs
        out["mono_median"] = mono_median
    return out




def pooled_kit_together(rows: list[dict]) -> dict[str, dict]:
    """`--kit-together` の回の、種類 → `hits`（一緒に鳴る打の組 → 打の数。全部の曲の合計）、`samples`（その種類の音の数の、曲の平均）、`songs`。"""
    out: dict[str, dict] = {}
    for r in rows:
        for c, v in (r.get("kit_together_values") or {}).items():
            if not v["hits"]:
                continue
            tot = out.setdefault(c, {"songs": 0, "hits": {}, "samples": 0.0})
            tot["songs"] += 1
            tot["samples"] += sum(v["samples"].values())
            for g, n in v["hits"].items():
                tot["hits"][g] = tot["hits"].get(g, 0) + n
    for tot in out.values():
        tot["samples"] /= tot["songs"]
    return out


def kit_together_line(rows: list[dict]) -> str | None:
    """まとめの行「キットを、一緒に鳴る打ごとに分ける試し」（`--kit-together` の回だけ）。"""
    pooled = pooled_kit_together(rows)
    if not pooled:
        return None
    n_songs = sum(1 for r in rows if r.get("kit_together_values"))
    return (f"- **キットを、一緒に鳴る打ごとに分ける試し（`--kit-together`）**: {n_songs} 曲。打の組（合計）と、音の数（曲の平均）は、"
            + "。".join(f"{c} " + "／".join(f"{TOGETHER_NAMES[g]} {v['hits'][g]}" for g in TOGETHER_NAMES if g in v["hits"]) + f"（音 {v['samples']:.0f}）"
                       for c, v in pooled.items())
            + f"。同じ位置（{1000 * TOGETHER_SEC:g} ms 以内）で、ほかのどの種類が鳴っているかで、キットの音の組を分けて、打も、その組の中で、強さで当てる"
            "（音の無い組の打は、分けないキットの音で鳴る。候補は、分けないキットと同じ打 ＝ 分離の確からしさの低い打は、使わない）"
            "（`drumeval/styles.py` の `together_groups`）。評価の道具だけの試しで、プラグインには無い。打（時刻・種類・強さ）と、書き出す MIDI・"
            "保存するキットは、分けない回と同じ。変わるのは、MIDI だけで鳴らした音（`rerender_midi.wav`、「STFT（MIDI だけで鳴らす）」、種類ごとの"
            "距離、位置のずれる打、短く鳴る打、2 つ鳴る打）。組ごとに `--kit-size` 個まで選ぶので、音の数は、分けない回より多い ＝ 距離は、音が"
            "増えただけでも良くなる（対照は、`--kit-together` を付けずに、`--kit-size` で、上の音の数まで増やした回）。距離が良くなるのは、パート分けで"
            "分け合った音どうしが、同時の打で、足すと元に戻る組み合わせになる分が大きい、と読んだ ＝ 1 つのパートだけを聞く・別のパターンで"
            "鳴らすときに、同じだけ良くなるとは限らない。聞くまで、決めない。")


def hit_bands_lines(rows: list[dict]) -> list[str]:
    """まとめの行「打の位置での、帯域の差」（種類ごとに 1 行。正解が要らない）。値のある曲が無ければ、空。"""
    pooled = pooled_hit_bands(rows)
    if not pooled:
        return []
    band_of = {v: k for k, v in BAND_KEYS.items()}
    win_of = {v: k for k, v in HIT_WINDOW_KEYS.items()}
    lines = []
    for c, by_w in pooled["median"].items():
        n_songs = sum(1 for v in pooled["songs"].values() if c in v)
        def joined(table: dict) -> str:
            return "、".join(f"{win_of[w]} " + "／".join(f"{by_b[b]:+.1f}" if b in by_b else "—" for b in BAND_KEYS.values())
                            for w, by_b in table.items())

        off: list[str] = []
        over: list[str] = []
        for sid, v in pooled["songs"].items():
            # 足した差か、打ごとの差の中央値の、どちらかが外れた（窓 × 帯域）を、両方の値つきで出す
            values = [(f"{win_of[w]}の{band_of[b]} {d:+.1f}［打ごとの中央 {wv['med'][b]:+.1f}］", d, wv["med"][b])
                      for w, wv in v.get(c, {}).items() for b, d in wv["db"].items()]
            for found, items in ((off, [t for t, d, m in values if min(d, m) < -HIT_BANDS_OFF_DB]),
                                 (over, [t for t, d, m in values if max(d, m) > HIT_BANDS_OFF_DB])):
                if items:
                    found.append(f"{sid}（{'、'.join(items)}）")
        lines.append(f"- 打の位置での、帯域の差（**{c}** の打の所。MIDI だけで鳴らす − 元、dB。{n_songs} 曲の中央値。"
                     f"低／中低／中／高／超高）: " + joined(by_w) + "。打ごとの差の中央値では: " + joined(pooled["hit_median"].get(c, {}))
                     + f"。−{HIT_BANDS_OFF_DB:g} dB より下の曲: " + ("、".join(off) if off else "無い")
                     + f"。+{HIT_BANDS_OFF_DB:g} dB より上の曲: " + ("、".join(over) if over else "無い") + "。")
    if pooled.get("mono_median"):
        txt = []
        for c, by_w in pooled["mono_median"].items():
            txt.append(f"**{c}** " + "、".join(f"{win_of[w]} " + "／".join(f"{by_b[b]:+.1f}" if b in by_b else "—" for b in BAND_KEYS.values())
                                              for w, by_b in by_w.items()))
        lines.append(f"- 打の位置での、帯域の差のうち、「再現」がモノラルである分（元のステムを、モノラルにした音 − ステレオのまま、dB。"
                     f"ステレオのステムの {len(pooled['mono_songs'])} 曲の中央値。低／中低／中／高／超高）: " + "。".join(txt)
                     + "。プラグインの「元のステム」は、ステレオのまま鳴り、「再現」は、モノラルの音が中央で鳴る ＝ 解析が完全でも、この分だけ、"
                     "再現のその帯域が小さい（中央の音は 0、左右で関係の無い音 ＝ 広がり・残響は −3 dB）。上の行の差に、足して読む。")
    lines.append("- 「打の位置での、帯域の差」は、MIDI にする打の位置の窓（打点からの時間で、"
                 + "、".join(f"{w} ＝ {1000 * a:g}〜{1000 * b:g} ms" for w, a, b in HIT_WINDOWS)
                 + "。次の同じ種類の打の手前で切る）の中だけで、MIDI だけで鳴らした音と、元のステムを、帯域ごとに比べた差（音量は、そろえない ＝ "
                 "プラグインで鳴る大きさ。音と打点だけで数える ＝ 正解が要らない）。負なら、その種類の打の所で、再現のその帯域が足りない"
                 "（キックの頭・胴の「中低」「中」「高」が負 ＝ キックがこもる。スネアの尾が負 ＝ スネアが伸びない）。正なら、余る"
                 "（キットの音の中に入った、ほかの音 ＝ にじみや、別の打、が、その音の当たる打の全部で鳴る、など）。その打の所で一緒に鳴る、"
                 "ほかの種類の音も、両方に入る。差は、窓の中のエネルギーを、打をまたいで足してから比べた値で、**大きい打 2〜3 個で決まることが"
                 "ある** ＝ ［打ごとの中央］（打ごとの差の中央値 ＝ ふつうの打での差）も見る: 両方が負なら、どの打でも足りない。足した差だけが"
                 "負で、打ごとの中央が 0 に近ければ、足りないのは、少しの（大きい）打。曲ごとの値と、打ごとに見て足りない打の割合は、下の表。")
    return lines


def hit_bands_table(rows: list[dict]) -> list[str]:
    """打の位置での帯域の差の、曲 × 種類の表（まとめの行の後に置く）。値のある曲が無ければ、空。"""
    hv = [(str(r["id"]), r["hit_bands_values"], r.get("hit_bands_mono_values") or {}) for r in rows if r.get("hit_bands_values")]
    if not hv:
        return []
    wins = [w for w, _, _ in HIT_WINDOWS]
    lines = ["", "## 打の位置での、帯域の差（MIDI だけで鳴らす − 元、dB。MIDI にする打の位置。正解が要らない）", "",
             "| 曲ID | 種類 | " + " | ".join(f"{w}（打点の {1000 * a:g}〜{1000 * b:g} ms）" for w, a, b in HIT_WINDOWS) + " |",
             "|---|---|" + "---|" * len(wins)]
    for sid, by_c, mono_by_c in hv:
        for c, by_w in by_c.items():
            lines.append(f"| {sid} | {c} | " + " | ".join(_hit_bands_cell(by_w.get(w)) for w in wins) + " |")
            if c in mono_by_c:
                lines.append(f"| {sid} | {c}（モノラルの分） | " + " | ".join(_mono_cell(mono_by_c[c].get(w)) for w in wins) + " |")
    lines += ["",
              "- 欄は「低／中低／中／高／超高 の差（打ごとの差の中央値。その帯域が、打ごとに見て "
              f"{HIT_BANDS_HIT_OFF_DB:g} dB を超えて足りない打の割合 %。数えた打）」。差は、窓の中のエネルギーを、打をまたいで足してから比べた値"
              "（大きい打ほど、重く数える ＝ 大きい打 2〜3 個で決まることがある）。打ごとの差の中央値は、ふつうの打での差（足した差だけが"
              "負で、こちらが 0 に近ければ、足りないのは、少しの打）。足した値は、足りない打と余る打が打ち消し合うので、打ごとの揺れ"
              "（ある打では鳴り、ある打では鳴らない音）は、足りない打の割合に出る。「—」は、元にも再現にも、ほとんど音の無い帯域"
              "（聞こえ方の重み ＝ A 特性を掛けて、窓の中の全部の帯域のエネルギーの −30 dB より下）。数えた打が 5 打に足りない窓は、空。",
              "- クラウドの標本（v6。きれいな StemGMD の 20 曲と、それを分け直した 20 曲）での目安は、`analysis/README.md` の"
              "「打の位置での、帯域の差」。"]
    if any(mono_by_c for _, _, mono_by_c in hv):
        lines.append("- 「（モノラルの分）」の行は、ステムが 2 チャンネルで、左右が違う音の曲にだけ出る: 元のステムを、モノラル（左右の平均）に"
                     "すると、同じ窓の中で、その帯域のエネルギーが、どれだけ減るか（dB。0 以下。中央の音は 0、左右で関係の無い音 ＝ 広がり・"
                     "残響は −3 dB、左右で逆の向きの音は、消える）。プラグインの「元のステム」は、ステレオのまま鳴り、「再現」は、モノラルの音が"
                     "中央で鳴る ＝ 解析が完全でも、この分だけ、再現が小さい。すぐ上の行の差に足すと、「再現 − ステレオの元」。")
    return lines


def to_markdown(rows: list[dict], title: str) -> str:
    cols = ("id", "start", "seconds", "est_source", "truth", "parts_mode", "f_kick", "f_snare", "f_hihat", "m0_1", "est_counts", "ref_counts", "pseudo_levels",
            "dropped", "second_pass", "f_midi", "confidence",
            "n_isolated", "layers", "stft_rerender", "n_isolated_parts", "layers_parts", "stft_rerender_parts", "stft_parts_gain_choke",
            "kit_features", "stft_parts_features_all", "stft_parts_features_hihat", "stft_parts_features_none", "stft_parts_ceiling",
            "stft_parts_embed", "stft_parts_embed_ceiling", "kit_midi", "kit_styles", "kit_together", "timbre", "stft_midi", "stft_midi_48", "stft_midi_km", "loss_shares_midi", "midi_offsets", "midi_short", "midi_double", "same_type", "midi_tom_at_kick", "open_hihat", "midi_open_hihat", "crash", "midi_crash", "level_off", "level_tail", "time_off", "rise_gap", "part_dist", "part_dist_true", "loss_shares", "stft_self", "stft_parts_sum", "bands_sum", "bands_self", "bands_c", "bands_midi",
            "nmfd_snr", "fx_before", "fx_after", "fx_params")
    heads = ("曲ID", "開始秒", "秒", "推定", "正解の種類", "パートの出どころ", "F kick", "F snare", "F hihat", "M0-1", "推定の打（種類別）", "正解の打（種類別）",
             "疑似正解の打の大きさ（0〜−10／−10〜−20／−20〜−30 dB の数）",
             "音が無くて除いた打（--parts nmfd）", "2 段目で足した打（--second-pass）", "F（MIDI にした打点。合わせ直しと除外の後）",
             "分離の確からしさ（種類別の中央値、0〜1）",
             "重ならない打（混合）", "層/音（混合）", "STFT（混合）", "重ならない打（パート別）", "層/音（パート別 3層×3音）", "STFT（A: 3層×3音）",
             "STFT（B: A＋音量合わせ＋チョーク）", "音の数（C: 特徴で選ぶ）", "STFT（C: チョーク全部）", "STFT（C: ハイハットだけ）", "STFT（C: チョーク無し）",
             "STFT（上限: 全部を代表・自分以外）", "STFT（D: 埋め込みで選ぶ）", "STFT（D の上限）", "音の数（MIDI 用のキット）", "奏法ごとに分けたキット（--kit-styles。打の数と、音の数・2 つ鳴る打・短く鳴る打）", "一緒に鳴る打ごとに分けたキット（--kit-together。打の数と、かっこの中は音の数）", "音色で、強さを動かした打（--match-timbre。種類ごとの 動かした打/打）", "STFT（MIDI だけで鳴らす）", "STFT（MIDI だけ、代表 48 音）",
             "STFT（MIDI だけ、k-means のキット）",
             "MIDI だけの損失の内訳（種類を自己再現に置き換えたときの下がり幅）", "位置が 5 ms 以上ずれる打の割合（MIDI だけ、種類別）",
             "短く鳴る打／打（MIDI だけ、種類別）", "2 つ鳴る打／打（MIDI だけ。スネアとハイハット）",
             "打と同じ細かい種類の音が当たる打／比べた打（MIDI だけ。正解に、細かい種類がある標本だけ）",
             "キックと同じ位置のタム／タムの打（MIDI にする打）",
             "正解のオープンのハイハットの位置に出た打（ハイハットだけ/両方/シンバルだけ/無い。採譜の打）",
             "正解のオープンのハイハットの位置に出た打（同じ順。MIDI にする打）",
             "正解のクラッシュ系の位置に出た打（シンバル/ハイハットだけ/どちらも無い。採譜の打）", "正解のクラッシュ系の位置に出た打（同じ順。MIDI にする打）",
             "強さの外れた打（3 dB 超／6 dB 超／比べた打。本当のパートの録音がある標本だけ）",
             "次の打の頭で、大きさが決まる打／比べた打（MIDI にする打。種類別。正解が要らない）",
             "時刻の外れた打（5 ms 超／10 ms 超／比べた打（その種類の、ずれの中央値 ms）。MIDI にする打。正解の打がある標本だけ）",
             "立ち上がりの位置の、2 つの決め方の差（first-rise − valley、ms。種類ごと。正解が要らない）",
             "種類ごとの距離（その種類だけを鳴らした音 vs そのパートの音。MIDI だけ／方式 C／自己再現）",
             "種類ごとの距離（MIDI だけ。本当のパートの録音が相手。ある標本だけ）",
             "C の損失の内訳（種類を自己再現に置き換えたときの下がり幅）", "STFT（自己再現）", "パートの和 vs 元",
             "帯域の差 dB: パートの和 − 元（残差に落ちた分）", "帯域の差 dB: 自己再現 − 元（音量をそろえた後）", "帯域の差 dB: 方式 C − 元（音量をそろえた後）",
             "帯域の差 dB: MIDI だけで鳴らす − 元（音量をそろえた後）",
             "NMFD の SNR（パート別ステム比、dB）", "FX 当てはめ前（合成キット vs 元）", "FX 当てはめ後", "当てはめたパラメータ")
    lines = [f"# {title}", "", "| " + " | ".join(heads) + " |", "|" + "---|" * len(heads)]
    def f(v):
        return "" if v is None else (f"{v:.3f}" if isinstance(v, float) else str(v))
    for r in rows:
        lines.append("| " + " | ".join(f(r.get(k)) for k in cols) + " |")
    # 正解の曲は、時刻を直した曲（「正解（時刻を +13 ms 直した）」）も数える（2026-12-23 まで、直した曲を数えていなかった）
    true_rows = [r for r in rows if r.get("truth", "").startswith("正解") and "m0_1" in r]
    pseudo_rows = [r for r in rows if r.get("truth", "").startswith("疑似") and "m0_1" in r]
    m0_true = [r["m0_1"] for r in true_rows]
    m0_pseudo = [r["m0_1"] for r in pseudo_rows]
    lines += ["", f"- 正解付きの曲: {len(m0_true)} / {len(rows)}、疑似正解（パート別ステムの打点）付きの曲: {len(m0_pseudo)} / {len(rows)}"]
    pooled_note = ("当たり／余分／取りこぼし。かっこは、適合率／再現率。採譜を変えた回どうしを比べるときは、距離だけでなく、"
                   "スネアとキックの「当たり」が減っていないかも見る（距離は、余分な打が減った分を大きく数え、抜けた打を小さく数えることがある）")
    midi_note = ("プラグインで鳴る打 ＝ 採譜の打から、時刻を合わせ直し、音の無い打を除き、`--second-pass` を付けた回は、足した後。"
                 "上の行は、採譜の打そのまま")
    n_second = [r["second_pass_n"] for r in rows if "second_pass_n" in r]
    if n_second:
        n_other = sum(r.get("second_pass_with_other", 0) for r in rows)
        lines.append(f"- **採譜の 2 段目（試し。`--second-pass`）で足した打: {sum(n_second)}**（{len(n_second)} 曲。そのうち、ほかの種類の採譜の打と同時 ＝ "
                     f"30 ms 以内のものが {n_other}、どの打からも離れたものが {sum(n_second) - n_other}）。採譜の出力を低いしきい値"
                     f"（{SECOND_PASS_THRESHOLD:g}）で拾い直した候補のうち、その種類のパートの音に立ち上がりがあるものを足す（`drumeval/second_pass.py`）。"
                     "評価の道具だけの試しで、プラグインには無い。上の表の「F kick」〜「M0-1」と「推定の打」は、足す前の採譜の打。"
                     "足した後は、「F（MIDI にした打点）」と、下の「MIDI にする打」の行")
    lines += [line for line in (kit_styles_line(rows), kit_together_line(rows), timbre_line(rows), same_type_line(rows)) if line]
    if m0_true:
        lines.append(f"- M0-1（kick/snare/hihat の F の平均）の平均: {np.mean(m0_true):.3f}（目安 0.85）")
        if text := pooled_counts_text(true_rows):
            lines.append(f"- 正解に対する、打をまとめた数（{len(true_rows)} 曲。{pooled_note}）: {text}")
        if text := pooled_counts_text(true_rows, "midi_match_counts"):
            lines.append(f"- 正解に対する、**MIDI にする打**の、打をまとめた数（{midi_note}）: {text}")
        if line := open_hihat_line(true_rows):
            lines.append(line)
        if line := crash_line(true_rows):
            lines.append(line)
    if m0_pseudo:
        lines.append(f"- 疑似正解に対する M0-1 の平均: {np.mean(m0_pseudo):.3f}（分離ツールのパート分けの誤りを含むので目安。M0 の判定には使わない）")
        if text := pooled_counts_text(pseudo_rows):
            lines.append(f"- 疑似正解に対する、打をまとめた数（{len(pseudo_rows)} 曲。パート別ステムのある種類だけ。{pooled_note}）: {text}")
        if text := pooled_counts_text(pseudo_rows, "midi_match_counts"):
            lines.append(f"- 疑似正解に対する、**MIDI にする打**の、打をまとめた数（{midi_note}）: {text}")
        lines.append("- 疑似正解は、パート別ステムの包絡（その種類の帯域）が直前 60 ms の平均を 6 dB 以上超えた立ち上がり。大きい打（上位 5%）より 30 dB 以上小さいものは捨てる"
                     "（余韻の揺れ、他の種類の漏れ）。**2026-11-15 に作り直した**: それまではキックを約 3 倍に数え過ぎていたので、これより前の表の「正解の打」と F 値とは比べられない。"
                     "「疑似正解の打の大きさ」の右側（−20〜−30 dB）が多い種類は、漏れを打として数えている恐れがある。")
    d = [r["stft_rerender"] for r in rows if "stft_rerender" in r]
    if d:
        lines.append(f"- 再現との STFT 距離の平均（混ざったドラムから切り出し）: {np.mean(d):.3f}（M0-2 の聞き比べの参考。小さいほど近い）")
    dp = [r["stft_rerender_parts"] for r in rows if "stft_rerender_parts" in r]
    if dp:
        lines.append(f"- 再現との STFT 距離の平均（パート別ステムから切り出し、{len(dp)} 曲）: A（3層×3音）{np.mean(dp):.3f}、"
                     f"B（A＋音量合わせ＋チョーク）{np.mean([r['stft_parts_gain_choke'] for r in rows if 'stft_parts_gain_choke' in r]):.3f}、"
                     f"C（特徴で選ぶ代表音＋音量合わせ＋チョーク）{np.mean([r['stft_parts_features_all'] for r in rows if 'stft_parts_features_all' in r]):.3f}、"
                     f"C でチョークをハイハットだけ {np.mean([r['stft_parts_features_hihat'] for r in rows if 'stft_parts_features_hihat' in r]):.3f}、"
                     f"C でチョーク無し {np.mean([r['stft_parts_features_none'] for r in rows if 'stft_parts_features_none' in r]):.3f}、"
                     f"上限（全部を代表にして自分以外から選ぶ）{np.mean([r['stft_parts_ceiling'] for r in rows if 'stft_parts_ceiling' in r]):.3f}、"
                     f"D（埋め込みで選ぶ）{np.mean([r['stft_parts_embed'] for r in rows if 'stft_parts_embed' in r]):.3f}、"
                     f"D の上限 {np.mean([r['stft_parts_embed_ceiling'] for r in rows if 'stft_parts_embed_ceiling' in r]):.3f}")
        dm = [r["stft_midi"] for r in rows if "stft_midi" in r]
        if dm:
            d48 = [r["stft_midi_48"] for r in rows if "stft_midi_48" in r]
            lines.append(f"- 代表音を 48 音にして MIDI だけで鳴らしたときの距離の平均: {np.mean(d48):.3f}（WAV は rerender_midi_k48.wav）。")
            dkm = [r["stft_midi_km"] for r in rows if "stft_midi_km" in r]
            if dkm:
                lines.append(f"- 2026-11-17 までのキット（方式 C と同じ、特徴の k-means の代表）を MIDI だけで鳴らしたときの距離の平均: {np.mean(dkm):.3f}"
                             "（WAV は rerender_midi_km.wav）。MIDI 用のキットは各音量帯の「普通の音」を選ぶので、距離は近くなるが、開いたハイハットなどの"
                             "明るい打の分が抜けて超高域が少し下がる。聞き比べて決める。")
            lines.append(f"- **MIDI だけで鳴らしたときの距離の平均: {np.mean(dm):.3f}**（{len(dm)} 曲）。MIDI 用のキット（音量の順に区分し、各区分から普通の音を選んだもの）を、打の時刻・種類・強さだけで鳴らす（プラグインと同じ鳴らし方: "
                         "強さ 1〜127 をその種類の打の音量の範囲に対応させ、音量の最も近い代表音を選んで音量を合わせる）。方式 C は打ごとに元の音の特徴で音を選ぶので、"
                         "MIDI には無い情報を使っている。DAW で実際に鳴るのはこちら。WAV は rerender_midi.wav、MIDI は hits_model.mid。"
                         "「位置が 5 ms 以上ずれる打の割合」は、MIDI の時刻に置いた代表音を、その打の元の音に相互相関で合わせ直したときに 5 ms より大きく動く打の割合"
                         "（目安。正解の時刻で確かめると、本当にずれた打の 4〜8 割を拾い、ずれていない打も数 % 数える）。")
        shv = [r["midi_short_values"] for r in rows if r.get("midi_short_values")]
        if shv:
            txt = []
            for c in ("kick", "snare", "hihat", "tom", "cymbal"):
                n, m = sum(v[c][0] for v in shv if c in v), sum(v[c][1] for v in shv if c in v)
                if m:
                    txt.append(f"{c} {n}／{m}（{100.0 * n / m:.1f}%）")
            lines.append("- MIDI だけで鳴らしたときの「短く鳴る打」（全部の曲の合計。短く鳴る打／打）: " + "、".join(txt) + "。余韻の途中で切れたキットの音"
                         "（次の同じ種類の打が近かった音）が当たり、次の同じ種類の打までの間隔が、その音より 20 ms 以上長い打 ＝ 元では余韻が続く所で、"
                         "音が先に終わる。キットと打点だけで数える（正解が要らない）。")
        dbv = [r["midi_double_values"] for r in rows if r.get("midi_double_values")]
        if dbv:
            txt = []
            for c in ("snare", "hihat"):
                n, m = sum(v[c][0] for v in dbv if c in v), sum(v[c][1] for v in dbv if c in v)
                if m:
                    txt.append(f"{c} {n}／{m}（{100.0 * n / m:.1f}%）")
            if txt:
                lines.append("- MIDI だけで鳴らしたときの「2 つ鳴る打」（全部の曲の合計。2 つ鳴る打／打。スネアとハイハットだけ）: " + "、".join(txt) + "。中に、"
                             "2 つ目の音の立ち上がり（9 dB 以上。音の最大値の −20 dB 以上の大きさ）があるキットの音が当たり、次の同じ種類の打で止まる前に、"
                             "それが鳴る打 ＝ 1 回叩いた所で、2 つ鳴る。キットの音と打点だけで数える（正解が要らない）。2 つ目の音は、採譜が取りこぼした"
                             "同じ種類の打のほか、ほかの種類の打の漏れのこともある。採譜の 2 段目（`--second-pass`）は、同じ立ち上がりの見つけ方で打を足すので、"
                             "この数は、作りの上で減る（2 段目が良いことの証拠には、ならない）。")
        line = tom_at_kick_line(rows)
        if line:
            lines.append(line)
        line = level_tail_line(rows)
        if line:
            lines.append(line)
        lov = [r["level_off_values"] for r in rows if r.get("level_off_values")]
        if lov:
            txt = []
            for c in ("kick", "snare", "hihat", "tom", "cymbal"):
                n3, n6, m = (sum(v[c][k] for v in lov if c in v) for k in range(3))
                if m:
                    txt.append(f"{c} {n3}／{n6}／{m}（{100.0 * n3 / m:.1f}%／{100.0 * n6 / m:.1f}%）")
            if txt:
                lines.append(f"- 強さの外れた打（全部の曲の合計。{LEVEL_OFF_DB[0]:g} dB 超／{LEVEL_OFF_DB[1]:g} dB 超／比べた打）: " + "、".join(txt) + "。"
                             "打の大きさ（パート分けした音の、その打の区間の最大値 ＝ MIDI の強さの元）を、本当のパート別の録音での、同じ打の大きさと比べた差"
                             "（曲と種類ごとに、差の中央値を引く）。比べるのは、正解の打と 30 ms 以内で対応の付いた打だけ（余分な打、取りこぼした打は、"
                             "入らない）。正解の打と、本当のパートの録音がある標本だけに出る。MIDI だけで鳴らした音の距離は、強さの正しさを測れない"
                             "（打の大きさを本当の値に近づけても、距離は悪くなる側に動く）ので、強さの決め方を変えるときは、この数を見る。")
        line = time_off_line(rows)
        if line:
            lines.append(line)
        line = rise_gap_line(rows)
        if line:
            lines.append(line)
        lines += hit_bands_lines(rows)
        pdv = [r["part_dist_values"] for r in rows if r.get("part_dist_values")]
        if pdv:
            txt = []
            for c in ("kick", "snare", "hihat", "tom", "cymbal"):
                v = np.array([p[c] for p in pdv if c in p])
                if v.size:
                    txt.append(f"{c} {v[:, 0].mean():.3f}／{v[:, 1].mean():.3f}／{v[:, 2].mean():.3f}（{v.shape[0]} 曲）")
            lines.append("- 種類ごとの距離の平均（MIDI だけ／方式 C／自己再現）: " + "、".join(txt) + "。その種類だけを鳴らした音と、そのパートの音（キットを切り出した元。"
                         "自前のパート分けならその出力）との距離。混ざった音の距離では埋もれる、キックやスネアだけの違いを見る。MIDI だけが方式 C より大きい種類は、"
                         "MIDI に無い情報（打ごとの音色と、位置の合わせ直し）に頼っていた分。")
        ptv = [r["part_dist_true_values"] for r in rows if r.get("part_dist_true_values")]
        if ptv:
            txt = []
            for c in ("kick", "snare", "hihat", "tom", "cymbal"):
                v = [p[c] for p in ptv if c in p]
                if v:
                    txt.append(f"{c} {np.mean(v):.3f}（{len(v)} 曲）")
            lines.append("- 種類ごとの距離の平均（MIDI だけ。本当のパートの録音が相手）: " + "、".join(txt) + "。その種類だけを MIDI で鳴らした音と、"
                         "本当のパート別の録音（分け直したステムでは、分ける前の音）との距離。上の行の距離は、相手が、その回のパートの音なので、"
                         "パート分けや採譜を変えると、相手も変わる。**パート分けや採譜の違う 2 つの回を、種類ごとに比べるときは、こちらを見る**"
                         "（相手が変わらない）。正解の打と、本当のパートの録音がある標本だけに出る。その種類のパートが、どちらかに無い曲"
                         "（採譜が出さなかった種類、正解に無い種類）は、入らない ＝ 曲の数が違う 2 つの回は、同じ曲だけで比べる。")
        lines.append("- 方式 C は、特徴（音量・減衰・明るさ・帯域のエネルギー）で代表を選び、選んだ音の立ち上がりを元に相互相関で合わせて置く。"
                     "方式 D は、先頭 0.25 秒の対数メル（埋め込み）で代表を選ぶ。WAV は rerender_parts.wav（C）と rerender_parts_embed.wav（D）。")
    fx = [(r["fx_before"], r["fx_after"]) for r in rows if "fx_after" in r]
    if fx:
        lines.append(f"- M0-3（実ステム）: 合成の汎用キットで鳴らした乾いた音に、固定チェーン（ゲイン・3 バンド EQ・リバーブ）を元のステムへ当てはめた距離の平均 "
                     f"{np.mean([b for b, _ in fx]):.3f} → {np.mean([a for _, a in fx]):.3f}（{len(fx)} 曲）。WAV は synthkit_dry.wav と synthkit_fx.wav。")
    saved = [r["kit_saved"] for r in rows if r.get("kit_saved")]
    if saved:
        lines.append("- MIDI 用のキット（製品のキット）を保存した（プラグインの「kit.json を読む」で開ける）: " + "、".join(saved))
    modes = sorted({r["parts_mode"] for r in rows if r.get("parts_mode")})
    if any(m.startswith("nmfd") for m in modes):
        lines.append("- パート別の切り出しは NMFD（自前のパート分け）で行った。--parts nmfd は推定の打点、nmfd-oracle は正解（か疑似正解）の打点が初期値。"
                     "「NMFD の SNR」は、曲フォルダのパート別ステム（分離ツールの出力か、本当のパート）を基準にした SN 比（dB）。WAV は nmfd_<種類>.wav。")
    for key, label in (("bands_midi_db", "MIDI だけで鳴らす − 元"), ("bands_midi_km_db", "MIDI だけ・k-means のキット − 元"), ("bands_c_db", "方式 C − 元"), ("bands_self_db", "自己再現 − 元"), ("bands_sum_db", "パートの和 − 元")):
        bd = [r[key] for r in rows if key in r]
        if bd:
            lines.append(f"- 帯域の差の平均（{label}、{len(bd)} 曲、dB）: " + _fmt_bands({k: float(np.mean([b[k] for b in bd])) for k in bd[0]}))
    if any("bands_c_db" in r for r in rows):
        lines.append("- 帯域は 低 200 Hz 未満、中低 200 Hz〜1 kHz、中 1〜4 kHz、高 4〜10 kHz、超高 10 kHz 以上。再現（自己再現、方式 C）は音量をそろえた後の差で、"
                     "高・超高が負なら「こもる」、中低・中が負なら「痩せる」。パートの和は絶対的な差で、負の分はどのパートにも入らなかった音（NMFD の残差）。")
    lines.append("- 「開始秒」は評価に使った区間の始まり（ドラムが鳴り始める位置を自動で検出。曲フォルダの start.txt か --start で上書き）。"
                 "hits_pseudo.csv／.mid と各 WAV の時刻はこの位置からの相対。")
    lines.append("- 「種類別」の打数は ki=kick、sn=snare、hi=hihat、to=tom、cy=cymbal。")
    worst = [(r["id"], r["worst_windows"]) for r in rows if r.get("worst_windows")]
    if worst:
        lines += ["", "## 曲ごとの悪い区間（方式 C の距離が大きい 2 秒窓、上位 5。自己再現も悪ければ打点側、自己再現が良ければ代表音の不足）", ""]
        for sid, w in worst:
            lines.append(f"- {sid}: {w}")
        lines.append("- 「未説明」は、その窓で打点から再現できなかった音の割合（残差のエネルギー ÷ 元のエネルギー、dB）。0 dB に近いほど、打点に無い音（パーカッション、残響の尾など）が多い。")
        lines.append("- `--render` を付けると各曲のフォルダに `timeline.csv`（1 秒ごとの距離・未説明・打数）も書く。")
    lines.append("- STFT 距離は、比べる音の RMS を元に合わせてから測る（全体の音量差は見ない）。")
    ds = [r["stft_self"] for r in rows if "stft_self" in r]
    if ds:
        lines.append(f"- 自己再現（各打をその打自身の区間で鳴らし直す）の距離の平均: {np.mean(ds):.3f}。パート別の再現との差が、層とラウンドロビンで失う分。自己再現そのものの距離は、疑似正解の誤りと区間の切り方の分。")
    lines.append("- 「パートの和 vs 元」は、パート別ステムを足し合わせた音と元のドラムの STFT 距離。分離ツールの出力がどれだけ元を保っているかの目安で、再現の距離の下限に近い。")
    lines.append("- 疑似正解は各曲のフォルダに hits_pseudo.csv と hits_pseudo.mid（GM ドラムマップ、120 BPM の絶対時刻）で書く。DAW で元の音と並べて確かめられる。")
    lines += hit_bands_table(rows)
    return "\n".join(lines) + "\n"


SUMMARY_KEYS = ("m0_1", "stft_midi", "stft_midi_48", "stft_midi_km", "stft_parts_features", "stft_self", "stft_parts_sum")


def summary(rows: list[dict]) -> dict:
    """回帰テスト用の要約（`--json`）: 曲をまたいだ平均と、曲ごとの値。

    - `stft_*`、`m0_1`: 表と同じ値。
    - `part_dist_midi_<種類>`／`part_dist_c_<種類>`／`part_dist_self_<種類>`: 種類ごとの距離（MIDI だけ／方式 C／自己再現）。
    - `part_dist_true_<種類>`: 種類ごとの距離（MIDI だけ。相手は、本当のパートの録音。正解の打と、本当のパートの録音がある標本だけ）。
      パート分けや採譜の違う 2 つの回を、種類ごとに比べるときは、こちら（上の 3 つは、相手が、その回のパートの音）。
    - `midi_offsets_<種類>`: 位置が 5 ms 以上ずれる打の割合。
    - `midi_short_<種類>`: 短く鳴る打の割合（`extract.short_ringing_hits`）。曲をまたいで足した数は `pooled_short`（`short`・`hits`）。
    - `midi_double_<種類>`: 2 つ鳴る打の割合（`extract.double_sounding_hits`。スネアとハイハット）。足した数は `pooled_double`（`double`・`hits`）。
    - `level_off3_<種類>`／`level_off6_<種類>`: 強さの外れた打（本当のパートの録音での大きさから、3 dB／6 dB を超えて外れる打）の割合
      （`metrics.hit_level_errors`。正解の打と、本当のパートの録音がある標本だけ）。足した数は `pooled_level_off`（`off3`・`off6`・`hits`）。
    - `time_off5_<種類>`／`time_off10_<種類>`: 時刻の外れた打（MIDI にする打の時刻が、正解から 5 ms／10 ms を超えて外れる打）の割合と、
      `time_shift_ms_<種類>`（その種類の、一定のずれ ＝ 差の中央値、ms。正なら、遅い）（`metrics.hit_time_errors`。正解の打がある標本だけ）。
      足した数は `pooled_time_off`（`off5`・`off10`・`hits`、比べた曲 `songs`、一定のずれが 3 ms を超える曲 `shifted_songs`、
      一定のずれの、曲をまたいだ中央値 `median_shift_ms`）。`means` の `time_shift_ms_<種類>` は、符号つきの平均（早い曲と遅い曲が
      打ち消し合う ＝ 曲の数は `pooled_time_off` で見る）。
    - `rise_gap_ms_<種類>`: 立ち上がりの位置の、2 つの決め方の差（first-rise − valley、ms。`refine_onsets` の `stats["rise_gap_ms"]`。
      正解が要らない）。曲をまたいだ数は `pooled_rise_gap`（ひな形のある曲 `songs`、差が 3 ms を超える曲 `over3`、差の中央値 `median_ms`）。
    - `hit_bands`: 打の位置での、帯域の差（MIDI だけで鳴らす − 元。`metrics.hit_band_balance_db`。MIDI にする打の位置。正解が要らない。
      `--parts nmfd` のときだけ）。`songs`（曲 → 種類 → 窓 `head`・`body`・`tail` → `n`（数えた打）、`db`（帯域 `low`・`lowmid`・`mid`・
      `high`・`air` → 差 ＝ 窓のエネルギーを、打をまたいで足してから比べた値）、`med`（帯域 → 打ごとの差の中央値）、`low`（帯域 →
      打ごとに見て、6 dB を超えて足りない打の割合））、`median`（種類 → 窓 → 帯域 → 差の、曲をまたいだ中央値）、`below`・`above`
      （差が −3 dB より下・+3 dB より上の曲の数）、`hit_median`・`hit_below`・`hit_above`（同じ 3 つを、打ごとの差の中央値で）、
      `counts`（値のある曲の数）。ステムが 2 チャンネルで、左右が違う音の曲があれば、「再現がモノラルである分」
      （`metrics.hit_band_mono_loss_db`）の `mono_songs`・`mono_median` も。これは `means` には入れない（数が多い）。
    - `level_tail_<種類>`: 次の打の頭で、大きさが決まる打の割合（`extract.level_tail_hits`。正解が要らない）。足した数は `pooled_level_tail`
      （`tail`・`hits`）。
    - `midi_tom_at_kick`: タムの打のうち、キックと同じ位置の打の割合（`metrics.hits_at_same_position`。タムの打のある曲だけ）。足した数は
      `pooled_tom_at_kick`（`at_kick`・`hits`）。
    - `open_hihat_cymbal`／`midi_open_hihat_cymbal`: 正解のオープンのハイハットのうち、その位置に、シンバルが出た打の割合（採譜の打／MIDI に
      する打。`metrics.open_hihat_outcomes`。細かい種類のある正解で、オープンのハイハットのある曲だけ）。足した数は `pooled_open_hihat`／
      `pooled_midi_open_hihat`（`hits`・`hihat`・`both`・`cymbal`・`none`）。そのうち、続けて叩かれる打（1 つ前のハイハットの打もオープンで、
      1 秒以内）は `pooled_open_hihat_run`／`pooled_midi_open_hihat_run`、曲ごとには `open_hihat_run_hihat`（その打のうち、ハイハットだけが
      出た割合。採譜の打）。
    - `crash_cymbal`／`midi_crash_cymbal`: 正解のクラッシュ系の打のうち、その位置に、シンバルが出た打の割合（採譜の打／MIDI にする打。
      `metrics.crash_outcomes`。細かい種類のある正解で、クラッシュ系の打のある曲だけ）。足した数は `pooled_crash`／`pooled_midi_crash`
      （`hits`・`cymbal`・`hihat`・`none`）。
    - `pooled_kit_styles`: `--kit-styles` の回の、種類 → 奏法ごとの打の数（`open`・`half`・`closed`）と、曲の数（`songs`）、キットを分けた曲の数
      （`split_songs`）、奏法ごとの、短く鳴る打（`short_open` など）と 2 つ鳴る打（`double_open` など）。付けない回は、空。
    - `pooled_kit_together`: `--kit-together` の回の、種類 → 一緒に鳴る打の組ごとの打の数（`hits`）、音の数の曲の平均（`samples`）、曲の数（`songs`）
    - `same_type_<種類>`: 打と同じ細かい種類の、キットの音が当たる打の割合（`metrics.same_type_hits`。細かい種類のある正解で、その種類の打が 2 つ以上の
      組に分かれる曲だけ）。足した数は `pooled_same_type`（種類 → 組 → `[同じ組の音が当たった打, 比べた打]`）。
    - `pooled_timbre`: `--match-timbre` の回の、種類 → 強さを動かした打の数（`moved`）、打の数（`hits`）、動いた幅の合計（`sum_db`）。付けない回は、空。
    - `pooled_hits`: 採譜の打を、曲をまたいで足した数（種類ごとの、正解の打 `ref`・推定の打 `est`・対応の付いた打 `hit`）。
    - `pooled_midi_hits`: 同じ数を、MIDI にする打（合わせ直し、音の無い打の除外、採譜の 2 段目の後）で。`--parts nmfd` のときだけ。
    平均は、その値のある曲だけで取る（`counts` に曲の数）。
    """
    per_song: dict[str, dict[str, float]] = {}
    pooled_short: dict[str, list[int]] = {}
    pooled_double: dict[str, list[int]] = {}
    pooled_level: dict[str, list[int]] = {}
    pooled_tom_at_kick = [0, 0]
    for r in rows:
        v: dict[str, float] = {k: float(r[k]) for k in SUMMARY_KEYS if isinstance(r.get(k), (int, float))}
        for c, (d_midi, d_c, d_self) in (r.get("part_dist_values") or {}).items():
            v[f"part_dist_midi_{c}"], v[f"part_dist_c_{c}"], v[f"part_dist_self_{c}"] = float(d_midi), float(d_c), float(d_self)
        for c, d_true in (r.get("part_dist_true_values") or {}).items():
            v[f"part_dist_true_{c}"] = float(d_true)
        for c, frac in (r.get("midi_offsets_values") or {}).items():
            v[f"midi_offsets_{c}"] = float(frac)
        for c, (n_short, n_hits) in (r.get("midi_short_values") or {}).items():
            v[f"midi_short_{c}"] = n_short / n_hits
            pooled_short.setdefault(c, [0, 0])
            pooled_short[c][0] += n_short
            pooled_short[c][1] += n_hits
        for c, (n_double, n_hits) in (r.get("midi_double_values") or {}).items():
            v[f"midi_double_{c}"] = n_double / n_hits
            pooled_double.setdefault(c, [0, 0])
            pooled_double[c][0] += n_double
            pooled_double[c][1] += n_hits
        for c, (n_off3, n_off6, n_hits) in (r.get("level_off_values") or {}).items():
            v[f"level_off3_{c}"], v[f"level_off6_{c}"] = n_off3 / n_hits, n_off6 / n_hits
            pooled_level.setdefault(c, [0, 0, 0])
            for k, n in enumerate((n_off3, n_off6, n_hits)):
                pooled_level[c][k] += n
        for c, (n_tail, n_hits) in (r.get("level_tail_values") or {}).items():
            v[f"level_tail_{c}"] = n_tail / n_hits
        for c, (n_off5, n_off10, n_hits, shift_ms) in (r.get("time_off_values") or {}).items():
            v[f"time_off5_{c}"], v[f"time_off10_{c}"], v[f"time_shift_ms_{c}"] = n_off5 / n_hits, n_off10 / n_hits, float(shift_ms)
        for c, gap_ms in (r.get("rise_gap_values") or {}).items():
            v[f"rise_gap_ms_{c}"] = float(gap_ms)
        if r.get("midi_tom_at_kick_values"):
            n_at_kick, n_tom = r["midi_tom_at_kick_values"]
            v["midi_tom_at_kick"] = n_at_kick / n_tom
            pooled_tom_at_kick[0] += n_at_kick
            pooled_tom_at_kick[1] += n_tom
        for c, groups in (r.get("same_type_values") or {}).items():
            v[f"same_type_{c}"] = sum(n for n, _ in groups.values()) / sum(m for _, m in groups.values())
        for key in ("open_hihat", "midi_open_hihat"):
            oh = r.get(f"{key}_values")
            if oh:
                v[f"{key}_cymbal"] = (oh["both"] + oh["cymbal"]) / oh["hits"]
        run = r.get("open_hihat_run_values")
        if run:
            v["open_hihat_run_hihat"] = run["hihat"] / run["hits"]
        for key in ("crash", "midi_crash"):
            if cr := r.get(f"{key}_values"):
                v[f"{key}_cymbal"] = cr["cymbal"] / cr["hits"]
        per_song[str(r["id"])] = v
    keys = sorted({k for v in per_song.values() for k in v})
    return {"n_songs": len(rows), "songs": [str(r["id"]) for r in rows],
            "means": {k: float(np.mean([v[k] for v in per_song.values() if k in v])) for k in keys},
            "counts": {k: sum(1 for v in per_song.values() if k in v) for k in keys},
            "pooled_hits": {c: {"ref": v[0], "est": v[1], "hit": v[2]} for c, v in pooled_counts(rows).items()},
            "pooled_midi_hits": {c: {"ref": v[0], "est": v[1], "hit": v[2]} for c, v in pooled_counts(rows, "midi_match_counts").items()},
            "pooled_short": {c: {"short": v[0], "hits": v[1]} for c, v in pooled_short.items()},
            "pooled_double": {c: {"double": v[0], "hits": v[1]} for c, v in pooled_double.items()},
            "pooled_level_off": {c: {"off3": v[0], "off6": v[1], "hits": v[2]} for c, v in pooled_level.items()},
            "pooled_level_tail": pooled_level_tail(rows),
            "pooled_time_off": pooled_time_off(rows),
            "pooled_rise_gap": pooled_rise_gap(rows),
            "hit_bands": pooled_hit_bands(rows),
            "pooled_tom_at_kick": {"at_kick": pooled_tom_at_kick[0], "hits": pooled_tom_at_kick[1]},
            "pooled_kit_styles": pooled_kit_styles(rows),
            "pooled_kit_together": pooled_kit_together(rows),
            "pooled_timbre": pooled_timbre(rows),
            "pooled_same_type": pooled_same_type(rows),
            "pooled_open_hihat": pooled_open_hihat(rows),
            "pooled_midi_open_hihat": pooled_open_hihat(rows, "midi_open_hihat_values"),
            "pooled_open_hihat_run": pooled_open_hihat(rows, "open_hihat_run_values"),
            "pooled_midi_open_hihat_run": pooled_open_hihat(rows, "midi_open_hihat_run_values"),
            "pooled_crash": pooled_crash(rows),
            "pooled_midi_crash": pooled_crash(rows, "midi_crash_values"),
            "per_song": per_song}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems_dir")
    ap.add_argument("--out", default=None, help="Markdown の出力先。省略時は標準出力")
    ap.add_argument("--json", default=None, metavar="PATH", help="曲をまたいだ平均と曲ごとの値を JSON でも書く（回帰テスト check_regression.py が読む）")
    ap.add_argument("--est-dir", default=None, help="採譜の推定 CSV（<曲ID>.csv）の置き場")
    ap.add_argument("--max-seconds", type=float, default=60.0, help="評価に使う長さ（秒。0 で全部）")
    ap.add_argument("--start", type=float, default=None, help="評価の開始位置（秒）。省略時はドラムが鳴り始める位置を自動で検出。曲ごとに変えるなら曲フォルダに start.txt")
    ap.add_argument("--model", default=None,
                    help="ONNX の採譜モデル（指定すると基準値の代わりに使う。onnxruntime が要る）。`{id}` を含めると曲 ID に置き換える"
                         "（leave-one-out の微調整モデルを曲ごとに使う。例: \"analysis\\models\\crnn_ft_v5_{id}.onnx\"。無い曲は飛ばす）")
    ap.add_argument("--render", action="store_true", help="聞き比べ用の WAV（original_cut / rerender_midi / rerender_midi_km / rerender_midi_k48 / rerender_parts / rerender_parts_3x3 / rerender_mix / rerender_self / kit_parts_audition）を各曲のフォルダに書く")
    ap.add_argument("--threshold", type=float, default=None, help="--model の打点のしきい値（全部の種類に同じ値。既定はモデルの json の値）")
    ap.add_argument("--thresholds", default=None, metavar="種類=値,...",
                    help="--model の打点のしきい値を、種類ごとに替える（例: hihat=0.7 か hihat=0.7,snare=0.75。書かない種類は、モデルの json の値）")
    ap.add_argument("--input-level", default=None, metavar="物差し:dBFS",
                    help="--model に渡す音の音量を、そろえてから採譜する（例: peak:-15 = 評価する区間の最大値を −15 dBFS に。p95:-30 = 約 10 ms ごとの RMS の"
                         "上から 5%% の値を −30 dBFS に。none = そろえない）。採譜だけに効く（切り出しと距離は、元の音量のまま）。"
                         "既定は、モデルの json の input_level の通り（無ければ、そろえない）＝ プラグインと同じ")
    ap.add_argument("--input-floor", type=float, default=None, metavar="dB",
                    help="採譜の入力の床（試し。評価の道具だけで、プラグインには無い）: 音の最大値から、この dB だけ小さい白色雑音と同じ、一定の床を足してから"
                         "採譜する（例: -50）。分離で残った、ごく小さい音を、打として拾うのを抑える。採譜だけに効く。--model と一緒に使う")
    ap.add_argument("--second-pass", default=None, metavar="種類,...",
                    help="採譜の 2 段目（試し。評価の道具だけで、プラグインには無い）: 採譜が取りこぼした打を、パート分けの後で、そのパートの音で"
                         "確かめて足す。足す種類をコンマで並べる（例: hihat）。--model と --parts nmfd と一緒に使う")
    ap.add_argument("--kit-styles", default=None, metavar="種類,...",
                    help="キットを、奏法ごとに分ける試し（評価の道具だけで、プラグインには無い）: その種類の打を、パートの音で奏法に分けて、キットの音も、"
                         "打も、その組の中で当てる。いま書けるのは hihat（鳴りの長さで、開・半・閉）。--parts nmfd か nmfd-oracle と一緒に使う")
    ap.add_argument("--kit-together", action="store_true",
                    help="キットを、一緒に鳴る打ごとに分ける試し（評価の道具だけで、プラグインには無い）: 同じ位置で、ほかのどの種類が鳴っているか"
                         "（ひとり、スネアと、キックと、など）で、全部の種類のキットの音を組に分けて、打も、その組の中で当てる。--parts nmfd か "
                         "nmfd-oracle と一緒に使う。--kit-styles・--match-timbre とは、一緒に使えない")
    ap.add_argument("--onset-rule", default="valley", metavar="決め方",
                    help="打点の合わせ直しの最後の、立ち上がりの位置の決め方（試し。評価の道具だけで、プラグインには無い）: valley = いまの決め方"
                         "（既定。プラグインと同じ）、first-rise = 最初の、はっきりした上がりの位置（種類ごとの割合は `extract.FIRST_RISE_SHARE`。"
                         "first-rise:0.2 の形で、全部の種類に同じ割合）。前後は、まとめの「時刻の外れた打」で比べる")
    ap.add_argument("--level-trim", type=float, default=0.0, metavar="ms",
                    help="打の大きさ（MIDI の強さの元）を測る区間の終わりを、次の同じ種類の打点の、この ms だけ手前で切る（試し。評価の道具だけで、"
                         "プラグインには無い。既定の 0 は、いまのまま ＝ 次の打点まで）。次の打の立ち上がりが、区間の終わりに入って、弱い打が、"
                         "大きく測られるのを防ぐ。キットの音の切り出しの終わりと同じにするなら 4。--parts nmfd か nmfd-oracle と一緒に使う。"
                         "前後は、「強さの外れた打」で比べる")
    ap.add_argument("--match-timbre", type=float, default=0.0, metavar="dB",
                    help="打の強さを、この dB の幅の中で動かして、音色の合うキットの音に当てる（試し。評価の道具だけで、プラグインには無い。既定の 0 は、"
                         "いまのまま ＝ 強さだけで音を選ぶ）。例: 2。--parts nmfd か nmfd-oracle と一緒に使う。--kit-styles とは、一緒に使えない")
    ap.add_argument("--kit-size", default="24", help="キット（MIDI 用と方式 C）で種類ごとに残す音の数（既定 24）。種類別なら kick=48,snare=24,hihat=24,cymbal=24")
    ap.add_argument("--choke", choices=sorted(CHOKE_POLICIES), default="all", help="rerender_parts.wav に使うチョークの方針（表には 3 通りとも出る）")
    ap.add_argument("--only", default=None, help="曲 ID をコンマ区切りで指定すると、その曲だけ評価する（例: a01,a07）")
    ap.add_argument("--parts", choices=("sl", "nmfd", "nmfd-oracle"), default="sl",
                    help="パート別の切り出しに使うパート: sl = 分離ツールのパート別ステムと疑似正解、nmfd = 推定の打点を初期値にした NMFD（製品の経路）、"
                         "nmfd-oracle = 疑似正解の打点を初期値にした NMFD（分離の質だけを見る上限）")
    ap.add_argument("--nmfd-no-residual", action="store_true", help="NMFD で残差の成分を使わない（パートの和を元に等しくする）")
    ap.add_argument("--tag", default="",
                    help="--render などで書き出すファイルの名前の末尾に付ける印（英数字と _ -）。例: --tag v5 で rerender_parts_v5.wav。"
                         "モデルを替えた結果を上書きせずに並べて聞ける（original_cut.wav には付かない）")
    ap.add_argument("--nmfd-legacy", action="store_true",
                    help="NMFD を 2026-11-15 より前の設定で動かす（比較用。打点の後の音がパートから消え、再現がこもる）")
    ap.add_argument("--save-kit", default=None, metavar="DIR",
                    help="MIDI 用のキット（製品のキット。音の WAV と kit.json）を各曲のフォルダの DIR に保存する（プラグインで読める。例: kit）")
    ap.add_argument("--fit-fx", action="store_true", help="M0-3 を実ステムで測る: 合成キットの乾いた音に固定チェーンを当てはめ、前後の距離を出す（1 曲 2〜3 分）")
    ap.add_argument("--fit-seconds", type=float, default=20.0, help="当てはめに使う長さ（秒）")
    args = ap.parse_args(argv)
    if args.tag and not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        ap.error("--tag は英数字と _ - だけにする")
    if args.input_level:
        from drumeval.infer import parse_input_level

        if not args.model:
            ap.error("--input-level は --model と一緒に使う")
        if args.input_level != "none":
            try:
                parse_input_level(args.input_level)
            except ValueError as e:
                ap.error(str(e))
    if args.input_floor is not None:
        from drumeval.infer import check_input_floor

        if not args.model:
            ap.error("--input-floor は --model と一緒に使う")
        try:
            check_input_floor(args.input_floor)
        except ValueError as e:
            ap.error(str(e))
    threshold: float | dict[str, float] | None = args.threshold
    if args.thresholds:
        if not args.model or args.threshold is not None:
            ap.error("--thresholds は --model と一緒に使う（--threshold とは一緒に使わない）")
        try:
            threshold = parse_thresholds(args.thresholds)
        except ValueError as e:
            ap.error(str(e))

    second_pass: tuple[str, ...] = ()
    if args.second_pass is not None:
        second_pass = tuple(dict.fromkeys(c.strip() for c in args.second_pass.split(",") if c.strip()))
        if not args.model or args.parts != "nmfd" or args.est_dir:
            ap.error("--second-pass は --model と --parts nmfd と一緒に使う（--est-dir とは一緒に使わない）")
        unknown = [c for c in second_pass if c not in COARSE_CLASSES]
        if unknown or not second_pass:
            ap.error(f"--second-pass は、種類をコンマで並べる（{'、'.join(COARSE_CLASSES)}。例: hihat）: {args.second_pass}")

    try:
        parse_onset_rule(args.onset_rule)
    except ValueError as e:
        ap.error(f"--onset-rule: {e}")
    if not 0.0 <= args.level_trim <= 20.0:
        ap.error(f"--level-trim は、0〜20（ms）: {args.level_trim}")
    if args.level_trim > 0.0 and not args.parts.startswith("nmfd"):
        ap.error("--level-trim は、--parts nmfd か nmfd-oracle と一緒に使う")

    if not 0.0 <= args.match_timbre <= 6.0:
        ap.error(f"--match-timbre は、0〜6（dB）: {args.match_timbre}")
    if args.match_timbre > 0.0 and (not args.parts.startswith("nmfd") or args.kit_styles is not None):
        ap.error("--match-timbre は、--parts nmfd か nmfd-oracle と一緒に使う（--kit-styles とは、一緒に使えない）")

    if args.kit_together and (not args.parts.startswith("nmfd") or args.kit_styles is not None or args.match_timbre > 0.0):
        ap.error("--kit-together は、--parts nmfd か nmfd-oracle と一緒に使う（--kit-styles・--match-timbre とは、一緒に使えない）")
    kit_styles: tuple[str, ...] = ()
    if args.kit_styles is not None:
        kit_styles = tuple(dict.fromkeys(c.strip() for c in args.kit_styles.split(",") if c.strip()))
        if not args.parts.startswith("nmfd"):
            ap.error("--kit-styles は --parts nmfd（か nmfd-oracle）と一緒に使う")
        unknown = [c for c in kit_styles if c not in STYLE_CLASSES]
        if unknown or not kit_styles:
            ap.error(f"--kit-styles は、種類をコンマで並べる（いま書けるのは {'、'.join(STYLE_CLASSES)}）: {args.kit_styles}")

    stems_dir = Path(args.stems_dir)
    if not stems_dir.exists():
        print(f"フォルダが無い: {stems_dir.resolve()}", file=sys.stderr)
        return 1
    songs = list_songs(stems_dir)
    if args.only:
        wanted = {w.strip() for w in args.only.split(",") if w.strip()}
        songs = [s_ for s_ in songs if s_[0] in wanted]
    if not songs:
        print(f"音声ファイルが見つからない: {stems_dir.resolve()}", file=sys.stderr)
        print("  期待する形: data/stems/a01/drums.wav（フォルダ内の音声が 1 つなら名前は問わない）か、data/stems/a01.wav", file=sys.stderr)
        for p in sorted(stems_dir.iterdir()):
            print("  見つかったもの:", p.name, "(フォルダ)" if p.is_dir() else "", file=sys.stderr)
        return 1
    rows = []
    for song_id, d, f in songs:
        est = Path(args.est_dir) / f"{song_id}.csv" if args.est_dir else None
        model = resolve_model_path(args.model, song_id)
        if model and not Path(model).exists():
            print(f"{song_id}: モデルが無い（{model}）。飛ばす", file=sys.stderr)
            continue
        print(f"{song_id} ({f.name}) ...", file=sys.stderr)
        rows.append(evaluate_song(d, est, args.max_seconds, song_id=song_id, wav=f, model=model, render=args.render, threshold=threshold, kit_size=args.kit_size, choke=args.choke, start_sec=args.start,
                                  fit_fx=args.fit_fx, fit_seconds=args.fit_seconds, parts_mode=args.parts,
                                  save_kit_dir=args.save_kit, nmfd_residual=not args.nmfd_no_residual, nmfd_legacy=args.nmfd_legacy, tag=args.tag,
                                  input_level=args.input_level, second_pass=second_pass, kit_styles=kit_styles, kit_together=args.kit_together,
                                  onset_rule=args.onset_rule, level_trim_sec=args.level_trim / 1000.0,
                                  match_timbre_db=args.match_timbre, input_floor=args.input_floor))
    if args.json:
        import json

        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(summary(rows), ensure_ascii=False, indent=1), encoding="utf-8")
        print("書き出した:", args.json, file=sys.stderr)
    md = to_markdown(rows, f"評価の結果（{date.today().isoformat()}）")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(md, encoding="utf-8")
        print("書き出した:", args.out, file=sys.stderr)
    else:
        print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
