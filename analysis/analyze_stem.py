#!/usr/bin/env python3
"""ドラムのステム 1 本を解析して、キットと MIDI を作る（解析の参照実装。計画書のモジュール `Analyzer`）。

使い方::

    python analyze_stem.py ドラム.wav 出力フォルダ --model models/crnn_egmd_v6.onnx [--start 秒] [--seconds 秒] [--kit-size 24] [--preview]

出力フォルダにできるもの:
    kit.json と <種類>/layer1_rrN.wav   キット。プラグインの「kit.json を読む」で開ける
    hits.mid                             打点（GM ドラムマップ、チャンネル 10、120 BPM。時刻は元のステムの先頭から）
    analysis.json                        打の数、キットの音の数、強さと音量の対応、所要時間
    source.json                          元のステムの場所（プラグインが「kit.json を読む」で、「元のステム」も一緒に読む）
    preview_midi.wav（--preview）        このキットを hits.mid だけで鳴らした音（プラグインで鳴る音の予想）
    original_cut.wav（--preview）        解析した区間の元の音（聞き比べ用）

`hits.mid` を DAW に置き、プラグインにキットを読み込めば、元のステムに近い音が鳴る。強さ 1〜127 は、種類ごとの打の音量の範囲
（`kit.json` の `level_range_db`）に dB で線形に対応している。

- `--hits` に打点（CSV か MIDI）を渡すと、採譜モデルの代わりにそれを使う（正解の打点で試すとき）。
- `--match-timbre 2` は、打の強さを ±2 dB の中で動かして、その打の音色に近いキットの音に当てる試し（`drumeval/timbre.py`）。**プラグインの
  解析には無い**（付けなければ、プラグインの「ステムを解析」と同じ結果）。できたフォルダを、プラグインの「kit.json を読む」で開けば、
  試しの音を、プラグインの中で「元のステム／再現」で聞ける。変わるのは `hits.mid` の強さだけで、キットの音は同じ。
- `--input-floor -50` は、採譜の入力に、ごく小さい一定の床を足す試し（`drumeval.infer.input_floor_mel`。v7 が、分離で残ったごく小さい音を、打として
  拾うのを抑える）。これも**プラグインの解析には無い**。できたフォルダは、同じように、プラグインの「kit.json を読む」で聞ける。
- 評価（正解との比較、方式ごとの距離、聞き比べ用の WAV 一式）は `run_eval.py`。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drumeval import Hit, load_hits, multi_resolution_stft_distance  # noqa: E402
from drumeval.analyzer import analyze, preview, save_analysis  # noqa: E402
from drumeval.infer import check_input_floor  # noqa: E402
from drumeval.timbre import match_timbre  # noqa: E402
from stft_distance import load_mono  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", help="ドラムのステム")
    ap.add_argument("out_dir", help="キットと MIDI を書くフォルダ")
    ap.add_argument("--model", default=None, help="ONNX の採譜モデル（--hits を渡さないときは必須）")
    ap.add_argument("--hits", default=None, help="打点（CSV か MIDI）。渡すと採譜モデルの代わりに使う。時刻はステムの先頭から")
    ap.add_argument("--threshold", type=float, default=None, help="採譜のしきい値（省略するとモデルの設定）")
    ap.add_argument("--input-floor", type=float, default=None, metavar="dB",
                    help="採譜の入力の床（試し）: 音の最大値から、この dB だけ小さい白色雑音と同じ、一定の床を足してから採譜する（例: -50。プラグインの解析には無い）")
    ap.add_argument("--start", type=float, default=0.0, help="解析を始める位置（秒）")
    ap.add_argument("--seconds", type=float, default=0.0, help="解析する長さ（秒。0 で最後まで）")
    ap.add_argument("--kit-size", type=int, default=24, help="種類ごとに残す代表の音の数")
    ap.add_argument("--match-timbre", type=float, default=0.0, metavar="dB",
                    help="打の強さを、この dB の幅の中で動かして、音色の合うキットの音に当てる（試し。プラグインの解析には無い。例: 2。既定の 0 は、"
                         "動かさない ＝ プラグインと同じ）")
    ap.add_argument("--preview", action="store_true", help="MIDI だけで鳴らした音（preview_midi.wav）と、元の音（original_cut.wav）も書く")
    args = ap.parse_args(argv)
    if not args.model and not args.hits:
        ap.error("--model（採譜モデル）か --hits（打点）のどちらかが要る")
    if not 0.0 <= args.match_timbre <= 6.0:
        ap.error(f"--match-timbre は、0〜6（dB）: {args.match_timbre}")
    if args.input_floor is not None:
        if not args.model:
            ap.error("--input-floor は --model と一緒に使う")
        try:
            check_input_floor(args.input_floor)
        except ValueError as e:
            ap.error(str(e))

    try:
        x, sr = load_mono(args.wav, None)
    except ValueError as e:  # 数でない値（NaN、無限大）や、桁外れに大きい値の入った音。C++ の `analyzeStem` と同じく、解析せずに断る
        print(e, file=sys.stderr)
        return 1
    x = x[int(args.start * sr) :]
    if args.seconds > 0:
        x = x[: int(args.seconds * sr)]
    hits = None
    if args.hits:
        dur = x.size / sr
        hits = [Hit(h.time - args.start, h.cls, h.velocity) for h in load_hits(args.hits) if 0.0 <= h.time - args.start < dur]
    a = analyze(x, sr, model=args.model, hits=hits, threshold=args.threshold, kit_size=args.kit_size, input_floor=args.input_floor)
    moved = 0
    if args.match_timbre > 0.0:
        before = a.hits
        a.hits = match_timbre(before, a.levels_db, a.kit, {c: (v, sr) for c, v in a.parts.items() if c in a.kit.parts}, args.match_timbre)
        moved = sum(1 for h, g in zip(before, a.hits) if h.velocity != g.velocity)
    meta = save_analysis(a, args.out_dir, offset_sec=args.start)
    out = Path(args.out_dir)
    # 試しを付けた回は、プラグインの解析とは違う結果 ＝ 後から見て分かるように書いておく
    trial = {"match_timbre_db": args.match_timbre, "match_timbre_moved_hits": moved} if args.match_timbre > 0.0 else {}
    if args.input_floor is not None:
        trial["input_floor_db"] = args.input_floor
    if trial:
        meta |= trial
        (out / "analysis.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "source.json").write_text(json.dumps({"stem": str(Path(args.wav).resolve())}, ensure_ascii=False), encoding="utf-8")
    total = sum(a.timings.values())
    print(f"解析した長さ {a.duration:.1f} 秒、所要 {total:.1f} 秒（" + "、".join(f"{k} {v:.1f}" for k, v in a.timings.items()) + "）")
    print("打の数: " + " ".join(f"{c} {n}" for c, n in meta["hits"].items()) + " ／ キットの音の数: " + " ".join(f"{c} {n}" for c, n in meta["kit"].items()))
    if args.match_timbre > 0.0:
        print(f"音色の合う音に当てるために、強さを動かした打: {moved}/{len(a.hits)}（±{args.match_timbre:g} dB の中。試し ＝ プラグインの解析には無い）")
    if args.input_floor is not None:
        print(f"採譜の入力の床: 音の最大値の {args.input_floor:g} dB（試し ＝ プラグインの解析には無い）")
    if args.preview:
        import soundfile as sf

        y = preview(a)
        scale = (np.sqrt(np.mean(x**2)) + 1e-9) / (np.sqrt(np.mean(y**2)) + 1e-9)  # 聞き比べやすいように、元と同じ音量にそろえる
        y = y * scale
        peak = max(float(np.max(np.abs(y))), 1e-9)
        sf.write(out / "preview_midi.wav", (y / max(peak, 1.0)).astype(np.float32), sr)
        sf.write(out / "original_cut.wav", x.astype(np.float32), sr)
        d = multi_resolution_stft_distance(x, y)["total"]
        print(f"MIDI だけで鳴らした音と元の距離（多重解像度 STFT）: {d:.3f}。preview_midi.wav と original_cut.wav を聞き比べる")
    print(f"書き出した: {args.out_dir}（kit.json、hits.mid、analysis.json）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
