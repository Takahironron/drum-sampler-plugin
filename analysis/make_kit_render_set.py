#!/usr/bin/env python3
"""タムとシンバルの多い評価用ステムを作る: E-GMD の演奏（MIDI）を、StemGMD の「1 打ずつの音」のキットで、種類ごとに鳴らす。

StemGMD の標本（`fetch_stemgmd_sample.py`）は、タムの打がほとんど無く、シンバルも 1 つの演奏に偏っている。製品の経路（パート分け、
キット、打の強さ）を、タムとシンバルで測るための標本を作る。種類ごとに別々に鳴らすので、本当のパート別の録音（`kick.wav` など）と、
正解の打（`hits.csv`）が付く。できたフォルダは、標本と同じ形 ＝ `run_eval.py` が、そのまま読む（種類ごとの距離、NMFD の SNR、
強さの外れた打）。

    python analysis/fetch_stemgmd_single_hits.py                      # キットの材料（0.2 GB。CC BY 4.0）
    python analysis/make_kit_render_set.py <E-GMD のフォルダ> data/egmd_kit_render
    python analysis/run_eval.py data/egmd_kit_render --model analysis/models/crnn_egmd_v6.onnx --parts nmfd

- **演奏の選び方**: E-GMD の MIDI のうち、同じ演奏（キット違いの録り直し。ファイル名の終わりの番号だけが違う）を 1 つにまとめ
  （番号の最も小さいもの）、頭の `--seconds` 秒に、打が 60 以上、キックとスネアが 8 打ずつ以上、最後の打が 15 秒より後のものから、
  タムとシンバルの「少ない方の数」が多い順に `--n` 曲（同じ数なら、道の順）。音は読まない（MIDI だけ）。
- **キット**は、名前の順に、1 曲ずつ回す。`--kit-names bluebird,brooklyn` で、使うキットを絞る。
- 種類ごとに鳴らした音を足したものが、`drums.wav`（最大値 −1 dBFS。24 bit）。評価の区間は、頭から（`start.txt` に 0）。
  打の無い種類の音は、書かない。`source.txt` に、元の MIDI とキットの名前。
- E-GMD の MIDI は、`drumeval.egmd.EGMD_NOTE_MAP` で読む（タンバリンとカウベルがある）。鳴らすのは、キットに音のある種類だけ
  （`drumeval.samplekit.FINE_TO_PIECE`）で、正解（`hits.csv`）も、鳴らした打だけ。E-GMD の配布物の「音と MIDI のずれ」は、関係しない
  （E-GMD の音は使わない。時刻は、MIDI の時刻そのまま）。
- **権利**: E-GMD の MIDI と、StemGMD の音は、どちらも CC BY 4.0。できた音は、評価にだけ使う（コミットしない。製品に入れない）。
- **読み方**: フィルの多い演奏が選ばれるので、採譜の数字は、ふつうの曲より低い。数字の高さを、ほかの標本と比べない。
  音は、1 打ずつの音を置いただけ ＝ 圧縮も残響も無い、きれいな音（区分 A の音とは、遠い）。
- **採譜モデルどうしの比べには、使わない**: 選ばれる演奏の多くは、E-GMD の学習の分割（全部の配布物から選ぶと、20 のうち 16）。
  採譜 v7 からは、E-GMD の演奏を、生音のキット（bluebird と brooklyn 以外）で鳴らした音を、学習で見る。モデルどうしを、生音のキットで
  比べるのは `eval_egmd.py --sample-kit bluebird,brooklyn`。この標本は、同じ採譜モデルで、パート分け・キット・打の強さを、前後に比べるのに使う。
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drumeval import samplekit  # noqa: E402
from drumeval.egmd import EGMD_NOTE_MAP  # noqa: E402
from drumeval.labels import COARSE_CLASSES, Hit, load_hits_midi, save_hits_csv, to_coarse  # noqa: E402

MIN_HITS = 60  # 頭の区間に、これだけ打がある演奏だけ
MIN_KICK_SNARE = 8  # キックとスネアが、どちらも、これだけある演奏だけ（パート分けに、ひな形が要る）
MIN_LAST_SEC = 15.0  # 最後の打が、これより後の演奏だけ（短いフィルだけの演奏を除く）
TAIL_SEC = 2.0  # 最後の打の後に残す長さ
PEAK_DBFS = -1.0  # 混ざった音の最大値
SUM_TOL = 1e-4  # 種類ごとに鳴らして足した音と、全部を一度に鳴らした音の差の上限（種類をまたいで音を止める決まりは、無いはず）


def performance_key(rel: Path) -> tuple[tuple[str, ...], int]:
    """演奏の名前（フォルダからの道。キットの番号を除く）と、キットの番号。

    E-GMD のファイル名は `<演奏>_<キットの番号>.midi`（例: `1_funk_120_beat_4-4_7.midi`）。終わりが番号でない名前は、番号 0。
    """
    stem = rel.name.split(".")[0]
    m = re.fullmatch(r"(.+)_(\d+)", stem)
    if m:
        return (*rel.parts[:-1], m.group(1)), int(m.group(2))
    return (*rel.parts[:-1], stem), 0


def list_performances(root: str | Path) -> list[Path]:
    """フォルダの中の MIDI を、演奏ごとに 1 つにまとめる（キットの番号の最も小さいもの）。道の順（大文字と小文字を分ける）。"""
    root = Path(root)
    best: dict[tuple[str, ...], tuple[int, tuple[str, ...], Path]] = {}
    for p in root.rglob("*"):
        if p.suffix.lower() not in (".mid", ".midi") or not p.is_file():
            continue
        rel = p.relative_to(root)
        key, kit = performance_key(rel)
        cand = (kit, rel.parts, p)
        if key not in best or cand[:2] < best[key][:2]:
            best[key] = cand
    return [p for _, _, p in sorted(best.values(), key=lambda t: t[1])]


def playable_hits(path: str | Path, seconds: float) -> list[Hit]:
    """MIDI の打のうち、頭の `seconds` 秒にあって、キットに音のある種類のもの（時刻の順）。"""
    hits = [h for h in load_hits_midi(path, note_map=EGMD_NOTE_MAP) if h.time < seconds and samplekit.FINE_TO_PIECE.get(h.cls)]
    return sorted(hits, key=lambda h: h.time)


def class_counts(hits: list[Hit]) -> dict[str, int]:
    return {c: sum(1 for h in hits if to_coarse(h.cls) == c) for c in COARSE_CLASSES}


def select_performances(root: str | Path, seconds: float, n: int) -> list[tuple[Path, list[Hit]]]:
    """タムとシンバルの多い演奏を、`n` 個まで選ぶ。返すのは（MIDI の道、鳴らす打）。読めない MIDI は、飛ばす。"""
    cands: list[tuple[int, Path, list[Hit]]] = []
    for p in list_performances(root):
        try:
            hits = playable_hits(p, seconds)
        except Exception as e:  # noqa: BLE001  （壊れた MIDI は、1 本で全体を止めない）
            print(f"  読めない MIDI を飛ばす: {p}（{e}）", file=sys.stderr)
            continue
        if len(hits) < MIN_HITS or hits[-1].time < MIN_LAST_SEC:
            continue
        counts = class_counts(hits)
        if min(counts["kick"], counts["snare"]) < MIN_KICK_SNARE:
            continue
        cands.append((min(counts["tom"], counts["cymbal"]), p, hits))
    cands.sort(key=lambda t: -t[0])  # 同じ数なら、道の順のまま（並べ替えは、順を保つ）
    return [(p, hits) for _, p, hits in cands[:n]]


def render_song(kit: samplekit.SampleKit, hits: list[Hit], seconds: float, sr: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """打を、種類ごとに別々に鳴らす。返すのは（混ざった音、種類 → その種類だけの音）。混ざった音の最大値は `PEAK_DBFS`。"""
    n = int(round(min(hits[-1].time + TAIL_SEC, seconds) * sr))
    parts = {c: samplekit.render_hits(kit, [h for h in hits if to_coarse(h.cls) == c], n, sr).astype(np.float64) for c in COARSE_CLASSES}
    mix = np.sum(list(parts.values()), axis=0)
    whole = samplekit.render_hits(kit, hits, n, sr).astype(np.float64)
    diff = float(np.max(np.abs(mix - whole)))
    if diff > SUM_TOL:
        raise RuntimeError(f"種類ごとに鳴らして足した音が、全部を一度に鳴らした音と違う（差 {diff:.2e}）。種類をまたいで音を止める決まりが入った？")
    gain = 10.0 ** (PEAK_DBFS / 20.0) / (float(np.max(np.abs(mix))) + 1e-12)
    return mix * gain, {c: v * gain for c, v in parts.items()}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("egmd", help="E-GMD のフォルダ（中の MIDI を探す。drummer1/session1/…_1.midi の形）")
    ap.add_argument("out", help="出力のフォルダ（例: data/egmd_kit_render）")
    ap.add_argument("--kits", default="data/stemgmd_single_hits", help="StemGMD の「1 打ずつの音」のフォルダ（fetch_stemgmd_single_hits.py）")
    ap.add_argument("--kit-names", default="", help="使うキットの名前（コンマ区切り。既定は、全部）")
    ap.add_argument("--n", type=int, default=20, help="作る曲の数")
    ap.add_argument("--seconds", type=float, default=40.0, help="1 曲の長さの上限（秒。頭から）")
    ap.add_argument("--sr", type=int, default=44100)
    ap.add_argument("--overwrite", action="store_true", help="出力のフォルダに何かあっても、書く（前の回の曲のフォルダは、消さない）")
    args = ap.parse_args(argv)

    import soundfile as sf

    egmd, out = Path(args.egmd), Path(args.out)
    if not egmd.is_dir():
        print(f"E-GMD のフォルダが無い: {egmd}", file=sys.stderr)
        return 1
    if out.exists() and any(out.iterdir()) and not args.overwrite:
        print(f"出力のフォルダに、もう何かある: {out}（上書きするなら --overwrite。前の回の曲のフォルダは、消さない）", file=sys.stderr)
        return 1
    names = samplekit.kit_names(args.kits)
    wanted = [s.strip() for s in args.kit_names.split(",") if s.strip()]
    unknown = [s for s in wanted if s not in names]
    if unknown:
        print(f"--kit-names に、無いキットがある: {', '.join(unknown)}（あるのは: {', '.join(names) or '無し'}）", file=sys.stderr)
        return 1
    if wanted:
        names = [s for s in names if s in wanted]
    if not names:
        print(f"キットが無い: {args.kits}（python analysis/fetch_stemgmd_single_hits.py で取る）", file=sys.stderr)
        return 1
    if args.n < 1:
        print("--n は 1 以上", file=sys.stderr)
        return 1
    chosen = select_performances(egmd, args.seconds, args.n)
    if not chosen:
        print(f"条件に合う演奏が無い: {egmd}（打が {MIN_HITS} 以上、キックとスネアが {MIN_KICK_SNARE} 打以上、最後の打が {MIN_LAST_SEC:g} 秒より後）",
              file=sys.stderr)
        return 1
    kits = {name: samplekit.load_kit(args.kits, name, args.sr) for name in names[: len(chosen)]}
    out.mkdir(parents=True, exist_ok=True)
    for k, (path, hits) in enumerate(chosen):
        kit = kits[names[k % len(names)]]
        mix, parts = render_song(kit, hits, args.seconds, args.sr)
        d = out / f"k{k + 1:02d}_{kit.name[:12]}"
        d.mkdir(exist_ok=True)
        sf.write(d / "drums.wav", mix, args.sr, subtype="PCM_24")
        for c, v in parts.items():
            if np.max(np.abs(v)) > 0:
                sf.write(d / f"{c}.wav", v, args.sr, subtype="PCM_24")
        save_hits_csv(hits, d / "hits.csv")
        (d / "start.txt").write_text("0", encoding="utf-8")  # 頭から評価する（無いと、`run_eval.py` は、ドラムの鳴り始めを探して、頭を捨てることがある）
        (d / "source.txt").write_text(f"{path.relative_to(egmd).as_posix()}\nkit={kit.name}\n", encoding="utf-8")
        counts = class_counts(hits)
        print(f"  {d.name}  {mix.size / args.sr:5.1f} 秒  " + " ".join(f"{c}:{counts[c]}" for c in COARSE_CLASSES), file=sys.stderr)
    (out / "README.txt").write_text(
        "make_kit_render_set.py が作った評価用ステム（タムとシンバルの多い演奏）。\n"
        "演奏: E-GMD (Expanded Groove MIDI Dataset) の MIDI。CC BY 4.0。Callender, Hawthorne, Engel (2020), arXiv:2004.00188.\n"
        "音: StemGMD の「1 打ずつの音」。CC BY 4.0。Mezza, Giampiccolo, Zanoni, Bernardini, Sarti (2024), https://zenodo.org/records/7882857\n"
        "drums.wav ＝ 種類ごとに鳴らした音（kick.wav など ＝ 本当のパート別の音）の和。hits.csv ＝ 鳴らした打（正解）。\n"
        "start.txt ＝ 評価の区間の頭（0）。source.txt ＝ 元の MIDI と、キットの名前。\n"
        "評価にだけ使う。コミットしない。製品に入れない。\n", encoding="utf-8")
    print(f"{len(chosen)} 曲を {out} に置いた（キット {len(kits)} 個）。", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
