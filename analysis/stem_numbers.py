"""ステムの「数」だけを、1 つの JSON に書き出す（音は入らない）。

区分 A（CD 曲のステム）は、Takahiro の PC にしか無い。モデルや、しきい値を変えるたびに、PC で走らせて、結果を渡す、の往復が要る。
この道具は、しきい値を掛ける前の、採譜の出力と、その位置での音の大きさを、数にして書く。これを 1 回渡せば、
「v6 が出したシンバルの位置に、v7 は何を出したか」「しきい値をいくつにすれば戻るか」「その打は、長く鳴る音か」を、音なしで、何度でも調べられる。

使い方（PowerShell。モデルは、いくつでも並べられる）:
  python analysis\\stem_numbers.py data\\stems --model analysis\\models\\crnn_egmd_v6.onnx --model analysis\\models\\crnn_egmd_v7.onnx --out data\\results\\stem_numbers.json

曲の全体を見る（プラグインと同じ。`run_eval.py` の 60 秒の区間は `window`、その正解か疑似正解は `ref` に入れる）。書くもの（曲ごと。時刻は、ファイルの頭から）:
- `peaks`: モデル × 入力の条件（`--conditions`。`sweep_transcription.py` と同じ書き方）× 種類ごとの、確率の山（`PEAK_FLOOR` 以上）。
  打の拾い方（`features.pick_hits`）と同じ山なので、確率がしきい値を超えるものだけを残せば、そのしきい値での打と同じ。
- `positions`: `gain:0` の山（確率 `POSITION_FLOOR` 以上）と `ref` の位置を、30 ms でまとめたもの。`levels` は、その位置での、帯域ごとの大きさ
  （`bands_hz` の帯域 × `delays_sec` の時刻。ドラムのステムの最大値を 0 dB とする）。`part_levels` は、パート別のステム（あれば）の、
  同じ位置・同じ時刻での、全部の帯域の大きさ（同じ基準）。
- `mel_db`: メルの帯域ごとの、大きさの分布（`percentiles`）。隙間がどれだけ静かか、上の帯域が切れているか、を見る。
- `hole_db`: 帯域ごとの、「同じコマの、まわりの周波数（およそ 700 Hz の幅）の平均より、どれだけ小さい所があるか」の分布（`hole_percentiles`）。
  分離の道具が、周波数ごとに開けた穴を見る（穴の無い白い雑音でも、下の 1% は −7 dB）。
- `peak_db`（ステムの最大値、dBFS）、`digital_silence`（全部のサンプルが 0 のコマの割合）、`seconds`。
ファイルを小さくするため、山は「コマの番号, 確率 × 1000（切り上げ）」の並び、大きさは 1 つを 1 字（`LEVEL_CHARS`。−90〜0 dB）で書く。読むのは `load_numbers`。

できた JSON には、打の時刻と大きさが入る（音は入らない。音に戻すこともできない）。CD 曲から作ったものは、リポジトリに置かない（`data/` の中に書く）。
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from drumeval.features import FeatureConfig, log_mel, pick_hits  # noqa: E402
from drumeval.infer import import_onnxruntime, input_floor_mel, load_meta, resample_to  # noqa: E402
from drumeval.stems import find_part_stems, find_stem, read_stem_songs  # noqa: E402
from stft_distance import load_mono  # noqa: E402
from sweep_transcription import condition_apply, condition_floor  # noqa: E402

PEAK_FLOOR = 0.05  # これより小さい確率の山は書かない
POSITION_FLOOR = 0.3  # 音の大きさを書く位置にする山の、確率の下限
MERGE_SEC = 0.03  # 位置をまとめる幅
SR = 22050
N_FFT, HOP = 1024, 220
BANDS_HZ = (0, 150, 500, 2000, 5000, 8000, 11025)
DELAYS_SEC = (-0.04, 0.01, 0.1, 0.2, 0.4, 0.8)  # 2 つ目（頭）は、−10〜+30 ms の最大値。ほかは、±15 ms の平均
PERCENTILES = (1, 5, 25, 50, 75, 95, 99)
HOLE_PERCENTILES = (0.1, 1, 5, 25, 50)
LEVEL_CHARS = "".join(chr(c) for c in range(35, 127) if chr(c) != "\\")  # 91 字 ＝ −90〜0 dB（1 dB ごと）


def _db(power: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power, 1e-14))


def spectra(x: np.ndarray):
    """[コマ, 周波数] のパワー（正弦波なら、振幅の 2 乗）を、512 コマずつ返す。コマの中心は、HOP ごと。"""
    w = np.hanning(N_FFT + 1)[:-1]
    y = np.concatenate([np.zeros(N_FFT // 2), x, np.zeros(N_FFT)])
    for i0 in range(0, 1 + x.size // HOP, 512):  # 長い音でも、メモリを使いすぎないように、分けて計算する
        idx = np.arange(i0, min(i0 + 512, 1 + x.size // HOP))
        yield idx, np.abs(np.fft.rfft(y[idx[:, None] * HOP + np.arange(N_FFT)[None]] * w, axis=1)) ** 2 * 4.0 / np.sum(w) ** 2 / 1.5


def band_edges(bands: tuple[float, ...]) -> list[int]:
    freqs = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    return [int(np.searchsorted(freqs, b)) for b in bands[:-1]] + [freqs.size]


def band_power(x: np.ndarray, bands: tuple[float, ...] = BANDS_HZ) -> np.ndarray:
    """[コマ, 帯域] のパワー。"""
    e = band_edges(bands)
    return np.concatenate([np.stack([p[:, a:b].sum(axis=1) for a, b in zip(e[:-1], e[1:])], axis=1) for _, p in spectra(x)])


def hole_table(x: np.ndarray) -> np.ndarray:
    """[帯域, `HOLE_PERCENTILES`] の dB。3 × 3 でならしたパワー ÷ 同じコマの 33 本の平均。平均が、曲の最大値より 80 dB 以上小さい所は数えない（無音）。"""
    from scipy.ndimage import uniform_filter

    e = band_edges(BANDS_HZ)
    got: list[list[np.ndarray]] = [[] for _ in BANDS_HZ[1:]]
    for _, p in spectra(x):
        near = uniform_filter(p, size=(1, 33), mode="nearest")
        d = _db(uniform_filter(p, size=(3, 3), mode="nearest")) - _db(near)
        for b, (lo, hi) in enumerate(zip(e[:-1], e[1:])):
            got[b].append(d[:, lo:hi][near[:, lo:hi] > 1e-8])
    vals = [np.concatenate(v) for v in got]
    return np.array([np.percentile(v, HOLE_PERCENTILES) if v.size else np.zeros(len(HOLE_PERCENTILES)) for v in vals])


def levels_at(power: np.ndarray, times: list[float]) -> np.ndarray:
    """[位置, 帯域, 時刻] の大きさ（dB、−90〜0 の整数）。音の外は −90。"""
    fr = SR / HOP
    out = np.full((len(times), power.shape[1], len(DELAYS_SEC)), -90.0)
    for i, t in enumerate(times):
        for k, d in enumerate(DELAYS_SEC):
            lo, hi = (d - 0.02, d + 0.02) if k == 1 else (d - 0.015, d + 0.015)
            a, b = int(round((t + lo) * fr)), int(round((t + hi) * fr)) + 1
            seg = power[max(a, 0):max(b, 0)]
            if seg.shape[0]:
                out[i, :, k] = _db(seg.max(axis=0) if k == 1 else seg.mean(axis=0))
    return np.clip(np.round(out), -90, 0).astype(int)


def encode_levels(levels: np.ndarray) -> list[str]:
    return ["".join(LEVEL_CHARS[v + 90] for v in row.ravel()) for row in levels]


def decode_levels(rows: list[str], shape: tuple[int, ...]) -> np.ndarray:
    return np.array([[LEVEL_CHARS.index(c) - 90 for c in r] for r in rows], dtype=int).reshape((len(rows),) + shape)


def merge_times(times: list[float], width: float = MERGE_SEC) -> list[float]:
    """近い時刻（前の位置の頭から `width` 以内）を 1 つにする（最初のものを残す）。"""
    out: list[float] = []
    for t in sorted(times):
        if not out or t - out[-1] > width:
            out.append(float(t))
    return out


def peaks_of(prob: np.ndarray, cfg: FeatureConfig, classes: tuple[str, ...]) -> dict[str, list[int]]:
    """種類ごとの、確率の山: [コマ, 確率 × 1000（切り上げ）, コマ, 確率 × 1000, …]。切り上げなので、0.001 刻みのしきい値を超えるかが、変わらない。"""
    out: dict[str, list[int]] = {c: [] for c in classes}
    for h in pick_hits(prob, cfg, classes, PEAK_FLOOR):
        i = int(round(h.time * cfg.frame_rate))
        out[h.cls] += [i, int(np.ceil(float(prob[i, classes.index(h.cls)]) * 1000.0))]
    return out


def load_numbers(path: str | Path) -> dict:
    """書き出した JSON を読む。`peaks` は [(時刻, 確率)] の並び、`levels`・`part_levels` は dB の配列 [位置, 帯域, 時刻]・[位置, 時刻] に戻す。"""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    fps = {m["name"]: m["frame_rate"] for m in d["models"]}
    for s in d["songs"].values():
        s["peaks"] = {m: {c: {k: [(v[i] / fps[m], v[i + 1] / 1000.0) for i in range(0, len(v), 2)] for k, v in cl.items()}
                          for c, cl in cond.items()} for m, cond in s["peaks"].items()}
        s["levels"] = decode_levels(s["levels"], (len(BANDS_HZ) - 1, len(DELAYS_SEC)))
        s["part_levels"] = {c: decode_levels(v, (len(DELAYS_SEC),)) for c, v in s["part_levels"].items()}
    return d


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems_dir", help="ステムのフォルダ（曲ごとのフォルダの中に drums.wav など。run_eval.py と同じ形）")
    ap.add_argument("--model", action="append", required=True, metavar="モデル.onnx", help="採譜モデル（同じ名前の .json が隣に要る）。くり返して、いくつでも")
    ap.add_argument("--conditions", default="gain:0,floor:-50", help="入力の条件（コンマ区切り。sweep_transcription.py と同じ書き方。gain:0 は、いつも入れる）")
    ap.add_argument("--only", default=None, help="曲 ID をコンマ区切りで指定すると、その曲だけ")
    ap.add_argument("--out", required=True, help="書く先（.json）")
    args = ap.parse_args(argv)

    conditions = ["gain:0"] + [c.strip() for c in args.conditions.split(",") if c.strip() and c.strip() != "gain:0"]
    try:
        for c in conditions:
            condition_apply(np.ones(4), 100, 2, c)
    except ValueError as e:
        print(f"条件の書き方が違う: {e}", file=sys.stderr)
        return 2
    missing = [m for m in args.model if not Path(m).is_file()]
    if missing or not Path(args.stems_dir).is_dir():
        print("見つからない: " + "、".join(str(Path(p).resolve()) for p in (missing or [args.stems_dir])), file=sys.stderr)
        return 1
    ids = [w.strip() for w in args.only.split(",") if w.strip()] if args.only else None
    dirs = [d for d in sorted(Path(args.stems_dir).iterdir()) if d.is_dir() and (not ids or d.name in ids) and find_stem(d)]
    if not dirs:
        print(f"ドラムのステムのある曲が無い: {Path(args.stems_dir).resolve()}", file=sys.stderr)
        return 1
    truth = {s.song_id: s for s in read_stem_songs(args.stems_dir, [d.name for d in dirs], max_seconds=0.0)}

    ort = import_onnxruntime()
    models = []
    for m in args.model:
        cfg, classes, thr = load_meta(m)
        models.append((Path(m).stem, ort.InferenceSession(str(m), providers=["CPUExecutionProvider"]), cfg, classes, thr))
    result: dict = {
        "tool": "stem_numbers", "version": 1, "date": date.today().isoformat(), "stems_dir": Path(args.stems_dir).name,
        "bands_hz": list(BANDS_HZ), "delays_sec": list(DELAYS_SEC), "percentiles": list(PERCENTILES), "hole_percentiles": list(HOLE_PERCENTILES),
        "level_chars": LEVEL_CHARS, "conditions": conditions,
        "models": [{"name": n, "classes": list(cl), "frame_rate": cfg.frame_rate, "log_scale": cfg.log_scale,
                    "thresholds": {c: (thr.get(c, 0.5) if isinstance(thr, dict) else thr) for c in cl}} for n, _, cfg, cl, thr in models],
        "songs": {},
    }
    for d in dirs:
        print(f"{d.name} ...", file=sys.stderr)
        x_full, sr = load_mono(str(find_stem(d)), None)
        x = np.asarray(resample_to(x_full, sr, SR), dtype=np.float64)
        ref = max(float(np.max(np.abs(x))) if x.size else 0.0, 1e-9)
        t = truth.get(d.name)
        song: dict = {"seconds": round(x_full.size / sr, 3), "peak_db": round(20.0 * np.log10(ref), 2), "truth": t.truth if t else None,
                      "labeled": list(t.labeled) if t else [], "window": [round(t.start, 3), round(t.seconds, 3)] if t else None, "ref": {}, "peaks": {}}
        at = []
        for h in t.hits if t else []:
            song["ref"].setdefault(h.cls, []).append([round(h.time + t.start, 3), None if h.velocity is None else int(round(h.velocity))])
            at.append(h.time + t.start)
        for name, sess, cfg, classes, _ in models:
            y = x if cfg.sr == SR else np.asarray(resample_to(x_full, sr, cfg.sr), dtype=np.float64)
            song["peaks"][name] = {}
            for cond in conditions:
                feat = log_mel(condition_apply(y, cfg.sr, cfg.hop, cond), cfg, input_floor_mel(y, cfg, condition_floor(cond)))
                got = peaks_of(sess.run(None, {sess.get_inputs()[0].name: feat[None]})[0][0], cfg, classes)
                song["peaks"][name][cond] = got
                if cond == "gain:0":
                    at += [v[i] / cfg.frame_rate for v in got.values() for i in range(0, len(v), 2) if v[i + 1] >= 1000 * POSITION_FLOOR]
        times = merge_times(at)
        song["positions"] = [round(p, 3) for p in times]
        song["levels"] = encode_levels(levels_at(band_power(x / ref), times))
        song["part_levels"] = {}
        for cls, path in sorted(find_part_stems(d).items()):
            z, zsr = load_mono(str(path), None)
            song["part_levels"][cls] = encode_levels(levels_at(band_power(np.asarray(resample_to(z, zsr, SR), dtype=np.float64) / ref, (0, 11025)), times))
        c = FeatureConfig(log_scale=1e10)
        mel = np.expm1(log_mel(x / ref, c).astype(np.float64)) / c.log_scale
        song["mel_db"] = np.round(np.percentile(_db(mel), PERCENTILES, axis=0).T).astype(int).tolist()
        song["hole_db"] = np.round(hole_table(x / ref), 1).tolist()
        n = x.size // HOP
        song["digital_silence"] = round(float(np.mean(np.max(np.abs(x[: n * HOP].reshape(n, HOP)), axis=1) == 0.0)), 4) if n else 0.0
        result["songs"][d.name] = song

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    print(f"書き出した: {out}（{len(dirs)} 曲、{out.stat().st_size / 1e6:.1f} MB。数だけで、音は入っていない）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
