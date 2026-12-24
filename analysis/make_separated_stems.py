#!/usr/bin/env python3
"""正解つきの評価用ステムから、「曲から分けたステムに近い音」の評価用ステムを作る（合成の伴奏を混ぜて、分離の道具で分け直す）。

区分 A（曲から分けたステム）には、分離の道具が残した音（伴奏の残り、削られた打）がある。正解つきの標本（E-GMD、StemGMD）は、ドラムだけを
録った音なので、それが無い。この道具は、標本のドラムに合成の伴奏を混ぜて、分離の道具でドラムを取り出し直した音を、標本と同じ形の
フォルダにまとめる。正解は、元の標本のものが、そのまま使える（時刻は動かない）。

使い方（3 段。済んだ段は飛ばすので、同じコマンドをもう一度打てば、続きから進む）::

    python make_separated_stems.py data/stemgmd_stems data/sep/stemgmd_master --master

1. 混ぜる: `<出力>/_work/mix/<曲>.wav`（ドラム ＋ 合成の伴奏。`--master` なら、混ぜた音の全体を圧縮して、最大値を 0 dBFS に ＝ マスタリングした曲の
   つもり。付けなければ、最大値を −1 dBFS にするだけ）。
2. 分ける: `<出力>/_work/separated/<曲>.wav`（ドラムのステム）。Demucs が入っていれば、この道具が呼ぶ。入っていなければ、ほかの分離の道具で
   `_work/mix` の音を分けて、ドラムのステムを、同じ名前で `_work/separated` に置いてから、もう一度このコマンドを打つ。
3. まとめる: `<出力>/<曲>/drums.wav`（分けたステム）と、元のフォルダの正解（`hits.mid`／`hits.csv`、`label_offset.txt`）の写しと、`start.txt`
   （混ぜた区間の頭。元のフォルダに `start.txt` が無ければ 0）。採点の道具は、どれも、混ぜた区間をそのまま採点する。

できたフォルダは、評価用ステムのフォルダと同じ形なので、採点の道具が、そのまま読む::

    python sweep_transcription.py <モデル.onnx> data/sep/stemgmd_master
    python run_eval.py data/sep/stemgmd_master --model <モデル.onnx> --parts nmfd

- 伴奏は `drumeval/bleed.py` の合成音（ベース、撥弦、鍵盤、パッド、リード、声）を 2 本重ねたもの。大きさは、評価の区間のドラムの RMS より
  `--accomp-db`（既定 3 dB）だけ上。曲ごとに、名前と `--seed` で決まる。分ける段の乱数（Demucs が、時刻をずらす量）も、曲の名前で
  決める。同じ計算機で、`--threads` も同じなら、作り直しても、全サンプルが同じ値になる。
- **Demucs の学習済みの重みは、非商用**（`docs/phase0/ライセンス一覧.md` の 5b）。評価にだけ使う。**分けた音を、学習データにしない**。
- Demucs は、プロジェクトの venv に入れない（`pip install demucs` は torchaudio を連れてきて、torch の版を動かしうる）。別の場所に入れて、
  `PYTHONPATH` で指す（入れ方は `analysis/README.md` の「Demucs の入れ方」）。この道具は、Demucs の音声の読み書き（torchaudio）を使わない。
- 作った音は、コミットしない（`data/` の下に置く。`.gitignore` 済み）。
- 伴奏は合成音で、本物の曲の伴奏ではない。**ここで測った数字の高さは、区分 A の目安にならない**（モデルどうしの比べに使う）。
  記録: `docs/phase0/結果/2026-12-23_採譜v7の準備_圧縮した音と対数メルの床と生音のキット.md` の 6.9。
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drumeval.augment import set_peak, squash  # noqa: E402
from drumeval.bleed import render_bleed  # noqa: E402
from drumeval.stems import read_stem_songs  # noqa: E402
from stft_distance import load_mono  # noqa: E402

# 途中のファイルは `_work` の下に置く。`_work` の直下には音声ファイルが無いので、採点の道具（`run_eval.py` の `list_songs`、
# `read_stem_songs`）は、これを曲のフォルダとして数えない
MIX_DIR = "_work/mix"  # 混ぜた音（分離の道具に渡す）
SEP_DIR = "_work/separated"  # 分けたドラムのステム（分離の道具が書く。名前は、混ぜた音と同じ）
SETTINGS = "_work/settings.json"
TRUTH_FILES = ("hits.csv", "hits.mid", "hits.midi", "label_offset.txt")  # 元のフォルダから写すもの（`start.txt` は、混ぜた区間の頭を書く）
ACCOMP_LAYERS = 2  # 伴奏は、合成音を何本重ねるか
MIX_PEAK_DBFS = -1.0  # --master を付けないときの、混ぜた音の最大値
MASTER_PEAK_DBFS = 0.0  # --master のときの、圧縮した後の最大値
WAITING = 2  # 終了コード: 分ける段が済んでいない（ほかの道具で分けるのを待っている）


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(x)))) if x.size else 0.0


def accompaniment(n: int, sr: int, song_id: str, seed: int) -> np.ndarray:
    """合成の伴奏を `n` サンプルぶん作る（1 本ずつ RMS をそろえてから重ねる）。曲の名前と `seed` で決まる。"""
    out = np.zeros(n)
    key = zlib.crc32(song_id.encode("utf-8"))
    for layer in range(ACCOMP_LAYERS):
        y = np.asarray(render_bleed(n / sr + 1.0, sr, np.random.default_rng([seed, key, layer])), dtype=np.float64)[:n]
        level = rms(y)
        if level > 1e-9:
            out[: y.size] += y / level
    return out


def make_mix(drums: np.ndarray, sr: int, start: float, song_id: str, seed: int, accomp_db: float, master: bool) -> np.ndarray:
    """ドラム（ファイルの頭から、評価の区間の終わりまで）に、伴奏を混ぜる。伴奏の大きさは、評価の区間のドラムの RMS から決める。"""
    drums = np.asarray(drums, dtype=np.float64)
    level = rms(drums[int(start * sr):])
    if level <= 1e-9:
        raise ValueError(f"{song_id}: 評価の区間のドラムが無音")
    acc = accompaniment(drums.size, sr, song_id, seed)
    acc_level = rms(acc)
    if acc_level > 1e-9:
        acc *= level / acc_level * 10.0 ** (accomp_db / 20.0)
    mix = drums + acc
    return squash(mix, sr, MASTER_PEAK_DBFS) if master else set_peak(mix, MIX_PEAK_DBFS)


def _write_atomic(path: Path, audio: np.ndarray, sr: int) -> None:
    """途中で止まっても、書きかけのファイルが「済」に見えないように、別の名前（`.part`）で書いてから名前を変える。"""
    tmp = path.with_name(path.name + ".part")
    sf.write(str(tmp), audio, sr, subtype="PCM_24", format="WAV")
    tmp.replace(path)


def step_mix(stems_dir: Path, out: Path, settings: dict, ids: list[str] | None) -> list[dict]:
    """1 段目: 混ぜた音を書く。戻り値は、曲ごとの {id, start}（start は、評価の区間の頭 ＝ 秒）。"""
    songs = [s for s in read_stem_songs(stems_dir, ids, max_seconds=settings["seconds"]) if s.truth == "hits"]  # 本当の正解のある曲だけ
    (out / MIX_DIR).mkdir(parents=True, exist_ok=True)
    rows = []
    for s in songs:
        path = out / MIX_DIR / f"{s.song_id}.wav"
        rows.append({"id": s.song_id, "start": s.start})
        if path.exists():
            continue
        x, sr = load_mono(str(s.audio), None)
        drums = np.asarray(x[: int(round((s.start + s.seconds) * sr))], dtype=np.float64)
        mix = make_mix(drums, sr, s.start, s.song_id, settings["seed"], settings["accomp_db"], settings["master"])
        _write_atomic(path, np.stack([mix, mix], axis=1), sr)  # 分離の道具はステレオを受けるので、両チャンネルに同じ音
        print(f"混ぜた: {s.song_id}（{drums.size / sr:.0f} 秒）", flush=True)
    return rows


def _demucs_stand_ins() -> None:
    """Demucs が import の時に名前だけ要るモジュールが無ければ、空の代わりを置く（どちらも、この道具が使わない部分のもの）。

    - `torchaudio`: openunmix が import の時に読む。Demucs が使う `openunmix.filtering.wiener` は、これを呼ばない。音の読み書きは、
      この道具が soundfile でやる。
    - `dora.log`: Demucs の学習の道具（dora-search）の、エラーの出し方（`fatal`、`bold`）。

    torch に合う torchaudio の配布物が無い環境で、`pip install --target <場所> --no-deps demucs …` で入れた Demucs を使うためのもの
    （README の「Demucs の入れ方」）。本物が入っていれば、何もしない。
    """
    import importlib.util
    import types

    if "torchaudio" not in sys.modules and importlib.util.find_spec("torchaudio") is None:
        sys.modules["torchaudio"] = types.ModuleType("torchaudio")
    if "dora" not in sys.modules and importlib.util.find_spec("dora") is None:
        def fatal(*args):
            print(*args, file=sys.stderr)
            sys.exit(1)

        dora, log = types.ModuleType("dora"), types.ModuleType("dora.log")
        log.fatal, log.bold = fatal, (lambda text: text)
        dora.log = log
        sys.modules["dora"], sys.modules["dora.log"] = dora, log


def step_separate(out: Path, model_name: str, threads: int) -> bool:
    """2 段目: 混ぜた音のうち、分けたステムがまだ無いものを、Demucs で分ける。Demucs が入っていなければ、何もせずに False。"""
    import importlib.util

    todo = [p for p in sorted((out / MIX_DIR).glob("*.wav")) if not (out / SEP_DIR / p.name).exists()]
    if not todo:
        return True
    if importlib.util.find_spec("demucs") is None:
        return False
    _demucs_stand_ins()
    import torch
    from demucs.apply import apply_model  # Demucs が要るパッケージが足りなければ、ここで、足りない名前を言って止まる
    from demucs.pretrained import get_model
    torch.set_num_threads(threads)
    model = get_model(model_name)
    model.eval()
    i_drums = model.sources.index("drums")
    (out / SEP_DIR).mkdir(parents=True, exist_ok=True)
    t0, done = time.time(), 0.0
    for p in todo:
        x, sr = sf.read(str(p), dtype="float32", always_2d=True)
        if sr != model.samplerate:
            raise SystemExit(f"{p.name}: {sr} Hz。{model_name} は {model.samplerate} Hz の音だけ（この道具は、周波数を変えない）")
        wav = torch.from_numpy(x.T.copy())
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std() + 1e-8
        random.seed(zlib.crc32(p.stem.encode("utf-8")))  # Demucs は、時刻のずらし方（shifts）を乱数で引く。曲ごとに決めて、作り直しても同じ音にする
        with torch.no_grad():
            sources = apply_model(model, ((wav - mean) / std)[None], device="cpu", shifts=1, split=True, overlap=0.25, progress=False)[0]
        drums = (sources[i_drums] * std + mean).numpy().T
        over = int(np.sum(np.abs(drums) > 1.0))  # 24 bit の WAV に書くと、ここが切れる（分離の道具が書くファイルと同じ）
        _write_atomic(out / SEP_DIR / p.name, drums, sr)
        done += x.shape[0] / sr
        print(f"分けた: {p.stem}（ここまで {done:.0f} 秒ぶんを {time.time() - t0:.0f} 秒で）"
              + (f" 最大値を超えた {over} サンプルは、切れた" if over else ""), flush=True)
    return True


def step_collect(stems_dir: Path, out: Path, rows: list[dict], settings: dict) -> list[str]:
    """3 段目: 分けたステムと、元の正解を、曲ごとのフォルダにまとめる。戻り値は、分けたステムがまだ無い曲。"""
    missing = []
    for row in rows:
        sep = next((p for p in (out / SEP_DIR / f"{row['id']}{ext}" for ext in (".wav", ".flac")) if p.exists()), None)
        if sep is None:
            missing.append(row["id"])
            continue
        song_dir = out / row["id"]
        song_dir.mkdir(exist_ok=True)
        shutil.copyfile(sep, song_dir / f"drums{sep.suffix}")
        for name in TRUTH_FILES:
            if (stems_dir / row["id"] / name).exists():
                shutil.copyfile(stems_dir / row["id"] / name, song_dir / name)
        # 区間の頭を書いておく: 無いと、`run_eval.py` は、ドラムの鳴り始めを、分けた音から探す（伴奏の残りで、元の音と違う所になりうる）
        (song_dir / "start.txt").write_text(repr(float(row["start"])), encoding="utf-8")
    (out / "README.txt").write_text(
        "make_separated_stems.py が作った評価用ステム。\n"
        f"元: {stems_dir.name}。合成の伴奏（ドラムの RMS の {settings['accomp_db']:+g} dB、種 {settings['seed']}）を混ぜて"
        f"{'、全体を圧縮して' if settings['master'] else ''}、分離の道具でドラムを取り出し直した音。\n"
        "正解（hits.mid／hits.csv、label_offset.txt）は、元のフォルダの写し。start.txt は、混ぜた区間の頭。\n"
        "評価にだけ使う。学習データにしない（Demucs の学習済みの重みは非商用）。コミットしない。\n", encoding="utf-8")
    return missing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="正解つきの評価用ステムに合成の伴奏を混ぜ、分離の道具で分け直した評価用ステムを作る")
    ap.add_argument("stems_dir", help="元の評価用ステムのフォルダ（曲ごとのフォルダに drums.wav と hits.mid／hits.csv）")
    ap.add_argument("out_dir", help="作るフォルダ（data/ の下に置く。コミットしない）")
    ap.add_argument("--master", action="store_true", help="混ぜた音の全体を圧縮して、最大値を 0 dBFS にしてから分ける（付けなければ、最大値を −1 dBFS にするだけ）")
    ap.add_argument("--seconds", type=float, default=60.0, help="曲の頭（start.txt があれば、その位置）から、何秒ぶん使うか")
    ap.add_argument("--accomp-db", type=float, default=3.0, help="伴奏の RMS を、ドラムの RMS より何 dB 上にするか")
    ap.add_argument("--seed", type=int, default=7, help="伴奏の乱数の種（学習のにじみの音は 0 で作るので、それと違う値にする）")
    ap.add_argument("--only", default=None, help="曲 ID をコンマ区切りで指定すると、その曲だけ作る（例: e01,e02。run_eval.py と同じ書き方）")
    ap.add_argument("--no-separate", action="store_true", help="分ける段を、この道具でやらない（ほかの分離の道具で分ける）")
    ap.add_argument("--demucs-model", default="htdemucs", help="Demucs のモデルの名前")
    ap.add_argument("--threads", type=int, default=2, help="Demucs に使うスレッドの数")
    args = ap.parse_args(argv)

    stems_dir, out = Path(args.stems_dir), Path(args.out_dir)
    if not stems_dir.is_dir():
        print(f"フォルダが無い: {stems_dir}", file=sys.stderr)
        return 1
    settings = {"source": stems_dir.name, "master": bool(args.master), "seconds": float(args.seconds), "accomp_db": float(args.accomp_db),
                "seed": int(args.seed)}
    (out / MIX_DIR).mkdir(parents=True, exist_ok=True)
    if (out / SETTINGS).exists():
        before = json.loads((out / SETTINGS).read_text(encoding="utf-8"))
        if before != settings:
            print(f"{out} は、別の設定で作ってある（{before}）。設定を変えるときは、別のフォルダに作る", file=sys.stderr)
            return 1
    else:
        (out / SETTINGS).write_text(json.dumps(settings, ensure_ascii=False, indent=1), encoding="utf-8")

    rows = step_mix(stems_dir, out, settings, [w.strip() for w in args.only.split(",") if w.strip()] if args.only else None)
    if not rows:
        print(f"正解（hits.mid／hits.csv）のある曲が無い: {stems_dir}", file=sys.stderr)
        return 1
    separated = False if args.no_separate else step_separate(out, args.demucs_model, args.threads)
    missing = step_collect(stems_dir, out, rows, settings)
    print(f"{len(rows) - len(missing)}／{len(rows)} 曲をまとめた: {out}")
    if missing:
        reason = "" if args.no_separate or separated else "Demucs が入っていない（入れ方は analysis/README.md）。"
        print(f"{reason}分けたステムが無い曲: {'、'.join(missing)}\n"
              f"分離の道具で {out / MIX_DIR} の音を分けて、ドラムのステムを、同じ名前で {out / SEP_DIR} に置いてから、同じコマンドをもう一度")
        return WAITING
    return 0


if __name__ == "__main__":
    sys.exit(main())
