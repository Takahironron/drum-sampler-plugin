#!/usr/bin/env python3
"""採譜モデル（小さな CRNN）を学習し、ONNX に書き出す。

2 つの学習データを選べる。

合成データ（道具立ての確認用。実曲の精度は出ない）::

    python train_transcriber.py --steps 600 --out models/crnn_synth.onnx

E-GMD（実データ。CC BY 4.0。GPU があれば自動で使う）::

    python train_transcriber.py --egmd D:\\data\\e-gmd-v1.0.0 --bleed-dir data\\stems --epochs 8 --out models/crnn_egmd_v1.onnx

- `--bleed-dir` にドラム以外のステムがあるフォルダを渡すと、それを混ぜて「分離の残り」を模す（ドラム系の名前のファイルは自動で除く）。
  CD 曲のステムを混ぜたモデルは評価用に限る（製品のモデルには権利の明確な音だけを使う。R3）。
- 出力: `<out>.onnx` と、特徴量の設定・種類・しきい値を書いた `<out>.json`。チェックポイント `<out>.pt` も毎エポック書く。
  エポックごとの検証の結果は `<out>.log.txt` に残る。
- 途中で止まったら（PC の再起動など）: 同じコマンドの終わりに `--resume` を付けると、最後に終わったエポックの次から続ける
  （`<out>.resume.pt`。学習が終わると消える）。できる重みは、止めずに走らせたときと同じ（CPU で確かめた。GPU の計算は、もともと最後の桁が揺れる）。
微調整（実ステムの疑似ラベル。評価用ステムに合わせる。leave-one-out で曲ごとに前後を測る）::

    python train_transcriber.py --finetune-stems data\\stems --init-from models/crnn_egmd_v5.pt --holdout all --egmd D:\\data\\e-gmd-v1.0.0 --out models/crnn_ft_v5.onnx

- 検証: E-GMD の validation 分割から `--val-tracks` 本（先頭 `--val-seconds` 秒）で種類ごとの F 値を出し、しきい値 0.3〜0.95 のうち
  種類ごとに F が最も高いものを選んで ONNX の設定（`thresholds`）に書く。M0-1（kick/snare/hihat の F の平均）が最良のエポックを残す。
- 特徴量と形: 64 メル帯域、周波数方向の縮小 2 回（v3 で 96 メル・縮小 1 回を試したが効かなかった）。v4 から、対数メルの時間差分を
  2 つ目のチャンネルとしてモデルの中で作る（小さい打の立ち上がりを拾う）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drumeval import Hit, transcription_scores  # noqa: E402
from drumeval.align import EGMD_HEAD_RAMP_SEC  # noqa: E402
from drumeval.augment import augment_meta  # noqa: E402
from drumeval.egmd import AUGMENTERS  # noqa: E402
from drumeval.features import THRESHOLD_GRID, FeatureConfig, frame_targets, log_mel, pick_hits  # noqa: E402
from drumeval.labels import M0_CLASSES  # noqa: E402
from drumeval.synth import render  # noqa: E402

THRESHOLDS = THRESHOLD_GRID  # 0.3〜0.95（v6 までは 0.3〜0.8。v6 は 5 種類とも上限の 0.8 を選んだ）


# ---------------------------------------------------------------------------
# 合成データ
# ---------------------------------------------------------------------------

from drumeval.synth import random_pattern  # noqa: E402


def make_example(rng: np.random.Generator, cfg: FeatureConfig, classes: tuple[str, ...], seconds: float = 6.0):
    hits = random_pattern(rng, seconds, five_classes=len(classes) > 3)
    x = render(hits, sr=cfg.sr, duration=seconds, bleed=float(rng.uniform(0, 0.5)),
               reverb_tail=float(rng.choice([0.0, rng.uniform(0.1, 0.6)])), seed=int(rng.integers(1 << 30)),
               variation=float(rng.uniform(0.3, 1.0)))
    x = x * 10 ** (rng.uniform(-12, 0) / 20)
    feat = log_mel(x, cfg)
    return feat, frame_targets(hits, feat.shape[0], cfg, classes), hits


def make_batch(rng: np.random.Generator, cfg: FeatureConfig, classes: tuple[str, ...], batch: int, seconds: float):
    feats, ys = [], []
    for _ in range(batch):
        f, y, _ = make_example(rng, cfg, classes, seconds)
        feats.append(f)
        ys.append(y)
    t = min(f.shape[0] for f in feats)
    return np.stack([f[:t] for f in feats]), np.stack([y[:t] for y in ys])


# ---------------------------------------------------------------------------
# 評価と書き出し（合成・E-GMD 共通）
# ---------------------------------------------------------------------------

def best_thresholds(scores: dict, classes: tuple[str, ...]) -> dict[str, float]:
    """しきい値ごとの結果から、種類ごとに F が最大のしきい値を選ぶ。"""
    return {c: float(max(scores, key=lambda k: scores[k][c])) for c in classes}


def score_with_thresholds(predict, examples, cfg: FeatureConfig, classes: tuple[str, ...], thr: dict[str, float]) -> dict:
    """種類別のしきい値で採点する。"""
    per_class = {c: [] for c in classes}
    for feat, hits in examples:
        est = pick_hits(predict(feat), cfg, classes, thr)
        s = transcription_scores(hits, est, classes)
        for c in classes:
            per_class[c].append(s[c].f_measure)
    f = {c: float(np.mean(v)) for c, v in per_class.items()}
    f["m0_1"] = float(np.mean([f[c] for c in M0_CLASSES if c in f]))
    return f


def score_examples(predict, examples: list[tuple[np.ndarray, list[Hit]]], cfg: FeatureConfig, classes: tuple[str, ...],
                   thresholds: tuple[float, ...] = THRESHOLDS) -> dict:
    """examples: [(対数メル, 正解の打点)]。しきい値ごとに種類別の F と M0-1 を返す。"""
    probs = [predict(feat) for feat, _ in examples]
    out: dict = {}
    for thr in thresholds:
        per_class = {c: [] for c in classes}
        for prob, (_, hits) in zip(probs, examples):
            est = pick_hits(prob, cfg, classes, thr)
            s = transcription_scores(hits, est, classes)
            for c in classes:
                per_class[c].append(s[c].f_measure)
        f = {c: float(np.mean(v)) for c, v in per_class.items()}
        f["m0_1"] = float(np.mean([f[c] for c in M0_CLASSES if c in f]))
        out[thr] = f
    return out


def format_scores(scores: dict, classes: tuple[str, ...]) -> str:
    lines = []
    for thr, f in scores.items():
        lines.append(f"  thr {thr:g}: " + " ".join(f"{c} {f[c]:.3f}" for c in classes) + f"  M0-1 {f['m0_1']:.3f}")
    return "\n".join(lines)


def export_onnx(model, cfg: FeatureConfig, classes: tuple[str, ...], out: Path, threshold: float | dict[str, float], meta_extra: dict) -> Path:
    """モデルを ONNX と json に書き出す。**渡したモデルは、動かさない**（写しを CPU に移して書き出す）。

    2026-12-31 まで、渡したモデルそのものを CPU に移していて、EMA の重みを書き出した後、GPU に戻していなかった ＝ 途中のエポックで EMA が
    最良になると、次のエポックの最初の更新（CPU の EMA と、GPU の重みを足す所）で、学習が止まる形だった（v6 までの学習では、たまたま、起きていない）。
    """
    import copy

    import torch

    from drumeval.infer import import_onnxruntime

    ort = import_onnxruntime()

    out.parent.mkdir(parents=True, exist_ok=True)
    model_cpu = copy.deepcopy(model).to("cpu").eval()
    dummy = torch.zeros(1, 200, cfg.n_mels)
    torch.onnx.export(model_cpu, dummy, str(out), input_names=["log_mel"], output_names=["prob"],
                      dynamic_axes={"log_mel": {0: "batch", 1: "frames"}, "prob": {0: "batch", 1: "frames"}},
                      opset_version=17, dynamo=False)
    meta = {"features": cfg.__dict__, "classes": list(classes)} | meta_extra
    if isinstance(threshold, dict):
        meta["thresholds"] = threshold
        meta["threshold"] = float(np.mean(list(threshold.values())))
    else:
        meta["threshold"] = threshold
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    # PyTorch と ONNX Runtime の出力が同じことを確かめる
    feat = np.random.default_rng(0).standard_normal((1, 300, cfg.n_mels)).astype(np.float32)
    with torch.no_grad():
        p_torch = model_cpu(torch.from_numpy(feat))[0].numpy()
    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    p_ort = sess.run(None, {"log_mel": feat})[0][0]
    print(f"ONNX 書き出し: {out}（{out.stat().st_size / 1024:.0f} KB）  torch と ORT の最大差 {float(np.max(np.abs(p_torch - p_ort))):.2e}")
    return out


def pick_device(name: str) -> str:
    import torch

    if name != "auto":
        return name
    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------------------
# 学習（合成）
# ---------------------------------------------------------------------------

def train_synthetic(args) -> int:
    import torch
    import torch.nn.functional as F

    from drumeval.model import DrumCRNN

    classes = M0_CLASSES
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    cfg = FeatureConfig(n_mels=64)
    device = pick_device(args.device)
    model = DrumCRNN(cfg.n_mels, len(classes), hidden=args.hidden, pools=2).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)
    pos_weight = torch.tensor([8.0] * len(classes), device=device)

    def predict(feat: np.ndarray) -> np.ndarray:
        model.eval()
        with torch.no_grad():
            p = model(torch.from_numpy(feat[None]).to(device))[0].cpu().numpy()
        model.train()
        return p

    t_start = time.time()
    for step in range(1, args.steps + 1):
        feat, y = make_batch(rng, cfg, classes, args.batch, args.seconds)
        xb, yb = torch.from_numpy(feat).to(device), torch.from_numpy(y).to(device)
        prob = model(xb)
        loss = F.binary_cross_entropy(prob, yb, weight=1.0 + (pos_weight - 1.0) * yb)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % args.eval_every == 0 or step == args.steps:
            ev_rng = np.random.default_rng(1000 + step)
            examples = [(f, h) for f, _, h in (make_example(ev_rng, cfg, classes, 8.0) for _ in range(8))]
            sc = score_examples(predict, examples, cfg, classes, (0.5,))[0.5]
            print(f"step {step:5d}  loss {loss.item():.4f}  F kick {sc['kick']:.3f} snare {sc['snare']:.3f} hihat {sc['hihat']:.3f}  M0-1 {sc['m0_1']:.3f}  ({time.time() - t_start:.0f}s)", flush=True)

    export_onnx(model, cfg, classes, Path(args.out), 0.5, {"trained_on": "synthetic (drumeval.synth)", "steps": args.steps, "seed": args.seed})
    return 0


# ---------------------------------------------------------------------------
# 学習（E-GMD）
# ---------------------------------------------------------------------------

def load_eval_examples(tracks, cfg: FeatureConfig, seconds: float) -> list[tuple[np.ndarray, list[Hit]]]:
    from drumeval.egmd import load_audio, track_hits

    examples = []
    for tr in tracks:
        x = load_audio(tr.audio, cfg.sr, 0.0, seconds)
        hits = [h for h in track_hits(tr) if h.time < x.size / cfg.sr]  # 正解のずれ（label_offsets.csv）を直した時刻
        examples.append((log_mel(x, cfg), hits))
    return examples


def chunk_loader(dataset, batch: int, workers: int, context: str | None = None):
    """学習の区間を配る DataLoader。**ワーカーは、エポックごとに作り直す**（`persistent_workers` を使わない）。

    区間の位置と増強は、データセットの `set_epoch` の番号で決まる。ワーカーは、作られたときのデータセットの写しを持つので、
    使い回すと、後から変えた番号が届かない。どのエポックも、最初のエポックと同じ区間・同じ増強になる
    （2026-12-23 に見つけた。v6 までの学習は、この状態だった ＝ モデルの json に `new_chunks_each_epoch` が無い）。
    作り直すと、エポックの初めに、ワーカーの立ち上げ（と、生音のキットの読み込み）の分だけ待つ。
    `context` は、テストが Windows と同じ始め方（spawn）を試すためのもの。
    """
    from torch.utils.data import DataLoader

    return DataLoader(dataset, batch_size=batch, shuffle=True, num_workers=workers, drop_last=True,
                      multiprocessing_context=context if workers > 0 else None)


# 続きから始めるとき（`--resume`）に、違っていてもよい引数（結果に効かないものと、フォルダの場所。中身は `resume_signature` で見る）
RESUME_FREE_ARGS = ("out", "workers", "device", "resume", "egmd", "bleed_dir", "sample_kits")


def resume_signature(args, cfg: FeatureConfig, train, val, bleed: list[Path], sample_kit_names: list[str]) -> dict[str, str]:
    """途中の学習が、いまの条件の続きかを見分ける印: 引数、学習と検証のトラック（順も）と正解の時刻の直し、にじみの音、キット、対数メル。"""
    import hashlib

    def digest(lines) -> str:
        return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()[:16]

    return {**{"--" + k.replace("_", "-"): str(v) for k, v in vars(args).items() if k not in RESUME_FREE_ARGS},
            "学習のトラック": f"{len(train)} 本 {digest(f'{t.key} {t.offset:.6f}' for t in train)}",
            "検証のトラック": f"{len(val)} 本 {digest(f'{t.key} {t.offset:.6f}' for t in val)}",
            "にじみの音": f"{len(bleed)} 本 {digest(b.name for b in bleed)}",
            "生音のキット": "、".join(sample_kit_names),
            "対数メル": json.dumps(cfg.__dict__, sort_keys=True)}


def code_digest() -> str:
    """学習の道具のコード（このファイルと drumeval）の印。学習の途中で変わったことに、気付くため。

    Windows では、エポックごとに作り直すワーカーが、コードをファイルから読み直す（spawn）＝ 学習中に `git pull` すると、次のエポックから、
    区間の作り方や増強が、新しいコードになる（黙って、条件の混ざった学習になる）。読めないとき（入れ替わっている最中など）は "" ＝ 変わった扱い。
    """
    import hashlib

    here = Path(__file__).resolve().parent
    try:
        return hashlib.sha256(b"".join(p.read_bytes() for p in [Path(__file__), *sorted((here / "drumeval").glob("*.py"))])).hexdigest()[:16]
    except OSError:
        return ""


def save_resume(path: Path, state: dict) -> str:
    """続きから始めるためのファイルを書く。書き終えてから置き換える（書いている途中で止まっても、前のエポックのものが残る）。

    書けなければ、理由を返す（学習は止めない ＝ 一晩の学習を、続きのファイルのために失わない）。書けたら ""。
    """
    import os

    import torch

    tmp = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    except Exception as e:  # noqa: BLE001（ディスクがいっぱい、ほかのプログラムが開いている、など）
        return f"{type(e).__name__}: {e}"
    return ""


def load_resume(path: Path, signature: dict[str, str]) -> tuple[dict | None, str]:
    """途中の学習を読む。返すのは（状態、続けられない理由）。条件が違えば、読まない。"""
    import torch

    if not path.is_file():
        return None, f"途中の学習が見つからない: {path}（1 つ目のエポックが終わる前に止まったか、もう終わっている）"
    try:
        state = torch.load(str(path), map_location="cpu")
        old = state["signature"]
    except Exception as e:  # noqa: BLE001（壊れたファイル）
        return None, f"途中の学習を読めない: {path}（{type(e).__name__}: {e}）"
    diff = [f"{k}: {old.get(k, '（無い）')} → {signature.get(k, '（無い）')}" for k in {**old, **signature} if old.get(k) != signature.get(k)]
    if diff:
        return None, "途中の学習と、いまの条件が違うので、続きから始められない（最初から始めるなら、--resume を外す）:\n  " + "\n  ".join(diff)
    return state, ""


def train_egmd(args) -> int:
    import torch
    import torch.nn.functional as F

    from drumeval.egmd import CLASSES5, EGMDChunks, collect_bleed_files, read_index
    from drumeval.model import DrumCRNN

    classes = CLASSES5
    # 一晩かかる学習なので、おかしい設定は、始める前に止める
    if not args.log_scale > 0:
        print(f"--log-scale は 0 より大きい値にする: {args.log_scale}", file=sys.stderr)
        return 1
    if args.sample_kits and not (0.0 <= args.sample_kit_ratio and args.synthetic_ratio + args.sample_kit_ratio <= 1.0):
        print(f"--sample-kit-ratio は 0 以上で、--synthetic-ratio との和を 1 以下にする: {args.sample_kit_ratio} ＋ {args.synthetic_ratio}", file=sys.stderr)
        return 1
    cfg = FeatureConfig(n_mels=args.n_mels, log_scale=args.log_scale)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = pick_device(args.device)

    tracks = read_index(args.egmd, use_offsets=not args.no_label_offsets)
    # 正解の時刻が確かでないトラック（ずれの一覧を、同じ演奏・同じ録音のまとまりの中で突き合わせた結果。drumeval.egmd.check_offsets）は使わない
    excluded = [t for t in tracks if t.offset_note and t.split in ("train", "validation")]
    tracks = [t for t in tracks if not t.offset_note]
    train = [t for t in tracks if t.split == "train"]
    val = [t for t in tracks if t.split == "validation"] or [t for t in tracks if t.split == "test"]
    if not train:
        print("E-GMD の train 分割が見つからない", file=sys.stderr)
        return 1
    rng.shuffle(train)  # type: ignore[arg-type]
    if args.max_tracks and len(train) > args.max_tracks:
        train = train[: args.max_tracks]
    rng.shuffle(val)  # type: ignore[arg-type]
    val = val[: args.val_tracks]
    # E-GMD の正解の MIDI は、ファイルごとに音とずれていることがある（egmd_offsets.py が測って label_offsets.csv に書く）。
    # 学習と検証に使うトラックを全部測ってあることを確かめる。一覧が途中まで（例: test 分割だけ）だと、測っていないトラックは
    # ずれたままのラベルで学習してしまう（一晩かかる学習なので、始める前に止める）
    n_shifted = sum(1 for t in train + val if abs(t.offset) >= 0.005)
    if args.no_label_offsets:
        print("正解の時刻のずれの補正: しない（--no-label-offsets）", flush=True)
    else:
        from drumeval.egmd import find_index_csv, read_offsets

        measured = read_offsets(find_index_csv(args.egmd).parent)
        missing = sum(1 for t in train + val if t.key not in measured)
        if missing:
            print(f"学習と検証に使う {len(train) + len(val)} 本のうち {missing} 本は、正解の時刻のずれをまだ測っていない（label_offsets.csv に無い）。\n"
                  "先に python analysis/egmd_offsets.py <E-GMD のフォルダ> を最後まで走らせる（途中まで測ってあれば、続きから測る）。\n"
                  "直さずに学習するなら --no-label-offsets を付ける（v5 まではこの状態）。", file=sys.stderr)
            return 1
        print(f"正解の時刻のずれの補正: 学習と検証の {len(train) + len(val)} 本のうち {n_shifted} 本を 5 ms 以上直す（label_offsets.csv）", flush=True)
    if excluded:
        reasons: dict[str, int] = {}
        for t in excluded:
            reasons[t.offset_note] = reasons.get(t.offset_note, 0) + 1
        print(f"正解の時刻が確かでないので使わない: train と検証の分割の {len(excluded)} 本（"
              + "、".join(f"{k} {v}" for k, v in sorted(reasons.items(), key=lambda kv: -kv[1])) + "）", flush=True)
    bleed = collect_bleed_files(args.bleed_dir) if args.bleed_dir else []
    kits = sorted({t.kit for t in train})
    print(f"E-GMD: 学習 {len(train)} 本（キット {len(kits)} 種）、検証 {len(val)} 本、にじみ用の音声 {len(bleed)} 本、device={device}", flush=True)
    # 生音のキット（1 打ずつ録った音。`drumeval.samplekit`）で、E-GMD の演奏を鳴らした区間を混ぜる
    sample_kit_names: list[str] = []
    if args.sample_kits:
        from drumeval.samplekit import kit_names

        held = [k.strip() for k in (args.sample_kit_holdout or "").split(",") if k.strip()]
        found = kit_names(args.sample_kits)
        unknown = [k for k in held if k not in found]
        if unknown or not found:
            print(f"--sample-kits に、キットが見つからない: {args.sample_kits}（見つかったキット: {found}、--sample-kit-holdout に無い名前: {unknown}）\n"
                  "  先に python analysis/fetch_stemgmd_single_hits.py を走らせる", file=sys.stderr)
            return 1
        sample_kit_names = [k for k in found if k not in held]
        print(f"生音のキット: {len(sample_kit_names)} 種（{'、'.join(sample_kit_names)}）を、区間の {args.sample_kit_ratio:g} に使う"
              + (f"。使わないキット: {'、'.join(held)}" if held else ""), flush=True)

    ds = EGMDChunks(train, cfg, chunk_sec=args.seconds, chunks_per_track=args.chunks_per_track, bleed_files=bleed,
                    do_augment=not args.no_augment, classes=classes, seed=args.seed, synthetic_ratio=args.synthetic_ratio,
                    augmenter=args.augment, sample_kits=args.sample_kits if sample_kit_names else None,
                    sample_kit_ratio=args.sample_kit_ratio if sample_kit_names else 0.0, sample_kit_names=sample_kit_names or None)
    dl = chunk_loader(ds, args.batch, args.workers)
    model = DrumCRNN(cfg.n_mels, len(classes), hidden=args.hidden, pools=args.pools, delta=not args.no_delta, layers=args.layers).to(device)
    init_note = ""
    if args.init_from:
        # 前のモデルの重みから続ける（対数メルの設定とモデルの形が同じときだけ）
        ck0 = torch.load(str(args.init_from), map_location=device)
        if FeatureConfig(**ck0["features"]) != cfg or tuple(ck0["classes"]) != tuple(classes):
            print(f"--init-from のモデルは、対数メルの設定か種類が違うので、続きから学習できない: {ck0['features']}、{ck0['classes']}\n"
                  f"  いまの設定: {cfg.__dict__}、{list(classes)}", file=sys.stderr)
            return 1
        weights0 = ck0.get("weights", "raw") if args.init_weights == "auto" else args.init_weights
        model.load_state_dict(ck0["ema_state_dict"] if weights0 == "ema" and "ema_state_dict" in ck0 else ck0["state_dict"])
        init_note = f"、初期値 {Path(args.init_from).name}（{weights0}）"
        print(f"初期値: {args.init_from}（{weights0} の重み、エポック {ck0.get('epoch')}）", flush=True)
    # 重みの移動平均（EMA）。エポック間の揺れを抑え、検証と test の差を小さくする
    import copy

    ema = copy.deepcopy(model).eval()
    for p_ in ema.parameters():
        p_.requires_grad_(False)
    ema_decay = args.ema

    def update_ema() -> None:
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.mul_(ema_decay).add_(pm.detach(), alpha=1.0 - ema_decay)
            for be, bm in zip(ema.buffers(), model.buffers()):
                be.copy_(bm)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = max(len(dl) * args.epochs, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.1)
    # 打点のフレームは少ないので重みを付ける。ハイハットとスネアは小さい打の取りこぼしが多いので重く、シンバルは誤検出が多いので軽く
    pos_weight = torch.tensor([6.0, 8.0, 8.0, 8.0, 4.0][: len(classes)], device=device)

    def make_predict(net):
        def predict(feat: np.ndarray) -> np.ndarray:
            net.eval()
            with torch.no_grad():
                p = net(torch.from_numpy(feat[None]).to(device))[0].cpu().numpy()
            return p
        return predict

    predict_raw = make_predict(model)
    predict_ema = make_predict(ema)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".log.txt")
    # 途中で止まった学習の続き（エポックの終わりごとに書く。学習が終わったら消す）
    resume_path = out.with_suffix(".resume.pt")
    signature = resume_signature(args, cfg, train, val, bleed, sample_kit_names)
    resumed = None
    if args.resume:
        resumed, why = load_resume(resume_path, signature)
        if resumed is None:
            print(why, file=sys.stderr)
            return 1
        model.load_state_dict(resumed["model"])
        ema.load_state_dict(resumed["ema"])
        opt.load_state_dict(resumed["opt"])
        sched.load_state_dict(resumed["sched"])
    elif resume_path.is_file():
        old, _ = load_resume(resume_path, signature)
        if old:
            print(f"途中までの学習がある（エポック {old['epoch']}/{args.epochs} まで）: {resume_path}\n"
                  "  続きから始めるなら、いま止めて、同じコマンドに --resume を付ける。このままなら、最初から始める", flush=True)
    header = (f"E-GMD: 学習 {len(train)} 本（キット {len(kits)} 種）、検証 {len(val)} 本、にじみ用の音声 {len(bleed)} 本、"
                        f"合成の混ぜ込み {args.synthetic_ratio:g}、hidden {args.hidden}、layers {args.layers}、n_mels {args.n_mels}、pools {args.pools}、"
                        f"delta {not args.no_delta}、EMA {args.ema}、batch {args.batch}、epochs {args.epochs}、lr {args.lr}、"
                        f"増強 {'なし' if args.no_augment else args.augment}、対数メルの log_scale {cfg.log_scale:g}、区間 {args.seconds:g} 秒、"
                        f"生音のキット {len(sample_kit_names)} 種 × {args.sample_kit_ratio if sample_kit_names else 0:g}{init_note}\n")
    # 続きからのときは、ログも、そのエポックまでのものに戻す（--resume を付け忘れて始め直した後だと、前のログは消えている）
    log_path.write_text(header if resumed is None else resumed["log"], encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    print("検証データを読む...", flush=True)
    val_examples = load_eval_examples(val, cfg, args.val_seconds)
    best_m0, best_thr = -1.0, 0.5
    t_start = time.time()
    step, first_epoch = 0, 1
    if resumed is not None:
        best_m0, best_thr, step, first_epoch = resumed["best_m0"], resumed["best_thr"], resumed["step"], resumed["epoch"] + 1
        t_start -= resumed["elapsed"]
        log(f"続きから: エポック {first_epoch}/{args.epochs} から（{resume_path.name}。ここまでの最良の検証 M0-1 {best_m0:.3f}）")
        torch.set_rng_state(resumed["rng"])  # 区間を配る順と、dropout。止めずに走らせたときと同じにする
        if device.startswith("cuda") and resumed["cuda_rng"]:
            torch.cuda.set_rng_state_all(resumed["cuda_rng"])
    code = code_digest()
    if resumed is not None and resumed.get("code") != code:
        log("注意: 学習の道具のコードが、止まる前と変わっている（続きは、新しいコードで走る）")
    for epoch in range(first_epoch, args.epochs + 1):
        if code != code_digest():
            code = code_digest()
            log(f"注意: 学習の途中で、道具のコードが変わった（git pull？）。エポック {epoch} から、新しいコードが混ざりうる")
        ds.set_epoch(epoch)
        model.train()
        losses = []
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            prob = model(xb)
            loss = F.binary_cross_entropy(prob, yb, weight=1.0 + (pos_weight - 1.0) * yb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            update_ema()
            losses.append(loss.item())
            step += 1
            if step % 50 == 0:
                print(f"  epoch {epoch} step {step}/{total_steps}  loss {np.mean(losses[-50:]):.4f}  ({time.time() - t_start:.0f}s)", flush=True)
        # 生の重みと EMA の重みの両方を検証し、良い方を残す
        cands = {}
        for name, pred in (("raw", predict_raw), ("ema", predict_ema)):
            scores = score_examples(pred, val_examples, cfg, classes)
            thr_by_class = best_thresholds(scores, classes)
            f_best = score_with_thresholds(pred, val_examples, cfg, classes, thr_by_class)
            cands[name] = (scores, thr_by_class, f_best)
        model.train()
        best_name = max(cands, key=lambda k: cands[k][2]["m0_1"])
        scores, thr_by_class, f_best = cands[best_name]
        log(f"epoch {epoch}  loss {np.mean(losses):.4f}  検証（{len(val_examples)} 本 × {args.val_seconds:.0f} 秒）  ({time.time() - t_start:.0f}s):\n{format_scores(scores, classes)}\n"
            f"  種類別のしきい値 {thr_by_class}: " + " ".join(f"{c} {f_best[c]:.3f}" for c in classes) + f"  M0-1 {f_best['m0_1']:.3f}"
            f"（raw {cands['raw'][2]['m0_1']:.3f} / ema {cands['ema'][2]['m0_1']:.3f} → {best_name}）")
        ckpt = {"state_dict": model.state_dict(), "ema_state_dict": ema.state_dict(), "hidden": args.hidden, "layers": args.layers, "pools": args.pools,
                "delta": not args.no_delta, "classes": classes, "features": cfg.__dict__, "epoch": epoch, "weights": best_name, "thresholds": thr_by_class}
        torch.save(ckpt, out.with_suffix(".pt"))  # 最終エポック
        if f_best["m0_1"] > best_m0:
            best_m0, best_thr = f_best["m0_1"], thr_by_class
            chosen = ema if best_name == "ema" else model
            torch.save(ckpt, out.with_suffix(".best.pt"))  # 最良エポック（ONNX と同じ重み。微調整の初期値に使う）
            export_onnx(chosen, cfg, classes, out, best_thr,
                        {"trained_on": "E-GMD (CC BY 4.0)" + (f" + synthetic {args.synthetic_ratio:g}" if args.synthetic_ratio else "")
                                       + (f" + StemGMD single hits (CC BY 4.0) {args.sample_kit_ratio:g}" if sample_kit_names else ""),
                         "epochs": epoch, "train_tracks": len(train), "kits": len(kits), "hidden": args.hidden, "layers": args.layers, "pools": args.pools,
                         "delta": not args.no_delta, "weights": best_name, "ema": args.ema,
                         "bleed_files": len(bleed), "bleed_dir": str(args.bleed_dir or ""),  # にじみに使った音の出どころ（製品に入れるモデルは権利の明確な音だけ。R3）
                         "label_offsets_corrected": n_shifted,  # 正解の時刻のずれを直したトラックの数（0 なら直していない。v5 までは 0）
                         "label_offsets_excluded": len(excluded),  # 正解の時刻が確かでないので使わなかった、train と検証の分割のトラックの数
                         # 音の頭の打の正解の読み方: 最初の打からこの長さの間で、ずれが 0 から全部まで付く（`align.shifted_time`。v6 までは、全部の打に足した ＝ この項目が無い）
                         "label_head_ramp_ms": round(EGMD_HEAD_RAMP_SEC * 1000.0, 3),
                         "egmd_note_map": "54=hihat, 56=cymbal",  # E-GMD のタンバリン（54）とカウベル（56）も正解に数えた（v5 までは数えていない）
                         # 増強の版（v6 までは、この項目が無い ＝ "v6" と同じ）。v7 は、圧縮・リミッターと、最大値を決まった範囲にそろえる（`drumeval.augment`）
                         "augment": "none" if args.no_augment else args.augment,
                         # エポックごとに、区間の位置と増強が変わる（`chunk_loader`。v6 までは、ワーカーにエポックの番号が届かず、どのエポックも同じ区間だった ＝ この項目が無い）
                         "new_chunks_each_epoch": True,
                         **(augment_meta(args.augment) if args.augment in ("v7", "v7sep") and not args.no_augment else {}),
                         **({"init_from": Path(args.init_from).name} if args.init_from else {}),
                         # 生音のキットで鳴らした区間（StemGMD の 1 打ずつの音、CC BY 4.0）。使ったキットの名前と、区間に占める割合
                         **({"sample_kits": sample_kit_names, "sample_kit_ratio": args.sample_kit_ratio} if sample_kit_names else {}),
                         "val_m0_1": best_m0, "val_scores": {str(k): v for k, v in scores.items()}, "seed": args.seed})
        why = save_resume(resume_path, {"signature": signature, "code": code, "epoch": epoch, "step": step, "best_m0": float(best_m0), "best_thr": best_thr,
                                        "elapsed": time.time() - t_start, "log": log_path.read_text(encoding="utf-8"),
                                        "model": model.state_dict(), "ema": ema.state_dict(),
                                        "opt": opt.state_dict(), "sched": sched.state_dict(), "rng": torch.get_rng_state(),
                                        "cuda_rng": torch.cuda.get_rng_state_all() if device.startswith("cuda") else []})
        if why:
            print(f"  続きから始めるためのファイルを書けない（学習は続ける）: {resume_path}（{why}）", flush=True)
    log(f"終了。最良の検証 M0-1 {best_m0:.3f}（しきい値 {best_thr}）。モデル: {out}。ログ: {log_path}")
    try:
        resume_path.unlink(missing_ok=True)
    except OSError as e:
        print(f"途中の学習のファイルを消せない（消してよい）: {resume_path}（{e}）", flush=True)
    return 0


# ---------------------------------------------------------------------------
# 微調整（実ステムの疑似ラベル、leave-one-out）
# ---------------------------------------------------------------------------

def load_checkpoint(path: str | Path, device: str, weights: str = "auto"):
    """`train_egmd` のチェックポイント（.pt / .best.pt）からモデルを作る。`weights`: raw / ema / auto（学習時に選ばれた方。無ければ raw）。"""
    import torch

    from drumeval.model import DrumCRNN

    ck = torch.load(str(path), map_location=device)
    cfg = FeatureConfig(**ck["features"])
    classes = tuple(ck["classes"])
    model = DrumCRNN(cfg.n_mels, len(classes), hidden=ck["hidden"], pools=ck.get("pools", 2), delta=ck.get("delta", True), layers=ck.get("layers", 1))
    if weights == "auto":
        weights = ck.get("weights", "raw")
    model.load_state_dict(ck["ema_state_dict"] if weights == "ema" and "ema_state_dict" in ck else ck["state_dict"])
    return model.to(device), cfg, classes, ck, weights


def score_songs(predict, songs, feats, cfg: FeatureConfig, classes: tuple[str, ...], thresholds=THRESHOLDS) -> dict:
    """曲ごとの採点。種類 c の F は、c のラベルがある曲だけで平均する（ラベルの無い種類は None）。
    返り値: {しきい値: {種類: F か None, "m0_1": …}}。しきい値は種類ごとに別でもよい（辞書）。"""
    probs = [predict(f) for f in feats]
    out: dict = {}
    for thr in thresholds:
        per_class: dict[str, list[float]] = {c: [] for c in classes}
        for prob, song in zip(probs, songs):
            est = pick_hits(prob, cfg, classes, thr)
            sc = transcription_scores(song.hits, est, classes)
            for c in classes:
                if c in song.labeled:
                    per_class[c].append(sc[c].f_measure)
        f = {c: (float(np.mean(v)) if v else None) for c, v in per_class.items()}
        m0 = [f[c] for c in M0_CLASSES if f.get(c) is not None]
        f["m0_1"] = float(np.mean(m0)) if m0 else None
        out[thr if not isinstance(thr, dict) else "by_class"] = f
    return out


def score_at(predict, songs, feats, cfg: FeatureConfig, classes: tuple[str, ...], thr: float | dict[str, float]) -> dict:
    """1 つのしきい値（1 つの値か種類別の辞書）での曲ごとの採点。"""
    return next(iter(score_songs(predict, songs, feats, cfg, classes, (thr,)).values()))


def pick_thresholds(scores: dict, classes: tuple[str, ...], fallback: dict[str, float] | float) -> dict[str, float]:
    """種類ごとに F が最大のしきい値。ラベルの無い種類は `fallback`（チェックポイントのしきい値）。"""
    out = {}
    for c in classes:
        cands = [(scores[t][c], t) for t in scores if scores[t][c] is not None]
        if cands:
            out[c] = float(max(cands)[1])
        else:
            out[c] = float(fallback.get(c, 0.5)) if isinstance(fallback, dict) else float(fallback)
    return out


def _fmt_f(f: dict | None, classes=M0_CLASSES) -> str:
    if not f:
        return "-"
    return " ".join(f"{c} {f[c]:.3f}" if f.get(c) is not None else f"{c} -" for c in classes) + (f"  M0-1 {f['m0_1']:.3f}" if f.get("m0_1") is not None else "")


class _WithMask:
    """E-GMD の区間に「全種類ラベルあり」のマスクを付ける（`StemChunks` と同じ形にする）。"""

    def __init__(self, ds, n_classes: int):
        import torch

        self.ds = ds
        self.mask = torch.ones(n_classes)

    def set_epoch(self, epoch: int) -> None:
        self.ds.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int):
        feat, y = self.ds[i]
        return feat, y, self.mask


def finetune_one(args, songs, holdout_id: str | None, egmd_train, egmd_val, bleed, device: str, log) -> dict:
    """`holdout_id` 以外の曲で微調整し、`holdout_id` で前後を測る。返り値: 前後の採点と出力先。"""
    import torch
    import torch.nn.functional as F
    from torch.utils.data import ConcatDataset

    from drumeval.egmd import EGMDChunks, estimate_offset, load_audio
    from drumeval.stems import StemChunks, song_examples

    train_songs = [s for s in songs if s.song_id != holdout_id]
    hold_songs = [s for s in songs if s.song_id == holdout_id]
    model, cfg, classes, ck, weights = load_checkpoint(args.init_from, device, args.init_weights)
    ck_thr = ck.get("thresholds")
    if ck_thr is None:  # 古いチェックポイント（v5 まで）はしきい値を持たないので、横の json（ONNX の設定）から取る
        meta_path = Path(args.init_from).with_name(Path(args.init_from).name.split(".")[0] + ".json")  # crnn_egmd_v5.best.pt → crnn_egmd_v5.json
        if meta_path.exists():
            ck_thr = json.loads(meta_path.read_text(encoding="utf-8")).get("thresholds")
    ck_thr = ck_thr or 0.5
    torch.manual_seed(args.seed)

    train_feats = [f for f, _ in song_examples(train_songs, cfg)]
    hold_feats = [f for f, _ in song_examples(hold_songs, cfg)]

    def make_predict(net):
        def predict(feat: np.ndarray) -> np.ndarray:
            net.eval()
            with torch.no_grad():
                p = net(torch.from_numpy(feat[None]).to(device))[0].cpu().numpy()
            net.train()
            return p
        return predict

    predict = make_predict(model)

    def evaluate() -> dict:
        sc_train = score_songs(predict, train_songs, train_feats, cfg, classes)
        thr = pick_thresholds(sc_train, classes, ck_thr)
        r = {"thresholds": thr, "train": score_at(predict, train_songs, train_feats, cfg, classes, thr)}
        if hold_songs:
            r["holdout"] = score_at(predict, hold_songs, hold_feats, cfg, classes, thr)
            r["holdout_ckpt_thr"] = score_at(predict, hold_songs, hold_feats, cfg, classes, ck_thr)
        if egmd_val:
            r["egmd"] = score_with_thresholds(predict, egmd_val, cfg, classes, thr)
            r["egmd_ckpt_thr"] = score_with_thresholds(predict, egmd_val, cfg, classes, ck_thr)  # 初期値のしきい値（しきい値の違いと忘れ具合を分ける）
        return r

    tag = holdout_id or "all"
    log(f"[{tag}] 学習 {len(train_songs)} 曲（{', '.join(s.song_id for s in train_songs)}）"
        + (f"、評価 {holdout_id}" if holdout_id else "、評価は学習した曲（当てはまりだけ）")
        + f"、初期値 {Path(args.init_from).name}（{weights}）、E-GMD の混ぜ込み {len(egmd_train)} 本、device={device}")
    # ラベルと音声のずれの見積もり（分離ツールのパートの打点検出が遅れていないか）
    offs = []
    for s_ in train_songs[:10]:
        x = load_audio(s_.audio, cfg.sr, s_.start, min(s_.seconds, 30.0))
        offs.append(f"{s_.song_id} {estimate_offset(x, cfg.sr, [h for h in s_.hits if h.time < x.size / cfg.sr], cfg) * 1000:+.0f} ms")
    log(f"[{tag}] ラベルのずれの見積もり（正なら音声が遅い）: " + ", ".join(offs))
    before = evaluate()
    log(f"[{tag}] 前: 学習曲 {_fmt_f(before['train'])}" + (f" / 評価曲 {_fmt_f(before.get('holdout'))}（初期値のしきい値では {_fmt_f(before.get('holdout_ckpt_thr'))}）" if hold_songs else "")
        + (f" / E-GMD 検証 M0-1 {before['egmd']['m0_1']:.3f}（初期値のしきい値では {before['egmd_ckpt_thr']['m0_1']:.3f}）" if egmd_val else "") + f"  しきい値 {before['thresholds']}")
    import copy

    init_state = copy.deepcopy(model.state_dict()) if args.mix_init > 0 else None

    ds_stems = StemChunks(train_songs, cfg, chunk_sec=args.seconds, chunks_per_song=args.chunks_per_song, bleed_files=bleed,
                          do_augment=not args.no_augment, classes=classes, seed=args.seed)
    parts = [ds_stems]
    if egmd_train:
        parts.append(_WithMask(EGMDChunks(egmd_train, cfg, chunk_sec=args.seconds, chunks_per_track=args.chunks_per_track, bleed_files=bleed,
                                          do_augment=not args.no_augment, classes=classes, seed=args.seed, synthetic_ratio=args.synthetic_ratio), len(classes)))
    dl = chunk_loader(ConcatDataset(parts), args.batch, args.workers)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    total_steps = max(len(dl) * args.epochs, 1)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.3)
    pos_weight = torch.tensor([6.0, 8.0, 8.0, 8.0, 4.0][: len(classes)], device=device)
    t_start = time.time()
    step = 0
    for epoch in range(1, args.epochs + 1):
        for d in parts:
            d.set_epoch(epoch)
        model.train()
        losses = []
        for xb, yb, mb in dl:
            xb, yb, mb = xb.to(device), yb.to(device), mb.to(device)
            prob = model(xb)
            w = (1.0 + (pos_weight - 1.0) * yb) * mb[:, None, :]  # ラベルの無い種類は損失に入れない
            loss = (F.binary_cross_entropy(prob, yb, reduction="none") * w).sum() / w.sum().clamp(min=1.0)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            losses.append(loss.item())
            step += 1
        r = evaluate()
        log(f"[{tag}] epoch {epoch}/{args.epochs}  loss {np.mean(losses):.4f}  学習曲 {_fmt_f(r['train'])}"
            + (f" / 評価曲 {_fmt_f(r.get('holdout'))}" if hold_songs else "") + (f" / E-GMD 検証 M0-1 {r['egmd']['m0_1']:.3f}" if egmd_val else "")
            + f"  ({time.time() - t_start:.0f}s)")
    if init_state is not None:
        # 初期値との重みの混合（robust fine-tuning。学習した曲に寄り過ぎるのを抑え、初期値が良かった曲の性能を残す）
        with torch.no_grad():
            sd = model.state_dict()
            for k, v in sd.items():
                if v.is_floating_point():
                    v.copy_(args.mix_init * init_state[k].to(v.device) + (1.0 - args.mix_init) * v)
        log(f"[{tag}] 初期値の重みを {args.mix_init:g} の割合で混ぜた")
    after = evaluate()
    out = Path(args.out)
    if holdout_id:
        out = out.with_name(f"{out.stem}_{holdout_id}{out.suffix}")
    out.parent.mkdir(parents=True, exist_ok=True)
    export_onnx(model, cfg, classes, out, after["thresholds"],
                {"trained_on": "E-GMD (CC BY 4.0) + fine-tuned on evaluation stems with pseudo labels (evaluation only; R3)",
                 "init_from": str(Path(args.init_from).name), "init_weights": weights, "holdout": holdout_id,
                 "train_songs": [s.song_id for s in train_songs], "epochs": args.epochs, "lr": args.lr, "chunks_per_song": args.chunks_per_song, "mix_init": args.mix_init,
                 "egmd_tracks": len(egmd_train), "before": {k: v for k, v in before.items() if k != "thresholds"},
                 "after": {k: v for k, v in after.items() if k != "thresholds"}, "seed": args.seed})
    torch.save({"state_dict": model.state_dict(), "hidden": ck["hidden"], "layers": ck.get("layers", 1), "pools": ck.get("pools", 2), "delta": ck.get("delta", True),
                "classes": classes, "features": cfg.__dict__, "epoch": args.epochs, "weights": "raw", "thresholds": after["thresholds"],
                "init_from": str(args.init_from), "holdout": holdout_id}, out.with_suffix(".pt"))
    return {"holdout": holdout_id, "before": before, "after": after, "out": out}


def finetune_stems(args) -> int:
    """`--finetune-stems`: 実ステムの疑似ラベル（`run_eval.py` が書く hits_pseudo.csv）で、E-GMD のモデルを短く学習し直す。

    `--holdout all` なら曲ごとに「その曲以外で学習 → その曲で測る」を繰り返し（leave-one-out）、曲ごとのモデル
    `<out>_<曲ID>.onnx` と前後の表 `<out>_loo.md` を書く。`run_eval.py --model "<out>_{id}.onnx"` で曲ごとに使える。
    """
    from drumeval.egmd import collect_bleed_files, read_index
    from drumeval.stems import read_stem_songs

    device = pick_device(args.device)
    ids = [t.strip() for t in args.song_ids.split(",") if t.strip()] if args.song_ids else None
    songs = read_stem_songs(args.finetune_stems, ids, max_seconds=args.max_seconds)
    if len(songs) < 2:
        print(f"疑似正解（hits_pseudo.csv）か正解のある曲が 2 曲以上要る（{args.finetune_stems}: {len(songs)} 曲）。先に run_eval.py を走らせる", file=sys.stderr)
        return 1
    rng = np.random.default_rng(args.seed)
    egmd_train, egmd_val = [], []
    if args.egmd:
        import torch

        tracks = [t for t in read_index(args.egmd, use_offsets=not args.no_label_offsets) if not t.offset_note]  # 正解の時刻が確かでないものは使わない
        tr = [t for t in tracks if t.split == "train"]
        va = [t for t in tracks if t.split == "validation"] or [t for t in tracks if t.split == "test"]
        rng.shuffle(tr)  # type: ignore[arg-type]
        rng.shuffle(va)  # type: ignore[arg-type]
        egmd_train = tr[: args.max_tracks] if args.max_tracks else tr
        print("E-GMD の検証データを読む...", flush=True)
        cfg0 = FeatureConfig(**torch.load(str(args.init_from), map_location="cpu")["features"])
        egmd_val = load_eval_examples(va[: args.val_tracks], cfg0, args.val_seconds)
    bleed = collect_bleed_files(args.bleed_dir) if args.bleed_dir else []
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    log_path = out.with_suffix(".log.txt")
    log_path.write_text(f"微調整: {args.finetune_stems} の {len(songs)} 曲（{', '.join(s.song_id for s in songs)}）、初期値 {args.init_from}、"
                        f"holdout {args.holdout or 'なし'}、epochs {args.epochs}、lr {args.lr}、chunks_per_song {args.chunks_per_song}、"
                        f"E-GMD {len(egmd_train)} 本、にじみ {len(bleed)} 本\n", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    for s_ in songs:
        log(f"  {s_.song_id}: {s_.audio.name}、開始 {s_.start:.1f} 秒、{s_.seconds:.0f} 秒、打 {len(s_.hits)}、ラベルのある種類 {','.join(s_.labeled)}（{s_.truth}）")
    if args.holdout == "all":
        holdouts: list[str | None] = [s_.song_id for s_ in songs]
    elif args.holdout:
        holdouts = [t.strip() for t in args.holdout.split(",") if t.strip()]
        unknown = [h for h in holdouts if h not in {s_.song_id for s_ in songs}]
        if unknown:
            print(f"--holdout に無い曲 ID: {unknown}", file=sys.stderr)
            return 1
    else:
        holdouts = [None]
    results = [finetune_one(args, songs, h, egmd_train, egmd_val, bleed, device, log) for h in holdouts]

    # まとめの表（leave-one-out なら評価曲の前後。holdout 無しなら学習曲の当てはまり）
    lines = [f"# 微調整の結果（{date.today().isoformat()}。初期値 {Path(args.init_from).name}、{len(songs)} 曲、epochs {args.epochs}、lr {args.lr}）", ""]
    key = "holdout" if holdouts != [None] else "train"
    n_extra = 2 if egmd_val else 0
    head = ("| 曲ID | 前（初期値のしきい値）M0-1 | 前 kick | 前 snare | 前 hihat | 前 M0-1 | 後 kick | 後 snare | 後 hihat | 後 M0-1 | 差 |"
            + (" E-GMD 検証 前→後 | E-GMD 検証（初期値のしきい値）前→後 |" if egmd_val else ""))
    lines += [head, "|---" * (11 + n_extra) + "|"]
    sums = {"before0": [], "before": [], "after": []}
    for r in results:
        b, a = r["before"][key], r["after"][key]
        b0 = r["before"].get("holdout_ckpt_thr") if key == "holdout" else None
        if b.get("m0_1") is not None and a.get("m0_1") is not None:
            sums["before"].append(b["m0_1"])
            sums["after"].append(a["m0_1"])
            if b0 and b0.get("m0_1") is not None:
                sums["before0"].append(b0["m0_1"])
        cells = [r["holdout"] or "（学習曲の当てはまり）", f"{b0['m0_1']:.3f}" if b0 and b0.get("m0_1") is not None else "-"]
        cells += [f"{b[c]:.3f}" if b.get(c) is not None else "-" for c in M0_CLASSES] + [f"{b['m0_1']:.3f}" if b.get("m0_1") is not None else "-"]
        cells += [f"{a[c]:.3f}" if a.get(c) is not None else "-" for c in M0_CLASSES] + [f"{a['m0_1']:.3f}" if a.get("m0_1") is not None else "-"]
        cells.append(f"{a['m0_1'] - b['m0_1']:+.3f}" if b.get("m0_1") is not None and a.get("m0_1") is not None else "-")
        if egmd_val:
            cells.append(f"{r['before']['egmd']['m0_1']:.3f} → {r['after']['egmd']['m0_1']:.3f}")
            cells.append(f"{r['before']['egmd_ckpt_thr']['m0_1']:.3f} → {r['after']['egmd_ckpt_thr']['m0_1']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    if sums["before"]:
        b0_avg = f"{np.mean(sums['before0']):.3f}" if sums["before0"] else ""
        lines.append(f"| 平均 | {b0_avg} | | | | {np.mean(sums['before']):.3f} | | | | {np.mean(sums['after']):.3f} | {np.mean(sums['after']) - np.mean(sums['before']):+.3f} |"
                     + (" | |" if egmd_val else ""))
    lines += ["",
              "- 「前」は初期値のモデル、「後」は微調整したモデル。しきい値はどちらも学習した曲で種類ごとに選ぶ（評価曲は見ない）。「前（初期値のしきい値）」は初期値のモデルを初期値の json のしきい値で測ったもの（run_eval.py の表と同じ条件）。"
              + (f" 微調整の後に初期値の重みを {args.mix_init:g} の割合で混ぜた（--mix-init）。" if args.mix_init > 0 else ""),
              "- 疑似正解（分離ツールのパート別ステムの打点検出）に対する F 値なので目安。" + ("評価曲はその曲を学習から外したモデル（leave-one-out）で測った。" if key == "holdout" else "holdout 無しなので当てはまりの数字で、汎化の目安にはならない。"),
              f"- 曲ごとのモデル: `{Path(args.out).stem}_<曲ID>.onnx`。`run_eval.py --model \"{Path(args.out).with_suffix('')}_{{id}}.onnx\"` で曲ごとに使う。" if key == "holdout" else f"- モデル: `{args.out}`。",
              "- CD 曲のステムで学習したモデルは評価用に限る（製品のモデルには権利の明確な音だけを使う。R3）。"]
    summary = "\n".join(lines) + "\n"
    summary_path = out.with_name(f"{out.stem}_loo.md" if key == "holdout" else f"{out.stem}_fit.md")
    summary_path.write_text(summary, encoding="utf-8")
    print(summary)
    log(f"終了。まとめ: {summary_path}。ログ: {log_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "models" / "crnn_synth.onnx"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto", help="auto / cuda / cpu")
    ap.add_argument("--hidden", type=int, default=48, help="GRU の隠れ層の大きさ（E-GMD では既定 160）")
    ap.add_argument("--layers", type=int, default=1, help="GRU の層数（E-GMD では既定 2）")
    ap.add_argument("--ema", type=float, default=0.999, help="重みの移動平均の減衰（E-GMD）。0 で使わない")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seconds", type=float, default=6.0, help="1 区間の長さ（秒）")
    # 合成
    ap.add_argument("--steps", type=int, default=600, help="合成データの学習ステップ数")
    ap.add_argument("--eval-every", type=int, default=100)
    # E-GMD
    ap.add_argument("--egmd", default=None, help="E-GMD のフォルダ（e-gmd-v1.0.0.csv があるところ）。指定すると E-GMD で学習する")
    ap.add_argument("--bleed-dir", default=None, help="にじみ用にドラム以外のステムを混ぜるフォルダ（任意）")
    ap.add_argument("--no-label-offsets", action="store_true",
                    help="E-GMD の正解の時刻のずれ（label_offsets.csv。egmd_offsets.py が書く）を直さない（比較用。v5 まではこの状態）")
    ap.add_argument("--epochs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-tracks", type=int, default=8000, help="学習に使うトラック数の上限（0 で全部。v4 から既定 8000）")
    ap.add_argument("--chunks-per-track", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4, help="DataLoader のワーカー数（Windows で問題があれば 0）")
    ap.add_argument("--val-tracks", type=int, default=160)
    ap.add_argument("--n-mels", type=int, default=64, help="メル帯域の数（既定 64。v3 で 96 を試したが効かなかった）")
    ap.add_argument("--pools", type=int, default=2, choices=(1, 2), help="周波数方向に半分にする回数（既定 2）")
    ap.add_argument("--no-delta", action="store_true", help="対数メルの時間差分のチャンネルを使わない（v4 から既定で使う）")
    ap.add_argument("--val-seconds", type=float, default=30.0)
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--augment", default="v6", choices=AUGMENTERS,
                    help="増強の版（E-GMD のとき）。v6: 音量 −12〜+6 dB、EQ、にじみ、雑音、飽和、短い残響。v7: それに、圧縮・リミッターと、最大値を −30〜+6 dBFS にそろえる。"
                         "v7sep: v7 の、半分の区間で、分離の道具のまねを通す（試し。--bleed-dir が要る。v7 の学習には、使わない）")
    ap.add_argument("--sample-kits", default=None, metavar="DIR",
                    help="1 打ずつ録った生音のキットのフォルダ（fetch_stemgmd_single_hits.py が置く data/stemgmd_single_hits）。指定すると、E-GMD の演奏をこの音で鳴らした区間を混ぜる")
    ap.add_argument("--sample-kit-ratio", type=float, default=0.3, help="生音のキットで鳴らした区間の割合（--sample-kits のとき）")
    ap.add_argument("--sample-kit-holdout", default=None, help="学習に使わないキットの名前（コンマ区切り。そのキットの曲で、見ていないキットでの精度を測るため）")
    ap.add_argument("--log-scale", type=float, default=1000.0,
                    help="対数メルの log(1 + log_scale × メルのパワー) の log_scale（E-GMD のとき。v6 までは 1000、v7 は 1e10。モデルの json の features に書く。"
                         "何も付けなければ 1000 ＝ v6 までと同じ）")
    ap.add_argument("--synthetic-ratio", type=float, default=0.15, help="E-GMD の区間の代わりに合成音（電子系のキックを含む）を返す割合（E-GMD のとき）")
    # 微調整（実ステムの疑似ラベル）
    ap.add_argument("--finetune-stems", default=None, metavar="DIR",
                    help="評価用ステムのフォルダ（data/stems）。run_eval.py が書いた hits_pseudo.csv（か正解の hits.csv／.mid）のある曲で、"
                         "--init-from のモデルを短く学習し直す。--egmd を併せて渡すと E-GMD の区間も混ぜる（忘れ防止。--max-tracks 本、既定 200）")
    ap.add_argument("--init-from", default=None,
                    help="初期値のチェックポイント（train_egmd の .best.pt か .pt）。微調整では必須。--egmd だけのときは、その重みから続けて学習する"
                         "（製品に入れるモデルの初期値にできるのは、製品に入れられるモデル ＝ v6 から、だけ。json の init_from に名前が残る）")
    ap.add_argument("--init-weights", default="auto", choices=("auto", "raw", "ema"), help="チェックポイントの生の重みか EMA か（auto は学習時に選ばれた方）")
    ap.add_argument("--holdout", default=None, help="評価に回す曲 ID（コンマ区切り）。all なら曲ごとに leave-one-out。省略すると全曲で学習（当てはまりだけ出る）")
    ap.add_argument("--song-ids", default=None, help="微調整に使う曲 ID をコンマ区切りで絞る（省略で全曲）")
    ap.add_argument("--chunks-per-song", type=int, default=40, help="1 曲から 1 エポックに切り出す区間の数（微調整）")
    ap.add_argument("--max-seconds", type=float, default=60.0, help="古い hits_pseudo.csv（コメント行なし）の区間の長さ（run_eval.py の既定と同じ）")
    ap.add_argument("--mix-init", type=float, default=0.0,
                    help="微調整の後に初期値の重みを混ぜる割合（0〜1。0.5 で半々）。学習した曲に寄り過ぎるのを抑える（robust fine-tuning）。既定 0")
    ap.add_argument("--resume", action="store_true",
                    help="途中で止まった E-GMD の学習を、続きから始める（同じコマンドの終わりに付ける。エポックの終わりごとに <out>.resume.pt を書いてある。"
                         "止まったエポックは、頭からやり直す。条件が違えば、始めない）")
    args = ap.parse_args(argv)
    if args.resume and (args.finetune_stems or not args.egmd):
        print("--resume は、--egmd の学習（微調整でないもの）だけ", file=sys.stderr)
        return 2
    if args.finetune_stems:
        if not args.init_from:
            print("--finetune-stems には --init-from（初期値の .pt）が要る", file=sys.stderr)
            return 2
        # 微調整の既定: 短く・小さい学習率・EMA なし・E-GMD は少なめ
        if args.epochs == 16:
            args.epochs = 6
        if args.lr == 1e-3:
            args.lr = 1e-4
        if args.ema == 0.999:
            args.ema = 0.0
        if args.max_tracks == 8000:
            args.max_tracks = 200  # × chunks_per_track 2 = 400 区間。実ステム 9 曲 × 40 区間と同じくらい
        if args.val_tracks == 160:
            args.val_tracks = 40
        if args.seconds == 6.0:
            args.seconds = 8.0
        return finetune_stems(args)
    if args.egmd:
        if args.augment == "v7sep" and not args.no_augment and not args.bleed_dir:
            print("--augment v7sep には --bleed-dir（伴奏にする、合成の音のフォルダ）が要る", file=sys.stderr)
            return 2
        if args.hidden == 48:
            args.hidden = 160
        if args.layers == 1:
            args.layers = 2
        if args.seconds == 6.0:
            args.seconds = 8.0
        return train_egmd(args)
    return train_synthetic(args)


if __name__ == "__main__":
    raise SystemExit(main())
