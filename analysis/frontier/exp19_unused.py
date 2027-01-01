#!/usr/bin/env python3
"""実験 19: 直しに一度も使っていない物差しでも、直した音の方が元に近いか。

`try_on_stems.py` が書いたフォルダ（`original_cut.wav` と `rerender_midi_fr0.wav`〜`fr3.wav`）を、4 つの別の物差しで比べる:
- 対数メル: 64 帯域の対数の大きさの差（dB。一番大きい所から 60 dB 下まで）
- 音色: MFCC（1〜13 番）の差
- 動き: オクターブごとの、大きさの時間の動きの似方（1 − 相関）
- 採譜し直し: 元と再現の両方を同じ採譜モデルに聞かせて、同じ打が出るか（1 − F）と、モデルの出す確率の差（モデルが「同じ太鼓だ」と聞くか）

    python frontier/exp19_unused.py <フォルダ> --model <モデル.onnx> [--tags fr0,fr1,fr2,fr3]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402
from scipy.fft import dct  # noqa: E402

from drumeval.features import FeatureConfig, log_mel, pick_hits  # noqa: E402
from drumeval.infer import import_onnxruntime, load_meta, resample_to, resolve_thresholds  # noqa: E402
from frontier.common import pmap  # noqa: E402
from frontier.compare_renders import measure, read  # noqa: E402

NAMES = {"mel": "対数メル（dB）", "mfcc": "音色（MFCC）", "env": "動き（1 − 相関）", "again": "採譜し直し（1 − F）", "prob": "モデルの確率の差", "stft": "STFT（いまの物差し）", "ear": "耳（直しに使った）"}


def power(x: np.ndarray, sr: int, n: int = 2048, hop: int = 441) -> np.ndarray:
    pad = np.pad(x, (n // 2, n))
    T = 1 + x.size // hop
    w = np.hanning(n)
    return np.stack([np.abs(np.fft.rfft(pad[t * hop : t * hop + n] * w)) ** 2 for t in range(T)], 1)


def mel_bands(sr: int, n: int = 2048, m: int = 64, lo: float = 40.0) -> np.ndarray:
    f = np.fft.rfftfreq(n, 1 / sr)
    mel = lambda h: 2595 * np.log10(1 + h / 700)  # noqa: E731
    e = 700 * (10 ** (np.linspace(mel(lo), mel(min(16000.0, sr / 2)), m + 2) / 2595) - 1)
    return np.maximum(0, np.minimum((f - e[:-2, None]) / (e[1:-1] - e[:-2])[:, None], (e[2:, None] - f) / (e[2:] - e[1:-1])[:, None]))


def probs(x: np.ndarray, sr: int, model: str) -> tuple[np.ndarray, list]:
    ort = import_onnxruntime()
    cfg, classes, _ = load_meta(model)
    o = ort.SessionOptions()
    o.intra_op_num_threads = 1
    s = ort.InferenceSession(model, o, providers=["CPUExecutionProvider"])
    p = s.run(None, {s.get_inputs()[0].name: log_mel(resample_to(x, sr, cfg.sr) if sr != cfg.sr else x, cfg)[None]})[0][0]
    return p, pick_hits(p, cfg, classes, resolve_thresholds(model, None))


def f_value(a, b) -> float:
    """打をまとめた F（±50 ms、種類も同じ）。"""
    from frontier.exp6_refit import pairs

    hit = n = 0
    for c in {h.cls for h in a} | {h.cls for h in b}:
        p, q = [h for h in a if h.cls == c], [h for h in b if h.cls == c]
        hit += len(pairs(p, q))
        n += len(p) + len(q)
    return 2 * hit / max(n, 1)


def unused(x: np.ndarray, sr: int, ys: dict[str, np.ndarray], model: str) -> dict:
    """{名前: {物差し: 値}}。`ys` は、元の音 `x` と比べる音。"""
    M = mel_bands(sr)
    oct_edges = [0, 90, 180, 355, 710, 1400, 2800, 5600, 11200, sr / 2]
    f = np.fft.rfftfreq(2048, 1 / sr)
    look = {}
    px, hx = probs(x, sr, model)
    out = {}
    for t in ("", *ys):
        y = ys[t][: x.size] if t else x
        y = np.pad(y, (0, x.size - y.size))
        P = power(y * np.sqrt(np.mean(x**2) / (np.mean(y**2) + 1e-20)), sr)
        L = 10 * np.log10(M @ P + 1e-20)
        O = np.stack([10 * np.log10(P[(f >= a) & (f < b)].sum(0) + 1e-20) for a, b in zip(oct_edges[:-1], oct_edges[1:])])
        look[t] = (L, O)
        if not t:
            top, otop = L.max(), O.max(1, keepdims=True)
            continue
        A, B = np.maximum(look[""][0], top - 60), np.maximum(L, top - 60)
        c = [np.corrcoef(np.maximum(a, m - 40), np.maximum(b, m - 40))[0, 1] for a, b, m in zip(look[""][1], O, otop[:, 0])]
        p, h = probs(y, sr, model)
        n = min(len(p), len(px))
        out[t] = {"mel": float(np.abs(A - B).mean()), "mfcc": float(np.linalg.norm(dct(A - B, axis=0, norm="ortho")[1:14], axis=0).mean()),
                  "env": float(1 - np.nanmean(c)), "again": 1 - f_value(hx, h), "prob": float(np.abs(p[:n] - px[:n]).sum() / (px.sum() + 1e-9)),
                  **{k: v for k, v in measure(x, y, sr).items() if k in ("stft", "ear")}}
    return out


def one(job) -> dict:
    d, tags, model = job
    x, sr = read(d / "original_cut.wav")
    return {"song": d.name, **unused(x, sr, {t: read(d / f"rerender_midi_{t}.wav")[0] for t in tags}, model)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--tags", default="fr0,fr1,fr2,fr3")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    tags = a.tags.split(",")
    D = [d for d in sorted(a.stems.iterdir()) if (d / "original_cut.wav").exists() and all((d / f"rerender_midi_{t}.wav").exists() for t in tags)]
    R = pmap(one, [(d, tags, a.model) for d in D])
    if a.out:
        a.out.write_text(json.dumps(R, ensure_ascii=False), encoding="utf-8")
    v = lambda t, k: np.array([r[t][k] for r in R])  # noqa: E731
    print(f"{len(R)} 曲\n\n| 物差し（どれも 0 が「同じ」） | " + " | ".join(tags) + " | " + " | ".join(f"{t} が {tags[0]} より良い曲" for t in tags[1:]) + " |\n" + "|---" * (2 * len(tags)) + "|")
    for k, name in NAMES.items():
        print(f"| {name} | " + " | ".join(f"{v(t, k).mean():.3f}" for t in tags) + " | "
              + " | ".join(f"{(v(t, k) < v(tags[0], k)).sum()}（悪い {(v(t, k) > v(tags[0], k)).sum()}）" for t in tags[1:]) + " |")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
