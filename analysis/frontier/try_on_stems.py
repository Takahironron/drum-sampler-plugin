#!/usr/bin/env python3
"""研究で効いた直しを、手元のステムで試して、聞き比べの WAV を書く（製品のコードは変えない）。

    python analysis/frontier/try_on_stems.py data/stems --model analysis/models/crnn_egmd_v6.onnx

各曲のフォルダの `original_cut.wav`（`run_eval.py --render` が書いた、60 秒ほどの元の音）を解析し、MIDI だけで鳴らした音を、同じフォルダに書く:

- `rerender_midi_fr0.wav`  いまの製品と同じ（比べる相手）
- `rerender_midi_fr1.wav`  打の強さを、聞こえの差が減るように選び直したもの
- `rerender_midi_fr2.wav`  fr1 ＋ 途切れた余韻を、同じ種類のもっと長い打から継いだもの
- `rerender_midi_fr3.wav`  fr2 ＋ 採譜を、その曲の音に合わせ直したもの（`--adapt` を付けたとき。PyTorch と、`.onnx` の隣の `.best.pt` が要る）

どれも、キットの形（種類ごと 24 音）と MIDI の約束（時刻・種類・強さ）は、いまの製品と同じ。1 曲 20〜40 秒。上書きするのは、この 4 つの名前のファイルだけ。
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.labels import Hit  # noqa: E402
from frontier.compare_renders import measure, read  # noqa: E402
from frontier.exp3_graft import graft  # noqa: E402
from frontier.exp7_all import refit  # noqa: E402
from frontier.kits import build  # noqa: E402

COLUMNS = (("stft", "STFT"), ("ear", "耳"), ("loudness", "聞こえ"), ("less", "足りない"), ("more", "多い"), ("missing", "抜け"), ("extra", "余分"))


def renders(x: np.ndarray, sr: int, model: Path, adapt: bool):
    """(名前, 鳴らした音) を順に返す。"""
    dur = x.size / sr

    def steps(raw: list[Hit]):
        a = analyze(x, sr, hits=raw)
        b = build(a.parts, a.sep_stats, raw, sr)
        return a, b

    raw = transcribe_onnx(x, sr, model)
    a, b = steps(raw)
    yield "fr0", render_midi(b.hits, b.kit, duration=dur)
    yield "fr1", render_midi(*refit(x, sr, b.hits, b.kit), duration=dur)
    kit, _ = graft(b.kit, b.segments, sr, np.random.default_rng(0))
    yield "fr2", render_midi(*refit(x, sr, b.hits, kit), duration=dur)
    if adapt:
        from frontier.exp7_all import adapted

        _, b = steps(adapted(x, sr, a))
        kit, _ = graft(b.kit, b.segments, sr, np.random.default_rng(0))
        yield "fr3", render_midi(*refit(x, sr, b.hits, kit), duration=dur)


def main() -> int:
    import soundfile as sf

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems", type=Path)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--songs", default="", help="a01,a03 のように、曲を絞る")
    ap.add_argument("--adapt", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="表を書く Markdown")
    a = ap.parse_args()
    if not a.model.exists():
        ap.error(f"採譜モデルが無い: {a.model}")
    os.environ["FRONTIER_MODEL"] = str(a.model)
    want = {s for s in a.songs.split(",") if s}
    dirs = [d for d in sorted(p for p in a.stems.iterdir() if p.is_dir()) if (d / "original_cut.wav").exists() and (not want or d.name in want)]
    if not dirs:
        ap.error(f"{a.stems} の下に、original_cut.wav のある曲のフォルダが無い（先に run_eval.py --render）")
    table: dict[str, dict[str, dict[str, float]]] = {}
    for d in dirs:
        t0 = time.time()
        x, sr = read(d / "original_cut.wav")
        table[d.name] = {}
        for name, y in renders(x, sr, a.model, a.adapt):
            sf.write(d / f"rerender_midi_{name}.wav", (y / (np.max(np.abs(y)) + 1e-9) * 0.9).astype(np.float32), sr)
            table[d.name][name] = measure(x, y, sr)
        print(f"{d.name}: " + "  ".join(f"{n} {r['ear']:.3f}" for n, r in table[d.name].items()) + f"（耳 ＝ 聞こえ＋抜け＋余分。{time.time() - t0:.0f} 秒）", flush=True)
    names = list(next(iter(table.values())))
    lines = ["| 曲 | " + " | ".join(f"{n} {label}" for _, label in COLUMNS[:2] for n in names) + " |", "|---" * (1 + 2 * len(names)) + "|"]
    for s, r in table.items():
        lines.append(f"| {s} | " + " | ".join(f"{r[n][k]:.3f}" for k, _ in COLUMNS[:2] for n in names) + " |")
    lines += ["", "| 平均 | " + " | ".join(label for _, label in COLUMNS) + " |", "|---" * (1 + len(COLUMNS)) + "|"]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(f"{np.mean([r[n][k] for r in table.values()]):.3f}" for k, _ in COLUMNS) + " |")
    md = "\n".join(lines) + "\n"
    print("\n" + md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
