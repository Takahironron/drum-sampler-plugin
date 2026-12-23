#!/usr/bin/env python3
"""聞き比べ用に書き出してある WAV を、聞こえの物差しで並べ直す（採譜もパート分けもやり直さない。1 曲・1 本あたり数秒）。

    python analysis/frontier/compare_renders.py data/stems --tags v5b,v6,v6n,v6h

各曲のフォルダの `original_cut.wav`（元）と `rerender_midi_<印>.wav`（`run_eval.py --render --tag <印>` が書いたもの）を読む。
`--answers a01=v6,a03=v6n` のように、耳で「近い」と感じた方を渡すと、どの物差しがその答えに合うかを数える。
要るのは numpy・scipy・soundfile だけ。結果は、画面と、`--out` の Markdown に出る。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from drumeval.metrics import multi_resolution_stft_distance  # noqa: E402
from frontier.percept import compare  # noqa: E402

MEASURES = (("stft", "STFT（今の物差し）"), ("ear", "耳（聞こえ＋抜け＋余分）"), ("loudness", "聞こえ"), ("less", "足りない"), ("more", "多い"), ("missing", "抜け"), ("extra", "余分"))


def read(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return x.mean(axis=1), sr


def measure(x: np.ndarray, y: np.ndarray, sr: int) -> dict[str, float]:
    n = min(x.size, y.size)
    x, y = x[:n], y[:n]
    r = np.sqrt(np.mean(x**2)) / (np.sqrt(np.mean(y**2)) + 1e-12)
    c = compare(x, y, sr)
    return {"stft": multi_resolution_stft_distance(x, y * r)["total"], "ear": c["loudness"] + c["missing"] + c["extra"],
            **{k: c[k] for k in ("loudness", "less", "more", "missing", "extra")}}


def run(stems: Path, tags: list[str], songs: list[str] | None = None) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    for d in sorted(p for p in stems.iterdir() if p.is_dir()):
        if songs and d.name not in songs:
            continue
        ref = d / "original_cut.wav"
        have = [(t, d / (f"rerender_midi_{t}.wav" if t else "rerender_midi.wav")) for t in tags]
        have = [(t, p) for t, p in have if p.exists()]
        if not ref.exists() or len(have) < 1:
            continue
        x, sr = read(ref)
        out[d.name] = {}
        for t, p in have:
            y, sr2 = read(p)
            if sr2 != sr:
                print(f"{d.name}: {p.name} のサンプリング周波数が元と違うので、飛ばした（{sr2} と {sr}）", file=sys.stderr)
                continue
            out[d.name][t] = measure(x, y, sr)
        print(f"{d.name} ...", file=sys.stderr, flush=True)
    return out


def parse_answers(text: str | None) -> dict[str, str]:
    out = {}
    for item in (text or "").replace(" ", "").split(","):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
    return out


def report(res: dict, tags: list[str], answers: dict[str, str]) -> str:
    L = ["# 書き出してある再現の、聞こえの物差しでの比べ直し", "", "どの数字も、小さいほど元に近い。**太字**は、その曲で一番小さいもの。", ""]
    for key, name in MEASURES:
        L += [f"## {name}", "", "| 曲 | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags)]
        for s, r in res.items():
            best = min((r[t][key] for t in tags if t in r), default=None)
            L.append(f"| {s} | " + " | ".join("" if t not in r else (f"**{r[t][key]:.3f}**" if r[t][key] == best else f"{r[t][key]:.3f}") for t in tags) + " |")
        full = [r for r in res.values() if all(t in r for t in tags)]
        if full:
            L.append(f"| 平均（{len(full)} 曲） | " + " | ".join(f"{np.mean([r[t][key] for r in full]):.3f}" for t in tags) + " |")
        L.append("")
    if answers:
        L += ["## 耳の答えと合った曲の数", "", "答えた曲で、耳が「近い」とした印が、その物差しでも一番小さいか。比べるのは、答えに出てくる印どうし。", ""]
        used = [t for t in tags if t in set(answers.values())]
        L += [f"比べた印: {', '.join(used)}", "", "| 物差し | 合った | 答えた曲 | 合わなかった曲 |", "|---|---|---|---|"]
        for key, name in MEASURES:
            ok, bad = 0, []
            for s, t in answers.items():
                r = res.get(s, {})
                if t not in r or len([u for u in used if u in r]) < 2:
                    continue
                win = min((u for u in used if u in r), key=lambda u: r[u][key])
                if win == t:
                    ok += 1
                else:
                    bad.append(s)
            L.append(f"| {name} | {ok} | {ok + len(bad)} | {'、'.join(bad)} |")
        L.append("")
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems", type=Path, help="曲のフォルダが並ぶフォルダ（data/stems）")
    ap.add_argument("--tags", default="v5b,v6,v6n,v6h", help="比べる印（カンマ区切り）")
    ap.add_argument("--songs", default=None, help="曲を絞る（カンマ区切り）")
    ap.add_argument("--answers", default=None, help="耳の答え（例: a01=v6,a03=v6n）")
    ap.add_argument("--out", type=Path, default=None, help="Markdown の書き出し先")
    a = ap.parse_args()
    if not a.stems.is_dir():
        print(f"フォルダが無い: {a.stems}", file=sys.stderr)
        return 1
    tags = [t for t in a.tags.replace(" ", "").split(",") if t]
    res = run(a.stems, tags, a.songs.replace(" ", "").split(",") if a.songs else None)
    if not res:
        print("比べられる曲が無い（各曲のフォルダに original_cut.wav と rerender_midi_<印>.wav が要る）", file=sys.stderr)
        return 1
    absent = [t for t in tags if not any(t in r for r in res.values())]
    if absent:
        print(f"どの曲にも無い印は外した: {', '.join(absent)}", file=sys.stderr)
        tags = [t for t in tags if t not in absent]
    md = report(res, tags, parse_answers(a.answers))
    print(md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf-8")
        print(f"書き出した: {a.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
