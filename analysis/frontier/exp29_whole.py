#!/usr/bin/env python3
"""実験 29: 本物の曲の、最初から最後までの解析（プラグインと同じ条件）で、直しの案を並べる。

区分 A で、曲の全体を解析すると、60 秒だけの解析より「再現」がはっきり元から遠くなった（1.519 → 1.800。`docs/phase0/結果/2026-12-31_区分Aの数だけの
ファイルと曲の全体の解析.md` の 5）。クラウドには CD 曲が無いので、非商用の条件の付かない Creative Commons の曲（全曲の長さ）のドラムを分離したもので測る。

    python frontier/exp29_whole.py <曲のフォルダが並ぶ所> --model …/crnn_egmd_v7.onnx [--only 01_rock] [--workers 2] [--sections 30]

形（どれも、曲の全体の解析。`切り出し` だけは、60 秒だけの解析 ＝ `run_eval.py` の条件）:

- いま           種類ごとに 24 音、打の大きさで音を選ぶ（プラグインと同じ）
- 72＋音色       種類ごとに 72 音、打の強さを ±2 dB 動かして、音色の合う音に当てる（`run_eval.py --kit-size 72 --match-timbre 2` ＝ `_v7_try`）
- ①             24 音のまま、打の強さを、鳴らした音の聞こえの差で選び直す
- 72＋①         72 音で、① だけ（段の表は無し）
- ①②③          曲の長さに合わせた音の数（4 分で 96）と、段の表
- …＋守り        「1 回叩くと 2 つ鳴る音」と「短く鳴る音」を避ける守り（`guard.py`）を足した形（「2 つ目だけ」は、前の方だけ）
- 代表＋…        キットの音を、曲の打をひととおり代表するように選ぶ（`cover.py`）
- 大きさ＋…      キットに入れる音の中身を、大きさの合計が保たれるように配り直したもの（`energy.py`。打点と強さは、そのまま）。`大きさ＋代表＋①②③＋守り` が、
                 `try_on_stems.py --whole` の `fw1t`
- 強さも＋…      同じ配り方で、打の強さも、配り直した音から測った形（比べるため。曲によって、悪くなる）

いつも測るのは `FORMS` の 6 つ。残り（`MORE`）は、`--all-forms` のときだけ（`--table --all-forms` で、残りもそろった曲だけの表）。

`--sections 秒` を付けると、パート分けだけを区切りごとに行った形（`区切り・…`）も測る。採譜とパート分けは、曲ごとに 1 回だけ計算して、`FRONTIER_WORK` の
`exp29/` に置く（1 曲 200 MB ほど）。形ごとに書き足していくので、途中で止めても、続きから走る。

出す数（曲ごとに JSON。表は `--table`）: 曲の全体での STFT 距離と「耳」、真ん中の 60 秒での STFT 距離（区分 A の表と同じ数え方）、打の頭と尾の差
（`whole_song_check.py` と同じ数え方。再現の全部 − 元。打ごとの差の中央値と、6 dB を超えて足りない打の割合）、短く鳴る打と 2 つ鳴る打。
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
from frontier.common import WORK, pmap  # noqa: E402
from frontier.compare_renders import measure, read  # noqa: E402
from frontier.cover import cover_kit  # noqa: E402
from frontier.earrender import Item  # noqa: E402
from frontier.energy import BAND, keep_energy, with_sounds  # noqa: E402
from frontier.exp6_refit import KEEP  # noqa: E402
from frontier.final import fit, ordered  # noqa: E402
from frontier.guard import Guarded, count_second  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.spread import Spread, fit_spread, items_of  # noqa: E402
from frontier.try_on_stems import SOUNDS, SOUNDS_PER_SEC  # noqa: E402

import numpy as np  # noqa: E402

from drumeval import multi_resolution_stft_distance  # noqa: E402
from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import double_sounding_hits, render_midi, short_ringing_hits  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.metrics import HIT_WINDOWS  # noqa: E402
from drumeval.stems import find_stem  # noqa: E402
from drumeval.timbre import match_timbre  # noqa: E402
from whole_song_check import hit_diffs, summarize_diffs, view_energy  # noqa: E402

CUT_SEC = 60.0
OUT, KEEP_PARTS = WORK / "results" / "exp29", WORK / "exp29"
FORMS = ("いま", "72＋音色", "①＋守り", "代表＋①②③＋守り", "大きさ＋いま", "大きさ＋代表＋①②③＋守り")
MORE = ("全帯域＋いま", "全帯域＋代表＋①②③＋守り", "強さも＋いま", "強さも＋代表＋①②③＋守り", "大きさ＋72＋音色", "大きさ＋①＋守り", "①②③＋守り", "代表＋①②③＋守り（2 つ目だけ）", "①②③＋守り（2 つ目だけ）", "①＋守り（2 つ目だけ）", "①②③", "72＋①", "①")
IN_SECTIONS = ("いま", "72＋音色", "①②③＋守り（2 つ目だけ）")
HEADS = (("キックの頭の高域", "kick", "頭", "high"), ("スネアの頭の高域", "snare", "頭", "high"), ("スネアの尾", "snare", "尾", "all"), ("キックの尾", "kick", "尾", "all"))


def middle(x: np.ndarray, sr: int, sec: float = CUT_SEC) -> tuple[int, int]:
    """曲の真ん中の 60 秒（短い曲は全部）。"""
    n = int(sec * sr)
    a = max((x.size - n) // 2, 0)
    return a, min(a + n, x.size)


def cut_distance(x, y, sr, a, b) -> float:
    u, v = x[a:b], y[a:b]
    return float(multi_resolution_stft_distance(u, v * np.sqrt(np.mean(u**2)) / (np.sqrt(np.mean(v**2)) + 1e-12))["total"])


def numbers(x, sr, hits, kit, energy, window) -> dict:
    """1 つの形の数。"""
    dur = x.size / sr
    y = render_midi(hits, kit, duration=dur)
    y = y[: x.size] if y.size >= x.size else np.concatenate([y, np.zeros(x.size - y.size)])
    r = {k: float(v) for k, v in measure(x, y, sr).items()}
    r["cut"] = cut_distance(x, y, sr, *window)
    ey, wins = view_energy(y, sr), {n: (a, b) for n, a, b in HIT_WINDOWS}
    for name, cls, w, view in HEADS:
        t = np.array([h.time for h in hits if h.cls == cls])
        s = summarize_diffs(hit_diffs(energy[view], ey[view], sr, t, *wins[w])[0])
        r[name] = [s["med"], s["low"], s["n"]] if s else None
    r["short"], r["double"] = (({c: list(v) for c, v in f(hits, kit, dur).items()}) for f in (short_ringing_hits, double_sounding_hits))
    r["sounds"] = {c: kit.n_samples(c) for c in kit.parts}
    return r


def form(name, x, sr, hits, parts, stats):
    """(打, キット, 秒, 「2 つ目の音」の守りに触れる打の数)。守りは 2 つ（`guard.py`）。「2 つ目だけ」は、「短く鳴る音」の守りを外したもの。"""
    share, _, rest = name.partition("＋")
    up = keep_energy(parts, sr, band=None if share == "全帯域" else BAND) if share in ("大きさ", "強さも", "全帯域") else parts
    name, parts = rest if up is not parts else name, up if share == "強さも" else parts
    dur, audio, timbre = x.size / sr, {c: v for c, v in up.items() if c != "residual"}, {c: (v, sr) for c, v in parts.items() if c != "residual"}
    size = 72 if name.startswith("72") else int(np.clip(round(SOUNDS_PER_SEC * dur), SOUNDS, 127)) if "②③" in name else 24
    b24 = build(parts, stats, hits, sr)
    b = b24 if size == 24 else build(parts, stats, hits, sr, kit_size=size)
    hs = match_timbre(b.hits, b.levels_db, b.kit, timbre, 2.0) if "音色" in name else b.hits
    b = with_sounds(b, up, sr) if share in ("大きさ", "全帯域") else b
    t, kit = time.time(), ordered(cover_kit(b, x, sr, size) if name.startswith("代表") else b.kit)
    guard = (lambda *q, **kw: Guarded(*q, audio, short="2 つ目だけ" not in name, **kw)) if "守り" in name else None
    if "①" not in name:
        out = hs, b.kit
        R = Spread(x, kit, sr)
        R.load(items_of(hs, kit))
    elif "②③" in name:
        R = fit_spread(x, sr, kit, items_of(b24.hits, kit), stay=KEEP, make=guard)
        out = R.result()[0], R.expanded()
    elif guard:  # ① に守り: 段の表は、はじめ（いまの約束と同じ）のまま
        R = fit_spread(x, sr, kit, items_of(b.hits, kit), rounds=0, stay=KEEP, make=guard)
        out = R.result()[0], R.expanded()
    else:
        hs, k, _ = fit(x, sr, b, steps=(), stay=KEEP)
        out = hs, k
        R = Spread(x, ordered(k), sr)
        R.load(items_of(hs, k))
    sec = time.time() - t
    g = Guarded(x, R.kit, sr, audio, short=False)
    g.load([Item(i.cls, i.time, i.level) for i in R.every()])
    return *out, sec, count_second(R, g)


def analysed(d: Path, tag: str, x, sr, model: str, sections: float):
    """(打, パート, 分離の確からしさの材料)。1 回計算したら、置いておいたものを読む。`sections` が 0 でなければ、区切りごとのパート分け。"""
    keep = KEEP_PARTS / f"{tag}_{d.name}{f'_{sections:g}' if sections else ''}.pkl"
    if keep.exists():
        return pickle.loads(keep.read_bytes())
    if sections:
        from frontier.sections import separate_by_sections

        raw = analysed(d, tag, x, sr, model, 0.0)[0]
        parts, stats = separate_by_sections(x, sr, raw, sections)
    else:
        raw = transcribe_onnx(x, sr, model)
        a = analyze(x, sr, hits=raw)
        parts, stats = a.parts, a.sep_stats
    out = raw, {c: v.astype(np.float32) for c, v in parts.items()}, stats
    keep.parent.mkdir(parents=True, exist_ok=True)
    part = keep.with_suffix(".part")
    part.write_bytes(pickle.dumps(out, protocol=5))
    part.replace(keep)
    return out


def one(arg):
    d, model, tag, sections, more = arg
    note = OUT / f"{tag}_{d.name}.json"
    res = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {"forms": {}}
    todo = [(n, 0.0) for n in (*FORMS, *(MORE if more else ()))] + ([(n, sections) for n in IN_SECTIONS] if sections else [])
    todo = [(f"区切り・{n}" if q else n, n, q) for n, q in todo]
    todo = sorted((t for t in todo if "unfit" not in res["forms"].get(t[0], {})), key=lambda t: "いま" not in t[1] and "代表" not in t[1])  # 大事な形から
    if not todo and "切り出し" in res["forms"]:
        return d.name, res
    t0 = time.time()
    x, sr = read(find_stem(d))
    window, energy = middle(x, sr), view_energy(x, sr)

    def save() -> None:
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(json.dumps(res, ensure_ascii=False, default=float), encoding="utf-8")

    for label, name, q in todo:
        raw, parts, stats = analysed(d, tag, x, sr, model, q)
        res.update({"seconds": x.size / sr, "hits": len(raw)})
        hs, kit, sec, unfit = form(name, x, sr, raw, parts, stats)
        if label == FORMS[-1]:  # 直した形は、後で調べられるように（`exp34_where.py`）、打とキットも置いておく
            (KEEP_PARTS / f"{tag}_{d.name}_fit.pkl").write_bytes(pickle.dumps((hs, kit), protocol=5))
        res["forms"][label] = {**numbers(x, sr, hs, kit, energy, window), "sec": sec, "unfit": unfit}
        save()
    if "切り出し" not in res["forms"]:  # 60 秒だけの解析（採譜も、その 60 秒だけで）
        u = x[window[0] : window[1]]
        c = analyze(u, sr, model)
        res["forms"]["切り出し"] = {"cut": cut_distance(u, render_midi(c.hits, c.kit, duration=u.size / sr)[: u.size], sr, 0, u.size)}
        save()
    print(f"{d.name}: {x.size / sr:.0f} 秒の曲、打 {res['hits']}、{time.time() - t0:.0f} 秒で", flush=True)
    return d.name, res


def table(res: list[tuple[str, dict]], more: bool = False) -> None:
    order = [*FORMS, *(MORE if more else ()), "切り出し", *(f"区切り・{n}" for n in IN_SECTIONS)]
    res = [(s, r) for s, r in res if all(n in r["forms"] for n in (*FORMS, *(MORE if more else ())))]
    if not res:
        print("全部の形がそろった曲が、まだ無い")
        return
    names = [n for n in order if all(n in r["forms"] for _, r in res)]
    full = [n for n in names if "ear" in res[0][1]["forms"][n]]
    print(f"{len(res)} 曲、計 {sum(r['seconds'] for _, r in res) / 60:.0f} 分、打 {sum(r['hits'] for _, r in res)}")
    V = {n: {k: np.array([r["forms"][n][k] for _, r in res]) for k in ("cut", *(("stft", "ear", "loudness", "missing", "extra") if n in full else ()))} for n in names}
    print("\n| 形 | 60 秒の STFT | 全体の STFT | 耳 | 聞こえ | 抜け | 余分 | いまより良い曲（耳／STFT） |\n" + "|---" * 8 + "|")
    for n in names:
        if n not in full:
            print(f"| {n} | {V[n]['cut'].mean():.3f} |  |  |  |  |  |  |")
            continue
        w = [int((V[n][k] < V["いま"][k] - 1e-9).sum()) for k in ("ear", "stft")]
        print(f"| {n} | {V[n]['cut'].mean():.3f} | {V[n]['stft'].mean():.3f} | {V[n]['ear'].mean():.3f} | {V[n]['loudness'].mean():.3f} | {V[n]['missing'].mean():.3f} | {V[n]['extra'].mean():.3f} | {w[0]}／{w[1]} |")
    print("\n| 形 | " + " | ".join(h[0] for h in HEADS) + " | 短く鳴る打 | 2 つ鳴る打 | 元に無い所で 2 つ鳴る打 |\n" + "|---" * (len(HEADS) + 4) + "|")
    for n in full:
        cells = []
        for h in HEADS:
            v = [r["forms"][n][h[0]] for _, r in res if r["forms"][n][h[0]]]
            cells.append(f"{np.mean([q[0] for q in v]):+.1f} dB（{sum(q[1] * q[2] for q in v) / sum(q[2] for q in v):.0%}）" if v else "-")
        for k in ("short", "double", "unfit"):
            s = np.array([v for _, r in res for v in r["forms"][n][k].values()], dtype=float).reshape(-1, 2).sum(axis=0)
            cells.append(f"{s[0] / max(s[1], 1):.1%}")
        print(f"| {n} | " + " | ".join(cells) + " |")
    print("\n| 曲 | " + " | ".join(f"{n}" for n in names) + " |\n" + "|---" * (len(names) + 1) + "|")
    for s, r in res:
        print(f"| {s} | " + " | ".join(f"{r['forms'][n]['cut']:.3f}" + (f"／{r['forms'][n]['ear']:.3f}" if n in full else "") for n in names) + " |")
    print("（60 秒の STFT／曲の全体の耳）")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems", type=Path)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--all-forms", action="store_true", help="`MORE` の形も測る")
    ap.add_argument("--sections", type=float, default=0.0, help="パート分けを、この秒数の区切りごとに行った形も測る")
    ap.add_argument("--table", action="store_true", help="できている曲だけで表を出す")
    a = ap.parse_args()
    want = {s for s in a.only.split(",") if s}
    dirs = [d for d in sorted(p for p in a.stems.iterdir() if p.is_dir()) if (not want or d.name in want) and find_stem(d)]
    tag = a.model.stem.split("_")[-1]
    if a.table:
        res = [(d.name, json.loads(p.read_text(encoding="utf-8"))) for d in dirs if (p := OUT / f"{tag}_{d.name}.json").exists()]
    else:
        res = pmap(one, [(d, str(a.model), tag, a.sections, a.all_forms) for d in dirs], workers=a.workers)
    table(res, a.all_forms)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
