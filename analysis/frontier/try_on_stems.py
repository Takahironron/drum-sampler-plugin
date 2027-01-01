#!/usr/bin/env python3
"""研究で効いた直しを、手元のステムで試して、聞き比べの WAV を書く（製品のコードは変えない）。

    python analysis/frontier/try_on_stems.py data/stems --model analysis/models/crnn_egmd_v7.onnx --before analysis/models/crnn_egmd_v6.onnx --whole --page data/results/kiki_a

上の形は、曲のドラムの最初から最後までで作り（`--whole`）、目隠しの聞き比べのページまで書く（`--page`）。どちらも付けないと、各曲のフォルダの `original_cut.wav`
（`run_eval.py --render` が書いた、60 秒ほどの元の音）を解析し、MIDI だけで鳴らした音を、同じフォルダに書く:

- `rerender_midi_fr0.wav`  いまの製品と同じ（比べる相手）
- `rerender_midi_fr1.wav`  **強さだけ**を直したもの。キットの音も形も、いまのまま。打ごとの MIDI の強さを、「鳴らした音」と「元の音」の聞こえの差が
  減るように、選び直す（強さで、鳴る音も替わる）
- `rerender_midi_fr1t.wav`  fr1 ＋ **強さの段ごとに、どの音を鳴らすかの表**を持たせたもの。キットの音は種類ごとに 48（いまは 24）。いまは「一番近い大きさの音」が
  鳴る所を、曲の打に合わせた表で決める。48 の音は、曲の打をひととおり代表するように選ぶ（`cover.py`。いまは、音量の順の区分ごとに 1 つ）。音そのものにも、ノートの数にも、
  手を付けていない
- `rerender_midi_fr1s.wav`  fr1 と同じ MIDI で、**キットの音をステレオで切り出した**もの（曲のフォルダのドラムの WAV がステレオのときだけ）。いまの製品は、
  キットの音がモノラルで、真ん中から鳴る。比べる元は、同じ区間をステレオのまま切った `original_cut_stereo.wav`（これも書く）
- `rerender_midi_fr1w.wav`  fr1t の音の中身だけを変えて、**左右を平均したときに消えた分の大きさ**を戻したもの（鳴るのは真ん中から。`energy.py` の `side`）。曲のドラムが
  ステレオのときだけ。オーバーヘッドや残響のように左右で違う音は、平均すると小さくなるので、元（ステレオ）と押し比べると、いまの再現はくもる
- `rerender_midi_fr1ts.wav`  fr1t ＋ ステレオ ＝ **おすすめの直しを、全部重ねたもの**

2027-01-02 から、`fr1`・`fr1t`（とステレオの形）には、次の 2 つも入っている（`fr1t` の、代表を選ぶ形も、この日から）:
- 「1 回叩くと 2 つ鳴る音」と「短く鳴る音」を避ける守り（`guard.py`）
- キットに入れる音を、ほかの太鼓と重なった所でも大きさが保たれるように切り出す形（`energy.py`。いまの分け方は、重なった所を小さめに切り出すので、キックの
  頭などがこもる）

`--more` を付けると、段の表を使わない 2 つ（聞き比べのページ 1 と同じもの）も書く:
- `rerender_midi_fr2.wav`  fr1 ＋ キットに入れる音も直したもの（音の選び直し、途切れた余韻、音の混ざり）
- `rerender_midi_fr3.wav`  fr2 ＋ **ノートを増やした**もの。同じ種類の打を、音色で別のノートに自動で分ける（General MIDI の表にある数まで: キック 2、
  スネア 3、ハイハット 3、タム 6、シンバル 7）。どの音を鳴らすかを、MIDI のノートでも選べる。キットの音の数は、ほぼ同じ
`--adapt` を付けると、`rerender_midi_fr4.wav`（fr3 ＋ 採譜を、その曲の音に合わせ直したもの。PyTorch と、`.onnx` の隣の `.best.pt` が要る）も書く。

`--whole` を付けると、60 秒の切り出しではなく、**曲のドラムの最初から最後まで**でキットを作って鳴らす。名前は `fw0`・`fw1`・`fw1t`（ステレオなら `fw1s`・`fw1ts` も）、
元は `original_cut_whole.wav`（と `original_cut_whole_stereo.wav`）。60 秒だと、キットの音の数に対して打が少なく、打の多くを「その打自身の音」で鳴らせてしまい、直した形が
実際より良く聞こえる。製品と同じ条件で聞くのは、こちら。`fw1t` の音の数は、曲の長さに合わせて増やす（4 分で 96）。強さは、`fr` の形より動かしにくくしてある（製品に入れるときの形。
`docs/research/フロンティア研究/実験/5_鳴らした音で直す.md` の 5 の (b2)）。

`--page <フォルダ>` を付けると、終わった後に、目隠しの聞き比べのページ（`blind_page.py`）まで作る。組は、12 問ずつで、次の 2 つか 3 つ:
- いま（`fw0`）と ①②③（`fw1t`）: 直しを、製品に入れるか
- 本作業の試し（`fwm`。72 音＋音色 ±2 dB ＝ `--kit-size 72 --match-timbre 2`）と ①②③（`fw1t`）: 入れるなら、どちらか
- `--before <前の採譜モデル>` も付けたとき: 前のモデル（`fwb`）と、`--model` のモデル（`fw0`）。どちらも、いまの鳴らし方 ＝ 手元で使うモデルを替えるか
元は、どの組でも、左右を平均したモノラルで鳴る（製品の再現と同じ、真ん中からの音どうしで比べるため）。

`--whole` で、ステレオのドラムの曲があれば、**2 つ目のページ（`<フォルダ>_stereo`。20 問。答えなくてもよい）**も作る。こちらは、プラグインの「元のステム」と同じように、元をステレオで
鳴らす。組は、10 問ずつで:
- 直した形（`fw1t`）と、消えた分の大きさを戻した形（`fw1w`）。どちらも真ん中から鳴る: 大きさを戻すだけで、くもりが減って聞こえるか
- `fw1w` と、キットの音をステレオにした形（`fw1ts`）: キットをステレオにする作りかえが、それよりはっきり良いか
ページに使わない形（① だけの `fw1`・`fw1s`）は、作らない（その分、速い）。

60 秒なら 1 曲 1〜2 分。`--whole` なら、ページまで入れて、曲の長さの 2.6 倍の時間（クラウドの CPU で、120 秒の曲が 311 秒）と、412 秒の曲でメモリ 6 GB。
`--jobs 2` で、2 曲ずつ同時に走る（メモリも 2 倍）。途中で止まったら、同じコマンドをもう一度走らせる（できている曲は飛ばす。採譜モデル・ドラムの WAV・
道具のコードのどれかが変わっていれば、作り直す）。上書きするのは、ここに挙げた名前のファイルと、`rerender_fw.json`（`fr` なら `rerender_fr.json`。できた曲の印）だけ。
音量は、どれも元の音の大きさにそろえてある（音割れしない範囲で）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # numpy を読む前に決める
    os.environ.setdefault(_k, "1")  # 小さい計算のくり返しなので、何本にも分けても速くならず、CPU を 2 倍あまり使うだけ（`--jobs` の方が速い）

import numpy as np  # noqa: E402

from drumeval.analyzer import analyze  # noqa: E402
from drumeval.extract import render_midi  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from drumeval.labels import Hit  # noqa: E402
from drumeval.stems import find_stem  # noqa: E402
from drumeval.timbre import match_timbre  # noqa: E402
from frontier import blind_page  # noqa: E402
from frontier.blind_page import gain_to  # noqa: E402
from frontier.compare_renders import measure, read  # noqa: E402
from frontier.cover import cover_kit  # noqa: E402
from frontier.energy import keep_energy, with_sounds  # noqa: E402
from frontier.exp6_refit import KEEP, STAY  # noqa: E402
from frontier.final import fit, ordered  # noqa: E402
from frontier.kits import build  # noqa: E402
from frontier.guard import fit_guarded  # noqa: E402
from frontier.notes import GM_NOTES, render_notes  # noqa: E402
from frontier.spread import items_of  # noqa: E402
from frontier.stereo import joined  # noqa: E402

SOUNDS = 48  # 段の表を持たせるときの、種類ごとの音の数（表が無いと、増やした分の多くは、どの強さでも鳴らない）
SOUNDS_PER_SEC = 96 / 240  # `--whole` のときの、曲の長さに合わせた音の数（4 分で 96。段は 127 なので、それが上限）
TRIAL_SOUNDS, TRIAL_DB = 72, 2.0  # 本作業の試し（`analyze_stem.py --kit-size 72 --match-timbre 2` ＝ `_v7_try`）
QUESTIONS = 12  # `--page` の、組ごとの問の数（12 問中 10 問が片方なら、差があると言える目安）
MONO = "元をモノラルに"
STEREO_QUESTIONS = 10  # 2 つ目のページ（元がステレオ）の、組ごとの問の数
COLUMNS = (("stft", "STFT"), ("ear", "耳"), ("loudness", "聞こえ"), ("less", "足りない"), ("more", "多い"), ("missing", "抜け"), ("extra", "余分"))


def stereo_cut(song: Path, x: np.ndarray, sr: int) -> np.ndarray | None:
    """`original_cut.wav` と同じ区間を、曲のフォルダのドラムの WAV から、ステレオのまま切り出す。モノラルのとき、見つからないときは None。"""
    import soundfile as sf

    path = find_stem(song)
    if path is None or sf.info(str(path)).channels < 2 or sf.info(str(path)).samplerate != sr:
        return None
    X = sf.read(str(path), dtype="float64", always_2d=True)[0][:, :2]
    m = X.mean(axis=1)
    n = m.size + x.size
    at = int(np.argmax(np.fft.irfft(np.fft.rfft(m, n) * np.conj(np.fft.rfft(x, n)), n)[: m.size]))  # いちばんよく重なる位置
    X = X[at : at + x.size]
    if len(X) < x.size or np.sqrt(np.mean((X.mean(axis=1) - x) ** 2)) > 0.02 * np.sqrt(np.mean(x**2)):
        return None
    return X if np.max(np.abs(X[:, 0] - X[:, 1])) > 1e-3 * np.max(np.abs(X)) else None


def whole_stem(song: Path) -> tuple[np.ndarray, int, np.ndarray | None]:
    """曲のフォルダのドラムの、最初から最後まで: (モノラル, サンプリング周波数, ステレオ。モノラルの曲では None)。"""
    import soundfile as sf

    X, sr = sf.read(str(find_stem(song)), dtype="float64", always_2d=True)
    x, X = X.mean(axis=1), X[:, :2]
    return x, sr, X if X.shape[1] == 2 and np.max(np.abs(X[:, 0] - X[:, 1])) > 1e-3 * np.max(np.abs(X)) else None


def renders(x: np.ndarray, sr: int, model: Path, adapt: bool, X: np.ndarray | None = None, more: bool = False, sounds: int = SOUNDS, stay: float = STAY,
            page: bool = False, before: Path | None = None):
    """(名前, 鳴らした音) を順に返す。`X` は、同じ区間のステレオの元（無ければ None）。`more` なら、fr2 と fr3 も。`sounds` は、段の表を持たせるときの音の数。
    `stay` は、強さが、測った大きさから離れる罰。`page` なら、聞き比べのページに使う形だけ（fr0、本作業の試し frm、fr1t。`before` があれば、そのモデルの frb も）。"""
    dur = x.size / sr

    def steps(raw: list[Hit]):
        a = analyze(x, sr, hits=raw)
        return a, build(a.parts, a.sep_stats, raw, sr)

    if page and before is not None:  # 先に済ませて捨てる（いまのモデルの解析を持ったままだと、7 分の曲で、メモリが 2 GB ほど余計に要る）
        m = steps(transcribe_onnx(x, sr, before))[1]
        yield "frb", render_midi(m.hits, m.kit, duration=dur)
        del m
    raw = transcribe_onnx(x, sr, model)
    a, b = steps(raw)
    yield "fr0", render_midi(b.hits, b.kit, duration=dur)
    if page:
        m = build(a.parts, a.sep_stats, raw, sr, kit_size=TRIAL_SOUNDS)
        yield "frm", render_midi(match_timbre(m.hits, m.levels_db, m.kit, {c: (v, sr) for c, v in a.parts.items() if c != "residual"}, TRIAL_DB), m.kit, duration=dur)
        del m  # 長い曲では、切り出した音だけで 1 GB 近い
    parts = keep_energy(a.parts, sr)  # ここから下（fr1…）は、キットの音の中身を、大きさが保たれるように配り直したものに替えて
    e = with_sounds(b, parts, sr)
    if not page:
        k = ordered(e.kit)
        R1 = fit_guarded(x, sr, k, items_of(e.hits, k), parts, stay, rounds=0)
        hs1 = R1.result()[0]
        yield "fr1", render_midi(hs1, R1.expanded(), duration=dur)
    k = ordered(cover_kit(e, x, sr, sounds))
    R = fit_guarded(x, sr, k, items_of(e.hits, k), parts, stay)
    hst = R.result()[0]
    yield "fr1t", render_midi(hst, R.expanded(), duration=dur)
    if X is not None:  # 打も、強さも、どの打の音を使うかも同じで、音の中身だけを替える（曲の全体の音は、1 組ずつ作って、切り出したら捨てる）
        recut = lambda kit, **kw: with_sounds(replace(e, kit=kit), keep_energy(a.parts, sr, **kw), sr).kit  # noqa: E731
        wide = recut(R.kit, side=0.5 * (X[:, 0] - X[:, 1]))
        yield "fr1w", render_midi(hst, R.expanded(wide), duration=dur)
        for name, hs, r in [("fr1ts", hst, R)] if page else [("fr1s", hs1, R1), ("fr1ts", hst, R)]:
            yield name, np.stack([render_midi(hs, r.expanded(recut(r.kit, onto=X[:, k])), duration=dur) for k in range(2)], axis=1)
    if more:
        for name, kw in (("fr2", {"steps": ("音", "継ぐ", "磨く")}), ("fr3", {"notes": GM_NOTES})):
            hs, kit, _ = fit(x, sr, b, **kw)
            yield name, render_notes(hs, kit, dur)
    if adapt:
        from frontier.exp7_all import adapted

        _, b = steps(adapted(x, sr, a))
        hs, kit, _ = fit(x, sr, b, notes=GM_NOTES)
        yield "fr4", render_notes(hs, kit, dur)


def level_to(x: np.ndarray, y: np.ndarray, sr: int) -> np.ndarray:
    """`y`（モノラルかステレオ）の音量を `x` にそろえる（物差しと同じ決め方）。最大値が 1 を超えるなら、その分だけ下げる。"""
    return (y * min(gain_to(x, y.reshape(len(y), -1).mean(axis=1), sr), 0.99 / (np.max(np.abs(y)) + 1e-9))).astype(np.float32)


def made_from(job: tuple) -> dict:
    """その曲の結果が、何から作られるか（採譜モデル、元の音、選んだ形、道具のコード）。同じなら、作り直さない。"""
    d, model, adapt, more, whole, page, before = job
    code = hashlib.sha1()
    for p in sorted([*Path(__file__).parent.glob("*.py"), *(Path(__file__).parents[1] / "drumeval").glob("*.py")]):
        code.update(p.read_bytes())
    src = (find_stem(d) if whole else d / "original_cut.wav").stat()
    return {"model": [model.name, model.stat().st_size], "source": [src.st_size, src.st_mtime_ns], "forms": [adapt, more, not page] + ([[before.name, before.stat().st_size]] if before else []), "code": code.hexdigest()}


def one_song_or_why(job: tuple) -> tuple[str, dict | None, dict, float | str]:
    """`one_song` と同じ。前に作ってあれば、その値を返す（秒は 0）。失敗したら (曲, None, {}, 理由)（1 曲の失敗で、残りの曲を止めない）。"""
    d, whole = job[0], job[4]
    note, made = d / f"rerender_{'fw' if whole else 'fr'}.json", made_from(job)
    if note.exists():
        old = json.loads(note.read_text(encoding="utf-8"))
        if old.get("made") == made and all((d / f"rerender_midi_{n}.wav").exists() for n in {*old["rows"], *old["sides"]} - {MONO}):
            return d.name, old["rows"], old["sides"], 0.0
        note.unlink()
    try:
        name, rows, sides, sec = one_song(job)
    except Exception as e:  # noqa: BLE001（メモリ不足、読めない WAV など。理由を出して、次の曲へ）
        return d.name, None, {}, f"{type(e).__name__}: {e}"
    note.write_text(json.dumps({"made": made, "rows": rows, "sides": sides}, ensure_ascii=False), encoding="utf-8")
    return name, rows, sides, sec


def one_song(job: tuple) -> tuple[str, dict, dict, float]:
    """1 曲分の WAV を書き、(曲, 種類ごとの距離, 左右を別々に測った「耳」, 秒) を返す。"""
    import soundfile as sf

    d, model, adapt, more, whole, page, before = job
    t0, name0 = time.time(), "original_cut_whole" if whole else "original_cut"
    os.environ["FRONTIER_MODEL"] = str(model)
    if whole:
        x, sr, X = whole_stem(d)
        sf.write(d / f"{name0}.wav", x.astype(np.float32), sr)
    else:
        x, sr = read(d / "original_cut.wav")
        X = None if page else stereo_cut(d, x, sr)  # 60 秒のページは、モノラルだけ
    if X is not None:
        sf.write(d / f"{name0}_stereo.wav", X.astype(np.float32), sr)
    rows: dict[str, dict[str, float]] = {}
    sides: dict[str, float] = {}
    mono = {}
    sounds = int(np.clip(round(SOUNDS_PER_SEC * x.size / sr), SOUNDS, 127)) if whole else SOUNDS
    for name, y in renders(x, sr, model, adapt, X, more, sounds, KEEP if whole else STAY, page, before):
        name = name.replace("fr", "fw") if whole else name
        sf.write(d / f"rerender_midi_{name}.wav", level_to(x, y, sr), sr)
        if y.ndim == 2 or name.endswith("w"):  # ステレオの元と比べる形は、左右をつないで、別に測る（真ん中の 60 秒。モノラルの音は、同じ音を両方から鳴らす）
            lo = max((x.size - 60 * sr) // 2, 0)
            both = lambda v: measure(joined(X[lo : lo + 60 * sr], sr), joined(blind_page.both(v)[lo : lo + 60 * sr], sr), sr)["ear"]  # noqa: E731, B023
            sides = sides or {MONO: both(x), **{n: both(v) for n, v in mono.items() if n[-1] not in "bm"}}
            sides[name] = both(y)
            continue
        mono[name] = y
        rows[name] = measure(x, y, sr)
    rows = dict(sorted(rows.items(), key=lambda r: not r[0].endswith("0")))  # いまの鳴らし方（fw0）を、表の先頭に
    return d.name, rows, sides, time.time() - t0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems", type=Path)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--songs", default="", help="a01,a03 のように、曲を絞る")
    ap.add_argument("--whole", action="store_true", help="60 秒の切り出しではなく、曲の最初から最後までで作る（fw0・fw1・fw1t …）")
    ap.add_argument("--jobs", type=int, default=1, help="同時に走らせる曲の数（`--whole` の 7 分の曲で、1 曲あたりメモリ 6 GB）")
    ap.add_argument("--more", action="store_true", help="段の表を使わない形（fr2）と、ノートを増やした形（fr3）も書く")
    ap.add_argument("--adapt", action="store_true")
    ap.add_argument("--out", type=Path, default=None, help="表を書く Markdown")
    ap.add_argument("--page", type=Path, default=None, help="終わったら、目隠しの聞き比べのページを、このフォルダに作る（ページに使う形だけを作る）")
    ap.add_argument("--before", type=Path, default=None, help="`--page` のとき、前の採譜モデル。`--model` との聞き比べの組も入れる")
    a = ap.parse_args()
    if not a.model.exists():
        ap.error(f"採譜モデルが無い: {a.model}")
    if a.before and not a.before.exists():
        ap.error(f"前の採譜モデルが無い: {a.before}")
    if a.before and not a.page:
        ap.error("--before は、--page と一緒に使う")
    second = a.page and a.page.with_name(a.page.name + "_stereo")
    for p in filter(None, (a.page, second)):
        if (p / "index.html").exists():
            ap.error(f"ページが、もうある: {p}（`--page` を、別の名前にする）")
    want = {s for s in a.songs.split(",") if s}
    ready = (lambda d: find_stem(d) is not None) if a.whole else (lambda d: (d / "original_cut.wav").exists())
    dirs = [d for d in sorted(p for p in a.stems.iterdir() if p.is_dir()) if (not want or d.name in want) and ready(d)]
    if not dirs:
        ap.error(f"{a.stems} の下に、" + ("ドラムの WAV のある曲のフォルダが無い" if a.whole else "original_cut.wav のある曲のフォルダが無い（先に run_eval.py --render）"))
    table: dict[str, dict[str, dict[str, float]]] = {}
    stereo: dict[str, dict[str, float]] = {}
    jobs, failed = [(d, a.model, a.adapt, a.more, a.whole, a.page is not None, a.before) for d in dirs], []
    print(f"{len(jobs)} 曲を処理する（1 曲終わるごとに、1 行出る）", flush=True)
    with ProcessPoolExecutor(max(a.jobs, 1)) if a.jobs > 1 else nullcontext() as ex:
        for name, rows, sides, sec in (ex.map(one_song_or_why, jobs) if ex else map(one_song_or_why, jobs)):
            if rows is None:
                failed.append(name)
                print(f"{name}: 失敗した（{sec}）。残りの曲を続ける", flush=True)
                continue
            table[name] = rows
            if sides:
                stereo[name] = sides
            print(f"{name}: " + "  ".join(f"{n} {r['ear']:.3f}" for n, r in rows.items()) + f"（耳 ＝ 聞こえ＋抜け＋余分。{f'{sec:.0f} 秒' if sec else '前に作ったもの'}）", flush=True)
    if not table:
        print("できた曲が無い", file=sys.stderr)
        return 1
    names = list(next(iter(table.values())))
    lines = ["| 曲 | " + " | ".join(f"{n} {label}" for _, label in COLUMNS[:2] for n in names) + " |", "|---" * (1 + 2 * len(names)) + "|"]
    for s, r in table.items():
        lines.append(f"| {s} | " + " | ".join(f"{r[n][k]:.3f}" for k, _ in COLUMNS[:2] for n in names) + " |")
    lines += ["", "| 平均 | " + " | ".join(label for _, label in COLUMNS) + " |", "|---" * (1 + len(COLUMNS)) + "|"]
    for n in names:
        lines.append(f"| {n} | " + " | ".join(f"{np.mean([r[n][k] for r in table.values()]):.3f}" for k, _ in COLUMNS) + " |")
    if stereo:
        keys = list(next(iter(stereo.values())))
        lines += ["", f"元をステレオで鳴らして、左右を別々に聞いたときの「耳」（ステレオの元があった {len(stereo)} 曲の、真ん中の 60 秒。名前の終わりが s でないものは、真ん中から鳴る）:", "",
                  "| 曲 | " + " | ".join(keys) + " |", "|---" * (1 + len(keys)) + "|"]
        lines += [f"| {s} | " + " | ".join(f"{r[k]:.3f}" for k in keys) + " |" for s, r in stereo.items()]
        lines.append("| 平均 | " + " | ".join(f"{np.mean([r[k] for r in stereo.values()]):.3f}" for k in keys) + " |")
    md = "\n".join(lines) + "\n"
    print("\n" + md)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(md, encoding="utf-8")
    if failed:
        print(f"できなかった曲: {'、'.join(failed)}（同じコマンドをもう一度走らせると、この曲だけをやり直す。メモリ不足なら `--jobs 1`）", flush=True)
    if a.page:
        w = "fw" if a.whole else "fr"
        also, labels = [f"{w}m:{w}1t"], [f"{w}0=いまの鳴らし方（採譜は {a.model.stem}）", f"{w}1t=直した形（①②③）", f"{w}m=本作業の試し（72 音＋音色）"]
        if a.before:
            also, labels = [*also, f"{w}b:{w}0"], [*labels, f"{w}b=いまの鳴らし方（採譜は {a.before.stem}）"]
        rest = ["--jobs", str(max(a.jobs, 1)), "--reveal", *(v for name in labels for v in ("--label", name))]
        make = lambda *args: blind_page.make(blind_page.parser().parse_args(["make", str(a.stems), *map(str, args), *rest]))  # noqa: E731
        rc = make(f"{w}0", f"{w}1t", *(v for p in also for v in ("--also", p)), "--original", "original_cut_whole" if a.whole else "original_cut",
                  "--questions", QUESTIONS, "--songs", ",".join(table), "--out", a.page)
        if rc or not (a.whole and stereo):
            return rc
        print("2 つ目のページ（元をステレオで鳴らす。答えなくてもよい）:", flush=True)
        rest += ["--label", f"{w}1w=直した形に、左右を平均して消えた分の大きさを戻したもの", "--label", f"{w}1ts=直した形で、キットの音をステレオにしたもの"]
        return make(f"{w}1t", f"{w}1w", "--also", f"{w}1w:{w}1ts", "--original", "original_cut_whole_stereo", "--questions", STEREO_QUESTIONS, "--songs", ",".join(stereo), "--out", second)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
