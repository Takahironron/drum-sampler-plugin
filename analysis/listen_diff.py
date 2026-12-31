#!/usr/bin/env python3
"""`run_eval.py --render` の 2 つの回の、**音の違う所だけ**を聞き比べる音を作る。

60 秒の音を 3 本（元、A の回、B の回）通して聞いても、どこが違うのかは、なかなか分からない（区分 A の聞き比べで、
「よく分からない」「曲ごとに違う」が続いた。2026-12-23）。この道具は、2 つの回の「MIDI だけで鳴らした音」
（`rerender_midi_<タグ>.wav` ＝ プラグインで鳴る音）を比べて、違いの大きい所を、大きい順に選び、1 か所ごとに
**合図の音 → 元 → A → B** の順に並べた WAV を、曲ごとに書く::

    python listen_diff.py data/stems --a v6k --b v6s

- 入力は、`run_eval.py … --render --tag <タグ>` が曲のフォルダに書いたもの: `original_cut.wav`（元）、
  `rerender_midi_<タグ>.wav`（2 つの回の分）。`hits_model_<タグ>.mid`（`--parts nmfd` の回が書く打点）が両方にあれば、
  1 か所ごとに、片方にしか無い打も書く。タグの無い回は、タグに `-` と書く。
- 出力は、`<ステムのフォルダの隣>/results/listen_<A>_vs_<B>/`（`--out-dir` で変えられる。ステムのフォルダの中には書かない）に、
  曲ごとの `<曲ID>.wav`、か所の一覧 `listen.md`、同じ中身と細かい数字の `listen.json`。**元の音が入るので、`data/` の外に
  置かない・コミットしない。** 同じフォルダに作り直すと、前の回の音と一覧は、今回のものに置き換わる。ただし、`listen.md` に
  答えが書いてあるか、答えを数えた `answers.md` があるフォルダには、作り直さずに止まる（`--overwrite` で、作り直す）。
- 答えは、`listen.md` の終わりの欄に書いて、`listen_answers.py <フォルダ>` で数える（順を伏せた回は、そこで、元に戻す）。
  欄の「一覧の番号」は、答えと一覧が同じ回のものかを確かめる印（消さない）。
- 音量は、評価の距離と同じ合わせ方（A と B の全体の RMS を、元に合わせる）。3 つの音には、同じ倍率を掛ける。

違う所の選び方（`difference_curve`、`pick_spots`）: A と B を、約 46 ms の窓の、帯域ごとの大きさ（パワーの 0.3 乗。聞こえる
大きさに近い）にして、帯域ごとの差を足す。全体の音量の差（打の多い回は、RMS を合わせると、ほかの打が少し小さくなる）は、
先に取り除く。帯域の差が、大きい方の 1 割（パワーで約 1.4 dB）より小さい分も、数えない。その差を、1 か所の長さ（既定 3 秒）の、
真ん中を重くした窓で均して、大きい所から順に、重ならないように取る。**元の音は、選ぶのに使わない**（どちらが元に近いかは、聞いて決める。距離だけで決めない ＝
`CLAUDE.md`）。1 か所ごとの「元との距離」は、聞いた答えと後で突き合わせるために、`listen.json` にだけ書く。

`--blind` を付けると、A と B の順を、か所ごとに入れ替える（どちらが先かは `listen.json` の `order`。`listen.md` には、
打の違いも書かない）。先入観なしで「1 つ目と 2 つ目の、どちらが元に近いか」を答えられる。順は、`--seed` と曲 ID と
か所の番号だけで決まるので、同じ材料なら、何度作っても同じ。

打が同じで、キットの音だけが違う回（キットの選び方の直しの前後）にも使える（違う所は、音で選ぶ）。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import zlib
from datetime import date
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drumeval import Hit, multi_resolution_stft_distance  # noqa: E402
from drumeval.labels import COARSE_CLASSES, load_hits_midi, to_coarse  # noqa: E402

N_BANDS = 30  # 帯域の数（30 Hz〜16 kHz を、メル尺度で等分）
LOUDNESS_POWER = 0.3  # パワー → 聞こえる大きさに近い量
DEAD_ZONE = 0.1  # 帯域ごとの大きさの差のうち、大きい方のこの割合より小さい分は、数えない（パワーで約 1.4 dB）
LOUD_CELL = 0.05  # 全体の音量の差を見積もるのに使う所: 両方の音が、最大の大きさのこの割合より大きい（帯域, コマ）
MIN_SCORE = 0.01  # 1 か所の差（元の平均の大きさに対する割合）が、これより小さければ、取らない
MATCH_SEC = 0.03  # 2 つの回の、同じ打とみなす時刻の差
SAME_TIME_SEC = 0.03  # ほかの種類の打と「同時」とみなす時刻の差（`second_pass.SAME_TIME_SEC` と同じ）
BEEP_SEC, BEEP_HZ, BEEP_LEVEL = 0.08, 880.0, 0.05  # か所の頭の合図
BEEP_GAP_SEC, GAP_SEC, BLOCK_GAP_SEC = 0.25, 0.4, 1.0  # 合図の後、音と音の間、か所とか所の間
FADE_SEC = 0.01  # 切り出した音の頭と終わりの坂
PEAK = 0.9  # 書き出す音の最大値
CLASS_JA = {"kick": "キック", "snare": "スネア", "hihat": "ハイハット", "tom": "タム", "cymbal": "シンバル"}


def read_mono(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    y, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return y.mean(axis=1), int(sr)


def match_rms(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    """y の RMS を x に合わせる（`run_eval.py` が距離を測るときと同じ合わせ方）。"""
    return y * ((np.sqrt(np.mean(x**2)) + 1e-9) / (np.sqrt(np.mean(y**2)) + 1e-9))


def band_loudness(x: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """帯域ごとの大きさ（[帯域, コマ]）と、コマの間隔（秒）。窓は約 46 ms（44.1 kHz で 2048 点）、間隔はその 4 分の 1。"""
    from scipy.signal import stft

    n_fft = int(2 ** round(np.log2(sr * 0.046)))
    hop = n_fft // 4
    _, _, z = stft(x, nperseg=n_fft, noverlap=n_fft - hop, window="hann", padded=True, boundary="zeros")
    power = np.abs(z) ** 2
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sr)
    mel_lo, mel_hi = (2595.0 * np.log10(1.0 + f / 700.0) for f in (30.0, min(16000.0, sr / 2.0)))
    edges = 700.0 * (10.0 ** (np.linspace(mel_lo, mel_hi, N_BANDS + 1) / 2595.0) - 1.0)
    idx = np.searchsorted(freqs, edges)
    bands = np.stack([power[idx[i] : max(idx[i + 1], idx[i] + 1)].sum(axis=0) for i in range(N_BANDS)])
    return bands**LOUDNESS_POWER, hop / sr


def difference_curve(a: np.ndarray, b: np.ndarray, ref: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """A と B の音の違いの大きさ（コマごと）と、コマの間隔（秒）。

    帯域ごとの大きさの差を足して、`ref`（元の音）の平均の大きさで割る。帯域の差のうち、大きい方の `DEAD_ZONE` の割合より
    小さい分は、数えない（同じ音は 0。同じ打の音量が約 1.4 dB より小さく違うだけの所も 0）。
    **全体の音量の差は、違いに数えない**: 打の多い回は、RMS を元に合わせると、ほかの打が全部、少し小さくなる。両方に音のある
    所の、大きさの比の中央値を、全体の音量の差とみなして、先に取り除く（聞き比べ用の音そのものには、手を付けない）。
    """
    la, hop_sec = band_loudness(a, sr)
    lb, _ = band_loudness(b, sr)
    lr, _ = band_loudness(ref, sr)
    both = np.minimum(la, lb) > LOUD_CELL * max(float(la.max()), float(lb.max()))
    if both.any():
        g = float(np.sqrt(np.median(la[both] / lb[both])))
        la, lb = la / g, lb * g
    d = np.maximum(np.abs(la - lb) - DEAD_ZONE * np.maximum(la, lb), 0.0)
    return d.sum(axis=0) / (float(lr.sum(axis=0).mean()) + 1e-12), hop_sec


def pick_spots(curve: np.ndarray, hop_sec: float, clip_sec: float, max_spots: int, min_score: float = MIN_SCORE) -> list[tuple[float, float]]:
    """違いの大きい所を、大きい順に、重ならないように取る。返り値は (開始の秒, 差の大きさ) の並び。

    1 か所の長さ `clip_sec` の、真ん中を重くした窓（ハン窓）で均した値が、最も大きい所から取る（違いが、切り出した音の
    真ん中に来る）。`min_score` より小さくなったら、やめる。
    """
    n = max(int(round(clip_sec / hop_sec)), 1)
    if curve.size < n:  # 曲が、1 か所の長さより短い: 全体を 1 か所として見る
        n = curve.size
    if n == 0:
        return []
    w = np.hanning(n + 2)[1:-1]
    score = np.correlate(curve, w / w.sum(), mode="valid")  # score[k] ＝ コマ k から始まる 1 か所の差
    free = np.ones(score.size, dtype=bool)
    spots: list[tuple[float, float]] = []
    while len(spots) < max_spots and free.any():
        k = int(np.argmax(np.where(free, score, -np.inf)))
        if score[k] < min_score:
            break
        spots.append((k * hop_sec, float(score[k])))
        free[max(k - n + 1, 0) : k + n] = False  # これと重なる始まり方を、全部外す
    return spots


def hit_differences(hits_a: list[Hit], hits_b: list[Hit], tolerance: float = MATCH_SEC) -> tuple[list[Hit], list[Hit]]:
    """A にだけある打と、B にだけある打（種類ごとに、時刻の差が `tolerance` 以内の打を 1 対 1 で組にして、残った打）。"""
    import mir_eval

    only_a: list[Hit] = []
    only_b: list[Hit] = []
    for c in sorted({to_coarse(h.cls) for h in [*hits_a, *hits_b]}):
        ha = sorted((h for h in hits_a if to_coarse(h.cls) == c), key=lambda h: h.time)
        hb = sorted((h for h in hits_b if to_coarse(h.cls) == c), key=lambda h: h.time)
        pairs = mir_eval.util.match_events(np.array([h.time for h in ha]), np.array([h.time for h in hb]), tolerance) if ha and hb else []
        used_a, used_b = {i for i, _ in pairs}, {j for _, j in pairs}
        only_a += [h for i, h in enumerate(ha) if i not in used_a]
        only_b += [h for j, h in enumerate(hb) if j not in used_b]
    return sorted(only_a, key=lambda h: h.time), sorted(only_b, key=lambda h: h.time)


def with_other_class(hit: Hit, hits: list[Hit]) -> bool:
    """その打と同時（`SAME_TIME_SEC` 以内）に、同じ回の、ほかの種類の打があるか。"""
    return any(to_coarse(h.cls) != to_coarse(hit.cls) and abs(h.time - hit.time) < SAME_TIME_SEC for h in hits)


def _segment(x: np.ndarray, sr: int, start: float, clip_sec: float) -> np.ndarray:
    a = int(round(start * sr))
    seg = np.array(x[a : a + int(round(clip_sec * sr))], dtype=np.float64)
    n = min(int(FADE_SEC * sr), seg.size // 2)
    if n > 0:
        ramp = np.linspace(0.0, 1.0, n, endpoint=False)
        seg[:n] *= ramp
        seg[-n:] *= ramp[::-1]
    return seg


def build_clip(tracks: list[np.ndarray], sr: int, starts: list[float], clip_sec: float, orders: list[tuple[int, ...]], beep: bool = True) -> tuple[np.ndarray, list[float]]:
    """か所ごとに、合図 → `tracks[order[0]]` → `tracks[order[1]]` → … の順に並べた音と、か所ごとの、その音の中の開始の秒。

    全部の音に同じ倍率を掛けて、最大値を `PEAK` にする（音どうしの音量の関係は、変えない）。合図の音量は、その後で決まった値。
    """
    segs = [[_segment(tracks[i], sr, s, clip_sec) for i in order] for s, order in zip(starts, orders)]
    peak = max((float(np.max(np.abs(g))) for block in segs for g in block if g.size), default=0.0)
    gain = PEAK / peak if peak > 0 else 1.0
    t = np.arange(int(BEEP_SEC * sr)) / sr
    tone = BEEP_LEVEL * np.sin(2 * np.pi * BEEP_HZ * t) * np.hanning(t.size) if beep else np.zeros(0)
    silence = lambda sec: np.zeros(int(round(sec * sr)))  # noqa: E731
    out: list[np.ndarray] = []
    at: list[float] = []
    n = 0
    for block in segs:
        at.append(n / sr)
        parts = [tone, silence(BEEP_GAP_SEC)] if beep else []
        for k, g in enumerate(block):
            parts += [g * gain, silence(GAP_SEC if k < len(block) - 1 else BLOCK_GAP_SEC)]
        out += parts
        n += sum(p.size for p in parts)
    return (np.concatenate(out) if out else np.zeros(0)), at


def blind_order(seed: int, song_id: str, spot: int) -> tuple[str, str]:
    """`--blind` のときの、そのか所の A と B の順（種と、曲 ID と、か所の番号だけで決まる）。"""
    rng = np.random.default_rng([seed, zlib.crc32(song_id.encode("utf-8")), spot])
    return ("a", "b") if rng.random() < 0.5 else ("b", "a")


def _tagged(name: str, tag: str, ext: str) -> str:
    return f"{name}.{ext}" if tag in ("", "-") else f"{name}_{tag}.{ext}"


def _hit_dict(h: Hit, hits: list[Hit], t0: float) -> dict:
    return {"cls": to_coarse(h.cls), "time": round(h.time, 4), "in_clip": round(h.time - t0, 3), "velocity": h.velocity, "with_other": with_other_class(h, hits)}


def compare_song(song_dir: Path, song_id: str, tag_a: str, tag_b: str, name: str, clip_sec: float, max_spots: int,
                 blind: bool, seed: int, beep: bool, out_dir: Path) -> dict | str:
    """1 曲の聞き比べ用の音を書く。返り値は、その曲の結果（`listen.json` の 1 曲分）。材料が足りなければ、理由の文字列。"""
    paths = [song_dir / "original_cut.wav", song_dir / _tagged(name, tag_a, "wav"), song_dir / _tagged(name, tag_b, "wav")]
    missing = [p.name for p in paths if not p.exists()]
    if missing:
        return "無いファイル: " + "、".join(missing)
    (x, sr), (ya, sr_a), (yb, sr_b) = (read_mono(p) for p in paths)
    if not sr == sr_a == sr_b:
        return f"サンプリング周波数が違う（{sr}・{sr_a}・{sr_b}）"
    n = min(x.size, ya.size, yb.size)
    if n == 0 or not np.any(x[:n]):
        return "元の音が空"
    note = ""
    if max(x.size, ya.size, yb.size) - n > 0.1 * sr:
        note = f"長さが違う（{x.size / sr:.1f}・{ya.size / sr:.1f}・{yb.size / sr:.1f} 秒）。短い方に合わせた ＝ 2 つの回の区間が同じかを確かめる"
    x, ya, yb = x[:n], match_rms(ya[:n], x[:n]), match_rms(yb[:n], x[:n])
    curve, hop_sec = difference_curve(ya, yb, x, sr)
    clip = min(clip_sec, n / sr)
    spots = pick_spots(curve, hop_sec, clip, max_spots)

    midi = [song_dir / _tagged("hits_model", tag, "mid") for tag in (tag_a, tag_b)]
    hits = [load_hits_midi(p) for p in midi] if all(p.exists() for p in midi) else None
    only = hit_differences(*hits) if hits else None

    orders = [blind_order(seed, song_id, k + 1) if blind else ("a", "b") for k in range(len(spots))]
    index = {"a": 1, "b": 2}
    audio, at = build_clip([x, ya, yb], sr, [s for s, _ in spots], clip, [(0, *(index[o] for o in order)) for order in orders], beep=beep)
    rows = []
    for k, ((start, score), order) in enumerate(zip(spots, orders)):
        a0, a1 = int(round(start * sr)), int(round((start + clip) * sr))
        row = {"n": k + 1, "song_sec": round(start, 3), "file_sec": round(at[k], 3), "score": round(score, 4), "order": list(order),
               "dist_a": round(multi_resolution_stft_distance(x[a0:a1], ya[a0:a1])["total"], 4),
               "dist_b": round(multi_resolution_stft_distance(x[a0:a1], yb[a0:a1])["total"], 4)}
        if hits and only:
            for key, own, lst in (("only_a", hits[0], only[0]), ("only_b", hits[1], only[1])):
                row[key] = [_hit_dict(h, own, start) for h in lst if start <= h.time < start + clip]
        rows.append(row)
    out = {"id": song_id, "seconds": round(n / sr, 2), "difference": round(float(curve.mean()), 5), "spots": rows}
    if note:
        out["note"] = note
    if only:
        for key, lst in (("only_a", only[0]), ("only_b", only[1])):
            out[key] = {c: sum(1 for h in lst if to_coarse(h.cls) == c) for c in COARSE_CLASSES if any(to_coarse(h.cls) == c for h in lst)}
    if rows:
        import soundfile as sf

        out["file"] = f"{song_id}.wav"
        out["clip_sec"] = round(clip, 3)
        sf.write(str(out_dir / out["file"]), audio.astype(np.float32), sr)
    return out


def previous_files(out_dir: Path) -> set[str]:
    """そのフォルダに、前の回のこの道具が書いた WAV の名前（前の `listen.json` に書いてあるものだけ。ほかのファイルには触らない）。"""
    try:
        old = json.loads((out_dir / "listen.json").read_text(encoding="utf-8"))
        names = {s["file"] for s in old["songs"] if "file" in s}
    except (OSError, ValueError, KeyError, TypeError):
        return set()
    return {n for n in names if isinstance(n, str) and Path(n).name == n and n.endswith(".wav")}


ANSWER_HEADING = "## 答えの書き方"
KEY_LABEL = "一覧の番号"
_TOKEN = re.compile(r"(\d+)=([12AaBb=?]?)")
_SEPARATORS = re.compile(r"[\s,、]+")
_LEAD = re.compile(r"^[\s>`*・-]+")


def list_key(result: dict) -> str:
    """一覧（どの曲の、どの位置を、どの順で並べたか）から決まる 8 桁の番号。

    答えの欄に書いておいて、答えを読むときに、`listen.json` の番号と比べる（別の回の一覧で、順を元に戻すと、
    A と B が、でたらめに入れ替わる。それを、黙って通さない）。
    """
    parts = [result["a"], result["b"], result["name"], f"{result['clip_sec']:g}", str(bool(result["blind"])), str(result["seed"])]
    for s in result["songs"]:
        for r in s.get("spots", []):
            parts.append(f"{s['id']}|{r['n']}|{r['song_sec']:.3f}|{''.join(r['order'])}")
    return f"{zlib.crc32(chr(10).join(parts).encode('utf-8')):08x}"


def parse_answers(text: str, spots: dict[str, list[int]], blind: bool) -> dict:
    """答えの文字を読む（`listen.md` の終わりの欄、か、それを写した文字）。

    - 答えの行: `<曲ID>: 1=2 2=1 3== 4=?`。値は `1`・`2`（1 つ目・2 つ目が元に近い）、`A`・`B`（順を伏せていない回だけ）、
      `=`（同じに聞こえる）、`?`（分からない）。値の無いか所（`3=`）は、答えなし。全角の字も読む。
    - 言葉の行: `<曲ID> の <か所>: 文`（「の」は、無くてもよい）。
    - `一覧の番号: xxxxxxxx` の行があれば、その番号。

    戻り値: `answers`（{(曲ID, か所): 値}）、`notes`（{(曲ID, か所): [文]}）、`key`（番号。無ければ None）、
    `problems`（読めなかった所の説明）、`unread`（どれにも当たらなかった行）。同じか所に、違う答えが 2 つあれば、数えない。
    """
    ids = sorted(spots, key=len, reverse=True)  # 長い ID から比べる（a1 と a10）
    answers: dict[tuple[str, int], str] = {}
    notes: dict[tuple[str, int], list[str]] = {}
    problems: list[str] = []
    unread: list[str] = []
    clash: set[tuple[str, int]] = set()
    key = None
    for raw in text.splitlines():
        line = _LEAD.sub("", unicodedata.normalize("NFKC", raw)).strip().rstrip("`").strip()
        if not line:
            continue
        m = re.fullmatch(rf"{KEY_LABEL}\s*:\s*([0-9a-fA-F]{{8}})\b.*", line)
        if m:
            key = m.group(1).lower()
            continue
        sid = next((i for i in ids if line.startswith(i)), None)
        rest = line[len(sid):] if sid else ""
        m_answers = re.fullmatch(r"\s*:\s*(.*)", rest) if sid else None
        m_note = re.fullmatch(r"\s*の?\s*(\d+)\s*:\s*(\S.*)", rest) if sid else None
        if m_answers:
            for token in (t for t in _SEPARATORS.split(m_answers.group(1)) if t):
                m = _TOKEN.fullmatch(token)
                if not m:
                    problems.append(f"{sid}: 読めない書き方「{token}」（か所の番号 = 答え、の形で。間を空けない）")
                    continue
                n, value = int(m.group(1)), m.group(2).upper()
                if n not in spots[sid]:
                    problems.append(f"{sid}: か所 {n} は、一覧に無い")
                elif not value:
                    continue
                elif blind and value in ("A", "B"):
                    problems.append(f"{sid} の {n}: 順を伏せた回の答えは、1 か 2 で書く（「{value}」は、数えない）")
                elif (sid, n) in clash:
                    continue
                elif answers.get((sid, n), value) != value:
                    problems.append(f"{sid} の {n}: 答えが 2 つある（{answers[(sid, n)]} と {value}）。数えない")
                    del answers[(sid, n)]
                    clash.add((sid, n))
                else:
                    answers[(sid, n)] = value
        elif m_note:
            n = int(m_note.group(1))
            if n not in spots[sid]:
                problems.append(f"{sid}: か所 {n} は、一覧に無い（言葉の行）")
            else:
                cut = re.split(r"[:：]", raw, maxsplit=1)  # 言葉は、書いた字のまま（全角を直さない）
                notes.setdefault((sid, n), []).append(cut[1].strip() if len(cut) == 2 else m_note.group(2))
        elif re.fullmatch(r"\S+\s*:\s*(\d+=\S*\s*)+", line):
            problems.append(f"一覧に無い曲の答え: {line.split(':')[0].strip()}")
        else:
            unread.append(raw.strip())
    return {"answers": answers, "notes": notes, "key": key, "problems": problems, "unread": unread}


def answer_area(text: str) -> str:
    """`listen.md` の文字から、答えを書く所（最後の「答えの書き方」の見出しより後）だけを取る。見出しが無ければ、全部。"""
    at = text.rfind(ANSWER_HEADING)
    return text if at < 0 else text[at + len(ANSWER_HEADING):]


def has_answers(text: str) -> bool:
    """その `listen.md` の答えの欄に、手が入っているか（作り直しで、答えを消さないための確かめ）。

    手の入っていない欄は、見出しの後が、説明の 1 段落、囲みの中に「一覧の番号」と、値の無い行（`<曲ID>: 1= 2= 3=`）だけ、
    囲みの後は空。それ以外は、何か書いてある（答え、言葉、読めない書き方も）とみなす。欄そのものが無ければ、書く所が無い。
    """
    if ANSWER_HEADING not in text:
        return False
    lines = answer_area(text).splitlines()
    fences = [k for k, line in enumerate(lines) if line.strip().startswith("```")]
    if len(fences) != 2:
        return True
    before, inside, after = ([line.strip() for line in part if line.strip()]
                             for part in (lines[: fences[0]], lines[fences[0] + 1 : fences[1]], lines[fences[1] + 1 :]))
    empty = re.compile(rf"{KEY_LABEL}: [0-9a-f]{{8}}|\S+: (?:\d+= )*\d+=")
    return len(before) != 1 or bool(after) or any(not empty.fullmatch(line) for line in inside)


def mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:04.1f}"


def hits_text(lst: list[dict]) -> str:
    """片方にだけある打を、種類ごとに: 「ハイハット 3（ほかの種類の打と同時 1）」。"""
    parts = []
    for c in COARSE_CLASSES:
        own = [h for h in lst if h["cls"] == c]
        if own:
            same = sum(1 for h in own if h["with_other"])
            parts.append(f"{CLASS_JA.get(c, c)} {len(own)}" + (f"（ほかの種類の打と同時 {same}）" if same else ""))
    return "、".join(parts)


def _count_text(d: dict[str, int] | None) -> str:
    if d is None:
        return "—"
    return " ".join(f"{c[:2]}{n}" for c, n in d.items()) or "0"


def to_markdown(result: dict) -> str:
    a, b, blind = result["a"], result["b"], result["blind"]
    songs = [s for s in result["songs"] if s.get("spots")]
    first, second = ("1 つ目", "2 つ目") if blind else (f"A（{a}）", f"B（{b}）")
    block = (BEEP_SEC + BEEP_GAP_SEC if result["beep"] else 0.0) + 3 * result["clip_sec"] + 2 * GAP_SEC + BLOCK_GAP_SEC
    lines = [f"# 聞き比べ用の音: {a} と {b} の、違う所（{date.today().isoformat()}）", "",
             f"- 比べた音: `{_tagged(result['name'], a, 'wav')}`（A）と `{_tagged(result['name'], b, 'wav')}`（B）。元は `original_cut.wav`。",
             f"- 曲ごとの WAV は、違いの大きい所を、大きい順に並べたもの。1 か所は、" + ("合図の音 → " if result["beep"] else "")
             + f"**元 → {first} → {second}**（{result['clip_sec']:g} 秒ずつ。1 か所で約 {block:.0f} 秒）。",
             "- 音量は、A と B の全体の RMS を元に合わせてから、3 つに同じ倍率を掛けてある。",
             "- 違う所は、A と B の音だけで選んでいる（元の音は、選ぶのに使わない）。どちらが元に近いかは、聞いて決める。"]
    if blind:
        lines.append(f"- **A と B の順は、か所ごとに入れ替えてある**（`--blind`、種 {result['seed']}）。どちらが先かは `listen.json` の `order`（聞いた後で見る）。")
    lines += ["", "## 曲ごと", "",
              "| 曲 | 長さ（秒） | か所の数 | 違いの大きさ（全体の平均 ×100） |" + ("" if blind else f" {a} にだけある打 | {b} にだけある打 |"),
              "|---|---|---|---|" + ("" if blind else "---|---|")]
    for s in result["songs"]:
        lines.append(f"| {s['id']} | {s['seconds']:.0f} | {len(s.get('spots', []))} | {s['difference'] * 100:.2f} |"
                     + ("" if blind else f" {_count_text(s.get('only_a'))} | {_count_text(s.get('only_b'))} |"))
    if result["skipped"]:
        lines += ["", "飛ばした曲: " + "、".join(f"{k}（{v}）" for k, v in result["skipped"].items()) + "。"]
    notes = [f"{s['id']}: {s['note']}" for s in result["songs"] if s.get("note")]
    if notes:
        lines += ["", "注意: " + "。".join(notes) + "。"]
    if not blind:
        lines += ["", "- 「にだけある打」は、打点の MIDI（`hits_model_<タグ>.mid`）の比べ（同じ種類で、30 ms 以内の打を同じ打とみなす）。"
                  "ki＝キック、sn＝スネア、hi＝ハイハット、to＝タム、cy＝シンバル。— は、MIDI が無い。",
                  "- 打が同じでも、キットの音が違えば、音は違う（か所の欄が空の所）。"]
    for s in songs:
        lines += ["", f"## {s['id']}（`{s['file']}`）", "",
                  "| か所 | WAV の中の位置 | 曲の中の位置 | 違いの大きさ ×100 |" + ("" if blind else f" {a} にだけある打 | {b} にだけある打 |"),
                  "|---|---|---|---|" + ("" if blind else "---|---|")]
        for r in s["spots"]:
            lines.append(f"| {r['n']} | {mmss(r['file_sec'])} | {mmss(r['song_sec'])}〜{mmss(r['song_sec'] + s['clip_sec'])} | {r['score'] * 100:.1f} |"
                         + ("" if blind else f" {hits_text(r.get('only_a', []))} | {hits_text(r.get('only_b', []))} |"))
    if songs:
        choices = "`1`（1 つ目が元に近い）・`2`（2 つ目が近い）" if blind else "`A`・`B`（元に近い方）"
        filled = "1=2 2=1 3== 4=?" if blind else "1=B 2=A 3== 4=?"
        example = "2 つ目で、元に無い音が鳴る" if blind else "B で、元に無いハイハットが鳴る"
        lines += ["", ANSWER_HEADING, "",
                  f"1 か所ごとに、`=` の後に、{choices}・`=`（同じに聞こえる）・`?`（分からない）のどれかを書く（例: `{filled}`。間を空けない。"
                  f"書かないか所は、空のまま）。気になった所は、欄の下に、言葉で足す（例: `{songs[0]['id']} の 1: {example}`）。"
                  f"「{KEY_LABEL}」の行は、消さない。書いて保存したら、`python analysis/listen_answers.py <このフォルダ>` で、数えた表（`answers.md`）ができる。",
                  "", "```", f"{KEY_LABEL}: {result.get('key') or list_key(result)}"]
        lines += [f"{s['id']}: " + " ".join(f"{r['n']}=" for r in s["spots"]) for s in songs]
        lines += ["```"]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="run_eval.py --render の 2 つの回の、音の違う所だけを「元 → A → B」に並べた聞き比べ用の WAV を作る")
    ap.add_argument("stems_dir", help="評価用ステムのフォルダ（run_eval.py に渡したもの。曲ごとのフォルダに original_cut.wav と rerender_midi_<タグ>.wav がある）")
    ap.add_argument("--a", required=True, help="A の回のタグ（run_eval.py の --tag。タグなしの回は -）")
    ap.add_argument("--b", required=True, help="B の回のタグ")
    ap.add_argument("--name", default="rerender_midi", help="比べる音の名前（既定は rerender_midi ＝ MIDI だけで鳴らした音。rerender_parts なども）")
    ap.add_argument("--out-dir", default=None, help="書き出すフォルダ（既定: <ステムのフォルダの隣>/results/listen_<A>_vs_<B>）")
    ap.add_argument("--spots", type=int, default=6, help="1 曲から取るか所の数の上限（既定 6）")
    ap.add_argument("--clip-sec", type=float, default=3.0, help="1 か所の長さ（秒。既定 3）")
    ap.add_argument("--only", default=None, help="この曲だけ（曲 ID をコンマ区切りで）")
    ap.add_argument("--blind", action="store_true", help="A と B の順を、か所ごとに入れ替える（順は listen.json に書く。listen.md には、打の違いを書かない）")
    ap.add_argument("--seed", type=int, default=0, help="--blind の順を決める種（既定 0）")
    ap.add_argument("--no-beep", action="store_true", help="か所の頭の合図の音を入れない")
    ap.add_argument("--overwrite", action="store_true", help="答えの書いてある listen.md や、答えを数えた answers.md があっても、作り直す（前の答えは消える）")
    args = ap.parse_args(argv)

    stems_dir = Path(args.stems_dir)
    if not stems_dir.is_dir():
        print(f"フォルダが無い: {stems_dir}", file=sys.stderr)
        return 1
    if args.a == args.b:
        print("--a と --b が同じ。比べる 2 つの回のタグを書く", file=sys.stderr)
        return 1
    if args.spots < 1 or args.clip_sec <= 0:
        print("--spots は 1 以上、--clip-sec は 0 より大きい値", file=sys.stderr)
        return 1
    label = lambda tag: "notag" if tag in ("", "-") else tag  # noqa: E731
    out_dir = Path(args.out_dir) if args.out_dir else stems_dir.resolve().parent / "results" / f"listen_{label(args.a)}_vs_{label(args.b)}"
    if out_dir.resolve() == stems_dir.resolve() or stems_dir.resolve() in out_dir.resolve().parents:
        print(f"書き出すフォルダは、ステムのフォルダの外にする（中に置くと、評価の道具が、曲として拾う）: {out_dir}", file=sys.stderr)
        return 1
    old_list, counted = out_dir / "listen.md", [out_dir / "answers.md", out_dir / "answers.json"]
    written = old_list.is_file() and has_answers(old_list.read_text(encoding="utf-8", errors="replace"))
    if (written or any(p.exists() for p in counted)) and not args.overwrite:
        print(f"答えのあるフォルダ: {out_dir}（" + ("listen.md に、答えが書いてある" if written else "答えを数えた answers.md がある") + "）\n"
              "作り直すと、答えと一覧が合わなくなるので、止めた。答えを残すなら、--out-dir で別のフォルダに作る。"
              "消してよければ --overwrite（listen.md と answers.md を作り直す・消す）", file=sys.stderr)
        return 1
    wanted = {w.strip() for w in args.only.split(",") if w.strip()} if args.only else None
    dirs = [p for p in sorted(stems_dir.iterdir()) if p.is_dir() and (p / "original_cut.wav").exists() and (wanted is None or p.name in wanted)]
    if not dirs:
        print(f"original_cut.wav のある曲のフォルダが無い: {stems_dir}（先に run_eval.py … --render --tag <タグ> を、2 つの回で走らせる）", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)
    before = previous_files(out_dir)
    result: dict = {"a": args.a, "b": args.b, "name": args.name, "clip_sec": args.clip_sec, "blind": args.blind, "seed": args.seed,
                    "beep": not args.no_beep, "songs": [], "skipped": {}}
    for d in dirs:
        print(f"{d.name} ...", file=sys.stderr)
        r = compare_song(d, d.name, args.a, args.b, args.name, args.clip_sec, args.spots, args.blind, args.seed, not args.no_beep, out_dir)
        if isinstance(r, str):
            result["skipped"][d.name] = r
        else:
            result["songs"].append(r)
    if not result["songs"]:
        for k, v in result["skipped"].items():
            print(f"  {k}: {v}", file=sys.stderr)
        print("比べられる曲が無い（タグと --name を確かめる）", file=sys.stderr)
        return 1
    for name in before - {s["file"] for s in result["songs"] if "file" in s}:
        (out_dir / name).unlink(missing_ok=True)  # 前の回に、この道具が書いて、今回は書かなかった音（フォルダの中身を、一覧と合わせる）
    for p in counted:
        p.unlink(missing_ok=True)  # 前の一覧の答え（ここまで来るのは、答えが無いか、--overwrite のとき）
    result["key"] = list_key(result)
    (out_dir / "listen.json").write_text(json.dumps(result, ensure_ascii=False, indent=1), encoding="utf-8")
    (out_dir / "listen.md").write_text(to_markdown(result), encoding="utf-8")
    n_spots = sum(len(s["spots"]) for s in result["songs"])
    print(f"書き出した: {out_dir}（{len(result['songs'])} 曲、{n_spots} か所。一覧は listen.md）", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
