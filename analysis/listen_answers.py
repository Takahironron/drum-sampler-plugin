"""聞き比べの答え（`listen_diff.py` の `listen.md` の終わりの欄）を読んで、どちらの回が元に近いと聞こえたかを数える。

    python listen_answers.py data/results/listen_v6k_vs_v6s
    python listen_answers.py data/results/listen_v6k_vs_v6s --answers 答え.txt

- 読むもの: フォルダの `listen.json`（か所ごとの、2 つの回の順と、打の違い）と、答え。答えは、フォルダの `listen.md` の
  終わりの欄に書いたもの。`--answers` で、別のテキストファイル（欄を写した文字。チャットに貼った答えを、クラウドで数えるとき）。
- 答えの行は、`<曲ID>: 1=2 2=1 3== 4=?`（か所の番号 `=` 答え。間を空けない）。答えは、`1`＝1 つ目が元に近い、`2`＝2 つ目が近い、
  `=`＝同じに聞こえる、`?`＝分からない。順を伏せていない回（`--blind` なし）は、`A`・`B` でもよい。書いていないか所（`3=`）は、
  「答えなし」。全角の字も読む。
- 言葉で書いたことは、`<曲ID> の <か所>: …` の行（例: `a03 の 2: 2 つ目で、元に無い音が鳴る`）。か所の表に、そのか所の順と
  並べて出す（「2 つ目」が、どちらの回かが分かる）。
- **順を伏せた回は、ここで初めて、1 つ目・2 つ目を、A・B に直す。** 欄の「一覧の番号」が、`listen.json` の一覧と合わなければ、
  止まる（別の回の一覧で直すと、A と B が、でたらめに入れ替わる）。番号の行が無いときは、確かめずに進めて、そう書く。
- 書くもの: 同じフォルダの `answers.md`（まとめ、曲ごとの数、か所ごとの表）と `answers.json`。まとめは、画面にも出す。
  音は入らない（曲の ID と、打の位置と、書いた言葉だけ）。
- 数え方: か所ごとの答えを、A が元に近い／B が元に近い／同じ／分からない／答えなし、に分ける。か所は、同じ曲の中で、
  似た違いが並ぶ（独立ではない）ので、曲ごとに、どちらが多いかも数える。
- 距離との突き合わせ: A か B と答えたか所で、その 3 秒の「元との距離」（`listen.json` の `dist_a`・`dist_b`）の小さい方と、
  答えが、同じ向きかを数える（距離が、聞こえ方と合うかの材料。2026-12-23 の聞き比べでは、合わなかった）。
- 打の違いの種類ごと: か所を、2 つの回の打の違い（`listen.json` の `only_a`・`only_b` ＝ そのか所の中の、片方にだけある打）で
  3 つに分けて、答えを数える。打は同じ（音だけが違う）／片方にだけある打が、どれも、ほかの種類の打と同時／離れた打がある。
  採譜の 2 段目の聞き比べで、「スネアの位置に足したハイハット」のか所と、「何も無い所に足したハイハット」のか所の、
  どちらが、どう聞こえたかを分けて見るため（2026-12-25。足した打の当たりの割合は、この 2 つで違う）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from listen_diff import ANSWER_HEADING, KEY_LABEL, SAME_TIME_SEC, mmss, answer_area, hits_text, list_key, parse_answers  # noqa: E402

HEARD = ("a", "b", "same", "unknown", "none")
HIT_KINDS = ("same_hits", "with_other", "apart", "no_midi")  # か所の、2 つの回の打の違いの種類（`hit_kind`）
HIT_KIND_JA = {"same_hits": "打は同じ（音だけが違う）", "with_other": "片方にだけある打が、どれも、ほかの種類の打と同時",
               "apart": "片方にだけある打に、ほかの種類の打から離れたものがある", "no_midi": "打点の MIDI が無い"}


def heard_side(value: str | None, order: list[str]) -> str:
    """答えの値を、"a"・"b"（元に近いと聞こえた回）・"same"・"unknown"・"none"（答えなし）に直す。`1`・`2` は、そのか所の順で。"""
    if value is None:
        return "none"
    if value == "=":
        return "same"
    if value == "?":
        return "unknown"
    if value in ("A", "B"):
        return value.lower()
    return order[int(value) - 1]


def closer_by_distance(spot: dict) -> str | None:
    """そのか所で、元との距離が小さい方（"a"・"b"）。同じなら None。"""
    if spot["dist_a"] == spot["dist_b"]:
        return None
    return "a" if spot["dist_a"] < spot["dist_b"] else "b"


def hit_kind(spot: dict) -> str:
    """そのか所の、2 つの回の打の違いの種類（`listen.json` の `only_a`・`only_b` ＝ そのか所の中の、片方にだけある打から）。

    "same_hits"（片方にだけある打が無い）・"with_other"（あって、どれも、同じ回のほかの種類の打と同時）・
    "apart"（ほかの種類の打から離れたものがある）・"no_midi"（打点の MIDI が無くて、比べていない）。
    """
    if "only_a" not in spot or "only_b" not in spot:
        return "no_midi"
    only = [*spot["only_a"], *spot["only_b"]]
    if not only:
        return "same_hits"
    return "with_other" if all(h["with_other"] for h in only) else "apart"


def summarize(listen: dict, parsed: dict) -> dict:
    """一覧（`listen.json`）と、読んだ答え（`parse_answers`）から、数えた結果を作る。"""
    answers, notes = parsed["answers"], parsed["notes"]
    songs = []
    for s in listen["songs"]:
        if not s.get("spots"):
            continue
        rows = []
        for r in s["spots"]:
            value = answers.get((s["id"], r["n"]))
            row = {"n": r["n"], "song_sec": r["song_sec"], "order": r["order"], "answer": value, "heard": heard_side(value, r["order"]),
                   "by_distance": closer_by_distance(r), "dist_a": r["dist_a"], "dist_b": r["dist_b"], "score": r["score"],
                   "hit_kind": hit_kind(r), "notes": notes.get((s["id"], r["n"]), [])}
            for key in ("only_a", "only_b"):
                if key in r:
                    row[key] = r[key]
            rows.append(row)
        count = {h: sum(1 for row in rows if row["heard"] == h) for h in HEARD}
        lean = None if count["none"] == len(rows) else "a" if count["a"] > count["b"] else "b" if count["b"] > count["a"] else "even"
        songs.append({"id": s["id"], "clip_sec": s.get("clip_sec", listen["clip_sec"]), "count": count, "lean": lean, "spots": rows})
    total = {h: sum(s["count"][h] for s in songs) for h in HEARD}
    decided = [row for s in songs for row in s["spots"] if row["heard"] in ("a", "b") and row["by_distance"]]
    by_hits = {k: {h: sum(1 for s in songs for row in s["spots"] if row["hit_kind"] == k and row["heard"] == h) for h in HEARD} for k in HIT_KINDS}
    return {"a": listen["a"], "b": listen["b"], "name": listen["name"], "blind": listen["blind"], "seed": listen["seed"], "key": list_key(listen),
            "key_checked": parsed["key"] is not None, "songs": songs, "total": total,
            "lean": {k: sum(1 for s in songs if s["lean"] == k) for k in ("a", "b", "even")},
            "distance": {"decided": len(decided), "agree": sum(1 for row in decided if row["heard"] == row["by_distance"])},
            "by_hits": by_hits,
            "problems": parsed["problems"], "unread": parsed["unread"]}


def summary_lines(res: dict) -> list[str]:
    """まとめの行（`answers.md` の頭と、画面に出す）。"""
    t, a, b = res["total"], res["a"], res["b"]
    n_spots = sum(t.values())
    n_songs = sum(res["lean"].values())
    lines = [f"- か所 {n_spots}、答えのあるか所 {n_spots - t['none']}: **A（{a}）が元に近い {t['a']}、B（{b}）が元に近い {t['b']}**、"
             f"同じに聞こえる {t['same']}、分からない {t['unknown']}。答えなし {t['none']}。",
             f"- 曲ごとに、多い方: A が多い曲 {res['lean']['a']}、B が多い曲 {res['lean']['b']}、同じ数の曲 {res['lean']['even']}"
             f"（答えのある {n_songs} 曲。か所は、同じ曲の中で、似た違いが並ぶので、曲の数でも見る）。"]
    d = res["distance"]
    if d["decided"]:
        lines.append(f"- 距離との突き合わせ: A か B と答えた {d['decided']} か所のうち、そのか所の「元との距離」も同じ向きだったのは {d['agree']}"
                     "（距離は、多重解像度の STFT 距離。聞こえ方と合うかの材料）。")
    if not res["key_checked"]:
        lines.append(f"- **答えに「{KEY_LABEL}」の行が無いので、答えと一覧が、同じ回のものかは、確かめていない**"
                     f"（この一覧の番号は {res['key']}）。")
    return lines


def to_markdown(res: dict, source: str) -> str:
    a, b = res["a"], res["b"]
    tag = {"a": f"A（{a}）", "b": f"B（{b}）"}
    heard_ja = {**tag, "same": "同じ", "unknown": "分からない", "none": "—"}
    how = f"順を伏せた回（`--blind`、種 {res['seed']}）" if res["blind"] else "順は、いつも A → B"
    lines = [f"# 聞き比べの答え: {a}（A）と {b}（B）", "",
             f"- 一覧: `listen.json`（比べた音は `{res['name']}`。{how}。{KEY_LABEL} {res['key']}）。答え: `{source}`。",
             *summary_lines(res), "",
             "## 曲ごと", "",
             f"| 曲 | か所 | A（{a}）が近い | B（{b}）が近い | 同じ | 分からない | 答えなし |", "|---|---|---|---|---|---|---|"]
    for s in res["songs"]:
        c = s["count"]
        lines.append(f"| {s['id']} | {len(s['spots'])} | {c['a']} | {c['b']} | {c['same']} | {c['unknown']} | {c['none']} |")
    t = res["total"]
    lines += [f"| 合計 | {sum(t.values())} | {t['a']} | {t['b']} | {t['same']} | {t['unknown']} | {t['none']} |", ""]
    n_kind = {k: sum(res["by_hits"][k].values()) for k in HIT_KINDS}
    if n_kind["same_hits"] + n_kind["with_other"] + n_kind["apart"]:  # 打点の MIDI のあるか所が、1 つでもあれば
        lines += ["## 打の違いの種類ごと", "",
                  "- か所を、2 つの回の打の違い（打点の MIDI の比べ ＝ 下の表の「にだけある打」）で分けて、答えを数えたもの。"
                  f"「同時」は、同じ回の、ほかの種類の打と {SAME_TIME_SEC * 1000:g} ms 以内（例: スネアの位置にだけある、ハイハットの打）。", "",
                  f"| か所の種類 | か所 | A（{a}）が近い | B（{b}）が近い | 同じ | 分からない | 答えなし |", "|---|---|---|---|---|---|---|"]
        for k in HIT_KINDS:
            if k == "no_midi" and not n_kind[k]:
                continue
            c = res["by_hits"][k]
            lines.append(f"| {HIT_KIND_JA[k]} | {n_kind[k]} | {c['a']} | {c['b']} | {c['same']} | {c['unknown']} | {c['none']} |")
        lines.append("")
    lines += ["## か所ごと", "",
              "- 「順」は、そのか所で、元の後に鳴らした順（1 つ目 → 2 つ目）。「距離で近い方」は、そのか所の「元との距離」が小さい方"
              "（かっこの中は、A の距離／B の距離）。「にだけある打」は、打点の MIDI の比べ（— は、MIDI が無い）。", "",
              f"| 曲 | か所 | 曲の中の位置 | 順 | 答え | 元に近いと聞こえた方 | 距離で近い方 | {a} にだけある打 | {b} にだけある打 | 書いたこと |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for s in res["songs"]:
        for r in s["spots"]:
            by = tag[r["by_distance"]] if r["by_distance"] else "同じ"
            only = [hits_text(r[key]) if key in r else "—" for key in ("only_a", "only_b")]
            lines.append(f"| {s['id']} | {r['n']} | {mmss(r['song_sec'])}〜{mmss(r['song_sec'] + s['clip_sec'])} | "
                         f"{tag[r['order'][0]]} → {tag[r['order'][1]]} | {r['answer'] or '—'} | {heard_ja[r['heard']]} | "
                         f"{by}（{r['dist_a']:.2f}／{r['dist_b']:.2f}） | {only[0]} | {only[1]} | {' ／ '.join(r['notes'])} |")
    if res["problems"]:
        lines += ["", "## 読めなかった所（数えていない）", "", *[f"- {p}" for p in res["problems"]]]
    if res["unread"]:
        lines += ["", "## 読まなかった行", "", *[f"- {u}" for u in res["unread"]]]
    return "\n".join(lines) + "\n"


def read_text_any(path: Path) -> str:
    """答えのファイルを読む。UTF-8（BOM つきも）。Windows のメモ帳や PowerShell が書く UTF-16（BOM つき）と、Shift_JIS も読む。"""
    raw = path.read_bytes()
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        return raw.decode("utf-16")
    try:
        return raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return raw.decode("cp932")


def answers_from_list(text: str) -> str:
    """`listen.md` の文字から、答えを書く所を取る（見出しの後の説明の段落 ＝ 囲みより前は、読まない）。"""
    area = answer_area(text)
    if ANSWER_HEADING in text and "```" in area:
        area = area[area.index("```"):]
    return area


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="聞き比べの答え（listen_diff.py の listen.md の欄）を読んで、どちらの回が元に近いと聞こえたかを数える")
    ap.add_argument("folder", help="listen_diff.py が書いたフォルダ（listen.json と listen.md がある）")
    ap.add_argument("--answers", default=None, help="答えを書いたテキストファイル（既定: フォルダの listen.md の終わりの欄）")
    args = ap.parse_args(argv)

    folder = Path(args.folder)
    try:
        listen = json.loads((folder / "listen.json").read_text(encoding="utf-8"))
        spots = {s["id"]: [r["n"] for r in s["spots"]] for s in listen["songs"] if s.get("spots")}
        key = list_key(listen)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"listen.json が読めない: {folder}（{type(e).__name__}: {e}）", file=sys.stderr)
        return 1
    source = Path(args.answers) if args.answers else folder / "listen.md"
    try:
        text = read_text_any(source)
    except (OSError, UnicodeDecodeError) as e:
        print(f"答えが読めない: {source}（{type(e).__name__}: {e}。UTF-8 で保存する）", file=sys.stderr)
        return 1
    parsed = parse_answers(text if args.answers else answers_from_list(text), spots, bool(listen["blind"]))
    if parsed["key"] is not None and parsed["key"] != key:
        print(f"答えの「{KEY_LABEL}」（{parsed['key']}）が、この listen.json の一覧（{key}）と合わない。\n"
              "答えを書いた後で、聞き比べ用の音を作り直したか、別のフォルダの答え。順を元に戻せないので、止めた"
              "（答えを書いたときの listen.json で数える）。", file=sys.stderr)
        return 1
    if not parsed["answers"] and not parsed["notes"]:
        for p in parsed["problems"]:
            print(f"  {p}", file=sys.stderr)
        print(f"答えが、1 つも読めなかった: {source}（終わりの欄の `=` の後に書いて、保存する）", file=sys.stderr)
        return 1
    res = summarize(listen, parsed)
    (folder / "answers.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    (folder / "answers.md").write_text(to_markdown(res, source.name), encoding="utf-8")
    print(f"聞き比べの答え: {res['a']}（A）と {res['b']}（B）")
    for line in summary_lines(res):
        print(line.replace("**", ""))
    for p in res["problems"]:
        print(f"読めなかった所: {p}", file=sys.stderr)
    if res["unread"]:
        print(f"読まなかった行が {len(res['unread'])} 行ある（answers.md の終わり）", file=sys.stderr)
    print(f"書き出した: {folder / 'answers.md'}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
