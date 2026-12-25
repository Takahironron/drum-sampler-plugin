"""`listen_answers.py`（聞き比べの答えを読んで数える）と、`listen_diff.py` の答えの欄（読み方、一覧の番号、作り直しの守り）のテスト。"""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import listen_answers as la  # noqa: E402
import listen_diff as ld  # noqa: E402
from test_listen_diff import stems  # noqa: E402,F401  （2 曲の、2 つの回の材料）

SPOTS = {"a1": [1, 2, 3], "a10": [1, 2], "s2": [1]}


def test_parse_answers_reads_the_filled_in_lines():
    text = "\n".join(["```", "一覧の番号: 0A1b2c3d", "a1: 1=1 2=2 3==", "a10: 1=? 2=", "s2: 1=", "```"])
    p = ld.parse_answers(text, SPOTS, blind=True)
    assert p["answers"] == {("a1", 1): "1", ("a1", 2): "2", ("a1", 3): "=", ("a10", 1): "?"}  # 値の無いか所は、入らない
    assert p["key"] == "0a1b2c3d" and p["problems"] == [] and p["unread"] == [] and p["notes"] == {}
    # ID が、別の ID の頭と同じでも、取り違えない（a1 と a10）
    p = ld.parse_answers("a10: 1=1\na1: 1=2", SPOTS, blind=True)
    assert p["answers"] == {("a10", 1): "1", ("a1", 1): "2"}
    # 番号の行が無ければ、None
    assert p["key"] is None


def test_parse_answers_accepts_full_width_separators_and_decorations():
    text = "ａ１： １＝２　２＝＝ ３＝？\n- a10: 1=1, 2=2\n> s2：1=2\n`a1: 1=2`\n\r\n"
    p = ld.parse_answers(text, SPOTS, blind=True)
    assert p["answers"] == {("a1", 1): "2", ("a1", 2): "=", ("a1", 3): "?", ("a10", 1): "1", ("a10", 2): "2", ("s2", 1): "2"}
    assert p["problems"] == [] and p["unread"] == []
    assert ld.parse_answers("a10: 1=1、2=2", SPOTS, blind=True)["answers"] == {("a10", 1): "1", ("a10", 2): "2"}
    assert ld.parse_answers("a1: 1=2\r\na10: 1=1\r\n", SPOTS, blind=True)["answers"] == {("a1", 1): "2", ("a10", 1): "1"}  # Windows の改行


def test_parse_answers_letters_only_in_open_runs():
    p = ld.parse_answers("a1: 1=A 2=b 3=1", SPOTS, blind=False)
    assert p["answers"] == {("a1", 1): "A", ("a1", 2): "B", ("a1", 3): "1"} and p["problems"] == []
    p = ld.parse_answers("a1: 1=A 2=b 3=1", SPOTS, blind=True)  # 順を伏せた回の A・B は、どちらのことか分からない
    assert p["answers"] == {("a1", 3): "1"}
    assert len(p["problems"]) == 2 and all("1 か 2 で書く" in x for x in p["problems"])


def test_parse_answers_reports_what_it_cannot_read():
    p = ld.parse_answers("a1: 1= 2 3=x 4=1 2=1\nzz: 1=1 2=\nただの文\na1: 元に無い音", SPOTS, blind=True)
    assert p["answers"] == {("a1", 2): "1"}
    text = " ".join(p["problems"])
    assert "「2」" in text and "「3=x」" in text and "か所 4 は、一覧に無い" in text and "一覧に無い曲の答え: zz" in text and "「元に無い音」" in text
    assert len(p["problems"]) == 5
    assert p["unread"] == ["ただの文"]


def test_parse_answers_does_not_count_a_spot_with_two_different_answers():
    p = ld.parse_answers("a1: 1=1 2=2\na1: 1=1 2=1\na1: 2=2 3==", SPOTS, blind=True)
    assert p["answers"] == {("a1", 1): "1", ("a1", 3): "="}  # 同じ答えの重なりは、そのまま。違う答えが重なった所は、後から同じ値が来ても、数えない
    assert len(p["problems"]) == 1 and "a1 の 2" in p["problems"][0] and "2 と 1" in p["problems"][0]


def test_parse_answers_keeps_words_for_a_spot_as_written():
    text = "a1 の 2: 2 つ目で、元に無い音（ハイハット）\na10 1：１つ目が、こもる\na1の2: もう 1 つ\ns2 の 7: 無いか所\na1 の 3:"
    p = ld.parse_answers(text, SPOTS, blind=True)
    assert p["notes"] == {("a1", 2): ["2 つ目で、元に無い音（ハイハット）", "もう 1 つ"], ("a10", 1): ["１つ目が、こもる"]}  # 全角の字は、書いたまま
    assert p["answers"] == {} and len(p["problems"]) == 1 and "か所 7" in p["problems"][0]
    assert p["unread"] == ["a1 の 3:"]  # 言葉の無い行は、どれにも当たらない


def test_heard_side_turns_first_and_second_back_into_a_and_b():
    assert la.heard_side("1", ["a", "b"]) == "a" and la.heard_side("2", ["a", "b"]) == "b"
    assert la.heard_side("1", ["b", "a"]) == "b" and la.heard_side("2", ["b", "a"]) == "a"
    assert la.heard_side("A", ["b", "a"]) == "a" and la.heard_side("B", ["b", "a"]) == "b"  # A・B は、順によらない
    assert la.heard_side("=", ["b", "a"]) == "same" and la.heard_side("?", ["b", "a"]) == "unknown" and la.heard_side(None, ["b", "a"]) == "none"


def test_closer_by_distance():
    assert la.closer_by_distance({"dist_a": 1.0, "dist_b": 1.2}) == "a"
    assert la.closer_by_distance({"dist_a": 1.3, "dist_b": 1.2}) == "b"
    assert la.closer_by_distance({"dist_a": 1.2, "dist_b": 1.2}) is None


def test_hit_kind_sorts_a_spot_by_its_hit_differences():
    hat = {"cls": "hihat", "time": 1.0, "in_clip": 0.1, "velocity": 80, "with_other": True}
    alone = {**hat, "with_other": False}
    assert la.hit_kind({"only_a": [], "only_b": []}) == "same_hits"
    assert la.hit_kind({"only_a": [], "only_b": [hat, hat]}) == "with_other" and la.hit_kind({"only_a": [hat], "only_b": []}) == "with_other"
    assert la.hit_kind({"only_a": [], "only_b": [hat, alone]}) == "apart" and la.hit_kind({"only_a": [alone], "only_b": [hat]}) == "apart"
    assert la.hit_kind({}) == "no_midi" and la.hit_kind({"only_a": []}) == "no_midi"  # 打点の MIDI が無い回は、比べていない


def _listen(blind=True):
    spot = lambda n, t, order, da, db, **kw: {"n": n, "song_sec": t, "file_sec": 0.0, "score": 0.05, "order": order, "dist_a": da, "dist_b": db, **kw}  # noqa: E731
    hat = {"cls": "hihat", "time": 1.0, "in_clip": 0.1, "velocity": 80, "with_other": True}
    return {"a": "x", "b": "y", "name": "rerender_midi", "clip_sec": 3.0, "blind": blind, "seed": 0, "beep": True, "skipped": {},
            "songs": [{"id": "a1", "seconds": 30.0, "difference": 0.01, "clip_sec": 3.0, "file": "a1.wav",
                       "spots": [spot(1, 5.0, ["b", "a"], 1.0, 1.5, only_a=[], only_b=[hat]), spot(2, 10.0, ["a", "b"], 1.4, 1.1, only_a=[], only_b=[hat, hat]),
                                 spot(3, 15.0, ["b", "a"], 1.2, 1.2, only_a=[], only_b=[])]},
                      {"id": "a10", "seconds": 30.0, "difference": 0.01, "clip_sec": 3.0, "file": "a10.wav",
                       "spots": [spot(1, 2.0, ["a", "b"], 1.0, 2.0), spot(2, 8.0, ["b", "a"], 2.0, 1.0)]},
                      {"id": "s2", "seconds": 30.0, "difference": 0.02, "clip_sec": 3.0, "file": "s2.wav", "spots": [spot(1, 3.0, ["a", "b"], 1.0, 1.1)]},
                      {"id": "s3", "seconds": 30.0, "difference": 0.0, "clip_sec": 3.0, "spots": []}]}


def test_summarize_counts_spots_songs_and_agreement_with_the_distance():
    listen = _listen()
    # a1: 1 つ目（＝B）、2 つ目（＝B）、同じ。a10: 1 つ目（＝A）、分からない。s2: 答えなし
    parsed = ld.parse_answers("a1: 1=1 2=2 3==\na10: 1=1 2=?\ns2: 1=\na1 の 1: 1 つ目が近い", {"a1": [1, 2, 3], "a10": [1, 2], "s2": [1]}, blind=True)
    res = la.summarize(listen, parsed)
    assert [s["id"] for s in res["songs"]] == ["a1", "a10", "s2"]  # か所の無い曲は、出さない
    assert [s["count"] for s in res["songs"]] == [{"a": 0, "b": 2, "same": 1, "unknown": 0, "none": 0}, {"a": 1, "b": 0, "same": 0, "unknown": 1, "none": 0},
                                                  {"a": 0, "b": 0, "same": 0, "unknown": 0, "none": 1}]
    assert res["total"] == {"a": 1, "b": 2, "same": 1, "unknown": 1, "none": 1}
    assert [s["lean"] for s in res["songs"]] == ["b", "a", None] and res["lean"] == {"a": 1, "b": 1, "even": 0}  # 答えの無い曲は、曲の数に入れない
    # 距離: a1 の 1 は A が近い（答えは B ＝ 合わない）、a1 の 2 は B（合う）、a10 の 1 は A（合う）
    assert res["distance"] == {"decided": 3, "agree": 2}
    rows = res["songs"][0]["spots"]
    assert [r["heard"] for r in rows] == ["b", "b", "same"] and [r["by_distance"] for r in rows] == ["a", "b", None]
    assert rows[0]["notes"] == ["1 つ目が近い"] and rows[0]["only_b"][0]["cls"] == "hihat" and "only_a" not in res["songs"][1]["spots"][0]
    assert res["key"] == ld.list_key(listen) and res["key_checked"] is False
    # 打の違いの種類ごと: a1 の 1・2 は、ほかの種類の打と同時のハイハットだけ。3 は、打が同じ。a10 と s2 は、打点の MIDI が無い
    assert [r["hit_kind"] for r in rows] == ["with_other", "with_other", "same_hits"]
    assert res["by_hits"] == {"same_hits": {"a": 0, "b": 0, "same": 1, "unknown": 0, "none": 0}, "with_other": {"a": 0, "b": 2, "same": 0, "unknown": 0, "none": 0},
                              "apart": {"a": 0, "b": 0, "same": 0, "unknown": 0, "none": 0}, "no_midi": {"a": 1, "b": 0, "same": 0, "unknown": 1, "none": 1}}
    # 同じ数の曲と、距離が同じか所（突き合わせに入れない）
    even = la.summarize(listen, ld.parse_answers("a1: 1=1 2=1 3=1", {"a1": [1, 2, 3]}, blind=True))
    assert even["songs"][0]["count"] == {"a": 1, "b": 2, "same": 0, "unknown": 0, "none": 0} and even["distance"] == {"decided": 2, "agree": 0}
    tie = la.summarize(listen, ld.parse_answers("a10: 1=1 2=1", {"a10": [1, 2]}, blind=True))
    assert tie["songs"][1]["lean"] == "even" and tie["lean"] == {"a": 0, "b": 0, "even": 1} and tie["distance"] == {"decided": 2, "agree": 2}


def test_markdown_shows_the_order_next_to_the_answer_and_the_words():
    listen = _listen()
    parsed = ld.parse_answers("a1: 1=1 2=2 3== 9=1\na10: 1=1 2=?\na1 の 1: 2 つ目で、音が抜ける\nほかの行", {"a1": [1, 2, 3], "a10": [1, 2], "s2": [1]}, blind=True)
    md = la.to_markdown(la.summarize(listen, parsed), "listen.md")
    assert "**A（x）が元に近い 1、B（y）が元に近い 2**、同じに聞こえる 1、分からない 1。答えなし 1。" in md
    assert "A が多い曲 1、B が多い曲 1、同じ数の曲 0（答えのある 2 曲" in md
    assert "A か B と答えた 3 か所のうち、そのか所の「元との距離」も同じ向きだったのは 2" in md
    assert "確かめていない" in md  # 一覧の番号の行が無い
    row = next(line for line in md.splitlines() if line.startswith("| a1 | 1 |"))
    assert row == "| a1 | 1 | 0:05.0〜0:08.0 | B（y） → A（x） | 1 | B（y） | A（x）（1.00／1.50） |  | ハイハット 1（ほかの種類の打と同時 1） | 2 つ目で、音が抜ける |"
    assert "| a1 | 3 | 0:15.0〜0:18.0 | B（y） → A（x） | = | 同じ | 同じ（1.20／1.20） |  |  |  |" in md
    assert "| a10 | 1 | 0:02.0〜0:05.0 | A（x） → B（y） | 1 | A（x） | A（x）（1.00／2.00） | — | — |  |" in md  # 打点の MIDI が無い回
    assert "| s2 | 1 | 0:03.0〜0:06.0 | A（x） → B（y） | — | — | A（x）（1.00／1.10） | — | — |  |" in md
    assert "| a1 | 3 | 0 | 2 | 1 | 0 | 0 |" in md and "| 合計 | 6 | 1 | 2 | 1 | 1 | 1 |" in md
    # 打の違いの種類ごとの表（曲ごとの表と、か所ごとの表の間）。離れた打のあるか所は、無くても、0 の行を出す
    assert md.index("## 曲ごと") < md.index("## 打の違いの種類ごと") < md.index("## か所ごと") and "ほかの種類の打と 30 ms 以内" in md
    assert "| 打は同じ（音だけが違う） | 1 | 0 | 0 | 1 | 0 | 0 |" in md and "| 片方にだけある打が、どれも、ほかの種類の打と同時 | 2 | 0 | 2 | 0 | 0 | 0 |" in md
    assert "| 片方にだけある打に、ほかの種類の打から離れたものがある | 0 | 0 | 0 | 0 | 0 | 0 |" in md and "| 打点の MIDI が無い | 3 | 1 | 0 | 0 | 1 | 1 |" in md
    no_midi = la.to_markdown(la.summarize({**listen, "songs": listen["songs"][1:]}, ld.parse_answers("a10: 1=1 2=?", {"a10": [1, 2], "s2": [1]}, blind=True)), "listen.md")
    assert "打の違いの種類ごと" not in no_midi and "## か所ごと" in no_midi  # 打点の MIDI が、どのか所にも無ければ、表を出さない
    with_midi = la.to_markdown(la.summarize({**listen, "songs": listen["songs"][:1]}, ld.parse_answers("a1: 1=1", {"a1": [1, 2, 3]}, blind=True)), "listen.md")
    assert "## 打の違いの種類ごと" in with_midi and "打点の MIDI が無い |" not in with_midi  # 全部のか所に MIDI があれば、その行は出さない
    assert "## 読めなかった所" in md and "か所 9 は、一覧に無い" in md and "## 読まなかった行" in md and "- ほかの行" in md
    clean = la.to_markdown(la.summarize(listen, ld.parse_answers(f"{ld.KEY_LABEL}: {ld.list_key(listen)}\na1: 1=1", {"a1": [1, 2, 3]}, blind=True)), "listen.md")
    assert "読めなかった所" not in clean and "読まなかった行" not in clean and "確かめていない" not in clean


def test_list_key_follows_the_list_and_survives_json():
    listen = _listen()
    key = ld.list_key(listen)
    assert len(key) == 8 and key == ld.list_key(json.loads(json.dumps(listen)))

    def changed(edit):
        other = json.loads(json.dumps(listen))
        edit(other)
        return ld.list_key(other)

    assert changed(lambda d: d["songs"][0]["spots"][0].update(order=["a", "b"])) != key  # 順
    assert changed(lambda d: d["songs"][0]["spots"][0].update(song_sec=5.5)) != key  # 位置
    assert changed(lambda d: d["songs"][0]["spots"].pop()) != key  # か所の数
    assert changed(lambda d: d.update(a="z")) != key and changed(lambda d: d.update(b="z")) != key  # 比べた回
    assert changed(lambda d: d["songs"][0].update(id="a2")) != key
    assert changed(lambda d: d.update(seed=1)) != key and changed(lambda d: d.update(blind=False)) != key
    assert changed(lambda d: d["songs"][0]["spots"][0].update(score=0.9, dist_a=3.0)) == key  # 順と位置に関わらない数字では、変わらない


def _template(listen):
    return ld.to_markdown({**listen, "key": ld.list_key(listen)})


def test_has_answers_sees_any_writing_in_the_answer_area():
    md = _template(_listen())
    assert f"{ld.KEY_LABEL}: {ld.list_key(_listen())}" in md and "a1: 1= 2= 3=" in md and "s3:" not in md
    assert not ld.has_answers(md) and not ld.has_answers(md.replace("\n", "\r\n"))
    assert ld.has_answers(md.replace("a1: 1= 2= 3=", "a1: 1= 2=1 3=")) and ld.has_answers(md.replace("a1: 1= 2= 3=", "a1: 1= 2=1 3=").replace("\n", "\r\n"))
    assert ld.has_answers(md.replace("a1: 1= 2= 3=", "a1: 1= 2 3="))  # 読めない書き方でも、手が入っている
    assert ld.has_answers(md + "\na1 の 2: 2 つ目で、元に無い音\n")  # 囲みの下の言葉
    assert ld.has_answers(md.replace("```\n" + ld.KEY_LABEL, "気になったこと: 全体に小さい\n\n```\n" + ld.KEY_LABEL))  # 囲みの上
    assert ld.has_answers(md.replace("a10: 1= 2=", "a10: 1= 2=\nメモ"))  # 囲みの中
    assert ld.has_answers(md.rstrip("\n").removesuffix("```"))  # 囲みが壊れている
    assert not ld.has_answers(md.replace("## か所ごと", "## か所ごと（メモ）").replace("| a1 |", "| a1（メモ） |"))  # 欄より上は、見ない
    assert not ld.has_answers("# 一覧\n\na1: 1=1\n")  # 答えの欄の無い文字（か所の無い一覧）
    no_spots = ld.to_markdown({**_listen(), "songs": [_listen()["songs"][-1]], "key": "00000000"})
    assert ld.ANSWER_HEADING not in no_spots and not ld.has_answers(no_spots)
    # 順を伏せていない回の欄も、同じ形
    assert not ld.has_answers(_template(_listen(blind=False)))


def _fill(folder: Path, edit) -> dict:
    """`listen.md` の欄を書き換える。返り値は `listen.json`。"""
    listen = json.loads((folder / "listen.json").read_text(encoding="utf-8"))
    md = (folder / "listen.md").read_text(encoding="utf-8")
    (folder / "listen.md").write_text(edit(md, listen), encoding="utf-8")
    return listen


def test_main_counts_the_answers_written_in_the_list(stems, tmp_path, capsys):  # noqa: F811
    out = tmp_path / "out"
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out), "--blind", "--seed", "3"]) == 0
    listen = json.loads((out / "listen.json").read_text(encoding="utf-8"))
    assert listen["key"] == ld.list_key(listen)
    spots = next(s for s in listen["songs"] if s["id"] == "s1")["spots"]
    assert len(spots) == 2 and {tuple(r["order"]) for r in spots} == {("a", "b"), ("b", "a")}  # この種では、2 か所の順が違う
    assert la.main([str(out)]) == 1 and "1 つも読めなかった" in capsys.readouterr().err and not (out / "answers.md").exists()  # まだ、何も書いていない

    # 1 か所目は「y の回（B）が近い」、2 か所目は「同じ」と答える（どちらが y かは、listen.json の順から）
    first = str(spots[0]["order"].index("b") + 1)
    _fill(out, lambda md, _: md.replace("s1: 1= 2=", f"s1: 1={first} 2==") + "\ns1 の 2: 違いが分からない\n")
    assert la.main([str(out)]) == 0
    shown = capsys.readouterr()
    assert "A（x）が元に近い 0、B（y）が元に近い 1、同じに聞こえる 1、分からない 0。答えなし 0。" in shown.out and "**" not in shown.out
    res = json.loads((out / "answers.json").read_text(encoding="utf-8"))
    assert res["total"] == {"a": 0, "b": 1, "same": 1, "unknown": 0, "none": 0} and res["lean"] == {"a": 0, "b": 1, "even": 0}
    assert res["key_checked"] is True and res["key"] == listen["key"] and res["problems"] == [] and res["unread"] == []
    assert res["distance"] == {"decided": 1, "agree": 0}  # x の回は、元と同じ音（距離は A が小さい）。答えは B
    rows = res["songs"][0]["spots"]
    assert [r["heard"] for r in rows] == ["b", "same"] and rows[0]["answer"] == first and rows[1]["notes"] == ["違いが分からない"]
    md = (out / "answers.md").read_text(encoding="utf-8")
    assert "# 聞き比べの答え: x（A）と y（B）" in md and "答え: `listen.md`" in md and "| s1 | 2 | 0 | 1 | 1 | 0 | 0 |" in md and "違いが分からない" in md
    assert "ハイハット 1" in md  # ここで初めて、打の違いが見える
    assert "ハイハット" not in (out / "listen.md").read_text(encoding="utf-8")

    # 順を伏せた回に、A・B と書いた答えは、数えない（どちらのことか、分からない）
    _fill(out, lambda md, _: md.replace(f"s1: 1={first} 2==", "s1: 1=B 2=="))
    capsys.readouterr()
    assert la.main([str(out)]) == 0 and "1 か 2 で書く" in capsys.readouterr().err
    res = json.loads((out / "answers.json").read_text(encoding="utf-8"))
    assert res["total"] == {"a": 0, "b": 0, "same": 1, "unknown": 0, "none": 1} and len(res["problems"]) == 1
    _fill(out, lambda md, _: md.replace("s1: 1=B 2==", f"s1: 1={first} 2=="))

    # 逆の答え（x の回 ＝ A が近い）なら、距離と合う
    _fill(out, lambda md, _: md.replace(f"s1: 1={first} 2==", f"s1: 1={3 - int(first)} 2=="))
    assert la.main([str(out)]) == 0
    res = json.loads((out / "answers.json").read_text(encoding="utf-8"))
    assert res["total"]["a"] == 1 and res["total"]["b"] == 0 and res["distance"] == {"decided": 1, "agree": 1}


def test_main_reads_a_separate_answers_file_in_the_encodings_windows_writes(stems, tmp_path, capsys):  # noqa: F811
    out = tmp_path / "out"
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out)]) == 0  # 順を伏せていない回
    listen = json.loads((out / "listen.json").read_text(encoding="utf-8"))
    body = f"{ld.KEY_LABEL}: {listen['key']}\r\ns1: 1=B 2=a\r\ns1 の 1: B で、元に無いハイハットが鳴る\r\n"
    for name, raw in (("u8.txt", body.encode("utf-8")), ("bom.txt", body.encode("utf-8-sig")), ("u16.txt", body.encode("utf-16")), ("sjis.txt", body.encode("cp932"))):
        (tmp_path / name).write_bytes(raw)
        assert la.main([str(out), "--answers", str(tmp_path / name)]) == 0, name
        res = json.loads((out / "answers.json").read_text(encoding="utf-8"))
        assert res["total"] == {"a": 1, "b": 1, "same": 0, "unknown": 0, "none": 0} and res["key_checked"] is True, name
        assert res["songs"][0]["spots"][0]["notes"] == ["B で、元に無いハイハットが鳴る"] and res["unread"] == [], name
        assert f"答え: `{name}`" in (out / "answers.md").read_text(encoding="utf-8")
    # 番号の行の無い答え（行だけを写した）: 数えるが、確かめていないと書く
    (tmp_path / "plain.txt").write_text("s1: 1=1 2=2\n", encoding="utf-8")
    capsys.readouterr()
    assert la.main([str(out), "--answers", str(tmp_path / "plain.txt")]) == 0
    assert "確かめていない" in capsys.readouterr().out and "確かめていない" in (out / "answers.md").read_text(encoding="utf-8")
    res = json.loads((out / "answers.json").read_text(encoding="utf-8"))
    assert res["key_checked"] is False and res["total"]["a"] == 1 and res["total"]["b"] == 1  # 伏せていない回の 1・2 は、A・B


def test_main_stops_when_the_answers_belong_to_another_list(stems, tmp_path, capsys):  # noqa: F811
    out, other = tmp_path / "out", tmp_path / "other"
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out), "--blind", "--seed", "3"]) == 0
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(other), "--blind", "--seed", "4"]) == 0  # 種が違う ＝ 順が違いうる一覧
    keys = [json.loads((d / "listen.json").read_text(encoding="utf-8"))["key"] for d in (out, other)]
    assert keys[0] != keys[1]
    _fill(other, lambda md, _: md.replace("s1: 1= 2=", "s1: 1=1 2=2"))
    capsys.readouterr()
    assert la.main([str(out), "--answers", str(other / "listen.md")]) == 1  # 別の一覧に書いた答えを、この一覧で数えない
    err = capsys.readouterr().err
    assert keys[0] in err and keys[1] in err and "合わない" in err and not (out / "answers.md").exists() and not (out / "answers.json").exists()
    assert la.main([str(other)]) == 0  # 自分の一覧なら、数える


def test_main_fails_cleanly_without_material(tmp_path, capsys):
    assert la.main([str(tmp_path / "none")]) == 1 and "listen.json が読めない" in capsys.readouterr().err
    (tmp_path / "listen.json").write_text("{", encoding="utf-8")
    assert la.main([str(tmp_path)]) == 1 and "listen.json が読めない" in capsys.readouterr().err
    (tmp_path / "listen.json").write_text(json.dumps(_listen()), encoding="utf-8")
    assert la.main([str(tmp_path)]) == 1 and "答えが読めない" in capsys.readouterr().err  # listen.md が無い
    assert la.main([str(tmp_path), "--answers", str(tmp_path / "none.txt")]) == 1 and "答えが読めない" in capsys.readouterr().err
    (tmp_path / "bad.txt").write_bytes(b"\x81")  # どの文字コードでも読めない
    assert la.main([str(tmp_path), "--answers", str(tmp_path / "bad.txt")]) == 1 and "答えが読めない" in capsys.readouterr().err
    (tmp_path / "only_bad.txt").write_text("a1: 1=x\n", encoding="utf-8")
    assert la.main([str(tmp_path), "--answers", str(tmp_path / "only_bad.txt")]) == 1
    err = capsys.readouterr().err
    assert "「1=x」" in err and "1 つも読めなかった" in err and not (tmp_path / "answers.md").exists()


def test_listen_diff_does_not_rebuild_over_written_answers(stems, tmp_path, capsys):  # noqa: F811
    out = tmp_path / "out"
    args = [str(stems), "--a", "x", "--b", "y", "--out-dir", str(out), "--blind", "--seed", "3"]
    assert ld.main(args) == 0 and ld.main(args) == 0  # 何も書いていなければ、何度でも作り直せる
    fresh = (out / "listen.md").read_text(encoding="utf-8")
    _fill(out, lambda md, _: md.replace("s1: 1= 2=", "s1: 1=2 2="))
    written = (out / "listen.md").read_text(encoding="utf-8")
    wav = (out / "s1.wav").read_bytes()
    (out / "s1.wav").write_bytes(b"old")
    capsys.readouterr()
    assert ld.main(args) == 1  # 答えが書いてある: 止まって、何も書き換えない
    assert "listen.md に、答えが書いてある" in capsys.readouterr().err
    assert (out / "listen.md").read_text(encoding="utf-8") == written and (out / "s1.wav").read_bytes() == b"old"
    assert la.main([str(out)]) == 0 and (out / "answers.md").exists()
    (out / "listen.md").write_text(fresh, encoding="utf-8")  # 欄は空でも、数えた答えがあるフォルダ
    assert ld.main(args) == 1 and "答えを数えた answers.md がある" in capsys.readouterr().err
    assert (out / "answers.md").exists() and (out / "answers.json").exists()
    (out / "listen.md").write_text(written, encoding="utf-8")
    assert ld.main(args + ["--overwrite"]) == 0  # 消してよい、と言われたら、作り直して、前の答えを残さない
    assert (out / "listen.md").read_text(encoding="utf-8") == fresh and (out / "s1.wav").read_bytes() == wav
    assert not (out / "answers.md").exists() and not (out / "answers.json").exists()
    assert ld.main(args) == 0


def test_list_and_answers_share_one_format(stems, tmp_path):  # noqa: F811
    """`listen.md` の欄を、そのまま全部埋めたものを、読める（欄の書き方と、読み方が、ずれていないこと）。"""
    import re

    out = tmp_path / "out"
    assert ld.main([str(stems), "--a", "x", "--b", "y", "--out-dir", str(out), "--blind"]) == 0
    listen = _fill(out, lambda md, _: md[: md.rfind(ld.ANSWER_HEADING)] + re.sub(r"(\d+)=(?= |$)", r"\1=1", md[md.rfind(ld.ANSWER_HEADING):], flags=re.MULTILINE))
    assert la.main([str(out)]) == 0
    res = json.loads((out / "answers.json").read_text(encoding="utf-8"))
    n = sum(len(s["spots"]) for s in listen["songs"])
    assert n == 2 and res["total"]["none"] == 0 and res["total"]["a"] + res["total"]["b"] == n and res["key_checked"] and not res["problems"] and not res["unread"]
    first = [r["order"][0] for s in listen["songs"] for r in s["spots"]]
    assert [r["heard"] for s in res["songs"] for r in s["spots"]] == first  # 全部「1 つ目」と答えた ＝ か所ごとの、先に鳴らした回
