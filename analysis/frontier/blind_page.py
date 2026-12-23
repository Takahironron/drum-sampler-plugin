#!/usr/bin/env python3
"""目隠しの聞き比べのページを作る（1 人で、どちらの再現が元に近いかを答える）。答えを、物差しと突き合わせる。

作る:  python analysis/frontier/blind_page.py make data/stems v6 v6n --out data/listen/v6_v6n
聞く:  できたフォルダの `index.html` をブラウザで開く（インターネットは要らない）。終わったら「答えを保存」で answers.json が落ちてくる
読む:  python analysis/frontier/blind_page.py read data/listen/v6_v6n ~/Downloads/answers.json

- 各曲から、2 つの再現の違いが大きい所を 8 秒ずつ選ぶ（違いの無い所を聞いても、何も分からないため）。
- X と Y のどちらがどちらかは、問ごとにくじで決める。ページにも、ファイルの名前にも出ない（答え合わせは `key.json`。聞き終わるまで開かない）。
- 音の大きさは、元に合わせてそろえてある（大きい方が良く聞こえるのを防ぐ）。
- 読むと、勝った数と偶然の確率、どの物差し（STFT、聞こえ、抜け、余分など）が耳の答えに合うかを出す。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from frontier.compare_renders import MEASURES, measure, read  # noqa: E402
from frontier.percept import loudness_maps, robust_gain, excitation, reference_gain  # noqa: E402

REASONS = ("打が抜けている", "余分な打がある", "音の感じが違う", "大きさの釣り合い", "余韻・切れ方", "時刻のずれ")

PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>目隠しの聞き比べ</title>
<style>
:root{color-scheme:light dark;--bg:#fafaf8;--fg:#1d1d1b;--sub:#66665f;--line:#d9d8d2;--card:#fff;--on:#1f5fbf;--onfg:#fff}
@media(prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--sub:#a3a29a;--line:#3a3934;--card:#201f1d;--on:#7fb0ff;--onfg:#10151d}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.7 system-ui,"Hiragino Sans","Yu Gothic UI","Noto Sans JP",sans-serif}
main{max-width:720px;margin:0 auto;padding:24px 16px 64px}h1{font-size:20px;margin:0 0 4px}p{margin:0 0 16px;color:var(--sub)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;margin:16px 0}
.row{display:flex;gap:8px;flex-wrap:wrap}button{font:inherit;padding:10px 16px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer;min-height:44px}
button:focus-visible{outline:2px solid var(--on);outline-offset:2px}button[aria-pressed=true]{background:var(--on);color:var(--onfg);border-color:var(--on)}
button:disabled{opacity:.45;cursor:default}.src button{flex:1;min-width:96px;font-weight:600}.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:16px 0 0}
.bar i{display:block;height:100%;width:0;background:var(--on)}h2{font-size:15px;margin:20px 0 8px}small{color:var(--sub)}.nav{display:flex;justify-content:space-between;align-items:center;margin-top:20px}
</style></head><body><main>
<h1>どちらが元に近い？</h1><p id="lead">「元」「X」「Y」を切り替えて聞く。切り替えても、位置はそのまま続く。迷っても、どちらかを選ぶ。</p>
<div class="card" id="card">
<div class="nav" style="margin:0 0 12px"><strong id="count"></strong><button id="play">再生</button></div>
<div class="row src" role="group" aria-label="聞く音"><button data-s="r">元（1）</button><button data-s="x">X（2）</button><button data-s="y">Y（3）</button></div>
<div class="bar"><i id="pos"></i></div>
<h2>元に近いのは</h2><div class="row" role="group" aria-label="答え"><button data-a="x">X の方が近い</button><button data-a="y">Y の方が近い</button></div>
<h2>自信</h2><div class="row" role="group" aria-label="自信"><button data-c="2">はっきり違う</button><button data-c="1">少し違う</button><button data-c="0">違いが分からない</button></div>
<h2>選ばなかった方の、気になった所 <small>（任意。いくつでも）</small></h2><div class="row" id="why" role="group" aria-label="気になった所"></div>
<div class="nav"><button id="prev">前へ</button><button id="next">次へ</button></div></div>
<div class="card" id="done" hidden><h1>終わり</h1><p>答えを保存して、<code>answers.json</code> を渡してください。</p><button id="save">答えを保存</button> <button id="back">見直す</button></div>
</main><script>
const N=__N__,WHY=__WHY__,ID=__ID__,KEY="blind:"+ID;
let st;try{st=JSON.parse(localStorage.getItem(KEY))}catch(e){}if(!st)st={i:0,a:{}};
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
let src="r",au={},playing=false;
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}};
$("#why").innerHTML=WHY.map((w,i)=>`<button data-w="${i}">${w}</button>`).join("");
function load(){Object.values(au).forEach(a=>{a.pause();a.removeAttribute("src")});playing=false;src="r";
  const n=String(st.i+1).padStart(3,"0");au={};for(const s of "rxy"){const a=new Audio(`clips/${n}_${s}.wav`);a.preload="auto";a.loop=true;au[s]=a}draw()}
function draw(){const q=st.a[st.i]||{};$("#count").textContent=`${st.i+1} / ${N}`;$("#play").textContent=playing?"止める":"再生";
  $$("[data-s]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.s===src));$$("[data-a]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.a===q.pick));
  $$("[data-c]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.c)===q.sure));$$("[data-w]").forEach(b=>b.setAttribute("aria-pressed",(q.why||[]).includes(Number(b.dataset.w))));
  $("#prev").disabled=st.i===0;$("#next").disabled=!(q.pick&&q.sure!==undefined);$("#next").textContent=st.i===N-1?"終わる":"次へ"}
function to(s){const t=au[src].currentTime;au[src].pause();src=s;au[s].currentTime=t;if(playing)au[s].play();draw()}
$$("[data-s]").forEach(b=>b.onclick=()=>{if(!playing){playing=true}to(b.dataset.s)});
$("#play").onclick=()=>{playing=!playing;playing?au[src].play():au[src].pause();draw()};
const put=(k,v)=>{(st.a[st.i]=st.a[st.i]||{})[k]=v;save();draw()};
$$("[data-a]").forEach(b=>b.onclick=()=>put("pick",b.dataset.a));$$("[data-c]").forEach(b=>b.onclick=()=>put("sure",Number(b.dataset.c)));
$$("[data-w]").forEach(b=>b.onclick=()=>{const w=Number(b.dataset.w),v=((st.a[st.i]||{}).why||[]);put("why",v.includes(w)?v.filter(q=>q!==w):[...v,w])});
$("#prev").onclick=()=>{st.i--;save();load()};
$("#next").onclick=()=>{if(st.i===N-1){Object.values(au).forEach(a=>a.pause());$("#card").hidden=true;$("#done").hidden=false}else{st.i++;save();load()}};
$("#back").onclick=()=>{$("#card").hidden=false;$("#done").hidden=true;load()};
$("#save").onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify({id:ID,answers:st.a},null,1)],{type:"application/json"}));
  const l=document.createElement("a");l.href=u;l.download="answers.json";l.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};
addEventListener("keydown",e=>{if($("#card").hidden)return;const k={"1":"r","2":"x","3":"y"}[e.key];if(k){if(!playing)playing=true;to(k)}else if(e.key===" "&&e.target.tagName!=="BUTTON"){e.preventDefault();$("#play").click()}});
setInterval(()=>{const a=au[src];if(a&&a.duration)$("#pos").style.width=100*a.currentTime/a.duration+"%"},80);
load();
</script></body></html>
"""


def gain_to(x: np.ndarray, y: np.ndarray, sr: int) -> float:
    """再現の音量を元にそろえる倍率（物差しと同じ決め方）。"""
    ref = reference_gain(x, sr)
    n = min(x.size, y.size)
    return float(np.sqrt(robust_gain(excitation(x[:n], sr) * ref, excitation(y[:n], sr) * ref)))


def windows(x, a, b, sr, count: int, sec: float) -> list[float]:
    """2 つの再現の聞こえの違いが大きい順に、重ならない `sec` 秒の区間の始まりを `count` 個。"""
    _, _, sa, sb = loudness_maps(a, b, sr, gain="none")
    d = np.abs(sa - sb).sum(axis=0)
    fps = d.size / (min(a.size, b.size) / sr)
    w = int(sec * fps)
    if d.size <= w:
        return [0.0]
    c = np.concatenate([[0.0], np.cumsum(d)])
    score = c[w:] - c[:-w]
    out: list[float] = []
    for i in np.argsort(-score):
        t = i / fps
        if all(abs(t - u) >= sec for u in out):
            out.append(float(t))
        if len(out) == count:
            break
    return out


def make(a) -> int:
    import soundfile as sf

    rng = np.random.default_rng(a.seed)
    trials = []
    for d in sorted(p for p in a.stems.iterdir() if p.is_dir()):
        f = {t: d / f"rerender_midi_{t}.wav" for t in (a.first, a.second)}
        if not (d / "original_cut.wav").exists() or not all(p.exists() for p in f.values()):
            continue
        x, sr = read(d / "original_cut.wav")
        y = {t: read(p)[0] for t, p in f.items()}
        n = min(x.size, *(v.size for v in y.values()))
        y = {t: v[:n] * gain_to(x[:n], v[:n], sr) for t, v in y.items()}
        for t0 in windows(x[:n], y[a.first], y[a.second], sr, a.per_song, a.seconds):
            i, j = int(t0 * sr), min(int((t0 + a.seconds) * sr), n)
            trials.append((d.name, t0, sr, x[i:j], {t: v[i:j] for t, v in y.items()}))
    if not trials:
        print(f"original_cut.wav と rerender_midi_{a.first}.wav・rerender_midi_{a.second}.wav のそろった曲が無い", file=sys.stderr)
        return 1
    if (a.out / "index.html").exists():
        print(f"もうある: {a.out}（別の --out にする）", file=sys.stderr)
        return 1
    (a.out / "clips").mkdir(parents=True, exist_ok=True)
    key = []
    for k, q in enumerate(rng.permutation(len(trials))):
        song, t0, sr, x, y = trials[int(q)]
        order = [a.first, a.second] if rng.random() < 0.5 else [a.second, a.first]
        top = max(np.max(np.abs(v)) for v in (x, *y.values())) + 1e-9
        fade = np.ones(x.size)
        m = min(int(0.02 * sr), x.size // 4)
        fade[:m], fade[-m:] = np.linspace(0, 1, m), np.linspace(1, 0, m)
        for name, v in (("r", x), ("x", y[order[0]]), ("y", y[order[1]])):
            sf.write(a.out / "clips" / f"{k + 1:03d}_{name}.wav", (v * fade * min(0.9 / top, 10.0)).astype(np.float32), sr, subtype="PCM_16")
        key.append({"song": song, "start": round(t0, 2), "x": order[0], "y": order[1], "measures": {t: measure(x, v, sr) for t, v in y.items()}})
    name = f"{a.out.name}-{len(key)}-{a.seed}"
    (a.out / "key.json").write_text(json.dumps({"id": name, "tags": [a.first, a.second], "trials": key}, ensure_ascii=False, indent=1), encoding="utf-8")
    page = PAGE.replace("__N__", str(len(key))).replace("__WHY__", json.dumps(REASONS, ensure_ascii=False)).replace("__ID__", json.dumps(name, ensure_ascii=False))
    (a.out / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(key)} 問（1 問 {a.seconds:g} 秒）。ブラウザで開く: {a.out / 'index.html'}")
    return 0


def sign_test(wins: int, n: int) -> float:
    """両側の符号検定（偶然に、これ以上かたよる確率）。"""
    from scipy.stats import binomtest

    return float(binomtest(wins, n).pvalue) if n else 1.0


def report(key: dict, ans: dict) -> str:
    A, B = key["tags"]
    rows = []
    for k, t in enumerate(key["trials"]):
        q = ans["answers"].get(str(k))
        if q and q.get("pick"):
            rows.append((t, t[q["pick"]], q.get("sure"), q.get("why", [])))
    heard = [r for r in rows if r[2] != 0]
    out = [f"# 目隠しの聞き比べ: {A} と {B}", "", f"答えた問 {len(rows)}。うち「違いが分からない」{len(rows) - len(heard)}。", ""]
    for label, rs in (("全部の答え", rows), ("違いが分かった問だけ", heard)):
        w = sum(r[1] == A for r in rs)
        out.append(f"- {label}: {A} が近い {w}、{B} が近い {len(rs) - w}（偶然にこれ以上かたよる確率 {sign_test(w, len(rs)):.3f}）")
    out += ["", "| 曲 | " + f"{A} が近い | {B} が近い |", "|---|---|---|"]
    for s in sorted({r[0]["song"] for r in rows}):
        v = [r[1] for r in rows if r[0]["song"] == s]
        out.append(f"| {s} | {v.count(A)} | {v.count(B)} |")
    out += ["", "選ばなかった方の、気になった所（違いが分かった問）", "", "| | " + f"{A} を選ばなかった | {B} を選ばなかった |", "|---|---|---|"]
    for i, w in enumerate(REASONS):
        c = [sum(i in r[3] and r[1] != t for r in heard) for t in (A, B)]
        out.append(f"| {w} | {c[0]} | {c[1]} |")
    out += ["", "物差しごとの、耳の答えと合った数（違いが分かった問）", "", "| 物差し | 合った | 問 | 偶然の確率 |", "|---|---|---|---|"]
    for k, label in MEASURES:
        hit = sum((r[0]["measures"][A][k] < r[0]["measures"][B][k]) == (r[1] == A) for r in heard)
        out.append(f"| {label} | {hit} | {len(heard)} | {sign_test(hit, len(heard)):.3f} |")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("stems", type=Path)
    m.add_argument("first")
    m.add_argument("second")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--per-song", type=int, default=4)
    m.add_argument("--seconds", type=float, default=8.0)
    m.add_argument("--seed", type=int, default=0)
    r = sub.add_parser("read")
    r.add_argument("folder", type=Path)
    r.add_argument("answers", type=Path)
    a = ap.parse_args()
    if a.cmd == "make":
        return make(a)
    key, ans = (json.loads(p.read_text(encoding="utf-8")) for p in (a.folder / "key.json", a.answers))
    if key["id"] != ans.get("id"):
        print(f"答えが、このフォルダのものではない（{ans.get('id')} と {key['id']}）", file=sys.stderr)
        return 1
    print(report(key, ans))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
