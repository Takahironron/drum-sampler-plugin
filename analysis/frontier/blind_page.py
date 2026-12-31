#!/usr/bin/env python3
"""目隠しの聞き比べのページを作る（1 人で、どちらの再現が元に近いかを答える）。答えを、物差しと突き合わせる。

作る:  python analysis/frontier/blind_page.py make data/stems v6 v6n --out data/listen/v6_v6n
聞く:  できたフォルダの `index.html` をブラウザで開く（インターネットは要らない）。終わったら「答えを保存」で answers.json が落ちてくる
読む:  python analysis/frontier/blind_page.py read "答えの文字"
       （終わりの画面に出る文字。答え合わせに要る分も入っているので、これだけで数えられる。answers.json で読むときは、
       read data/listen/v6_v6n ~/Downloads/answers.json）

- 各曲から、2 つの再現の違いが大きい所を 8 秒ずつ選ぶ（違いの無い所を聞いても、何も分からないため）。
- X と Y のどちらがどちらかは、くじで決める（組ごとに、半々）。ページにも、ファイルの名前にも出ない（答え合わせは `key.json`。聞き終わるまで開かない）。
  終わりの画面の「答えの文字」にだけ、`#` の後に、どちらがどちらだったかが入る（`seal`。別の所で数えられるように）。
- 音の大きさは、元に合わせてそろえてある（大きい方が良く聞こえるのを防ぐ）。
- `--single` を付けると、音を埋め込んだ 1 つのファイル（index.html だけ）にする。人に渡すとき用（音は FLAC）。`--mp3` で、音の大きさが 4 分の 1 ほどになる。
- `--reveal` を付けると、答え終わった後に、その場で答え合わせ（組ごとの数）を見られる。`--label fr0=いまの製品と同じ` の形で、見せる名前を付ける。
- 比べる組を 2 つ以上混ぜられる: `make data/stems fr0 fr1 --also fr1:fr2`。組ごとに分けて数える。
- 元と再現がステレオなら、そのまま左右で鳴る（元の WAV は `--original original_cut_stereo` のように名前で選ぶ。モノラルの再現は、真ん中から鳴る）。
- 読むと、勝った数と偶然の確率、どの物差し（STFT、聞こえ、抜け、余分など）が耳の答えに合うかを出す。
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from frontier.compare_renders import MEASURES, measure  # noqa: E402
from frontier.percept import loudness_maps, robust_gain, excitation, reference_gain  # noqa: E402

REASONS = ("打が抜けている", "余分な打がある", "音の感じが違う", "大きさの釣り合い", "余韻・切れ方", "時刻のずれ")

PAGE = """<!doctype html>
<html lang="ja"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>目隠しの聞き比べ</title>
<meta name="claude:search" content="目隠しの聞き比べ。元の音と、名前を隠した 2 つの再現（X と Y）を切り替えて聞き、どちらが元に近いかを選ぶページ（ABX、blind listening test）。答えは文字でコピーして渡す。">
<style>
:root{color-scheme:light dark;--bg:light-dark(#fafaf8,#161615);--fg:light-dark(#1d1d1b,#ecebe6);--sub:light-dark(#66665f,#a3a29a);--line:light-dark(#d9d8d2,#3a3934);--card:light-dark(#fff,#201f1d);--on:light-dark(#1f5fbf,#7fb0ff);--onfg:light-dark(#fff,#10151d)}
:root[data-theme=light]{color-scheme:light}:root[data-theme=dark]{color-scheme:dark}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:16px/1.7 system-ui,"Hiragino Sans","Yu Gothic UI","Noto Sans JP",sans-serif}
main{max-width:720px;margin:0 auto;padding:24px 16px 64px}h1{font-size:20px;margin:0 0 4px}p{margin:0 0 16px;color:var(--sub)}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px;margin:16px 0}
.row{display:flex;gap:8px;flex-wrap:wrap}button{font:inherit;padding:10px 16px;border-radius:8px;border:1px solid var(--line);background:var(--card);color:var(--fg);cursor:pointer;min-height:44px}
button:focus-visible{outline:2px solid var(--on);outline-offset:2px}button[aria-pressed=true]{background:var(--on);color:var(--onfg);border-color:var(--on)}
button:disabled{opacity:.45;cursor:default}.src button{flex:1;min-width:96px;font-weight:600}.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;margin:16px 0 0}
.bar i{display:block;height:100%;width:0;background:var(--on)}h2{font-size:15px;margin:20px 0 8px}small{color:var(--sub)}textarea{width:100%;font:13px/1.5 ui-monospace,Menlo,Consolas,monospace;padding:10px;margin:0 0 12px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--fg)}.nav{display:flex;justify-content:space-between;align-items:center;margin-top:20px}
</style></head><body><main>
<h1>どちらが元に近い？</h1><p id="lead">「元」「X」「Y」を切り替えて聞く。切り替えても、位置はそのまま続く。迷っても、どちらかを選ぶ。ヘッドホンが向いている。途中でやめても、そこまでの答えを渡せる。</p>
<div class="card" id="card">
<div class="nav" style="margin:0 0 12px"><strong id="count"></strong><button id="play">再生</button></div>
<div class="row src" role="group" aria-label="聞く音"><button data-s="r">元（1）</button><button data-s="x">X（2）</button><button data-s="y">Y（3）</button></div>
<div class="bar"><i id="pos"></i></div>
<h2>元に近いのは</h2><div class="row" role="group" aria-label="答え"><button data-a="x">X の方が近い</button><button data-a="y">Y の方が近い</button></div>
<h2>自信</h2><div class="row" role="group" aria-label="自信"><button data-c="2">はっきり違う</button><button data-c="1">少し違う</button><button data-c="0">違いが分からない</button></div>
<h2>選ばなかった方の、気になった所 <small>（任意。いくつでも）</small></h2><div class="row" id="why" role="group" aria-label="気になった所"></div>
<div class="nav"><button id="prev">前へ</button><button id="stop">ここまでで終わる</button><button id="next">次へ</button></div></div>
<div class="card" id="done" hidden><h1>終わり</h1><p><span id="sum"></span>下の文字をコピーして、そのまま渡してください（ファイルで渡すなら「答えを保存」）。</p><textarea id="code" readonly rows="4" aria-label="答えの文字"></textarea><div class="row"><button id="copy">コピー</button><button id="save">答えを保存</button><button id="back">見直す</button><button id="reveal" hidden>答え合わせを見る</button></div><div id="result" aria-live="polite"></div></div>
__CREDIT__
</main><script>
const N=__N__,WHY=__WHY__,ID=__ID__,KEY="blind:"+ID,CLIPS=__CLIPS__,HID=__REVEAL__,SEAL=__SEAL__;
let st;try{st=JSON.parse(localStorage.getItem(KEY))}catch(e){}if(!st)st={i:0,a:{}};
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
let src="r",au={},playing=false;
const dec=t=>new TextDecoder().decode(Uint8Array.from(atob(t),c=>c.charCodeAt(0)));
const code=()=>ID+":"+[...Array(N).keys()].map(i=>{const q=st.a[i]||{};return q.pick?q.pick+(q.sure??"")+(q.why||[]).map(w=>"abcdefghi"[w]).join(""):"-"}).join(",")+"#"+dec(SEAL);
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(st))}catch(e){}};
$("#why").innerHTML=WHY.map((w,i)=>`<button data-w="${i}">${w}</button>`).join("");
// 音は、先に全部読んでから鳴らす（途中から読めない配り方のサーバーでは、切り替えたときに頭へ戻ってしまうため）。手元のファイルは、そのまま読む
let turn=0,urls=[];
function load(){Object.values(au).forEach(a=>{a.pause();a.removeAttribute("src")});urls.forEach(u=>URL.revokeObjectURL(u));urls=[];playing=false;src="r";
  const my=++turn,n=String(st.i+1).padStart(3,"0");au={};
  for(const s of "rxy"){const a=new Audio(),f=CLIPS?CLIPS[st.i][s]:`clips/${n}_${s}.__EXT__`,put=u=>{if(my!==turn)return;a.src=u;if(playing&&au[src]===a)start()};a.preload="auto";a.loop=true;au[s]=a;
    if(CLIPS||location.protocol==="file:")put(f);else fetch(f).then(r=>r.ok?r.blob():Promise.reject()).then(b=>{const u=URL.createObjectURL(b);urls.push(u);put(u)}).catch(()=>put(f))}draw()}
const start=()=>{if(au[src].src)au[src].play().catch(()=>{})};
function draw(){const q=st.a[st.i]||{};$("#count").textContent=`${st.i+1} / ${N}`;$("#play").textContent=playing?"止める":"再生";
  $$("[data-s]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.s===src));$$("[data-a]").forEach(b=>b.setAttribute("aria-pressed",b.dataset.a===q.pick));
  $$("[data-c]").forEach(b=>b.setAttribute("aria-pressed",Number(b.dataset.c)===q.sure));$$("[data-w]").forEach(b=>b.setAttribute("aria-pressed",(q.why||[]).includes(Number(b.dataset.w))));
  $("#prev").disabled=st.i===0;$("#next").disabled=!(q.pick&&q.sure!==undefined);$("#next").textContent=st.i===N-1?"終わる":"次へ"}
function to(s){const t=au[src].currentTime;au[src].pause();src=s;au[s].currentTime=t;if(playing)start();draw()}
$$("[data-s]").forEach(b=>b.onclick=()=>{if(!playing){playing=true}to(b.dataset.s)});
$("#play").onclick=()=>{playing=!playing;playing?start():au[src].pause();draw()};
const put=(k,v)=>{(st.a[st.i]=st.a[st.i]||{})[k]=v;save();draw()};
$$("[data-a]").forEach(b=>b.onclick=()=>put("pick",b.dataset.a));$$("[data-c]").forEach(b=>b.onclick=()=>put("sure",Number(b.dataset.c)));
$$("[data-w]").forEach(b=>b.onclick=()=>{const w=Number(b.dataset.w),v=((st.a[st.i]||{}).why||[]);put("why",v.includes(w)?v.filter(q=>q!==w):[...v,w])});
$("#prev").onclick=()=>{st.i--;save();load()};
const end=()=>{Object.values(au).forEach(a=>a.pause());$("#card").hidden=true;$("#done").hidden=false;$("#code").value=code();
  const k=Object.values(st.a).filter(q=>q.pick).length;$("#sum").textContent=k===N?"全部に答えた。":`${N} 問のうち ${k} 問に答えた。`};
$("#stop").onclick=end;$("#next").onclick=()=>{if(st.i===N-1)end();else{st.i++;save();load()}};
$("#copy").onclick=async()=>{const t=$("#code");t.select();try{await navigator.clipboard.writeText(t.value)}catch(e){document.execCommand("copy")}$("#copy").textContent="コピーした"};
$("#reveal").hidden=!HID;
const chance=(w,n)=>{let c=1,t=0;const k=Math.max(w,n-w);for(let i=0;i<=n;i++){if(i>=k||i<=n-k)t+=c;c=c*(n-i)/(i+1)}return Math.min(1,t/2**n)};
$("#reveal").onclick=()=>{const k=JSON.parse(dec(HID)),box=$("#result");box.textContent="";
  k.pairs.forEach(([a,b],j)=>{let n=[0,0],m=[0,0];k.t.forEach(([p,first],i)=>{const q=st.a[i];if(p!==j||!q||!q.pick)return;const w=(q.pick==="x")===first?0:1;n[w]++;if(q.sure)m[w]++});
    const h=document.createElement("h2"),e=document.createElement("p"),t=n[0]+n[1];h.textContent=`「${k.labels[a]||a}」と「${k.labels[b]||b}」`;
    e.textContent=t?`元に近いと答えた数: 「${k.labels[a]||a}」 ${n[0]}、「${k.labels[b]||b}」 ${n[1]}（違いが分かった問だけなら ${m[0]} と ${m[1]}）。偶然でも、これだけかたよる確率は ${Math.round(100*chance(n[0],t))}%。`:"答えた問が無い。";box.append(h,e)});
  $("#back").hidden=true};
$("#back").onclick=()=>{$("#card").hidden=false;$("#done").hidden=true;load()};
$("#save").onclick=()=>{const u=URL.createObjectURL(new Blob([JSON.stringify({id:ID,answers:st.a},null,1)],{type:"application/json"}));
  const l=document.createElement("a");l.href=u;l.download="answers.json";l.click();setTimeout(()=>URL.revokeObjectURL(u),1000)};
addEventListener("keydown",e=>{if($("#card").hidden)return;const k={"1":"r","2":"x","3":"y"}[e.key];if(k){if(!playing)playing=true;to(k)}else if(e.key===" "&&e.target.tagName!=="BUTTON"){e.preventDefault();$("#play").click()}});
setInterval(()=>{const a=au[src];if(a&&a.duration)$("#pos").style.width=100*a.currentTime/a.duration+"%"},80);
load();
</script></body></html>
"""


def load(path: Path) -> tuple[np.ndarray, int]:
    """音を読む。モノラルなら [n]、ステレオなら [n, 2]。"""
    import soundfile as sf

    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return (x[:, 0] if x.shape[1] == 1 else x[:, :2]), sr


def both(v: np.ndarray) -> np.ndarray:
    """モノラルの音を、真ん中から鳴るステレオにする。"""
    return v if v.ndim == 2 else np.stack([v, v], axis=1)


def line(v: np.ndarray, sr: int) -> np.ndarray:
    """測るための 1 本の音。ステレオは、左の後ろに、間を空けて、右をつなぐ。"""
    return v if v.ndim == 1 else np.concatenate([v[:, 0], np.zeros(sr // 4), v[:, 1]])


def gain_to(x: np.ndarray, y: np.ndarray, sr: int) -> float:
    """再現の音量を元にそろえる倍率（物差しと同じ決め方）。"""
    ref = reference_gain(x, sr)
    n = min(x.size, y.size)
    return float(np.sqrt(robust_gain(excitation(x[:n], sr) * ref, excitation(y[:n], sr) * ref)))


def windows(x, a, b, sr, count: int, sec: float) -> list[float]:
    """2 つの再現の聞こえの違いが大きい順に、重ならない `sec` 秒の区間の始まりを `count` 個。"""
    d = 0.0
    for u, v in [(a, b)] if a.ndim == 1 else [(a[:, k], b[:, k]) for k in range(2)]:
        _, _, sa, sb = loudness_maps(u, v, sr, gain="none")
        d = d + np.abs(sa - sb).sum(axis=0)
    fps = d.size / (min(len(a), len(b)) / sr)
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


def encode(v: np.ndarray, sr: int, kind: str) -> bytes:
    """音 → WAV・FLAC（16 bit）か、MP3（可変ビットレートの、一番良い質）のバイト列。"""
    import soundfile as sf

    b = io.BytesIO()
    if kind == "mp3":
        sf.write(b, v, sr, format="MP3", subtype="MPEG_LAYER_III", compression_level=0.0)
    else:
        sf.write(b, v, sr, format=kind.upper(), subtype="PCM_16")
    return b.getvalue()


def clip_uri(v: np.ndarray, sr: int, mp3: bool = False) -> str:
    """音を、ページに埋め込む形（data URI）にする。"""
    kind = "mp3" if mp3 else "flac"
    return f"data:audio/{'mpeg' if mp3 else kind};base64," + base64.b64encode(encode(v, sr, kind)).decode("ascii")


def song_trials(job: tuple) -> list[tuple]:
    """1 曲分の、問の候補: (曲, 始まりの秒, サンプリング周波数, 元の音, {名前: 鳴らした音}, 組)。"""
    d, pairs, original, per_song, seconds = job
    out = []
    for A, B in pairs:
        f = {t: d / f"rerender_midi_{t}.wav" for t in (A, B)}
        if not (d / f"{original}.wav").exists() or not all(p.exists() for p in f.values()):
            continue
        x, sr = load(d / f"{original}.wav")
        y = {t: load(p)[0] for t, p in f.items()}
        if x.ndim == 2 or any(v.ndim == 2 for v in y.values()):
            x, y = both(x), {t: both(v) for t, v in y.items()}
        n = min(len(x), *(len(v) for v in y.values()))
        y = {t: v[:n] * gain_to(line(x[:n], sr), line(v[:n], sr), sr) for t, v in y.items()}
        for t0 in windows(x[:n], y[A], y[B], sr, per_song, seconds):
            i, j = int(t0 * sr), min(int((t0 + seconds) * sr), n)
            out.append((d.name, t0, sr, x[i:j].copy(), {t: v[i:j].copy() for t, v in y.items()}, (A, B)))  # 切り出した分だけを持つ（曲の全体を残さない）
    return out


def seal(key: list[dict], pairs: list[tuple[str, str]]) -> str:
    """答え合わせに要る分を、短い文字にする（答えの文字の、`#` の後ろ）: `組,組/問,問,…;`（終わりの `;` は、途中で切れていない印）。

    問は `<組の番号><組の 1 つ目がある側 x か y>.<曲>.<始まりの秒>.<1 つ目の「耳」×1000>.<2 つ目の「耳」×1000>.<物差しごとに、1 つ目の方が良いか（16 進）>`。
    """
    out = []
    for t in key:
        A, B = t["pair"]
        m = t["measures"]
        bits = sum(1 << i for i, (k, _) in enumerate(MEASURES) if m[A][k] < m[B][k])
        song = re.sub(r"[.,/#:\s]", "_", t["song"])
        out.append(f"{pairs.index((A, B))}{'x' if t['x'] == A else 'y'}.{song}.{t['start']:.0f}.{m[A]['ear'] * 1000:.0f}.{m[B]['ear'] * 1000:.0f}.{bits:x}")
    return ",".join(f"{A}+{B}" for A, B in pairs) + "/" + ",".join(out) + ";"


def unseal(name: str, text: str) -> dict:
    """`seal` の逆: key.json と同じ形（物差しは、どちらが良いかだけが元と同じ。「耳」の値は `ear` に入れる）。途中で切れていれば ValueError。"""
    if not text.endswith(";"):
        raise ValueError("終わりの印が無い")
    head, _, body = text[:-1].partition("/")
    pairs, trials = [tuple(p.split("+")) for p in head.split(",")], []
    for q in body.split(","):
        side, song, start, ea, eb, bits = q.split(".")
        A, B = pairs[int(side[:-1])]
        x, y = (A, B) if side[-1] == "x" else (B, A)
        better = [bool(int(bits, 16) >> i & 1) for i in range(len(MEASURES))]
        trials.append({"song": song, "start": float(start), "x": x, "y": y, "pair": [A, B], "ear": {A: int(ea) / 1000, B: int(eb) / 1000},
                       "measures": {A: {k: 1.0 - b for (k, _), b in zip(MEASURES, better)}, B: {k: float(b) for (k, _), b in zip(MEASURES, better)}}})
    return {"id": name, "tags": list(pairs[0]), "trials": trials}


def make(a) -> int:
    rng = np.random.default_rng(a.seed)
    pairs = [(a.first, a.second)] + [tuple(p.split(":")) for p in a.also]
    want = {s for s in a.songs.split(",") if s}
    jobs = [(d, pairs, a.original, a.per_song, a.seconds) for d in sorted(p for p in a.stems.iterdir() if p.is_dir()) if not want or d.name in want]
    with ProcessPoolExecutor(a.jobs) if a.jobs > 1 else nullcontext() as ex:
        trials = [t for part in (ex.map(song_trials, jobs) if ex else map(song_trials, jobs)) for t in part]
    if a.questions:  # 組ごとに、くじで減らす
        keep = []
        for p in pairs:
            q = [t for t in trials if t[5] == p]
            keep += [q[i] for i in sorted(rng.permutation(len(q))[: a.questions])]
        trials = keep
    if not trials:
        print(f"{a.original}.wav と " + "・".join(f"rerender_midi_{t}.wav" for t in dict.fromkeys(sum(pairs, ()))) + " のそろった曲が無い", file=sys.stderr)
        return 1
    if (a.out / "index.html").exists():
        print(f"もうある: {a.out}（別の --out にする）", file=sys.stderr)
        return 1
    a.out.mkdir(parents=True, exist_ok=True)
    ext = "mp3" if a.mp3 else "wav"
    if not a.single:
        (a.out / "clips").mkdir(exist_ok=True)
    key, clips = [], []
    first = np.zeros(len(trials), bool)  # X を組の 1 つ目にするか。組ごとに半々（どちらかの位置を選びがちな癖を、打ち消す）
    for p in pairs:
        i = rng.permutation([k for k, t in enumerate(trials) if t[5] == p])
        first[i[(rng.integers(2) + np.arange(i.size)) % 2 == 0]] = True
    for k, q in enumerate(rng.permutation(len(trials))):
        song, t0, sr, x, y, (A, B) = trials[int(q)]
        order = [A, B] if first[int(q)] else [B, A]
        top = max(np.max(np.abs(v)) for v in (x, *y.values())) + 1e-9
        fade = np.ones(len(x))
        m = min(int(0.02 * sr), len(x) // 4)
        fade[:m], fade[-m:] = np.linspace(0, 1, m), np.linspace(1, 0, m)
        uri = {}
        for name, v in (("r", x), ("x", y[order[0]]), ("y", y[order[1]])):
            v = (v * (fade if v.ndim == 1 else fade[:, None]) * min(0.9 / top, 10.0)).astype(np.float32)
            if a.single:
                uri[name] = clip_uri(v, sr, a.mp3)
            else:
                (a.out / "clips" / f"{k + 1:03d}_{name}.{ext}").write_bytes(encode(v, sr, ext))
        clips.append(uri)
        key.append({"song": song, "start": round(t0, 2), "x": order[0], "y": order[1], "pair": [A, B], "measures": {t: measure(line(x, sr), line(v, sr), sr) for t, v in y.items()}})
    name = re.sub(r"[#:,]", "_", f"{a.out.name}-{len(key)}-{a.seed}")
    (a.out / "key.json").write_text(json.dumps({"id": name, "tags": [a.first, a.second], "trials": key}, ensure_ascii=False, indent=1), encoding="utf-8")
    page = PAGE.replace("__N__", str(len(key))).replace("__WHY__", json.dumps(REASONS, ensure_ascii=False)).replace("__ID__", json.dumps(name, ensure_ascii=False))
    page = page.replace("__CREDIT__", f"<p><small>{html.escape(a.credit)}</small></p>" if a.credit else "").replace("__CLIPS__", json.dumps(clips) if a.single else "null").replace("__EXT__", ext)
    labels = dict(v.split("=", 1) for v in a.label)
    hidden = json.dumps({"labels": labels, "pairs": pairs, "t": [[pairs.index(tuple(t["pair"])), t["x"] == t["pair"][0]] for t in key]}, ensure_ascii=False)
    page = page.replace("__REVEAL__", json.dumps(base64.b64encode(hidden.encode("utf-8")).decode("ascii")) if a.reveal else "null")
    page = page.replace("__SEAL__", json.dumps(base64.b64encode(seal(key, pairs).encode("utf-8")).decode("ascii")))
    (a.out / "index.html").write_text(page, encoding="utf-8")
    print(f"{len(key)} 問（1 問 {a.seconds:g} 秒）。ブラウザで開く: {a.out / 'index.html'}（{(a.out / 'index.html').stat().st_size / 1e6:.1f} MB）")
    return 0


def parse_code(text: str) -> dict:
    """終わりの画面の「答えの文字」→ answers.json と同じ形。`#` の後ろがあれば、key.json と同じ形にして `key` に入れる。"""
    text, _, sealed = "".join(text.split()).partition("#")  # 途中で折り返された文字でも読めるように、空白と改行は捨てる
    name, _, body = text.rpartition(":")
    out = {}
    for i, q in enumerate(body.split(",")):
        if q and q[0] in "xy":
            sure = q[1:2]
            out[str(i)] = {"pick": q[0], "why": ["abcdefghi".index(c) for c in q[1:] if c in "abcdefghi"]}
            if sure.isdigit():
                out[str(i)]["sure"] = int(sure)
    ans = {"id": name, "answers": out}
    try:
        ans["key"] = unseal(name, sealed)
    except (ValueError, IndexError):  # `#` の後ろが無いか、途中で切れている（答えの分だけなら、ページのフォルダと合わせて数えられる）
        pass
    return ans


def sign_test(wins: int, n: int) -> float:
    """両側の符号検定（偶然に、これ以上かたよる確率）。"""
    from scipy.stats import binomtest

    return float(binomtest(wins, n).pvalue) if n else 1.0


def report(key: dict, ans: dict) -> str:
    """組ごとに、答えを数える。"""
    pairs = list(dict.fromkeys(tuple(t.get("pair", key["tags"])) for t in key["trials"]))
    return "\n".join(report_pair(key, ans, p) for p in pairs)


def report_pair(key: dict, ans: dict, pair: tuple[str, str]) -> str:
    A, B = pair
    rows = []
    for k, t in enumerate(key["trials"]):
        if tuple(t.get("pair", key["tags"])) != pair:
            continue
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


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("stems", type=Path)
    m.add_argument("first")
    m.add_argument("second")
    m.add_argument("--out", type=Path, required=True)
    m.add_argument("--original", default="original_cut", help="元の WAV の名前（拡張子なし）")
    m.add_argument("--songs", default="", help="a01,a03 のように、曲を絞る")
    m.add_argument("--per-song", type=int, default=4)
    m.add_argument("--seconds", type=float, default=8.0)
    m.add_argument("--seed", type=int, default=0)
    m.add_argument("--also", action="append", default=[], help="ほかに混ぜる組（fr1:fr2 の形）")
    m.add_argument("--questions", type=int, default=0, help="組ごとの問の数の上限（くじで減らす。0 は減らさない）")
    m.add_argument("--jobs", type=int, default=1, help="同時に読む曲の数（曲の全体から作るときは、4 くらいに）")
    m.add_argument("--mp3", action="store_true", help="音を MP3 にする（大きさは 4 分の 1 ほど）")
    m.add_argument("--single", action="store_true", help="音を埋め込んだ 1 つのファイルにする")
    m.add_argument("--reveal", action="store_true", help="答え終わった後に、その場で答え合わせを見られるようにする")
    m.add_argument("--label", action="append", default=[], help="答え合わせで見せる名前（fr0=いまの製品と同じ の形）")
    m.add_argument("--credit", default="", help="ページの下に出す、音の出典")
    r = sub.add_parser("read")
    r.add_argument("folder", nargs="?", type=Path, default=None, help="ページのフォルダ（答えの文字に # の後ろがあれば、要らない）")
    r.add_argument("answers", help="答えの文字か、answers.json")
    return ap


def main() -> int:
    ap = parser()
    a = ap.parse_args()
    if a.cmd == "make":
        return make(a)
    ans = json.loads(Path(a.answers).read_text(encoding="utf-8")) if a.answers.endswith(".json") else parse_code(a.answers)
    if a.folder is None and "key" not in ans:
        ap.error("答えの文字の、# の後ろ（答え合わせに要る分）が、無いか、途中で切れている。ページの「コピー」で写し直すか、ページのフォルダも渡す")
    key = ans["key"] if a.folder is None else json.loads((a.folder / "key.json").read_text(encoding="utf-8"))
    if key["id"] != ans.get("id"):
        print(f"答えが、このフォルダのものではない（{ans.get('id')} と {key['id']}）", file=sys.stderr)
        return 1
    print(report(key, ans))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
