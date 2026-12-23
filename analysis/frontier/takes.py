"""「同じ太鼓を、同じ強さで、もう一度叩いた」演奏を、正解つきで作る（実験用）。

StemGMD の 1 打ずつの音（10 キット × 9 種 × 10 段の強さ、CC BY 4.0）には、隣の強さが「同じ録音の音量違い」のものと、
「本当に別の録音」のものがある（波形の相関で見分ける。別の録音どうしの相関は、ハイハットとシンバルが 0.05〜0.3、スネアが 0.8〜0.95、
キックが 0.86〜0.99）。Groove MIDI の演奏を、1 度目はある録音で、2 度目は隣の強さの別の録音（音量は合わせる）で鳴らすと、
人が 2 回演奏したのに近い組になる。2 度目に、抜け・余分・音量・音色・時刻の違いを、決めた量だけ足せる。
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

from .common import DATA, WORK

SR = 44100
INSTRUMENTS = ("kick", "snare", "hihat_closed", "hihat_open", "hi_tom", "mid_tom", "low_tom", "crash_left", "ride")
KITS = ("bluebird", "brooklyn", "detroit_garage", "east_bay", "heavy", "motown_revisited", "portland", "retro_rock", "roots", "socal")
COARSE = {"kick": "kick", "snare": "snare", "hihat_closed": "hihat", "hihat_open": "hihat", "hi_tom": "tom", "mid_tom": "tom", "low_tom": "tom",
          "crash_left": "cymbal", "ride": "cymbal"}
# 細かい種類（`labels.GM_DRUM_MAP` の名前）→ 1 打ずつの音の名前
FINE_TO_INSTRUMENT = {
    "kick": "kick", "snare": "snare", "snare_rim": "snare", "snare_sidestick": "snare",
    "hihat": "hihat_closed", "hihat_closed": "hihat_closed", "hihat_pedal": "hihat_closed", "hihat_open": "hihat_open",
    "tom": "mid_tom", "tom_high": "hi_tom", "tom_mid": "mid_tom", "tom_low": "mid_tom", "tom_floor": "low_tom",
    "crash": "crash_left", "china": "crash_left", "splash": "crash_left", "cymbal": "crash_left", "ride": "ride", "ride_bell": "ride",
}
LEAD = int(0.002 * SR)
MAX_LEN = {"kick": 1.5, "snare": 1.5, "hihat": 1.5, "tom": 2.0, "cymbal": 4.0}


@dataclass
class Take:
    audio: np.ndarray  # 頭から 2 ms 目が立ち上がり
    level_db: float  # 頭の 150 ms の RMS（dB）
    take: int  # 録音の番号（同じ番号は、同じ録音の音量違い）


def _onset(a: np.ndarray) -> int:
    w = max(int(0.001 * SR), 1)
    env = np.sqrt(np.convolve(a[: int(0.2 * SR)] ** 2, np.ones(w) / w, mode="same"))
    return int(np.flatnonzero(env > 0.1 * env.max())[0])


@lru_cache(maxsize=None)
def bank(kit: str, instrument: str) -> tuple[Take, ...]:
    """強い順に 10 個。元のファイルは 1 つ 30 秒あるので、切った後の音を `FRONTIER_WORK` に作り置く。"""
    import soundfile as sf

    cache = WORK / "bank" / f"{kit}__{instrument}.npz"
    if cache.exists():
        with np.load(cache) as z:
            return tuple(Take(z[f"a{v}"].astype(np.float64), float(z["level"][v]), int(z["take"][v])) for v in range(10))
    out: list[Take] = []
    prev, tid = None, -1
    limit = int(MAX_LEN[COARSE[instrument]] * SR)
    for v in range(10):
        a, sr = sf.read(str(DATA / "single_hits" / "StemGMD_single_hits" / kit / f"{instrument}-{v}.wav"), dtype="float64", always_2d=True)
        assert sr == SR
        a = a.mean(axis=1)
        s = max(_onset(a) - LEAD, 0)
        a = a[s : s + limit].copy()
        n_out = min(int(0.02 * SR), a.size)
        a[-n_out:] *= np.linspace(1.0, 0.0, n_out)
        same = False
        if prev is not None:
            n = min(a.size, prev.size, SR)
            best = 0.0
            for lag in range(-8, 9):  # 頭の合わせ方の数サンプルのずれを許す
                p, q = (prev[: n - 8], a[lag : lag + n - 8]) if lag >= 0 else (prev[-lag : -lag + n - 8], a[: n - 8])
                m = min(p.size, q.size)
                best = max(best, float(np.dot(p[:m], q[:m]) / (np.linalg.norm(p[:m]) * np.linalg.norm(q[:m]) + 1e-12)))
            same = best > 0.995
        if not same:
            tid += 1
        out.append(Take(a, 20.0 * np.log10(np.sqrt(np.mean(a[: int(0.15 * SR)] ** 2)) + 1e-9), tid))
        prev = a
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, level=[t.level_db for t in out], take=[t.take for t in out], **{f"a{v}": t.audio.astype(np.float32) for v, t in enumerate(out)})
    return tuple(out)


@dataclass(frozen=True)
class Event:
    instrument: str
    time: float
    velocity: int
    index: int  # 1 打ずつの音の番号（0 が最も強い）
    level_db: float  # 鳴らす大きさ（頭の 150 ms の RMS、dB）
    kit: str
    shift: float = 0.0  # 時刻のずれ（秒）
    max_sec: float | None = None  # 余韻を切る長さ

    @property
    def cls(self) -> str:
        return COARSE[self.instrument]


def performance(hits, kit: str) -> list[Event]:
    """打点（細かい種類と強さ）→ 1 度目の演奏。"""
    ev = []
    for h in sorted(hits, key=lambda h: h.time):
        inst = FINE_TO_INSTRUMENT.get(h.cls)
        if inst is None:
            continue
        v = int(h.velocity or 100)
        pos = float(np.clip((127 - v) / 12.7, 0.0, 9.0))
        takes = bank(kit, inst)
        levels = [t.level_db for t in takes]
        level = float(np.interp(pos, np.arange(10), levels))
        if h.cls == "hihat_pedal":
            level -= 4.0
        ev.append(Event(inst, h.time, v, int(round(pos)), level, kit))
    return ev


def another_take(ev: list[Event], rng: np.random.Generator) -> list[Event]:
    """2 度目の演奏: 強さの最も近い「別の録音」に入れ替える（音量は同じ）。候補が 2 つ（上と下）あれば、乱数で選ぶ。"""
    out = []
    for e in ev:
        takes = bank(e.kit, e.instrument)
        cand = [i for i in range(10) if takes[i].take != takes[e.index].take]
        if not cand:
            out.append(e)
            continue
        dist = np.array([abs(i - e.index) for i in cand])
        near = [cand[k] for k in np.flatnonzero(dist <= dist.min() + 1)]
        out.append(replace(e, index=int(near[int(rng.integers(len(near)))])))
    return out


@dataclass
class Rendered:
    mix: np.ndarray
    parts: dict[str, np.ndarray] = field(default_factory=dict)


def render(ev: list[Event], duration: float, class_gain_db: dict[str, float] | None = None, choke: bool = False) -> Rendered:
    """鳴らす。閉じたハイハットは、前のハイハットを止める（5 ms）。`choke` なら、製品と同じく同じ種類の次の打で前の音を止める（シンバル以外）。"""
    n = int(duration * SR)
    parts = {c: np.zeros(n) for c in ("kick", "snare", "hihat", "tom", "cymbal")}
    ev = sorted(ev, key=lambda e: e.time + e.shift)
    fade = int(0.005 * SR)
    for k, e in enumerate(ev):
        t = bank(e.kit, e.instrument)[e.index]
        g = 10.0 ** ((e.level_db - t.level_db + (class_gain_db or {}).get(e.cls, 0.0)) / 20.0)
        a = t.audio
        start = int(round((e.time + e.shift) * SR)) - LEAD
        end = a.size
        if e.max_sec is not None:
            end = min(end, LEAD + int(e.max_sec * SR))
        if e.cls == "hihat" or (choke and e.cls != "cymbal"):
            nxt = next((q for q in ev[k + 1 :] if q.cls == e.cls), None)
            if nxt is not None:
                end = min(end, max(int(round((nxt.time + nxt.shift) * SR)) - start, fade))
        a = a[: end + fade] * g if end < a.size else a * g
        if end < t.audio.size:
            m = min(fade, a.size)
            a[-m:] = a[-m:] * np.linspace(1.0, 0.0, m)
        s0 = max(-start, 0)
        start = max(start, 0)
        m = min(a.size - s0, n - start)
        if m > 0:
            parts[e.cls][start : start + m] += a[s0 : s0 + m]
    return Rendered(sum(parts.values()), parts)


def grooves(max_seconds: float = 24.0) -> list[tuple[str, str, list]]:
    """StemGMD の標本と同じ 12 曲の演奏（Groove MIDI）と、そのキット。返り値: (曲ID, キット, 打点)。"""
    from drumeval.labels import load_hits_midi

    out = []
    for d in sorted((DATA / "stemgmd_stems").iterdir()):
        if not (d / "hits.mid").exists():
            continue
        name = d.name.split("_")[1]
        kit = next(k for k in KITS if k.replace("_", "")[:12] == name)
        hits = [h for h in load_hits_midi(d / "hits.mid") if h.time < max_seconds - 0.3]
        out.append((d.name, kit, hits))
    return out
