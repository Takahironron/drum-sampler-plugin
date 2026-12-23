"""キットを鳴らした音の「聞こえ」を、波形を作らずに計算する（実験用）。打を 1 つ変えたときの聞こえの差が、その打の近くだけの計算で出る。

混ざった音の帯域ごとのパワー（興奮パターン）は、打ごとのパワーの和で近似する（別々の太鼓の波形は、位相がそろわないので）。
それを `percept` と同じ式で大きさに直し、元の音と比べる。打の強さを変える・足す・消すを、少しずつ試して、差が減る方へ動かす（座標降下）。

鳴らし方は `extract.render_midi` と同じ: 目標のピークに最も近い音を選び、持ち上げは 12 dB まで、同じ種類の次の打で止める（シンバル以外）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from drumeval.extract import CHOKE_CLASSES, MAX_BOOST_DB, SAMPLE_LEAD_SEC, Kit, level_range_for, velocity_for_level
from drumeval.labels import Hit

from .percept import EarConfig, excitation, frame_sec, reference_gain, specific_loudness, temporal_window

SUB = 5  # 5 ms のコマを、さらに 5 つに分けた位置ごとに、音の型を作っておく


def base_class(name: str) -> str:
    """奏法に分けた種類の名前（"hihat~1"）→ もとの種類（"hihat"）。分けていなければそのまま。"""
    return name.split("~")[0]


@dataclass
class Item:
    cls: str
    time: float
    level: float  # 目標のピーク（dB）
    on: bool = True
    cost: float = 0.0  # 鳴らすことの罰（負なら褒美）。打の足し引きを決めるときに使う
    fixed: bool = False
    info: dict = field(default_factory=dict)


class EarRenderer:
    def __init__(self, x: np.ndarray, kit: Kit, sr: int, cfg: EarConfig = EarConfig(), max_sec: float = 2.0, window_sec: float = 0.35):
        self.cfg, self.sr, self.kit, self.dt = cfg, sr, kit, frame_sec(cfg, sr)
        self.x = np.asarray(x, dtype=np.float64)
        self.ref = reference_gain(x, sr, cfg)
        nx = specific_loudness(temporal_window(excitation(x, sr, cfg) * self.ref, cfg), sr, cfg)
        k = max(int(round(cfg.smooth_sec / cfg.hop_sec)), 1)
        w = np.hanning(k + 2)[1:-1]
        self.smooth = w / w.sum()
        self.pad = (w.size - 1) // 2
        self.target = self._smooth(nx)
        self.T = nx.shape[1]
        self.unit = float(self.target.sum()) + 1e-12  # 差は、元の大きさの和に対する割合で数える
        self.window = int(window_sec / self.dt)
        self.pools, self.pat = {}, {}
        split = {base_class(c) for c in kit.parts if "~" in c}
        # 同じ種類の次の打で止める種類。高さの違うタムは止め合わないので、奏法に分けたタムは、ここでは止めない（近似）
        self.choked = {c for c in kit.parts if base_class(c) in CHOKE_CLASSES and not (base_class(c) == "tom" and "tom" in split)}
        hop = int(round(self.dt * sr))
        for c in kit.parts:
            pool = sorted(((s, p) for s, p, _ in kit.all_samples(c)), key=lambda t: t[1])
            self.pools[c] = np.array([p for _, p in pool])
            self.pat[c] = []
            for s, _ in pool:
                s = s[: int(max_sec * sr)]
                self.pat[c].append([temporal_window(excitation(np.concatenate([np.zeros(o * hop // SUB), s, np.zeros(hop * 8)]), sr, cfg), cfg) * self.ref
                                    for o in range(SUB)])
        self.E = np.zeros((nx.shape[0], self.T))
        self.items: dict[str, list[Item]] = {}
        self.release = np.exp(-np.arange(self.window * 12) * self.dt / cfg.tau_fast)

    def _smooth(self, n: np.ndarray) -> np.ndarray:
        p = np.pad(n, ((0, 0), (self.pad, self.smooth.size - 1 - self.pad)))
        c = np.lib.stride_tricks.sliding_window_view(p, self.smooth.size, axis=1)
        return c @ self.smooth[::-1]

    def contribution(self, it: Item, stop: float | None) -> tuple[int, np.ndarray]:
        """打 1 つ分のパワー [帯域, コマ] と、始まりのコマ。`stop` は同じ種類の次の打の時刻（そこで止める）。"""
        pk = self.pools[it.cls]
        j = int(np.argsort(np.abs(pk - it.level), kind="stable")[0])
        g = 10.0 ** (min(it.level - pk[j], MAX_BOOST_DB) / 10.0)
        u = (it.time - SAMPLE_LEAD_SEC) / self.dt * SUB
        u = int(round(u))
        f0, o = u // SUB, u % SUB
        P = self.pat[it.cls][j][o] * g
        if stop is not None and it.cls in self.choked:
            k = int(round(stop / self.dt)) - f0
            if k < P.shape[1]:
                k = max(k, 1)
                P = np.concatenate([P[:, :k], P[:, k - 1 : k] * self.release[None, : max(min(P.shape[1] - k, self.release.size), 0)]], axis=1)
        return f0, P

    def _span(self, f0: int, n: int) -> tuple[int, int, int]:
        a, b = max(f0, 0), min(f0 + n, self.T)
        return a, b, a - f0

    def _add(self, E: np.ndarray, off: int, f0: int, P: np.ndarray, sign: float) -> None:
        a, b = max(f0, off), min(f0 + P.shape[1], off + E.shape[1])
        if b > a:
            E[:, a - off : b - off] += sign * P[:, a - f0 : b - f0]

    def load(self, items: list[Item]) -> None:
        self.items = {b: sorted((i for i in items if base_class(i.cls) == b and i.cls in self.pools), key=lambda i: i.time)
                      for b in dict.fromkeys(base_class(c) for c in self.pools)}
        self.E[:] = 0.0
        for c, lst in self.items.items():
            on = [i for i in lst if i.on]
            for k, it in enumerate(on):
                self._add(self.E, 0, *self.contribution(it, on[k + 1].time if k + 1 < len(on) else None), 1.0)

    def distance(self, a: int = 0, b: int | None = None, E: np.ndarray | None = None) -> float:
        """コマ a〜b の聞こえの差（元の大きさの和に対する割合）。E を渡すと、その区間（前後 `pad` コマつき）の値を使う。"""
        b = self.T if b is None else b
        if E is None:
            lo, hi = max(a - self.pad - 1, 0), min(b + self.pad + 1, self.T)
            E = self.E[:, lo:hi]
        else:
            lo = max(a - self.pad - 1, 0)
        n = self._smooth(specific_loudness(np.maximum(E, 0.0), self.sr, self.cfg))
        return float(np.abs(n[:, a - lo : b - lo] - self.target[:, a:b]).sum()) / self.unit

    def _neighbours(self, it: Item) -> tuple[Item | None, Item | None]:
        on = [i for i in self.items[base_class(it.cls)] if i.on and i is not it]
        prev = [i for i in on if i.time <= it.time]
        nxt = [i for i in on if i.time > it.time]
        return (prev[-1] if prev else None), (nxt[0] if nxt else None)

    def try_options(self, it: Item, options: list[tuple], penalty=None) -> tuple[bool, float, float]:
        """`options`（鳴らすか, 強さ[, ノート]）のうち、差 ＋ 罰が最も小さいものにする。返り値: (鳴らすか, 強さ, 減った量)。

        `penalty(強さ)` は、強さごとの罰（元の強さから離れるほど大きい罰など）。
        """
        prev, nxt = self._neighbours(it)
        choke = it.cls in self.choked
        f0 = int(round((it.time - SAMPLE_LEAD_SEC) / self.dt))
        a, b = max(f0 - 1, 0), min(f0 + self.window, self.T)
        if b - a < 4:
            return it.on, it.level, 0.0
        lo, hi = max(a - self.pad - 1, 0), min(b + self.pad + 1, self.T)
        base = self.E[:, lo:hi].copy()
        stop_next = nxt.time if nxt else None
        if it.on:
            self._add(base, lo, *self.contribution(it, stop_next), -1.0)
        tail_on = tail_off = None
        if prev is not None and choke:
            tail_on, tail_off = self.contribution(prev, it.time), self.contribution(prev, stop_next)
            self._add(base, lo, *(tail_on if it.on else tail_off), -1.0)
        best, now = None, None
        same = (it.on, it.level, it.cls)  # いまのままも、必ず比べる
        options = [(o[0], o[1], o[2] if len(o) > 2 else it.cls) for o in options]
        for on, level, cls in [same] + [o for o in options if o != same]:
            E = base.copy()
            q = Item(cls, it.time, level, on)
            if on:
                self._add(E, lo, *self.contribution(q, stop_next), 1.0)
            if tail_on is not None:
                self._add(E, lo, *(tail_on if on else tail_off), 1.0)
            v = self.distance(a, b, E) + (it.cost if on else 0.0) + (penalty(level) if penalty is not None and on else 0.0)
            if (on, level, cls) == same:
                now = v
            if best is None or v < best[0] - 1e-12:
                best = (v, on, level, cls)
        assert now is not None
        _, on, level, cls = best
        if (on, level, cls) != same:  # 決めたものを、全体の表に入れる
            if it.on:
                self._add(self.E, 0, *self.contribution(it, stop_next), -1.0)
            if tail_on is not None:
                self._add(self.E, 0, *(tail_on if it.on else tail_off), -1.0)
            it.on, it.level, it.cls = on, level, cls
            if on:
                self._add(self.E, 0, *self.contribution(it, stop_next), 1.0)
            if tail_on is not None:
                self._add(self.E, 0, *(tail_on if on else tail_off), 1.0)
        return on, level, now - best[0]

    def result(self) -> tuple[list[Hit], Kit]:
        """いまの打を MIDI の強さに直したものと、強さの範囲（`level_range`）をそれに合わせ直したキット（音は同じ）。"""
        ranges = dict(self.kit.level_range)
        every = [i for lst in self.items.values() for i in lst if i.on]
        for c in self.pools:
            lv = [i.level for i in every if i.cls == c]
            if lv:
                ranges[c] = level_range_for(lv)
        out = [Hit(i.time, i.cls, velocity_for_level(i.level, ranges[i.cls])) for i in every]
        return sorted(out, key=lambda h: h.time), Kit(self.kit.sr, self.kit.parts, self.kit.feat_norm, ranges)
