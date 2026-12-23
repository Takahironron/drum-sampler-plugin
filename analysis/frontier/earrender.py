"""キットを鳴らした音の「聞こえ」を、波形を作らずに計算する（実験用）。打を 1 つ変えたときの聞こえの差が、その打の近くだけの計算で出る。

混ざった音の帯域ごとのパワー（興奮パターン）は、打ごとのパワーの和で近似する（別々の太鼓の波形は、位相がそろわないので）。
それを `percept` と同じ式で大きさに直し、元の音と比べる。打の強さを変える・足す・消すを、少しずつ試して、差が減る方へ動かす（座標降下）。

鳴らし方は `extract.render_midi` と同じ: 目標のピークに最も近い音を選び、持ち上げは 12 dB まで、同じ種類の次の打で止める（シンバル以外）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import correlate1d, maximum_filter1d

from drumeval.extract import CHOKE_CLASSES, MAX_BOOST_DB, SAMPLE_LEAD_SEC, Kit, level_for_velocity, level_range_for, velocity_for_level
from drumeval.labels import Hit

from .percept import EarConfig, band_centers, excitation, frame_sec, onset_flux, reference_gain, specific_loudness, temporal_window, threshold_in_quiet_db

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
    """`onset` は、差に足す「立ち上がりの抜け＋余分」の重み（0 なら大きさの差だけ。1 なら `percept.compare` の 聞こえ＋抜け＋余分 と同じ形）。"""

    def __init__(self, x: np.ndarray, kit: Kit, sr: int, cfg: EarConfig = EarConfig(), max_sec: float = 2.0, window_sec: float = 1.0, onset: float = 0.0,
                 common: bool = False):
        self.cfg, self.sr, self.kit, self.dt = cfg, sr, kit, frame_sec(cfg, sr)
        self.common = common  # 奏法に分けたノートの、強さの範囲を種類で共通にする（同じ強さが、どのノートでも同じ大きさを指す）
        self.x = np.asarray(x, dtype=np.float64)
        self.ref = reference_gain(x, sr, cfg)
        nx = specific_loudness(temporal_window(excitation(x, sr, cfg) * self.ref, cfg), sr, cfg)
        k = max(int(round(cfg.smooth_sec / cfg.hop_sec)), 1)
        w = np.hanning(k + 2)[1:-1]
        self.smooth = w / w.sum()
        self.pad = (w.size - 1) // 2
        tq = 10.0 ** (threshold_in_quiet_db(band_centers(cfg, sr)) / 10.0)[:, None]  # `specific_loudness` の式の定数
        self._c0, self._c1 = (0.08 * tq**cfg.exponent).astype(np.float32), (0.5 / tq).astype(np.float32)
        nx = nx.astype(np.float32)
        self.target = self._smooth(nx)
        self.T = nx.shape[1]
        self.unit = float(self.target.sum()) + 1e-12  # 差は、元の大きさの和に対する割合で数える
        self.onset = onset
        self.rise = onset_flux(nx, cfg)  # 元の立ち上がりと、時刻のずれを許す幅で広げたもの
        self.tol = 2 * int(round(cfg.onset_tolerance_sec / cfg.hop_sec)) + 1
        self.rise_near = maximum_filter1d(self.rise, self.tol, axis=1)
        self.rise_unit = float(self.rise.sum()) + 1e-12
        lag = max(int(round(cfg.onset_lag_sec / cfg.hop_sec)), 1)
        self.reach = max(self.pad + 1, lag + self.tol // 2 + 1 if onset else 0)  # 1 コマの差を計算するのに要る、前後のコマ
        self.window = int(window_sec / self.dt)  # 打 1 つを決めるときに見る長さ。短いと、長い余韻の分を見ずに決めてしまう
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
                self.pat[c].append(self.pattern(s, max_sec))
        self.E = np.zeros((nx.shape[0], self.T))
        self.items: dict[str, list[Item]] = {}
        self.grid: dict[str, tuple[float, float]] | None = None  # MIDI の強さの刻みで探すときの、強さの範囲（`snap`）
        self.release = np.exp(-np.arange(int(4.0 / self.dt)) * self.dt / cfg.tau_fast)

    def pattern(self, audio: np.ndarray, max_sec: float = 2.0) -> list[np.ndarray]:
        """音 1 つの、帯域ごとのパワーの型（コマの中の位置 `SUB` 通り）。"""
        hop = int(round(self.dt * self.sr))
        s = np.asarray(audio[: int(max_sec * self.sr)], dtype=np.float32)
        zero = np.zeros(hop * 8, np.float32)
        return [temporal_window(excitation(np.concatenate([zero[: o * hop // SUB], s, zero]), self.sr, self.cfg, np.float32), self.cfg) * self.ref
                for o in range(SUB)]

    def _loud(self, E: np.ndarray) -> np.ndarray:
        """`percept.specific_loudness` と同じ式（定数を先に作っておき、単精度で計算する）。"""
        e = np.maximum(E, 0.0).astype(np.float32)
        e *= self._c1
        e += np.float32(0.5)
        n = e ** np.float32(self.cfg.exponent)
        n -= np.float32(1.0)
        n *= self._c0
        return np.maximum(n, np.float32(0.0), out=n)

    def _smooth(self, n: np.ndarray) -> np.ndarray:
        """前後の `smooth_sec` で均す（音の外は 0）。"""
        return correlate1d(n, self.smooth[::-1], axis=1, mode="constant", cval=0.0, origin=self.pad - self.smooth.size // 2)

    def seat(self, it: Item) -> tuple[int, float]:
        """その打で鳴る音の番号（`pools` の中）と、目標のピーク（dB）。プラグインの約束では、強さに一番近いピークの音。"""
        return int(np.argsort(np.abs(self.pools[it.cls] - it.level), kind="stable")[0]), it.level

    def contribution(self, it: Item, stop: float | None) -> tuple[int, np.ndarray]:
        """打 1 つ分のパワー [帯域, コマ] と、始まりのコマ。`stop` は同じ種類の次の打の時刻（そこで止める）。"""
        j, level = self.seat(it)
        g = 10.0 ** (min(level - self.pools[it.cls][j], MAX_BOOST_DB) / 10.0)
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
        self._rebuild()

    def _rebuild(self) -> None:
        self.E[:] = 0.0
        for lst in self.items.values():
            on = [i for i in lst if i.on]
            for k, it in enumerate(on):
                self._add(self.E, 0, *self.contribution(it, on[k + 1].time if k + 1 < len(on) else None), 1.0)

    def snap(self) -> None:
        """強さを MIDI の刻み（1〜127）に乗せ、ここから先は、その刻みの上だけで探す。

        刻みは 0.24 dB ほどだが、音量の近い音が並ぶキットでは、書き出すときのその丸めで、選ばれる音が入れ替わる。丸めた後の値で比べておけば、
        書き出した MIDI を鳴らした音が、ここで計算した音と同じになる。
        """
        self.grid = self._ranges()
        for lst in self.items.values():
            for i in lst:
                i.level = self._on_grid(i.cls, i.level)
        self._rebuild()

    def _ranges(self) -> dict[str, tuple[float, float]]:
        """いまの打の強さが入る、ノートごとの範囲。"""
        out = dict(self.kit.level_range)
        key = base_class if self.common else (lambda c: c)
        for c in self.pools:
            lv = [i.level for lst in self.items.values() for i in lst if i.on and key(i.cls) == key(c)]
            if lv:
                out[c] = level_range_for(lv)
            elif c not in out:  # 打が 1 つも残っていないノート（全部が、ほかのノートへ移った後など）。また選べるように、音のピークから決める
                out[c] = level_range_for([float(p) for p in self.pools[c]])
        return out

    def _on_grid(self, cls: str, level: float) -> float:
        if self.grid is None:
            return level
        return level_for_velocity(velocity_for_level(level, self.grid[cls]), self.grid[cls])

    def distance(self, a: int = 0, b: int | None = None, E: np.ndarray | None = None) -> float:
        """コマ a〜b の聞こえの差（元の大きさの和に対する割合。`onset` があれば立ち上がりの差も）。E を渡すと、その区間（前後 `reach` コマつき）の値を使う。"""
        b = self.T if b is None else b
        lo, hi = max(a - self.reach, 0), min(b + self.reach, self.T)
        if E is None:
            E = self.E[:, lo:hi]
        n = self._loud(E)
        v = float(np.abs(self._smooth(n)[:, a - lo : b - lo] - self.target[:, a:b]).sum()) / self.unit
        if self.onset:
            f = onset_flux(n, self.cfg)
            miss = np.maximum(self.rise[:, a:b] - maximum_filter1d(f, self.tol, axis=1)[:, a - lo : b - lo], 0.0).sum()
            extra = np.maximum(f[:, a - lo : b - lo] - self.rise_near[:, a:b], 0.0).sum()
            v += self.onset * float(miss + extra) / self.rise_unit
        return v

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
        lo, hi = max(a - self.reach, 0), min(b + self.reach, self.T)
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
        options = list(dict.fromkeys((on, self._on_grid(cls, level), cls) for on, level, cls in options))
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
        if (on, level, cls) != same:
            self.apply(it, on, level, cls)
        return on, level, now - best[0]

    def apply(self, it: Item, on: bool, level: float, cls: str | None = None) -> None:
        """打を 1 つ、比べずに変えて、全体の表も直す。"""
        prev, nxt = self._neighbours(it)
        stop = nxt.time if nxt else None
        choke = it.cls in self.choked and prev is not None
        if it.on:
            self._add(self.E, 0, *self.contribution(it, stop), -1.0)
        if choke and it.on != on:
            self._add(self.E, 0, *self.contribution(prev, it.time if it.on else stop), -1.0)
            self._add(self.E, 0, *self.contribution(prev, it.time if on else stop), 1.0)
        it.on, it.level, it.cls = on, level, it.cls if cls is None else cls
        if on:
            self._add(self.E, 0, *self.contribution(it, stop), 1.0)

    def result(self) -> tuple[list[Hit], Kit]:
        """いまの打を MIDI の強さに直したものと、強さの範囲（`level_range`）をそれに合わせ直したキット（音は同じ）。"""
        ranges = {**self.kit.level_range, **(self.grid if self.grid is not None else self._ranges())}
        every = [i for lst in self.items.values() for i in lst if i.on]
        out = [Hit(i.time, i.cls, velocity_for_level(i.level, ranges[i.cls])) for i in every]
        return sorted(out, key=lambda h: h.time), Kit(self.kit.sr, self.kit.parts, self.kit.feat_norm, ranges)
