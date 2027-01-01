"""強さの段ごとに「どの音を鳴らすか」の表を持つ（実験 22。実験用）。

いまの約束では、MIDI の強さ（127 段）が、鳴らす大きさと「24 音のどれが鳴るか」の両方を決める。鳴るのは、目標の大きさに一番近い音なので、隣り合う
何段かは同じ音を鳴らし、大きさのそろった曲では、どの強さでも鳴らない音も出る。大きさは 1 段で 0.24 dB しか変わらないので、隣り合う段が別の音を
鳴らしてもよい。段ごとの表を曲の打に合わせて作れば、大きさはほとんど変えずに、音を選べる。

ノートの番号と MIDI の形は変わらない（1 つの種類に 1 つのノート、強さが上がれば必ず大きくなる）。同じ音を、段の大きさに合わせた写しとして、
いくつもの段に置いたキット（`Spread.expanded`）を書き出せば、いまのエンジンのままでも鳴る。
"""

from __future__ import annotations

import numpy as np

from drumeval.extract import SAMPLE_LEAD_SEC, Kit, Layer, level_for_velocity, velocity_for_level

from .earrender import EarRenderer, Item, base_class

SLOTS = 127
REACH_DB = 3.0  # 音を、もとの大きさから、どこまで動かした段に置いてよいか
# その中に音が少なければ、大きさの近い方から、この数までは置いてよい。1 ＝ 一番近い音だけ。小さい打が多いのに、小さい音が切り出せない曲では、その打が
# みな、いちばん小さい 1 つの音で鳴る。4 にすると、選べる音は増えるが、大きい打の音を小さく鳴らすことになる（記録 5 の 6.6。まだ 1 のまま）
LEAST = 1


class Spread(EarRenderer):
    """段ごとに鳴らす音の表（`table[ノート][強さ − 1]` ＝ `pools` の番号）を持つ `EarRenderer`。段の幅は、はじめの強さの範囲のまま動かさない。"""

    def __init__(self, x, kit: Kit, sr: int, reach_db: float = REACH_DB, start: str = "nearest", **kw):
        super().__init__(x, kit, sr, **kw)
        self.reach_db = reach_db
        self.chunk_sec = 0.0  # 0 なら、打を時刻の順に直す（`order`）
        self.grid = {c: tuple(kit.level_range[c]) for c in self.pools}
        self.levels = {c: np.array([level_for_velocity(v, self.grid[c]) for v in range(1, SLOTS + 1)]) for c in self.pools}
        self.table = {c: (self.nearest if start == "nearest" else self.even)(c) for c in self.pools}

    def close(self, c: str, level: float, reach_db: float) -> np.ndarray:
        """大きさが `level` から `reach_db` までの音。`LEAST` 個より少なければ、近い方から `LEAST` 個。"""
        d = np.abs(self.pools[c] - level)
        n = min(LEAST, d.size) - 1
        return np.flatnonzero(d <= max(reach_db, np.partition(d, n)[n] + 1e-9))

    def allowed(self, c: str, k: int) -> np.ndarray:
        """段 k に置いてよい音。"""
        return self.close(c, self.levels[c][k], self.reach_db)

    def nearest(self, c: str) -> np.ndarray:
        """いまの約束と同じ表。"""
        return np.array([int(np.argsort(np.abs(self.pools[c] - v), kind="stable")[0]) for v in self.levels[c]])

    def even(self, c: str) -> np.ndarray:
        """打を見ずに作る表: 置いてよい音のうち、しばらく使っていないものを順に置く。"""
        last, out = np.full(self.pools[c].size, 10**6), np.zeros(SLOTS, int)
        for k in range(SLOTS - 1, -1, -1):
            a = self.allowed(c, k)
            d = np.abs(self.pools[c][a] - self.levels[c][k])
            j = a[np.lexsort((d, -np.minimum(last[a], 10**6)))[0]]
            last += 1
            last[j] = 0
            out[k] = j
        return out

    def seat(self, it: Item) -> tuple[int, float]:
        j = it.info.get("j")
        return (int(self.table[it.cls][velocity_for_level(it.level, self.grid[it.cls]) - 1]) if j is None else j), it.level

    def load(self, items: list[Item]) -> None:
        for i in items:
            if i.cls in self.grid:
                i.info.setdefault("s0", i.level)
                i.level = self._on_grid(i.cls, i.level)
        super().load(items)

    def every(self) -> list[Item]:
        return sorted((i for l in self.items.values() for i in l), key=lambda i: i.time)

    def order(self) -> list[Item]:
        """打を直す順。ふつうは時刻の順。`chunk_sec` があれば、曲をその秒数ごとに区切り、偶数番目の区間を全部、次に奇数番目の区間を全部。

        1 つの打が関わるのは、音の長さ（2 秒まで）と、見る長さ（1 秒）の中だけなので、間が 1 区間あいた区間どうしは、別々に計算しても同じ答えになる
        ＝ C++ で、何本のスレッドで分けても、この順で 1 本で計算したのと同じ（`cpp/refit.hpp` の `eachItem`）。
        """
        if not self.chunk_sec:
            return self.every()
        return sorted(self.every(), key=lambda i: (int(i.time // self.chunk_sec) % 2, int(i.time // self.chunk_sec)))

    def sweep(self, stay: float = 1e-4, notes: bool = False, near: int = 8) -> int:
        """1 打ずつ、近くの段（±`near` 段の全部と、もう少し離れた所）を試して、差の小さいものにする。"""
        n = 0
        for it in self.order():
            lo, hi = self.grid[it.cls]
            step, s0 = (hi - lo) / 126.0, it.info["s0"]
            opts = [(True, float(np.clip(it.level + d, s0 - 9.0, s0 + 9.0))) for d in [k * step for k in range(-near, near + 1) if k] + [-6.0, -4.0, -3.0, 3.0, 4.0, 6.0]]
            if notes:
                opts += [(True, it.level + k * step, c) for c in self.pools if base_class(c) == base_class(it.cls) and c != it.cls for k in (-2, -1, 0, 1, 2)]
            n += self.try_options(it, opts, lambda v, s0=s0: stay * ((v - s0) / 6.0) ** 2)[2] > 0
        return n

    def costs(self, it: Item, options: list[tuple[int, float]]) -> np.ndarray | None:
        """その打を (音, 大きさ) のそれぞれで鳴らしたときの、近くの差。"""
        _, nxt = self._neighbours(it)
        stop = nxt.time if nxt else None
        f0 = int(round((it.time - SAMPLE_LEAD_SEC) / self.dt))
        a, b = max(f0 - 1, 0), min(f0 + self.window, self.T)
        if b - a < 4:
            return None
        lo, hi = max(a - self.reach, 0), min(b + self.reach, self.T)
        base = self.E[:, lo:hi].copy()
        self._add(base, lo, *self.contribution(it, stop), -1.0)
        out = []
        for j, level in options:
            E = base.copy()
            self._add(E, lo, *self.contribution(Item(it.cls, it.time, level, info={"j": int(j)}), stop), 1.0)
            out.append(self.distance(a, b, E))
        return np.array(out)

    def fit_table(self, c: str, width_db: float = 1.5, sweeps: int = 3) -> int:
        """ノート c の表を、打の求めに合わせて置き直す。

        打ごとに、いまの大きさのまま、どの音が合うか（`costs`）を測り、「どの打も、近くの段で合う音を選べる」ように、段を 1 つずつ置き換える。
        """
        items = [i for i in self.items[base_class(c)] if i.cls == c]
        J = self.pools[c].size
        if len(items) < 2 or J < 2:
            return 0
        rows, bend = [], []
        for it in items:
            js = self.close(c, it.level, self.reach_db + width_db)
            now = self.seat(it)[0]
            js = np.unique(np.append(js, now))
            v = self.costs(it, [(j, it.level) for j in js] + [(now, it.level - 1.0), (now, it.level + 1.0)])
            if v is None:
                continue
            row = np.full(J, np.inf)
            row[js] = v[:-2]
            rows.append((it.level, row))
            bend.append((v[-1] + v[-2]) / 2 - row[now])
        if len(rows) < 2:
            return 0
        C = np.stack([r for _, r in rows])
        d = self.levels[c][None] - np.array([l for l, _ in rows])[:, None]
        pen = np.where(np.abs(d) <= width_db, max(float(np.median(bend)), 1e-7) * d**2, np.inf)
        T = self.table[c].copy()
        cost, moved = C[:, T] + pen, 0
        for _ in range(sweeps):
            n = 0
            for k in range(SLOTS):
                keep = cost[:, k].copy()
                cost[:, k] = np.inf
                others = np.minimum(cost.min(axis=1), 1e3)
                a = self.allowed(c, k)
                tot = np.minimum(others[:, None], C[:, a] + pen[:, k : k + 1]).sum(axis=0)
                b, cur = int(np.argmin(tot)), float(np.minimum(others, keep).sum())
                if tot[b] < cur - 1e-9:
                    T[k], n = a[b], n + 1
                cost[:, k] = C[:, T[k]] + pen[:, k]
            moved += n
            if n == 0:
                break
        self.table[c] = T
        self._rebuild()
        return moved

    def expanded(self, kit: Kit | None = None) -> Kit:
        """段の表を、いまの約束（目標に一番近いピークの音が鳴る）だけで表したキット。段の大きさに合わせた写しを置く。

        同じ音が続く段は、その両端にだけ置けば足りる（間の段からは、どちらかの端が一番近い）。
        `kit` に、席の並びとピークが同じ別のキット（`stereo.stereo_kits` の、左か右）を渡すと、その音で作る。
        """
        kit, parts = kit or self.kit, {}
        for c in self.pools:
            pool = sorted(((s, p) for s, p, _ in kit.all_samples(c)), key=lambda t: t[1])
            T, L = self.table[c], self.levels[c]
            ks = [k for k in range(SLOTS) if k in (0, SLOTS - 1) or T[k] != T[k - 1] or T[k] != T[k + 1]]
            parts[c] = [Layer(0, 127, [pool[T[k]][0] * 10 ** ((L[k] - pool[T[k]][1]) / 20) for k in ks], [0.0] * len(ks), [float(L[k]) for k in ks],
                              [[] for _ in ks], [None] * len(ks))]
        return Kit(kit.sr, parts, kit.feat_norm, {**kit.level_range, **self.grid})


def items_of(hits, kit: Kit) -> list[Item]:
    return [Item(h.cls, h.time, level_for_velocity(h.velocity, kit.level_range[h.cls])) for h in hits if h.cls in kit.level_range]


def fit_spread(x, sr, kit: Kit, items: list[Item], rounds: int = 2, notes: bool = False, reach_db: float = REACH_DB, start: str = "nearest", stay: float = 1e-4, make=None,
               chunk_sec: float = 0.0) -> Spread:
    """強さを選び直し、段の表も、打の求めに合わせて置き直す（強さと交互に `rounds` 回）。

    `start` は、はじめの表: "nearest" ＝ いまの約束と同じ（目標に一番近い音）、"even" ＝ 打を見ずに、大きさの近い音を順に散らす。
    `stay` は、強さが、測った大きさから離れる罰（`exp6_refit.STAY`。製品に入れるなら、10 倍の `KEEP`）。
    `make` に別の作り手（`guard.Guarded` など）を渡すと、`Spread` の代わりに使う。`rounds` が 0 なら、強さだけ（① と同じ）。
    `chunk_sec` は、打を直す順（`Spread.order`）。
    """
    R = (make or Spread)(x, kit, sr, reach_db=reach_db, start=start, onset=1.0)
    R.chunk_sec = chunk_sec
    R.load(items)
    for w in (0.0, 1.0):  # まず大きさだけで、次に立ち上がりも（`final.fit` と同じ）
        R.onset = w
        for _ in range(2):
            if R.sweep(stay, notes) < 0.02 * max(len(items), 1):
                break
    for _ in range(rounds):
        n = sum(R.fit_table(c) for c in R.pools)
        R.sweep(stay, notes)
        if n == 0:
            break
    return R


def improve_sounds(R: Spread, segments, seed: int = 0, rounds: int = 2, polish: bool = True) -> Spread:
    """段の表の上で、キットに入れる 24 音そのものも直す: 別の打の音との入れ替え（`exp8_select.choose`）と、磨き（`polish`）。どれも、差が減るときだけ。"""
    from .exp8_select import choose
    from .final import adopt, polished

    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        R.kit, n = choose(R, R.kit, segments, rng)
        n += sum(R.fit_table(c) for c in R.pools)
        R.sweep()
        if n == 0:
            break
    for _ in range(2 if polish else 0):
        R.kit, _ = adopt(R, R.kit, polished(R, R.kit))
        R.sweep()
    return R
