"""「2 つ目の音」の守りを、鳴らした音で選ぶ直し（①・①②③）に足す（実験 32。実験用）。

曲の全体で ①②③ を走らせると、スネアの打の 4 割に「1 回叩くと 2 つ鳴る音」（中に、後から鳴ったほかの打の漏れが入った音）が当たる曲があった。漏れの位置は、
曲のリズムに乗っているので、鳴らした音は元に近くなる。ところが、スネアだけを鳴らすときや、打点を直したときは、叩いていない所で鳴る。

守りの決まりは、本作業の試し（`drumeval/timbre.py` の `second_sound_penalty`）と同じ: キットの音の中に、2 つ目の音の立ち上がりがあり、その打が鳴っている間に
始まって、その打の自分の音（分けたパートの、その打の所）の 2 つ目の立ち上がりと位置が合わなければ、その打では使わない。数えるのも同じく、スネアとハイハットだけ。
`strict` なら、自分の音に 2 つ目があっても使わない。

もう 1 つの守り（2027-01-02 に足した）は、本作業が「短く鳴る打」と数えるもの（`drumeval/extract.py` の `short_ringing_hits`）: 余韻の途中で切れた音を、それより長く
鳴っていられる打には使わない。ほかの音に隠れて、全部を鳴らした音ではほとんど分からないので、鳴らした音の差だけで選ぶと増える。その種類だけを鳴らすと、余韻が途中で消える。
次の打で止める種類（キック・スネア・ハイハット・タム）だけで、シンバルは守らない（本作業の、キットの音の選び方と同じ扱い）。
"""
from __future__ import annotations

import numpy as np

from drumeval.extract import CHOKE_CLASSES, DOUBLE_SOUND_CLASSES, SAMPLE_LEAD_SEC, TAIL_CUT_DB, max_len_for, second_onset_sec, tail_level_db
from drumeval.timbre import SECOND_SOUND_NEAR_SEC, SECOND_SOUND_ROOM_SEC, own_segments

from .earrender import Item, base_class
from .spread import Spread, fit_spread

SHORT_MARGIN_SEC = 0.02  # `short_ringing_hits` と同じ
BAR = 0.02  # 守りに触れる音の罰（差と同じ単位 ＝ 元の大きさの和に対する割合）。1 打で動く差より十分に大きいので、ほかに音があれば、選ばれない


class Guarded(Spread):
    """守りの付いた `Spread`。`audio` は、分けたパートの音（種類 → 波形）。`load` した打の並びで、打ごとに「使わない音」を決める。"""

    def __init__(self, x, kit, sr, audio: dict[str, np.ndarray], strict: bool = False, short: bool = True, **kw):
        super().__init__(x, kit, sr, **kw)
        self.audio, self.strict, self.bar = audio, strict, {}
        pool = {c: [s for s, _ in sorted(((s, p) for s, p, _ in kit.all_samples(c)), key=lambda q: q[1])] for c in self.pools}
        self.second = {c: np.array([np.nan if (t := second_onset_sec(s, sr)) is None else t for s in pool[c]]) for c in pool if base_class(c) in DOUBLE_SOUND_CLASSES}
        # 余韻の途中で切れた音の長さ（打点から、秒）。切れていない音は無限大
        self.ends = {c: np.array([s.size / sr - SAMPLE_LEAD_SEC if tail_level_db(s, sr) >= TAIL_CUT_DB else np.inf for s in pool[c]])
                     for c in pool if short and base_class(c) in CHOKE_CLASSES}

    def load(self, items: list[Item]) -> None:
        super().load(items)
        self.bar = {}
        for c in self.pools:
            lst = [i for i in self.items.get(base_class(c), []) if i.cls == c]
            second, ends = self.second.get(c), self.ends.get(c)
            second = second if second is not None and np.isfinite(second).any() else None
            ends = ends if ends is not None and np.isfinite(ends).any() else None
            if not lst or (second is None and ends is None):
                continue
            times = np.array([i.time for i in lst])
            own = own_segments(self.audio[base_class(c)], self.sr, times, base_class(c)) if second is not None and not self.strict else [None] * len(lst)
            for k, it in enumerate(lst):
                room, bad = (times[k + 1] if k + 1 < times.size else self.x.size / self.sr) - it.time, np.zeros(self.pools[c].size, bool)
                if second is not None:
                    bad = second < room - SECOND_SOUND_ROOM_SEC  # NaN（2 つ目の音が無い）は、いつも False
                    if own[k] is not None and own[k].size and (t := second_onset_sec(own[k], self.sr)) is not None:
                        bad &= ~(np.abs(second - t) <= SECOND_SOUND_NEAR_SEC)
                if ends is not None:
                    bad = bad | (min(room, max_len_for(base_class(c))) > ends + SHORT_MARGIN_SEC)
                if bad.any():
                    self.bar[id(it)] = bad

    def barred(self, it: Item, level: float) -> bool:
        b = self.bar.get(id(it))
        return b is not None and bool(b[self.seat(Item(it.cls, it.time, level, info=it.info))[0]])

    def n_barred(self) -> int:
        """守りに触れる音が当たっている打の数。"""
        return sum(self.barred(i, i.level) for i in self.every())

    def try_options(self, it, options, penalty=None):
        if id(it) not in self.bar:
            return super().try_options(it, options, penalty)
        return super().try_options(it, options, lambda v: (penalty(v) if penalty else 0.0) + BAR * self.barred(it, v))

    def costs(self, it, options):
        v, b = super().costs(it, options), self.bar.get(id(it))
        if v is not None and b is not None:
            v[[k for k, (j, _) in enumerate(options) if b[int(j)]]] += BAR
        return v


def count_second(R: Spread, guard: Guarded) -> dict[str, list[int]]:
    """`R` の打と音の選び方で、「2 つ目の音」の守りに触れる打の数（種類 → [触れる数, 打の数]）。`guard` は、同じキット・同じ打を読み込んだ、守りの側（`short=False` で作ったもの）。"""
    out = {}
    for c, second in guard.second.items():
        lst = [i for i in R.items.get(base_class(c), []) if i.cls == c]
        g = [i for i in guard.items.get(base_class(c), []) if i.cls == c]
        n = sum(bool(guard.bar[id(b)][R.seat(a)[0]]) for a, b in zip(lst, g) if id(b) in guard.bar)
        out[c] = [n, len(lst)]
    return out


def fit_guarded(x, sr, kit, items: list[Item], parts: dict[str, np.ndarray], stay: float, rounds: int = 2, strict: bool = False, short: bool = True,
                chunk_sec: float = 0.0) -> Guarded:
    """守りを付けた `spread.fit_spread`。`parts` は、分けたパートの音（残差は、あっても使わない）。`rounds` が 0 なら、打の強さだけ（①）。"""
    audio = {c: v for c, v in parts.items() if c != "residual"}
    return fit_spread(x, sr, kit, items, rounds=rounds, stay=stay, make=lambda *q, **kw: Guarded(*q, audio, strict, short, **kw), chunk_sec=chunk_sec)
