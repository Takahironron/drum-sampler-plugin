"""くり返しを手がかりに、キットの音に残った「ほかの音」を抑える（実験 38）。

キットの音は、曲の中の 1 つの打から切り出すので、その打のときに一緒に鳴っていた音（分離で残ったベースや声、パート分けで入り込んだ、ほかの太鼓）が付いてくる。曲の中では
その場限りの音なのに、キットの音になると、その音を鳴らすたびに、同じ音程のベースが鳴る。

同じ太鼓の音は、曲の中で何十回も鳴り、付いてくる音は、毎回違う。そこで、音ごとに、よく似た打（`PEERS` 個）を集めて、時間と帯域ごとに中央値をとり、それより `MARGIN_DB` を
超えて大きい所だけを、中央値 ＋ `MARGIN_DB` まで下げる。足すことは、しない。くり返しを背景の音とみなして歌を取り出す REPET（Rafii・Pardo）と、同じ考え方を、打の単位で使う。

- 似た打が `FEWEST` 個より少ない音（1 回しか出てこない叩き方など）は、何も変えない。長く鳴る 1 打の余韻を、短い打たちの中央値に合わせて削らないため
- いつも一緒に鳴る音（毎回同じ音程のベース、いつもキックと重なるハイハット）は、くり返しに見えるので、消えない
- 打点も、強さも、どの打の音を使うかも変えない ＝ MIDI は変わらない
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import uniform_filter

from drumeval.extract import Kit, Segment

PEERS, FEWEST = 24, 8  # 比べる打の数、これより少なければ変えない
MARGIN_DB = 3.0  # 中央値より、ここまで大きいのは、打ごとのふつうの違いとみなす
DEEPEST_DB = 18.0  # いちばん下げる量
FAR_DB = 4.0  # 頭の音色の違い（帯域と時間ごとの差の中央値）が、これより大きい打は、似ていない
HEAD_SEC, HOP_SEC, WIN_SEC = 0.15, 0.006, 0.046
PER_OCTAVE, LOW_HZ, HIGH_HZ = 4, 40.0, 18000.0


class Maps:
    """1 つの種類の、切り出した音の全部の、時間と帯域ごとの大きさ（dB）。音の終わりより後は NaN。"""

    def __init__(self, sounds: list[np.ndarray], sr: int, max_sec: float = 2.0):
        self.hop, self.n_fft = max(int(round(HOP_SEC * sr)), 1), 2 ** int(round(np.log2(WIN_SEC * sr)))
        self.win = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(self.n_fft) / self.n_fft)
        self.frames = int(max_sec * sr) // self.hop + 1
        f = np.fft.rfftfreq(self.n_fft, 1.0 / sr)
        k = np.arange(int(np.floor(PER_OCTAVE * np.log2(min(HIGH_HZ, 0.45 * sr) / LOW_HZ))) + 1)
        self.centers = LOW_HZ * 2.0 ** (k / PER_OCTAVE)
        pos = np.interp(np.log2(np.maximum(f, 1.0)), np.log2(self.centers), k)  # 帯域の間は、まっすぐにつなぐ
        self.to_bins = np.maximum(0.0, 1.0 - np.abs(pos[:, None] - k[None, :]))  # [周波数, 帯域]
        self.db = np.stack([self.measure(s) for s in sounds])  # [音, 帯域, 時間]

    def spectrum(self, s: np.ndarray, frames: int) -> np.ndarray:
        pad = np.zeros((frames - 1) * self.hop + self.n_fft)
        n = min(s.size, pad.size - self.n_fft // 2)
        pad[self.n_fft // 2 : self.n_fft // 2 + n] = s[:n]
        at = np.arange(frames)[:, None] * self.hop + np.arange(self.n_fft)
        return rfft(pad[at] * self.win, axis=1)

    def measure(self, s: np.ndarray) -> np.ndarray:
        whole = min(max((s.size - self.n_fft // 2) // self.hop + 1, 1), self.frames)  # 窓が、音の終わりをまたがないコマまで
        out = np.full((self.centers.size, self.frames), np.nan, np.float32)
        power = np.abs(self.spectrum(s, whole)) ** 2
        out[:, :whole] = 10.0 * np.log10(power @ self.to_bins / np.maximum(self.to_bins.sum(axis=0), 1e-9) + 1e-12).T
        return out

    def peers(self, j: int) -> tuple[np.ndarray, np.ndarray]:
        """音 `j` に似た打（`j` は除く）と、大きさをそろえるために足す dB。"""
        head = max(int(round(HEAD_SEC / HOP_SEC)), 1)
        mine = self.db[j, :, :head]
        with np.errstate(invalid="ignore"):
            use = mine > np.nanmax(mine) - 45.0
        diff = mine[use][None, :] - self.db[:, :, :head][:, use]
        enough = np.isfinite(diff).mean(axis=1) > 0.5
        enough[j] = False
        who = np.flatnonzero(enough)
        if who.size == 0:
            return who, np.zeros(0)
        d = diff[who]
        offset = np.nanmedian(d, axis=1)
        far = np.nanmedian(np.abs(d - offset[:, None]), axis=1)
        order = np.argsort(far, kind="stable")[:PEERS]
        order = order[far[order] <= FAR_DB]
        return who[order], offset[order]

    def cut_db(self, j: int, margin_db: float = MARGIN_DB) -> np.ndarray | None:
        """音 `j` を、時間と帯域ごとに何 dB 下げるか（0 以下。[帯域, 時間]）。似た打が足りなければ None。"""
        who, offset = self.peers(j)
        if who.size < FEWEST:
            return None
        others = self.db[who] + offset[:, None, None]
        count = np.isfinite(others[:, 0, :]).sum(axis=0)
        last = int(np.max(np.flatnonzero(count >= FEWEST), initial=-1))  # ここから後ろは、比べる相手が足りない
        if last < 0:
            return None
        ranked = np.sort(np.where(np.isfinite(others), others, np.inf)[:, :, : last + 1], axis=0)  # 短い音の、終わりより後は、並べた最後に回る
        mid = np.broadcast_to(np.maximum(count[: last + 1] - 1, 0) // 2, ranked.shape[1:])[None]
        usual = np.take_along_axis(ranked, mid, axis=0)[0]  # 中央値（偶数個なら、真ん中の 2 つの小さい方）
        mine = self.db[j, :, : last + 1]
        g = np.where(np.isfinite(mine), np.clip(usual + margin_db - mine, -DEEPEST_DB, 0.0), np.nan)
        own = int(np.max(np.flatnonzero(np.isfinite(g[0])), initial=0))
        g = uniform_filter(g[:, : own + 1], size=(1, 3), mode="nearest")
        return np.pad(g, ((0, 0), (0, self.frames - own - 1)), mode="edge")  # 後ろは、最後の量のまま

    def clean(self, s: np.ndarray, g: np.ndarray) -> np.ndarray:
        frames = (s.size + self.n_fft // 2) // self.hop + 1
        g = np.pad(g, ((0, 0), (0, max(frames - g.shape[1], 0))), mode="edge")[:, :frames]
        Z = self.spectrum(np.concatenate([s, np.zeros(self.n_fft)]), frames) * 10.0 ** ((self.to_bins @ g).T / 20.0)
        y, norm = (np.zeros((frames - 1) * self.hop + self.n_fft) for _ in range(2))
        for k, v in enumerate(irfft(Z, n=self.n_fft, axis=1) * self.win):
            y[k * self.hop : k * self.hop + self.n_fft] += v
            norm[k * self.hop : k * self.hop + self.n_fft] += self.win**2
        return (y / np.maximum(norm, 1e-6))[self.n_fft // 2 : self.n_fft // 2 + s.size].astype(s.dtype)


def clean_kit(kit: Kit, segments: list[Segment], margin_db: float = MARGIN_DB) -> tuple[Kit, dict[str, dict[float, float | None]]]:
    """キットの音の全部を、同じ種類の、切り出した音の全部（`segments`）と比べて、きれいにする。音の選びも、`peaks_db` も、そのまま。

    返り値の 2 つ目は、{種類: {音の元の時刻: エネルギーが何 dB 減ったか}}。似た打が足りずに、変えなかった音は None。"""
    parts, note = {}, {}
    for c, layers in kit.parts.items():
        segs = [s for s in segments if s.cls == c]
        M = Maps([np.asarray(s.audio, np.float64) for s in segs], kit.sr)
        at, done, note[c] = {round(s.time, 6): i for i, s in enumerate(segs)}, {}, {}

        def one(t: float, s: np.ndarray) -> np.ndarray:
            k = round(t, 6)
            if k not in done:  # 段の表を広げたキットでは、同じ音が何度も出てくる
                g = M.cut_db(at[k], margin_db) if k in at else None
                done[k] = s if g is None else M.clean(np.asarray(s, np.float64), g).astype(np.asarray(s).dtype)
                power = [float(np.sum(np.square(v, dtype=np.float64))) + 1e-20 for v in (done[k], s)]
                note[c][k] = None if g is None else 10.0 * float(np.log10(power[0] / power[1]))
            return done[k]

        parts[c] = [replace(l, samples=[one(t, s) for t, s in zip(l.source_times, l.samples)]) for l in layers]
    return Kit(kit.sr, parts, kit.feat_norm, kit.level_range), note
