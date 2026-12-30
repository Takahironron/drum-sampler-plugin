"""キットを、奏法ごとに分ける試し: ハイハットを、鳴りの長さで「開・半・閉」の 3 つに分ける。

**評価の道具だけの試し**（`run_eval.py --kit-styles hihat`）。プラグインと `analyzer.analyze`（C++ と一致させてある経路）には無い。
入れるかどうかは、区分 A の聞き比べで決める。入れるなら、キットの形（`kit.json`）、鳴らし方（`render_midi` と `SampleEngine`）、MIDI のノート、
画面のパッドが変わる（Phase 2 の「細かい分類」。Phase 1 の作業順の持ち越し 13）。

なぜ: 製品のキットは、粗い 5 種類ごとに 1 組で、MIDI で鳴らすときは、強さだけで音を選ぶ（`render_midi`）。開いたハイハットの打に、閉じた
ハイハットの音が当たる（その逆も）。奏法ごとに音の組を分けて、その打の奏法の組から選べば、当たらない。

仕組み:

1. ハイハットの打ごとに、ハイハットのパートの音（NMFD で分けた音）の、`HAT_BAND_HZ` より上の帯域の高さを見る。打の後 100〜140 ms の高さが、
   頭の山（打点から 35 ms まで）から何 dB 下がっているか（`hihat_ring_db`。0 に近いほど、鳴り続けている）。
2. `HAT_OPEN_DB` 以内なら「開」、`HAT_HALF_DB` 以内なら「半」、ほかは「閉」（`hihat_styles`）。次のハイハットの打まで `HAT_MIN_GAP_SEC`
   未満の打は、測れないので「閉」。
3. 弱い打の守り: 頭の山が、その曲の大きい打（95% の打）より `HAT_WEAK_DB` 以上小さい打は「閉」。曲から分けたステムでは、パートの音に
   ほとんど残っていない打で、後ろの雑音や、ほかの音を拾って「開」と出る（守りが無いと、クラウドの分け直したステムで、閉じた打の 2 割が
   「開」か「半」になる。守りがあると、1 割より少ない）。
4. キットの音の候補を、奏法ごとに分けて、それぞれから、製品のキットと同じ選び方で音を選ぶ（`build_style_kit`。奏法ごとに 24 個まで）。
5. 鳴らすときは、打の奏法の組から、強さで音を選ぶ（`render_midi_styled`）。ほかは `render_midi` と同じ: 強さと音量の約束は、種類ごとの
   まま。次のハイハットの打は、奏法が違っても、前の音を止める（開いた音を、次の閉じた打が止める）。

正解は使わない（音だけで決める）ので、区分 A でも動く。「開・半・閉」は、音の鳴りの長さに付けた名前で、叩き方そのものではない
（生音のキットの「閉」の打にも、鳴りの長いものがある。足で踏んだ音は、たいてい「閉」に入る）。

クラウドでの比べ（v6。きれいな標本と、分け直したステム）は `docs/phase0/結果/2026-12-27_奏法の分類_キットを奏法ごとに分ける.md`。

**一緒に鳴る打ごとに分ける試し**（`run_eval.py --kit-together`。`together_groups`。同じく、評価の道具だけ）: 奏法ではなく、「同じ位置で、
ほかのどの種類が鳴っているか」で、全部の種類の音の組を分ける。なぜ: パート分け（NMFD）は、混ざった音を、マスクで分け合うので、スネアと同時の
ハイハットのパートの音は、ひとりで鳴るハイハットの音と違う（一部が、スネアのパートに入っている）。強さだけで音を選ぶと、ひとりの打に、
同時の打の音が当たり（その逆も）、足した音が、元と合わない。組を分けると、同時の打の音どうしが、足すと元に戻る組み合わせで鳴る。
音の選び方・鳴らし方は、奏法のとき（上の 4〜5）と同じだが、候補は、製品のキットと同じ打に限る（分離の確からしさの低い打 ＝ 取り出した音の
大半が、同時に鳴ったほかの太鼓の打、を、組の中でも使わない。`build_style_kit` の `confident_in_class`）。打（時刻・種類・強さ）も、書き出す
MIDI のノートも、変わらない ＝ 組は、鳴らすときに、打点から決まる。クラウドでの比べは `docs/phase0/結果/2026-12-31_一緒に鳴る打ごとのキットの音_クラウドの標本での測定.md`。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .extract import (
    CHOKE_CLASSES, CHOKE_FADE_SEC, DOUBLE_SOUND_CLASSES, MAX_BOOST_DB, MIN_CONFIDENCE, SAMPLE_LEAD_SEC, TAIL_CUT_DB, Kit, Segment,
    build_kit_by_level, confident_segments, level_for_velocity, level_range_for, max_len_for, second_onset_sec, tail_level_db,
)
from .labels import Hit, to_coarse

STYLE_CLASSES = ("hihat",)  # 奏法で分けられる種類（`--kit-styles` に書けるもの）
HAT_STYLES = ("open", "half", "closed")  # ハイハットの奏法の名前（鳴りの長い順）
HAT_STYLE_NAMES = {"open": "開", "half": "半", "closed": "閉"}

HAT_BAND_HZ = 6000.0  # 鳴りの長さは、これより上の帯域で見る（スネアやキックの漏れが少ない）
HAT_WINDOW_SEC = 1024 / 44100  # 高さを測る窓の長さの目安（44.1 kHz と 48 kHz で 1024 サンプル。2 のべき乗に丸める）
HAT_PRE_SEC = 0.06  # 窓を並べ始める位置（打点の前）
HAT_PEAK_SEC = 0.035  # 頭の山: 窓の中心が、打点からこの秒までの窓の最大
HAT_LATE_SEC = (0.10, 0.14)  # 鳴りを見る所: 窓の中心が、打点からこの範囲の窓の平均
HAT_MIN_GAP_SEC = 0.15  # 次のハイハットの打まで、これより短い打は、測らない（「閉」）
HAT_OPEN_DB = -6.0  # 鳴りを見る所の高さが、頭の山からこれ以内なら「開」
HAT_HALF_DB = -15.0  # これ以内なら「半」
HAT_WEAK_DB = -12.0  # 頭の山が、その曲の大きい打（95% の打）から、これより小さい打は「閉」（弱い打の守り）
HAT_STRONG_PERCENTILE = 95.0

TOGETHER_SEC = 0.03  # 打点の差がこれ以内の、ほかの種類の打を、「一緒に鳴る打」とする（`metrics.hits_at_same_position` と同じ幅）
TOGETHER_ALONE = "alone"  # 一緒に鳴る打の無い打の組の名前
# 一緒に鳴る種類がいくつもあるときに、組の名前にする種類の順（左が先）。音の大きい種類、同じ帯域で重なる種類を、先に見る
TOGETHER_ORDER = {
    "kick": ("snare", "cymbal", "hihat"),
    "snare": ("kick", "cymbal", "hihat"),
    "hihat": ("snare", "kick", "cymbal"),
    "tom": ("kick", "snare", "cymbal", "hihat"),
    "cymbal": ("snare", "kick", "hihat"),
}
TOGETHER_NAMES = {"alone": "ひとり", "kick": "キックと", "snare": "スネアと", "hihat": "ハイハットと", "tom": "タムと", "cymbal": "シンバルと"}


def together_groups(hits: list[Hit], within_sec: float = TOGETHER_SEC) -> list[str]:
    """打ごとの、一緒に鳴る打の組の名前（`hits` と同じ順）: 打点の差が `within_sec` 以内にある、ほかの種類の 1 つ（`TOGETHER_ORDER` の順で、
    先に見つかったもの）。無ければ "alone"。打点と種類だけで決まる（音も、正解も使わない）。

    キックとスネアから見た、同じ位置のタムは、組にしない（v6 は、キックの位置に、余分なタムを出すことがある ＝ 採譜の誤りで、組が割れる）。
    """
    times = {c: np.sort(np.array([h.time for h in hits if to_coarse(h.cls) == c], dtype=np.float64)) for c in TOGETHER_ORDER}
    out = []
    for h in hits:
        name = TOGETHER_ALONE
        for other in TOGETHER_ORDER.get(to_coarse(h.cls), ()):
            t = times[other]
            i = int(np.searchsorted(t, h.time - within_sec - 1e-9))
            if i < t.size and t[i] <= h.time + within_sec + 1e-9:
                name = other
                break
        out.append(name)
    return out


def hihat_ring_db(part: np.ndarray, sr: int, times: list[float] | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """ハイハットの打ごとの (鳴りの長さ, 頭の山の高さ)。どちらも dB で、`times` と同じ順。

    鳴りの長さ: パートの音の、`HAT_BAND_HZ` より上のパワーが、打の後 `HAT_LATE_SEC` で、頭の山（打点から `HAT_PEAK_SEC` まで）から何 dB
    下がっているか（0 に近いほど、鳴り続けている。閉じた音は −20 より下、開いた音は −2〜−9 が多い）。次の打まで `HAT_MIN_GAP_SEC` 未満の
    打は、NaN（次の打の音が入るので、測れない）。帯域が無い（サンプリング周波数が低い）ときは、どちらも全部 NaN。
    """
    times = np.asarray(times, dtype=np.float64)
    ring = np.full(times.size, np.nan)
    peak = np.full(times.size, np.nan)
    part = np.asarray(part, dtype=np.float64)
    n_fft = int(2 ** round(np.log2(sr * HAT_WINDOW_SEC)))
    hop = n_fft // 4
    band = np.fft.rfftfreq(n_fft, 1.0 / sr) >= HAT_BAND_HZ
    if times.size == 0 or not band.any():
        return ring, peak
    n = int((HAT_PRE_SEC + HAT_LATE_SEC[1]) * sr) + n_fft
    frames = 1 + n // hop
    centre = -HAT_PRE_SEC + (np.arange(frames) * hop + n_fft / 2) / sr  # 窓の中心の時刻（打点から）
    head = (centre >= 0.0) & (centre <= HAT_PEAK_SEC)
    late = (centre >= HAT_LATE_SEC[0]) & (centre <= HAT_LATE_SEC[1])
    win = np.hanning(n_fft)
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    for i, t in enumerate(times):
        a = int(round((t - HAT_PRE_SEC) * sr))
        seg = np.zeros(n + n_fft)
        lo, hi = max(a, 0), min(a + seg.size, part.size)
        if hi > lo:
            seg[lo - a : hi - a] = part[lo:hi]
        power = (np.abs(np.fft.rfft(seg[idx] * win, axis=1)) ** 2)[:, band].sum(axis=1)
        peak[i] = 10.0 * np.log10(power[head].max() + 1e-12)
        ring[i] = 10.0 * np.log10(power[late].mean() + 1e-12) - peak[i]
    order = np.argsort(times, kind="stable")
    gap = np.full(times.size, np.inf)
    gap[order[:-1]] = np.diff(times[order])
    ring[gap < HAT_MIN_GAP_SEC] = np.nan
    return ring, peak


def hihat_styles(part: np.ndarray, sr: int, times: list[float] | np.ndarray, open_db: float = HAT_OPEN_DB, half_db: float = HAT_HALF_DB,
                 weak_db: float | None = HAT_WEAK_DB) -> list[str]:
    """ハイハットの打ごとの奏法（"open"・"half"・"closed"。`times` と同じ順）。決め方は、このモジュールの頭の 1〜3。

    `weak_db` を None にすると、弱い打の守りを付けない。
    """
    ring, peak = hihat_ring_db(part, sr, times)
    if ring.size == 0:
        return []
    if weak_db is None or not np.any(np.isfinite(peak)):
        strong = np.ones(ring.size, dtype=bool)
    else:
        strong = peak - np.percentile(peak, HAT_STRONG_PERCENTILE) >= weak_db
    out = []
    for r, s in zip(ring, strong):
        if not s or not np.isfinite(r) or r <= half_db:
            out.append("closed")
        else:
            out.append("open" if r > open_db else "half")
    return out


@dataclass
class StyleKit:
    """奏法ごとに音の組を持つキット。`base` は、分けないキット（製品のキット。強さと音量の約束 `level_range` も、ここ）。

    `pools[(種類, 奏法)]` は、その奏法の音の組（[(音, ピーク dB)]。ピークの小さい順）。組の無い奏法の打は、`base` の音で鳴る。
    """

    base: Kit
    pools: dict[tuple[str, str], list[tuple[np.ndarray, float]]] = field(default_factory=dict)

    def pool(self, cls: str, style: str | None) -> list[tuple[np.ndarray, float]]:
        own = self.pools.get((cls, style)) if style is not None else None
        if own:
            return own
        return sorted(((smp, peak) for smp, peak, _ in self.base.all_samples(cls)), key=lambda t: t[1])

    def n_samples(self, cls: str) -> dict[str, int]:
        """その種類の、奏法ごとの音の数（分けていなければ、空）。"""
        return {style: len(pool) for (c, style), pool in self.pools.items() if c == cls}


def build_style_kit(segments: list[Segment], sr: int, base: Kit, styles: dict[tuple[str, float], str],
                    n_per_class: int | dict[str, int] = 24, confident_in_class: bool = False) -> StyleKit:
    """キットの音の候補（`segments`）を、奏法ごとに分けて、それぞれから `build_kit_by_level`（製品のキットの選び方）で音を選ぶ。

    `styles` は、(粗い種類, 打の時刻) → 奏法。候補の時刻（`Segment.time`）は、打の時刻そのもの。奏法が 1 つしか無い種類は、分けない
    （`base` の音で鳴る ＝ 分けないときと同じ音）。奏法ごとの音の数は、`n_per_class` まで（分けた種類の音は、合わせると増える）。

    `confident_in_class`: 分離の確からしさの低い打を候補から外す下限（`extract.confident_segments`。0.8 と、中央値の小さい方）を、
    組ごとではなく、その種類の全体で決める ＝ 候補は、製品のキットと同じ打。**一緒に鳴る打で分けるときは、これを付ける**: スネアと同時の
    ハイハットの組は、どの打も確からしさが低いので、組ごとの中央値で決めると、ほとんどスネアの音のハイハットが、キットに入る
    （2026-11-16 に、キットから外すと決めた音）。候補の残らない組の打は、`base` の音で鳴る。
    """
    kit = StyleKit(base)
    for cls in sorted({c for c, _ in styles}):
        names = sorted({s for (c, _), s in styles.items() if c == cls})
        if len(names) < 2:
            continue
        cands = [s for s in segments if s.cls == cls]
        if confident_in_class:
            cands = confident_segments(cands)
        for name in names:
            own = [s for s in cands if styles.get((cls, s.time)) == name]
            sub = build_kit_by_level(own, sr, n_per_class=n_per_class, classes=(cls,), min_confidence=0.0 if confident_in_class else MIN_CONFIDENCE)
            pool = sorted(((smp, peak) for smp, peak, _ in sub.all_samples(cls)), key=lambda t: t[1])
            if pool:
                kit.pools[(cls, name)] = pool
    return kit


def picked_samples(hits: list[Hit], styles: list[str | None], kit: StyleKit) -> list[tuple[np.ndarray, float, float] | None]:
    """打ごとの (選んだ音, その音のピーク dB, 目標のピーク dB)。音の無い種類の打は None。選び方は `render_midi` と同じ
    （強さ → 目標のピーク → ピークの最も近い音。同じ近さなら、ピークの小さい方）。選ぶ先は、打の奏法の組。"""
    if len(styles) != len(hits):
        raise ValueError("打の数と、奏法の数が違う")
    pools: dict[tuple[str, str | None], tuple[list[tuple[np.ndarray, float]], np.ndarray]] = {}
    out: list[tuple[np.ndarray, float, float] | None] = []
    for h, style in zip(hits, styles):
        cls = to_coarse(h.cls)
        key = (cls, style if (cls, style) in kit.pools else None)
        if key not in pools:
            pool = kit.pool(cls, key[1])
            pools[key] = (pool, np.array([p for _, p in pool]))
        pool, peaks = pools[key]
        if not pool:
            out.append(None)
            continue
        rng_db = kit.base.level_range.get(cls) or level_range_for(np.array([p for _, p in kit.pool(cls, None)]))
        target = level_for_velocity(h.velocity, rng_db)
        j = int(np.argsort(np.abs(peaks - target), kind="stable")[0])
        out.append((pool[j][0], pool[j][1], target))
    return out


def render_midi_styled(hits: list[Hit], styles: list[str | None], kit: StyleKit, duration: float | None = None,
                       max_boost_db: float = MAX_BOOST_DB) -> np.ndarray:
    """`render_midi` と同じ鳴らし方で、音だけを、打の奏法（`styles`。`hits` と同じ順。None は、分けない）の組から選ぶ。

    どの打も分けなければ（`styles` が全部 None か、`kit.pools` が空）、`render_midi(hits, kit.base, duration)` と、サンプル単位で同じ
    （テストで確かめる）。次の同じ種類の打は、奏法が違っても、前の音を止める。
    """
    sr = kit.base.sr
    last = max((h.time for h in hits), default=0.0)
    if duration is None:
        duration = last + 1.5
    n = int(duration * sr)
    out = np.zeros(n)
    order = sorted(range(len(hits)), key=lambda i: hits[i].time)
    pos = {i: int(round(hits[i].time * sr)) for i in order}
    next_same: dict[int, int] = {}
    last_of_cls: dict[str, int] = {}
    for i in order:
        c = to_coarse(hits[i].cls)
        if c in last_of_cls:
            next_same[last_of_cls[c]] = pos[i]
        last_of_cls[c] = i
    fade = max(int(CHOKE_FADE_SEC * sr), 1)
    ramp = 1.0 - np.arange(fade) / fade
    lead = int(round(SAMPLE_LEAD_SEC * sr))
    picks = picked_samples(hits, styles, kit)
    for i in order:
        if picks[i] is None:
            continue
        s, peak_db, target = picks[i]
        seg = s * 10 ** (min(target - peak_db, max_boost_db) / 20)
        if to_coarse(hits[i].cls) in CHOKE_CLASSES and i in next_same:
            stop = next_same[i] - pos[i] + lead
            if stop < seg.size:
                k = min(fade, seg.size - stop)
                seg[stop : stop + k] *= ramp[:k]
                seg = seg[: stop + k]
        start = pos[i] - lead
        skip = max(-start, 0)
        start = max(start, 0)
        length = min(seg.size - skip, n - start)
        if length > 0:
            out[start : start + length] += seg[skip : skip + length]
    return out


def _short_and_double_flags(hits: list[Hit], styles: list[str | None], kit: StyleKit, duration: float, margin_sec: float,
                            double_classes: tuple[str, ...]) -> tuple[dict[str, list[int]], dict[int, tuple[bool, bool]]]:
    """種類 → その種類の打の番号（時刻の順）と、打の番号 → (短く鳴るか, 2 つ鳴るか)。音の当たらない打は、2 つ目の表に無い。"""
    sr = kit.base.sr
    picks = picked_samples(hits, styles, kit)
    own_of: dict[str, list[int]] = {}
    flags: dict[int, tuple[bool, bool]] = {}
    seen: dict[int, tuple[bool, float, float | None]] = {}  # 音ごとの (切れているか, 長さ, 2 つ目の立ち上がりの位置)
    for cls in kit.base.parts:
        own = sorted((i for i, h in enumerate(hits) if to_coarse(h.cls) == cls), key=lambda i: hits[i].time)
        if not own or not kit.pool(cls, None):
            continue
        own_of[cls] = own
        for k, i in enumerate(own):
            if picks[i] is None:
                continue
            smp = picks[i][0]
            if id(smp) not in seen:
                seen[id(smp)] = (tail_level_db(smp, sr) >= TAIL_CUT_DB, smp.size / sr - SAMPLE_LEAD_SEC,
                                 second_onset_sec(smp, sr) if cls in double_classes else None)
            cut, length, second = seen[id(smp)]
            room = (hits[own[k + 1]].time if k + 1 < len(own) else duration) - hits[i].time
            flags[i] = (bool(cut and min(room, max_len_for(cls)) > length + margin_sec),
                        bool(second is not None and (cls not in CHOKE_CLASSES or room > second + margin_sec)))
    return own_of, flags


def styled_short_and_double(hits: list[Hit], styles: list[str | None], kit: StyleKit, duration: float, margin_sec: float = 0.02,
                            double_classes: tuple[str, ...] = DOUBLE_SOUND_CLASSES,
                            ) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
    """奏法で分けたキットでの、「短く鳴る打」と「2 つ鳴る打」。どちらも、種類 → (その打の数, その種類の打の数)。

    数え方は `extract.short_ringing_hits` と `extract.double_sounding_hits` と同じで、当たる音だけが、打の奏法の組から選ばれる。
    分けなければ、その 2 つと同じ数（テストで確かめる）。次の打までの間隔は、奏法によらず、同じ種類の次の打まで。
    """
    own_of, flags = _short_and_double_flags(hits, styles, kit, duration, margin_sec, double_classes)
    short: dict[str, tuple[int, int]] = {}
    double: dict[str, tuple[int, int]] = {}
    for cls, own in own_of.items():
        short[cls] = (sum(1 for i in own if i in flags and flags[i][0]), len(own))
        if cls in double_classes:
            double[cls] = (sum(1 for i in own if i in flags and flags[i][1]), len(own))
    return short, double


def short_and_double_by_style(hits: list[Hit], styles: list[str | None], kit: StyleKit, duration: float, cls: str, margin_sec: float = 0.02,
                              double_classes: tuple[str, ...] = DOUBLE_SOUND_CLASSES) -> dict[str, tuple[int, int, int]]:
    """種類 `cls` の打を、打の奏法ごとに数える: 奏法 → (打の数, 短く鳴る打, 2 つ鳴る打)。正解が要らない（区分 A でも出る）。

    数え方は `styled_short_and_double` と同じ（その種類のどの打にも奏法が付いていれば、奏法ごとの数を足すと、その数になる）。
    奏法の付いていない打は、数えない。キットに、その種類の音が無ければ、空。
    「開」と出た打に、2 つ鳴る打が多い曲は、「開」の組が、長く鳴る打ではなく、音の中に別の音が入っている打を集めている疑い
    （分け直したステムで見た形。`docs/phase0/結果/2026-12-27_奏法の分類_キットを奏法ごとに分ける.md` の 5.4）。
    """
    own_of, flags = _short_and_double_flags(hits, styles, kit, duration, margin_sec, double_classes)
    out: dict[str, tuple[int, int, int]] = {}
    for i in own_of.get(cls, []):
        name = styles[i]
        if name is None:
            continue
        n, n_short, n_double = out.get(name, (0, 0, 0))
        is_short, is_double = flags.get(i, (False, False))
        out[name] = (n + 1, n_short + int(is_short), n_double + int(is_double))
    return out
