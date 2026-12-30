"""採点の指標。

- 採譜の F 値: `mir_eval.onset` を種類ごとに使う。時刻の許容誤差は ±50 ms（既定）。
- 多重解像度 STFT 距離: 複数の窓長の STFT について、スペクトル収束と対数振幅の L1 の和を平均する
  （Yamamoto ら 2020 の Parallel WaveGAN、auraloss の MultiResolutionSTFTLoss と同じ形）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from scipy.signal import stft

from .labels import COARSE_CLASSES, M0_CLASSES, Hit, to_coarse

ONSET_TOLERANCE_SEC = 0.05


@dataclass(frozen=True)
class ClassScore:
    precision: float
    recall: float
    f_measure: float
    n_ref: int
    n_est: int


def _times_by_class(hits: Iterable[Hit], classes: Sequence[str]) -> dict[str, np.ndarray]:
    buckets: dict[str, list[float]] = {c: [] for c in classes}
    for h in hits:
        c = to_coarse(h.cls)
        if c in buckets:
            buckets[c].append(h.time)
    return {c: np.asarray(sorted(v), dtype=float) for c, v in buckets.items()}


def transcription_scores(
    reference: Iterable[Hit],
    estimated: Iterable[Hit],
    classes: Sequence[str] = COARSE_CLASSES,
    tolerance: float = ONSET_TOLERANCE_SEC,
) -> dict[str, ClassScore]:
    """種類ごとの P / R / F。正解も推定も無い種類は P=R=F=1、片方だけ無い種類は 0。"""
    import mir_eval

    ref = _times_by_class(reference, classes)
    est = _times_by_class(estimated, classes)
    out: dict[str, ClassScore] = {}
    for c in classes:
        n_ref, n_est = int(ref[c].size), int(est[c].size)
        if n_ref == 0 and n_est == 0:
            p = r = f = 1.0
        elif n_ref == 0 or n_est == 0:
            p = r = f = 0.0
        else:
            f, p, r = mir_eval.onset.f_measure(ref[c], est[c], window=tolerance)
        out[c] = ClassScore(float(p), float(r), float(f), n_ref, n_est)
    return out


# 打の強さの正しさ（本当のパート別の録音がある標本で）
LEVEL_MATCH_SEC = 0.030  # 強さを比べる打の対応の幅。採点の幅（50 ms）より狭くして、同じ打どうしを比べる
LEVEL_LEAD_SEC = 0.003  # 本当の大きさを測る区間は、正解の時刻の、この分だけ手前から（立ち上がりを逃さない）
LEVEL_MIN_HITS = 5  # 対応の付いた打が、これより少ない種類は、出さない（引く中央値が、決まらない）
LEVEL_SILENT_DB = -80.0  # 本当のパートの録音に、音の無い正解の打（区間の最大値が、これより小さい）は、比べない
LEVEL_OFF_DB = (3.0, 6.0)  # 「外れた打」「大きく外れた打」と数える誤差（dB）。強さ 1〜127 は、30 dB の幅なら、3 dB が 13 段


def hit_level_errors(
    reference: Iterable[Hit],
    reference_parts: dict[str, np.ndarray],
    estimated: Sequence[Hit],
    estimated_levels_db: Sequence[float | None],
    sr: int,
    tolerance: float = LEVEL_MATCH_SEC,
    min_hits: int = LEVEL_MIN_HITS,
    max_len_sec: float | dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """打の大きさの誤差（dB）を、種類ごとに返す: 推定の大きさ − 本当の大きさ（その種類の中央値を引いた値）。

    プラグインは、打の大きさ（パート分けした音の、その打の区間の最大値）を、MIDI の強さにする。その大きさが、本当のパート別の録音
    （StemGMD の単独録音など）での、同じ打の大きさと、どれだけ違うかを見る。MIDI だけで鳴らした音の距離では、強さの正しさは測れない
    （`docs/phase0/結果/2026-12-25_打の強さの正しさ.md` の 8）。

    - `reference`: 正解の打。`reference_parts`: 種類 → 本当のパートの録音（モノラル、`sr`。打点と同じ時間軸）。録音の無い種類は、出さない。
    - `estimated`、`estimated_levels_db`: MIDI にする打と、その大きさ（dB。同じ順。None の打は、比べない）。
    - 対応: 同じ種類（5 種類）で、`tolerance` 秒以内の打を、1 対 1 で。比べるのは、対応の付いた打だけ（余分な打、取りこぼした打は、入らない）。
    - 本当の大きさ: 正解の打（`LEVEL_LEAD_SEC` 手前）から、次の同じ種類の正解の打までの、録音の最大値（種類ごとの区間の上限
      ＝ `extract.max_len_for` まで）。録音に音の無い打（`LEVEL_SILENT_DB` より小さい）は、比べない。
    - 誤差から、その種類の中央値を引く（パート分けした音の全体の音量や、キットの幅の違いは、強さに関係しない）。
      対応の付いた打が `min_hits` に満たない種類は、返さない（中央値が決まらない）。
    返す配列は、対応の付いた打の、正解の時刻の順。
    """
    import mir_eval

    from .extract import max_len_for  # extract は metrics を読まない（循環しない）

    reference = list(reference)
    out: dict[str, np.ndarray] = {}
    for c in COARSE_CLASSES:
        part = reference_parts.get(c)
        if part is None:
            continue
        ref_t = np.asarray(sorted(h.time for h in reference if to_coarse(h.cls) == c), dtype=float)
        idx = sorted((i for i, h in enumerate(estimated) if to_coarse(h.cls) == c), key=lambda i: estimated[i].time)
        if ref_t.size == 0 or not idx:
            continue
        est_t = np.asarray([estimated[i].time for i in idx], dtype=float)
        limit = int(max_len_for(c, max_len_sec) * sr)
        diffs: list[float] = []
        for i, j in sorted(mir_eval.util.match_events(ref_t, est_t, tolerance)):
            level = estimated_levels_db[idx[j]]
            if level is None:
                continue
            a = max(0, int(round((ref_t[i] - LEVEL_LEAD_SEC) * sr)))
            b = int(round((ref_t[i + 1] - LEVEL_LEAD_SEC) * sr)) if i + 1 < ref_t.size else part.size
            seg = part[a: min(b, a + limit, part.size)]
            true = 20.0 * np.log10(float(np.max(np.abs(seg))) + 1e-9) if seg.size else -np.inf
            if true < LEVEL_SILENT_DB:
                continue
            diffs.append(float(level) - true)
        if len(diffs) >= min_hits:
            d = np.asarray(diffs, dtype=float)
            out[c] = d - float(np.median(d))
    return out


# 打の時刻の正しさ（正解の打がある標本で）
TIME_OFF_SEC = (0.005, 0.010)  # 「外れた打」「大きく外れた打」と数える、時刻の差（秒）
TIME_SHIFT_SEC = 0.003  # 種類ごとの一定のずれ（曲ごとの、差の中央値）が、これを超える曲を、「ずれた曲」と数える


def hit_time_errors(reference: Iterable[Hit], estimated: Iterable[Hit], tolerance: float = LEVEL_MATCH_SEC,
                    min_hits: int = LEVEL_MIN_HITS) -> dict[str, np.ndarray]:
    """打の時刻の誤差（秒）を、種類ごとに返す: 推定の時刻 − 正解の時刻（正なら、遅い）。

    MIDI にする打の時刻が、正解の時刻と、どれだけ違うかを見る。プラグインの中の再生（解析した曲の打を、その曲から切り出した
    キットで鳴らす）では、その種類の打が、まとめて同じだけ早くても、音の位置は合う（切り出した音の頭も、同じだけ早い）。
    書き出した MIDI を、ほかの音源で鳴らすときと、キットを、ほかの MIDI（鍵盤、打ち込み、展開の生成）で鳴らすときには、
    種類ごとの一定のずれが、そのまま、種類の間のずれになる。MIDI だけで鳴らした音の距離では、見えない
    （`docs/phase0/結果/2026-12-27_打点の時刻の精度.md`）。

    - 対応: 同じ種類（5 種類）で、`tolerance` 秒以内の打を、1 対 1 で（`hit_level_errors` と同じ）。比べるのは、対応の付いた打だけ
      （余分な打、取りこぼした打は、入らない）。
    - 中央値は、引かない（種類ごとの一定のずれも、見たいもの）。曲と種類ごとの、差の中央値が、その種類の一定のずれ。
    - 対応の付いた打が `min_hits` に満たない種類は、返さない。
    正解の時刻が、音と合っている標本でだけ、読める（手で付けた正解や、疑似正解では、正解の側の誤差が入る）。
    返す配列は、対応の付いた打の、正解の時刻の順。
    """
    import mir_eval

    reference, estimated = list(reference), list(estimated)
    out: dict[str, np.ndarray] = {}
    for c in COARSE_CLASSES:
        ref_t = np.asarray(sorted(h.time for h in reference if to_coarse(h.cls) == c), dtype=float)
        est_t = np.asarray(sorted(h.time for h in estimated if to_coarse(h.cls) == c), dtype=float)
        if ref_t.size == 0 or est_t.size == 0:
            continue
        pairs = sorted(mir_eval.util.match_events(ref_t, est_t, tolerance))
        if len(pairs) >= min_hits:
            out[c] = np.asarray([est_t[j] - ref_t[i] for i, j in pairs], dtype=float)
    return out


# 同じ位置の打（打点だけで数える。正解が要らない）
SAME_POSITION_SEC = 0.030  # 「同じ位置」と数える幅
SAME_POSITION_MIN_HITS = 5  # 曲ごとの割合を読むのに要る打の数（これより少ない曲は、「多い曲」に数えない）
SAME_POSITION_SHARE = 0.8  # 「多い曲」と数える割合（本物の演奏では、タムの 8 割以上がキックと同じ位置の演奏は、1% に満たない）


def hits_at_same_position(hits: Iterable[Hit], cls: str = "tom", other: str = "kick", tolerance: float = SAME_POSITION_SEC) -> tuple[int, int]:
    """`cls` の打のうち、`other` の打と同じ位置（`tolerance` 秒以内）にある打の数と、`cls` の打の数（種類は、粗い 5 種類にまとめて数える）。

    採譜が、1 つの音を、2 つの種類の打として出している疑いを、打点だけで数える（正解が要らない ＝ 区分 A でも出る）。既定は「キックと
    同じ位置のタム」: 本物の演奏では、少ない（E-GMD の正解で、タムが 5 打以上の 582 の演奏のうち、割合の中央は 0、9 割の演奏で 0.36
    以下、0.8 以上は 0.7%。2026-12-25）。採譜が、キックの位置にタムを出す（か、タムの位置にキックを出す）と、パート分けは、1 つの音を、
    キックとタムに分けるので、書き出した MIDI では、キックの位置にタムのノートがあり、どちらの強さも、小さく出る
    （`docs/phase0/結果/2026-12-25_打の強さの正しさ.md` の 5 と 16）。割合の高い曲は、その疑いがある（本当に、タムとキックを一緒に
    叩く曲も、ある。数だけでは、決まらない）。
    """
    hits = list(hits)  # 2 回なめるので、1 回しか読めない入力（ジェネレーター）でも、同じ答えにする
    a = np.array(sorted(h.time for h in hits if to_coarse(h.cls) == cls), dtype=np.float64)
    b = np.array(sorted(h.time for h in hits if to_coarse(h.cls) == other), dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return 0, int(a.size)
    i = np.searchsorted(b, a)
    before, after = b[np.clip(i - 1, 0, b.size - 1)], b[np.clip(i, 0, b.size - 1)]
    return int(np.sum(np.minimum(np.abs(a - before), np.abs(a - after)) <= tolerance)), int(a.size)


def _near(times: np.ndarray, others: Iterable[float], tolerance: float) -> np.ndarray:
    """`times` のそれぞれに、`others` のどれかが、`tolerance` 秒以内にあるか。"""
    b = np.array(sorted(others), dtype=np.float64)
    if b.size == 0:
        return np.zeros(times.size, dtype=bool)
    i = np.searchsorted(b, times)
    before, after = b[np.clip(i - 1, 0, b.size - 1)], b[np.clip(i, 0, b.size - 1)]
    return np.minimum(np.abs(times - before), np.abs(times - after)) <= tolerance


OPEN_HIHAT_CLASS = "hihat_open"  # 正解の細かい種類の名前（`labels.FINE_TO_COARSE`）
OPEN_HIHAT_RUN_SEC = 1.0  # 「続けて叩かれるオープンのハイハット」: 1 つ前のハイハットの打もオープンで、この秒数以内


def open_hihat_outcomes(reference: Iterable[Hit], estimated: Iterable[Hit], tolerance: float = ONSET_TOLERANCE_SEC,
                        after_open_sec: float | None = None) -> dict[str, int]:
    """正解のオープンのハイハットの位置（`tolerance` 秒以内）に、採譜が出したものの数。

    戻り値: `{"hits": 数えた正解のオープンのハイハット, "hihat": ハイハットだけ, "both": ハイハットとシンバルの両方,
    "cymbal": シンバルだけ, "none": どちらも無い}`（hits は、あとの 4 つの和）。

    v6 は、生音のキットのオープンのハイハットに、シンバルを出すことがある（2026-12-25 に見つけた。StemGMD の 20 曲の 96 打で、
    ハイハットだけ 58、両方 22、シンバルだけ 6、どちらも無い 10。E-GMD の音では、55 打のうち 55 が、ハイハットだけ）。書き出した MIDI
    では、オープンのハイハットの位置に、シンバルのノートがある（か、何も無い）。切り出したキットのまま鳴らす分には、パート分けが、
    その音を、打のあるパートに入れるので、鳴る ＝ 距離には、出にくい（`docs/phase0/結果/2026-12-25_パート分けの調べ_打の音の行き先と
    直せる範囲.md` の 10.4 節）。採譜モデルどうしを比べる数。

    - 正解に、細かい種類（`hihat_open`）がある標本にだけ、数が出る。疑似正解（区分 A）には、細かい種類が無い ＝ hits が 0。
    - 正解に、シンバルが同じ位置にある打は、数えない（その位置のシンバルは、正しい）。
    - 推定の打は、粗い 5 種類にまとめて見る（クローズとオープンを分けない）。
    - `after_open_sec` を渡すと、**続けて叩かれるオープンのハイハット**だけを数える: 正解の、1 つ前のハイハットの打（クローズとペダルも
      含めて、1 つ前）も、オープンで、その秒数以内のもの ＝ 間に、クローズもペダルも無いので、前のオープンの音が鳴っている上に、重なる
      （オープンで刻む所）。評価の道具は `OPEN_HIHAT_RUN_SEC` を渡す。2026-12-25: v6 は、E-GMD の録音（test の、オープンで刻む 4 つの演奏
      × 3 キット）では、174 打のうち 163 が、ハイハットだけ。v7 の条件で試しに学習した小さいモデルは、9 つとも、6〜31 ＝ **採譜モデルを
      変えたら、ここが崩れていないかを見る**（ふつうの標本には、この打が、ほとんど無い。標本の取り方は `analysis/README.md`）。
    """
    reference, estimated = list(reference), list(estimated)  # 何回かなめるので、1 回しか読めない入力でも、同じ答えにする
    out = {"hits": 0, "hihat": 0, "both": 0, "cymbal": 0, "none": 0}
    hats = sorted((h.time, h.cls) for h in reference if to_coarse(h.cls) == "hihat")
    open_t = np.array([t for i, (t, cls) in enumerate(hats) if cls == OPEN_HIHAT_CLASS and (
        after_open_sec is None or (i > 0 and hats[i - 1][1] == OPEN_HIHAT_CLASS and t - hats[i - 1][0] <= after_open_sec))], dtype=np.float64)
    if open_t.size == 0:
        return out

    open_t = open_t[~_near(open_t, [h.time for h in reference if to_coarse(h.cls) == "cymbal"], tolerance)]
    hh = _near(open_t, [h.time for h in estimated if to_coarse(h.cls) == "hihat"], tolerance)
    cy = _near(open_t, [h.time for h in estimated if to_coarse(h.cls) == "cymbal"], tolerance)
    out.update(hits=int(open_t.size), hihat=int(np.sum(hh & ~cy)), both=int(np.sum(hh & cy)), cymbal=int(np.sum(~hh & cy)),
               none=int(np.sum(~hh & ~cy)))
    return out


CRASH_CLASSES = ("crash", "splash", "china")  # 「クラッシュ系」として数える、正解の細かい種類の名前（`labels.FINE_TO_COARSE`）


def crash_outcomes(reference: Iterable[Hit], estimated: Iterable[Hit], tolerance: float = ONSET_TOLERANCE_SEC) -> dict[str, int]:
    """正解のクラッシュ系の打（crash・splash・china）の位置（`tolerance` 秒以内）に、採譜が出したものの数。

    戻り値: `{"hits": 数えた正解の打, "cymbal": シンバルが出た（ハイハットも一緒のものを含む）, "hihat": ハイハットだけが出た ＝ 取り違え,
    "none": どちらでもない ＝ 取りこぼし}`（hits は、あとの 3 つの和）。

    シンバルが取りこぼされると、その曲にシンバルの音が無い（か、少ない）キットになり、その位置では、ほかのパートの音だけが鳴る。
    ハイハットとして出ると、書き出した MIDI では、ハイハットのノートになる（2026-12-30 の区分 A の聞き比べで、a07 と a10 について
    知らされた 2 つの形）。採譜モデルどうしを比べる数（`docs/phase0/結果/2026-12-31_シンバルの取りこぼし_クラウドの標本での測定.md`）。

    - 正解に、細かい種類がある標本にだけ、数が出る。疑似正解（区分 A）には、細かい種類が無い ＝ hits が 0。
    - **正解のハイハット（ペダルを含む）も同じ位置にある打は、ハイハットだけが出ていても、「取り違え」に数えない**（そのハイハットは、
      正しい。シンバルは取りこぼしている ＝ `none`）。StemGMD の標本のクラッシュは、13 打のうち 9 打が、ペダルと同時なので、分けて
      数えないと、取り違えが、多く出すぎる。
    - 推定の打は、粗い 5 種類にまとめて見る（シンバルの中の、クラッシュとライドは、分けない）。
    """
    reference, estimated = list(reference), list(estimated)
    t = np.array(sorted(h.time for h in reference if h.cls in CRASH_CLASSES), dtype=np.float64)
    cy = _near(t, [h.time for h in estimated if to_coarse(h.cls) == "cymbal"], tolerance)
    hh = _near(t, [h.time for h in estimated if to_coarse(h.cls) == "hihat"], tolerance)
    true_hh = _near(t, [h.time for h in reference if to_coarse(h.cls) == "hihat"], tolerance)
    confused = ~cy & hh & ~true_hh
    return {"hits": int(t.size), "cymbal": int(np.sum(cy)), "hihat": int(np.sum(confused)), "none": int(np.sum(~cy & ~confused))}


# 打の細かい種類の組（「打の細かい種類と、当たるキットの音の細かい種類が、同じ打」で比べるもの。正解の細かい種類の名前は `labels.FINE_TO_COARSE`）
KIT_TYPE_GROUPS: dict[str, str] = {
    "hihat_open": "開", "hihat_closed": "閉", "hihat_pedal": "閉",
    "tom_high": "高", "tom_mid": "中", "tom_low": "低", "tom_floor": "フロア",
    "ride": "ライド", "ride_bell": "ライド", "crash": "クラッシュ", "china": "クラッシュ", "splash": "クラッシュ",
    "snare": "打面", "snare_rim": "打面", "snare_sidestick": "リム",
}


def same_type_hits(reference: Iterable[Hit], hits: Iterable[Hit], sources: Iterable[float | None], cls: str,
                   tolerance: float = SAME_POSITION_SEC) -> dict[str, tuple[int, int]]:
    """`cls` の打のうち、**当たるキットの音が、その打と同じ細かい種類のもの**の数。組（`KIT_TYPE_GROUPS`）→ (同じ組の音が当たった打, 比べた打)。

    プラグインは、キットの音を、打の強さだけで選ぶ（`render_midi`）。1 つの種類（ハイハット、タム、シンバル）の中に、開いた音と閉じた音、
    高いタムと低いタムが混ざっているので、強さが近ければ、開いたハイハットの打で、閉じた音が鳴る（持ち越し 13、14）。それを、正解の
    細かい種類で数える（正解に、細かい種類がある標本だけ。疑似正解 ＝ 区分 A には、出ない）。

    - `sources` は、`hits` と同じ順の、当たるキットの音を切り出した時刻（秒。音の無い打は None）。
    - 打の種類も、音の種類も、`tolerance` 秒以内の、正解の打の組で決める。打の側に、正解の打が無い（余分な打）か、2 つの組が
      重なっている打は、数えない。音の側に、正解の打が無い（余分な打の音）か、2 つの組が重なっている音は、「違う」に数える。
    - 正解のその種類の打が、1 つの組だけの曲は、何も数えない（空を返す。どの音を選んでも、合う）。
    """
    hits, sources = list(hits), list(sources)
    if len(hits) != len(sources):
        raise ValueError(f"打の数と、音の時刻の数が違う: {len(hits)} と {len(sources)}")
    ref = sorted((h.time, KIT_TYPE_GROUPS[h.cls]) for h in reference if to_coarse(h.cls) == cls and h.cls in KIT_TYPE_GROUPS)
    if len({g for _, g in ref}) < 2:
        return {}
    times = np.array([t for t, _ in ref], dtype=np.float64)

    def group_at(t: float) -> str | None:
        a, b = np.searchsorted(times, [t - tolerance, t + tolerance], side="left")
        found = {ref[k][1] for k in range(a, b)}
        return next(iter(found)) if len(found) == 1 else None

    out: dict[str, list[int]] = {}
    for h, src in zip(hits, sources):
        if to_coarse(h.cls) != cls or src is None or (want := group_at(h.time)) is None:
            continue
        n = out.setdefault(want, [0, 0])
        n[0] += group_at(src) == want
        n[1] += 1
    return {g: (n[0], n[1]) for g, n in out.items()}


def m0_transcription_score(
    reference: Iterable[Hit],
    estimated: Iterable[Hit],
    tolerance: float = ONSET_TOLERANCE_SEC,
) -> float:
    """M0-1 の数字: キック・スネア・ハイハットの F 値の単純平均。"""
    scores = transcription_scores(reference, estimated, M0_CLASSES, tolerance)
    return float(np.mean([scores[c].f_measure for c in M0_CLASSES]))


# ---------------------------------------------------------------------------
# 多重解像度 STFT 距離
# ---------------------------------------------------------------------------

DEFAULT_FFT_SIZES: tuple[int, ...] = (2048, 1024, 512, 256, 128)


def _magnitude(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    _, _, z = stft(x, nperseg=n_fft, noverlap=n_fft - hop, window="hann", padded=True, boundary="zeros")
    return np.abs(z)


def multi_resolution_stft_distance(
    x: np.ndarray,
    y: np.ndarray,
    fft_sizes: Sequence[int] = DEFAULT_FFT_SIZES,
    eps: float = 1e-7,
) -> dict[str, float]:
    """`x`（基準、例: 元のステム）と `y`（比較、例: 再現）の距離。

    返り値: `{"total", "spectral_convergence", "log_magnitude"}`。小さいほど近い。
    長さが違うときは短い方に合わせる。モノラル（1次元）を前提にする。
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    y = np.asarray(y, dtype=np.float64).ravel()
    n = min(x.size, y.size)
    if n == 0:
        raise ValueError("空の信号")
    x, y = x[:n], y[:n]

    sc_list, lm_list = [], []
    for n_fft in fft_sizes:
        hop = n_fft // 4
        mx = _magnitude(x, n_fft, hop)
        my = _magnitude(y, n_fft, hop)
        sc = np.linalg.norm(mx - my) / (np.linalg.norm(mx) + eps)
        lm = np.mean(np.abs(np.log(mx + eps) - np.log(my + eps)))
        sc_list.append(float(sc))
        lm_list.append(float(lm))
    sc_mean = float(np.mean(sc_list))
    lm_mean = float(np.mean(lm_list))
    return {
        "total": sc_mean + lm_mean,
        "spectral_convergence": sc_mean,
        "log_magnitude": lm_mean,
    }


def part_stft_distance(ref: np.ndarray, est: np.ndarray, floor_db: float = -40.0) -> float:
    """パート 1 つ（キックだけ、など）の音どうしの多重解像度 STFT 距離。小さいほど近い。

    `est` の RMS を `ref` に合わせ、両方に同じ小さな雑音（`ref` の RMS の `floor_db`）を足してから測る。パートだけの音は打の間が
    ほぼ無音で、そのまま測ると、対数の差が「どちらも聞こえない所」のわずかな違いで決まってしまう。同じ雑音を足すと、その差は消えて、
    打の鳴っている所の差が残る。混ざった音の距離では埋もれる、キックやスネアだけの違いを見るのに使う。
    """
    ref = np.asarray(ref, dtype=np.float64).ravel()
    est = np.asarray(est, dtype=np.float64).ravel()
    n = min(ref.size, est.size)
    if n == 0:
        raise ValueError("空の信号")
    ref, est = ref[:n], est[:n]
    rms_ref = float(np.sqrt(np.mean(ref**2)))
    rms_est = float(np.sqrt(np.mean(est**2)))
    if rms_est > 1e-12:
        est = est * (rms_ref / rms_est)
    noise = np.random.default_rng(0).standard_normal(n) * rms_ref * 10.0 ** (floor_db / 20.0)
    return multi_resolution_stft_distance(ref + noise, est + noise)["total"]


# ---------------------------------------------------------------------------
# 帯域ごとのエネルギー差（「こもる」「痩せる」を数字にする）
# ---------------------------------------------------------------------------

# (名前, 下限 Hz, 上限 Hz)。上限 None はナイキスト周波数まで
BANDS: tuple[tuple[str, float, float | None], ...] = (
    ("低", 0.0, 200.0), ("中低", 200.0, 1000.0), ("中", 1000.0, 4000.0), ("高", 4000.0, 10000.0), ("超高", 10000.0, None),
)


def band_powers(x: np.ndarray, sr: int, bands: Sequence[tuple[str, float, float | None]] = BANDS, n_fft: int = 4096) -> dict[str, float]:
    """帯域ごとの平均パワー（全区間の平均スペクトルを帯域で足す）。"""
    from scipy.signal import welch

    x = np.asarray(x, dtype=np.float64).ravel()
    f, pxx = welch(x, fs=sr, nperseg=min(n_fft, max(x.size, 16)))
    out = {}
    for name, lo, hi in bands:
        sel = (f >= lo) & (f < (hi if hi is not None else sr))
        out[name] = float(np.sum(pxx[sel])) if np.any(sel) else 0.0
    return out


def band_balance_db(ref: np.ndarray, est: np.ndarray, sr: int, match_rms: bool = True,
                    bands: Sequence[tuple[str, float, float | None]] = BANDS) -> dict[str, float]:
    """`est` の帯域ごとのレベルから `ref` のレベルを引いた差（dB）。負なら `est` のその帯域が足りない。

    `match_rms` なら全体の音量（RMS）を先に合わせる（聞き比べは音量をそろえて行うので、差は音色の傾きを表す。高域が負なら「こもる」）。
    False なら絶対的な差（分離で失ったエネルギーなど）。
    """
    ref = np.asarray(ref, dtype=np.float64).ravel()
    est = np.asarray(est, dtype=np.float64).ravel()
    n = min(ref.size, est.size)
    ref, est = ref[:n], est[:n]
    if match_rms:
        est = est * (np.sqrt(np.mean(ref**2)) + 1e-12) / (np.sqrt(np.mean(est**2)) + 1e-12)
    pr, pe = band_powers(ref, sr, bands), band_powers(est, sr, bands)
    return {name: float(10.0 * np.log10((pe[name] + 1e-20) / (pr[name] + 1e-20))) for name, _, _ in bands}


# ---------------------------------------------------------------------------
# 打の位置での、帯域ごとの差（種類ごとの「こもる」「痩せる」「伸びない」を数字にする。打点と音だけで数える ＝ 正解が要らない）
# ---------------------------------------------------------------------------

# (名前, 打点からの始まり 秒, 終わり 秒)。「頭」は音の立ち上がり、「胴」はその後、「尾」は余韻
HIT_WINDOWS: tuple[tuple[str, float, float], ...] = (("頭", -0.005, 0.025), ("胴", 0.025, 0.150), ("尾", 0.150, 0.400))
HIT_WINDOW_GUARD_SEC = 0.005  # 窓は、次の同じ種類の打点の、この秒数だけ手前で切る（次の打の立ち上がりを入れない）
HIT_WINDOW_MIN_SEC = 0.010  # 切った後に、これより短い窓は数えない
HIT_BANDS_MIN_HITS = 5  # 数えた窓が、これより少ない窓には、値を出さない
HIT_BANDS_OFF_DB = 3.0  # まとめの行で「足りない曲」と数える差（dB）
HIT_BANDS_HIT_OFF_DB = 6.0  # 打ごとに見て、「足りない打」と数える差（dB）
HIT_BANDS_HIT_FLOOR = 1e-3  # 打ごとの差の、下の床（その帯域の、打ごとのエネルギーの中央値に対する比。−30 dB）
HIT_BANDS_BAND_FLOOR = 1e-3  # 窓の中の全部の帯域のエネルギー（聞こえ方の重みつき）に対して、これより小さい帯域（−30 dB）は、音が無いとみなす
# `--json` の名前に使う、窓と帯域の英字の名前（`hit_bands_kick_head_mid` の形）
HIT_WINDOW_KEYS = {"頭": "head", "胴": "body", "尾": "tail"}
BAND_KEYS = {"低": "low", "中低": "lowmid", "中": "mid", "高": "high", "超高": "air"}


def split_bands(x: np.ndarray, sr: int, bands: Sequence[tuple[str, float, float | None]] = BANDS, order: int = 4) -> dict[str, np.ndarray]:
    """帯域ごとの波形（バターワースのフィルタを前後に掛ける ＝ 時刻がずれない）。下限がナイキスト周波数より上の帯域は、入れない。

    `band_powers` は、全区間の平均スペクトルを足す。こちらは、時刻を残したまま分けるので、打の位置の窓の中だけを足せる
    （`hit_band_balance_db`）。帯域の境目では、隣の帯域と重なる（同じフィルタを、比べる 2 つの音の両方に掛けて、差だけを読む）。
    """
    from scipy.signal import butter, sosfiltfilt

    x = np.asarray(x, dtype=np.float64).ravel()
    nyquist = sr / 2.0
    out: dict[str, np.ndarray] = {}
    for name, lo, hi in bands:
        if lo >= nyquist * 0.999:
            continue
        top = hi is None or hi >= nyquist * 0.999  # 上限がナイキスト周波数より上なら、上は切らない
        if lo <= 0.0 and top:
            out[name] = x.copy()
            continue
        if x.size < 64:  # フィルタを前後に掛けるには短すぎる（評価の区間では、起きない）
            out[name] = np.zeros_like(x)
            continue
        if lo <= 0.0:
            sos = butter(order, hi, "lowpass", fs=sr, output="sos")
        elif top:
            sos = butter(order, lo, "highpass", fs=sr, output="sos")
        else:
            sos = butter(order, (lo, hi), "bandpass", fs=sr, output="sos")
        out[name] = sosfiltfilt(sos, x)
    return out


def a_weight_db(freq_hz: float) -> float:
    """A 特性の重み（dB。1 kHz で 0）。帯域ごとの、聞こえ方に近い重みに使う。"""
    f2 = float(freq_hz) ** 2
    ra = (12194.0**2 * f2**2) / ((f2 + 20.6**2) * np.sqrt((f2 + 107.7**2) * (f2 + 737.9**2)) * (f2 + 12194.0**2))
    return float(20.0 * np.log10(ra) + 2.0)


def band_loudness_weights(bands: Sequence[tuple[str, float, float | None]] = BANDS) -> dict[str, float]:
    """帯域の名前 → エネルギーに掛ける、聞こえ方の重み（A 特性。帯域の真ん中 ＝ 下限と上限の幾何平均での値。下限が 40 Hz より
    下なら 40 Hz から、上限が無ければ 20 kHz まで、として）。低い帯域は、エネルギーが大きくても、聞こえ方は小さい（200 Hz 未満は
    約 −21 dB）。キックの立ち上がりの高い音は、エネルギーでは、低い音の −40 dB ほどしか無いが、聞こえる ＝ エネルギーの比だけで、
    「音が無い」と決めない。"""
    out: dict[str, float] = {}
    for name, lo, hi in bands:
        centre = float(np.sqrt(max(lo, 40.0) * (hi if hi is not None else 20000.0)))
        out[name] = 10.0 ** (a_weight_db(centre) / 10.0)
    return out


def _hit_window_energies(signals: Sequence[dict[str, np.ndarray]], names: Sequence[str], sr: int, ts: Sequence[float],
                         w_start: float, w_end: float, n: int) -> list[np.ndarray]:
    """打点 `ts`（昇順）の窓（打点からの秒 `w_start`〜`w_end`。次の打点の `HIT_WINDOW_GUARD_SEC` 手前で切り、切った後に
    `HIT_WINDOW_MIN_SEC` より短い窓は、数えない）ごとの、帯域ごとのエネルギーを、`signals`（`split_bands` で分けた音）の音ごとに返す
    （どれも、数えた窓 × 帯域 の配列。数える窓は、どの音でも同じ）。"""
    min_len = int(round(HIT_WINDOW_MIN_SEC * sr))
    rows: list[list[list[float]]] = [[] for _ in signals]
    for i, t in enumerate(ts):
        end = t + w_end
        if i + 1 < len(ts):
            end = min(end, ts[i + 1] - HIT_WINDOW_GUARD_SEC)
        a = max(int(round((t + w_start) * sr)), 0)
        b = min(int(round(end * sr)), n)
        if b - a < min_len:
            continue
        for out, sig in zip(rows, signals):
            out.append([float(np.sum(sig[name][a:b] ** 2)) for name in names])
    return [np.asarray(r, dtype=np.float64).reshape(-1, len(names)) for r in rows]


def hit_band_balance_db(ref_bands: dict[str, np.ndarray], est_bands: dict[str, np.ndarray], sr: int, times: Iterable[float],
                        windows: Sequence[tuple[str, float, float]] = HIT_WINDOWS, min_hits: int = HIT_BANDS_MIN_HITS,
                        bands: Sequence[tuple[str, float, float | None]] = BANDS) -> dict[str, dict]:
    """1 つの種類の打点 `times` の窓の中だけで、`est` の帯域ごとのエネルギーから、`ref` のものを引いた差（dB）。

    `ref_bands`・`est_bands` は、`split_bands` で分けた、元の音と、比べる音（再現）。窓は `windows`（打点からの秒）。次の同じ種類の
    打点の `HIT_WINDOW_GUARD_SEC` 手前で切り、切った後に `HIT_WINDOW_MIN_SEC` より短い窓は、数えない。**音量は、そろえない**
    （プラグインで鳴る大きさのまま比べる）。

    返すのは、窓の名前 → `{"n": 数えた窓の数, "db": {帯域: 差}, "med": {帯域: 打ごとの差の中央値}, "low": {帯域: 足りない打の割合}}`。
    数えた窓が `min_hits` より少ない窓は、入れない。`ref` にも `est` にも、ほとんど音の無い帯域（聞こえ方の重み ＝
    `band_loudness_weights(bands)` を掛けて、窓の中の `ref` の全部の帯域のエネルギーの `HIT_BANDS_BAND_FLOOR` 倍より小さい）は、
    どれにも、入れない（聞こえない音どうしの比を、差として出さない）。
    - `db`: 窓ごとのエネルギーを、打をまたいで足してから、比を取った差（大きい打ほど、重く数える）。負なら、その種類の打の所で、
      `est` のその帯域が足りない（頭の「中」「高」が負 ＝ 立ち上がりがこもる。尾が負 ＝ 余韻が伸びない）。**大きい打 2〜3 個で
      決まることがある**（その帯域の音が、少しの窓に集まっている曲）。
    - `med`: 打ごとの差（dB）の中央値 ＝ ふつうの打での差。`db` が大きく負でも、これが 0 に近ければ、多くの打では足りていて、
      足りないのは、少しの（大きい）打。どの打でも足りない音は、`db` と `med` の両方が負になる。
    - `low`: 打ごとに比べて、`est` が `HIT_BANDS_HIT_OFF_DB` を超えて小さい打の割合（0〜1）。足した値は、足りない打と余る打が
      打ち消し合うので、打ごとの揺れ（ある打では鳴り、ある打では鳴らない）は、こちらに出る。
    打ごとの差（`med` と `low`）は、その帯域に、ほとんど音の無い打で、小さい数どうしの比にならないように、両方に、床（その帯域の、
    打ごとの `ref` のエネルギーの中央値の `HIT_BANDS_HIT_FLOOR` 倍 ＋ 打ごとの、全部の帯域のエネルギー（聞こえ方の重みつき）の
    中央値の `HIT_BANDS_BAND_FLOOR` 倍を、その帯域の重みで割った値）を足してから比べる。

    その打の所で一緒に鳴る、ほかの種類の音も、両方に入る（その種類だけの差ではない。その種類だけを見るには、`ref` に本当の
    パート別の録音、`est` に、その種類だけを鳴らした音を渡す）。
    """
    ts = sorted(float(t) for t in times)
    names = [name for name in ref_bands if name in est_bands]
    if not ts or not names:
        return {}
    n = min(min(ref_bands[name].size for name in names), min(est_bands[name].size for name in names))
    loudness = band_loudness_weights(bands)
    weight = np.array([loudness.get(name, 1.0) for name in names])
    out: dict[str, dict] = {}
    for w_name, w_start, w_end in windows:
        r, e = _hit_window_energies((ref_bands, est_bands), names, sr, ts, w_start, w_end, n)
        if r.shape[0] < max(min_hits, 1):
            continue
        total = (r * weight).sum(axis=1)  # 打ごとの、全部の帯域のエネルギー（聞こえ方の重みつき）
        heard = weight * np.maximum(r.sum(axis=0), e.sum(axis=0)) >= HIT_BANDS_BAND_FLOOR * total.sum()
        pooled = 10.0 * np.log10((e.sum(axis=0) + 1e-20) / (r.sum(axis=0) + 1e-20))
        floor = HIT_BANDS_HIT_FLOOR * np.median(r, axis=0) + HIT_BANDS_BAND_FLOOR * float(np.median(total)) / weight + 1e-20
        per_hit = 10.0 * np.log10((e + floor) / (r + floor))
        low = np.mean(per_hit < -HIT_BANDS_HIT_OFF_DB, axis=0)
        med = np.median(per_hit, axis=0)
        out[w_name] = {"n": int(r.shape[0]), "db": {name: float(v) for name, v, ok in zip(names, pooled, heard) if ok},
                       "med": {name: float(v) for name, v, ok in zip(names, med, heard) if ok},
                       "low": {name: float(v) for name, v, ok in zip(names, low, heard) if ok}}
    return out


MONO_SAME_RATIO = 1e-8  # 左右の差のエネルギーが、全体の、これ以下なら、左右は同じ音（モノラルを 2 チャンネルで書いたファイル）とみなす


def stereo_is_wide(left: np.ndarray, right: np.ndarray) -> bool:
    """左右が、違う音か（差のエネルギーが、全体の `MONO_SAME_RATIO` を超える）。無音と、左右が同じ音は、False。"""
    n = min(left.size, right.size)
    total = float(np.sum(left[:n] ** 2) + np.sum(right[:n] ** 2))
    return total > 0.0 and float(np.sum((left[:n] - right[:n]) ** 2)) > MONO_SAME_RATIO * total


def hit_band_mono_loss_db(left_bands: dict[str, np.ndarray], right_bands: dict[str, np.ndarray], sr: int, times: Iterable[float],
                          windows: Sequence[tuple[str, float, float]] = HIT_WINDOWS, min_hits: int = HIT_BANDS_MIN_HITS,
                          bands: Sequence[tuple[str, float, float | None]] = BANDS) -> dict[str, dict]:
    """ステレオの音を、モノラル（左右の平均）にすると、1 つの種類の打点 `times` の窓の中で、帯域ごとのエネルギーが、どれだけ
    減るか（dB。0 以下）。

    `left_bands`・`right_bands` は、左と右を、`split_bands` で分けたもの。差は `10 log10(Σ E[(左+右)/2] / Σ (E[左]+E[右])/2)`
    （窓ごとのエネルギーを、打をまたいで足してから、比べる）。左右が同じ音（中央の音）なら 0、左右で関係の無い音（広がり、残響）
    は −3 dB、左右で逆の向きの音は、消える。プラグインの「元のステム」は、ファイルのチャンネルのまま鳴り、「再現」は、モノラルの
    解析から作ったモノラルの音が、中央で鳴る ＝ **解析が完全でも、この分だけ、再現のその帯域が小さい**。窓と数え方は、
    `hit_band_balance_db`（モノラルどうしの差）と同じなので、足せば、「再現 − ステレオの元」になる。

    返すのは、窓の名前 → `{"n": 数えた窓の数, "db": {帯域: 差}}`（数えた窓が `min_hits` より少ない窓は、入れない。左右の平均の
    エネルギーが、ほとんど無い帯域 ＝ `hit_band_balance_db` と同じ決め方、は、入れない）。
    """
    ts = sorted(float(t) for t in times)
    names = [name for name in left_bands if name in right_bands]
    if not ts or not names:
        return {}
    n = min(min(left_bands[name].size for name in names), min(right_bands[name].size for name in names))
    mono = {name: 0.5 * (left_bands[name][:n] + right_bands[name][:n]) for name in names}  # フィルターは線形なので、分けてから足してよい
    loudness = band_loudness_weights(bands)
    weight = np.array([loudness.get(name, 1.0) for name in names])
    out: dict[str, dict] = {}
    for w_name, w_start, w_end in windows:
        e_left, e_right, e_mono = _hit_window_energies((left_bands, right_bands, mono), names, sr, ts, w_start, w_end, n)
        if e_mono.shape[0] < max(min_hits, 1):
            continue
        ref = 0.5 * (e_left + e_right)
        heard = weight * ref.sum(axis=0) >= HIT_BANDS_BAND_FLOOR * float((ref * weight).sum())
        loss = 10.0 * np.log10((e_mono.sum(axis=0) + 1e-20) / (ref.sum(axis=0) + 1e-20))
        out[w_name] = {"n": int(e_mono.shape[0]), "db": {name: float(v) for name, v, ok in zip(names, loss, heard) if ok}}
    return out
