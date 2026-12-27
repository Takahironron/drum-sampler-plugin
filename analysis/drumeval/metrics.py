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

    def near(times: np.ndarray, others: list[float]) -> np.ndarray:
        """`times` のそれぞれに、`others` のどれかが、tolerance 以内にあるか。"""
        b = np.array(sorted(others), dtype=np.float64)
        if b.size == 0:
            return np.zeros(times.size, dtype=bool)
        i = np.searchsorted(b, times)
        before, after = b[np.clip(i - 1, 0, b.size - 1)], b[np.clip(i, 0, b.size - 1)]
        return np.minimum(np.abs(times - before), np.abs(times - after)) <= tolerance

    open_t = open_t[~near(open_t, [h.time for h in reference if to_coarse(h.cls) == "cymbal"])]
    hh = near(open_t, [h.time for h in estimated if to_coarse(h.cls) == "hihat"])
    cy = near(open_t, [h.time for h in estimated if to_coarse(h.cls) == "cymbal"])
    out.update(hits=int(open_t.size), hihat=int(np.sum(hh & ~cy)), both=int(np.sum(hh & cy)), cymbal=int(np.sum(~hh & cy)),
               none=int(np.sum(~hh & ~cy)))
    return out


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
