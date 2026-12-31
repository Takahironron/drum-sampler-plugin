"""採譜モデルの学習用の増強（v7 から）: 圧縮・リミッター・残響・広い音量。

E-GMD の音は、録ったままのドラムで、音が小さく（最大値の中央が −15 dBFS）、山と谷の差が大きい（最大値と、約 10 ms ごとの RMS の
上から 5% の値 ＝ p95 の差が、中央で 17 dB）。製品が受け取るのは、曲から分けたドラムのステムで、音が大きく（区分 A の最大値の中央が
−0.3 dBFS）、コンプとリミッターが掛かっている（最大値と p95 の差が、曲ごとに 6〜16 dB、中央で 9 dB）。v6 までの増強（`drumeval.egmd.augment`）は、音量を
−12〜+6 dB 揺らすだけで、圧縮した音を見せていなかった。v6 は、生音のキットの標本（StemGMD、正解つき）にコンプとリミッターを掛けて
最大値を 0 dBFS にすると、打をまとめた M0-1 が 0.911 → 0.734 に落ちる（ハイハットの再現率 0.85 → 0.45。2026-12-23 の記録）。

ここの関数は、乱数を引かない部品（`compressor`、`limiter`、`soft_clip`、`reverb`、`set_peak`）と、乱数で部品を並べる `augment_v7`。
部品は、音の大きさに依らない（しきい値は、その音の p95 や最大値からの相対で決める）。最後に `set_peak` で音量を決める。

**試し（2026-12-31。`--augment v7sep` を付けたときだけ。v7 の学習の条件は、`--augment v7` のまま）**: `separation_mimic` と `augment_v7sep`。
曲から分けたステムは、分離の道具が、伴奏と重なる所の音を削っている（シンバルの伸び、ハイハット、弱い打）。その形を、学習で見せる:
ドラムに合成の伴奏を混ぜて、ぼかしたパワーの比のマスクで、ドラムを取り出し直す。**分離の道具（Demucs など）の出力は、使わない**（重みが
非商用）。範囲も、道具の出力に合わせて選んではいない。クラウドの小さい学習（種 2 つ）で測ったことは
`docs/phase0/結果/2026-12-31_シンバルの取りこぼし_クラウドの標本での測定.md` の 7。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter1d, minimum_filter1d, uniform_filter1d
from scipy.signal import butter, fftconvolve, lfilter

P95_HOP_SEC = 0.010  # p95 を測るコマの長さ（`drumeval.infer.level_db` の p95 と同じ、約 10 ms）

# `augment_v7` が引く範囲（学習の条件として、モデルの `.json` に書く）
V7_PEAK_DBFS = (-30.0, 6.0)  # 最後にそろえる最大値（dBFS、一様）。E-GMD の音（中央 −15）と、分けたステム（−11〜+4）の両方が入る
V7_DYNAMICS_PROB = 0.6  # コンプかリミッター（か両方）を掛ける割合
V7_REVERB_PROB = 0.4

V7SEP_PROB = 0.5  # `augment_v7sep`（試し）で、にじみの代わりに、分離のまねを通す区間の割合
SEP_N_FFT, SEP_HOP = 1024, 256  # 分離のまねの STFT


def augment_meta(version: str = "v7") -> dict:
    """`augment_v7`／`augment_v7sep` の条件（モデルの `.json` に書く）。"""
    meta = {"augment_peak_dbfs": list(V7_PEAK_DBFS), "augment_dynamics_prob": V7_DYNAMICS_PROB, "augment_reverb_prob": V7_REVERB_PROB}
    return {**meta, "augment_separation_prob": V7SEP_PROB} if version == "v7sep" else meta


def _p95_db(x: np.ndarray, sr: int) -> float:
    """約 10 ms ごとの RMS の、上から 5% の値（dB）。無音は −120。"""
    hop = max(int(P95_HOP_SEC * sr), 1)
    n = x.size // hop
    if n == 0:
        return -120.0
    rms = np.sqrt(np.mean(x[: n * hop].reshape(n, hop) ** 2, axis=1))
    return float(20.0 * np.log10(max(float(np.percentile(rms, 95.0)), 1e-6)))


def compressor(x: np.ndarray, sr: int, threshold_below_p95_db: float, ratio: float, tau_sec: float = 0.010) -> np.ndarray:
    """RMS（時定数 `tau_sec`）が、しきい値を超えた分を 1/ratio にする。しきい値は、その音の p95 より `threshold_below_p95_db` 低い所。

    立ち上がり（時定数より速い山）は、ほぼそのまま通り、余韻と、打と打の間の音が、相対的に持ち上がる。音量は戻さない（`set_peak` で決める）。
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or ratio <= 1.0:
        return x.copy()
    a = float(np.exp(-1.0 / (max(tau_sec, 1e-4) * sr)))
    env = np.sqrt(np.maximum(lfilter([1.0 - a], [1.0, -a], x * x), 1e-20))
    threshold = _p95_db(x, sr) - threshold_below_p95_db
    over = np.maximum(20.0 * np.log10(env) - threshold, 0.0)
    return x * 10.0 ** (-over * (1.0 - 1.0 / ratio) / 20.0)


def limiter(x: np.ndarray, sr: int, reduce_db: float, release_sec: float = 0.050, lookahead_sec: float = 0.002) -> np.ndarray:
    """最大値より `reduce_db` 低い所を天井にするリミッター。出る音の最大値は、天井を超えない。

    天井より上の山だけを、波形を潰さずに下げる（掛ける倍率を、なめらかに動かす）: 山の `lookahead_sec` 前から倍率を下げ、
    山の後は、dB で見てまっすぐ戻す（`release_sec` で 10 dB 戻る速さ）。天井に届かない所は、そのまま。
    """
    x = np.asarray(x, dtype=np.float64)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= 0.0 or reduce_db <= 0.0:
        return x.copy()
    ceiling = peak * 10.0 ** (-reduce_db / 20.0)
    look = max(int(lookahead_sec * sr), 1)
    # その時刻に要る倍率（dB、0 以下）。先読み: 前後 `look` サンプルの最小
    need_db = 20.0 * np.log10(np.minimum(1.0, ceiling / np.maximum(np.abs(x), 1e-12)))
    need_db = minimum_filter1d(need_db, size=2 * look + 1, mode="nearest")
    # 戻り: g[n] = min(need[n], g[n-1] + slope) を、ループなしで（slope·n を引いて、それまでの最小を取り、slope·n を足す）
    ramp = (10.0 / (max(release_sec, 1e-4) * sr)) * np.arange(x.size)
    gain_db = np.minimum.accumulate(need_db - ramp) + ramp
    # 倍率の角を丸める。窓（`look`）は先読みの幅の中なので、丸めた後も、その時刻に要る倍率を超えない ＝ 天井を超えない
    gain = uniform_filter1d(10.0 ** (gain_db / 20.0), size=look, mode="nearest")
    gain[gain > 1.0 - 1e-12] = 1.0  # 戻り切った所は、丸めの残りを消して、きっちり 1 倍にする（天井に届かない所は、そのまま通す）
    return x * gain


def soft_clip(x: np.ndarray, drive: float) -> np.ndarray:
    """最大値を基準にした、なめらかな飽和（tanh）。`drive` が大きいほど、山が潰れる（歪む）。出る音の最大値は、入る音の最大値と同じ。"""
    x = np.asarray(x, dtype=np.float64)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= 0.0 or drive <= 0.0:
        return x.copy()
    return peak * np.tanh(drive * x / peak) / np.tanh(drive)


def reverb(x: np.ndarray, sr: int, rt60_sec: float, wet: float, rng: np.random.Generator) -> np.ndarray:
    """指数で減る雑音の響き（RT60 ＝ `rt60_sec`）を、`wet`（振幅の比）で足す。長さは変えない。"""
    x = np.asarray(x, dtype=np.float64)
    n = max(int(rt60_sec * sr), 1)
    if x.size == 0 or wet <= 0.0:
        return x.copy()
    ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / sr / rt60_sec)
    ir /= np.sqrt(np.sum(ir**2)) + 1e-9
    return x + wet * fftconvolve(x, ir)[: x.size]


def set_peak(x: np.ndarray, dbfs: float) -> np.ndarray:
    """最大値を `dbfs` にそろえる。無音（最大値が 1e-6 以下）は、そのまま。"""
    x = np.asarray(x, dtype=np.float64)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak <= 1e-6:
        return x.copy()
    return x * (10.0 ** (dbfs / 20.0) / peak)


# 採点の道具の「圧縮した音」（`sweep_transcription.py` の条件 `squash:<dBFS>`、`eval_egmd.py --squash`）: コンプ（比 4:1、しきい値は p95 の
# 12 dB 下、RMS の時定数 10 ms）→ リミッター（最大値の 6 dB 下が天井）。録ったままのドラム（E-GMD、StemGMD）を、曲から分けたステムの音
# （区分 A は、最大値と p95 の差の中央が 9 dB。この圧縮で、StemGMD の標本は 13.2 → 8.2 dB、E-GMD の標本は 16.8 → 11.8 dB になる）に寄せる。
# 学習の増強（`augment_v7`）は、この値を使わない（範囲の中から引く）
SQUASH = {"threshold_below_p95_db": 12.0, "ratio": 4.0, "limiter_db": 6.0}


def squash(x: np.ndarray, sr: int, peak_dbfs: float = 0.0) -> np.ndarray:
    """決まった強さで圧縮（`SQUASH`）してから、最大値を `peak_dbfs` にそろえる。採点の条件に使う。"""
    return set_peak(limiter(compressor(x, sr, SQUASH["threshold_below_p95_db"], SQUASH["ratio"]), sr, SQUASH["limiter_db"]), peak_dbfs)


def _mix_bleed(y: np.ndarray, sr: int, rng: np.random.Generator, bleed_files: list[Path]) -> np.ndarray:
    """にじみ（ドラム以外の楽器の音）を、SN 比 6〜24 dB で混ぜる。読めないファイルは飛ばす。"""
    import soundfile as sf

    from .egmd import load_audio

    path = bleed_files[int(rng.integers(len(bleed_files)))]
    try:
        info = sf.info(str(path))
        dur = y.size / sr
        start = rng.uniform(0.0, max(info.duration - dur, 0.0))
        b = load_audio(path, sr, start, dur)
    except (RuntimeError, sf.LibsndfileError):
        return y
    if b.size < y.size:
        b = np.pad(b, (0, y.size - b.size))
    b = b[: y.size].astype(np.float64)
    ry = np.sqrt(np.mean(y**2)) + 1e-9
    rb = np.sqrt(np.mean(b**2)) + 1e-9
    return y + b * (ry / rb) * 10.0 ** (-rng.uniform(6.0, 24.0) / 20.0)


def _dynamics(y: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """コンプだけ／リミッターだけ／両方を、同じ割合で。"""
    kind = int(rng.integers(3))
    if kind in (0, 2):
        tau = float(np.exp(rng.uniform(np.log(0.003), np.log(0.050))))
        y = compressor(y, sr, threshold_below_p95_db=float(rng.uniform(0.0, 20.0)), ratio=float(rng.uniform(1.5, 8.0)), tau_sec=tau)
    if kind in (1, 2):
        y = limiter(y, sr, reduce_db=float(rng.uniform(1.0, 14.0)), release_sec=float(rng.uniform(0.020, 0.100)))
    return y


def augment_v7(x: np.ndarray, sr: int, rng: np.random.Generator, bleed_files: list[Path] | None = None) -> np.ndarray:
    """学習用の増強（v7）。入力はモノラル。返すのは float32。

    順: 残響 → EQ → （圧縮 → にじみ、か、にじみ → 圧縮）→ 雑音 → 飽和 → 音量（最大値を `V7_PEAK_DBFS` の中の値に）。
    圧縮とにじみの順を入れ替えるのは、ドラムのバスの圧縮（にじみの前）と、曲全体の圧縮（にじみの後）の両方を見せるため。
    v6 までと違い、最後に最大値を 1 に切り詰めない（分けたステムは、0 dBFS を超えることがある）。
    """
    y = np.asarray(x, dtype=np.float64).copy()
    if rng.random() < V7_REVERB_PROB:
        rt = float(np.exp(rng.uniform(np.log(0.1), np.log(1.2))))
        y = reverb(y, sr, rt, wet=float(rng.uniform(0.05, 0.5)), rng=rng)
    # EQ: 低域か高域を落とす（v6 までと同じ。カットオフはナイキスト周波数の内側に収める）
    if rng.random() < 0.5:
        nyq = sr / 2
        if rng.random() < 0.5:
            b, a = butter(2, rng.uniform(6000.0, min(12000.0, 0.9 * nyq)) / nyq)
        else:
            b, a = butter(2, rng.uniform(30.0, 150.0) / nyq, btype="high")
        y = lfilter(b, a, y)
    do_dynamics = rng.random() < V7_DYNAMICS_PROB
    dynamics_first = rng.random() < 0.5
    do_bleed = bool(bleed_files) and rng.random() < 0.5
    if do_dynamics and dynamics_first:
        y = _dynamics(y, sr, rng)
    if do_bleed:
        y = _mix_bleed(y, sr, rng, bleed_files)  # type: ignore[arg-type]
    if do_dynamics and not dynamics_first:
        y = _dynamics(y, sr, rng)
    if rng.random() < 0.3:
        y = y + rng.standard_normal(y.size) * (np.sqrt(np.mean(y**2)) + 1e-9) * 10.0 ** (rng.uniform(-40.0, -25.0) / 20.0)
    if rng.random() < 0.3:
        y = soft_clip(y, drive=float(rng.uniform(0.5, 2.5)))
    y = set_peak(y, float(rng.uniform(*V7_PEAK_DBFS)))
    return y.astype(np.float32)


def _accompaniment(n: int, sr: int, rng: np.random.Generator, bleed_files: list[Path], layers: int = 2) -> np.ndarray:
    """伴奏（`bleed_files` の、でたらめな位置の区間を、同じ大きさで重ねたもの）。読めないファイルは飛ばす。"""
    import soundfile as sf

    from .egmd import load_audio

    acc = np.zeros(n)
    dur = n / sr
    for _ in range(layers):
        path = bleed_files[int(rng.integers(len(bleed_files)))]
        try:
            info = sf.info(str(path))
            b = load_audio(path, sr, rng.uniform(0.0, max(info.duration - dur, 0.0)), dur).astype(np.float64)
        except (RuntimeError, sf.LibsndfileError):
            continue
        b = np.pad(b, (0, max(0, n - b.size)))[:n]
        rms = float(np.sqrt(np.mean(b**2)))
        if rms > 1e-9:
            acc += b / rms
    return acc


def _stft(x: np.ndarray) -> np.ndarray:
    w = np.hanning(SEP_N_FFT + 1)[:-1]
    x = np.pad(x, (SEP_N_FFT, 2 * SEP_N_FFT))
    k = (x.size - SEP_N_FFT) // SEP_HOP + 1
    idx = np.arange(SEP_N_FFT)[None, :] + SEP_HOP * np.arange(k)[:, None]
    return np.fft.rfft(x[idx] * w, axis=1).T


def _istft(spec: np.ndarray, n: int) -> np.ndarray:
    w = np.hanning(SEP_N_FFT + 1)[:-1]
    frames = np.fft.irfft(spec.T, n=SEP_N_FFT, axis=1) * w
    out = np.zeros(SEP_HOP * (frames.shape[0] - 1) + SEP_N_FFT)
    norm = np.zeros_like(out)
    for i, frame in enumerate(frames):
        out[i * SEP_HOP: i * SEP_HOP + SEP_N_FFT] += frame
        norm[i * SEP_HOP: i * SEP_HOP + SEP_N_FFT] += w * w
    return (out / np.maximum(norm, 1e-6))[SEP_N_FFT: SEP_N_FFT + n]


def separation_mimic(y: np.ndarray, sr: int, rng: np.random.Generator, bleed_files: list[Path]) -> np.ndarray:
    """分離の道具のまね: ドラム `y` に合成の伴奏を混ぜて、マスクで取り出し直す（同じ長さ。打の位置は動かない）。

    マスクは、ドラムと伴奏の、ぼかしたパワーの比から作る ＝ 重なる所のドラムは削られ、伴奏は、マスクを通った分だけ漏れる。
    6 割の区間では、長く伸びる高い音（シンバルの伸び）を、ドラムと見なしにくくする。強さ・ぼかし・ゆらぎ・漏れは、広い範囲から引く。
    音が無いときと、伴奏が読めないときは、そのまま返す。
    """
    n = y.size
    level = float(np.sqrt(np.mean(y**2))) if n else 0.0
    if level < 1e-7:
        return y
    acc = _accompaniment(n, sr, rng, bleed_files)
    r = float(np.sqrt(np.mean(acc**2)))
    if r < 1e-9:
        return y
    acc *= level / r * 10.0 ** (rng.uniform(-3.0, 9.0) / 20.0)
    if rng.random() < 0.7:  # 曲の全体の圧縮（ドラムと伴奏に、同じ倍率を掛ける）
        mix = y + acc
        squashed = _dynamics(mix, sr, rng)
        ok = np.abs(mix) > 1e-7 * (np.max(np.abs(mix)) + 1e-12) + 1e-9
        if ok.any():
            gain = np.interp(np.arange(n), np.flatnonzero(ok), np.clip(squashed[ok] / mix[ok], 0.0, 4.0))
            y, acc = y * gain, acc * gain
    spec_d, spec_a = _stft(y), _stft(acc)
    mag_d, mag_a = np.abs(spec_d), np.abs(spec_a)
    bins, frames = spec_d.shape
    freq = np.linspace(0.0, sr / 2.0, bins)[:, None]
    power_d = mag_d**2
    if rng.random() < 0.6:  # 0.2 秒より短い山を除いた大きさと、同じくらいの所 ＝ 伸びている音。高いほど、深く下げる
        smooth = gaussian_filter(mag_d, (2.0, 0.0))
        steady = np.clip(maximum_filter1d(minimum_filter1d(smooth, 17, axis=1), 17, axis=1) / (smooth + 1e-9), 0.0, 1.0)
        corner = float(rng.uniform(1000, 6000))
        depth_db = float(rng.uniform(0.0, 20.0))
        power_d = power_d * 10.0 ** (-depth_db * steady / (1.0 + (corner / np.maximum(freq, 1.0)) ** 2) / 10.0)
    blur_d = gaussian_filter(power_d, sigma=(float(rng.uniform(1, 6)), float(rng.uniform(0.5, 2.0))))
    blur_a = gaussian_filter(mag_a**2, sigma=(float(rng.uniform(1, 6)), float(rng.uniform(0.5, 2.0))))
    weight = 10.0 ** (float(rng.uniform(-10.0, 6.0)) / 10.0)  # 伴奏の側の重み（大きいほど、ドラムを削る）
    slope = float(rng.uniform(0.6, 1.6))
    leak = 10.0 ** (float(rng.uniform(-20.0, 0.0)) / 20.0)
    wobble = gaussian_filter(rng.standard_normal((bins, frames)), sigma=(12.0, 3.0))  # 道具の、時刻と帯域ごとの揺れ
    wobble *= float(rng.uniform(0.0, 1.2)) / (wobble.std() + 1e-9)
    low = float(rng.uniform(1.0, 3.0)) * np.clip((1000.0 - freq) / 700.0, 0.0, 1.0)  # 低い音は、削られにくい
    floor = 1e-14 * level**2
    ratio = slope * (np.log(blur_d + floor) - np.log(weight * blur_a + floor)) + wobble + low
    mask = np.maximum(1.0 / (1.0 + np.exp(-np.clip(ratio, -40, 40))), 1e-3)
    return _istft(mask * (spec_d + leak * spec_a), n)


def augment_v7sep(x: np.ndarray, sr: int, rng: np.random.Generator, bleed_files: list[Path] | None = None) -> np.ndarray:
    """学習用の増強（試し）: 区間の `V7SEP_PROB` で、`augment_v7` のにじみの代わりに、分離のまねを通す。残りの区間は、`augment_v7` そのもの。

    伴奏に使う音（`bleed_files`）が無ければ、`augment_v7` と同じ（学習の道具は、その前に断る）。
    """
    if not bleed_files or rng.random() >= V7SEP_PROB:
        return augment_v7(x, sr, rng, bleed_files)
    y = np.asarray(x, dtype=np.float64).copy()
    if rng.random() < V7_REVERB_PROB:
        rt = float(np.exp(rng.uniform(np.log(0.1), np.log(1.2))))
        y = reverb(y, sr, rt, wet=float(rng.uniform(0.05, 0.5)), rng=rng)
    if rng.random() < 0.5:  # EQ（`augment_v7` と同じ）
        nyq = sr / 2
        if rng.random() < 0.5:
            b, a = butter(2, rng.uniform(6000.0, min(12000.0, 0.9 * nyq)) / nyq)
        else:
            b, a = butter(2, rng.uniform(30.0, 150.0) / nyq, btype="high")
        y = lfilter(b, a, y)
    if rng.random() < 0.3:  # ドラムのバスの圧縮（混ぜる前）
        y = _dynamics(y, sr, rng)
    y = separation_mimic(y, sr, rng, bleed_files)
    if rng.random() < 0.3:  # 分けた後の圧縮
        y = _dynamics(y, sr, rng)
    if rng.random() < 0.3:
        y = y + rng.standard_normal(y.size) * (np.sqrt(np.mean(y**2)) + 1e-9) * 10.0 ** (rng.uniform(-40.0, -25.0) / 20.0)
    if rng.random() < 0.3:
        y = soft_clip(y, drive=float(rng.uniform(0.5, 2.5)))
    return set_peak(y, float(rng.uniform(*V7_PEAK_DBFS))).astype(np.float32)
