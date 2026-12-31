"""E-GMD（Expanded Groove MIDI Dataset、CC BY 4.0）で採譜モデルを学習するための読み込みと増強。

- 一覧: ルートの `e-gmd-v1.0.0.csv`
  （drummer, session, id, style, bpm, beat_type, time_signature, midi_filename, audio_filename, duration, split, kit_name）。
- 音声: 44.1 kHz、24 bit。モデルは 22.05 kHz を使うので 1/2 に間引く。
- MIDI: Roland TD-17 のノート配置。GM に近いが縁（リム）や開閉の別ノートがあり、`labels.GM_DRUM_MAP` に足してある。
  キットのパッドが鳴らす音に合わせてノート番号を書き換えてあるので（タンバリンを鳴らすハイハットのパッドは 54）、`EGMD_NOTE_MAP` で読む。
- データセットの説明では、音声と MIDI は 2 ms 以内に揃っている（https://magenta.tensorflow.org/datasets/e-gmd）。実際は、ファイルごとに
  一定量ずれているものがある（全体で測れた 45,048 本の 18% が 10 ms 以上。`egmd_offsets.py` が測って `label_offsets.csv` に書き、
  `read_index` が使う）。
- 出典の表示: Callender, Hawthorne, Engel (2020) "Improving Perceptual Quality of Drum Transcription with the Expanded Groove MIDI Dataset", arXiv:2004.00188。

増強（`EGMDChunks`）: 音量、EQ（低域／高域の落とし）、**にじみ**（ドラム以外のステムを混ぜる。分離ツールの残りを模す）、
雑音、飽和、短い残響。にじみに CD 曲のステムを使う場合は評価用のモデルに限る（製品のモデルには権利の明確な音だけを使う。R3）。
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, fftconvolve, lfilter, resample_poly

from .features import FeatureConfig, frame_targets, log_mel
from .labels import GM_DRUM_MAP, Hit, load_hits_midi

CLASSES5: tuple[str, ...] = ("kick", "snare", "hihat", "tom", "cymbal")
AUDIO_EXT = (".wav", ".flac", ".aif", ".aiff", ".ogg")

# E-GMD の MIDI のノート番号 → 種類。E-GMD の MIDI は、キットのパッドが鳴らす音に合わせてノート番号を書き換えてある
# （2026-12-18、全 45,537 本の MIDI で確認）。GM ドラムマップに無い 2 つを足す（ほかの道具が使う `GM_DRUM_MAP` は変えない）:
# - 54（タンバリン）: ハイハットのパッドがタンバリンを鳴らすキット（Compact Lite (w/ Tambourine HH) と Dark Hybrid）は、ハイハットの打を
#   全部 54 で書く（Deep Daft は、開いたハイハットだけ）。読まないと、この 2 キットの曲はハイハットの正解が 1 打も無い（1,598 本）
# - 56（カウベル）: 5 キットで、タムのパッドがカウベルを鳴らす
# 論文の打の分け方（Table 2）に合わせて、タンバリンはハイハット、カウベルはライドのベルと同じ側（シンバル）に数える。
EGMD_NOTE_MAP: dict[int, str] = {**GM_DRUM_MAP, 54: "hihat", 56: "cymbal"}


@dataclass
class Track:
    audio: Path
    midi: Path
    split: str
    duration: float
    kit: str
    style: str
    offset: float = 0.0  # 音が MIDI より遅れている秒数（`label_offsets.csv`。打点に足すと音に合う）
    key: str = ""  # CSV の midi_filename（ずれの一覧の見出し）
    offset_note: str = ""  # 正解の時刻が確かでないので、学習と採点に使わない理由（`check_offsets`。使うものは空）


OFFSETS_CSV = "label_offsets.csv"  # `egmd_offsets.py` が書く、ファイルごとのずれの一覧（E-GMD の CSV と同じフォルダ）

# ずれの一覧の突き合わせ（`check_offsets`）
OFFSET_EDGE_SEC = 0.240  # ずれを探す範囲（±250 ms）の端から 10 ms 以内。本当のずれは範囲の外かもしれない
GROUP_TOL_SEC = 0.010  # 同じ録音のまとまりの中央値と、これより離れていたら食い違い（学習のラベルは 10 ms 刻み）
GROUP_MIN = 5  # まとまりの中で測れたもの（確かさが MIN_SHARPNESS 以上）がこれ未満なら、突き合わせない（自分の値を使う）
GROUP_AGREE = 0.8  # 測れたもののうち、中央値から GROUP_TOL_SEC 以内に入るものがこの割合に満たなければ、まとまりの中で値が割れている


def recording_group(key: str) -> tuple[str, str]:
    """E-GMD の midi_filename → （演奏、録音のまとまり）。ファイル名に「_キット番号」が無ければ (名前, "")。

    演奏は、末尾の「_キット番号」を外した名前（E-GMD は、同じ演奏を 43 のキットで録り直したもの）。録音のまとまりは、キット番号
    1〜44（35 キット）と 51〜58（8 キット）の 2 つ。正解とのずれは、同じ演奏・同じまとまりの中ではほぼ同じで（中央値から 2 ms 以内が 97%）、
    2 つのまとまりの間では、演奏の 1〜2 割で 5 ms 以上違う（2026-12-18、標本 193 演奏 × 43 キット。論文には書いていない。測った値から見たもの）。
    """
    m = re.match(r"^(.*)_(\d+)\.midi?$", key)
    if not m:
        return key, ""
    return m.group(1), ("51-58" if int(m.group(2)) >= 51 else "1-44")


def check_offsets(offsets: dict[str, tuple[float, float]]) -> dict[str, str]:
    """ずれの一覧（`read_offsets` の形）を同じ録音のまとまり（`recording_group`）の中で突き合わせ、midi_filename → 使わない理由を返す
    （使うものは空）。

    使わないもの: 測れていない（確かさ 0。音の長さの中の打が 5 未満か、読めなかった。E-GMD には、MIDI の打が全部音の終わりより後ろにある演奏がある）、確かさが `MIN_SHARPNESS` 未満（山がはっきりしない）、
    探す範囲の端（`OFFSET_EDGE_SEC` 以上）、まとまりの中で値が割れている（測れたもののうち、中央値の ±`GROUP_TOL_SEC` に入るものが
    `GROUP_AGREE` 未満。まとまりの全員を使わない）、まとまりの中央値から `GROUP_TOL_SEC` より離れている。
    測れたものが `GROUP_MIN` 本未満のまとまりは、突き合わせない。

    割れたまとまりを全員使わないのは、多数決で直せないことがあるから: 打が同じ間隔で並ぶフィルでは、1 周期ずらしても相関がほぼ同じ高さに
    なり、キットによって選ぶ山が分かれる（2026-12-18、test の 45_rock-indie_63_fill: 43 本中 32 本が +239 ms を選んだが、音を見ると
    正しいのは 0 ms だった）。
    """
    from .align import MIN_SHARPNESS

    groups: dict[tuple[str, str], list[str]] = {}
    for key in offsets:
        groups.setdefault(recording_group(key), []).append(key)
    notes: dict[str, str] = {}
    for keys in groups.values():
        vals = np.array([offsets[k][0] for k in keys if offsets[k][1] >= MIN_SHARPNESS])  # 端のものも、まとまりの値には数える
        checked = vals.size >= GROUP_MIN
        med = float(np.median(vals)) if checked else 0.0
        split = checked and float(np.mean(np.abs(vals - med) <= GROUP_TOL_SEC)) < GROUP_AGREE
        for k in keys:
            off, sharp = offsets[k]
            if sharp <= 0.0:
                notes[k] = "打が少なくて測れない"
            elif sharp < MIN_SHARPNESS:
                notes[k] = "山がはっきりしない"
            elif abs(off) >= OFFSET_EDGE_SEC:
                notes[k] = "探す範囲の端"
            elif split:
                notes[k] = "まとまりの中で値が割れている"
            elif checked and abs(off - med) > GROUP_TOL_SEC:
                notes[k] = "まとまりと食い違う"
            else:
                notes[k] = ""
    return notes


def find_index_csv(root: str | Path) -> Path:
    root = Path(root)
    csvs = [p for p in sorted(root.glob("*.csv")) + sorted(root.glob("*/*.csv")) if p.name != OFFSETS_CSV]
    if not csvs:
        raise FileNotFoundError(f"E-GMD の CSV が見つからない: {root}")
    return csvs[0]


def read_offsets(base: str | Path) -> dict[str, tuple[float, float]]:
    """`label_offsets.csv` を読む: midi_filename → (ずれ 秒, 確かさ)。無ければ空。"""
    path = Path(base) / OFFSETS_CSV
    out: dict[str, tuple[float, float]] = {}
    if not path.exists():
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                out[row["midi_filename"]] = (float(row["offset_ms"]) / 1000.0, float(row["sharpness"]))
            except (KeyError, ValueError):
                continue
    return out


def read_index(root: str | Path, use_offsets: bool = True) -> list[Track]:
    """`e-gmd-v1.0.0.csv` を読み、音声と MIDI の両方があるものだけ返す。

    同じフォルダに `label_offsets.csv`（`egmd_offsets.py` が書く）があれば、ファイルごとの正解のずれを `Track.offset` に入れる
    （確かさが `align.MIN_SHARPNESS` 未満のものは 0）。打点は `track_hits` で読むと、ずれを直した時刻になる。
    `Track.offset_note` には、正解の時刻が確かでないので学習と採点に使わない理由を入れる（`check_offsets`。一覧に無いトラックは空）。
    理由は `use_offsets=False` でも入れる（直さずに比べるときも、同じトラックを使うため）。
    """
    from .align import MIN_SHARPNESS

    csv_path = find_index_csv(root)
    base = csv_path.parent
    measured = read_offsets(base)
    notes = check_offsets(measured)
    offsets = measured if use_offsets else {}
    tracks: list[Track] = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            a, m = row.get("audio_filename") or "", row.get("midi_filename") or ""
            if not a or not m:
                continue
            ap, mp = base / a, base / m
            if not ap.exists() or not mp.exists():
                continue
            try:
                dur = float(row.get("duration") or 0.0)
            except ValueError:
                dur = 0.0
            off, sharp = offsets.get(m, (0.0, 0.0))
            tracks.append(Track(ap, mp, row.get("split", "train") or "train", dur, row.get("kit_name", ""), row.get("style", ""),
                                off if sharp >= MIN_SHARPNESS else 0.0, m, notes.get(m, "")))
    return tracks


def track_hits(tr: Track) -> list[Hit]:
    """トラックの正解の打点（MIDI。`EGMD_NOTE_MAP` で読む）。`Track.offset` があれば、その分だけ時刻を直す（音に合う時刻になる）。

    ファイルの最初の打は、MIDI の時刻のまま鳴っているので、動かさない。そこから 100 ms までの打には、ずれの一部だけを足す
    （`align.shifted_time`。2026-12-20 から）。
    """
    hits = load_hits_midi(tr.midi, note_map=EGMD_NOTE_MAP)
    if tr.offset:
        from .align import shift_hits

        hits = shift_hits(hits, tr.offset)
    return hits


def load_audio(path: str | Path, sr_target: int, start_sec: float = 0.0, dur_sec: float | None = None) -> np.ndarray:
    """ファイルの一部だけを読み、モノラルにして `sr_target` に間引く。"""
    info = sf.info(str(path))
    sr = info.samplerate
    start = int(start_sec * sr)
    frames = -1 if dur_sec is None else int(dur_sec * sr)
    x, _ = sf.read(str(path), start=start, frames=frames, dtype="float32", always_2d=True)
    x = x.mean(axis=1)
    if sr != sr_target:
        g = gcd(sr, sr_target)
        x = resample_poly(x, sr_target // g, sr // g).astype(np.float32)
    return x


# 評価の道具（run_eval.py）が曲フォルダに書き出す音声の名前の頭。どれもドラムの音を含むので、
# パート別ステムやにじみ用の音として拾わない（nmfd_kick.wav は名前が「_kick」で終わり、nmfd_residual.wav・synthkit_*.wav は
# ドラム系の名前を含まない）。run_eval.py に書き出しを足したら、ここにも足す。
TOOL_OUTPUT_PREFIXES = ("rerender", "original_cut", "nmfd_", "synthkit_", "kit_parts_audition")


def is_tool_output(path: str | Path) -> bool:
    """評価の道具が書き出した音声か（聞き比べ用の WAV、NMFD のパートと残差、合成キットの音）。"""
    return Path(path).name.lower().startswith(TOOL_OUTPUT_PREFIXES)


def collect_bleed_files(folder: str | Path) -> list[Path]:
    """にじみ用の音声（ドラム以外のステム）。ドラム系の名前、評価で作った WAV、`--save-kit` で保存したキットの中身は除く。"""
    skip = ("drum", "ドラム", "キック", "スネア", "ハイハット", "シンバル", "タム", "kick", "snare", "hihat", "cymbal", "tom",
            "rerender", "original_cut", "audition")
    folder = Path(folder)
    kit_dirs = {p.parent for p in folder.rglob("kit.json")}  # 保存したキット（切り出したドラムの音。<種類>/layerN_rrM.wav）
    out = []
    for p in sorted(folder.rglob("*")):
        if p.suffix.lower() not in AUDIO_EXT or any(k in p.stem.lower() for k in skip) or is_tool_output(p):
            continue
        if any(d in p.parents for d in kit_dirs):
            continue
        out.append(p)
    return out


def estimate_offset(x: np.ndarray, sr: int, hits: list[Hit], cfg: FeatureConfig, max_lag_sec: float = 0.1) -> float:
    """音声のエネルギーの立ち上がりと MIDI の打点の相互相関から、音声の遅れ（秒。正なら音声が遅い）を見積もる。確認用。"""
    from .baseline import BaselineConfig, spectrogram

    bcfg = BaselineConfig(n_fft=cfg.n_fft, hop=cfg.hop)
    _, t, mag = spectrogram(x, sr, bcfg)
    e = 10.0 * np.log10(np.sum(mag**2, axis=0) + 1e-8)
    rise = np.maximum(e - np.concatenate([e[:1], e[:-1]]), 0.0)
    train = np.zeros_like(rise)
    for h in hits:
        i = int(round(h.time * sr / cfg.hop))
        if 0 <= i < train.size:
            train[i] = 1.0
    max_lag = int(max_lag_sec * sr / cfg.hop)
    best, best_lag = -1.0, 0
    for lag in range(-max_lag, max_lag + 1):
        if lag >= 0:
            c = float(np.dot(rise[lag:], train[: train.size - lag]))
        else:
            c = float(np.dot(rise[: rise.size + lag], train[-lag:]))
        if c > best:
            best, best_lag = c, lag
    return best_lag * cfg.hop / sr


def augment(x: np.ndarray, sr: int, rng: np.random.Generator, bleed_files: list[Path] | None = None) -> np.ndarray:
    """学習用の増強（v6 まで）。入力はモノラル float32。v7 からは `drumeval.augment.augment_v7`（圧縮・リミッター・広い音量）。"""
    y = x.astype(np.float64)
    # 音量
    y *= 10 ** (rng.uniform(-12.0, 6.0) / 20)
    # EQ: 低域か高域を落とす（分離や録音の違い）。カットオフはナイキスト周波数の内側に収める
    if rng.random() < 0.5:
        nyq = sr / 2
        if rng.random() < 0.5:
            fc = rng.uniform(6000.0, min(12000.0, 0.9 * nyq))  # 3 kHz まで下げるとハイハットの帯域が消えるので 6 kHz 以上
            b, a = butter(2, fc / nyq)
        else:
            fc = rng.uniform(30.0, 150.0)
            b, a = butter(2, fc / nyq, btype="high")
        y = lfilter(b, a, y)
    # にじみ: ドラム以外のステムを混ぜる
    if bleed_files and rng.random() < 0.5:
        path = bleed_files[int(rng.integers(len(bleed_files)))]
        try:
            info = sf.info(str(path))
            dur = y.size / sr
            start = rng.uniform(0.0, max(info.duration - dur, 0.0))
            b_ = load_audio(path, sr, start, dur)
            if b_.size < y.size:
                b_ = np.pad(b_, (0, y.size - b_.size))
            b_ = b_[: y.size].astype(np.float64)
            ry = np.sqrt(np.mean(y**2)) + 1e-9
            rb = np.sqrt(np.mean(b_**2)) + 1e-9
            snr_db = rng.uniform(6.0, 24.0)
            y = y + b_ * (ry / rb) * 10 ** (-snr_db / 20)
        except (RuntimeError, sf.LibsndfileError):  # 壊れたファイルは飛ばす
            pass
    # 雑音
    if rng.random() < 0.3:
        y = y + rng.standard_normal(y.size) * (np.sqrt(np.mean(y**2)) + 1e-9) * 10 ** (rng.uniform(-40.0, -25.0) / 20)
    # 飽和
    if rng.random() < 0.3:
        k = rng.uniform(1.0, 4.0)
        y = np.tanh(k * y) / k
    # 短い残響
    if rng.random() < 0.3:
        rt = rng.uniform(0.1, 0.5)
        n = int(rt * sr)
        ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / sr / rt)
        ir /= np.sqrt(np.sum(ir**2)) + 1e-9
        y = y + rng.uniform(0.1, 0.3) * fftconvolve(y, ir)[: y.size]
    peak = np.max(np.abs(y)) + 1e-9
    if peak > 1.0:
        y = y / peak
    return y.astype(np.float32)


AUGMENTERS = ("v6", "v7", "v7sep")  # 増強の版（`EGMDChunks` の `augmenter`、`train_transcriber.py --augment`）


class EGMDChunks:
    """E-GMD のトラックから、決まった長さの区間を切り出して (対数メル, 打点のフレーム) を返す。

    `torch.utils.data.Dataset` として使う（`__len__`／`__getitem__`）。各エポックの区間は `set_epoch` で変わる。
    """

    def __init__(self, tracks: list[Track], cfg: FeatureConfig, chunk_sec: float = 8.0, chunks_per_track: int = 2,
                 bleed_files: list[Path] | None = None, do_augment: bool = True, classes: tuple[str, ...] = CLASSES5, seed: int = 0,
                 synthetic_ratio: float = 0.0, augmenter: str = "v6", sample_kits: str | Path | None = None,
                 sample_kit_ratio: float = 0.0, sample_kit_names: list[str] | None = None):
        """`synthetic_ratio`: この割合で、E-GMD の区間の代わりに合成音（`drumeval.synth`、電子系のキックを含む）の区間を返す。

        `sample_kits`／`sample_kit_ratio`: この割合で、E-GMD の音の代わりに、そのトラックの演奏（MIDI）を、1 打ずつ録った生音のキット
        （`drumeval.samplekit`。フォルダは `sample_kits`）で鳴らした音を返す。`sample_kit_names` で、使うキットを絞れる（省略で全部）。

        `augmenter`: 増強の版。"v6" は `augment`（音量 −12〜+6 dB、EQ、にじみ、雑音、飽和、短い残響）、"v7" は `drumeval.augment.augment_v7`
        （それに、圧縮・リミッターと、最大値を −30〜+6 dBFS にそろえる）、"v7sep" は `drumeval.augment.augment_v7sep`（試し。半分の区間で、
        にじみの代わりに、分離の道具のまね。`bleed_files` が要る）。
        """
        if augmenter not in AUGMENTERS:
            raise ValueError(f"増強の版が分からない: {augmenter}（{'、'.join(AUGMENTERS)} のどれか）")
        if augmenter == "v7sep" and do_augment and not bleed_files:
            raise ValueError("増強 v7sep は、伴奏にする音（bleed_files）が要る")
        self.augmenter = augmenter
        self.sample_kits = Path(sample_kits) if sample_kits else None
        self.sample_kit_ratio = sample_kit_ratio if self.sample_kits else 0.0
        self.sample_kit_names: list[str] = []
        if self.sample_kit_ratio > 0:
            from .samplekit import kit_names

            found = kit_names(self.sample_kits)
            self.sample_kit_names = [k for k in found if sample_kit_names is None or k in sample_kit_names]
            if not self.sample_kit_names:
                raise ValueError(f"1 打ずつの音のキットが見つからない: {self.sample_kits}（<キット>/kick-0.wav … の形。見つかったキット: {found}）")
        self._kit_cache: dict = {}
        self.synthetic_ratio = synthetic_ratio
        self.tracks = tracks
        self.cfg = cfg
        self.chunk_sec = chunk_sec
        self.chunks_per_track = chunks_per_track
        self.bleed_files = bleed_files or []
        self.do_augment = do_augment
        self.classes = classes
        self.seed = seed
        self.epoch = 0
        self._hits_cache: dict[Path, list[Hit]] = {}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self.tracks) * self.chunks_per_track

    def hits_of(self, tr: Track) -> list[Hit]:
        if tr.midi not in self._hits_cache:
            self._hits_cache[tr.midi] = track_hits(tr)
        return self._hits_cache[tr.midi]

    def render_with_sample_kit(self, hits: list[Hit], start: float, n: int, rng: np.random.Generator) -> np.ndarray:
        """トラックの演奏を、生音のキットの音で鳴らす（`start` 秒から `n` サンプル）。

        半分は 1 つのキットで、半分はパートごとに別のキットから取って鳴らす。パートごとの音量も ±5 dB 揺らす（キットの中の釣り合い）。
        """
        from .samplekit import MAX_SAMPLE_SEC, PIECES, load_kit, render_hits

        def kit(name: str):
            if name not in self._kit_cache:
                self._kit_cache[name] = load_kit(self.sample_kits, name, self.cfg.sr)
            return self._kit_cache[name]

        names = self.sample_kit_names
        if rng.random() < 0.5:
            kits = kit(names[int(rng.integers(len(names)))])
        else:
            kits = {p: kit(names[int(rng.integers(len(names)))]) for p in PIECES}
        gains = {p: float(rng.uniform(-5.0, 5.0)) for p in PIECES}
        near = [h for h in hits if start - MAX_SAMPLE_SEC <= h.time < start + n / self.cfg.sr]  # 前の打の余韻も入れる
        return render_hits(kits, near, n, self.cfg.sr, start_sec=start, rng=rng, piece_gain_db=gains)

    def rng_of(self, i: int) -> np.random.Generator:
        """区間 i の乱数（区間の出どころ、位置、増強を決める）。種・エポック・番号の 3 つを、そのまま乱数の種にする。

        2026-12-23 までは、種 × 1,000,003 ＋ エポック × 7,919 ＋ 番号 だった。区間が 7,919 個より多いと（v6 は 16,000 個）、
        エポック e の i 番と、エポック e−1 の i＋7,919 番が、同じ乱数の並び ＝ 同じ増強の設定になる。
        """
        return np.random.default_rng([self.seed, self.epoch, i])

    def __getitem__(self, i: int):
        import torch

        rng = self.rng_of(i)
        n = int(self.chunk_sec * self.cfg.sr)
        source = rng.random() if self.synthetic_ratio > 0 or self.sample_kit_ratio > 0 else 1.0  # 区間の出どころ（合成／生音のキット／E-GMD）
        if source < self.synthetic_ratio:
            from .synth import random_pattern, render

            hits = random_pattern(rng, self.chunk_sec)
            x = render(hits, sr=self.cfg.sr, duration=self.chunk_sec, seed=int(rng.integers(1 << 30)), variation=float(rng.uniform(0.5, 1.0)))
            x = np.asarray(x, dtype=np.float32)[:n]
        else:
            tr = self.tracks[i % len(self.tracks)]
            dur = tr.duration or sf.info(str(tr.audio)).duration
            start = float(rng.uniform(0.0, max(dur - self.chunk_sec, 0.0)))
            if source < self.synthetic_ratio + self.sample_kit_ratio:
                x = self.render_with_sample_kit(self.hits_of(tr), start, n, rng)
            else:
                x = load_audio(tr.audio, self.cfg.sr, start, self.chunk_sec)
                x = np.pad(x, (0, max(n - x.size, 0)))[:n]
            hits = [Hit(h.time - start, h.cls, h.velocity) for h in self.hits_of(tr) if 0.0 <= h.time - start < self.chunk_sec]
        if self.do_augment:
            if self.augmenter == "v7":
                from .augment import augment_v7

                x = augment_v7(x, self.cfg.sr, rng, self.bleed_files)
            elif self.augmenter == "v7sep":
                from .augment import augment_v7sep

                x = augment_v7sep(x, self.cfg.sr, rng, self.bleed_files)
            else:
                x = augment(x, self.cfg.sr, rng, self.bleed_files)
        feat = log_mel(x, self.cfg)
        y = frame_targets(hits, feat.shape[0], self.cfg, self.classes)
        return torch.from_numpy(feat), torch.from_numpy(y)
