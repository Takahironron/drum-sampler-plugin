"""1 打ずつ録った音のキットで、打点（MIDI）を鳴らす。採譜モデルの学習に足す、生音のキットの材料（v7 から）。

E-GMD の音は、電子ドラム（Roland TD-17）の 43 キットだけ。生音のキットのシンバルやタムを、v6 は、ほとんど拾えない（StemGMD の標本で、
シンバルの再現率が 0.02〜0.08。2026-12-23 の記録）。StemGMD（CC BY 4.0）の本体は 210 GB あるが、同じ配布物に、10 キット × 9 パート ×
強さ 10 段の「1 打ずつの音」（`StemGMD_single_hits.zip`、0.2 GB）がある。それで E-GMD の演奏（MIDI）を鳴らせば、生音のキットの
学習データを、いくらでも作れる（正解の時刻は、鳴らした時刻そのもの）。

    data/stemgmd_single_hits/StemGMD_single_hits/<キット>/<パート>-<0〜9>.wav    （0 が強い打、9 が弱い打）

- 取ってくるのは `analysis/fetch_stemgmd_single_hits.py`。出典の表示: Mezza, Giampiccolo, Bernardini, Sarti (2024) "Toward Deep Drum Source
  Separation", Pattern Recognition Letters。https://zenodo.org/records/7882857 （CC BY 4.0）。
- 音は、学習データにだけ使う。切り出して製品（内蔵の音）に入れない（元は Logic Pro X のキットの音。`docs/phase0/ライセンス一覧.md` の注 7）。
- ファイルの頭には、0〜35 ms の無音（きっちり 0）が付いている。読むときに、0 でない最初のサンプルを、打の時刻に合わせる。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import gcd
from pathlib import Path

import numpy as np

from .labels import Hit

PIECES = ("kick", "snare", "hihat_closed", "hihat_open", "hi_tom", "mid_tom", "low_tom", "crash_left", "ride")
N_LAYERS = 10
LAYER_VELOCITIES = np.linspace(127.0, 30.0, N_LAYERS)  # 配布物の説明は「30 から 127 の 10 段」。等間隔と見る
VELOCITY_EXPONENT = 1.5  # 段の間と、いちばん弱い段より下の強さは、(強さの比)^1.5 で音量を付ける（段ごとの最大値の傾きに近い値）
MAX_SAMPLE_SEC = 8.0  # シンバルの余韻は、ここで切る（50 ms で消す）
CHOKE_SEC = 0.030  # 閉じたハイハットが、鳴っている開いたハイハットを消す長さ

# 細かい種類（`labels.FINE_TO_COARSE` の名前）→ StemGMD の 9 パート
FINE_TO_PIECE: dict[str, str] = {
    "kick": "kick",
    "snare": "snare", "snare_rim": "snare", "snare_sidestick": "snare",
    "hihat": "hihat_closed", "hihat_closed": "hihat_closed", "hihat_pedal": "hihat_closed", "hihat_open": "hihat_open",
    # タムは 3 つ。E-GMD のキット（TD-17）は、タム 1 ＝ ノート 48（皮）と 50（リム）、タム 2 ＝ 45 と 47、タム 3 ＝ 43 と 58。
    # `labels.GM_DRUM_MAP` の名前では、48 と 47 が同じ tom_mid になる。皮の打（48）の方が、リムの打（47）よりずっと多いので、
    # tom_mid は高いタムで鳴らす（こうすると、タム 1・2・3 が、高・中・低に分かれる）
    "tom": "mid_tom", "tom_high": "hi_tom", "tom_mid": "hi_tom", "tom_low": "mid_tom", "tom_floor": "low_tom",
    "crash": "crash_left", "china": "crash_left", "splash": "crash_left",
    # 細かい種類の無い「cymbal」は、E-GMD のカウベル（タムのパッドが鳴らす。`egmd.EGMD_NOTE_MAP` の 56）。続けて叩かれるので、ライドで鳴らす
    "cymbal": "ride", "ride": "ride", "ride_bell": "ride",
}


@dataclass
class SampleKit:
    """1 キット分の音。`samples[パート][段]` は、モノラル（`sr`）。段 0 が強い打。"""

    name: str
    sr: int
    samples: dict[str, list[np.ndarray]] = field(default_factory=dict)


def kit_names(folder: str | Path) -> list[str]:
    """フォルダの中のキットの名前（9 パート × 10 段がそろっているものだけ）。フォルダが無ければ、空。"""
    root = find_root(folder)
    if not root.is_dir():
        return []
    return sorted(d.name for d in root.iterdir()
                  if d.is_dir() and all((d / f"{p}-{i}.wav").exists() for p in PIECES for i in range(N_LAYERS)))


def find_root(folder: str | Path) -> Path:
    """`<キット>/kick-0.wav` が並ぶフォルダを返す（zip を展開したままの `StemGMD_single_hits/` が 1 段はさまっていてもよい）。"""
    root = Path(folder)
    inner = root / "StemGMD_single_hits"
    return inner if inner.is_dir() else root


def _load_sample(path: Path, sr: int) -> np.ndarray:
    import soundfile as sf
    from scipy.signal import resample_poly

    x, sr_in = sf.read(str(path), dtype="float64", always_2d=True)
    m = x.mean(axis=1)
    nz = np.nonzero(m)[0]
    if nz.size == 0:
        return np.zeros(1, dtype=np.float32)
    m = m[nz[0]:]  # 頭の無音（きっちり 0）を落とす ＝ 0 でない最初のサンプルが、打の時刻
    if sr_in != sr:
        g = gcd(int(sr), int(sr_in))
        m = resample_poly(m, sr // g, sr_in // g)
    peak = float(np.max(np.abs(m)))
    loud = np.nonzero(np.abs(m) > peak * 10.0 ** (-70.0 / 20.0))[0]  # 終わりの無音（最大値より 70 dB 下）を落とす
    n = min(int(loud[-1]) + 1 if loud.size else 1, int(MAX_SAMPLE_SEC * sr))
    m = m[:n].copy()
    fade = min(int(0.050 * sr), n)
    m[n - fade:] *= np.linspace(1.0, 0.0, fade)
    return m.astype(np.float32)


def load_kit(folder: str | Path, name: str, sr: int) -> SampleKit:
    root = find_root(folder) / name
    return SampleKit(name, sr, {p: [_load_sample(root / f"{p}-{i}.wav", sr) for i in range(N_LAYERS)] for p in PIECES})


def layer_and_gain(velocity: float) -> tuple[int, float]:
    """強さ（1〜127）から、使う段と、その音に掛ける倍率。"""
    v = float(min(max(velocity, 1.0), 127.0))
    i = int(np.argmin(np.abs(LAYER_VELOCITIES - v)))
    return i, float((v / LAYER_VELOCITIES[i]) ** VELOCITY_EXPONENT)


def render_hits(kits: dict[str, SampleKit] | SampleKit, hits: list[Hit], n_samples: int, sr: int, start_sec: float = 0.0,
                rng: np.random.Generator | None = None, piece_gain_db: dict[str, float] | None = None) -> np.ndarray:
    """打点を、キットの音で鳴らす。返すのは、`start_sec` から `n_samples` サンプルのモノラル（float32）。

    - `kits`: 1 つのキットか、パートごとのキット（`{パート: SampleKit}`。別々のキットから 1 つずつ取って混ぜてもよい）。
    - `start_sec` より前の打も渡す（余韻が、区間に掛かる）。区間の外の分は、切り落とす。
    - `rng` を渡すと、打ごとに、音量を ±1.5 dB 揺らし、3 回に 1 回は隣の段の音を使う（同じ音の繰り返しを減らす）。
    - `piece_gain_db`: パートごとの音量（dB）。キットの中の釣り合いを変える。
    - 閉じたハイハット（ペダルも）は、鳴っている開いたハイハットを `CHOKE_SEC` で消す。
    - 知らない種類の打は、鳴らさない。強さが無い打（0 か None）は、100 として鳴らす。
    """
    out = np.zeros(n_samples, dtype=np.float64)
    ordered = sorted(hits, key=lambda h: h.time)
    closed = np.array([h.time for h in ordered if FINE_TO_PIECE.get(h.cls) == "hihat_closed"], dtype=np.float64)
    n_fade = max(int(CHOKE_SEC * sr), 1)
    for h in ordered:
        piece = FINE_TO_PIECE.get(h.cls)
        if piece is None:
            continue
        kit = kits[piece] if isinstance(kits, dict) else kits
        layer, gain = layer_and_gain(h.velocity if h.velocity else 100.0)
        if rng is not None:
            gain *= 10.0 ** (float(rng.uniform(-1.5, 1.5)) / 20.0)
            if rng.random() < 1.0 / 3.0:
                layer = int(min(max(layer + (1 if rng.random() < 0.5 else -1), 0), N_LAYERS - 1))
        if piece_gain_db:
            gain *= 10.0 ** (piece_gain_db.get(piece, 0.0) / 20.0)
        s = kit.samples[piece][layer]
        at = int(round((h.time - start_sec) * sr))
        lo, hi = max(at, 0), min(at + s.size, n_samples)
        if hi <= lo:
            continue
        seg = gain * s[lo - at: hi - at].astype(np.float64)
        if piece == "hihat_open":
            k = int(np.searchsorted(closed, h.time + 1e-4))  # この打より後の、最初の閉じた打
            if k < closed.size:
                c = int(round((closed[k] - start_sec) * sr)) - lo  # 消し始める位置（seg の中。負なら、区間の前から消え始めている）
                seg *= np.clip(1.0 - (np.arange(seg.size) - c) / n_fade, 0.0, 1.0)
        out[lo:hi] += seg
    return out.astype(np.float32)
