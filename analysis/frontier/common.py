"""実験の土台: 曲（クラウドの標本）の読み込みと、いまの解析の結果の作り置き、並列の実行。

標本は `fetch_stemgmd_sample.py`（本当のパート別録音つき）と `fetch_egmd_sample.py`（正解の MIDI）で取ったもの。
置き場は環境変数 `FRONTIER_DATA`（中に `stemgmd_stems/`、`egmd_stems/`）、作り置きは `FRONTIER_WORK`。
どちらもリポジトリの外に置く（コミットしない）。
"""

from __future__ import annotations

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_k, "1")  # 曲ごとに並列に回すので、1 本の中では並列にしない

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from drumeval.labels import COARSE_CLASSES, Hit, load_hits, to_coarse  # noqa: E402
from drumeval.stems import find_stem, read_label_offset, read_start_override, truth_hits_in_window  # noqa: E402

DATA = Path(os.environ.get("FRONTIER_DATA", "data"))
WORK = Path(os.environ.get("FRONTIER_WORK", "data/frontier_work"))


@dataclass
class Song:
    id: str
    corpus: str  # "stemgmd" か "egmd"
    dir: Path
    x: np.ndarray
    sr: int
    truth: list[Hit]  # 正解の打点（粗い種類、強さは MIDI のまま）
    parts: dict[str, np.ndarray] = field(default_factory=dict)  # 本当のパート（StemGMD だけ）

    @property
    def duration(self) -> float:
        return self.x.size / self.sr


def list_song_dirs(corpora: tuple[str, ...] = ("stemgmd", "egmdci", "egmd")) -> list[tuple[str, Path]]:
    out = []
    for c in corpora:
        root = DATA / f"{c}_stems"
        if root.exists():
            out += [(c, d) for d in sorted(root.iterdir()) if d.is_dir() and find_stem(d) is not None]
    return out


def _read(path: Path) -> tuple[np.ndarray, int]:
    import soundfile as sf

    a, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return a.mean(axis=1), sr


def load_song(corpus: str, d: Path, max_seconds: float = 60.0) -> Song:
    """`run_eval.py` と同じ区間（start.txt から `max_seconds` 秒まで）と、同じ正解の読み方。"""
    x, sr = _read(find_stem(d))
    start = read_start_override(d) or 0.0
    x = x[int(start * sr):][: int(max_seconds * sr)]
    truth_path = next(p for p in (d / "hits.csv", d / "hits.mid") if p.exists())
    truth = truth_hits_in_window(load_hits(truth_path), start, x.size / sr, read_label_offset(d))
    truth = sorted((Hit(h.time, to_coarse(h.cls), h.velocity) for h in truth if to_coarse(h.cls) in COARSE_CLASSES), key=lambda h: h.time)
    parts = {}
    if corpus == "stemgmd":
        for c in COARSE_CLASSES:
            f = d / f"{c}.wav"
            if f.exists():
                p, _ = _read(f)
                parts[c] = p[int(start * sr):][: x.size]
    return Song(d.name, corpus, d, x, sr, truth, parts)


def pmap(fn, items, workers: int = 4) -> list:
    items = list(items)
    if workers <= 1 or len(items) <= 1:
        return [fn(i) for i in items]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, items))


def base_path(mode: str, song_id: str) -> Path:
    return WORK / "base" / mode / f"{song_id}.pkl"


def base_analysis(song: Song, mode: str = "oracle", model: str | None = None):
    """いまの解析（`drumeval.analyzer.analyze`）の結果。`mode` は "oracle"（正解の打点）か、モデルの名前（"v6"）。作り置きがあれば読む。"""
    from drumeval.analyzer import analyze

    p = base_path(mode, song.id)
    if p.exists():
        return pickle.loads(p.read_bytes())
    if mode == "oracle":
        a = analyze(song.x, song.sr, hits=song.truth)
    else:
        a = analyze(song.x, song.sr, model=model or os.environ["FRONTIER_MODEL"])
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(pickle.dumps(a))
    return a


def match_rms(y: np.ndarray, x: np.ndarray) -> np.ndarray:
    n = min(x.size, y.size)
    return y * ((np.sqrt(np.mean(x[:n] ** 2)) + 1e-9) / (np.sqrt(np.mean(y[:n] ** 2)) + 1e-9))
