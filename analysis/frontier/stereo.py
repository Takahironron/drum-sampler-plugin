"""ステレオの再現の、共通の道具（実験用）。

いまの解析は、左右の平均から始まる。ここでは、採譜・パート分け・キットの選び方・強さは、いまのまま（左右の平均で計算したもの）使い、同じマスクを
左の音と右の音に掛けて、キットの同じ席の音を、左右の 2 本で切り出す。マスクを掛けるのも切り出すのも足し算と掛け算だけなので、できた左右の音の平均は、
いまのモノラルの音と同じになる（音の選ばれ方も、大きさも変わらない）。
"""

from __future__ import annotations

import numpy as np

from drumeval.extract import Kit, Layer, cut_segments_from_parts
from drumeval.labels import COARSE_CLASSES, Hit, to_coarse
from drumeval.nmfd import NMFDConfig, _component_powers, _istft, _stft, compute_masks, config_for, initialize, parts_for_hits, update

from .earrender import base_class
from .energy import lift
from .kits import masks_to_parts
from .notes import render_notes
from .percept import EarConfig, _smooth, excitation, reference_gain, specific_loudness, temporal_window

GAP_SEC = 0.25
TRY_DB = (-12.0, -6.0, -3.0, -1.5, -0.75, 0.75, 1.5, 3.0, 6.0)


def joined(X: np.ndarray, sr: int) -> np.ndarray:
    """左の後ろに、間を空けて、右をつなぐ。"""
    return np.concatenate([X[:, 0], np.zeros(int(GAP_SEC * sr)), X[:, 1]])


def note_sounds(hits: list[Hit], kit: Kit, dur: float) -> dict[str, np.ndarray]:
    """ノートごとの音（全部を足すと `render_notes` と同じ）。止め合いは、ほかのノートの打も見るので、ほかの音を無音に替えて鳴らす。"""
    out = {}
    for n in kit.parts:
        parts = {m: layers if m == n else [Layer(l.vel_lo, l.vel_hi, [np.zeros_like(a) for a in l.samples], l.source_times, l.peaks_db, l.features, l.confidences)
                                           for l in layers] for m, layers in kit.parts.items()}
        out[n] = render_notes(hits, Kit(kit.sr, parts, kit.feat_norm, kit.level_range), dur)
    return out


def fit_gains(X: np.ndarray, sounds: dict[str, np.ndarray], sr: int, group=base_class, rounds: int = 3) -> dict[str, tuple[float, float]]:
    """グループ（種類か、ノート）ごとの、左右の倍率（振幅）。左右のそれぞれで、聞こえの差が減るように 1 つずつ動かす。"""
    cfg = EarConfig()
    ref = reference_gain(joined(X, sr), sr, cfg)
    pow_of = lambda x: temporal_window(excitation(x, sr, cfg) * ref, cfg)  # noqa: E731
    loud = lambda e: _smooth(specific_loudness(e, sr, cfg), cfg.smooth_sec, cfg)[:, ::3]  # noqa: E731  （15 ms ごとに比べる）
    names = list(dict.fromkeys(group(n) for n in sounds))
    E = {g: pow_of(sum(y for n, y in sounds.items() if group(n) == g)) for g in names}
    out = {}
    for ch in range(2):
        target = loud(pow_of(X[:, ch]))
        g = dict.fromkeys(names, 1.0)  # パワーの倍率
        total = sum(E.values())
        best = np.abs(loud(total) - target).sum()
        for _ in range(rounds):
            before = best
            for n in names:
                rest, start = total - g[n] * E[n], g[n]
                for db in TRY_DB:
                    v = float(np.clip(start * 10 ** (db / 10), 1e-3, 16.0))
                    d = np.abs(loud(np.maximum(rest + v * E[n], 0.0)) - target).sum()
                    if d < best * (1 - 1e-5):
                        best, g[n] = d, v
                total = rest + g[n] * E[n]
            if best > before * (1 - 1e-3):
                break
        for n in names:
            out.setdefault(n, []).append(float(np.sqrt(g[n])))
    return {n: (v[0], v[1]) for n, v in out.items()}


def pan_and_gain(left: float, right: float) -> tuple[float, float]:
    """左右の倍率 → ミキサーの定位（−1〜1）と音量（dB）。`mixer.pan_gains` の逆。"""
    return float(np.arctan2(right, left) / (np.pi / 4) - 1.0), float(10 * np.log10((left**2 + right**2) / 2 + 1e-12))


def stereo_kits(kit: Kit, sides: list[dict[str, np.ndarray]], hits: list[Hit], sr: int) -> list[Kit]:
    """キットの同じ席の音を、左の音と右の音から切り出したキット（音を選ぶための大きさは、モノラルのまま）。

    音の入れ替え（`exp8_select.choose`）は、入れた音を席の大きさに合わせてあるので、同じ倍率を左右にも掛ける（左右の平均 ＝ モノラルの音）。
    """
    classes = {base_class(n) for n in kit.parts}
    cuts = [{(s.cls, round(s.time, 6)): s.audio for s in cut_segments_from_parts({c: (side[c], sr) for c in classes}, hits)} for side in sides]
    out = [{} for _ in sides]
    for n, layers in kit.parts.items():
        for o in out:
            o[n] = []
        for l in layers:
            audio = [[cut[base_class(n), round(t, 6)] for t in l.source_times] for cut in cuts]
            for i, mono in enumerate(l.samples):
                both = 0.5 * (audio[0][i] + audio[1][i])
                g = float(np.dot(both, mono) / (np.dot(both, both) + 1e-20)) if both.size == mono.size else 1.0
                if abs(g - 1.0) > 1e-9 and g > 0:
                    for a in audio:
                        a[i] = a[i] * g
            for o, a in zip(out, audio):
                o[n].append(Layer(l.vel_lo, l.vel_hi, a, l.source_times, l.peaks_db, l.features, l.confidences))
    return [Kit(kit.sr, o, kit.feat_norm, kit.level_range) for o in out]


def coarse_hits(raw: list[Hit], dur: float) -> list[Hit]:
    """パート分けに渡す打（粗い 5 種、時刻の順。`analyzer.analyze` と同じ）。"""
    return sorted((Hit(h.time, to_coarse(h.cls), None) for h in raw if 0.0 <= h.time < dur and to_coarse(h.cls) in COARSE_CLASSES), key=lambda h: h.time)


def split(X: np.ndarray, sr: int, raw: list[Hit], floor: float = 1.0) -> tuple[dict[str, np.ndarray], dict, list[dict[str, np.ndarray]]]:
    """ステレオの音 [サンプル, 2] と採譜した打 → (パートの音（モノラル。製品と同じ）, 確からしさの材料, 左右それぞれのパートの音)。

    `floor` は、左右の音の配り方（`energy.keep_energy` と同じ。1 なら、製品と同じ配り方のまま）。"""
    m = X.mean(axis=1)
    hits = coarse_hits(raw, m.size / sr)
    cfg = config_for(sr)
    Z, M, names = compute_masks(m, sr, hits, cfg, parts_for_hits(hits))
    parts, stats = masks_to_parts(Z, M, names, cfg, m.size)
    sides = []
    for k in range(2):
        S = _stft(X[:, k], cfg)[2]
        sides.append({c: _istft(S * q * lift(q, sr, cfg.n_fft, floor, axis=0), cfg, m.size) for c, q in zip(names, M) if c != "residual"})
    return parts, stats, sides


# ---- 左右の違いを、パート分けの手がかりに使う（実験 21） ----


def factorize(V: np.ndarray, freqs: np.ndarray, sr: int, hits: list[Hit], cfg: NMFDConfig, parts: tuple[str, ...]) -> np.ndarray:
    """`nmfd._factorize` と同じ分解（窓の外を縛る形）を、与えられた `V` で行い、成分ごとの Wiener マスク [K, 行, T] を返す。"""
    W, H, windows = initialize(V, hits, sr / cfg.hop, cfg, parts, freqs)
    H_mask = np.ones_like(H)
    H_mask[: len(parts)] = cfg.off_onset
    for k, wins in enumerate(windows):
        for lo, _, hi in wins:
            H_mask[k, lo:hi] = 1.0
    W_mask = np.ones((W.shape[0], W.shape[1], 1))
    for k, cls in enumerate(parts):
        W_mask[k, freqs < dict(cfg.template_low_cut_hz).get(cls, 0.0), 0] = 0.0
    W = W * W_mask
    W /= W.sum(axis=(1, 2), keepdims=True) + 1e-12
    for _ in range(cfg.iterations):
        W, H = update(V, W, H, cfg, H_mask, len(parts), W_mask)
    comps = np.stack(list(_component_powers(W, H, cfg)))
    total = comps.sum(axis=0)
    tiny = total < 1e-20
    masks = comps / np.where(tiny, 1.0, total)[None]
    masks[:, tiny] = 1.0 / comps.shape[0]
    return masks


def multichannel_wiener(Y: np.ndarray, Z: np.ndarray, rounds: int = 1, block: int = 64) -> np.ndarray:
    """分けた音の見積もり `Y` [K, F, T, 2] を、成分ごとの左右の広がり（帯域ごとの 2×2 の共分散）を使って分け直す。`Z` [F, T, 2] は元の音。

    局所ガウス模型の EM（Duong, Vincent, Gribonval 2010 の形。前後の値の決め方は、分離でよく使われる norbert の `wiener` と同じ考え方）。
    定位の違う 2 つの音が同じ時刻・同じ帯域に重なっていても、左右の混ざり方の違いで分けられる。
    """
    out = np.empty_like(Y)
    for a in range(0, Z.shape[0], block):
        z, y = Z[a : a + block], Y[:, a : a + block]
        eps = 1e-10 + 1e-6 * float(np.mean(np.abs(z) ** 2))
        for _ in range(rounds):
            v = np.mean(np.abs(y) ** 2, axis=-1)  # [K, F, T]
            R = np.einsum("kfta,kftb->kfab", y, y.conj()) / (v.sum(axis=2)[..., None, None] + eps)  # [K, F, 2, 2]
            C = np.einsum("kft,kfab->ftab", v, R)
            C[..., 0, 0] += eps
            C[..., 1, 1] += eps
            det = C[..., 0, 0] * C[..., 1, 1] - C[..., 0, 1] * C[..., 1, 0]
            w0 = (C[..., 1, 1] * z[..., 0] - C[..., 0, 1] * z[..., 1]) / det  # C⁻¹ z
            w1 = (C[..., 0, 0] * z[..., 1] - C[..., 1, 0] * z[..., 0]) / det
            y = np.stack([v * (R[:, :, None, i, 0] * w0 + R[:, :, None, i, 1] * w1) for i in range(2)], axis=-1)
        out[:, a : a + block] = y
    return out


def separate_stereo(X: np.ndarray, sr: int, raw: list[Hit], views: str = "", wiener: int = 0) -> tuple[dict[str, np.ndarray], dict, list[dict[str, np.ndarray]]]:
    """`split` と同じ形の返り値。`views` は、一緒に分解する 2 枚のスペクトログラム（縦に並べ、活性は 1 つ。ひな形が、帯域ごとの 2 枚の比を覚える）。

    - ""   いまの分け方（左右の平均のマスクを、左右に同じように掛ける）
    - "LR" 左と右
    - "MS" 中央（左右の平均）と差（左右の差の半分）。脇の太鼓と、広がりのある音は、差の方では、真ん中のキックとスネアに隠されない
    `wiener` は、その後の `multichannel_wiener` の回数（0 なら、しない）。
    """
    if not views:
        return split(X, sr, raw)
    m = X.mean(axis=1)
    hits = coarse_hits(raw, m.size / sr)
    cfg, parts = config_for(sr), parts_for_hits(hits)
    names = [*parts, "residual"]
    two = np.stack([m, 0.5 * (X[:, 0] - X[:, 1])], axis=1) if views == "MS" else X
    f, _, A = _stft(two[:, 0], cfg)
    Z = np.stack([A, _stft(two[:, 1], cfg)[2]], axis=-1)
    M = factorize(np.concatenate([np.abs(Z[..., 0]), np.abs(Z[..., 1])]) + 1e-8, np.tile(f * sr, 2), sr, hits, cfg, parts)
    Y = np.stack([M[:, : len(f)], M[:, len(f) :]], axis=-1) * Z[None]
    if wiener:
        Y = multichannel_wiener(Y, Z, wiener)
    # 確からしさの材料（`kits.masks_to_parts` と同じ考え方: 取り出した音のパワーと、そのパートの取り分 ＝ パワー ÷ マスク）
    p = np.sum(np.abs(Y) ** 2, axis=-1)
    mask = np.clip(np.sqrt(p / np.maximum(np.sum(np.abs(Z) ** 2, axis=-1), 1e-20)), 1e-3, 1.0)
    stats = {"hop": cfg.hop, "kept": {n: q.sum(axis=0) for n, q in zip(names, p)}, "claimed": {n: (q / k).sum(axis=0) for n, q, k in zip(names, p, mask)}}
    out = [{n: _istft(y[..., k], cfg, m.size) for n, y in zip(names, Y) if n != "residual"} for k in range(2)]
    if views == "MS":
        out = [{n: out[0][n] + g * out[1][n] for n in parts} for g in (1.0, -1.0)]
    return {n: 0.5 * (out[0][n] + out[1][n]) for n in parts}, stats, out
