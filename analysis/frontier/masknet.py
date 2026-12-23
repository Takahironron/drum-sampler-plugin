#!/usr/bin/env python3
"""実験 5（2/3）: NMFD のマスクを仕上げる小さい網（PyTorch、CPU で学習できる大きさ）。

入力は `masknet_data.features` の 18 枚の表（混ざった音、NMFD のマスク、打点）。出すのは 6 つ（5 種類と残差）のマスクで、和は 1。
出力は「NMFD のマスクの対数 ＋ 網の答え」の softmax。最後の層を 0 で始めるので、学習の前は、NMFD と同じマスクになる。

    python frontier/masknet.py --fold 0 --minutes 15
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frontier.common import WORK  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402


class Block(nn.Module):
    """縦（周波数）と横（時間）の軽い畳み込み（depthwise）＋ 1×1。"""

    def __init__(self, ch: int, dilation: int = 1, groups: int = 4):
        super().__init__()
        self.dw = nn.Conv2d(ch, ch, (5, 5), padding=(2, 2 * dilation), dilation=(1, dilation), groups=ch)
        self.norm = nn.GroupNorm(groups, ch)
        self.pw1 = nn.Conv2d(ch, 2 * ch, 1)
        self.pw2 = nn.Conv2d(2 * ch, ch, 1)

    def forward(self, x):
        return x + self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))


class MaskNet(nn.Module):
    """周波数の側だけを 3 回半分にする U 字の網（時間はコマのまま）。"""

    def __init__(self, n_in: int = 18, ch: tuple[int, ...] = (24, 32, 48, 64), use_nmfd: bool = True):
        super().__init__()
        self.use_nmfd = use_nmfd
        self.pos = nn.Parameter(torch.zeros(1, 4, 80, 1))  # 帯域ごとの、学習する目印
        self.stem = nn.Conv2d(n_in + 4, ch[0], 1)
        self.enc = nn.ModuleList([nn.Sequential(Block(c), Block(c, 2)) for c in ch])
        self.down = nn.ModuleList([nn.Conv2d(a, b, (2, 1), stride=(2, 1)) for a, b in zip(ch[:-1], ch[1:])])
        self.mid = nn.Sequential(Block(ch[-1], 4), Block(ch[-1], 8))
        self.up = nn.ModuleList([nn.ConvTranspose2d(b, a, (2, 1), stride=(2, 1)) for a, b in zip(ch[:-1], ch[1:])])
        self.dec = nn.ModuleList([Block(c) for c in ch[:-1]])
        self.out = nn.Conv2d(ch[0], 6, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x):
        nm = (x[:, 2:8] - 1.0) * 3.45  # NMFD のマスクの対数
        inp = x if self.use_nmfd else torch.cat([x[:, :2], torch.zeros_like(x[:, 2:8]), x[:, 8:]], 1)
        h = self.stem(torch.cat([inp, self.pos.expand(x.shape[0], -1, -1, x.shape[-1])], 1))
        skips = []
        for i, e in enumerate(self.enc):
            h = e(h)
            if i < len(self.down):
                skips.append(h)
                h = self.down[i](h)
        h = self.mid(h)
        for i in reversed(range(len(self.down))):
            h = self.dec[i](self.up[i](h) + skips[i])
        y = self.out(h)
        return torch.log_softmax(y + nm if self.use_nmfd else y, 1)


def loss_fn(logm, a, b):
    """|M X − S|² の重みつき和（帯域ごとの表から。定数を除く）。a: [B, 帯域, コマ]、b: [B, 種類, 帯域, コマ]。"""
    m = logm.exp()
    return (m * m * a[:, None] - 2.0 * m * b).sum(1)


def load(fold: int, split: str):
    files = sorted((WORK / "masknet" / f"fold{fold}_{split}").glob("*.npz"))
    X, A, B = [], [], []
    for f in files:
        with np.load(f) as z:
            X.append(z["x"])
            A.append(z["a"])
            B.append(z["b"])
    T = min(x.shape[-1] for x in X)
    return (torch.from_numpy(np.stack([x[..., :T] for x in X])), torch.from_numpy(np.stack([x[..., :T] for x in A])),
            torch.from_numpy(np.stack([x[..., :T] for x in B])))


def evaluate(net, data, n: int = 48) -> tuple[float, float]:
    """(網の誤差, NMFD のままの誤差)。0 が完全、混ざった音のまま分けないと大きい。どちらも、理想のマスクとの差で書く。"""
    X, A, B = data
    net.eval()
    tot = np.zeros(3)
    with torch.no_grad():
        for i in range(0, min(n, X.shape[0]), 8):
            x, a, b = X[i : i + 8].float(), A[i : i + 8], B[i : i + 8]
            best = loss_fn(torch.log((b / (a[:, None] + 1e-9)).clamp(1e-6, 1.0)), a, b).mean()
            nm = torch.log_softmax((x[:, 2:8] - 1.0) * 3.45, 1)
            tot += np.array([loss_fn(net(x), a, b).mean() - best, loss_fn(nm, a, b).mean() - best, 1.0])
    net.train()
    return tot[0] / tot[2], tot[1] / tot[2]


def train(fold: int, minutes: float, use_nmfd: bool = True, seed: int = 0, frames: int = 256, batch: int = 12, lr: float = 3e-3,
          name: str | None = None):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    X, A, B = load(fold, "train")
    val = load(fold, "validation")
    net = MaskNet(use_nmfd=use_nmfd)
    print(f"fold {fold}: 学習 {X.shape[0]} 本、検証 {val[0].shape[0]} 本、重み {sum(p.numel() for p in net.parameters()):,} 個", flush=True)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    ema = {k: v.detach().clone() for k, v in net.state_dict().items()}
    t0, step, hist, run = time.time(), 0, [], 0.0
    limit = minutes * 60
    while True:
        frac = (time.time() - t0) / limit
        if frac >= 1.0:
            break
        for g in opt.param_groups:
            g["lr"] = lr * min(1.0, (step + 1) / 100) * (0.5 * (1 + np.cos(np.pi * frac)) + 0.02)
        i = rng.integers(X.shape[0], size=batch)
        t = rng.integers(X.shape[-1] - frames, size=batch)
        x = torch.stack([X[a, :, :, b : b + frames] for a, b in zip(i, t)]).float()
        a = torch.stack([A[p, :, q : q + frames] for p, q in zip(i, t)])
        b = torch.stack([B[p, :, :, q : q + frames] for p, q in zip(i, t)])
        loss = loss_fn(net(x), a, b).mean()
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for k, v in net.state_dict().items():
                ema[k].mul_(0.995).add_(v, alpha=0.005) if v.dtype.is_floating_point else ema[k].copy_(v)
        run = 0.98 * run + 0.02 * float(loss)
        step += 1
        if step % 200 == 0:
            now = {k: v.clone() for k, v in net.state_dict().items()}
            net.load_state_dict(ema)
            e, base = evaluate(net, val)
            net.load_state_dict(now)
            hist.append((step, float(e)))
            print(f"  {step:5d} 回 {time.time() - t0:5.0f} 秒  検証の誤差 {e:.4f}（NMFD のまま {base:.4f}、{100 * (1 - e / base):.1f}% 減）", flush=True)
    net.load_state_dict(ema)
    path = WORK / "masknet" / f"{name or 'net'}_fold{fold}.pt"
    torch.save({"state": net.state_dict(), "use_nmfd": use_nmfd, "hist": hist}, path)
    print(f"書き出した: {path}（{step} 回）")
    return net


def load_net(path: Path) -> MaskNet:
    z = torch.load(path, weights_only=True)
    net = MaskNet(use_nmfd=z["use_nmfd"])
    net.load_state_dict(z["state"])
    return net.eval()


def refine(x: np.ndarray, sr: int, hits, net: MaskNet, fine: bool = False, share: float = 0.0) -> tuple[dict[str, np.ndarray], dict]:
    """曲 1 本を分ける。`fine` なら、NMFD の周波数の細かい形を残し、帯域ごとの割合だけを網の答えに合わせる。返り値: (パートの音, 確からしさの材料)。"""
    from drumeval.nmfd import compute_masks, config_for, parts_for_hits

    from .kits import masks_to_parts
    from .masknet_data import BAND, CLASSES, HOP, N_BANDS, N_FFT, SR, band_sum, features

    assert sr == SR
    cfg = config_for(sr)
    assert cfg.n_fft == N_FFT and cfg.hop == HOP
    X, masks, names = compute_masks(x, sr, hits, cfg, parts_for_hits(hits))
    f = features(X, masks, names, hits)
    with torch.no_grad():
        m = net(torch.from_numpy(f)[None]).exp()[0].numpy().astype(np.float64)
    if fine:
        P = np.abs(X) ** 2
        E = band_sum(P) + 1e-20
        full = np.zeros((6,) + X.shape)
        for k, n in enumerate(names):
            c = CLASSES.index(n)
            r = m[c] / np.maximum(band_sum(masks[k] * P) / E, 1e-3)
            full[c] = masks[k] * r[BAND]
        for c in range(6):
            if CLASSES[c] not in names:
                full[c] = m[c][BAND]
        full /= full.sum(axis=0, keepdims=True) + 1e-20
    else:
        # 帯域の中心の間を直線でつなぐ
        cen = np.array([np.mean(np.flatnonzero(BAND == b)) for b in range(N_BANDS)])
        k = np.arange(X.shape[0])
        hi = np.clip(np.searchsorted(cen, k), 1, N_BANDS - 1)
        w = np.clip((k - cen[hi - 1]) / (cen[hi] - cen[hi - 1]), 0.0, 1.0)[None, :, None]
        full = m[:, hi - 1] * (1 - w) + m[:, hi] * w
    keep = [i for i, c in enumerate(CLASSES) if c in names]  # 打の無い種類は、残差に足す（製品の NMFD と同じ種類だけを返す）
    full[-1] += sum((full[i] for i in range(5) if i not in keep), np.zeros_like(full[0]))
    return masks_to_parts(X, full[keep], [CLASSES[i] for i in keep], cfg, x.size, share)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--minutes", type=float, default=15.0)
    ap.add_argument("--no-nmfd", action="store_true", help="NMFD のマスクを入力に使わない（どれだけ効いているかを見る）")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    train(a.fold, a.minutes, use_nmfd=not a.no_nmfd, name=a.name)
