#!/usr/bin/env python3
"""E-GMD の正解のずれ: 自分たちの一覧（`label_offsets.csv`）と、公開の一覧を突き合わせる。

公開の一覧は「Label timing corrections for the Expanded Groove MIDI Dataset (E-GMD)」（Caio Della Libera、2026、CC BY 4.0。
https://zenodo.org/records/24662153 の `egmd-label-offsets.csv`、8.7 MB）。測り方が別（スペクトルの増え方と打点の列の相互相関 ±150 ms、
短いフィルは、同じ録音のまとまりのキットを足し合わせてから測る）なので、合えば、どちらも確からしい。

    python analysis/frontier/compare_offsets.py D:\\data\\e-gmd-v1.0.0 egmd-label-offsets.csv [--tol 10]

出すもの: 両方で使えるトラックの差、`--tol` ms より離れているもの、自分たちが「確かでない」として外したトラックのうち、公開の一覧に値のあるもの。
頭の打の決まり（ずれは、最初の打から 100 ms の間で、少しずつ全部になる。`drumeval.align.shifted_time`）は、公開の一覧には無い。
"""
import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import numpy as np  # noqa: E402

from drumeval.egmd import check_offsets, read_offsets  # noqa: E402

NO_VALUE = ("none", "unmeasured")


def read_public(path: Path) -> dict[str, tuple[float, str]]:
    """midi_filename → (ずれ 秒, 出どころ)。"""
    with open(path, newline="", encoding="utf-8") as f:
        return {r["midi_filename"]: (float(r["offset_ms"]) / 1000.0, r["source"]) for r in csv.DictReader(f)}


def report(own: dict[str, tuple[float, float]], public: dict[str, tuple[float, str]], tol_ms: float = 10.0) -> str:
    dropped = {k: why for k, why in check_offsets(own).items() if why}
    known = {k: v for k, (v, src) in public.items() if src not in NO_VALUE}
    both = [k for k in own if k in known and k not in dropped]
    d = np.array([(own[k][0] - known[k]) * 1000.0 for k in both])
    out = [f"自分たちの一覧 {len(own)} 本（うち、確かでないとして外すもの {len(dropped)} 本）。公開の一覧 {len(public)} 本（うち、値の無いもの {len(public) - len(known)} 本）。", ""]
    if d.size:
        bias = float(np.median(d))
        far = [k for k, v in zip(both, d) if abs(v - bias) > tol_ms]
        out += [f"両方で使える {len(both)} 本: 差（自分 − 公開）の中央 {bias:+.1f} ms、中央からの差の 95% が {np.percentile(np.abs(d - bias), 95):.1f} ms 以内、"
                f"{tol_ms:g} ms より離れているもの {len(far)} 本", ""]
        for k in sorted(far, key=lambda k: -abs(own[k][0] - known[k]))[:40]:
            out.append(f"  {k}  自分 {own[k][0] * 1000:+.1f}  公開 {known[k] * 1000:+.1f}（{public[k][1]}）")
    back = [k for k in dropped if k in known]
    near = [k for k in back if own[k][1] > 0 and abs(own[k][0] - known[k]) * 1000 <= tol_ms]
    out += ["", f"外した {len(dropped)} 本のうち、公開の一覧に値があるもの {len(back)} 本（うち、自分たちの値も {tol_ms:g} ms 以内で合うもの {len(near)} 本）。理由ごと:"]
    out += [f"  {n:5d} 本  {why}" for why, n in Counter(dropped[k] for k in back).most_common()]
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="E-GMD のフォルダ（label_offsets.csv がある所）")
    ap.add_argument("public", type=Path)
    ap.add_argument("--tol", type=float, default=10.0)
    a = ap.parse_args()
    own = read_offsets(a.root)
    if not own:
        print(f"{a.root} に label_offsets.csv が無い（先に egmd_offsets.py で測る）", file=sys.stderr)
        return 1
    print(report(own, read_public(a.public), a.tol))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
