"""学習した採譜モデルを、モデルの置き場（非公開のリポジトリ Takahironron/drum-sampler-models）に置く。学習した PC で走らせる::

    python analysis\\put_model.py crnn_egmd_v6

- 写すもの: `analysis/models/` の `<名前>.onnx` と `<名前>.json`（この 2 つは必須）、あれば `<名前>.best.pt`（最良のエポックの重み。
  続きの学習や微調整の初期値）と `<名前>.log.txt`（学習のログ）。
- 置き場のクローンは、このリポジトリの隣のフォルダ（`..\\drum-sampler-models`）。無ければ、最初にクローンする（非公開なので、GitHub の
  サインインを求められる）。
- 写す前に `git pull --ff-only`、写した後にコミットして push する。`--no-push` を付けると、コミットまで。
- 評価用に限るモデル（v1〜v5 と `crnn_ft_*`。CD 曲のステムを増強や微調整に使った）は、置かない。
- このリポジトリは公開なので、学習したモデルをここにはコミットしない（`analysis/models/.gitignore`）。置き場を、このリポジトリの中の
  フォルダにすることもできない。
- しきい値を選び直したら（`eval_egmd.py --write-thresholds`）、もう一度走らせる（PC とクラウドで、同じ設定を使うため）。

標準ライブラリだけで動く。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAIN_REPO = HERE.parent
DEFAULT_URL = "https://github.com/Takahironron/drum-sampler-models.git"
PUBLIC_REPO = "drum-sampler-plugin"  # このリポジトリ（公開）。置き場のクローンの origin がこれなら、置かない
REQUIRED = (".onnx", ".json")
OPTIONAL = (".best.pt", ".log.txt")
# CLAUDE.md の決まり: CD 曲のステムを増強や微調整に使ったモデル（v1〜v5、crnn_ft_*）は、評価用に限る
EVAL_ONLY = re.compile(r"^(crnn_egmd_v[1-5]([^0-9]|$)|crnn_ft_)")


def git(repo: Path, *args: str, quiet: bool = True) -> subprocess.CompletedProcess:
    """`quiet=False` は、git の出力をそのまま画面に出す（通信する操作。サインインを求める表示を隠さない）。"""
    cmd = ["git", "-C", str(repo), *args]
    if quiet:
        return subprocess.run(cmd, text=True, capture_output=True, encoding="utf-8", errors="replace")
    return subprocess.run(cmd)


def model_name(arg: str) -> str:
    """`crnn_egmd_v6`、`crnn_egmd_v6.onnx`、`analysis\\models\\crnn_egmd_v6.json` のどれでも、名前だけにする。"""
    name = Path(arg).name
    for suffix in (*REQUIRED, *OPTIONAL):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def describe(meta: dict) -> list[str]:
    """モデルの設定（json）から、置く前に目で確かめる項目を並べる。"""
    lines = [f"  学習の材料: {meta.get('trained_on', '（書いていない）')}"]
    if "bleed_dir" in meta:
        lines.append(f"  にじみ用の音声: {meta.get('bleed_files', '?')} 本（{meta['bleed_dir']}）")
    if "train_tracks" in meta:
        lines.append(f"  学習のトラック: {meta['train_tracks']} 本、エポック {meta.get('epochs', '?')}")
    # v7 から: 増強の版、対数メルの床、生音のキットで鳴らした区間（無い項目は、v6 までの形）
    recipe = [f"増強 {meta['augment']}"] if "augment" in meta else []
    if "log_scale" in (meta.get("features") or {}):
        recipe.append(f"対数メルの log_scale {float(meta['features']['log_scale']):g}")
    if meta.get("sample_kits"):
        recipe.append(f"生音のキット {len(meta['sample_kits'])} 種（{'、'.join(meta['sample_kits'])}）を、区間の {meta.get('sample_kit_ratio', '?')} に")
    if recipe:
        lines.append("  学習の条件: " + "、".join(recipe))
    if meta.get("init_from"):
        lines.append(f"  初期値: {meta['init_from']}")
    thr = meta.get("thresholds")
    if thr:
        lines.append("  しきい値: " + " ".join(f"{c} {float(v):g}" for c, v in thr.items()))
    chosen = meta.get("thresholds_chosen_on")
    if chosen:
        lines.append(f"  しきい値を選んだ所: {chosen.get('split', '?')} の分割の {chosen.get('tracks', '?')} 本、{chosen.get('date', '?')}。{chosen.get('rule', '')}")
    else:
        lines.append("  しきい値は、学習が選んだ値のまま（検証の分割で選び直していない。eval_egmd.py --write-thresholds）")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="学習した採譜モデルを、モデルの置き場（非公開のリポジトリ）に置く")
    ap.add_argument("name", help="モデルの名前。例: crnn_egmd_v6")
    ap.add_argument("--from", dest="src", default=str(HERE / "models"), help="写す元のフォルダ（既定: analysis/models）")
    ap.add_argument("--models-repo", default=str(MAIN_REPO.parent / "drum-sampler-models"), help="置き場のクローンの場所（既定: このリポジトリの隣の drum-sampler-models。無ければクローンする）")
    ap.add_argument("--url", default=DEFAULT_URL, help="置き場のリポジトリ（クローンするときに使う）")
    ap.add_argument("--no-push", action="store_true", help="コミットまで（push しない）")
    args = ap.parse_args(argv)

    name = model_name(args.name)
    if EVAL_ONLY.match(name):
        print(f"{name} は評価用に限るモデル（v1〜v5 と crnn_ft_*。CD 曲のステムを増強や微調整に使った）なので、置き場には置かない", file=sys.stderr)
        return 2
    src = Path(args.src).resolve()
    missing = [str(src / (name + s)) for s in REQUIRED if not (src / (name + s)).is_file()]
    if missing:
        print("無い: " + ", ".join(missing) + "（--from で、モデルのあるフォルダを指す）", file=sys.stderr)
        return 2
    files = [src / (name + s) for s in (*REQUIRED, *OPTIONAL) if (src / (name + s)).is_file()]
    try:
        meta = json.loads((src / (name + ".json")).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"{name}.json を読めない: {e}", file=sys.stderr)
        return 2

    if meta.get("init_from") and EVAL_ONLY.match(model_name(str(meta["init_from"]))):
        print(f"{name} は、評価用に限るモデル（{meta['init_from']}）の重みから学習してある。評価用に限るので、置き場には置かない", file=sys.stderr)
        return 2

    repo = Path(args.models_repo).resolve()
    if repo == MAIN_REPO or MAIN_REPO in repo.parents:
        print(f"置き場（{repo}）が、このリポジトリ（公開）の中にある。学習したモデルは、公開のリポジトリにはコミットしない", file=sys.stderr)
        return 2
    if not repo.exists():
        print(f"置き場をクローンする: {args.url} → {repo}", flush=True)
        if subprocess.run(["git", "clone", args.url, str(repo)]).returncode != 0:
            print("git clone が失敗した（非公開のリポジトリなので、GitHub のサインインが要る）", file=sys.stderr)
            return 1
    top = git(repo, "rev-parse", "--show-toplevel")
    if top.returncode != 0 or not os.path.samefile(top.stdout.strip(), repo):  # ほかのリポジトリの中の、ただのフォルダに置かない
        print(f"{repo} は、git のリポジトリの一番上のフォルダではない（--models-repo で、置き場のクローンを指す）", file=sys.stderr)
        return 2
    origin = git(repo, "remote", "get-url", "origin").stdout.strip()
    if PUBLIC_REPO in origin:
        print(f"{repo} は、公開のリポジトリ（{origin}）のクローン。学習したモデルは、公開のリポジトリにはコミットしない", file=sys.stderr)
        return 2
    if git(repo, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}").returncode == 0:
        # リモートに新しいコミット（README の更新など）があると、push が断られる。先に取り込む
        if git(repo, "pull", "--ff-only", quiet=False).returncode != 0:
            print(f"git pull --ff-only が失敗した。{repo} を手で直してから、もう一度", file=sys.stderr)
            return 1

    print(f"{name} を置く（{src} → {repo}）:")
    for f in files:
        if not ((repo / f.name).exists() and os.path.samefile(f, repo / f.name)):
            shutil.copy2(f, repo / f.name)
        print(f"  {f.name}  {f.stat().st_size / 1e6:.1f} MB")
    print("\n".join(describe(meta)), flush=True)

    add = git(repo, "add", "--", *[f.name for f in files])
    if add.returncode != 0:
        print("git add が失敗した:\n" + add.stderr.strip(), file=sys.stderr)
        return 1
    if git(repo, "diff", "--cached", "--quiet").returncode == 0:
        print("前に置いたものと同じ中身。コミットしない", flush=True)
    else:
        thr = meta.get("thresholds")
        note = "（しきい値 " + " ".join(f"{c} {float(v):g}" for c, v in thr.items()) + "）" if thr else ""
        commit = git(repo, "commit", "-m", f"{name} を置く{note}")
        if commit.returncode != 0:  # 名前とメールを設定していない PC では、git がここで設定の仕方を言う
            print("git commit が失敗した:\n" + (commit.stderr.strip() or commit.stdout.strip()) + "\n直してから、もう一度走らせる", file=sys.stderr)
            return 1
        print("コミットした: " + git(repo, "log", "-1", "--format=%h %s").stdout.strip(), flush=True)
    if args.no_push:
        print("push はしていない（--no-push）")
        return 0
    if git(repo, "push", "-u", "origin", "HEAD", quiet=False).returncode != 0:
        print("git push が失敗した。直してから、もう一度走らせる", file=sys.stderr)
        return 1
    print(f"置き場に {name} がある（push 済み）。クラウドのセッションに「{name} を push した」と伝える")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
