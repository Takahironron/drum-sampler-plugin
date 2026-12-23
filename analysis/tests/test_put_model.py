"""put_model.py（学習したモデルを、非公開の置き場に置く）の確認。置き場の代わりに、手元に作った空のリポジトリを使う。"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import put_model  # noqa: E402


def _git(cwd: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, text=True, capture_output=True).stdout.strip()


@pytest.fixture
def remote(tmp_path, monkeypatch):
    """README だけがある置き場（Takahiro が作った直後の形）。CI の計算機には git の名前とメールの設定が無いので、環境変数で渡す。"""
    for key, value in {"GIT_AUTHOR_NAME": "test", "GIT_AUTHOR_EMAIL": "test@example.invalid",
                       "GIT_COMMITTER_NAME": "test", "GIT_COMMITTER_EMAIL": "test@example.invalid"}.items():
        monkeypatch.setenv(key, value)
    bare = tmp_path / "remote.git"
    subprocess.run(["git", "init", "--bare", "--initial-branch", "main", str(bare)], check=True, capture_output=True)
    seed = tmp_path / "seed"
    subprocess.run(["git", "clone", str(bare), str(seed)], check=True, capture_output=True)
    _git(seed, "checkout", "-B", "main")
    (seed / "README.md").write_text("# models\n", encoding="utf-8")
    _git(seed, "add", "README.md")
    _git(seed, "commit", "-m", "README")
    _git(seed, "push", "-u", "origin", "main")
    return bare


def _fake_model(folder: Path, name: str, thresholds: dict[str, float], extras: bool = True) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.onnx").write_bytes(b"onnx" + bytes(range(64)))
    (folder / f"{name}.json").write_text(json.dumps({"classes": list(thresholds), "thresholds": thresholds, "trained_on": "E-GMD (CC BY 4.0) + synthetic 0.15",
                                                    "bleed_dir": "data/bleed_synth", "bleed_files": 120, "train_tracks": 8000, "epochs": 16}, ensure_ascii=False), encoding="utf-8")
    if extras:
        (folder / f"{name}.best.pt").write_bytes(b"pt" + bytes(range(32)))
        (folder / f"{name}.log.txt").write_text("エポック 1\n", encoding="utf-8")
        (folder / f"{name}.pt").write_bytes(b"last")  # 最後のエポックの重みは、置かない


def test_put_model_clones_commits_and_pushes(tmp_path, remote, capsys):
    src, repo = tmp_path / "models", tmp_path / "work" / "drum-sampler-models"
    repo.parent.mkdir()
    _fake_model(src, "crnn_egmd_v6", {"kick": 0.8, "snare": 0.85})
    args = ["--from", str(src), "--models-repo", str(repo), "--url", str(remote)]

    assert put_model.main(["crnn_egmd_v6", *args]) == 0  # 置き場のクローンが無い → クローンして置く
    out = capsys.readouterr().out
    assert "しきい値: kick 0.8 snare 0.85" in out and "検証の分割で選び直していない" in out
    assert _git(remote, "ls-tree", "--name-only", "main").split() == ["README.md", "crnn_egmd_v6.best.pt", "crnn_egmd_v6.json", "crnn_egmd_v6.log.txt", "crnn_egmd_v6.onnx"]
    assert _git(remote, "log", "-1", "--format=%s", "main") == "crnn_egmd_v6 を置く（しきい値 kick 0.8 snare 0.85）"
    stored = subprocess.run(["git", "-C", str(remote), "show", "main:crnn_egmd_v6.onnx"], check=True, capture_output=True).stdout
    assert stored == (src / "crnn_egmd_v6.onnx").read_bytes()  # 置いた物は、元と同じバイト列
    n = int(_git(remote, "rev-list", "--count", "main"))

    assert put_model.main(["analysis/models/crnn_egmd_v6.onnx", *args]) == 0  # 同じ中身 → コミットしない。名前は、ファイルの形で書いてもよい
    assert "同じ中身" in capsys.readouterr().out and int(_git(remote, "rev-list", "--count", "main")) == n

    # しきい値を選び直した → json だけが変わったコミット。リモートが先に進んでいても（README の更新）、取り込んでから置く
    other = tmp_path / "other"
    subprocess.run(["git", "clone", str(remote), str(other)], check=True, capture_output=True)
    (other / "README.md").write_text("# models\n\n一覧\n", encoding="utf-8")
    _git(other, "commit", "-am", "README を更新")
    _git(other, "push")
    meta = json.loads((src / "crnn_egmd_v6.json").read_text(encoding="utf-8"))
    meta["thresholds"] = {"kick": 0.85, "snare": 0.9}
    meta["thresholds_chosen_on"] = {"split": "validation", "tracks": 159, "date": "2026-12-19", "rule": "種類ごとに、打をまとめた F が最も高いしきい値（0.3〜0.95）"}
    (src / "crnn_egmd_v6.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    assert put_model.main(["crnn_egmd_v6", *args]) == 0
    assert "validation の分割の 159 本" in capsys.readouterr().out
    assert int(_git(remote, "rev-list", "--count", "main")) == n + 2
    assert _git(remote, "show", "--name-only", "--format=", "main") == "crnn_egmd_v6.json"
    assert json.loads(_git(remote, "show", "main:crnn_egmd_v6.json"))["thresholds"] == {"kick": 0.85, "snare": 0.9}
    assert "一覧" in _git(remote, "show", "main:README.md")


def test_put_model_no_push_and_minimal_files(tmp_path, remote):
    src, repo = tmp_path / "models", tmp_path / "drum-sampler-models"
    _fake_model(src, "crnn_egmd_v7", {"kick": 0.5}, extras=False)
    assert put_model.main(["crnn_egmd_v7", "--from", str(src), "--models-repo", str(repo), "--url", str(remote), "--no-push"]) == 0
    assert _git(repo, "log", "-1", "--format=%s") == "crnn_egmd_v7 を置く（しきい値 kick 0.5）"
    assert _git(remote, "ls-tree", "--name-only", "main").split() == ["README.md"]  # push していない


def test_put_model_refuses(tmp_path, remote, capsys):
    src, repo = tmp_path / "models", tmp_path / "drum-sampler-models"
    args = ["--from", str(src), "--models-repo", str(repo), "--url", str(remote)]
    for name in ("crnn_egmd_v5", "crnn_egmd_v2.onnx", "crnn_ft_v5_a07"):  # 評価用に限るモデル
        _fake_model(src, put_model.model_name(name), {"kick": 0.5})
        assert put_model.main([name, *args]) == 2
    assert "評価用に限る" in capsys.readouterr().err and not repo.exists()
    _fake_model(src, "crnn_egmd_v10", {"kick": 0.5})  # v1 で始まるが、v1 ではない
    assert not put_model.EVAL_ONLY.match("crnn_egmd_v10") and not put_model.EVAL_ONLY.match("crnn_egmd_v6")

    # 評価用に限るモデルの重みから学習したモデルも、置かない（json の init_from）
    _fake_model(src, "crnn_egmd_v11", {"kick": 0.5})
    meta = json.loads((src / "crnn_egmd_v11.json").read_text(encoding="utf-8"))
    (src / "crnn_egmd_v11.json").write_text(json.dumps({**meta, "init_from": "crnn_egmd_v5.best.pt"}), encoding="utf-8")
    assert put_model.main(["crnn_egmd_v11", *args]) == 2
    assert "重みから学習してある" in capsys.readouterr().err and not repo.exists()

    assert put_model.main(["crnn_egmd_v9", *args]) == 2  # ファイルが無い
    assert "無い" in capsys.readouterr().err and not repo.exists()

    # 置き場を、このリポジトリ（公開）の中にはできない
    assert put_model.main(["crnn_egmd_v10", "--from", str(src), "--models-repo", str(put_model.HERE / "models"), "--url", str(remote)]) == 2
    assert "公開" in capsys.readouterr().err

    # git のリポジトリでないフォルダ、公開のリポジトリのクローンにも置かない
    plain = tmp_path / "plain"
    plain.mkdir()
    assert put_model.main(["crnn_egmd_v10", "--from", str(src), "--models-repo", str(plain), "--url", str(remote)]) == 2
    assert "一番上のフォルダではない" in capsys.readouterr().err and not (plain / "crnn_egmd_v10.onnx").exists()
    public = tmp_path / "public"
    subprocess.run(["git", "clone", str(remote), str(public)], check=True, capture_output=True)
    _git(public, "remote", "set-url", "origin", "https://github.com/Takahironron/drum-sampler-plugin.git")
    assert put_model.main(["crnn_egmd_v10", "--from", str(src), "--models-repo", str(public), "--url", str(remote)]) == 2
    assert "公開のリポジトリ" in capsys.readouterr().err and not (public / "crnn_egmd_v10.onnx").exists()


def test_describe_shows_the_v7_recipe():
    """v7 からの項目（増強の版、対数メルの床、生音のキット、初期値）も、置く前に画面に出す。無い項目（v6 まで）は、出さない。"""
    old = "\n".join(put_model.describe({"trained_on": "E-GMD (CC BY 4.0)", "thresholds": {"kick": 0.8}}))
    assert "学習の条件" not in old and "初期値" not in old
    new = "\n".join(put_model.describe({
        "trained_on": "E-GMD (CC BY 4.0) + synthetic 0.15 + StemGMD single hits (CC BY 4.0) 0.3", "augment": "v7",
        "features": {"sr": 22050, "log_scale": 1000000.0}, "sample_kits": ["heavy", "roots"], "sample_kit_ratio": 0.3,
        "init_from": "crnn_egmd_v6.best.pt", "thresholds": {"kick": 0.8}}))
    assert "学習の条件: 増強 v7、対数メルの log_scale 1e+06、生音のキット 2 種（heavy、roots）を、区間の 0.3 に" in new
    assert "初期値: crnn_egmd_v6.best.pt" in new and "StemGMD single hits" in new
