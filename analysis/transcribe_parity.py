#!/usr/bin/env python3
"""プラグイン側の採譜（C++: 間引き → 対数メル → ONNX Runtime → 打点を拾う）が、Python の参照実装
（`drumeval.infer.transcribe_onnx`）と同じ結果を出すかを確かめる。

採譜モデルは Python で学習・評価する。プラグインで同じ入力（対数メル）を作れなければ、評価した精度は製品に移らない。
CI（`.github/workflows/transcribe-parity.yml`）で毎回確かめる。変えるときは Python と C++ の両方を変える。

使い方::

    python transcribe_parity.py make  作業フォルダ [--model models/crnn_synth_v0.onnx]
        # 検査用のステム（合成音）と、Python の結果（対数メル、確率、打点）を書く
    TranscribeTest models/crnn_synth_v0.onnx 作業フォルダ/mono_44100.wav 作業フォルダ/cpp_mono_44100     # 検査用のステムごとに（下の STEMS）
    ...
    python transcribe_parity.py check 作業フォルダ      # 比べる（違えば終了コード 1）
    python transcribe_parity.py run   作業フォルダ --tool <TranscribeTest の実行ファイル>      # 上の 3 つを続けて行う
    python transcribe_parity.py refused 作業フォルダ --tool <TranscribeTest> --preload-library <古い msvcp140.dll> --expect 14.34.31931
        # Windows: 古い Visual C++ の実行時 DLL が先に読み込まれているとき、落ちずに、理由の文を出して断ること（下の cmd_refused）
    python transcribe_parity.py refused 作業フォルダ --tool <TranscribeTest> --missing-dependency --expect "エラー 126"
        # Windows: ONNX Runtime が頼る DLL が見つからないとき（再頒布可能パッケージが無い PC の代わり）も、同じ

- 検査用のステムは 6 本: 44.1 kHz のモノラル（2 分の 1 に間引く）、48 kHz のステレオ（147/320。チャンネルの平均）、
  22.05 kHz（間引かない）、96 kHz（147/640）、32 kHz（441/640）、16 kHz（441/320 = 補間）。長さは 1 本ずつ変える。
  32 bit float の WAV なので、Python と C++ は同じ標本を読む。
- 比べるもの: 対数メル（フレーム数と値）、モデルの出力の確率、打点（数・種類・時刻）。
- 入力の音量をそろえる経路（モデルの json の `input_level`。2026-12-20）も比べる: 同じモデルの写しの json に `input_level` を足して
  （作業フォルダの `input_level/`）、音の大きいステム、小さいステム、そのままのステムの 3 本で、上と同じものと、掛けた倍率を比べる。
- 対数メルの床の高さ（json の `features.log_scale`。2026-12-23）も比べる: 同じモデルの写しの json に `log_scale` を足して
  （作業フォルダの `log_scale/`）、そのままのステムと、小さいステムの 2 本で、上と同じものを比べる。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drumeval import Hit  # noqa: E402
from drumeval.features import log_mel, pick_hits  # noqa: E402
from drumeval.infer import import_onnxruntime, input_gain, load_meta, model_input_level, resample_to  # noqa: E402
from drumeval.synth import random_pattern, render  # noqa: E402
from stft_distance import load_mono  # noqa: E402

DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "crnn_synth_v0.onnx"
FEATURE_TOLERANCE = 1e-4  # 対数メル（log(1 + log_scale·x)）の差の上限。倍精度で計算して float32 に丸めるので、丸めの分だけ違う
PROBABILITY_TOLERANCE = 1e-3  # 確率の差の上限。同じ版の ONNX Runtime でも、スレッドの数や CPU の命令で丸めが変わる
TIME_TOLERANCE = 1e-6  # 打点の時刻の差の上限（秒）
STEMS = ("mono_44100", "stereo_48000", "mono_22050", "mono_96000", "mono_32000", "mono_16000")
# 入力の音量をそろえる経路の検査に使うステム: (名前, 元にする形, 音量の倍率)。元の最大値は 0.5（−6 dBFS）なので、
# 大きい音（−0.4 dBFS）、小さい音（−40 dBFS）、そのまま、の 3 本になる
LEVEL_STEMS = (("loud_44100", "mono_44100", 1.9), ("quiet_48000", "stereo_48000", 0.02), ("same_22050", "mono_22050", 1.0))
LEVEL_DIR = "input_level"  # 作業フォルダの中の、この検査の置き場
LEVEL_DBFS = -15.0  # モデルの写しの json に書く値
GAIN_TOLERANCE = 1e-12  # 掛けた倍率の差（相対）の上限
# 対数メルの床の高さ（json の features.log_scale）の検査に使うステム: (名前, 元にする形, 音量の倍率) と、モデルの写しの json に書く値。
# 対数メルは log(1 + log_scale × パワー)。v6 までの 1000 では、小さい音が、ほぼパワーに比例する区間に入る。1e10 は、v7 の学習で使う値
# （2026-12-23 に、クラウドの試しの学習で、1000・1e6・1e8・1e10 を比べて決めた。16 bit の丸めの誤差が入力に出始めるので、これより下げない）
SCALE_STEMS = (("wide_44100", "mono_44100", 1.0), ("wide_quiet_48000", "stereo_48000", 0.02))
SCALE_DIR = "log_scale"
SCALE_VALUE = 1e10


def make_stem(name: str, seconds: float, seed: int) -> tuple[np.ndarray, int]:
    """合成のドラムのステム。返り値は ([標本, チャンネル], サンプリング周波数)。"""
    kind, sr_text = name.split("_")
    sr = int(sr_text)
    rng = np.random.default_rng(seed)
    hits: list[Hit] = []
    t = 0.0
    while t < seconds - 1.0:  # テンポの違う区間をつなぐ
        seg = random_pattern(rng, min(6.0, seconds - t))
        hits += [Hit(h.time + t, h.cls, h.velocity) for h in seg]
        t += 6.5
    x = render(hits, sr=sr, duration=seconds, variation=0.6, seed=seed + 1)
    x = x + 1e-4 * rng.standard_normal(x.size)  # 録音と同じく、薄い雑音を足す
    x = 0.5 * x / (np.max(np.abs(x)) + 1e-9)
    x = x[: x.size - (seed % 97)]  # 長さを 1 本ずつ変える（間引きの端の扱いを通す）
    if kind == "stereo":  # 左右で音量と位置を変える（チャンネルの平均を確かめる）
        right = 0.7 * np.concatenate([np.zeros(7), x[:-7]])
        return np.stack([x, right], axis=1), sr
    return x[:, None], sr


def python_reference(wav: Path, model: Path) -> dict:
    ort = import_onnxruntime()

    cfg, classes, thr = load_meta(model)
    level = model_input_level(model)  # モデルの json に input_level があれば、間引いた後の音の音量をそろえる
    x, sr = load_mono(str(wav), None)
    if sr != cfg.sr:
        x = resample_to(x, sr, cfg.sr)
    gain = 1.0
    if level is not None:
        gain = input_gain(x, cfg.hop, level)
        x = np.asarray(x, dtype=np.float64) * gain
    feat = log_mel(x, cfg)
    sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    prob = sess.run(None, {sess.get_inputs()[0].name: feat[None]})[0][0]
    hits = pick_hits(prob, cfg, classes, thr)
    return {"features": feat, "probs": prob, "times": np.array([h.time for h in hits]), "classes": [h.cls for h in hits],
            "gain": gain, "levelled": level is not None}


def _write_reference(wav: Path, x: np.ndarray, sr: int, model: Path) -> dict:
    import soundfile as sf

    sf.write(wav, x.astype(np.float32), sr, subtype="FLOAT")
    ref = python_reference(wav, model)
    np.savez(wav.with_name(f"python_{wav.stem}.npz"), features=ref["features"], probs=ref["probs"], times=ref["times"], classes=np.array(ref["classes"]),
             gain=np.float64(ref["gain"]), levelled=np.bool_(ref["levelled"]))
    print(f"書き出した: {wav}（{x.shape[0] / sr:.1f} 秒、{sr} Hz、{x.shape[1]} ch）、Python: フレーム {ref['features'].shape[0]}、打 {len(ref['classes'])}"
          + (f"、音量をそろえる倍率 {ref['gain']:.4f}" if ref["levelled"] else ""))
    return ref


def level_model(work: Path, model: Path) -> Path:
    """モデルの写し（json に `input_level` を足したもの）を、作業フォルダの `input_level/` に置いて、そのパスを返す。"""
    import shutil

    out = work / LEVEL_DIR / f"{model.stem}_level.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model, out)
    meta = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
    meta["input_level"] = {"stat": "peak", "dbfs": LEVEL_DBFS}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def scale_model(work: Path, model: Path, value: float = SCALE_VALUE, tag: str = "wide") -> Path:
    """モデルの写し（json の features に `log_scale` を足したもの）を、作業フォルダの `log_scale/` に置いて、そのパスを返す。"""
    import shutil

    out = work / SCALE_DIR / f"{model.stem}_{tag}.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model, out)
    meta = json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))
    meta["features"] = {**meta["features"], "log_scale": value}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def cmd_make(work: Path, model: Path, seconds: float, seed: int) -> int:
    work.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(STEMS):
        x, sr = make_stem(name, seconds if i < 3 else seconds / 3.0, seed + 10 * i + 3)
        _write_reference(work / f"{name}.wav", x, sr, model)
    # 入力の音量をそろえる経路: json に input_level を足したモデルの写しで、音量の違うステムを採譜する
    levelled = level_model(work, model)
    for i, (name, base, scale) in enumerate(LEVEL_STEMS):
        x, sr = make_stem(base, seconds / 3.0, seed + 10 * i + 71)
        ref = _write_reference(work / LEVEL_DIR / f"{name}.wav", scale * x, sr, levelled)
        plain = python_reference(work / LEVEL_DIR / f"{name}.wav", model)
        if not ref["levelled"] or (scale != 1.0 and float(np.max(np.abs(ref["features"] - plain["features"]))) < 0.1):
            print(f"{name}: 音量をそろえても、対数メルが変わっていない（検査になっていない）")
            return 1
    # 対数メルの床の高さ: json の features に log_scale を足したモデルの写しで採譜する
    wide = scale_model(work, model)
    for i, (name, base, scale) in enumerate(SCALE_STEMS):
        x, sr = make_stem(base, seconds / 3.0, seed + 10 * i + 131)
        ref = _write_reference(work / SCALE_DIR / f"{name}.wav", scale * x, sr, wide)
        plain = python_reference(work / SCALE_DIR / f"{name}.wav", model)
        if float(np.max(np.abs(ref["features"] - plain["features"]))) < 0.1:
            print(f"{name}: log_scale を変えても、対数メルが変わっていない（検査になっていない）")
            return 1
    return 0


def compare(work: Path, name: str) -> tuple[bool, str]:
    ref = np.load(work / f"python_{name}.npz")
    cpp_dir = work / f"cpp_{name}"
    if not (cpp_dir / "info.json").exists():
        return False, f"{name}: C++ の出力が無い（{cpp_dir}）"
    info = json.loads((cpp_dir / "info.json").read_text(encoding="utf-8"))
    feat = np.fromfile(cpp_dir / "features.f32", dtype=np.float32)
    prob = np.fromfile(cpp_dir / "probs.f32", dtype=np.float32)
    problems = []
    if feat.size != info["frames"] * info["mels"] or (info["frames"], info["mels"]) != ref["features"].shape:
        return False, f"{name}: 対数メルの形が違う（C++ {info['frames']}×{info['mels']}、Python {ref['features'].shape}）"
    feat = feat.reshape(info["frames"], info["mels"])
    d_feat = float(np.max(np.abs(feat - ref["features"])))
    if d_feat > FEATURE_TOLERANCE:
        problems.append(f"対数メルの差 {d_feat:.2e} > {FEATURE_TOLERANCE:g}")
    if prob.size != ref["probs"].size:
        return False, f"{name}: 確率の形が違う（C++ {prob.size}、Python {ref['probs'].shape}）"
    prob = prob.reshape(ref["probs"].shape)
    d_prob = float(np.max(np.abs(prob - ref["probs"])))
    if d_prob > PROBABILITY_TOLERANCE:
        problems.append(f"確率の差 {d_prob:.2e} > {PROBABILITY_TOLERANCE:g}")
    with open(cpp_dir / "hits.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    times = np.array([float(r["time_sec"]) for r in rows])
    classes = [r["class"] for r in rows]
    d_time = 0.0
    if classes != list(ref["classes"]):
        problems.append(f"打点の種類の並びが違う（C++ {len(classes)} 打、Python {len(ref['classes'])} 打）")
    else:
        d_time = float(np.max(np.abs(times - ref["times"]))) if times.size else 0.0
        if d_time > TIME_TOLERANCE:
            problems.append(f"打点の時刻の差 {d_time:.2e} 秒")
    # 入力の音量をそろえたか（モデルの json の input_level）と、掛けた倍率
    levelled, gain = bool(ref["levelled"]), float(ref["gain"])
    gain_text = ""
    if bool(info.get("level_input", False)) != levelled:
        problems.append(f"入力の音量をそろえたかが違う（C++ {info.get('level_input')}、Python {levelled}）")
    elif levelled:
        cpp_gain = float(info["input_gain"])
        gain_text = f"、音量をそろえる倍率 {gain:.4f}"
        if abs(cpp_gain - gain) > GAIN_TOLERANCE * gain:
            problems.append(f"音量をそろえる倍率が違う（C++ {cpp_gain!r}、Python {gain!r}）")
    ms = info.get("milliseconds", {})
    line = (f"{name}: {info['seconds']:.1f} 秒、フレーム {info['frames']}、打 {len(classes)}{gain_text}、対数メルの差の最大 {d_feat:.2e}、確率の差の最大 {d_prob:.2e}、"
            f"打点の時刻の差の最大 {d_time:.1e} 秒  C++ の所要: 間引き {ms.get('resample', 0):.0f} ms、対数メル {ms.get('features', 0):.0f} ms、"
            f"推論 {ms.get('inference', 0):.0f} ms")
    return not problems, line + ("" if not problems else "  ← " + "、".join(problems))


def cmd_check(work: Path) -> int:
    ok = True
    for name in STEMS:
        good, line = compare(work, name)
        print(line)
        ok &= good
    print("入力の音量をそろえる経路（モデルの json の input_level）:")
    for name, _, _ in LEVEL_STEMS:
        good, line = compare(work / LEVEL_DIR, name)
        print(line)
        ok &= good
    print(f"対数メルの床の高さ（モデルの json の features.log_scale ＝ {SCALE_VALUE:g}）:")
    for name, _, _ in SCALE_STEMS:
        good, line = compare(work / SCALE_DIR, name)
        print(line)
        ok &= good
    print("一致" if ok else "不一致")
    return 0 if ok else 1


def cmd_run(work: Path, model: Path, tool: Path, seconds: float, seed: int, preload: str | None = None) -> int:
    """make → C++ のプログラム → check を続けて行う。

    `preload` は、C++ のプログラムに先に読み込ませる別の ONNX Runtime のライブラリ（DAW の中で、他のプラグインや Windows が
    別の版を読み込んでいる場面を作る。それでも、プログラムの隣に置いたライブラリで同じ結果になることを確かめる）。
    Visual C++ の実行時 DLL（MSVCP140.dll）も渡せる（`fetch_vc_runtime.py` が取ってくる、決まった版。ONNX Runtime は、先に
    読み込まれているものを使う ＝ その版の DLL でも、同じ結果になることを確かめる。14.38 より前の版は、`refused` の方）。
    """
    import subprocess

    if cmd_make(work, model, seconds, seed) != 0:
        return 1
    extra = ["--preload-library", preload] if preload else []
    levelled = work / LEVEL_DIR / f"{model.stem}_level.onnx"  # cmd_make が置いた、json に input_level のあるモデルの写し
    wide = work / SCALE_DIR / f"{model.stem}_wide.onnx"  # 同じく、json の features に log_scale のあるモデルの写し
    runs = ([(model, work, name) for name in STEMS] + [(levelled, work / LEVEL_DIR, name) for name, _, _ in LEVEL_STEMS]
            + [(wide, work / SCALE_DIR, name) for name, _, _ in SCALE_STEMS])
    for m, folder, name in runs:
        r = subprocess.run([str(tool), str(m), str(folder / f"{name}.wav"), str(folder / f"cpp_{name}"), *extra])
        if r.returncode != 0:
            print(f"{tool.name} が失敗した（{name}、終了コード {r.returncode}）")
            return 1
    # json の input_level が、C++ の知らない書き方のとき: Python も C++ も、黙って無視せずに止まる（片方だけが別の音量で採譜しない）
    bad = work / LEVEL_DIR / f"{model.stem}_bad_level.onnx"
    bad.write_bytes(levelled.read_bytes())
    meta = json.loads(levelled.with_suffix(".json").read_text(encoding="utf-8"))
    meta["input_level"] = {"stat": "p95", "dbfs": -30.0}
    bad.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    name = LEVEL_STEMS[0][0]
    r = subprocess.run([str(tool), str(bad), str(work / LEVEL_DIR / f"{name}.wav"), str(work / LEVEL_DIR / "cpp_bad_level"), *extra], capture_output=True)
    try:
        model_input_level(bad)
        python_stops = False
    except ValueError:
        python_stops = True
    if r.returncode == 0 or not python_stops:
        print(f"json の input_level の書き方が違うのに、止まらない（C++ の終了コード {r.returncode}、Python は{'止まる' if python_stops else '止まらない'}）")
        return 1
    print("json の input_level の書き方が違うとき: Python も C++ も止まる")
    # json の features.log_scale が 0 以下のとき: Python も C++ も止まる
    bad = scale_model(work, model, value=0.0, tag="bad_scale")
    name = SCALE_STEMS[0][0]
    r = subprocess.run([str(tool), str(bad), str(work / SCALE_DIR / f"{name}.wav"), str(work / SCALE_DIR / "cpp_bad_scale"), *extra], capture_output=True)
    try:
        load_meta(bad)
        python_stops = False
    except ValueError:
        python_stops = True
    if r.returncode == 0 or not python_stops:
        print(f"json の features.log_scale が 0 なのに、止まらない（C++ の終了コード {r.returncode}、Python は{'止まる' if python_stops else '止まらない'}）")
        return 1
    print("json の features.log_scale が 0 以下のとき: Python も C++ も止まる")
    return cmd_check(work)


RUNTIME_IMPORT = b"MSVCP140.dll\x00"  # onnxruntime.dll（Windows の配布物）の、取り込みの表にある名前
MISSING_IMPORT = b"MSVCP14X.dll\x00"  # 同じ長さの、無い名前


def copy_tool_with_missing_dependency(tool: Path, folder: Path) -> Path | None:
    """C++ のプログラムのフォルダを `folder` に写して、写しの onnxruntime.dll が取り込む DLL の名前 MSVCP140.dll を、無い名前に書き換える。

    Windows の、「Microsoft Visual C++ 再頒布可能パッケージ」が無い PC（MSVCP140.dll が、どこにも無い）の代わり: ONNX Runtime の
    読み込みが、「頼る DLL が見つからない」（Windows のエラー 126）で失敗する。CI の計算機には、再頒布可能パッケージが入っていて、
    System32 の DLL は隠せないので、取り込む側の名前を、無い名前に変える（同じ長さの名前に、1 か所だけ。ONNX Runtime は MIT。
    書き換えた写しは、検査にだけ使う）。写したプログラムの場所を返す。書き換えられなければ、理由を書いて None。
    """
    import shutil

    shutil.copytree(tool.parent, folder, dirs_exist_ok=True)
    dll = folder / "onnxruntime.dll"
    if not dll.is_file():
        print(f"{tool.parent} に onnxruntime.dll が無い（この場面は、Windows のビルドだけ）")
        return None
    data = dll.read_bytes()
    found = data.count(RUNTIME_IMPORT)
    if found != 1:
        print(f"onnxruntime.dll の中の {RUNTIME_IMPORT[:-1].decode()} が、1 か所ではない（{found} か所）。書き換えない")
        return None
    dll.write_bytes(data.replace(RUNTIME_IMPORT, MISSING_IMPORT))
    return folder / tool.name


def cmd_refused(work: Path, model: Path, tool: Path, seconds: float, seed: int, preload: str | None, expect: list[str],
                after_load_only: bool = False, missing_dependency: bool = False) -> int:
    """C++ のプログラムが、ONNX Runtime の読み込みを、落ちずに断ることを確かめる（終了コード 1 と、理由の文）。

    Windows で、古い Visual C++ の実行時 DLL（MSVCP140.dll。14.38 より前）を `preload` で先に読み込ませた場面。ONNX Runtime の
    配布物は、プロセスが先に読み込んでいる MSVCP140.dll を使うので、そのまま読み込むと、採譜を始めた所で、アクセス違反で落ちる
    （終了コード 3221225477。プラグインでは、DAW ごと落ちる）。読み込みの前に、版を確かめて断る（`OnnxRuntimeLoader.cpp` の
    `vcRuntimeUsableBeforeLoad`）。`expect` の文字列が、全部、理由の文に入っていること（DLL の版など）。
    `after_load_only` は、読み込む前の確かめを飛ばさせて（テスト用の指定）、読み込んだ後、ONNX Runtime の関数を呼ぶ前の確かめ
    （`vcRuntimeUsableAfterLoad`）で断ることを見る。このときは、ONNX Runtime が、古い DLL につながったまま、プログラムが終わる
    ＝ 終わりの片付けで落ちないこと（終了コードが、ちょうど 1）も、一緒に確かめることになる。
    `missing_dependency` は、ONNX Runtime が頼る DLL が見つからない場面（再頒布可能パッケージが無い PC の代わり。
    `copy_tool_with_missing_dependency`）: 読み込みが、エラー 126 で失敗して、直し方の文が出ること。
    記録は `docs/phase0/結果/2026-12-26_Windowsの実行時ライブラリ.md`。
    """
    import subprocess

    import soundfile as sf

    work.mkdir(parents=True, exist_ok=True)
    name = STEMS[0]
    x, sr = make_stem(name, seconds, seed + 3)
    wav = work / f"{name}.wav"
    sf.write(wav, x.astype(np.float32), sr, subtype="FLOAT")
    extra = ["--preload-library", preload] if preload else []
    if after_load_only:
        extra.append("--skip-vc-runtime-check-before-load")
    if missing_dependency:
        copied = copy_tool_with_missing_dependency(tool, work / "tool_missing_dependency")
        if copied is None:
            return 1
        tool = copied
    r = subprocess.run([str(tool), str(model), str(wav), str(work / f"cpp_{name}"), *extra], capture_output=True)
    message = r.stderr.decode("utf-8", errors="replace").strip()
    if after_load_only and "読み込む前の、実行時 DLL の確かめを飛ばす" not in r.stdout.decode("utf-8", errors="replace"):
        print(f"{tool.name} が、読み込む前の確かめを飛ばしていない（指定が届いていない）")
        return 1
    print(f"{tool.name} の終了コード {r.returncode}、理由の文: {message}")
    if r.returncode != 1:
        print("断っていない（終了コードが 1 ではない。3221225477 は、アクセス違反で落ちた ＝ 守りが効いていない）")
        return 1
    missing = [text for text in expect if text not in message]
    if missing:
        print(f"理由の文に、あるはずの文字列が無い: {missing}")
        return 1
    print("落ちずに、理由の文を出して断った")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("make", "check", "run", "refused"))
    ap.add_argument("work_dir", help="検査用のステムと、Python・C++ の結果を置くフォルダ")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="ONNX の採譜モデル（同じ名前の .json が要る）")
    ap.add_argument("--seconds", type=float, default=30.0, help="検査用のステムの長さ（make）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tool", default=None, help="TranscribeTest の実行ファイル（run）")
    ap.add_argument("--preload-library", default=None,
                    help="C++ のプログラムに先に読み込ませるライブラリ（run、refused）: 別の ONNX Runtime（別の版が読み込まれている場面）か、"
                         "決まった版の Visual C++ の実行時 DLL（fetch_vc_runtime.py。DAW が古い版を読み込んでいる場面）")
    ap.add_argument("--expect", action="append", default=[], help="refused: 理由の文に入っているはずの文字列（何度でも）")
    ap.add_argument("--missing-dependency", action="store_true",
                    help="refused: C++ のプログラムのフォルダを写して、写しの onnxruntime.dll が頼る DLL の名前を、無い名前に書き換えてから走らせる"
                         "（Windows。再頒布可能パッケージが無い PC の代わり）")
    ap.add_argument("--after-load-only", action="store_true",
                    help="refused: C++ のプログラムに、読み込む前の確かめを飛ばさせる（読み込んだ後の確かめで断ることを見る。テスト用）")
    args = ap.parse_args(argv)
    work = Path(args.work_dir)
    if args.command == "refused":
        if not args.tool:
            ap.error("refused には --tool が要る")
        return cmd_refused(work, Path(args.model), Path(args.tool), min(args.seconds, 10.0), args.seed, args.preload_library, args.expect,
                           args.after_load_only, args.missing_dependency)
    if args.command == "make":
        return cmd_make(work, Path(args.model), args.seconds, args.seed)
    if args.command == "run":
        if not args.tool:
            ap.error("run には --tool が要る")
        return cmd_run(work, Path(args.model), Path(args.tool), args.seconds, args.seed, args.preload_library)
    return cmd_check(work)


if __name__ == "__main__":
    raise SystemExit(main())
