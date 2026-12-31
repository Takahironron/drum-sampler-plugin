#!/usr/bin/env python3
"""プラグイン側の解析の全体（C++: 音声ファイルを読む → 採譜 → パート分け → 切り出し → キット → 書き出し）が、Python の参照実装
（`analyze_stem.py` と同じ `drumeval.analyzer.analyze` → `save_analysis`）と同じフォルダを作るかを確かめる。

採譜だけ（`transcribe_parity.py`）と、採譜の後の段だけ（`analyze_parity.py`）は別に確かめてある。ここは、プラグインが実際に通る
経路（`plugin/Source/StemAnalysis.cpp` の `analyzeStem`）を端から端まで通す: 音声ファイルの読み方（16／24 bit の整数、ステレオ）、
モデルの json、採譜の打点の受け渡し、結果のフォルダ（`kit.json` と WAV、`hits.mid`、`analysis.json`）。
CI（`.github/workflows/transcribe-parity.yml`）で毎回確かめる。

使い方::

    python pipeline_parity.py make  作業フォルダ [--model models/crnn_synth_v0.onnx]     # 検査用のステムと、Python の結果を書く
    AnalyzeStem 作業フォルダ/日本語のフォルダ/<ファイル> 作業フォルダ/日本語のフォルダ/cpp_<名前> --model <model.onnx>     # ステムごとに
    python pipeline_parity.py check 作業フォルダ        # 比べる（違えば終了コード 1）
    python pipeline_parity.py run   作業フォルダ --tool <AnalyzeStem の実行ファイル>     # 上の 3 つを続けて行う
    python pipeline_parity.py time  作業フォルダ --tool <AnalyzeStem の実行ファイル> [--seconds 180] [--limit 60]     # 所要時間を測る
    python pipeline_parity.py module 作業フォルダ --tool <AnalyzeStem> --host <ModuleHostTest> --module <AnalyzeStemModule の共有ライブラリ>
        # プラグインと同じ形（ホストとは別のフォルダの DLL の中で解析する）でも、同じ結果になること（下の `module`）
    python pipeline_parity.py real  作業フォルダ --tool <AnalyzeStem> --model <製品のモデル.onnx> --stems-dir data/stemgmd_stems
        # 本物のモデルと、本物の録音だけで比べる（下の `real`。CI には無い ＝ モデルもステムも、リポジトリに無い）

- 検査用のステムは合成音の 11 本: 44.1 kHz モノラルの 16 bit、48 kHz ステレオの 24 bit、22.05 kHz モノラルの 32 bit 浮動小数点、
  32 kHz モノラルの 32 bit の整数（ここまで WAV）、44.1 kHz ステレオの 16 bit の FLAC。
  整数の形式も、Python（libsndfile）と C++（JUCE で整数のまま読んで 2^31 で割る）は同じ値を読む。
  6 本目は、小さい音（−32 dBFS）のステムで、json に `input_level` を足したモデルの写しで解析する（採譜の前に入力の音量をそろえる経路。
  2026-12-20。キットの音は、元の音量のまま切り出される）。
  7 本目は、json の `features` に `log_scale` を足したモデルの写しで解析する（対数メルの床の高さ。v7 からのモデルの形。2026-12-23）。
  8〜11 本目は、書いた後で、ファイルのバイト列に手を入れたもの（2026-12-26。`SHAPED_STEMS`）: 8 本目（24 bit の WAV）と 9 本目
  （16 bit・ステレオの AIFF）は、DAW が書くような付属の塊（WAV は bext・iXML・LIST・cue・smpl・inst、AIFF は NAME・MARK・COMT・INST・
  ANNO）を、音の塊の前と後ろに足したもの（C++ は、付属の塊を、JUCE の読み手に見せずに読む。音の始まる位置が 1 バイトでも
  ずれれば、結果が変わる）。10 本目は、長さを書かずに流しながら書いた WAV（ffmpeg がパイプに書く形: RIFF とデータの長さの欄が
  0xFFFFFFFF）、11 本目は、音の塊の途中（コマの途中）で切れた WAV。Python（libsndfile）も C++ も、ファイルにある分だけ読む
  （`plugin/Source/AudioFileChecks.h` の 4 と 7）。
- 断るステムが 2 本: 数でない値（NaN、無限大）の入った 32 bit 浮動小数点の WAV（書き出しに失敗した音）と、桁外れに大きい値
  （絶対値が 1000 を超える値）の入った 32 bit 浮動小数点の WAV。Python（`load_mono`）も C++（`readMono`）も、読む所で、同じ数を
  数えて断り、結果のフォルダを作らない（`run` だけが確かめる。2026-12-25。そのまま解析すると、C++ は、数でない値では、エラー無しで、
  全部の音が無音のキットを書いていた。桁外れに大きい値では、ピークが +100 dB を超えるキットを書いていた）。
- 断るモデルが 1 つ: 出力が、単精度の浮動小数点ではない（8 bit の整数の）モデル。Python（`transcribe_onnx`）も C++（`Transcriber::run`）も、
  採譜の所で、同じ理由の文で断り、結果のフォルダを作らない（`run` だけが確かめる。2026-12-25。C++ は、出力を単精度の数として読むので、
  そのまま通すと、確保の外を読む）。モデルは、このファイルの中の 191 バイト（重みの無い、3 つの演算だけのもの。学習したモデルではない）。
- ステムと結果は、名前に日本語の入ったフォルダに置く（Windows で、日本語のパスをそのまま扱えることも確かめる）。
- `--stems-dir data/egmd_stems`（`drums.wav` のあるフォルダの集まり）を付けると、本物の録音でも比べる
  （`--max-stems` 本、頭から `--stem-seconds` 秒）。
- 比べるもの: `kit.json`（選んだ音の元の時刻、ピーク、特徴、強さの範囲）、24 bit の WAV、`hits.mid`（バイト列）、`analysis.json`。
- Python と C++ の ONNX Runtime の版が違うと、確率の最後の桁が変わって、しきい値の際の打が食い違うことがある（CI は同じ版にそろえる）。
- `time` は、長い合成のステム（既定は 3 分）を C++ のプログラムだけで解析して、所要時間（プログラムの起動から終了まで）を出す。
  `--limit` 秒を超えたら終了コード 1（Phase 1 段階 2 の判定「3 分の曲を 1 分以内で解析」。CI は Windows と Linux で毎回測る）。
  同梱の合成音のモデルは 3 種類（キック・スネア・ハイハット）なので、5 種類のモデルより、パート分けの計算が軽い。
- `real` は、合成のステムと、断る入力を通さずに、`--stems-dir` の本物の録音（`drums.wav` のあるフォルダの集まり。既定は、全部を、
  頭から終わりまで。`--max-stems`・`--stem-seconds` で減らせる）だけを、`--model` のモデルで比べる（2026-12-27）。CI の検査は、
  合成音で学習した小さいモデル（3 種類）と、合成のステムなので、製品のモデル（5 種類。v7 からは、json に `log_scale`）と、本物の録音
  （分け直したステムは、24 bit のステレオ）での一致は、これで確かめる。**採譜モデルを変えたら、プラグインで使う前に、これを通す**
  （Python と C++ の ONNX Runtime の版が違うときは、上の注意の通り、しきい値の際の打が食い違うことがある）。C++ のプログラムは、
  `--threads`（既定は、コアの数）で走らせる。結果は、`作業フォルダ/pipeline_real.json` にも書く。一致したステムの写しと結果のフォルダは、
  比べた後で消す（100 本で 2 GB を超える。残すなら `--keep`）。食い違ったステムの分は、残る。
- `module` は、Python とは比べない。同じステムを、実行ファイル（AnalyzeStem）と、共有ライブラリにした解析（AnalyzeStemModule。
  小さいホスト ModuleHostTest が、別のフォルダから、絶対パスで読み込む）で解析して、結果のフォルダが、バイト単位で同じことを
  確かめる（`analysis.json` は、所要時間の項目を除いて比べる）。プラグイン（VST3）は、DAW の実行ファイルとは別のフォルダの DLL で、
  ONNX Runtime を、自分の隣から読み込む。ほかの検査は、どれも実行ファイルで、この形を通さない（2026-12-26）。ホストは、
  解析 → モジュールを外す → 読み込み直す → 解析、の 2 回を通す（DAW が、プラグインを外して、入れ直す場面）。
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_parity import compare_kit_folders, compare_result_files  # noqa: E402
from drumeval.analyzer import analyze, save_analysis  # noqa: E402
from drumeval.infer import transcribe_onnx  # noqa: E402
from stft_distance import load_mono  # noqa: E402
from transcribe_parity import DEFAULT_MODEL, level_model, make_stem, scale_model  # noqa: E402

SUBFOLDER = "日本語のフォルダ"  # ステムと結果を置く所（日本語のパスを通す）
# (種類_周波数, 形式, 秒, ファイルの種類)。32 bit の整数は、単精度を経由する読み方だと下の桁が落ちる形式
SYNTH_STEMS = (("mono_44100", "PCM_16", 16.0, "wav"), ("stereo_48000", "PCM_24", 12.0, "wav"), ("mono_22050", "FLOAT", 10.0, "wav"),
               ("mono_32000", "PCM_32", 8.0, "wav"), ("stereo_44100", "PCM_16", 8.0, "flac"))
# 入力の音量をそろえる経路のステム: (名前, 元にする形, 形式, 秒, ファイルの種類, 音量の倍率)。モデルは、json に input_level を足した写し
LEVEL_STEM = ("quiet_mono_44100", "mono_44100", "PCM_24", 8.0, "wav", 0.05)
# 対数メルの床の高さの経路のステム（同じ形）。モデルは、json の features に log_scale を足した写し
SCALE_STEM = ("wide_stereo_48000", "stereo_48000", "PCM_16", 8.0, "wav", 0.3)
# 形に手を入れたステム: (名前, 元にする形, 形式, 秒, ファイルの種類, 手の入れ方)。音は、ふつうの合成のステム。soundfile で書いた後、
# ファイルのバイト列に手を入れる（`reshape_audio_file`）
# - tagged: 付属の塊を、音の塊の前と後ろに足す。C++ は、付属の塊を、JUCE の読み手に見せずに読む（`AudioFileChecks.h` の 4）
# - streamed: 長さを書かずに流しながら書いた WAV（ffmpeg がパイプに書く形: RIFF とデータの長さの欄が 0xFFFFFFFF）
# - cut: 音の塊の途中（頭から 6 割のコマと、次のコマの 4 バイト）で切れた WAV
#   streamed と cut は、Python（libsndfile）も C++ も、ファイルにある分だけ読む（`AudioFileChecks.h` の 7）
SHAPED_STEMS = (("tagged_mono_44100", "mono_44100", "PCM_24", 8.0, "wav", "tagged"),
                ("tagged_stereo_44100", "stereo_44100", "PCM_16", 8.0, "aiff", "tagged"),
                ("streamed_mono_44100", "mono_44100", "PCM_16", 8.0, "wav", "streamed"),
                ("cut_stereo_48000", "stereo_48000", "PCM_24", 8.0, "wav", "cut"))
SHAPE_NOTES = {"tagged": "付属の塊つき", "streamed": "長さの欄が 0xFFFFFFFF（流しながら書いた形）", "cut": "コマの途中で切れたファイル"}
CUT_KEEPS = 0.6  # 切れたファイルに残すコマの割合
# 断るステム: 名前、元にする合成のステム、秒、断る文に入る言葉、数。数えるのは、チャンネルごとの値（Python も C++ も）
# - 数でない値: 左に NaN を 2 個、右に無限大を 1 個、置く
# - 桁外れに大きい値: 左に 1000.5 と −2.0e30、右に 1.0e6 を 2 個、置く。断らない値（999.5 と、ちょうど 1000）も、1 個ずつ置く
REFUSED_STEMS = (("not_numbers_stereo_48000", "stereo_48000", 4.0, "数でない値", 3),
                 ("too_large_stereo_48000", "stereo_48000", 4.0, "桁外れに大きい値", 4))
# 断るモデル: 出力が 8 bit の整数のモデル（入力 [1, コマ, メル] → メルの平均 → 3 つ並べる → 8 bit の整数にする。重みは無い。
# `onnx.helper` で作ったものの、バイト列。opset 13、ir_version 8）。json は、元のモデルの features に、種類 3 つ
REFUSED_MODEL_NAME = "uint8_output"
REFUSED_MODEL_BASE64 = ("CAgSADqyAQoyCgNtZWwSAW0iClJlZHVjZU1lYW4qCwoEYXhlc0ACoAEHKg8KCGtlZXBkaW1zGAGgAQIKIQoBbQoBbQoBbRIBYyIGQ29uY2F0KgsKBGF4aXMYAqABAgob"
                        "CgFjEgVwcm9icyIEQ2FzdCoJCgJ0bxgCoAECEgFnWhsKA21lbBIUChIIARIOCgIIAQoDEgFUCgMSAU1iHAoFcHJvYnMSEwoRCAISDQoCCAEKAxIBVAoCCANCBAoAEA0=")
REFUSED_MODEL_TEXT = "単精度の浮動小数点ではない"


def _chunk(name: bytes, body: bytes, big_endian: bool = False) -> bytes:
    """塊を 1 つ（名前、長さ、中身。中身が奇数バイトなら、0 を 1 つ足す）。AIFF は、長さを、上位のバイトから書く。"""
    return name + struct.pack(">I" if big_endian else "<I", len(body)) + body + (b"\0" if len(body) % 2 else b"")


def metadata_chunks(aiff: bool) -> tuple[bytes, bytes]:
    """音の塊の前と後ろに足す、付属の塊（DAW が書くものの、小さい見本。中身は、正しい形）。"""
    if aiff:
        def pstring(text: bytes) -> bytes:
            out = bytes([len(text)]) + text
            return out + (b"\0" if len(out) % 2 else b"")

        mark = struct.pack(">H", 2) + struct.pack(">HI", 1, 44100) + pstring(b"start") + struct.pack(">HI", 2, 132300) + pstring("サビ".encode("utf-8"))
        comt = struct.pack(">H", 1) + struct.pack(">IHH", 3900000000, 1, 12) + b"comment here"
        inst = struct.pack(">bbbbbbh", 60, 0, 0, 127, 1, 127, 0) + struct.pack(">hHH", 1, 1, 2) + struct.pack(">hHH", 0, 0, 0)
        before = _chunk(b"NAME", "ドラムのステム".encode("utf-8"), True) + _chunk(b"MARK", mark, True) + _chunk(b"COMT", comt, True)
        return before, _chunk(b"INST", inst, True) + _chunk(b"ANNO", b"note!", True)

    def field(text: bytes, size: int) -> bytes:
        return text[:size].ljust(size, b"\0")

    bext = (field(b"drum stem export", 256) + field(b"SomeDAW", 32) + field(b"REF0001", 32) + field(b"2026-12-26", 10) + field(b"00:00:00", 8)
            + struct.pack("<IIH", 123456, 0, 2) + bytes(64) + struct.pack("<hhhhh", -2300, 700, -100, -1800, -900) + bytes(180)
            + b"A=PCM,F=44100,W=24,M=mono,T=SomeDAW\r\n")
    ixml = ("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<BWFXML><IXML_VERSION>1.61</IXML_VERSION><PROJECT>ドラムの曲</PROJECT>"
            "<NOTE>スネアのステム &amp; そのほか</NOTE><TRACK_LIST><TRACK_COUNT>1</TRACK_COUNT><TRACK><CHANNEL_INDEX>1</CHANNEL_INDEX>"
            "<NAME>Drums</NAME></TRACK></TRACK_LIST></BWFXML>\n").encode("utf-8")
    info = b"INFO" + _chunk(b"INAM", "題名\0".encode("utf-8")) + _chunk(b"IART", b"artist\0") + _chunk(b"ISFT", b"SomeDAW 1.0\0")
    cue = struct.pack("<I", 2) + b"".join(struct.pack("<II4sIII", i + 1, at, b"data", 0, 0, at) for i, at in enumerate((44100, 132300)))
    adtl = b"adtl" + _chunk(b"labl", struct.pack("<I", 1) + "Aメロ\0".encode("utf-8")) + _chunk(b"note", struct.pack("<I", 2) + b"fill here\0")
    smpl = struct.pack("<9I", 0, 0, 22676, 60, 0, 0, 0, 1, 0) + struct.pack("<6I", 0, 0, 1000, 200000, 0, 0)
    before = _chunk(b"bext", bext) + _chunk(b"iXML", ixml) + _chunk(b"LIST", info)
    return before, _chunk(b"cue ", cue) + _chunk(b"LIST", adtl) + _chunk(b"smpl", smpl) + _chunk(b"inst", bytes([60, 0, 0, 0, 127, 1, 127]))


def reshape_audio_file(path: Path, how: str, frame_bytes: int, keep_frames: int) -> None:
    """soundfile で書いた WAV・AIFF のバイト列に、手を入れる（`SHAPED_STEMS` の「手の入れ方」）。
    `frame_bytes` は 1 コマのバイト数、`keep_frames` は、切れたファイル（cut）に残すコマの数。"""
    raw = path.read_bytes()
    aiff = raw[:4] == b"FORM"
    if raw[:4] not in (b"RIFF", b"FORM"):
        raise ValueError(f"{path.name}: WAV でも AIFF でもない")
    size = ">I" if aiff else "<I"
    at, length = 12, 0
    while at + 8 <= len(raw):  # 音の塊を探す
        length = struct.unpack(size, raw[at + 4:at + 8])[0]
        if raw[at:at + 4] == (b"SSND" if aiff else b"data"):
            break
        at += 8 + length + (length & 1)
    else:
        raise ValueError(f"{path.name}: 音の塊が無い")
    end = at + 8 + length + (length & 1)
    if how == "tagged":
        before, after = metadata_chunks(aiff)
        body = raw[12:at] + before + raw[at:end] + raw[end:] + after
        raw = raw[:4] + struct.pack(size, 4 + len(body)) + raw[8:12] + body
    elif how == "streamed" and not aiff and end == len(raw):
        raw = raw[:4] + b"\xff\xff\xff\xff" + raw[8:at + 4] + b"\xff\xff\xff\xff" + raw[at + 8:]
    elif how == "cut" and not aiff and at + 8 + (keep_frames + 1) * frame_bytes <= end:
        raw = raw[:at + 8 + keep_frames * frame_bytes + 4]
    else:
        raise ValueError(f"{path.name}: この形のファイルには、{how} の手を入れられない")
    path.write_bytes(raw)


def python_reference(wav: Path, model: Path, out_dir: Path) -> dict:
    """`analyze_stem.py` と同じ手順（音声ファイルを読む → analyze → save_analysis）。"""
    t0 = time.perf_counter()
    x, sr = load_mono(str(wav), None)
    a = analyze(x, sr, model=model)
    meta = save_analysis(a, out_dir)
    return {"seconds": a.duration, "sr": sr, "hits": len(a.hits), "kit": sum(meta["kit"].values()), "elapsed": time.perf_counter() - t0}


def cmd_make(work: Path, model: Path, seed: int, stems_dir: Path | None, max_stems: int, stem_seconds: float) -> int:
    import soundfile as sf

    folder = work / SUBFOLDER
    folder.mkdir(parents=True, exist_ok=True)
    stems: list[dict] = []
    for i, (name, subtype, seconds, ext) in enumerate(SYNTH_STEMS):
        x, sr = make_stem(name, seconds, seed + 10 * i + 5)
        sf.write(folder / f"{name}.{ext}", x, sr, subtype=subtype)
        stems.append({"name": name, "file": f"{name}.{ext}", "subtype": subtype, "channels": int(x.shape[1])})
    # 小さい音のステムを、json に input_level のあるモデルの写しで解析する（音量をそろえないと、採譜の答えが変わるステム）
    name, base, subtype, seconds, ext, scale = LEVEL_STEM
    x, sr = make_stem(base, seconds, seed + 95)
    sf.write(folder / f"{name}.{ext}", scale * x, sr, subtype=subtype)
    levelled = level_model(work, model)
    quiet, _ = load_mono(str(folder / f"{name}.{ext}"), None)
    if [(h.cls, h.time) for h in transcribe_onnx(quiet, sr, levelled)] == [(h.cls, h.time) for h in transcribe_onnx(quiet, sr, model)]:
        print(f"{name}: 音量をそろえても、採譜の打点が変わらない（検査になっていない）")
        return 1
    stems.append({"name": name, "file": f"{name}.{ext}", "subtype": subtype, "channels": int(x.shape[1]), "model": str(levelled),
                  "model_note": "入力の音量をそろえるモデル（json の input_level）"})
    # json の features に log_scale のあるモデルの写しで解析する（対数メルの床の高さ。採譜の答えが、元のモデルと変わるステム）
    name, base, subtype, seconds, ext, scale = SCALE_STEM
    x, sr = make_stem(base, seconds, seed + 115)
    sf.write(folder / f"{name}.{ext}", scale * x, sr, subtype=subtype)
    wide = scale_model(work, model)
    y, _ = load_mono(str(folder / f"{name}.{ext}"), None)
    if [(h.cls, h.time) for h in transcribe_onnx(y, sr, wide)] == [(h.cls, h.time) for h in transcribe_onnx(y, sr, model)]:
        print(f"{name}: log_scale を変えても、採譜の打点が変わらない（検査になっていない）")
        return 1
    stems.append({"name": name, "file": f"{name}.{ext}", "subtype": subtype, "channels": int(x.shape[1]), "model": str(wide),
                  "model_note": "対数メルの床を変えたモデル（json の features.log_scale）"})
    # 形に手を入れたステム（付属の塊つき、流しながら書いた WAV、途中で切れた WAV）。Python の読む音が、手を入れる前の音
    # （切れたファイルは、その頭）と同じことを、先に確かめる
    for i, (name, base, subtype, seconds, ext, how) in enumerate(SHAPED_STEMS):
        x, sr = make_stem(base, seconds, seed + 155 + 10 * i)
        file = folder / f"{name}.{ext}"
        sf.write(file, x, sr, subtype=subtype)
        plain, _ = sf.read(str(file), dtype="float64", always_2d=True)
        keep = int(CUT_KEEPS * len(plain)) if how == "cut" else len(plain)
        reshape_audio_file(file, how, int(x.shape[1]) * {"PCM_16": 2, "PCM_24": 3}[subtype], keep)
        got, _ = sf.read(str(file), dtype="float64", always_2d=True)
        if got.shape != plain[:keep].shape or not np.array_equal(got, plain[:keep]):
            print(f"{name}: Python の読む音が、手を入れる前の音（頭の {keep} コマ）と違う（読んだのは {len(got)} コマ）")
            return 1
        stems.append({"name": name, "file": f"{name}.{ext}", "subtype": subtype, "channels": int(x.shape[1]), "note": SHAPE_NOTES[how]})
    if stems_dir is not None:  # 本物の録音（評価用のステムのフォルダ）。頭から切って、元と同じ形式で書く
        for d in sorted(p for p in stems_dir.iterdir() if (p / "drums.wav").exists())[:max_stems]:
            subtype = sf.info(str(d / "drums.wav")).subtype
            subtype = subtype if subtype in ("PCM_16", "PCM_24", "FLOAT") else "PCM_24"
            x, sr = sf.read(str(d / "drums.wav"), dtype="float64", always_2d=True)
            x = x[: int(stem_seconds * sr)]
            sf.write(folder / f"{d.name}.wav", x, sr, subtype=subtype)
            stems.append({"name": d.name, "file": f"{d.name}.wav", "subtype": subtype, "channels": int(x.shape[1])})
    # 断るステム: Python は、読む所で断る（C++ が断ることは、run が確かめる）
    refused = []
    for name, base, seconds, text, count in REFUSED_STEMS:
        x, sr = make_stem(base, seconds, seed + 135)
        x = np.asarray(x, dtype=np.float32)
        if text == "数でない値":
            x[1000:1002, 0] = np.nan
            x[5000, 1] = np.inf
        else:
            x[1000, 0] = 1000.5
            x[1001, 0] = -2.0e30
            x[5000:5002, 1] = 1.0e6
            x[7000, 0] = 999.5   # ここから 2 つは、断らない値
            x[7001, 1] = -1000.0
        sf.write(folder / f"{name}.wav", x, sr, subtype="FLOAT")
        try:
            load_mono(str(folder / f"{name}.wav"), None)
        except ValueError as e:
            if text not in str(e) or f"{count} 個" not in str(e):
                print(f"{name}: Python が断った文に、{text}の数（{count} 個）が無い: {e}")
                return 1
            print(f"書き出した: {name}.wav（{text}が {count} 個）、Python: 読む所で断る")
        else:
            print(f"{name}: Python が、{text}の入った音を、断らずに読んだ")
            return 1
        refused.append({"name": name, "file": f"{name}.wav", "count": count, "text": text})
    # 出力の型の違うモデル: Python は、採譜の所で断る（C++ が断ることは、run が確かめる）。ステムは、最初の合成のステム
    bad_model = refused_model(work, model)
    y, sr = load_mono(str(folder / stems[0]["file"]), None)
    try:
        transcribe_onnx(y, sr, bad_model)
    except ValueError as e:
        if REFUSED_MODEL_TEXT not in str(e):
            print(f"{bad_model.name}: Python が断った文に、理由（{REFUSED_MODEL_TEXT}）が無い: {e}")
            return 1
        print(f"書き出した: {bad_model.name}（出力が 8 bit の整数のモデル）、Python: 採譜の所で断る")
    else:
        print(f"{bad_model.name}: Python が、出力の型の違うモデルを、断らずに採譜した")
        return 1
    refused_models = [{"name": REFUSED_MODEL_NAME, "model": str(bad_model), "file": stems[0]["file"]}]
    for stem in stems:
        info = python_reference(folder / stem["file"], Path(stem.get("model") or model), folder / f"python_{stem['name']}")
        stem.update(info)
        print(f"書き出した: {stem['file']}（{info['seconds']:.1f} 秒、{info['sr']} Hz、{stem['channels']} ch、{stem['subtype']}）、"
              f"Python: 打 {info['hits']}、キットの音 {info['kit']}、所要 {info['elapsed']:.1f} 秒")
    (work / "pipeline_stems.json").write_text(json.dumps({"model": str(model), "stems": stems, "refused": refused, "refused_models": refused_models},
                                                         ensure_ascii=False, indent=2),
                                              encoding="utf-8")
    return 0


def refused_model(work: Path, model: Path) -> Path:
    """断るモデル（出力が 8 bit の整数）と、その json を、作業フォルダの `refused_model/` に置いて、そのパスを返す。"""
    import base64

    out = work / "refused_model" / f"{REFUSED_MODEL_NAME}.onnx"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(base64.b64decode(REFUSED_MODEL_BASE64))
    meta = {"features": json.loads(model.with_suffix(".json").read_text(encoding="utf-8"))["features"], "classes": ["kick", "snare", "hihat"],
            "threshold": 0.5}
    out.with_suffix(".json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    return out


def compare(work: Path, stem: dict) -> tuple[bool, str]:
    name = stem["name"]
    py_dir, cpp_dir = work / SUBFOLDER / f"python_{name}", work / SUBFOLDER / f"cpp_{name}"
    lines = [f"{stem['file']}: {stem['seconds']:.1f} 秒、{stem['sr']} Hz、{stem['channels']} ch、{stem['subtype']}"
             + (f"、{stem.get('model_note') or 'モデルの写し'}" if stem.get("model") else "") + (f"、{stem['note']}" if stem.get("note") else "")]
    problems: list[str] = []
    for found, line in (compare_kit_folders(py_dir, cpp_dir), compare_result_files(py_dir, cpp_dir)):
        problems += found
        if line:
            lines.append("    " + line)
    if (cpp_dir / "analysis.json").exists():
        got = json.loads((cpp_dir / "analysis.json").read_text(encoding="utf-8"))
        want = json.loads((py_dir / "analysis.json").read_text(encoding="utf-8"))
        lines.append("    打の数: " + " ".join(f"{c} {n}" for c, n in want["hits"].items())
                     + f"  所要: C++ {sum(got.get('timings_sec', {}).values()):.1f} 秒／Python {sum(want['timings_sec'].values()):.1f} 秒")
    if problems:
        lines.append("    ← " + "、".join(problems))
    return not problems, "\n".join(lines)


def cmd_check(work: Path) -> int:
    ok = True
    for stem in json.loads((work / "pipeline_stems.json").read_text(encoding="utf-8"))["stems"]:
        good, text = compare(work, stem)
        print(text)
        ok &= good
    print("一致" if ok else "不一致")
    return 0 if ok else 1


def cmd_run(work: Path, model: Path, tool: Path, seed: int, stems_dir: Path | None, max_stems: int, stem_seconds: float, threads: int) -> int:
    """make → C++ のプログラム → check を続けて行う。"""
    import subprocess

    if cmd_make(work, model, seed, stems_dir, max_stems, stem_seconds) != 0:
        return 1
    folder = work / SUBFOLDER
    for stem in json.loads((work / "pipeline_stems.json").read_text(encoding="utf-8"))["stems"]:
        name = stem["name"]
        cmd = [str(tool), str(folder / stem["file"]), str(folder / f"cpp_{name}"), "--model", str(stem.get("model") or model)]
        if threads > 0:
            cmd += ["--threads", str(threads)]
        r = subprocess.run(cmd)
        if r.returncode != 0:
            print(f"{tool.name} が失敗した（{name}、終了コード {r.returncode}）")
            return 1
    for stem in json.loads((work / "pipeline_stems.json").read_text(encoding="utf-8"))["refused"]:
        problem = refusal_problem(tool, folder / stem["file"], folder / f"cpp_{stem['name']}", model, (stem["text"], f"{stem['count']} 個"),
                                  f"{stem['text']}の入った音")
        if problem:
            print(f"{stem['file']}: {problem}")
            return 1
        print(f"{stem['file']}: Python も C++ も、読む所で断る（{stem['text']}が {stem['count']} 個）")
    for bad in json.loads((work / "pipeline_stems.json").read_text(encoding="utf-8"))["refused_models"]:
        problem = refusal_problem(tool, folder / bad["file"], folder / f"cpp_{bad['name']}", Path(bad["model"]), (REFUSED_MODEL_TEXT,),
                                  "出力の型の違うモデル")
        if problem:
            print(f"{Path(bad['model']).name}: {problem}")
            return 1
        print(f"{Path(bad['model']).name}: Python も C++ も、採譜の所で断る（出力が、単精度の浮動小数点ではない）")
    return cmd_check(work)


def refusal_problem(tool: Path, wav: Path, out_dir: Path, model: Path, texts: tuple[str, ...], what: str) -> str:
    """断るはずの入力（`what`: 数でない値の入った音、桁外れに大きい値の入った音、出力の型の違うモデル）を、C++ のプログラムが断るか（断るなら空の文字列。断らないなら、
    何が違うか）。断った文に、`texts` の全部が入っていること。"""
    import subprocess

    r = subprocess.run([str(tool), str(wav), str(out_dir), "--model", str(model)], capture_output=True)
    said = r.stderr.decode("utf-8", errors="replace")  # C++ は、Windows でも UTF-8 で書く（Tools/Console.h）
    if r.returncode == 0:
        return f"{tool.name} が、{what}を、断らずに解析した"
    if any(t not in said for t in texts):
        return f"{tool.name} が断った文に、理由（{'、'.join(texts)}）が無い（終了コード {r.returncode}）: {said.strip()[:300]}"
    if (out_dir / "kit.json").exists():
        return f"{tool.name} が、断ったのに、キットを書いた"
    return ""


def _folder_files(folder: Path) -> dict[str, bytes]:
    return {p.relative_to(folder).as_posix(): p.read_bytes() for p in sorted(folder.rglob("*")) if p.is_file()}


def folder_difference(reference: Path, other: Path) -> list[str]:
    """2 つの結果のフォルダの、違う所（無ければ、空）。どのファイルも、バイト単位で比べる。`analysis.json` だけは、所要時間
    （`timings_sec`。回ごとに違う）を除いて、中身で比べる。"""
    a, b = _folder_files(reference), _folder_files(other)
    problems = [f"ファイルが無い: {name}" for name in a if name not in b] + [f"余分なファイル: {name}" for name in b if name not in a]
    for name in a:
        if name not in b or a[name] == b[name]:
            continue
        if name == "analysis.json":
            x, y = json.loads(a[name].decode("utf-8")), json.loads(b[name].decode("utf-8"))
            x.pop("timings_sec", None)
            y.pop("timings_sec", None)
            if x == y:
                continue
        problems.append(f"中身が違う: {name}")
    return problems


def cmd_real(work: Path, model: Path, tool: Path, stems_dir: Path, max_stems: int, stem_seconds: float, threads: int,
             keep: bool = False) -> int:
    """本物のモデルと、本物の録音（`stems_dir` の、`drums.wav` のあるフォルダ）だけで、Python と C++ を比べる。

    `max_stems` が 0 以下なら全部、`stem_seconds` が 0 以下なら、頭から終わりまで。合成のステムと、断る入力は、通さない（`run`）。
    一致したステムの写しと、2 つの結果のフォルダは、比べた後で消す（100 本で 2 GB を超える。`keep` なら残す）。食い違ったものは残す。
    """
    import shutil
    import subprocess

    import soundfile as sf

    folder = work / SUBFOLDER
    folder.mkdir(parents=True, exist_ok=True)
    dirs = sorted(p for p in stems_dir.iterdir() if (p / "drums.wav").exists())
    if max_stems > 0:
        dirs = dirs[:max_stems]
    if not dirs:
        print(f"{stems_dir}: `drums.wav` のあるフォルダが無い")
        return 1
    stems: list[dict] = []
    ok = True
    totals = {"seconds": 0.0, "hits": 0, "kit": 0}
    for d in dirs:
        subtype = sf.info(str(d / "drums.wav")).subtype
        subtype = subtype if subtype in ("PCM_16", "PCM_24", "FLOAT") else "PCM_24"
        x, sr = sf.read(str(d / "drums.wav"), dtype="float64", always_2d=True)
        if stem_seconds > 0:
            x = x[: int(stem_seconds * sr)]
        sf.write(folder / f"{d.name}.wav", x, sr, subtype=subtype)
        stem = {"name": d.name, "file": f"{d.name}.wav", "subtype": subtype, "channels": int(x.shape[1])}
        results = (folder / f"python_{d.name}", folder / f"cpp_{d.name}")
        for out in results:  # 前の回の結果が残っていると、古いファイルを比べてしまう
            shutil.rmtree(out, ignore_errors=True)
        stem.update(python_reference(folder / stem["file"], model, results[0]))
        cmd = [str(tool), str(folder / stem["file"]), str(results[1]), "--model", str(model)]
        if threads > 0:
            cmd += ["--threads", str(threads)]
        r = subprocess.run(cmd, capture_output=True)
        if r.returncode != 0:
            said = r.stderr.decode("utf-8", errors="replace").strip()[-300:]  # C++ は、Windows でも UTF-8 で書く（Tools/Console.h）
            print(f"{stem['file']}: {tool.name} が失敗した（終了コード {r.returncode}）: {said}")
            stem["same"] = False
            ok = False
        else:
            good, text = compare(work, stem)
            print(text, flush=True)
            stem["same"] = good
            ok &= good
            if good and not keep:
                for out in results:
                    shutil.rmtree(out, ignore_errors=True)
                (folder / stem["file"]).unlink(missing_ok=True)
        stems.append(stem)
        for k in totals:
            totals[k] += stem[k]
    (work / "pipeline_real.json").write_text(json.dumps({"model": str(model), "stems_dir": str(stems_dir), "stems": stems, "all_same": ok},
                                                        ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{len(stems)} 本（合わせて {totals['seconds']:.0f} 秒、打 {totals['hits']}、キットの音 {totals['kit']}）、モデル {model.name}: "
          + ("一致" if ok else "不一致"))
    return 0 if ok else 1


def cmd_module(work: Path, model: Path, tool: Path, host: Path, module: Path, seed: int, seconds: float) -> int:
    """プラグインと同じ形（ホストの実行ファイルとは別のフォルダの共有ライブラリの中で、解析する）でも、実行ファイルでの解析と、
    同じ結果のフォルダができることを確かめる。

    実行ファイル（`tool` ＝ AnalyzeStem）は、ONNX Runtime が隣にある。プラグインは、DAW の実行ファイルとは別のフォルダの DLL で、
    読み込みのコードが、DLL の中にある。`host`（ModuleHostTest）が、`module`（AnalyzeStemModule）を、絶対パスで読み込んで、
    解析 → 外す → 読み込み直す → 解析、をする。ホストが確かめること（ONNX Runtime を、モジュールの隣から読み込む。Windows では、
    ホストが先に読み込んだ実行時 DLL につながる、モジュールが外れる）は、ホストの出力の「○／×」と、終了コードで見る。
    """
    import shutil
    import subprocess

    import soundfile as sf

    folder = work / SUBFOLDER
    folder.mkdir(parents=True, exist_ok=True)
    wav, exe_out, module_out = folder / "module_stem.wav", folder / "exe_out", folder / "module_out"
    x, sr = make_stem("mono_44100", seconds, seed + 11)
    sf.write(wav, x, sr, subtype="PCM_16")
    for out in (exe_out, module_out):
        shutil.rmtree(out, ignore_errors=True)

    r = subprocess.run([str(tool), str(wav), str(exe_out), "--model", str(model)], capture_output=True)
    if r.returncode != 0:
        print(f"{tool.name} が失敗した（終了コード {r.returncode}）: {r.stderr.decode('utf-8', errors='replace').strip()}")
        return 1
    print(f"{tool.name}（実行ファイル）で解析した: {exe_out}")

    r = subprocess.run([str(host), str(module), str(wav), str(model), str(module_out)], capture_output=True)
    text = r.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")  # Windows のプログラムの出力は、行の終わりが CRLF
    print(text.rstrip())
    if r.stderr.strip():
        print(r.stderr.decode("utf-8", errors="replace").replace("\r\n", "\n").rstrip())
    lines = text.strip().splitlines()
    if r.returncode != 0 or not lines or lines[-1].strip() != "合格":
        print(f"{host.name} が不合格（終了コード {r.returncode}。3221225477 は、アクセス違反で落ちた）")
        return 1
    if any(line.lstrip().startswith("×") for line in lines):
        print(f"{host.name} の出力に「×」がある")
        return 1

    ok = True
    for name in ("round1", "round2"):
        problems = folder_difference(exe_out, module_out / name)
        n = len(_folder_files(module_out / name)) if (module_out / name).is_dir() else 0
        print(f"モジュールの {name}（ファイル {n} 個）: " + ("実行ファイルでの結果と同じ" if not problems else "実行ファイルでの結果と違う: " + "、".join(problems[:8])))
        ok = ok and not problems
    print("一致" if ok else "不一致")
    return 0 if ok else 1


def cpu_name() -> str:
    """この計算機の CPU の名前（所要時間を読むときの手掛かり。CI の計算機は、回によって CPU が違う）。取れなければ空。"""
    import platform

    try:
        if sys.platform == "win32":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
                return str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
        if sys.platform == "darwin":
            import subprocess

            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="replace").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:  # 名前が取れなくても、計測は続ける
        pass
    return platform.processor()


def cmd_time(work: Path, model: Path, tool: Path, seed: int, seconds: float, limit: float, threads: int) -> int:
    """長い合成のステムを C++ のプログラムで解析して、所要時間を出す。`limit` 秒（0 より大きいとき）を超えたら 1 を返す。"""
    import os
    import shutil
    import subprocess

    import soundfile as sf

    folder = work / SUBFOLDER
    folder.mkdir(parents=True, exist_ok=True)
    wav, out_dir = folder / "long.wav", folder / "cpp_long"
    x, sr = make_stem("mono_44100", seconds, seed + 7)
    sf.write(wav, x, sr, subtype="PCM_16")
    shutil.rmtree(out_dir, ignore_errors=True)
    cmd = [str(tool), str(wav), str(out_dir), "--model", str(model)]
    if threads > 0:
        cmd += ["--threads", str(threads)]
    t0 = time.perf_counter()
    r = subprocess.run(cmd)
    elapsed = time.perf_counter() - t0
    if r.returncode != 0:
        print(f"{tool.name} が失敗した（終了コード {r.returncode}）")
        return 1
    hits = json.loads((out_dir / "analysis.json").read_text(encoding="utf-8"))["hits"]
    cpu = cpu_name()
    print(f"{x.shape[0] / sr:.0f} 秒のステム（{sr} Hz、打 {sum(hits.values())}: " + " ".join(f"{c} {n}" for c, n in hits.items())
          + f"）の解析: {elapsed:.1f} 秒（プログラムの起動から終了まで。この計算機のコアの数 {os.cpu_count()}"
          + (f"、CPU {cpu}" if cpu else "") + (f"、スレッド {threads}" if threads > 0 else "") + "）")
    if limit > 0 and elapsed > limit:
        print(f"上限の {limit:.0f} 秒を超えた")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=("make", "check", "run", "time", "module", "real"))
    ap.add_argument("work_dir", help="検査用のステムと、Python・C++ の結果を置くフォルダ")
    ap.add_argument("--model", default=str(DEFAULT_MODEL), help="ONNX の採譜モデル（同じ名前の .json が要る）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tool", default=None, help="AnalyzeStem の実行ファイル（run、time、module、real）")
    ap.add_argument("--host", default=None, help="ModuleHostTest の実行ファイル（module）")
    ap.add_argument("--module", default=None, help="AnalyzeStemModule の共有ライブラリ（module。ホストとは別のフォルダにあること）")
    ap.add_argument("--threads", type=int, default=0, help="AnalyzeStem のスレッドの数（run、time、real。0 ならコアの数）")
    ap.add_argument("--seconds", type=float, default=180.0, help="所要時間を測るステムの長さ（time）")
    ap.add_argument("--limit", type=float, default=0.0, help="所要時間の上限（秒。time。超えたら終了コード 1。0 なら測るだけ）")
    ap.add_argument("--stems-dir", default=None, help="本物の録音でも比べるときの、評価用のステムのフォルダ（例: data/egmd_stems。real では必ず）")
    ap.add_argument("--max-stems", type=int, default=None, help="本物の録音の本数（make・run の既定は 2。real の既定は全部 ＝ 0）")
    ap.add_argument("--stem-seconds", type=float, default=None,
                    help="本物の録音を、頭から何秒使うか（make・run の既定は 30。real の既定は、終わりまで ＝ 0）")
    ap.add_argument("--keep", action="store_true", help="real で、一致したステムの写しと結果のフォルダも残す（既定は、比べた後で消す）")
    args = ap.parse_args(argv)
    work = Path(args.work_dir)
    stems_dir = Path(args.stems_dir) if args.stems_dir else None
    is_real = args.command == "real"
    max_stems = args.max_stems if args.max_stems is not None else 0 if is_real else 2
    stem_seconds = args.stem_seconds if args.stem_seconds is not None else 0.0 if is_real else 30.0
    if args.command == "make":
        return cmd_make(work, Path(args.model), args.seed, stems_dir, max_stems, stem_seconds)
    if args.command in ("run", "time", "module", "real") and not args.tool:
        ap.error(f"{args.command} には --tool が要る")
    if args.command == "run":
        return cmd_run(work, Path(args.model), Path(args.tool), args.seed, stems_dir, max_stems, stem_seconds, args.threads)
    if is_real:
        if stems_dir is None:
            ap.error("real には --stems-dir が要る")
        return cmd_real(work, Path(args.model), Path(args.tool), stems_dir, max_stems, stem_seconds, args.threads, args.keep)
    if args.command == "module":
        if not args.host or not args.module:
            ap.error("module には --host と --module が要る")
        return cmd_module(work, Path(args.model), Path(args.tool), Path(args.host), Path(args.module), args.seed, min(args.seconds, 16.0))
    if args.command == "time":
        return cmd_time(work, Path(args.model), Path(args.tool), args.seed, args.seconds, args.limit, args.threads)
    return cmd_check(work)


if __name__ == "__main__":
    raise SystemExit(main())
