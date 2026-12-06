# plugin — JUCE のプラグイン（Phase 1 の最小版）

Python の解析が作ったキット（`kit.json` と代表音の WAV）を読み、MIDI で鳴らす VST3／Standalone。Phase 0 では「コード合成の 3 音を鳴らすだけの空のプラグイン」で、Phase 1 で `KitModel` と自前のボイス管理を足した。

## 中身

| ファイル | 役目 |
|---|---|
| `Source/KitModel.h/.cpp` | キットのデータ（計画書のモジュール `KitModel`）。`kit.json` を読み、WAV をメモリに載せる。種類（kick／snare／hihat／tom／cymbal）→ GM ノート（36／38／42／45／49。周辺のノートも同じ種類に寄せる）。読み込みはメッセージスレッド |
| `Source/SampleEngine.h/.cpp` | 音を鳴らすエンジン（`Engine` の最小版）。32 ボイスの固定プール。**鳴らし方は Python の参照実装（`analysis/drumeval/extract.py` の `render_midi`）と同じ**: 強さ 1〜127 → 目標のピーク dB（`kit.json` の `level_range_db` の範囲で dB に線形）→ ピークが最も近い音を選び、残りの差を音量で合わせる（持ち上げは +12 dB まで）。シンバル以外は、同じ種類の次の打の立ち上がりから 5 ms で前の音を止める（チョーク）。キットの差し替えはロックの試行で受け渡し、音を鳴らすスレッドではメモリ確保・ロック待ち・ファイル入出力をしない |
| `Source/BuiltInSounds.*` | コード合成の仮の音（`kit.json` が無いときの既定のキット） |
| `Source/PluginProcessor.*`、`PluginEditor.*` | パラメータ（Gain）、状態の保存（キットのパスを含む）、画面（「kit.json を読む」「仮の音に戻す」、キットの内訳の表示） |
| `Source/Analysis/Features.h/.cpp` | 解析の入口（計画書のモジュール `Analyzer` の最初の部分）。間引き、対数メル、確率から打点を拾う処理。**Python の参照実装（`analysis/drumeval/features.py`、`infer.py`）と同じ結果を出す**（`scipy.signal.resample_poly` と `stft` の決まりをそのまま移した）。JUCE に依らない |
| `Source/Analysis/Transcriber.h/.cpp` | 採譜（ステム → 打点）。ONNX のモデルを ONNX Runtime（MIT）で動かす。裏のスレッドで呼ぶ（音を鳴らすスレッドでは呼ばない）。先に `loadOnnxRuntime` を呼んでおく。ONNX Runtime の利用状況の送信（テレメトリ）は、API でも切る |
| `Source/Analysis/OnnxRuntimeLoader.h/.cpp` | ONNX Runtime の共有ライブラリを、**リンクせずに、実行時に絶対パスで読み込む**（`loadOnnxRuntime`。既定は、実行ファイルやプラグインの本体の隣。ビルドがそこに写す）。プラグインは DAW のプロセスの中で動くので、リンクしておくと、Windows に元から入っている古い `onnxruntime.dll`（System32）や、他のプラグインが読み込んだ別の版を掴む。絶対パスなら、別の版が既に読み込まれていても、隣のファイルを使う（CI の transcribe-parity で、別の ONNX Runtime を先に読み込んだ状態でも同じ結果になることを確かめている）。ライブラリが無くても、プラグインそのものは読み込める。読み込む前に、利用状況の送信を切る環境変数を置く。JUCE に依らない |
| `Source/Analysis/Nmfd.h/.cpp`（と `Fft.*`、`NumpyRandom.*`、`Parallel.h`、`Types.*`） | パート分け（計画書の解析 ③。打点で縛った NMFD）。**Python の参照実装（`analysis/drumeval/nmfd.py` の `separate`）と同じ結果を出す**（倍精度。`scipy.signal.stft`／`istft` の決まりと、`numpy.random.default_rng` の乱数の列をそのまま移した。差は丸めの分だけ）。重い行列の積はスレッドに分けるが、足す順を固定してあるので、スレッドの数に依らず同じ結果になる。進み具合を受け取る関数が false を返すと途中で止まる。JUCE にも ONNX Runtime にも依らない（`Source/Analysis/CMakeLists.txt` だけでビルドできる） |
| `Source/Analysis/Extract.h/.cpp` | 打点の合わせ直し（種類ごとの立ち上がりの形に、相互相関でそろえる）、音の無い打の除外、一打の切り出し、キット作り（音量の順の区分から普通の音を 1 つずつ）、強さ ↔ 音量。**Python の参照実装（`analysis/drumeval/extract.py` のうち、製品の経路が使う部分）と同じ結果を出す**（`numpy` の足し方・中央値・百分位・`fft.rfft` の決まりをそのまま移した）。JUCE に依らない |
| `Source/Analysis/Analyzer.h/.cpp` | 解析の全体（計画書のモジュール `Analyzer`）。ステムと打点 → パート分け → 打点の合わせ直し → 切り出し → キット → 強さ。**Python の `drumeval.analyzer.analyze` と同じ結果を出す**。進み具合を受け取る関数が false を返すと途中で止まる。裏のスレッドで呼ぶ。JUCE に依らない |
| `Source/Analysis/KitFile.h/.cpp` | キットをフォルダに書く（`kit.json` と 24 bit の WAV）。Python の `save_kit` と同じ形式・同じ丸め方（libsndfile と同じ）なので、`KitModel` と Python がそのまま読める。JUCE に依らない |
| `Tools/TranscribeTest.cpp` | DAW 無しで採譜を通す確認用のコンソールプログラム（WAV → 対数メル → 推論 → 打点）。途中の値も書き出し、**Python の `transcribe_onnx` と突き合わせる**（`analysis/transcribe_parity.py`。6 通りのサンプリング周波数で、対数メルと確率の差 0、打点も同じ。Windows（MSVC）と Linux の CI で確認、2026-11-17）。`--preload-library <ファイル>` で、別の ONNX Runtime を先に読み込んだ場面を作れる |
| `Tools/AnalyzeTest.cpp`（と `WavFile.h`） | DAW 無しで解析（パート分け → 打点の合わせ直し → 切り出し → キット → 強さ）を通す確認用のコンソールプログラム（WAV と打点の CSV → キットのフォルダ、合わせ直した打点、パート別の波形）。JUCE を使わない。**Python の `analyze` と突き合わせる**（`analysis/analyze_parity.py`。合成音 3 本と E-GMD の実録音 14 本で、打の数・種類・強さは同じ、時刻の差は 1e-14 秒以下、キットは同じ音を選び、波形の差は 1e-14 以下、書き出した 24 bit の WAV は全サンプルが同じ値。Windows（MSVC）と Linux の CI） |
| `Tools/KitRenderTest.cpp` | DAW 無しでエンジンを通す確認用のコンソールプログラム（`kit.json` → 8 ビートの MIDI → WAV）。`--events 打点.csv`（1 行に「サンプル位置,ノート番号,強さ」）で任意の打点を鳴らし、音量をそろえずに 32 bit float で書く。CI では Python の `make_demo_kit.py` が作ったキットで毎回通し、**同じ打点を Python の `render_midi` で鳴らした音と 1 サンプル単位で比べる**（`analysis/engine_parity.py`。差の最大 5e-7） |

## ビルド（Windows、Visual Studio 2022）

```
cmake -S plugin -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --target DrumSamplerPlugin_VST3 DrumSamplerPlugin_Standalone KitRenderTest
```

出力: `build/DrumSamplerPlugin_artefacts/Release/VST3/DrumSamplerPlugin.vst3`、`.../Standalone/DrumSamplerPlugin.exe`、`build/KitRenderTest_artefacts/Release/KitRenderTest.exe`

ビルドせずに試すなら、GitHub Actions の `build` の成果物 `DrumSamplerPlugin-windows-standalone`（exe）と `DrumSamplerPlugin-windows-vst3` を使う。

JUCE は CMake の FetchContent で `8.0.15` を取る。手元の JUCE を使うなら `-DJUCE_SOURCE_DIR=<JUCE のフォルダ>`。

### 採譜の確認用のプログラム（ONNX Runtime）

```
cmake -S plugin -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --target TranscribeTest
build\TranscribeTest_artefacts\Release\TranscribeTest.exe analysis\models\crnn_egmd_v5.onnx data\stems\a07\drum.wav out_a07
```

`out_a07\hits.csv` に打点（時刻・種類・確率）、`info.json` に各段の所要時間が出る。モデルの設定は `.onnx` と同じ名前の `.json` から読む。
ONNX Runtime は公式の配布物（NuGet のパッケージ、`1.31.0`。CI では Python 側の `onnxruntime` も同じ版にする）を CMake が取ってくる（最初の 1 回、160 MB）。手元のものを使うなら `-DONNXRUNTIME_ROOT=<include と lib のあるフォルダ>`。
ONNX Runtime にはリンクしない。ビルドが共有ライブラリ（Windows は `onnxruntime.dll`）を実行ファイルの隣に写し、実行時にそこから絶対パスで読み込む（`Source/Analysis/OnnxRuntimeLoader.*`。Windows に元から入っている古い `onnxruntime.dll` や、他のプラグインが読み込んだ別の版を掴まないように）。
3 分のステム（44.1 kHz）で、間引き 0.09 秒、対数メル 0.88 秒、推論 0.12 秒（合成音で学習した小さいモデル。クラウドの Linux、4 コア）。CI の Windows では 30 秒のステムで 0.013 秒、0.036 秒、0.017 秒。
プラグイン本体にはまだ入れていない（確認用のプログラムだけ）。

## キットを鳴らす

1. 実ステムからキットと MIDI を作る（解析の参照実装。代表音は種類ごとに 24 音）。

   ```
   python analysis\analyze_stem.py data\stems\a04\drum.wav data\kits\a04 --model analysis\models\crnn_egmd_v5.onnx --start 71 --seconds 60 --preview
   ```

   `data\kits\a04\kit.json`、`kick\`、`snare\`… の WAV、`hits.mid`（打点。時刻は元のステムの先頭から、120 BPM）ができる。`--preview` を付けると、
   このキットを `hits.mid` だけで鳴らした音（`preview_midi.wav`。プラグインで鳴る音の予想）と、同じ区間の元の音（`original_cut.wav`）も書く。
   `--start` は解析を始める位置（秒。`run_eval.py` の表の「開始秒」か、曲フォルダの `start.txt` の値。a04 は 71）、`--seconds` は解析する長さ（省略すると最後まで）。合成音のデモなら `python analysis\make_demo_kit.py data\kits\demo`。

2. DAW でプラグイン（VST3）を立ち上げ、「kit.json を読む」からその `kit.json` を選ぶ。画面に、種類ごとの音の数と、強さ 1〜127 が対応する音量の範囲が出る。
3. DAW のテンポを 120 BPM にして、`hits.mid` をプラグインのトラックの先頭（1 小節目の頭）に置く。元のステム（`drum.wav`）を別のトラックの先頭に置けば、
   切り替えて聞き比べられる。プラグインは 2 ms の遅れをホストに伝えるので、立ち上がりは元のステムと同じ位置に来る。
4. MIDI の 36（キック）、38（スネア）、42（ハイハット）、45（タム）、49（シンバル）で鳴る。強さ 127 がその曲のその種類の最も大きい打、1 がそこから 30 dB 下
   （それより小さい打がある曲では、その音量）。

DAW 無しで確かめるなら:

```
build\KitRenderTest_artefacts\Release\KitRenderTest.exe data\stems\a07\kit\kit.json out.wav 8
```

## pluginval

```
pluginval --strictness-level 5 --validate-in-process --validate build/DrumSamplerPlugin_artefacts/Release/VST3/DrumSamplerPlugin.vst3
```

GitHub Actions（`.github/workflows/build.yml`）で Windows は pluginval、Linux は `KitRenderTest` の通しと Python の参照実装との一致、macOS はコンパイルの確認。採譜の一致は `transcribe-parity.yml`（Windows と Linux で `TranscribeTest` をビルドし、Python と比べる）。参照実装の側（`analysis/drumeval/extract.py` など）だけを変えたときは `engine-parity.yml` が同じ一致の検査をする。Linux では画面のテストを除いた pluginval（`--skip-gui-tests`）が SUCCESS（2026-11-03、鳴らし方を変えた後の 2026-11-16 も）。

## ライセンスの注意

- JUCE は AGPLv3 と商用ライセンスの二本立て。JUCE 8 の Starter（年 $20,000 まで）はスプラッシュ画面不要。販売前の条件は `docs/phase0/ライセンス一覧.md`。
- VST3 SDK は JUCE に同梱。JUCE 8.0.15 の同梱版は 3.8.0 で MIT。VST の名称・ロゴを使うなら Steinberg の商標ガイドラインに従う。
- ONNX Runtime は MIT。ビルドのときに、NuGet の公式パッケージ（Microsoft.ML.OnnxRuntime 1.31.0。160 MB）を取ってくる（`cmake/OnnxRuntime.cmake`。SHA-512 を確かめる。手元のものを使うなら `-DONNXRUNTIME_ROOT=<include と lib のあるフォルダ>`）。**公式の配布物は、利用状況を Microsoft に送る機能（テレメトリ）が既定で有効**（1.31.0 で確認）。このリポジトリでは初期化の前に切っている。製品では、テレメトリ無しで自前ビルドするかを販売前に決める（`docs/phase0/ライセンス一覧.md` の 6）。

## 次の段階

解析は、採譜（対数メルと CRNN の推論）も、その後の段（パート分け、打点の合わせ直し、切り出し、キット、強さ）も C++ に移した（上の `Source/Analysis`。どちらも確認用のプログラムで Python と突き合わせてある）。次は、これをプラグイン本体から裏のスレッドで呼ぶ: ステムを落とす → 採譜 → 解析 → `KitModel` に渡して鳴らす。進み具合の表示と、途中で止める操作を付ける（`docs/plan/Phase1作業順.md` の段階 2）。
