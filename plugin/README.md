# plugin — JUCE のプラグイン（Phase 1 の最小版）

ドラムのステムを解析してキット（`kit.json` と代表音の WAV）と打点の MIDI（`hits.mid`）を作り、MIDI で鳴らす VST3／Standalone。解析は裏のスレッドで走り、進み具合が出て、途中で止められる（Phase 1 の段階 2。2026-12-06）。Python の解析（`analysis/analyze_stem.py`）が作ったキットも、そのまま読める。Phase 0 では「コード合成の 3 音を鳴らすだけの空のプラグイン」だった。

## 中身

| ファイル | 役目 |
|---|---|
| `Source/KitModel.h/.cpp` | キットのデータ（計画書のモジュール `KitModel`）。`kit.json` を読み、WAV をメモリに載せる。種類（kick／snare／hihat／tom／cymbal）→ GM ノート（36／38／42／45／49。周辺のノートも同じ種類に寄せる）。読み込みはメッセージスレッド |
| `Source/SampleEngine.h/.cpp` | 音を鳴らすエンジン（`Engine` の最小版）。32 ボイスの固定プール。**鳴らし方は Python の参照実装（`analysis/drumeval/extract.py` の `render_midi`）と同じ**: 強さ 1〜127 → 目標のピーク dB（`kit.json` の `level_range_db` の範囲で dB に線形）→ ピークが最も近い音を選び、残りの差を音量で合わせる（持ち上げは +12 dB まで）。シンバル以外は、同じ種類の次の打の立ち上がりから 5 ms で前の音を止める（チョーク）。キットの差し替えはロックの試行で受け渡し、音を鳴らすスレッドではメモリ確保・ロック待ち・ファイル入出力をしない |
| `Source/BuiltInSounds.*` | コード合成の仮の音（`kit.json` が無いときの既定のキット） |
| `Source/PluginProcessor.*`、`PluginEditor.*` | パラメータ（Gain）、状態の保存（キットのパスを含む）、解析の開始と中止（`startAnalysis`、`cancelAnalysis`）、終わったキットの読み込み。画面は最小版: 「ステムを解析…」、採譜モデルを選ぶ、進み具合と「中止」、「kit.json を読む」「仮の音に戻す」「キットのフォルダを開く」、キットの内訳。ステム・`kit.json`・`.onnx` は画面に落としてもよい。画面の作り込み（4 画面、A/B ボタン、採譜の修正）は段階 4 |
| `Source/StemAnalysis.h/.cpp` | ステム 1 本 → 結果のフォルダ（`kit.json` と WAV、`hits.mid`、`analysis.json`）を 1 回の呼び出しで通す関数 `analyzeStem`: 音声ファイルを読む（JUCE）→ 採譜 → 解析 → 書き出し。**Python の `analyze_stem.py`（`analyze` → `save_analysis`）と同じフォルダを作る**（`analysis/pipeline_parity.py`）。WAV と FLAC は、整数のまま読んで 2^(bit 数 − 1) で割るので、Python（libsndfile）と同じ値になる（JUCE の単精度での読み方は、32 bit の整数で下の桁が落ちる）。10 分より長いファイルは断る（パート分けのメモリが長さに比例する。3 分で 0.55 GB）。例外は投げず、失敗の理由を文で返す |
| `Source/AnalysisJob.h/.cpp` | `analyzeStem` を裏のスレッドで動かす（プロセッサーが 1 つ持つ）。進み具合は atomic で渡し、画面はタイマーで読む。終わりは、メッセージスレッドで知らせる。中止のときと、プラグインを閉じるときは、止める合図を出して止まるのを待つ（スレッドを強制終了しない）。パート分けの間は 1 回の更新ごと（3 分の曲で 0.4 秒ほど）に合図を見る。採譜の間（1〜2 秒）は見ない |
| `Source/Text.h` | `drum::utf8()`。**日本語の文字列を JUCE に渡すときは、これを通す**（`juce::String ("日本語")` や `"日本語" + juce::String` は、バイト列を ASCII として読むので文字化けする。MSVC には `/utf-8` を付けてある） |
| `Source/Analysis/Features.h/.cpp` | 解析の入口（計画書のモジュール `Analyzer` の最初の部分）。間引き、対数メル、確率から打点を拾う処理。**Python の参照実装（`analysis/drumeval/features.py`、`infer.py`）と同じ結果を出す**（`scipy.signal.resample_poly` と `stft` の決まりをそのまま移した）。JUCE に依らない |
| `Source/Analysis/Transcriber.h/.cpp` | 採譜（ステム → 打点）。ONNX のモデルを ONNX Runtime（MIT）で動かす。裏のスレッドで呼ぶ（音を鳴らすスレッドでは呼ばない）。先に `loadOnnxRuntime` を呼んでおく。ONNX Runtime の利用状況の送信（テレメトリ）は、API でも切る |
| `Source/Analysis/OnnxRuntimeLoader.h/.cpp` | ONNX Runtime の共有ライブラリを、**リンクせずに、実行時に絶対パスで読み込む**（`loadOnnxRuntime`。既定は、実行ファイルやプラグインの本体の隣。ビルドがそこに写す）。プラグインは DAW のプロセスの中で動くので、リンクしておくと、Windows に元から入っている古い `onnxruntime.dll`（System32）や、他のプラグインが読み込んだ別の版を掴む。絶対パスなら、別の版が既に読み込まれていても、隣のファイルを使う（CI の transcribe-parity で、別の ONNX Runtime を先に読み込んだ状態でも同じ結果になることを確かめている）。ライブラリが無くても、プラグインそのものは読み込める。読み込む前に、利用状況の送信を切る環境変数を置く。JUCE に依らない |
| `Source/Analysis/Nmfd.h/.cpp`（と `Fft.*`、`NumpyRandom.*`、`Parallel.h`、`Types.*`） | パート分け（計画書の解析 ③。打点で縛った NMFD）。**Python の参照実装（`analysis/drumeval/nmfd.py` の `separate`）と同じ結果を出す**（倍精度。`scipy.signal.stft`／`istft` の決まりと、`numpy.random.default_rng` の乱数の列をそのまま移した。差は丸めの分だけ）。重い行列の積はスレッドに分けるが、足す順を固定してあるので、スレッドの数に依らず同じ結果になる。進み具合を受け取る関数が false を返すと途中で止まる。JUCE にも ONNX Runtime にも依らない（`Source/Analysis/CMakeLists.txt` だけでビルドできる） |
| `Source/Analysis/Extract.h/.cpp` | 打点の合わせ直し（種類ごとの立ち上がりの形に、相互相関でそろえる）、音の無い打の除外、一打の切り出し、キット作り（音量の順の区分から普通の音を 1 つずつ）、強さ ↔ 音量。**Python の参照実装（`analysis/drumeval/extract.py` のうち、製品の経路が使う部分）と同じ結果を出す**（`numpy` の足し方・中央値・百分位・`fft.rfft` の決まりをそのまま移した）。JUCE に依らない |
| `Source/Analysis/Analyzer.h/.cpp` | 解析の全体（計画書のモジュール `Analyzer`）。ステムと打点 → パート分け → 打点の合わせ直し → 切り出し → キット → 強さ。**Python の `drumeval.analyzer.analyze` と同じ結果を出す**。進み具合を受け取る関数が false を返すと途中で止まる。裏のスレッドで呼ぶ。JUCE に依らない |
| `Source/Analysis/KitFile.h/.cpp` | キットをフォルダに書く（`kit.json` と 24 bit の WAV）。Python の `save_kit` と同じ形式・同じ丸め方（libsndfile と同じ）なので、`KitModel` と Python がそのまま読める。JUCE に依らない |
| `Source/Analysis/MidiFile.h/.cpp`、`AnalysisFile.h/.cpp`（と `JsonText.h`） | 打点の MIDI（`hits.mid`。120 BPM。Python の `write_midi` と同じバイト列）と `analysis.json` を書く。`saveAnalysis` が、結果のフォルダの全体を書く（Python の `save_analysis` と同じ）。JUCE に依らない |
| `Tools/AnalyzeStem.cpp` | DAW 無しで、プラグインの「ステムを解析」と同じ処理（`analyzeStem`）を通す確認用のコンソールプログラム（ステム → 結果のフォルダ。各段の所要時間も出す）。**Python の `analyze_stem.py` と同じ手順の結果と突き合わせる**（`analysis/pipeline_parity.py`。16／24／32 bit の整数と 32 bit 浮動小数点の WAV、FLAC、ステレオ、日本語の入ったパス、E-GMD の実録音で、キットに選ぶ音は同じ、書き出した 24 bit の WAV は全サンプルが同じ値、`hits.mid` は同じバイト列、`analysis.json` も同じ。Windows（MSVC）と Linux の CI） |
| `Tools/PluginJobTest.cpp` | プラグインのプロセッサーを画面なしで動かす確認用のコンソールプログラム（DAW の代わり）。音を鳴らす処理（`processBlock`）を別のスレッドで回したまま解析 → キットの差し替え、途中で中止、解析の途中でプロセッサーを壊す（プラグインを閉じる場面）、失敗の知らせ。`--snapshots <フォルダ>` を付けると、画面の各場面を PNG に書く（Linux は `xvfb-run -a` を前に付ける）。`--check-settings` を付けると、採譜モデルの場所を設定ファイルに覚える所も確かめる（その機械の設定ファイルを書き換えて、終わったら元に戻す）。Windows と Linux の CI |
| `Tools/TranscribeTest.cpp` | DAW 無しで採譜を通す確認用のコンソールプログラム（WAV → 対数メル → 推論 → 打点）。途中の値も書き出し、**Python の `transcribe_onnx` と突き合わせる**（`analysis/transcribe_parity.py`。6 通りのサンプリング周波数で、対数メルと確率の差 0、打点も同じ。Windows（MSVC）と Linux の CI で確認、2026-11-17）。`--preload-library <ファイル>` で、別の ONNX Runtime を先に読み込んだ場面を作れる |
| `Tools/AnalyzeTest.cpp`（と `WavFile.h`） | DAW 無しで解析（パート分け → 打点の合わせ直し → 切り出し → キット → 強さ）を通す確認用のコンソールプログラム（WAV と打点の CSV → キットのフォルダ、合わせ直した打点、パート別の波形）。JUCE を使わない。**Python の `analyze` と突き合わせる**（`analysis/analyze_parity.py`。合成音 3 本と E-GMD の実録音 14 本で、打の数・種類・強さは同じ、時刻の差は 1e-14 秒以下、キットは同じ音を選び、波形の差は 1e-14 以下、書き出した 24 bit の WAV は全サンプルが同じ値。Windows（MSVC）と Linux の CI） |
| `Tools/KitRenderTest.cpp` | DAW 無しでエンジンを通す確認用のコンソールプログラム（`kit.json` → 8 ビートの MIDI → WAV）。`--events 打点.csv`（1 行に「サンプル位置,ノート番号,強さ」）で任意の打点を鳴らし、音量をそろえずに 32 bit float で書く。CI では Python の `make_demo_kit.py` が作ったキットで毎回通し、**同じ打点を Python の `render_midi` で鳴らした音と 1 サンプル単位で比べる**（`analysis/engine_parity.py`。差の最大 5e-7） |

## ビルド（Windows、Visual Studio 2022）

```
cmake -S plugin -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --target DrumSamplerPlugin_VST3 DrumSamplerPlugin_Standalone KitRenderTest AnalyzeStem
```

出力: `build/DrumSamplerPlugin_artefacts/Release/VST3/DrumSamplerPlugin.vst3`、`.../Standalone/DrumSamplerPlugin.exe`、`build/KitRenderTest_artefacts/Release/KitRenderTest.exe`、`build/AnalyzeStem_artefacts/Release/AnalyzeStem.exe`

- **VST3 はフォルダ**（`DrumSamplerPlugin.vst3`）で、ONNX Runtime の DLL もその中に入る（`Contents\x86_64-win\onnxruntime.dll`。プラグインの本体の隣。ビルドが写す）。DAW に入れるときは、**フォルダごと** `C:\Program Files\Common Files\VST3\` に写す。Standalone も、exe の隣の `onnxruntime.dll` と一緒に使う。DLL が無くても、プラグインは読み込めて MIDI で鳴る。解析だけが「ONNX Runtime のライブラリが無い」で失敗する。
- ビルドせずに試すなら、GitHub Actions の `build` の成果物 `DrumSamplerPlugin-windows-standalone`（exe と DLL）と `DrumSamplerPlugin-windows-vst3`（フォルダ）を使う。
- JUCE は CMake の FetchContent で `8.0.15` を取る。手元の JUCE を使うなら `-DJUCE_SOURCE_DIR=<JUCE のフォルダ>`。
- ONNX Runtime は公式の配布物（NuGet のパッケージ、`1.31.0`。CI では Python 側の `onnxruntime` も同じ版にする）を CMake が取ってくる（最初の 1 回、160 MB）。手元のものを使うなら `-DONNXRUNTIME_ROOT=<include と lib のあるフォルダ>`。
- ONNX Runtime にはリンクしない。実行時に、プラグインの本体（か実行ファイル）の隣から絶対パスで読み込む（`Source/Analysis/OnnxRuntimeLoader.*`。Windows に元から入っている古い `onnxruntime.dll` や、他のプラグインが読み込んだ別の版を掴まないように）。

### 採譜の確認用のプログラム（ONNX Runtime）

```
cmake -S plugin -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --target TranscribeTest
build\TranscribeTest_artefacts\Release\TranscribeTest.exe analysis\models\crnn_egmd_v5.onnx data\stems\a07\drum.wav out_a07
```

`out_a07\hits.csv` に打点（時刻・種類・確率）、`info.json` に各段の所要時間が出る。モデルの設定は `.onnx` と同じ名前の `.json` から読む。
3 分のステム（44.1 kHz）で、間引き 0.09 秒、対数メル 0.88 秒、推論 0.12 秒（合成音で学習した小さいモデル。クラウドの Linux、4 コア）。CI の Windows では 30 秒のステムで 0.013 秒、0.036 秒、0.017 秒。

### 解析の全体の確認用のプログラム（プラグインの「ステムを解析」と同じ処理）

```
cmake --build build --config Release --target AnalyzeStem
build\AnalyzeStem_artefacts\Release\AnalyzeStem.exe data\stems\a07\drum.wav data\kits\a07_cpp --model analysis\models\crnn_egmd_v5.onnx
```

出力フォルダに `kit.json`、種類ごとの WAV、`hits.mid`、`analysis.json` ができる（プラグインが作るものと同じ）。コンソールに、各段の所要時間が出る:

```
解析した長さ 180.0 秒（44100 Hz）、所要 17.9 秒（読み込み 0.2、採譜 1.4、パート分け 15.5、切り出しとキット 0.8、書き出し 0.0）
```

`--threads N` でスレッドの数（既定はコアの数）、`--kit-size N` で種類ごとの代表音の数（既定 24）。

## ステムを解析して鳴らす（プラグインの中で）

1. プラグイン（VST3 か Standalone）を立ち上げる。
2. **採譜モデルを選ぶ**（最初の 1 回だけ）。「選ぶ…」で `.onnx` を選ぶか、`.onnx` を画面に落とす。同じ名前の `.json`（対数メルの設定、種類、しきい値）が隣に要る。
   場所は利用者ごとの設定ファイルに覚えるので、次からは選ばなくてよい（Windows は `%APPDATA%\DrumSamplerPlugin\DrumSamplerPlugin.settings`）。
   モデルは、まだプラグインに同梱していない。いま手元で使うのは `analysis\models\crnn_egmd_v5.onnx`（評価用。CD 曲のステムを増強に使ったので、製品には入れない）。
   製品には v6 以降を同梱して、この手順を無くす。
3. **「ステムを解析…」でドラムのステムを選ぶ**か、ファイルを画面に落とす（WAV、AIFF、FLAC、OGG。10 分まで）。ファイルの頭から最後までを解析する。
4. 解析の間は、進み具合（段の名前、%、経過秒）と「中止」が出る。解析は裏のスレッドで走るので、音は止まらない（前のキットが鳴り続ける）。
5. 終わると、できたキットが読み込まれて、MIDI で鳴る。画面に、所要時間、打の数、種類ごとの音の数が出る。
   結果は、ドキュメントのフォルダの `DrumSamplerPlugin\Kits\<ステムのあるフォルダ>_<ステムの名前>_<日時>\` にできる
   （`kit.json`、`kick\`・`snare\`… の WAV、`hits.mid`、`analysis.json`。Python の `analyze_stem.py` が作るものと同じ形）。
6. 「キットのフォルダを開く」でそのフォルダを開き、`hits.mid` を DAW のプラグインのトラックに置く（下の「Python で作ったキットを鳴らす」の 3 と同じ。
   テンポ 120 BPM、トラックの先頭）。元のステムを別のトラックの先頭に置けば、切り替えて聞き比べられる。

- DAW のプロジェクトには、キットの場所（`kit.json` のパス）が保存される。プロジェクトを開き直すと、同じキットが読み込まれる。
- 「中止」を押すと、3 分の曲で 0.4 秒ほどで止まる（キットは前のまま。結果のフォルダはできない）。解析の途中でプラグインを閉じても、同じように止まってから閉じる。
- 失敗したとき（採譜モデルの `.json` が無い、音声ファイルを読めない、打点が 1 つも見つからない、10 分より長い、など）は、画面に理由が出る。
- 所要時間（3 分のステム、44.1 kHz。合成音で学習した 3 種類の小さいモデル）: クラウドの Linux（4 コア）で 16〜20 秒（読み込み 0.1、採譜 1.3、パート分け 14〜17、
  切り出しとキット 0.9、書き出し 0.0）。1 スレッドだと 55 秒。最大メモリ 0.55 GB。CI の計算機（GitHub、4 コア）では、**Windows（MSVC）で 15〜31 秒**（4 回: 14.6、24.2、15.7、31.0。回によって計算機の速さが違う）、Linux で 13〜16 秒
  （2026-12-06。CI で毎回測り、1 分を超えたら落とす）。
  5 種類のモデル（v5）ではパートが増えるぶん、パート分けが長くなる（解析だけの計測で、5 パートのとき 19 秒）。Takahiro の PC と v5 での時間は、まだ測っていない
  （上の `AnalyzeStem.exe` か、プラグインの画面の「所要」で分かる）。

## Python で作ったキットを鳴らす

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

GitHub Actions（`.github/workflows/build.yml`）で Windows は pluginval、Linux は `KitRenderTest` の通しと Python の参照実装との一致、macOS はコンパイルの確認。`transcribe-parity.yml` は、Windows と Linux で `TranscribeTest`・`AnalyzeStem`・`PluginJobTest` をビルドして、(1) 採譜を Python と比べ、(2) 別の ONNX Runtime を先に読み込んだ場面でも同じ結果になることを確かめ、(3) 解析の全体（ステム → 結果のフォルダ）を Python と比べ、(4) 3 分のステムの所要時間を測り（1 分を超えたら落とす）、(5) プロセッサーの裏の解析（キットの差し替え、中止、途中で閉じる）を通す。採譜の後の段（パート分け〜キット）の一致は `analyze-parity.yml`。参照実装の側（`analysis/drumeval/extract.py` など）だけを変えたときは `engine-parity.yml` が同じ一致の検査をする。Linux では画面のテストを除いた pluginval（`--skip-gui-tests`）が SUCCESS（2026-11-03、鳴らし方を変えた後の 2026-11-16 も）。

## ライセンスの注意

- JUCE は AGPLv3 と商用ライセンスの二本立て。JUCE 8 の Starter（年 $20,000 まで）はスプラッシュ画面不要。販売前の条件は `docs/phase0/ライセンス一覧.md`。
- VST3 SDK は JUCE に同梱。JUCE 8.0.15 の同梱版は 3.8.0 で MIT。VST の名称・ロゴを使うなら Steinberg の商標ガイドラインに従う。
- ONNX Runtime は MIT。ビルドのときに、NuGet の公式パッケージ（Microsoft.ML.OnnxRuntime 1.31.0。160 MB）を取ってくる（`cmake/OnnxRuntime.cmake`。SHA-512 を確かめる。手元のものを使うなら `-DONNXRUNTIME_ROOT=<include と lib のあるフォルダ>`）。**公式の配布物は、利用状況を Microsoft に送る機能（テレメトリ）が既定で有効**（1.31.0 で確認）。このリポジトリでは初期化の前に切っている。製品では、テレメトリ無しで自前ビルドするかを販売前に決める（`docs/phase0/ライセンス一覧.md` の 6）。

## 次の段階

段階 2（解析の C++／ONNX への移植、裏のスレッド、進み具合の表示、途中で止める）は、クラウドと CI で確かめられる所まで済んだ（`docs/phase0/結果/2026-12-06_プラグインに解析を入れる.md`）。残るのは、Takahiro の PC（Windows）と実際の DAW での確認:

- 所要時間（v5 の大きさのモデルで、3 分の曲が 1 分以内か）。
- 実際の DAW の中での動き（ファイルを選ぶ窓、画面に落とす操作、プロジェクトの保存と開き直し、他のプラグインと同時に使ったときの ONNX Runtime の読み込み）。

次は、段階 3（エンジン: パートごとの EQ・コンプ、バス、個別出力、`KitModel` の保存）と、段階 4（UI の最小版: ① 解析 ② キット の 2 画面、A/B ボタン、採譜の修正、MIDI の書き出し）。順番は `docs/plan/Phase1作業順.md`。
