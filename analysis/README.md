# analysis — Phase 0 の Python 試作と採点

計画書 3.7 の「解析は Python で試作し、精度を確かめてから C++／ONNX に移す」に対応する場所。
採譜モデルや切り出しの試作もここに足す。

## 準備

```
python3 -m venv .venv
. .venv/bin/activate          # Windows は .venv\Scripts\activate
pip install -r analysis/requirements.txt
# 採譜モデルの学習と ONNX（任意）
pip install --index-url https://download.pytorch.org/whl/cpu torch
pip install -r analysis/requirements-ml.txt
```

## 採点スクリプト

| スクリプト | 指標 | 使い方 |
|---|---|---|
| `score_transcription.py` | 採譜の F 値（M0-1） | `python analysis/score_transcription.py 正解.csv 推定.csv` |
| `stft_distance.py` | 多重解像度 STFT 距離（M0-3、切り出しの信頼度） | `python analysis/stft_distance.py 元のステム.wav 再現.wav` |
| `baseline_transcribe.py` | 学習モデル無しの採譜（基準値） | `python analysis/baseline_transcribe.py ステム.wav 推定.csv` |
| `extract_kit.py` | 重ならない打の切り出し → 強さ別の層 → キット（M0-2 の材料） | `python analysis/extract_kit.py ステム.wav 打点.csv 出力先 --render 再現.wav` |
| `fit_fx.py` | 固定の形のエフェクトチェーンの当てはめ（M0-3） | `python analysis/fit_fx.py 乾いた音.wav 目標.wav --out params.json --render 当てはめ後.wav` |
| `pack_stems.py` | 分離したステムを受け渡し用に小さくする（モノラル 44.1 kHz FLAC、先頭 90 秒） | `python analysis/pack_stems.py 分離したWAVのフォルダ data/stems --seconds 90` |
| `run_eval.py` | 評価用ステムの集まりに対して3指標をまとめて出す（回帰テスト）。パート別ステム（キック.wav など）があれば疑似正解で F 値の目安を出し、パート別の切り出しも試す。`--model` で ONNX の採譜モデル、`--render` で聞き比べ用 WAV、`--parts nmfd` で自前のパート分け（製品の経路）、`--parts nmfd-oracle` で疑似正解の打点から NMFD（分離の上限）、`--nmfd-no-residual` で残差の成分なし、`--nmfd-legacy` で 2026-11-15 より前の NMFD（比較用）。`--model` の `{id}` は曲 ID に置き換わる（曲ごとの微調整モデル）。表には帯域ごとの差（パートの和・自己再現・方式 C と元の差、dB）と、疑似正解の打の大きさの分布も出る。`--tag v5` で書き出す WAV の名前に印を付け、モデルを替えた結果を並べて残せる。パート別の切り出しをした曲には「MIDI だけで鳴らす」の距離と帯域の差も出る（MIDI 用のキットを、打の時刻・種類・強さだけで鳴らした音。プラグインで鳴るのはこれ。`rerender_midi.wav`、`hits_model.mid`）。代表音を 48 音にしたときの距離（`rerender_midi_k48.wav`）と、分離の確からしさ（種類別の中央値）も出る。「短く鳴る打／打」は、余韻の途中で切れたキットの音が当たり、次の同じ種類の打までの間隔が、その音より 20 ms 以上長い打の数（元では余韻が続く所で、音が先に終わる。キットと打点だけで数えるので、正解が要らない。まとめの行に、全部の曲の合計。`--json` の `pooled_short` と `midi_short_<種類>` にも。2026-12-24 から）。「2 つ鳴る打／打」は、中に、聞こえる大きさの 2 つ目の音の立ち上がりがあるキットの音が当たり、次の同じ種類の打で止まる前に、それが鳴る打の数（1 回叩いた所で、2 つ鳴る。スネアとハイハットだけ。これも、キットの音と打点だけで数える。`extract.double_sounding_hits`。`--json` の `pooled_double` と `midi_double_<種類>` にも。2026-12-24 から。下の「採譜の 2 段目」の節に、読み方）。「強さの外れた打」は、打の大きさ（MIDI の強さの元）が、本当のパート別の録音での、同じ打の大きさから、3 dB／6 dB を超えて外れる打の数（正解の打と、本当のパート別の録音が、両方ある標本だけ。`metrics.hit_level_errors`。`--json` の `pooled_level_off` と `level_off3_<種類>`・`level_off6_<種類>` にも。2026-12-25 から。下の「解析の参照実装と、キットと MIDI の約束」の節の「打の強さの正しさ」に、読み方）。`--parts nmfd` では、そのパートに音の無い打を除き、除いた数と、MIDI にした打点の F 値も出る。入力の音量は、モデルの `.json` の `input_level` に従う（プラグインと同じ条件。2026-12-20 から）。`--input-level peak:-15` で、json に無くても、音量をそろえてから採譜する（試し。採譜だけに効く）。`--input-level none` で、json にあっても、そろえない。`--thresholds hihat=0.7` で、種類ごとのしきい値を、json を書き換えずに試す。まとめの行に、採譜の打を曲をまたいで足した数（種類ごとの、当たり／余分／取りこぼしと、適合率／再現率。区分 A では疑似正解に対して。2026-12-23 から。`--json` の `pooled_hits` にも）。`--parts nmfd` の回には、同じ数を、**MIDI にする打**（プラグインで鳴る打 ＝ 採譜の打から、時刻を合わせ直し、音の無い打を除いた後。`--second-pass` の回は、足した後）でも出す（2026-12-24 から。`--json` の `pooled_midi_hits`）。`--second-pass hihat` は、採譜の 2 段目の試し（下の「採譜の 2 段目」。`--model` と `--parts nmfd` と一緒に使う。評価の道具だけで、プラグインには無い）。**採譜を変えた回どうしを比べるときは、距離だけでなく、スネアとキックの当たりが減っていないかも見る**（区分 A で、距離の平均は良くなったのに、聞くと逆だったことがある。`docs/phase0/結果/2026-12-23_採譜v6_聞き比べの結果と決めたこと.md` の 5） |
| `separate_parts.py` | NMFD でドラムのステムをキック／スネア／ハイハット／シンバルに分ける（計画書 3.3 の (2)） | `python analysis/separate_parts.py ドラム.wav 打点.csv 出力先 --reference-dir パート別ステムのフォルダ` | `python analysis/run_eval.py data/stems --out data/results/2026-11-01.md` |
| `list_itunes_library.py` | iTunes の書き出し（XML かテキスト）をジャンル別の一覧にする（区分 A の選曲用） | `python analysis/list_itunes_library.py ライブラリ.xml --out docs/phase0/itunes一覧.md` |
| `make_eval_midi.py` | 区分 B の評価用 MIDI 曲（正解の打点・区間ラベル付き）を生成 | `python analysis/make_eval_midi.py --out analysis/eval_midi` |
| `remap_midi_notes.py` | ドラムのノート番号をキットのパッド配置に付け替える（GM → Maschine／XO など） | `python analysis/remap_midi_notes.py song.mid out.mid --preset maschine16` |
| `render_midi_synth.py` | song.mid を合成音で WAV にする（DAW で書き出す前の確認用） | `python analysis/render_midi_synth.py analysis/eval_midi/b01_rock/song.mid data/preview/b01_rock.wav` |
| `fetch_egmd_sample.py` | E-GMD（CC BY 4.0）から少数のトラックだけを取る（zip 全体 90 GB を落とさず、HTTP の範囲指定で必要なファイルだけ）。正解 MIDI 付きの実ドラムの小さな評価セット。`hits.mid` は E-GMD の MIDI そのままで、`run_eval.py` は GM ドラムマップで読むので、タンバリン（54）とカウベル（56）を書くキット（Compact Lite、Dark Hybrid、Deep Daft など。`docs/phase0/結果/2026-12-18_EGMD_全体のずれ_と_正解の確かめ.md` の 5 節）を選ぶと、その打が正解から抜ける。回帰テストの 14 本には無い | `python analysis/fetch_egmd_sample.py --n 14 --out data/egmd_sample --stems-out data/egmd_stems` |
| `fetch_stemgmd_sample.py` | StemGMD（CC BY 4.0）の評価用セッションから、パート別の単独録音（分離の本当の正解）が付いた曲を取る | `python analysis/fetch_stemgmd_sample.py --n 12 --out data/stemgmd_stems` |
| `analyze_stem.py` | **解析の参照実装**（計画書のモジュール `Analyzer`）。ドラムのステム 1 本から、キット（`kit.json` と WAV）と打点の MIDI（`hits.mid`）を作る。採譜 → パート分け（NMFD）→ 打点の合わせ直し → 切り出し → 代表音 → 強さ。`--preview` で、そのキットを MIDI だけで鳴らした音（プラグインで鳴る音の予想）も書く | `python analysis/analyze_stem.py ドラム.wav 出力フォルダ --model analysis/models/crnn_egmd_v5.onnx --preview` |
| `engine_parity.py` | プラグインのエンジンとミキサー（C++ の `SampleEngine` と `Mixer`）が、Python の参照実装（鳴らし方 `render_midi` と、種類ごとのチャンネル `mixer.render_mix`）と同じ音を出すかを、1 サンプル単位で確かめる（CI の build と engine-parity で毎回。Windows と Linux）。鳴らし方だけと、ミキサーの設定 3 通り（a: EQ の全部の帯・コンプ・音量・定位、b: 既定値と違う項目だけを書いた `mix.json`、c: ソロとミュート・端までの定位・極端な値） | `python analysis/engine_parity.py run キット 作業フォルダ --tool build/KitRenderTest_artefacts/Release/KitRenderTest`（`make` → `KitRenderTest … --events … [--mix …]` → `check` を続けて行う。別々にも呼べる） |
| `transcribe_parity.py` | プラグイン側の採譜（C++: 間引き → 対数メル → ONNX Runtime → 打点を拾う）が Python の参照実装（`transcribe_onnx`）と同じ結果を出すかを確かめる（CI の transcribe-parity。6 通りのサンプリング周波数で、対数メルと確率の差 0） | `python analysis/transcribe_parity.py run 作業フォルダ --tool build/TranscribeTest_artefacts/Release/TranscribeTest` |
| `analyze_parity.py` | プラグイン側の解析（C++: パート分け → 打点の合わせ直し → 切り出し → キット → 強さ）が Python の参照実装（`analyzer.analyze`）と同じ結果を出すかを確かめる（CI の analyze-parity。合成音 5 本。4 本目は、音の頭と終わりの間際に打を並べたもので、端の打の時刻と、キットの音に選ばれないことも確かめる。5 本目は、キックが、余韻の消える前に次の打が来る間隔で並ぶもので、キットの音の選び方の「切れた音しか無い区分では、最も長い音」を通す（最も長い音が、同じ長さでいくつもある区分 ＝ その中の普通の音を選ぶ、も。どちらの区分も、足りているかを、検査の中で数える。2026-12-24）。`--stems-dir data/egmd_stems` で実録音でも比べる。打の数・種類・強さは同じ、時刻と波形の差は 1e-14 以下、キットは同じ音、書き出した 24 bit の WAV も同じ値、`hits.mid` は同じバイト列、`analysis.json` も同じ） | `cmake -S plugin/Source/Analysis -B build-analysis && cmake --build build-analysis` → `python analysis/analyze_parity.py run 作業フォルダ --tool build-analysis/AnalyzeTest` |
| `pipeline_parity.py` | プラグインの「ステムを解析」が通る経路の全体（C++ の `analyzeStem`: 音声ファイルを読む → 採譜 → パート分け → 切り出し → キット → 書き出し）が、Python の `analyze_stem.py` と同じ手順（`analyze` → `save_analysis`）と同じフォルダを作るかを確かめる（CI の transcribe-parity。合成音の 5 本: 16／24／32 bit の整数と 32 bit 浮動小数点の WAV、FLAC、ステレオ、日本語の入ったパス。`--stems-dir data/egmd_stems` で実録音でも比べる）。`time` は、3 分の合成のステムの解析の所要時間を測る（`--limit 60` で、1 分を超えたら終了コード 1。Phase 1 段階 2 の判定。結果の行に、コアの数と CPU の名前も出す。CI の計算機は、回によって速さが違う） | `python analysis/pipeline_parity.py run 作業フォルダ --tool build/AnalyzeStem_artefacts/Release/AnalyzeStem`、`python analysis/pipeline_parity.py time 作業フォルダ --tool build/AnalyzeStem_artefacts/Release/AnalyzeStem --limit 60` |
| `check_regression.py` | **解析の回帰テスト**。`run_eval.py --json` の要約を、基準（`regression_baseline.json`）と比べる。クラウドでも取れる CC BY の標本（StemGMD 12 曲、E-GMD 14 本）で、MIDI だけの距離・種類ごとの距離・位置がずれる打の割合・強さの外れた打の割合（StemGMD の側だけ。2026-12-25 から）などが基準より悪くなっていないかを見る（CI の analysis-regression）。良くなったら `--update` で基準を更新する | `python analysis/check_regression.py data/results/regression_stemgmd.json stemgmd` |
| `egmd_offsets.py` | E-GMD の正解（MIDI）と音の時刻のずれを、ファイルごとに測って `label_offsets.csv` に書く（配布物の全部 45,537 本で、18% が 10 ms 以上、3% が 50 ms 以上ずれている。test 分割は 31% と 9%）。学習と採点はこの一覧があれば自動で使う。最後の要約に、正解の時刻が確かでないので学習と採点に使わない本数が出る。`--stems` で `run_eval.py` の形のフォルダに `label_offset.txt` を書く | `python analysis/egmd_offsets.py D:\data\e-gmd-v1.0.0`、`python analysis/egmd_offsets.py --stems data/egmd_stems` |
| `egmd_first_hits.py` | E-GMD の音の頭の打が、MIDI の時刻と、ずれを足した時刻の、どちらで鳴っているかを調べる（ずれのあるファイルでも、最初の打は MIDI の時刻のまま鳴っている。2026-12-19）。表を 3 つ出す: 最初の打の時刻とずれ（音は読まない）、頭の打が鳴っている場所、境目。先に `egmd_offsets.py` で `label_offsets.csv` を作っておく。打ごとの値は E-GMD のフォルダの `first_hits.json`。`--out` で、画面に出すものを UTF-8 のファイルにも書く。調べる道具。全部のデータで調べた結果は `docs/phase0/結果/2026-12-20_採譜v6_区分Aでの結果と頭の打の正解.md` の 4 で、正解の読み方（`drumeval.align.shifted_time`）は、それに合わせて直してある。表 3 の「境目」は、直す前に考えていた形（今の決まりは、境目ではなく、最初の打から 100 ms の直線） | `python analysis/egmd_first_hits.py D:\data\e-gmd-v1.0.0 --out data\results\first_hits.md` |
| `make_bleed_set.py` | 学習の増強に使う「にじみ」（ドラム以外の楽器の音）を自作の合成音で作る（権利の明確な音だけ。製品に入れるモデル用） | `python analysis/make_bleed_set.py data/bleed_synth --minutes 60` |
| `fetch_stemgmd_single_hits.py` | StemGMD（CC BY 4.0）の「1 打ずつの音」（生音のキット 10 種 × 9 パート × 強さ 10 段、0.2 GB）を取ってくる。採譜モデルの学習（v7 から）で、E-GMD の演奏をこの音で鳴らした区間を混ぜる（`train_transcriber.py --sample-kits`）。学習データとしてだけ使う（音を製品に入れない。コミットしない） | `python analysis/fetch_stemgmd_single_hits.py`（`data/stemgmd_single_hits/` に置く） |
| `make_demo_kit.py` | 合成音からデモ用のキット（kit.json と WAV）を作る（プラグインの確認用） | `python analysis/make_demo_kit.py data/kits/demo` |
| `train_transcriber.py` | 小さな CRNN を学習し ONNX に書き出す。合成データ（`--steps`）か E-GMD（`--egmd`）。`--finetune-stems` で実ステムの疑似ラベルに合わせる微調整（`--holdout all` で leave-one-out） | `python analysis/train_transcriber.py --egmd D:\data\e-gmd-v1.0.0 --bleed-dir data\stems --epochs 8 --out analysis/models/crnn_egmd_v1.onnx` |
| `eval_egmd.py` | ONNX の採譜モデルを E-GMD の test 分割で測る（正解は MIDI）。`--split validation --write-thresholds` で、種類ごとに打をまとめた F が最も高いしきい値を選んで、モデルの `.json` に書く（学習が選んだ値は `thresholds_trained` に残る）。入力の音量は、モデルの `.json` の `input_level` に従う（しきい値も、その音量で選んで、選んだ条件を `thresholds_chosen_on` に書く）。`--input-level peak:-15`／`none` で、json と違う条件を試す（しきい値を書く回とは、一緒に使えない）。**`--sample-kit bluebird,brooklyn`**（2026-12-23）: E-GMD の音の代わりに、その演奏（MIDI）を、StemGMD の「1 打ずつの音」のキットで鳴らした音を採点する（生音のキットでの採譜。タムとシンバルの打が多いので、StemGMD の標本より、種類ごとの数字が読める。最大値は −1 dBFS にそろえる。同じ演奏は 1 回だけ数える。学習で外したキットを書けば、知らないキットでの数字）。`--squash` で、圧縮して最大値を 0 dBFS にした音（`sweep_transcription.py` の `squash:0` と同じ圧縮）を採点する | `python analysis/eval_egmd.py analysis/models/crnn_egmd_v1.onnx D:\data\e-gmd-v1.0.0` |
| `sweep_transcription.py` | 標本のフォルダで、**採譜だけ**を、入力の音量としきい値を変えて測る（パート分けも音の書き出しもしないので、速い）。採譜モデルは音量をそろえずに対数メルを見るので、学習した音量（E-GMD: 最大値の中央が −15 dBFS）から外れると、答えが変わる。曲ごとの音量（最大値、p95）、入力の条件（そのまま、一律に下げる、最大値をそろえる、p95 をそろえる、**圧縮してから最大値をそろえる** ＝ `--conditions squash:0`。録ったままのドラムの標本を、曲から分けたステムの音に寄せて、正解つきで測る。2026-12-23）ごとの F、しきい値ごとの F を、表にする。正解（`hits.mid`）にも、疑似正解（`hits_pseudo.csv`）にも使える | `python analysis/sweep_transcription.py <モデル.onnx> data/stems --out data/results/sweep.md` |
| `make_separated_stems.py` | 正解つきの標本（E-GMD、StemGMD）から、**曲から分けたステムに近い音**の評価用ステムを作る: ドラムに合成の伴奏（`drumeval/bleed.py`）を混ぜ（`--master` で、全体を圧縮して最大値を 0 dBFS に）、分離の道具（Demucs）でドラムを取り出し直して、標本と同じ形のフォルダ（`drums.wav`、元の正解の写し）にまとめる。区分 A には正解が無いので、分離の道具が残す音（伴奏の残り、削られた打）で採譜がどう変わるかを、正解つきで見るための道具。**Demucs の学習済みの重みは非商用 ＝ 評価にだけ使い、分けた音を学習データにしない**。Demucs は、プロジェクトの venv に入れない（別の場所に入れて `PYTHONPATH` で指す。無ければ、混ぜた音を書いた所で止まって、ほかの道具で分けた音を置く場所を言う）。伴奏は合成音なので、**数字の高さは、区分 A の目安にならない**（モデルどうしの比べに使う）。作った音はコミットしない | `python analysis/make_separated_stems.py data/stemgmd_stems data/sep/stemgmd_master --master` の後 `python analysis/sweep_transcription.py モデル.onnx data/sep/stemgmd_master` |
| `make_kit_render_set.py` | **タムとシンバルの多い**評価用ステムを作る: E-GMD の演奏（MIDI）を、StemGMD の「1 打ずつの音」のキットで、種類ごとに別々に鳴らす ＝ **本当のパート別の音（`kick.wav` など）と、正解の打（`hits.csv`）の両方が付く**。StemGMD の標本は、タムの打がほとんど無いので、製品の経路（パート分け、キット、打の強さ）を、タムとシンバルで測るときに使う。演奏は、MIDI だけを見て選ぶ（キット違いの録り直しを 1 つにまとめ、タムとシンバルの「少ない方の数」が多い順）。乱数は使わない ＝ 同じ入力なら、同じ音。どちらの材料も CC BY 4.0。評価にだけ使う（コミットしない。製品に入れない）。フィルの多い演奏が選ばれるので、**採譜の数字の高さを、ほかの標本と比べない** | `python analysis/make_kit_render_set.py <E-GMD のフォルダ> data/egmd_kit_render` の後 `python analysis/run_eval.py data/egmd_kit_render --model モデル.onnx --parts nmfd` |
| `listen_diff.py` | `run_eval.py --render` の 2 つの回（`--tag` 違い）の、**音の違う所だけ**を聞き比べる音を作る: 2 つの回の `rerender_midi_<タグ>.wav` を比べて、違いの大きい所を、大きい順に、1 か所ごとに「合図の音 → 元 → A → B」に並べた WAV を、曲ごとに書く（か所の一覧と答えの欄は `listen.md`、細かい数字は `listen.json`）。`--blind` で、A と B の順を、か所ごとに入れ替える。下の「2 つの回の、違う所だけを聞き比べる」 |
| `listen_answers.py` | 聞き比べの答え（`listen_diff.py` の `listen.md` の終わりの欄）を読んで、どちらの回が元に近いと聞こえたかを数える: 順を伏せた回の「1 つ目・2 つ目」を A・B に直す、か所ごと・曲ごとの数、距離の向きとの突き合わせ（`answers.md`、`answers.json`）。欄の「一覧の番号」が `listen.json` と合わなければ、止まる。下の「2 つの回の、違う所だけを聞き比べる」 |
| `put_model.py` | 学習した採譜モデル（`.onnx`・`.json`・`.best.pt`・`.log.txt`）を、モデルの置き場（非公開のリポジトリ `Takahironron/drum-sampler-models`）に写して、コミットして push する。学習した PC で走らせる。置き場のクローンが隣のフォルダに無ければ、最初にクローンする。評価用に限るモデル（v1〜v5、`crnn_ft_*`）は置かない。このリポジトリ（公開）には、学習したモデルをコミットしない | `python analysis/put_model.py crnn_egmd_v6` |
| `transcribe_onnx.py` | ONNX の採譜モデルを ONNX Runtime で動かす | `python analysis/transcribe_onnx.py analysis/models/crnn_synth.onnx ステム.wav 推定.csv` |

- 正解・推定の打点は CSV（`time_sec,class[,velocity]`）か MIDI（GM ドラムマップ、チャンネル10）。種類の名前は `drumeval/labels.py` の `FINE_TO_COARSE` を見る。採点では粗い5種（kick / snare / hihat / tom / cymbal）にまとめる。
- 時刻の許容誤差は ±50 ms。M0-1 は kick / snare / hihat の F 値の単純平均。
- STFT 距離は窓長 2048〜128 の5段で、スペクトル収束と対数振幅 L1 の和の平均。小さいほど近い。

## 基準値の採譜と合成音（`drumeval/baseline.py`、`drumeval/synth.py`）

- `baseline.py`: スペクトル・フラックスで打点を拾い、打点直後の低域／中域のエネルギー比でキックとスネアを分け、高域のフラックスでハイハットを拾う。公開モデルや自前の CRNN（3〜4週目）が「これより良い」ことを確かめる下限。きれいな合成音では F=1.0、にじみ（`bleed=0.3`）を足すとキック・スネアは 0.6 程度に落ちる。スネアの打では高域も立ち上がるので、スネアと同時に「ハイハット」も出してしまう（切り出しではその打が「重なり」扱いになる）。この弱点は学習モデルで直す。
- `baseline.onsets_from_part`: パート別ステム（キックだけ、スネアだけ…）から打点を拾う。分離ツールのパート別ステムを疑似正解にするときに使う。その種類の帯域の包絡（直前 20 ms の二乗平均）が、その前 60 ms の平均を 6 dB 以上超えた瞬間を打点にし、大きい打より 30 dB 以上小さいものは捨てる。2026-11-15 に作り直した（それまでは余韻の途中と他の太鼓の漏れを数え、本当のキックの単独録音で 3 倍に数え過ぎていた。StemGMD の 12 曲で キックの F 0.52 → 0.98、スネア 0.80 → 0.88、ハイハット 0.96）。ごく弱いゴーストノートは落ちる。漏れが −20 dB と大きいステムではまだ数え過ぎる。
- `synth.py`: 打点ラベルから合成のドラム音を描画する。採点の通しテストと、「自社の合成データで学習する」道の最小版。`bleed`（低域の雑音）と `reverb_tail`（残響）で難しさを足せる。

## 切り出しとキット（`drumeval/extract.py`）

- 前 0.1 秒・後 0.15 秒に他の打が無い打だけを切り出し、次の打の直前まで取る。音の終わりも「次の打」と同じに扱う（終わりまで 0.15 秒未満の打は、その種類に他に切り出せる打があれば、切り出さない。2026-12-19。下の「音の頭と終わりの打」）。上限は、混ざったドラムからは 1.5 秒、パート別の切り出しでは種類ごと（`MAX_LEN_SEC`: キック・スネア・ハイハット 1.5 秒、タム 2 秒、シンバル 4 秒。シンバルを 1.5 秒で切ると余韻のぶん高域が減る）。
- 種類ごとにピークの大きさで層（既定 3）に分け、層の中の複数の打をラウンドロビン（既定 3）にする。打が少ない種類は層を減らす（方式 A）。
- `build_kit_by_features`: 特徴（ピーク dB、減衰時間、スペクトル重心）の k-means で種類ごとに代表音を残し、`render_kit(..., hit_features=, hit_levels_db=, gain_match=True, choke=True)` で各打に最も近い音を選び、音量を合わせ、同じ種類の次の打で止める（方式 C）。合成音では A 0.75 → C 0.44（自己再現 0.10）。
- 打点に強さが無ければ、打点直後 20 ms のピークを種類ごとの分布で 1〜127 に割り当てる（計画書 3.2）。
- `--render` で同じ打点をキットで鳴らし直し、元のステムとの STFT 距離を出す。聞き比べ（M0-2）はこの2つの WAV で行う。
- 尾の延長（次の打で切れた分）は Phase 2 の課題で、ここではやらない。

## 解析の参照実装と、キットと MIDI の約束（`drumeval/analyzer.py`、`extract.py`）

`analyzer.analyze(x, sr, model=…)` が、ステム 1 本からキットと打点を作る（段階 2 で C++／ONNX に移すときの基準）。`analyze_stem.py` はその CLI。

1. 採譜（ONNX のモデル。`hits=` で打点を渡せばそれを使う）→ 2. NMFD でパート分け → 3. **打点の合わせ直し**（`refine_onsets`。下）→ 4. **音の無い打を除く**（`silent_hits`: その種類の大きい打より 40 dB 以上小さい打。採譜の誤検出のうち、そのパートに音が無い時刻のもの）→ 5. 切り出し → 6. **キット**（`build_kit_by_level`。下）→ 7. 強さ。

**打点の合わせ直し**（`refine_onsets`）: 種類ごとに立ち上がりの形のひな形（各打の立ち上がりの強さの中央値）を作り、各打をひな形との相互相関が最大になる位置へ動かす（元の時刻から ±20 ms、隣の同じ種類の打との間隔の 0.45 倍まで）。同じ種類の打は立ち上がりの同じ位置に時刻がそろうので、どの音をどの打の時刻に置いても位置が合う。2026-11-17 に作り直した: それまでの「1 打ごとに立ち上がりを探す」方法は、正解の打点でもキックの 10% を 5 ms 以上ずらしていた（区分 A の a07 で「MIDI だけだとキックが悪い」。方式 C は打ごとに相互相関で置き直すので隠れていた）。正解の時刻との差のばらつきが 5 ms を超える打は、StemGMD でキック 11% → 1%、スネア 7% → 2%、ハイハット 9% → 5%。E-GMD でキック 4% → 1%、スネア 9% → 8%、ハイハット 15% → 8%（正解の打点から始めたとき）。音の頭と終わりの間際の打（比べる区間が音の外に出る打。頭から 50 ms 以内と、終わりの 40 ms 以内）は、音の外を無音として比べる（2026-12-19。それまでは動かさず、採譜の刻み = 約 10 ms のままだった）。合わせた打点が音の頭より前に来る打（音が、その打の途中から始まっている）は、合わせない。

**キット**（`build_kit_by_level`。製品のキット）: 種類ごとに、音量の順に 24 個の区分（同じ数ずつ）に分け、各区分から「普通の音」（音色がその区分の中央に最も近く、余韻の途中で切れていない音）を 1 つずつ選ぶ。**切れた音しか無い区分では、最も長い音を選ぶ**（同じ長さの音がいくつもあれば、その中の普通の音。次の打で止める種類 ＝ キック・スネア・ハイハット・タムだけ。シンバルは、区分の全部から普通の音。2026-12-24。切れた音の長さは、次の同じ種類の打までの間隔なので、短い音を選ぶと、間隔の長い打で、余韻が途中で消える ＝「短く鳴る打」。数えるのは `extract.short_ringing_hits`、`run_eval.py` の表の「短く鳴る打／打」。`docs/phase0/結果/2026-12-24_キットの音の選び方_短く鳴る打.md`）。**分離の確からしさ**の低い打からは取らない。MIDI では音量だけで音を選ぶので、音色のばらつきを覆う選び方（`build_kit_by_features`。特徴の k-means の代表。方式 C 用）だと、他の音が混ざった打や余韻の切れた打が、音量の近い普通の打に当たる。MIDI だけの距離は、StemGMD 1.04／1.54 → 1.02／1.50、E-GMD 0.92／1.18 → 0.84／1.13（正解の打点／取りこぼしあり）。

**分離の確からしさ**（`nmfd.hit_confidence`、0〜1）: 打点から 60 ms の間の、Wiener マスクの値の平均（そのパートの取り分で重み付け）。1 に近いほど、その時刻のその帯域はそのパートの音だけ。小さいほど他の音と重なっていて、取り出した音には他の音が混ざる。StemGMD の本当のパート別録音で、打ごとの SN 比との順位相関は 0.78（キック）〜0.92（ハイハット）。スネアと同時に鳴ったハイハットは SN 比の中央値が +2.4 dB しかなく（単独なら +9.4 dB）、そのまま代表音にすると、キットのハイハットの 31〜33% が「ほぼ別の太鼓の音」になる。0.8（とその種類の中央値の小さい方）未満の打を候補から外すと 1〜3% に減る（`extract.confident_segments`）。重なった打も、打点（MIDI）と強さには残る。計画書の「信頼度表示」（Phase 2）の材料にもなる（`kit.json` の各音の `confidence`、`analysis.json` の `confidence_median`）。

**音の頭と終わりの打**（2026-12-19。キットの音の候補にしない打も、打点（MIDI）と強さには残る）:

- **音の終わりで切れた打は、キットの音の候補にしない**: 音の終わりを「次の打」と同じに扱い、終わりまで 0.15 秒未満の打は切り出さない（`select_isolated_hits` の `duration`）。その種類に、それしか切り出せる打が無いときだけ、使う。
- **位置を合わせられなかった打も、候補にしない**（`aligned_segments`。`refine_onsets` の `stats["corr"]` が None の打）: 音の頭で切れている打と、立ち上がりの無い打（立ち上がりの強さが、その種類の中央値の 1% 未満）。時刻が採譜の刻みのままなので、切り出した音の頭から立ち上がりまでの長さが、他の音とそろわない。その種類に、合わせた打の音が 1 つも無いとき（打が 4 つ未満の種類など）は、外さない。
- **頭の打は、無音を足して切り出す**: 打点が音の頭から 2 ms 以内の打（ループを小節の頭で切ったもの）は、切り出すときに、足りない分を無音で埋める（立ち上がりが、他の音と同じ「頭から 2 ms」に来る。それまでは、頭の 1 ms のフェードインが立ち上がりに掛かっていた）。
- きっかけ: StemGMD の標本の 1 曲で、曲の終わりで切れたキックの断片（41 ms）がキットの音に選ばれ、大きいキック 6 打に使われていた（その曲のキックの距離 0.354 → 0.198）。60 秒だけ解析するときは、終わりで切れる打が必ずある。正解の打点での MIDI だけの距離は、StemGMD の 12 曲で 1.007 → 0.988（キック 0.279 → 0.254）、E-GMD の 14 本で 0.848 → 0.845（キック 0.254 → 0.244）。記録は `docs/phase0/結果/2026-12-19_採譜v6_生音の標本と入力の音量.md` の 7。
- 見分けられないもの: 音が打の途中から始まるステムで、切れ方が深いとき（立ち上がりの鋭い音、または数 ms 以上切れた低い音）は、立ち上がりの欠けた音が候補に入ることがある。
- 評価の道具の方式 C（`render_kit` の `align`）も、頭から 2 ms 以内の打を鳴らす（置く位置が音の頭より前に出る分を捨てる。`render_midi` と同じ）。2026-12-19 まで、その打を丸ごと飛ばしていた（頭の打の時刻を合わせ直すようにしたら、方式 C のキックの距離だけが、1 曲で 0.1 ほど大きく出て、気付いた）。

**キットと MIDI の約束**（プラグインの `SampleEngine` と同じ。変えるときは両方を変える）:

- **強さ ↔ 音量**: MIDI の強さ 1〜127 は、種類ごとの打のピークの範囲（`kit.json` の `level_range_db`: [下限, 上限]）に dB で線形に対応する（`velocity_for_level`／`level_for_velocity`）。上限はその曲のその種類の最も大きい打、下限は「上限 − 30 dB」と最も小さい打の小さい方（`level_range_for`）。
- **音の選び方**: その種類の代表音のうち、ピークが目標に最も近い音。残りの差は音量で合わせる（持ち上げるのは +12 dB まで。下げる側は制限しない）。同じ強さなら同じ音（ラウンドロビンはしない。±0.5 dB の幅で回しても距離が 0.12〜0.17 増える）。
- **位置**: 各音は立ち上がりの 2 ms 前から始まる（`lead_sec`。打点が音の頭から 2 ms 以内の打は、足りない分を無音で埋めてある）。`render_midi` は打点の 2 ms 前から置く。プラグインは打点から鳴らし始め、2 ms を遅れとしてホストに伝える（ホストが補正して、立ち上がりが打点に重なる）。
- **チョーク**: シンバル以外は、同じ種類の次の打の立ち上がりから 5 ms で前の音を止める。
- `render_midi(hits, kit)` が、この約束で MIDI だけからキットを鳴らす参照実装。`render_kit(..., hit_features=…)`（方式 C）は打ごとに元の音の特徴で音を選ぶので、MIDI に無い情報を使っている。**プラグインで実際に鳴るのは `render_midi` の音。**
- C++ のエンジンと `render_midi` は 1 サンプル単位で一致する（差の最大 5e-7。`engine_parity.py`）。

**打の強さの正しさ**（`drumeval/metrics.py` の `hit_level_errors`。`run_eval.py` の表の「強さの外れた打」と、まとめの行。2026-12-25）: 打の大きさ（パート分けした音の、その打の区間の最大値 ＝ MIDI の強さの元）を、本当のパート別の録音での、同じ打の大きさ（正解の打の 3 ms 手前から、次の同じ種類の正解の打まで（種類ごとの区間の上限まで）の最大値）と比べる。打は、同じ種類で 30 ms 以内のものを 1 対 1 で対応させ、差から、曲と種類ごとの中央値を引く（パート分けした音の全体の音量や、キットの幅の違いは、強さに関係しない）。3 dB を超える打（強さにすると、30 dB の幅で 13 段ほど）と、6 dB を超える打を数える。対応の付いた打が 5 つに満たない種類は、出さない。

- **正解の打と、本当のパート別の録音が、両方ある標本にだけ出る**（StemGMD の標本。E-GMD の演奏を、生音のキットで、種類ごとに鳴らした曲 ＝ `make_kit_render_set.py`）。区分 A のパート別ステムは、分離の道具の出力で、本当の大きさではないので、出さない。分け直したステム（`make_separated_stems.py`）にも、出ない（元の曲の録音と比べても、圧縮と分け直しで、打ごとの大きさそのものが変わっていて、強さの正しさとしては読めない）。**区分 A に近い音での、強さの正しさを測る方法は、まだ無い。**
- 比べるのは、対応の付いた打だけ。余分な打と取りこぼした打は、入らない（採譜の良し悪しは、「打をまとめた数」で見る）。`--parts nmfd-oracle`（正解の打点から始める回）では、パート分けと、大きさの決め方だけの外れが出る。
- **MIDI だけで鳴らした音の距離は、強さの正しさを測れない**: キットの音の元になった打は、自分の大きさのまま鳴ると、キットの中から自分の音が選ばれて、倍率 1 で鳴る（元の音そのもの）。距離は、それを大きく数えるので、打の大きさを本当の値に置き換えても、0.5 dB 揺らすだけでも、距離は悪くなる。**強さの決め方を変えるときは、距離ではなく、この数（と、聞くこと）で決める。** 打の大きさと、キットの音の大きさ（`peaks_db`）は、同じ測り方にそろえておく（片方だけ変えると、距離も、はっきり悪くなる）。
- 目安（v6 の採譜から始める、製品の経路。2026-12-25）: StemGMD の 20 曲で、3 dB を超える打は、キック 3%、スネア 4%、ハイハット 21%（ひとりの打 12%、スネアと同時の打 38%）。タムとシンバルの多い 20 曲（`make_kit_render_set.py`）で、タム 15%、シンバル 36%（ほとんどがライド）。記録は `docs/phase0/結果/2026-12-25_打の強さの正しさ.md`。
- **キックの数字が上がったら、余分なタムを疑う**: キックの外れは、ほとんどが、同じ位置に出た余分なタム（採譜の誤検出）から来る（パート分けが、キックの音を、キックとタムに分ける。本当のタムが無い曲で起きる。切り出したキットのまま鳴らす分には、足されて元に近い音になるが、MIDI を DAW に渡すと、キックの位置にタムのノートがあり、キックの強さが小さい）。ハイハットと、同じ位置の余分なシンバルも同じ。正解の打点から始めた回では、キックの外れは、ほぼ 0（回帰テストの 12 曲で、キック 0.3%、スネア 4%、ハイハット 19%）＝ ハイハットの外れは、採譜ではなく、パート分けから来る。
- **とても弱いスネア**（その曲のいちばん大きい打より 30 dB 以上小さい打 ＝ ゴーストノート）は、3〜5 割が、大きすぎる側に外れる（パート分けした音に残る、ほかの音より、小さくは測れない）。
- 回帰テストの基準（`regression_baseline.json` の stemgmd）に、`level_off3_kick`・`level_off3_snare`・`level_off3_hihat`（曲ごとの割合の平均。正解の打点から始めた回）が入っている。強さの決め方やパート分けを変えて、この数字が悪くなったら、CI が止める。

**種類ごとのチャンネル**（`drumeval/mixer.py`。プラグインの `Mixer` と同じ。変えるときは両方を変える）: プラグインは、鳴った音を種類（kick、snare、hihat、tom、cymbal）ごとに EQ → コンプ → 音量 → 定位 に通して、左右に出す（Phase 1 の段階 3）。

- `StripSettings` が 1 つのチャンネルの設定（項目の名前と既定値は、プラグインの `kit::StripSettings` と `mix.json` と同じ）。`render_mix(hits, kit, mix)` が、`render_midi` と同じ鳴らし方で種類ごとの音を作り、それぞれのチャンネルを通して、ステレオで返す。既定の設定（`default_mix()`）なら、左右とも `render_midi` と同じ音。
- EQ: ローカット（12 dB/oct。20 Hz 以下なら通さない）、低域と高域のシェルフ、中域のピーク。係数は Audio EQ Cookbook（Robert Bristow-Johnson）の式。増減が 0 dB の帯は、何もしないのと同じ。
- コンプ: 1 サンプルごとの大きさ（dB）がしきい値を超えた分を比で下げる（折れ目は 6 dB の幅でなだらか）。下げる量を、アタックとリリースの時定数でならす。先読みは無い。その後にメイクアップ。
- 定位: 中央で左右とも 1 倍、端で片方が √2 倍（足した強さが一定）。ソロのチャンネルが 1 つでもあれば、ソロのチャンネルだけを鳴らす。ミュートはソロより強い。
- 設定のファイルは `mix.json`（キットのフォルダ、`kit.json` の隣。`save_mix`／`load_mix`）。種類の名前 → 項目の表で、書いていない項目は既定値。プラグインの「キットに保存」「キットから読む」と同じ形。
- C++ の `Mixer` と `render_mix` は、設定が止まっているときに 1 サンプル単位で一致する（3 通りの設定で、差の最大 5e-7。`engine_parity.py`）。鳴っている途中で設定を動かしたときの音（20 ms かけて動かす）は、Python の側には無い（プラグインの `PluginMixTest` が、段にならないことを確かめる）。

## パート分け（`drumeval/nmfd.py`）

- NMFD（非負値行列因子分解の畳み込み版）。採譜の打点で活性を縛る: 各打に「窓」（打点の少し前から、同じ種類の次の打の手前まで。上限はキック 1 秒、スネア・タム 1.5 秒、ハイハット 1 秒、シンバル 4 秒）を作り、活性は窓の中だけ許す。窓の中は自由なので、余韻も、同じ種類の取りこぼした打も、そのパートが受ける。KL ダイバージェンスの乗法更新を 40 回まわし、Wiener マスクで分ける。パートと残差の和は元に等しい。
- 残差の成分は、どのパートでも説明できない音（窓の外の取りこぼした打、打点の無いパーカッション、にじみ）を受ける。残差の活性には軽い罰（`residual_penalty` 0.5）を掛け、ドラムで説明できる残響や余韻まで残差が取らないようにする。ハイハットとシンバルのひな形には低域（300 Hz／200 Hz 未満）を持たせず、取りこぼしたキックがこれらのパートへ流れ込むのを防ぐ。タムの打が 4 つ以上あればタムのパートも作る（`parts_for_hits`）。
- **2026-11-15 に直した不具合**: それまでは「打点からの距離で 1 → 0 に下がる係数」を更新のたびに活性へ掛けていた。係数は打点のフレームでもハイハット 0.83・キック 0.93 で、40 回で累積するので、打点の後の音（余韻、残響）がパートから消えて残差に落ち、再現が「こもる」「痩せる」。正解の打点でも自己再現の距離が 2.6 あった（直した後 0.2）。比較用に従来の設定を残してある（`NMFDConfig(**LEGACY)`、`run_eval.py --nmfd-legacy`）。
- 計算は行列積にまとめてある（40 秒の音で数秒）。`compute_masks`／`apply_masks` でマスクを取り出せば、別の信号（本当のパート、にじみ）がどのパートへ行くかを測れる。
- 測り方: クラウドでも手元でも、`fetch_stemgmd_sample.py`（本当のパートがある。SN 比）と `fetch_egmd_sample.py`（タム・シンバル・電子系のキットがある。再現の距離と帯域の差）の標本に `run_eval.py --parts nmfd-oracle` を掛ける。区分 A では SpectraLayers のパート別ステムが SN 比の基準になるが、分け方の違い（ハットとシンバル）で大きく負になることがあり、目安にとどまる。数字は `docs/phase0/結果/2026-11-15_段階1の聞き比べ_と_NMFDの修正.md`。
- 学習モデルを使わないので権利が明確で軽い。弱いのは、スネアと同時に鳴るハイハット（スペクトルが重なる）とライドシンバル。質が足りなければ StemGMD で学習するモデル（計画書 3.3 の (1)）へ。

## エフェクトの当てはめ（`drumeval/fx.py`）

- チェーンは固定: 入力ゲイン → EQ（ローシェルフ 100 Hz、ピーキング、ハイシェルフ 5 kHz）→ リバーブ（RT60、高域の減衰、混ぜる量）。コンプ・歪み・ゲートはまだ無い。
- **これは Phase 0 の試作のチェーンで、プラグインのチェーン（`drumeval/mixer.py`: 種類ごとに EQ → コンプ → 音量 → 定位）とは別。** Phase 2 で当てはめをプラグインに入れるときは、`mixer.py` のチェーンを目標にする（当てはめた設定が、そのままプラグインのパラメータと `mix.json` になる）。リバーブは、プラグインの側にまだ無い。
- 初期値は解析的に出す（帯域ごとの長期スペクトルの差 → EQ とゲイン、目標の尾の減衰 → RT60）。そこから scipy の Powell 法（勾配なし）で多重解像度 STFT 距離を小さくする。
- 合成テスト（既知のパラメータを掛けた音を目標にする）では、距離が 4.8 → 0.2 まで下がり、パラメータも正解に近づく（`tests/test_fx.py`）。実ステムでは「乾いた音」の基準が要るので、`extract_kit.py --render` の再現や内蔵ライブラリの音を乾いた音として使う。
- PyTorch の微分可能な版（計画書 3.5 の手順 3）は、実ステムでこの形が効くと分かってから書く。

## 採譜モデル（`drumeval/features.py`、`model.py`、`infer.py`）

- 特徴量は対数メル（22.05 kHz、窓 1024、ホップ 220 ≒ 10 ms、64 バンド）。numpy だけで書き、C++ に同じ計算を移せるようにしている。
  式は `log(1 + log_scale × メルのパワー)`。`log_scale` は、モデルの json の `features.log_scale`（無ければ 1000 ＝ v6 までのモデル）。
  1000 だと、E-GMD の音（小さい）では、打の 7〜9 割が「ほぼパワーに比例する」区間に入り、音量で入力の桁が変わる。v7 からは 1e10（床を 70 dB 下げる。
  `train_transcriber.py --log-scale 1e10`。クラウドの試しの学習で、1000・1e6・1e8・1e10 を比べて決めた: 1e6 では、最大値が −18 dBFS より小さい音で
  ハイハットを落とす。1e10 なら、−30 dBFS まで平ら。16 bit の丸めの誤差が入力に出始めるので、これより下げない）。C++（`plugin/Source/Analysis/Features.*`、json を読む `readModelInfo`）も同じ項目を読む（CI の transcribe-parity）。
  `docs/phase0/結果/2026-12-23_採譜v7の準備_圧縮した音と対数メルの床と生音のキット.md` の 2 と 6。
- モデルは小さな CRNN（畳み込み2段 → 双方向 GRU → 各フレーム・各種類の確率）。打点はしきい値と局所最大で拾う。
- `train_transcriber.py` は、合成データ（`synth.py` の乱数パターン。道具立ての確認用）か E-GMD（`drumeval/egmd.py`。実データ、CC BY 4.0、5 種: kick/snare/hihat/tom/cymbal）で学習し、ONNX に書き出して ONNX Runtime と PyTorch の出力が一致することを確かめる。E-GMD の増強は、v6 まで（`--augment v6`、`drumeval.egmd.augment`）が、音量（−12〜+6 dB）・EQ・にじみ（ドラム以外のステムを混ぜる）・雑音・飽和・残響。v7 から（`--augment v7`、`drumeval/augment.py` の `augment_v7`）は、それに、コンプとリミッター（曲から分けたステムの音に寄せる）と、長い残響を足して、最後に最大値を −30〜+6 dBFS の中の値にそろえる。`--sample-kits data/stemgmd_single_hits` で、区間の一部を、E-GMD の演奏を生音のキットの 1 打ずつの音で鳴らした音にする（`drumeval/samplekit.py`。`--sample-kit-holdout` のキットは使わない ＝ そのキットの曲で、見ていないキットでの精度を測る）。**区間の位置と増強は、エポックごとに引き直す**（`EGMDChunks.set_epoch`。DataLoader は `chunk_loader` で作る ＝ ワーカーを、エポックごとに作り直す。2026-12-23 まで、ワーカーを使い回していて、エポックの番号がワーカーに届かず、どのエポックも同じ区間・同じ増強だった ＝ v6 までの学習。直した後のモデルの json には `new_chunks_each_epoch` が残る）。手順は `docs/phase0/E-GMD学習の手順.md`。`--finetune-stems data/stems --init-from <.pt> --holdout all` で、`run_eval.py` が書いた疑似正解（`hits_pseudo.csv`）で E-GMD のモデルを短く学習し直す（`drumeval/stems.py`。パートの無い種類は損失から外す。曲ごとの leave-one-out で前後の F を表にする）。CD 曲のステムで学習したモデルは評価用に限る（R3）。疑似正解は 2026-11-15 に作り直したので、それより前の `hits_pseudo.csv` で微調整したモデル（`crnn_ft_v5_*`、`crnn_ft_v5m_*`）はキックを数え過ぎる。微調整をやり直すときは、先に `run_eval.py` を 1 回走らせて疑似正解を書き直す。`--mix-init`（初期値との混合）は試した結果、採らない。
- **E-GMD の正解の時刻のずれ**（`drumeval/align.py`、`egmd_offsets.py`）: E-GMD の配布物は、正解の MIDI と音がファイルごとに一定量ずれているものがある（全部の 45,537 本: 10 ms 以上 18%、30 ms 以上 8%、50 ms 以上 3%、最大 245 ms。2026-12-18。test 分割は 31% と 9%）。`label_offset` が、音の立ち上がりの強さと打点の列の相互相関からファイルごとのずれを測る。`egmd.read_index` は `label_offsets.csv` があれば `Track.offset` に入れ、`egmd.track_hits` が直した時刻の打点を返す（学習の `EGMDChunks`、検証、`eval_egmd.py` が使う）。ずれは演奏と録音のまとまり（キット 1〜44 と 51〜58。`egmd.recording_group`）で決まるので、`egmd.check_offsets` が同じまとまりの他のキットと突き合わせ、正解の時刻が確かでないもの（測れない、山がはっきりしない、範囲の端、まとまりの中で値が割れている、中央値と 10 ms より食い違う）に `Track.offset_note`（理由）を付ける。学習と採点は、理由の付いたものを使わない（2026-12-18 から）。E-GMD の MIDI は、パッドが鳴らす音に合わせてノート番号を書き換えてあり、タンバリン（54）とカウベル（56）がある。`egmd.track_hits` は `egmd.EGMD_NOTE_MAP`（`GM_DRUM_MAP` に 54 → ハイハット、56 → シンバルを足したもの）で読む（2026-12-18 から）。v5 までのモデルは直さないラベルで学習した。v5 の M0-1（test の 60 本）は、直さない正解で 0.773、直した正解で 0.819。`train_transcriber.py` は、学習と検証に使うトラックにずれを測っていないものがあると始めない（`--no-label-offsets` で直さずに学習する）。`eval_egmd.py` は、曲ごとの平均（打の無い曲を 1 と数える）のほかに、打をまとめた値と、ずれの大きさで分けた M0-1 を出す。 **ずれは、ファイルの頭の打には、全部は当てはまらない**（`align.shifted_time`。2026-12-20 から）: ずれがあるのは、最初の打が頭から 100 ms 以内にある演奏だけ。ファイルの最初の打は、MIDI の時刻のまま鳴っていて、最初の打から約 100 ms より後の打が、ずれの通りに動いている。その間の打は、ずれの一部だけ動いている（頭の 100 ms が、ずれの分だけ縮むか伸びた形）。`track_hits`（学習と `eval_egmd.py`）と `stems.truth_hits_in_window`（`run_eval.py` が `label_offset.txt` を足すところ）は、最初の打を動かさず、最初の打から 100 ms かけて、ずれを 0 から全部まで直線で足す。音で時刻を読んだ 75 打との差は、平均 3 ms、最大 15 ms（2026-12-19 までの「全部の打に足す」では、平均 10 ms、最大 78 ms。最初の打は、ずれの分だけ間違っていた）。なぜこうなっているかは、分かっていない。全部のデータ（2,089 まとまり）と音での確かめは、`docs/phase0/結果/2026-12-20_採譜v6_区分Aでの結果と頭の打の正解.md` の 4。
- **にじみ**（`drumeval/bleed.py`、`make_bleed_set.py`）: 学習の増強でドラムの音に小さく混ぜる、ドラム以外の楽器の音。v6 からは自作の合成音だけを使う（v5 は区分 A の CD 曲のステムを使ったので評価用）。
- 学習したモデル（`models/*.onnx`）は原則コミットしない。例外として、合成データで学習した小さな `crnn_synth_v0.onnx`（657 KB）は手元での比較用にコミットしてある。

## 採譜の 2 段目（試し。`drumeval/second_pass.py`）

採譜が取りこぼした打を、パート分けの後で、そのパートの音で確かめて、打として足す。**評価の道具だけの試し**（`run_eval.py … --parts nmfd --second-pass hihat`）。プラグインと `analyzer.analyze`（C++ と一致させてある経路）には、入れていない（入れるかどうかは、区分 A の聞き比べで決める）。

- 候補は、同じ採譜モデルの出力を、その種類だけ、低いしきい値（0.3）で拾い直したもの。1 段目の打（モデルの json のしきい値）は、そのまま。
- 候補のうち、1 段目の同じ種類の打（と、先に足した打）から 50 ms 以上離れていて、その種類のパートの音（NMFD で分けた音。打は 1 段目のまま）に、立ち上がり（後 5 ms のパワー ÷ 前 15 ms のパワーが 9 dB 以上。候補の前後 20 ms の中）があり、大きさ（その後の 30 ms の最大値）が、1 段目の打の中央値より 20 dB 以上小さくないものを足す。1 段目の打が 4 つより少ない種類には、足さない。
- 足した打は、1 段目の打と同じに、後の段（強さ、合わせ直し、音の無い打を除く、切り出し、キット）を通る。**パート分けは、やり直さない**（やり直すと、悪くなる）。
- 表の列「2 段目で足した打」と、まとめの行に、足した数が出る。かっこの中は、足した打のうち、ほかの種類の採譜の打と同時（30 ms 以内）のもの（`second_pass.added_with_other_class`。正解が要らない内訳）。クラウドの 68 曲では、同時の打（足した打の 67%）は、3 分の 2 が、正解のハイハットの位置で、残りは、スネアなどの打の位置。どの打からも離れた打（33%）は、きれいな標本では、ほとんどが正解のハイハット、分け直したステムでは、半分が正解のハイハットで、4 割が、どの打も無い位置（何も無い所で鳴るハイハットは、ほとんどが、この中）。足した後の打の数は、「F（MIDI にした打点）」と、まとめの「MIDI にする打の、打をまとめた数」（「F kick」〜「M0-1」と「推定の打」と「打をまとめた数」は、足す前の採譜の打のまま）。
- 足す種類は、ハイハットだけを確かめてある（スネアは、取りこぼした打がパートの音に残っていない。シンバルは、効きが標本で分かれる）。
- **「2 つ鳴る打」の読み方**（`run_eval.py` の表とまとめ。2 段目を付けない回にも出る）: キットの音の中に、採譜が取りこぼした打（や、ほかの種類の打の漏れ）が入っていて、1 つの打で、2 つ鳴る打の数（Phase 1 の作業順の持ち越し 19）。音だけで数えるので、区分 A でも出る。ハイハットは、正解から数えた数と合う（クラウドの 68 曲で、曲ごとの順位相関 0.78）。スネアは、合わない（スネアの取りこぼしは、音に残っていない。数えているのは、スネアのキットの音の中の、聞こえる大きさの別の音）。キック・タム・シンバルは、この数え方が使えないので、出さない。正解の打点から始めた回（取りこぼしが無い。回帰テストの 26 曲）でも、スネア 5〜6%、ハイハット 3〜4% は出る（地の数）。**2 段目は、同じ立ち上がりの見つけ方で打を足すので、この数は、作りの上で減る**（2 段目が良いことの証拠には、ならない。区分 A での多さ、曲ごとの多さ、採譜モデルを変えたときの比べに使う）。
- クラウドの 68 曲（v6）での比べと、決めた値の理由は `docs/phase0/結果/2026-12-24_採譜の2段目_ハイハットの取りこぼし.md`（正解の要らない数は、13 節）。

## 曲から分けたステムに近い音の評価用ステム（`make_separated_stems.py`）

区分 A（曲から分けたステム）には、分離の道具が残した音（伴奏の残り、削られた打）があり、正解が無い。正解つきの標本（E-GMD、StemGMD）は、ドラムだけを録った音なので、それが無い。`make_separated_stems.py` は、標本のドラムに合成の伴奏を混ぜて、分離の道具（Demucs）でドラムを取り出し直した音を、標本と同じ形のフォルダにまとめる。正解は、元の標本のものを、そのまま使う（時刻は動かない）。

```
python analysis/make_separated_stems.py data/stemgmd_stems data/sep/stemgmd_master --master   # 混ぜた音の全体を圧縮して、最大値を 0 dBFS に（マスタリングした曲のつもり）
python analysis/make_separated_stems.py data/stemgmd_stems data/sep/stemgmd_mix               # 圧縮しない（最大値を −1 dBFS にするだけ）
python analysis/sweep_transcription.py モデル.onnx data/sep/stemgmd_master --conditions gain:0 --sweep-at gain:0
python analysis/run_eval.py data/sep/stemgmd_master --model モデル.onnx --parts nmfd
```

- 3 段（混ぜる → 分ける → まとめる）。途中のファイルは `<出力>/_work/` に置く（`mix/<曲>.wav` ＝ 混ぜた音、`separated/<曲>.wav` ＝ 分けたドラムのステム、`settings.json` ＝ 作ったときの設定）。済んだ段は飛ばすので、同じコマンドをもう一度打てば、続きから進む。同じフォルダに、別の設定で作ろうとすると、止まる。
- 伴奏は `drumeval/bleed.py` の合成音（ベース、撥弦、鍵盤、パッド、リード、声）を 2 本重ねたもの。大きさは、評価の区間のドラムの RMS より 3 dB 上（`--accomp-db`）。伴奏は、曲の名前と `--seed`（既定 7。学習のにじみの音は 0 で作るので、それと違う値）で決まる。分ける段の乱数（Demucs が、時刻をずらす量）は、曲の名前で決まる。同じ計算機で、`--threads` も同じなら、作り直しても、全サンプルが同じ値になる（`--threads` を変えると、最後の桁が変わる: 差の最大 7e-7）。
- 使う区間は、標本の `start.txt` の位置から `--seconds`（既定 60 秒）。できたフォルダにも `start.txt` を書く（元に無ければ 0）ので、採点の道具は、混ぜた区間をそのまま採点する。
- **Demucs の入れ方**: プロジェクトの venv に入れない（`pip install demucs` は torchaudio を連れてきて、torch の版を動かしうる。クラウドの torch 2.15 には、合う torchaudio の配布物が無い）。別の場所に、依存を引かずに入れて、`PYTHONPATH` で指す:

  ```
  pip install --target <別の場所> --no-deps demucs==4.0.1 einops julius openunmix omegaconf antlr4-python3-runtime pyyaml tqdm
  PYTHONPATH=<別の場所> python analysis/make_separated_stems.py …        # PowerShell は、先に  $env:PYTHONPATH = "<別の場所>"
  ```

  この入れ方では、Demucs が import の時に名前だけ要る 2 つ（torchaudio と dora-search）が無い。道具が、空の代わりを置く（Demucs の音声の読み書きと、学習の道具は、使わない。音は soundfile で読み書きする）。重み（htdemucs、84 MB）は、最初の回に、Demucs が `dl.fbaipublicfiles.com` から取ってくる（`~/.cache/torch/hub/checkpoints/`）。CPU で、音の長さの 6 割ほどの時間がかかる（クラウドの 4 コアで、`--threads 3` のとき、標本の 34 曲 ＝ 22 分ぶんが 13 分）。
- Demucs が入っていなければ、道具は、混ぜた音を書いた所で止まって（終了コード 2）、分けたステムを置く場所を言う。ほかの分離の道具で `_work/mix/` の音を分けて、ドラムのステムを、同じ名前で `_work/separated/` に置いてから、同じコマンドをもう一度打つ（`--no-separate` を付けると、Demucs が入っていても、呼ばない）。
- **Demucs の学習済みの重みは、非商用**（`docs/phase0/ライセンス一覧.md` の 5b）。評価にだけ使う。**分けた音を、学習データにしない**。作った音は、コミットしない（`data/` の下に置く）。
- **数字の高さは、区分 A の目安にならない**（伴奏は合成音で、分離の道具も 1 つ）。モデルどうしの比べに使う: 2026-12-24 の試しでは、分けると、v6 も v7 の試しのモデルも、打をまとめた M0-1 が 0.07〜0.15 下がり、試しのモデルは、ハイハットの余分が v6 の 1.3〜2.5 倍に増えた（`docs/phase0/結果/2026-12-23_採譜v7の準備_圧縮した音と対数メルの床と生音のキット.md` の 6.9）。

## タムとシンバルの多い評価用ステム（`make_kit_render_set.py`）

StemGMD の標本（`fetch_stemgmd_sample.py`）には、本当のパート別の録音があるが、タムの打がほとんど無く、シンバルも 1 つの演奏に偏っている。E-GMD の標本には、タムもシンバルもあるが、パート別の録音が無い。`make_kit_render_set.py` は、E-GMD の演奏（MIDI）を、StemGMD の「1 打ずつの音」のキット（`fetch_stemgmd_single_hits.py`）で、種類ごとに別々に鳴らして、**本当のパート別の音と、正解の打の、両方が付いた**評価用ステムを作る。できたフォルダは、標本と同じ形なので、`run_eval.py` が、そのまま読む（種類ごとの距離、NMFD の SNR、強さの外れた打）。

```
python analysis/fetch_stemgmd_single_hits.py                                    # キットの材料（0.2 GB）
python analysis/make_kit_render_set.py <E-GMD のフォルダ> data/egmd_kit_render    # 20 曲（クラウドで 1 分ほど）
python analysis/run_eval.py data/egmd_kit_render --model モデル.onnx --parts nmfd
```

- **E-GMD のフォルダ**は、MIDI があればよい（音は読まない）。PC では、学習に使っている `e-gmd-v1.0.0` のフォルダ。クラウドでは、MIDI だけの配布物（`https://storage.googleapis.com/magentadata/datasets/e-gmd/v1.0.0/e-gmd-v1.0.0-midi.zip`、0.1 GB。CC BY 4.0）を `data/` の下に広げて、中の `e-gmd-v1.0.0` を渡す。
- **演奏の選び方**: 同じ演奏の、キット違いの録り直し（ファイル名の終わりの番号だけが違う。E-GMD は 1,059 の演奏 × 43 キット）を、番号の最も小さい 1 本にまとめる。頭の 40 秒（`--seconds`）に、打が 60 以上、キックとスネアが 8 打ずつ以上あって、最後の打が 15 秒より後の演奏から、タムとシンバルの「少ない方の数」が多い順に、20 曲（`--n`）。同じ数なら、道の順。鳴らすのは、キットに音のある種類の打だけ（`drumeval.samplekit.FINE_TO_PIECE`。E-GMD の MIDI は `drumeval.egmd.EGMD_NOTE_MAP` で読む）で、正解（`hits.csv`）も、鳴らした打だけ。
- **キット**は、名前の順に、1 曲ずつ回す（10 キットなら、2 曲ずつ）。`--kit-names bluebird,brooklyn` で、使うキットを絞る。
- **できるフォルダ**（曲ごと。名前は `k01_<キット>`）: `drums.wav`（種類ごとの音の和。最大値 −1 dBFS、24 bit、長さは、最後の打の 2 秒後か、`--seconds` の短い方まで）、`kick.wav`・`snare.wav`・`hihat.wav`・`tom.wav`・`cymbal.wav`（本当のパート別の音。打の無い種類は、書かない）、`hits.csv`（正解）、`start.txt`（0 ＝ 頭から評価する。無いと、`run_eval.py` は、ドラムの鳴り始めを探して、頭の何秒かを捨てることがある）、`source.txt`（元の MIDI と、キットの名前）。種類ごとに鳴らして足した音が、全部を一度に鳴らした音と同じことを、道具が確かめる（種類をまたいで音を止める決まりは、無い）。
- **乱数を使わない** ＝ 同じ MIDI と同じキットなら、作り直しても、全部のファイルが同じ（全部の配布物の 45,537 本からでも、キット 1 番だけの 1,059 本からでも、同じ 20 曲になることを確かめた。2026-12-25）。もう何かあるフォルダには、書かない（`--overwrite` で書く。前の回の曲のフォルダは、消さない）。
- E-GMD の配布物の「音と MIDI のずれ」（`egmd_offsets.py`）は、関係しない（E-GMD の音は使わない。時刻は、MIDI の時刻そのまま ＝ `label_offset.txt` は要らない）。
- **権利**: E-GMD の MIDI も、StemGMD の音も、CC BY 4.0（`docs/phase0/ライセンス一覧.md`）。できた音は、評価にだけ使う。コミットしない（`data/` の下に置く）。製品に入れない。
- **読み方**: フィルの多い演奏が選ばれる（タムとシンバルの多い順なので）。採譜は、ふつうの曲より、ずっと当たらない（v6 で、ハイハットとシンバルは、正解の半分ほど）。**採譜の数字の高さを、ほかの標本と比べない**。この標本のハイハットは、多くがペダルで、ライドの刻みと重なる ＝ **ハイハットの数字も、ふつうの曲の数字として読まない**。音は、1 打ずつの音を置いただけ ＝ 圧縮も残響も、ほかの楽器も無い、きれいな音（区分 A の音とは、遠い）。使うのは、**同じ採譜モデルで**、タムとシンバルの、パート分け・キット・打の強さを、前後に比べるとき（記録は `docs/phase0/結果/2026-12-25_打の強さの正しさ.md` の 4）。
- **採譜モデルどうしの比べには、使わない**: 選ばれる 20 の演奏のうち、16 は E-GMD の学習の分割、2 は検証の分割（試験の分割には、タムとシンバルの両方が多い演奏が、2 つしか無い）。採譜 v7 からは、E-GMD の演奏を、生音のキット（bluebird と brooklyn 以外）で鳴らした音を、学習で見る ＝ この標本は、見たことのある演奏とキットになる。モデルどうしを、生音のキットで比べるのは、`eval_egmd.py … --sample-kit bluebird,brooklyn`（試験の分割の演奏を、学習に使わないキットで鳴らす）。

## 2 つの回の、違う所だけを聞き比べる（`listen_diff.py`、`listen_answers.py`）

60 秒の音を 3 本（元、A の回、B の回）通して聞いても、どこが違うのかは、なかなか分からない（区分 A の聞き比べで、「よく分からない」「曲ごとに違う」が続いた。2026-12-23）。この道具は、2 つの回の「MIDI だけで鳴らした音」（`rerender_midi_<タグ>.wav` ＝ プラグインで鳴る音）の、違いの大きい所だけを抜き出して、並べる（2026-12-25）。

```
python analysis/run_eval.py data/stems --model モデル.onnx --parts nmfd --render --tag v6k --out data/results/v6k.md
python analysis/run_eval.py data/stems --model モデル.onnx --parts nmfd --render --tag v6s --second-pass hihat --out data/results/v6s.md
python analysis/listen_diff.py data/stems --a v6k --b v6s --blind
（曲ごとの WAV を聞いて、listen.md の終わりの欄に、答えを書く）
python analysis/listen_answers.py data/results/listen_v6k_vs_v6s
```

- 入力は、`run_eval.py … --render --tag <タグ>` が曲のフォルダに書いたもの（`original_cut.wav`、`rerender_midi_<タグ>.wav`、あれば `hits_model_<タグ>.mid`）。タグの無い回は `-` と書く。`--name rerender_parts` で、ほかの音も比べられる。
- 出力は、`<ステムのフォルダの隣>/results/listen_<A>_vs_<B>/`（`data/stems` なら `data/results/listen_v6k_vs_v6s/`。`--out-dir` で変えられる）に、曲ごとの `<曲ID>.wav`、`listen.md`（か所の一覧と、答えの欄）、`listen.json`（同じ中身と、細かい数字）。**元の音が入るので、`data/` の外に置かない・コミットしない。**
- 曲ごとの WAV は、違いの大きい所を、大きい順に、最大 6 か所（`--spots`）。1 か所は、**合図の音 → 元 → A → B**（3 秒ずつ ＝ `--clip-sec`。1 か所で約 11 秒、1 曲で約 1 分）。音量は、評価の距離と同じ合わせ方（A と B の全体の RMS を、元に合わせる）で、3 つに同じ倍率を掛ける。
- **違う所は、A と B の音だけで選ぶ**（元の音は使わない。どちらが元に近いかは、聞いて決める ＝ 距離だけで決めない）。A と B を、約 46 ms の窓の、帯域ごとの大きさ（30 帯域。パワーの 0.3 乗）にして、帯域ごとの差を足す。全体の音量の差（打の多い回は、RMS を合わせると、ほかの打が全部、少し小さくなる）は、先に取り除く。帯域の差が、大きい方の 1 割（パワーで約 1.4 dB）より小さい分も、数えない。その差を、1 か所の長さの、真ん中を重くした窓で均して、大きい所から、重ならないように取る。均した差が、元の平均の大きさの 1% より小さい所は、取らない（クラウドの標本で、閉じたハイハット 1 打が有るか無いかの違いは、1.5〜2.5%。開いたハイハットは 28%）。
- 打が同じで、キットの音だけが違う 2 つの回（キットの選び方の直しの前後）にも使える。打点の MIDI が両方にあれば、1 か所ごとに、片方にしか無い打（同じ種類で 30 ms 以内の打を、同じ打とみなす）と、そのうち、ほかの種類の打と同時（30 ms 以内）のものの数も書く。
- **`--blind`**: A と B の順を、か所ごとに入れ替える（「元 → 1 つ目 → 2 つ目」）。どちらが先かは `listen.json` の `order` にだけ書き、`listen.md` には、打の違いも書かない。順は、`--seed`（既定 0）と、曲 ID と、か所の番号だけで決まる（同じ材料なら、何度作っても同じ。`listen_diff.blind_order` で、後から出せる）。
- **答え**は、`listen.md` の終わりの欄に、1 か所ごとに書く: `<曲ID>: 1=2 2=1 3== 4=?`（か所の番号 `=` 答え。間を空けない）。答えは、`1`／`2`（1 つ目・2 つ目が元に近い。`--blind` でない回は、`A`／`B` でもよい）、`=` ＝ 同じに聞こえる、`?` ＝ 分からない。書かないか所は、そのまま。気になった所は、欄の下に、`<曲ID> の <か所>: 文` の形で足す。欄の頭の「一覧の番号」は、消さない（答えと一覧が、同じ回のものかを確かめる印）。
- **数える**のは `listen_answers.py <フォルダ>`: 順を伏せた回は、ここで初めて、1 つ目・2 つ目を A・B に直して、A が元に近い／B が元に近い／同じ／分からない／答えなし、を数える（まとめは画面に、表は、同じフォルダの `answers.md` と `answers.json`。音は入らない ＝ 貼ってよい）。か所は、同じ曲の中で、似た違いが並ぶ（独立ではない）ので、曲ごとに、どちらが多いかも出す。A か B と答えたか所で、その 3 秒の「元との距離」（`listen.json` の `dist_a`・`dist_b`）の向きが、答えと合うかも数える（距離が、聞こえ方と合うかの材料。聞く前には見ない）。`answers.md` のか所ごとの表に、順、答え、片方にしか無い打、書いた言葉が並ぶ。`--answers 答え.txt` で、欄を写した別のファイルを読む（チャットに貼った答えを、クラウドで数えるとき。UTF-8、UTF-16、Shift_JIS）。読めない書き方（`1= 2`、順を伏せた回の `A`、一覧に無いか所、同じか所に違う答え）は、数えずに、知らせる。
- **答えと一覧を、取り違えない守り**: (1) 欄の「一覧の番号」が、`listen.json` の一覧（比べた回、曲、位置、順）と合わなければ、`listen_answers.py` は止まる（音を作り直した後の一覧で、前の答えの順を戻すと、A と B が、でたらめに入れ替わる）。番号の行の無い答えは、数えるが、「確かめていない」と書く。(2) `listen.md` に何か書いてあるか、`answers.md` があるフォルダには、`listen_diff.py` は、作り直さずに止まる（`--overwrite` で作り直す。前の答えは消える。答えを残すなら、`--out-dir` で別のフォルダに）。
- クラウドの標本（分け直したステムの 8 曲、2 段目なし／あり）では、8 曲で 42 か所（10 秒）。そのうち 40 か所に、打の違いが入っていた（2 段目で足した 227 打のうち、115 打が、か所の中）。

## テスト

```
cd analysis && python -m pytest -q tests
```

合成データで指標の動き（完全一致で 1、許容誤差の外で 0、EQ を変えると距離が増える、など）と、ラベル → 合成音 → 基準値の採譜 → 採点 の通し、切り出し → キット → 再生、エフェクトの当てはめ、学習 → ONNX → ONNX Runtime を確かめる。torch が無ければ学習のテストは飛ばす。解析の参照実装（ステム → キットと MIDI → 鳴らし直し）と、エンジンの一致の検査そのものも確かめる。種類ごとのチャンネル（`tests/test_mixer.py`）は、EQ の周波数特性（係数から計算した値と、実際に通した音）、コンプの静的な曲線とアタック・リリース、定位、ミュートとソロ、`mix.json` の読み書きを確かめる。一致の検査そのもの（`tests/test_engine_parity.py`）は、検査に使う設定が全部の項目をどこかの種類で既定値から動かしていることと、音量の 0.1 dB の違い・1 サンプルのずれ・左右の入れ替え・無音・モノラルを検査が落とすことを確かめる。

## 評価用の MIDI 曲（`eval_midi/`）

`make_eval_midi.py` で生成した 7 曲（ドラム ch 10 ＋ベース＋コード＋リード、`hits.csv` と `sections.csv` 付き）。自作の内容なのでコミットしてある。`data/stems/` にコピーし、DAW の VST で書き出して SpectraLayers で分離した `drums.wav` を足すと、正解付きの評価用ステムになる（手順は各フォルダの README）。

## データの置き場（コミットしない）

```
data/
  stems/<曲ID>/drums.wav | .flac  分離済みのドラムのステム
  stems/<曲ID>/hits.csv | .mid    打点の正解（あれば）
  stems/<曲ID>/sections.csv       区間のラベル（start_sec,end_sec,label）
  sep/<名前>/<曲ID>/drums.wav      make_separated_stems.py が作る評価用ステム（伴奏を混ぜて、分け直した音。評価にだけ使う）
  egmd_kit_render/<曲ID>/drums.wav  make_kit_render_set.py が作る評価用ステム（E-GMD の演奏を、生音のキットで鳴らした音。本当のパート別の音と正解つき）
```

曲ID と出どころは `docs/phase0/評価用ステム一覧.md` に書く。
