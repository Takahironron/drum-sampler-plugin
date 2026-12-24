# CLAUDE.md

このリポジトリは、Takahiro が個人で開発するドラム音源プラグインのものです。Phase 0（技術検証）は M0 判定「続ける」で終わり（`docs/phase0/M0判定.md`、2026-11-03 確定）、現在は Phase 1（MVP）です。作業順と進み具合は `docs/plan/Phase1作業順.md` にあります（Phase 0 の記録は `docs/plan/Phase0作業順.md`）。作業を終えたらその「進み具合」の表を更新する。

## やり取りのルール

- Takahiro とのやり取り、コミットメッセージ、ドキュメントは日本語で書く。
- 計画書の「要確認」は確かめていない項目。確かめたら計画書を更新し、出典を書く。
- 期間の見込みは根拠のある数字ではない。ライセンスの記述は種類の整理で、法的な判断ではない。

## プラグインの仕様（4点）

1. 曲から抽出したドラムのステムを読み込み、各パートのキットを画面に自動で割り当てる。
2. 各パートのキットを、エフェクト込みで再現する。
3. 既存製品の全機能を網羅しつつ、直感的な UI にする。
4. 基準パターンから Verse／Chorus／Intro などの曲の展開を複数生成する。

## 開発の条件

- JUCE（C++、CMake）の VST3。Windows を先に出し、macOS／AU（と CLAP）は Phase 5。
- **Linux 版は、無理に実装しない。優先度を下げる**（2026-12-06、Takahiro）。Linux 版という製品は無い。Linux のビルドは、クラウドと CI で検査（メモリ検査、スレッドの検査、Python との一致、確保の数）を走らせる場所として使う（同じ C++ が Windows で動くので、Windows 版を守るための検査）。ここから先は、この指示の読み取り: Linux でしか起きない問題（OS のライブラリ、字、コンパイラの版の違い）に時間をかけない。検査が Linux の事情で赤くなったら、深追いせず、その検査を Linux で走らせる範囲を狭めて、Takahiro に知らせる。Linux のための機能や、Linux だけの検査を、新しく足さない。
- 個人開発（週20〜30時間を仮定）、実時間で動くこと。
- JUCE は AGPLv3 と商用ライセンス（EULA）の二本立て。JUCE 8 の無料階層（Starter、年 $20,000 まで）はスプラッシュ画面が不要。売上が超えたら Indie。VST3 SDK は 3.8 以降 MIT（JUCE 8.0.15 の同梱版は 3.8.0）。詳細と出典は `docs/phase0/ライセンス一覧.md`。

## 計画の要点（詳細は `docs/plan/ドラム音源プラグイン開発計画.md`）

### 構成

- **解析はすべてオフライン（裏のスレッド）**、音を鳴らす実時間処理と切り離す。音を鳴らすスレッドでは推論しない。
- 解析の5段: ① 前処理（テンポ・拍。ホストのテンポを優先）→ ② 採譜（打点の時刻・種類・強さ → MIDI）→ ③ パート分け → ④ 一打の切り出し（強さ別の層、ラウンドロビン）→ ⑤ キット候補 → ⑥ エフェクトの当てはめ。
- キット候補は3通り: (a) ステムから切り出した音（初期値）、(b) 内蔵ライブラリの近い音（埋め込みで検索）、(c) モーダル合成のパラメータの当てはめ（Phase 2）。
- エフェクトは固定の形のチェーン（パートごと: EQ → コンプ → 歪み → ゲート。共通: リバーブ、センド・定位、バスコンプ）を合成による分析（analysis-by-synthesis）で当てはめる。目標は「正解の設定を当てる」ではなく「聞いて同じに聞こえ、後から直せる」。
- 採譜は CRNN 系などを PyTorch で学習し、ONNX にして ONNX Runtime（MIT）で動かす。

### 音源方式（ハイブリッド）

- サンプル再生を全パートの土台にする。
- キック・スネア・タムはモーダル合成（線形＋張力の変調＋ビーターの衝突＋空気の結合・響き線の簡易版。D2 の選択肢1→2→3の順）。
- シンバルは当面サンプル。非線形の板（von Kármán）は v1.x 以降（D3 仮説2）。
- 電子系はアナログ風の合成（オシレーター＋ノイズ＋エンベロープ）。
- 各パートは「サンプル層」と「合成層」を比率で混ぜられる。

### モジュール

`Analyzer`（オフライン解析）、`KitModel`（キット・層・FX 設定のデータ）、`Engine`（`SampleVoice`・`ModalVoice`・`SynthVoice`、チョーク、FX チェーン、バス、個別出力）、`Sequencer` と `Arranger`（基準パターン、区間、展開の生成、ホスト同期）、`UI`。

### 開発の順序と品質

- 解析は Python（PyTorch、librosa など）で試作し、精度を確かめてから C++／ONNX に移す。音源側は最初から JUCE で書く。
- pluginval で VST3 を自動検査、GitHub Actions で Windows と macOS のビルド、解析の精度は固定の評価用ステム集で毎回測る（回帰テスト）。回帰テストは CI の analysis-regression（StemGMD 12 曲と E-GMD 14 本。基準は `analysis/regression_baseline.json`、比べるのは `analysis/check_regression.py`）。解析を直して数字が良くなったら、`--update` で基準を更新してコミットする。
- Takahiro の評価用ステム（区分 A、CD 曲）はクラウドに無い。パート分け・切り出し・再現を変えるときは、先にクラウドで E-GMD と StemGMD の標本（下の表）で前後を測り、それから Takahiro に区分 A での実行と聞き比べを頼む。
- **プラグインで鳴る音は、MIDI（時刻・種類・強さ）だけでキットを鳴らした音。** 物差しは `run_eval.py` の「MIDI だけで鳴らす」（`rerender_midi.wav`。キットは `extract.build_kit_by_level`）。方式 C（`rerender_parts.wav`）は MIDI に無い情報を使う（打ごとの音色と、位置の合わせ直し。距離は代表音の選びの乱数で、12 曲平均が ±0.03 揺れる）。キックやスネアだけの違いは、混ざった音の距離ではなく表の「種類ごとの距離」で見る。曲ごとの MIDI だけの距離は、打点が少し変わるだけで 0.1 ほど動くことがある（キットに選ばれる音が入れ替わる。2026-12-19 の記録の 6〜7）。直しの効きは、1 曲の数字ではなく、平均と、何曲が良くなったかで見る。**採譜を変える直し（モデル、しきい値、入力の音量）は、距離の平均と曲の数だけで決めない**: 2026-12-23 に、距離の平均が 0.07 良く、10 曲のうち 8 曲が良くなった変更（入力の音量をそろえる）が、聞くと逆だった。距離は、余分な打が減った分を大きく数え、抜けた打（スネア、キック）を小さく数える、と読める。`run_eval.py` のまとめの「打をまとめた数」（種類ごとの当たり・余分・取りこぼし。区分 A では疑似正解に対して）で、スネアとキックの当たりが減っていないかも見て、食い違ったら、聞くまで決めない（`docs/phase0/結果/2026-12-23_採譜v6_聞き比べの結果と決めたこと.md` の 5）。鳴らし方の決まり（キットと MIDI の約束）は `analysis/README.md`。Python の `render_midi` と C++ の `SampleEngine` は 1 サンプル単位で一致させてあり（CI の engine-parity）、変えるときは両方を変える。種類ごとのチャンネル（EQ → コンプ → 音量 → 定位）も、Python（`drumeval/mixer.py` の `render_mix`）と C++（`plugin/Source/Mixer.*`）で一致させてある（同じ検査の「ミキサー」。設定の式・既定値・`mix.json` の項目を変えるときは両方を変える）。採譜の入口（間引き・入力の音量をそろえる（モデルの json に項目があるとき）・対数メル・打点を拾う）も Python（`drumeval/features.py`、`infer.py`）と C++（`plugin/Source/Analysis/`）で一致させてある（CI の transcribe-parity）。対数メルの式は `log(1 + log_scale × メルのパワー)` で、`log_scale` は、モデルの json の `features.log_scale`（無ければ 1000 ＝ v6 までのモデル。v7 からは 1e10。2026-12-23）。これも両方が読む（`FeatureConfig.log_scale`／`FeatureConfig::logScale`、json を読む `load_meta`／`readModelInfo`。0 以下なら、どちらも止まる。検査は、transcribe-parity の `log_scale/` の 2 本と、pipeline parity の 7 本目）。**`FeatureConfig` の既定値（1000）は、「json に項目が無い」ときの意味なので、変えない**（変えると、v6 までのモデルの入力が変わる）。採譜の後の段（パート分け、打点の合わせ直し、切り出し、キット、強さ）も Python（`drumeval/analyzer.py` の `analyze`）と C++（`plugin/Source/Analysis/` の `analyze`）で一致させてある（CI の analyze-parity。打の数・種類・強さとキットの音の選びは同じ、時刻と波形の差は丸めの分だけ）。変えるときは両方を変える。キットの音の候補にしない打（音の終わりで切れた打、位置を合わせられなかった打 ＝ `aligned_segments`／`alignedSegments`）と、音の頭と終わりの間際の打の合わせ方（音の外を無音として、ひな形と比べる）も、この一致の中にある（2026-12-19。`analysis/README.md` の「音の頭と終わりの打」。検査は、合成のステムの 4 本目）。プラグインの「ステムを解析」が通る経路の全体（音声ファイルの読み方、モデルの json、結果のフォルダ `kit.json`・WAV・`hits.mid`・`analysis.json`）も、Python（`analyze_stem.py` と同じ `analyze` → `save_analysis`）と C++（`plugin/Source/StemAnalysis.cpp` の `analyzeStem`）で一致させてある（CI の transcribe-parity の中の pipeline parity。24 bit の WAV は全サンプルが同じ値、`hits.mid` は同じバイト列）。プラグインの中の再生（プレビュー。`plugin/Source/Preview.*`）も、同じ物差しに合わせてある: 「再現」は、同じ打点を MIDI で送った音と差 0、「元のステム」は、ステムのサンプルそのもの（`PluginPreviewTest`）。
- **E-GMD の配布物は、正解の MIDI と音がファイルごとにずれているものがある**（全部の 45,537 本で、18% が 10 ms 以上、3% が 50 ms 以上。test 分割は 31% と 9%）。学習と採点の前に `analysis/egmd_offsets.py` で測って直す（`label_offsets.csv`、評価用フォルダは `label_offset.txt`）。ずれは演奏と録音のまとまり（キット 1〜44 と 51〜58）で決まるので、同じまとまりの他のキットと突き合わせ、正解の時刻が確かでないもの（2〜3%）は学習にも採点にも使わない（`drumeval.egmd.check_offsets`。多数決は使わない: 打が同じ間隔で並ぶフィルでは、多数が間違った山を選ぶ）。**E-GMD の MIDI は、パッドが鳴らす音に合わせてノート番号を書き換えてあり、タンバリン（54。2 キットはハイハットの打が全部これ）とカウベル（56）がある。E-GMD の正解は `drumeval.egmd.EGMD_NOTE_MAP` で読む**（`labels.GM_DRUM_MAP` は変えない。区分 A の採点と、C++ と一致させた表が使う）。v5 までのモデルは直さないラベル（ずれもタンバリンも）で学習した。v5 の M0-1（E-GMD test の 60 本）は、直さない正解で 0.773、直した正解で 0.819（2026-11-17）。これは曲ごとの平均（その種類の打が無い曲を 0 か 1 と数える）で、打をまとめて数えると 0.898（2026-12-06）。この 2 つは 2026-12-18 の変更（確かでないものを外す、タンバリンを数える）の前の正解のもの。新しい正解で測り直すと、曲ごとの平均 0.819、打をまとめた値 0.892（test の 58 本。v5 はタンバリンの打の 8 割以上を取りこぼす）。v6（2026-12-19。正解を直して学習した、製品に入れられる最初のモデル）は、同じ 58 本で、曲ごとの平均 0.886、打をまとめた値 0.935（モデルの `.json` のしきい値 ＝ 検証の分割で選び直した kick 0.8／snare 0.8／hihat 0.85／tom 0.9／cymbal 0.7 での値。2026-12-20、Takahiro の PC。`docs/phase0/結果/2026-12-20_採譜v6_区分Aでの結果と頭の打の正解.md` の 1。キック・スネア・ハイハット・タムが 0.8 のときは 0.887／0.936 ＝ `2026-12-19_採譜v6_EGMDでの結果.md`）。**ここまでの v5 と v6 の数字は、頭の打の正解を直す前（2026-12-19 まで）の読み方のもの**（下）。**直した正解での test の 58 本は、v5 が曲ごとの平均 0.820／打をまとめた値 0.893、v6 が 0.887／0.936**（2026-12-23、Takahiro の PC。直しでの動きは、どちらも +0.001。`docs/phase0/結果/2026-12-23_採譜v6_聞き比べの結果と決めたこと.md` の 1）。これからのモデルは、この v6 の数字（打をまとめた値 0.936）と比べる。**手元で使う採譜モデルは v6**（2026-12-23。区分 A の聞き比べで、v5 より良い ＝ Takahiro）。`eval_egmd.py` は両方を出す。打をまとめた値を主に見る。しきい値も、学習の後に検証の分割で、打をまとめた F が最も高い値を選んで、モデルの `.json` に書く（`eval_egmd.py --write-thresholds`。test の分割では選ばない。学習が選ぶ値は曲ごとの平均で選ぶので、適合率の側に寄る。候補は 0.3〜0.95 で、学習の中の検証と同じもの ＝ `drumeval.features.THRESHOLD_GRID`。学習は打のあるコマに 4〜8 倍の重みを掛けるので、良いしきい値は 0.8 より上に来ることがある）。これより前の記録の E-GMD の数字は、直さない正解のもの。`train_transcriber.py` は、使うトラックにずれを測っていないものがあると学習を始めない。**E-GMD の音の頭の打には、ファイルのずれの全部は当てはまらない**（2026-12-19 にクラウドの一部で見つけ、2026-12-20 に、全部のデータ ＝ 2,089 の「演奏 × 録音のまとまり」と、音から立ち上がりを読んだ 75 打で確かめた）。ずれがあるのは、最初の打が頭から 100 ms 以内にある演奏だけ。ファイルの最初の打は、MIDI の時刻のまま鳴る。最初の打から約 100 ms より後の打は、測ったずれの通りに動いている。その間の打は、ずれの一部だけ動いている（頭の 100 ms が、ずれの分だけ縮むか伸びた形。「境目より前は動かない」ではない）。**正解の読み方は、これに合わせてある**（2026-12-20）: `drumeval.align.shifted_time`（最初の打からの時間に比例して、100 ms ＝ `EGMD_HEAD_RAMP_SEC` で、ずれの全部になる）。使うのは `egmd.track_hits`（学習と `eval_egmd.py`）と `stems.truth_hits_in_window`（`run_eval.py`、`sweep_transcription.py` が `label_offset.txt` を足すところ）。音で読んだ打との差は、平均 3 ms、最大 15 ms（全部の打に足す読み方だと、平均 10 ms、最大 78 ms）。なぜこうなっているかは、分かっていない（元の Groove MIDI Dataset の MIDI と、頭の打の時刻は同じ ＝ 録り直しの中で起きている）。v6 は、直す前の正解で学習した。次のモデル（v7）から、直した正解で学習する（学習の道具は、モデルの `.json` に `label_head_ramp_ms` を書く。v6 までの json には無い）。記録は `docs/phase0/結果/2026-12-20_採譜v6_区分Aでの結果と頭の打の正解.md` の 4（前の調べは `2026-12-19_採譜v6_生音の標本と入力の音量.md` の 8）。
- **採譜モデル（v6 まで）は、入力の音量で答えが変わる**（2026-12-19）。音量をそろえずに対数メルを見るので、学習で見た範囲（E-GMD の音は小さい: 最大値の中央が −15 dBFS。学習で音量を揺らす幅は −12〜+6 dB）より大きい音では、スネアとタムの誤検出が増え、小さい音では取りこぼしが増える。生音のキットの標本（StemGMD の 12 曲、最大値が −1 dBFS）で、打をまとめた M0-1 は、そのままで 0.872、最大値を −15 dBFS にそろえると 0.911（E-GMD は変わらない）。区分 A のステムも音が大きく（最大値の中央が −0.3 dBFS）、−15 dBFS にそろえると、採譜の M0-1（疑似正解）は 0.719 → 0.730、製品の経路の距離（MIDI だけで鳴らす）は 1.523 → 1.452 で、10 曲のうち 8 曲が良くなる（2026-12-20。v5 は 1.539）。**ただし、聞くと、そのままの v6 の方が、元に近い傾向だった**（2026-12-23、Takahiro。曲ごとに違う。疑似正解で数えると、そろえた回は、余分なキックが半分に減る（231 → 115 打）かわりに、当たっていたスネアを 54 打（7%）落とす）。しきい値では直らない。E-GMD の外の音で採譜の数字を読むときは、入力の音量も見る（`analysis/sweep_transcription.py`）。**入力の音量をそろえる処理は、モデルの `.json` の項目 `input_level`（`{"stat": "peak", "dbfs": -15.0}` の形）で入る**（2026-12-20）: 間引いた後の音の最大値を、その値にそろえてから、対数メルを作る（そろえるのは採譜の入力だけ。パート分けと切り出しは、元の音量のまま）。Python（`drumeval.infer` の `model_input_level`・`input_gain`・`transcribe_onnx`）と C++（`Features` の `inputGain`、`Transcriber`、json を読む `StemAnalysis.cpp` の `readModelInfo`）で一致させてある（CI の transcribe-parity ＝ 大きい音・小さい音・そのままの 3 本で、掛ける倍率も比べる。pipeline parity ＝ 小さい音のステムを、`input_level` のあるモデルで、結果のフォルダまで通す）。変えるときは両方を変える。項目が無ければ、音量に手を付けない。json に書ける物差しは `peak` だけで、知らない書き方のときは、Python も C++ も、黙って無視せずに止まる。**v6 の `.json` には、書かない**（2026-12-23 に決めた。区分 A の聞き比べで、そろえた方が良くはなかった。プラグインの採譜は今まで通りで、仕組みは残す。これからのモデルの json に書くときは、聞き比べで確かめてから。しきい値は、音量をそろえた状態で、検証の分割で選び直す ＝ `eval_egmd.py --write-thresholds`）。評価の道具の `--input-level`（`run_eval.py`、`eval_egmd.py`、`sweep_transcription.py`）は、付けなければモデルの json に従う（プラグインと同じ）。`peak:-15` や `p95:-30` の形で上書き、`none` で、json にあってもそろえない。`run_eval.py --thresholds hihat=0.7` で、種類ごとのしきい値も試せる（どちらも評価の道具だけの試しで、プラグインには無い）。v6 のハイハットのしきい値は、0.85 のまま（2026-12-23 に決めた。0.7 に下げると、区分 A の製品の経路の距離が 1.452 → 1.482 で、10 曲のうち 6 曲が悪くなり、聞いても違いが分からない。クラウドでも、StemGMD は良くなり、E-GMD の標本は悪くなる）。本筋の直しは、次のモデルで、音量を揺らす幅を広げること（`docs/phase0/結果/2026-12-19_採譜v6_生音の標本と入力の音量.md` の 3〜6、`2026-12-20_採譜v6_区分Aでの結果と頭の打の正解.md` の 2〜3 と 5〜6、`2026-12-23_採譜v6_聞き比べの結果と決めたこと.md`）。
- **採譜 v7 の学習の条件**（2026-12-23 に決めた。**学習は、まだ** ＝ Takahiro の PC で）: 増強 v7（`train_transcriber.py --augment v7`。コンプ・リミッター・長い残響を足し、最後に、最大値を −30〜+6 dBFS の中の値にそろえる）、対数メルの床 1e10（`--log-scale 1e10`。いったん 1e8 と決めて、2026-12-24 に決め直した）、生音のキットで E-GMD の演奏（MIDI）を鳴らした区間を 3 割（`--sample-kits data/stemgmd_single_hits`。材料は、StemGMD の「1 打ずつの音」＝ CC BY 4.0、0.2 GB。`analysis/fetch_stemgmd_single_hits.py` で取る。学習データにだけ使い、音を製品に入れない。コミットしない）。量は v6 と同じ。**生音のキットのうち bluebird と brooklyn は、学習に使わない**（`--sample-kit-holdout bluebird,brooklyn`。見ていないキットでの試験に使う。変えると、前の数字と比べられなくなる）。v7 の json に、`input_level` は書かない（書くなら、聞き比べの後）。決めた理由: v6 は、圧縮して音量を上げた音で崩れる（StemGMD の標本で 0.911 → 0.734。区分 A のステムは、そういう音）。直しを 1 つずつ入れたクラウドの小さい学習（v6 の約 1/20 の計算。**数字の高さは、本番の目安にならない**。見るのは、条件どうしの差。**同じ条件でも、乱数の種で 0.01 ほど揺れる** ＝ それより小さい差は、読まない）で、この条件のモデルは、入力の最大値が 0〜−30 dBFS の幅で数字が平らで、圧縮しても崩れない（StemGMD の見ていないキットで、v6 0.766、試しのモデル 0.90）。床は、1e6 では足りない（最大値が −12 dBFS より小さい音で、ハイハットを落とす）。1e8 と 1e10 は、種を変えて 2 回ずつ比べた: 1e10 は、E-GMD の中と小さい音で上がり、弱くなる条件（雑音、16 bit の丸め、にじみ、分け直したステム）は、見つからなかった。**1e10 より下げない**（16 bit の丸めの誤差が、入力に出始める）。E-GMD の中では、試しのモデルは、v6 と同じか、0.01 ほど下。**区分 A では、まだ何も測っていない**。区分 A に近い音を、正解つきで作った試し（標本に合成の伴奏を混ぜて、Demucs で分け直す。Demucs の重みは非商用 ＝ 評価にだけ使い、分けた音を学習に使わない。道具は `analysis/make_separated_stems.py`。Demucs は、プロジェクトの venv に入れない ＝ `analysis/README.md` の「Demucs の入れ方」）では、v6 も試しのモデルも 0.07〜0.15 下がり、生音のキットでは試しのモデルが上（+0.03〜+0.06）、E-GMD のキットでは同じか下。**試しのモデルは、分けた音で、ハイハットの余分が v6 の 1.3〜2.5 倍に増える**（当たりも増える。しきい値を上げると、F は v6 と並ぶか上）。本物の v7 を区分 A で見るときは、ハイハットの「余分」の数も v6 と比べ、気になったら、学習し直す前に、しきい値を試す（`run_eval.py --thresholds hihat=0.9`）。**StemGMD の標本のタムとシンバルの数字は、一般の数字として読まない**（タムは 1〜2 打しか無い。シンバルは、ほとんどが 1 つの演奏の、ライドの刻みとハイハットのペダルの重なりで、どのモデルも 1 つのハイハットとして出す。ライドだけなら、v6 も拾う）。種類ごとに見るときは、E-GMD の演奏を、生音のキットで鳴らして採点する（`eval_egmd.py --sample-kit bluebird,brooklyn`。`--squash` を付けると、圧縮して最大値を 0 dBFS に上げた音）。記録は `docs/phase0/結果/2026-12-23_採譜v7の準備_圧縮した音と対数メルの床と生音のキット.md`、手順は `docs/phase0/E-GMD学習の手順.md` の 3 の「v7」。

### 機能の網羅（計画書4章）

- 「網羅」は「既存製品の各機能の**目的**を満たす」と読み替える。32機能を A（仕様の中核、15）／B（v1.0 まで、10）／C（v1.x 以降、6）／D（やらない・別の方法、1）に分け、v1.0 で 25/32 が目標。
- 網羅の度合いは `docs/research/ドラム音源_機能比較.xlsx` に自社の列を足して測る（`scripts/build_feature_matrix.py` に追記）。

### UI の原則（計画書5章）

- 作業の順に4画面（① 解析 ② キット ③ ミックス ④ 展開）。詳細欄は右側の1か所だけ、浮き窓や入れ子のダイアログを作らない。
- 基本表示のつまみは6個まで、「詳しく」で全パラメータ。
- 全画面の上部に「元のステム／再現」の A/B ボタンを常に置く。自動の結果は「提案」として出し、元に戻せる。

### 展開の生成（計画書6章）

- まずルールの組み合わせ（変換レシピ: 密度、楽器の置き換え、要素を抜く、強さ、ハーフ／ダブルタイム、区間の頭と終わりのフィル、揺れ）で作る（Phase 3）。学習モデルは Phase 5。

## フェーズ

| フェーズ | 目安 | 内容 |
|---|---|---|
| Phase 0 技術検証 | 1.5〜2か月 | Python で採譜・切り出し・エフェクトの当てはめを評価用ステム20本で試す。ライセンス確認。JUCE の空のプラグインでビルドと pluginval |
| Phase 1 MVP | 3〜4か月 | ステムを落とすとキットが鳴り、MIDI で DAW に渡せる |
| Phase 2 再現の質 | 3〜4か月 | エフェクトの当てはめ、内蔵ライブラリ検索、モーダル合成、細かい分類、信頼度表示 |
| Phase 3 曲の展開 | 2.5〜3か月 | パターン編集、変換レシピ、区間の並び、フィル（ベータ） |
| Phase 4 v1.0 | 2.5〜3か月 | 機能 B、UI 試験、インストーラー、Windows VST3 発売 |
| Phase 5 拡張 | 継続 | macOS／AU／CLAP、展開の学習モデル、物理パラメータの作り替え、非線形の板 |

### Phase 0 の判定（M0: 続けるかの判断）

- キック・スネア・ハイハットの採譜の F 値が 0.85 以上（目安）。
- 切り出した音で組んだキットを元のステムと聞き比べて、半数以上の曲で「同じキットに聞こえる」。
- エフェクトの当てはめで、多重解像度の STFT 距離が当てはめ前より明確に下がる。

判定が悪いときの変更順は計画書 7章の末尾を見る。

### Phase 0 の最初の2週間（計画書9章）

1. 評価用のドラムのステムを20本集める（自分の曲、権利の明確な素材、分離の道具を変えたもの）。区間（Intro／Verse／Chorus）も手でラベルを付ける。
2. 採譜の公開モデル・データのライセンス一覧を作る（E-GMD、Groove MIDI Dataset、ADTOF、StemGMD／LarsNet、Demucs）。
3. Python で「採譜 → 重ならない打の切り出し → 強さ別の層」を作り、5本で聞き比べる。
4. JUCE の空のプラグイン（サンプルを MIDI で鳴らすだけ）を CMake で作り、Windows でビルドして pluginval を通す。

## 作業ルール

- **著作権（R3）**: 市販曲から切り出した音や、市販曲のステムをリポジトリにコミットしない。評価用ステムはリポジトリの外（例: `data/`、`.gitignore` 済み）に置く。
- **`main` に切り替えない・`main` を取り込まない（手元の `data/` が消える）**: `main` には、直下に、改行 1 つだけのファイル `data` がある（`eccca1f`、2026-10-26。`main` は、最初のコミットと、これだけ）。`data/` は `.gitignore` 済みなので、git は、このファイルのあるコミットへの切り替え（`git switch`／`checkout`）や取り込み（`merge`、そのコミットを含む `pull`）で、手元の `data/` フォルダを、中身ごと、警告なしで消して、ファイルに置き換える（終了コードは 0。2026-12-24 に、並行のセッションの知らせで知り、使い捨てのリポジトリで再現した）。作業用のブランチ（`claude/funny-pascal-pmmnoh`）は、`main` の最初のコミットから分かれていて、このファイルを持たない。`main` から消すまでは: 作業用のブランチのまま進める。PC の手順に、`main` への切り替えや取り込みを書かない。**このブランチを `main` に入れる（PR）前に、`main` からこのファイルを消す**（消さないと、作業の全部と一緒に、ファイルが `main` に残る）。`main` から始め直すとき（PR が入った後の、ブランチの作り直しなど）も同じ。切り替えは、`git switch --no-overwrite-ignore` なら、消える場面で止まる。**取り込み（`merge`）は、この選択肢を付けても、止まらずに消える**（早送りにならない取り込み ＝ このブランチと `main` の形。確かめた git は 2.43）。取り込む必要があるときは、先に `main` からファイルを消す（消すときも、`data/` のあるフォルダで `main` に切り替えない。別の作業フォルダ ＝ `git worktree add --detach <別の場所> origin/main` で消して、`git push origin HEAD:main`。元のフォルダの `data/` には触らない）。`main` から消した後も、手元の古い `main` はファイルを持ったままなので、切り替える前に `git fetch origin main:main` で進める。`main` のファイルを消すのは、Takahiro の許可が要る（作業用のブランチの外への push）。`docs/phase0/手元での評価の手順.md` の 2。
- **OSS**: STK（MIT 形式）、Mutable Instruments のファームウェア（MIT）、ONNX Runtime（MIT）、Demucs（MIT）は組み込める。RipplerX・Kit・nlm などの GPL 系はコードをコピーせず、読んで仕組みを学んで自分で書き直す。
- **学習データ・モデル**: 製品に入れる採譜・パート分けモデルは、CC BY 4.0 のデータ（E-GMD、Groove MIDI Dataset、StemGMD）と自社の合成データから自分で学習する。ADTOF、LarsNet の学習済みモデル、Demucs の重み、madmom の同梱モデルは非商用なので評価・比較にだけ使う（`docs/phase0/ライセンス一覧.md`）。
- **学習したモデルは、このリポジトリにコミットしない**（このリポジトリは公開。`analysis/models/.gitignore`。例外は、合成データで学習した小さい `crnn_synth_v0`）。製品に入れる採譜モデル（v6 から）の置き場は、非公開のリポジトリ `Takahironron/drum-sampler-models`（2026-12-19、Takahiro）。置くのは、学習した PC から `python analysis\put_model.py crnn_egmd_v6`（`.onnx`・`.json`・`.best.pt`・`.log.txt` を写して push する。しきい値を選び直したら、もう一度）。クラウドで使うときは、置き場のリポジトリをセッションにつないで、クローンの中のファイルを `--model` で直接指す（`analysis/models/` に写さない。`git add -f` もしない）。評価用に限るモデル（v1〜v5、`crnn_ft_*`）は、置き場にも置かない。
- **増強に混ぜる音（にじみ）も権利の明確な音だけ**: 製品用のモデル（v6 から）は `analysis/make_bleed_set.py` の合成音を使う。CD 曲のステムを増強や微調整に使ったモデル（v1〜v5、`crnn_ft_*`）は評価用に限る。
- **学習の区間を配る DataLoader は、`train_transcriber.chunk_loader` で作る**（ワーカーを、エポックごとに作り直す。`persistent_workers` を使わない）: 区間の位置と増強は、エポックの番号（`set_epoch`）で決まる。ワーカーを使い回すと、ワーカーの中のデータセットの写しに番号が届かず、どのエポックも、最初のエポックと同じ区間・同じ増強になる（2026-12-23 に見つけた。v1〜v6 と `crnn_ft_*` は、この状態で学習した。直した後のモデルの json には `new_chunks_each_epoch` が残る。`analysis/tests/test_egmd.py` の `test_workers_get_new_chunks_every_epoch` が、Linux の始め方（fork）と Windows の始め方（spawn）で確かめる。`docs/phase0/結果/2026-12-23_採譜v7の準備_圧縮した音と対数メルの床と生音のキット.md` の 5）。
- **特許（R9）**: 録音から材質を推定する米国特許（UNC、US 9,401,684 B2）がある。Phase 2 で推定を入れる前に請求項と権利の状態を確認する。
- **実時間処理**: オーディオスレッドでメモリの確保、ロック、ファイル入出力、推論をしない。
- **ONNX Runtime のテレメトリを切る**: 公式の配布物（C++ 版も pip 版も、1.31.0 で確認）は、利用状況を Microsoft に送る機能が既定で有効。Python では `onnxruntime` を直接 import せず `drumeval.infer.import_onnxruntime` を使う。C++ は `loadOnnxRuntime`（`OnnxRuntimeLoader`）が読み込みの前に環境変数を置き、`Transcriber` が API でも切る（Windows の配布物は方式が違い、API の方が効く。`docs/phase0/ライセンス一覧.md` の 6）。
- **ONNX Runtime にリンクしない**: プラグインは DAW のプロセスの中で動くので、リンクすると Windows の System32 の古い `onnxruntime.dll` や他のプラグインの版を掴む。`loadOnnxRuntime` で、プラグインの本体の隣に置いたライブラリを絶対パスで読み込む（ビルドが写す）。ONNX Runtime のヘッダーを読む .cpp は `drum_transcriber`（`ORT_API_MANUAL_INIT` を定義）に入れる。
- **解析は裏のスレッドで、止められる形で**: プラグインの解析は `AnalysisJob`（`plugin/Source/AnalysisJob.*`）が裏のスレッドで動かす。止めるとき（中止、プラグインを閉じる）は、合図を出して止まるのを待つ（スレッドを強制終了しない）。解析に段を足すときは、進み具合を受け取る関数を呼んで、false が返ったら止める（いまは、3 分の曲で中止が 0.4 秒で効く。中止と、解析の途中で閉じる場面は、CI の `plugin/Tools/PluginJobTest.cpp` が毎回通す）。
- **パラメータの ID・範囲・刻みは、後から変えない**（`plugin/Source/MixParameters.cpp` の表と、全体の音量 `gain`）: 変えると、保存したプロジェクトとオートメーションが合わなくなる。項目を足すときは、新しい ID で足す。パラメータの値（float）は、刻みの桁に丸めてから使う（`StripParameters::read`、`masterGainNow`）: ホストが持つ値は −1.5 が −1.4999992 のように少しずれていて、ずれ方はコンパイラと CPU で変わる（FMA の有無）。テストも、丸めた値で比べる。
- **音を鳴らす処理に手を入れたら、`PluginMixTest` と `PluginPreviewTest` を通す**（Linux では、`processBlock` の中の `malloc` の仲間と `free` の呼び出しを数える。確保も解放も 0 回であること）。エンジン、キットの受け渡し、ミキサー、プレビュー、打点やステムの受け渡し、裏の解析とのやり取りに手を入れたら、メモリ検査を付けたビルド（`cmake -DDRUM_SANITIZE=ON`。AddressSanitizer と UndefinedBehaviorSanitizer。走らせるときは `LSAN_OPTIONS=suppressions=plugin/Tools/lsan_suppressions.txt` も）と、スレッドの検査を付けたビルド（`-DDRUM_SANITIZE=thread`。ThreadSanitizer。走らせるときは `TSAN_OPTIONS=suppressions=plugin/Tools/tsan_suppressions.txt`）でも、`PluginMixTest`・`PluginPreviewTest`・`PluginJobTest` を通す（GCC と Clang。CI の `build.yml` の「Linux (ASan + UBSan)」と「Linux (TSan)」が、GCC で毎回通す。前の 2 つは、画面の操作つき ＝ `--snapshots`）。除外のファイルで除くのは、検査なしでビルドされた外のライブラリの、内側の報告だけ: スレッドの検査では ONNX Runtime（`tsan_suppressions.txt`）、解放し忘れの検査では fontconfig が自分の全体の設定を作るときの確保（`lsan_suppressions.txt`。fontconfig 2.17 から、検査が見失う。2026-12-06 に足した例外）。自分のコードと JUCE の警告を、除外に足して消さない。検査付きのジョブは、JUCE の assert（「JUCE Assertion failure」の行。出ても、プログラムは止まらない）が 1 行でも出たら不合格にする。メモリ検査のジョブは、検査を付けた VST3 の本体を、pluginval（Linux 版）にも通す（解放した後のメモリを読む誤りは、ふつうのビルドでは落ちるかどうかが運で、この形なら必ず止まる。手順は `plugin/README.md` の「検査を付けたビルド」）。
- **キットは、鳴っている音が読み終わるまで生かす**: 差し替えた後も、鳴っている音は前のキットの音を 5 ms のフェードが終わるまで読む。鳴っている音（`SampleVoice`）が自分のキットへの参照を持ち、`SampleEngine` も渡されたキットを全部保管に入れておく（音を鳴らすスレッドが最後の参照を手放さない ＝ そこで解放しない）。使わなくなったキットは、`releaseUnusedKits` が音を鳴らすスレッドの外で解放する（プロセッサーのタイマー）。「前のキットを 1 つだけ持っておく」形に戻さない（2026-12-06 まで、それで pluginval がまれに落ちていた。`docs/phase0/結果/2026-12-06_段階3_ミキサーと個別出力.md` の 7）。
- **打点とステムも、キットと同じ形で渡す**（`plugin/Source/Handoff.h`）: 作った後は変えないものを `shared_ptr` で渡し、渡したものは保管にも入れて、音を鳴らすスレッドの外（プロセッサーのタイマー）で解放する。
- **プレビューの決まり**（`plugin/Source/Preview.*`）: 「元のステム」（A）を聞いている間は、キットの音（ホストの MIDI や試し打ちの分も）を、どの出力にも出さない。A は、ミキサーも全体の音量も通さず、メインの出力にだけ出す。A と B の入れ替え、止める、位置を飛ばす、のどれでも、音を段にしない（10 ms の坂。キットの音量とステムの音量は、別々に持つ）。
- **直した打点は、プロジェクトの状態に保存する。キットのフォルダの `hits.mid` は、解析の結果のまま変えない**（「解析の結果に戻す」の行き先）。どの手直しも、元に戻せる形にする（計画書 5 章の原則 5）。
- **キット・ステムの場所と打点は、パラメータの木（APVTS）に置かない**: ホストは、メッセージスレッド以外からも状態を保存しに来る。鍵で守った写しを持っておいて、保存のときに足す。メッセージスレッド以外から渡された状態は、パラメータだけをその場で読み、キット・打点・ステムの読み込みはメッセージスレッドに回す。保存する項目（`kitPath`、`stemPath`、`hits`）の名前と形は、後から変えない（足すときは、新しい名前で）。
- **画面とエンジンで、同じ答えを出す所は、同じ関数を使う**（「その強さで鳴る音」は `KitModel::sampleForLevel`。画面の側に、選び方を書き写さない）。
- **テストで音を「差 0」で比べるときは、比べる 2 つの音が、エンジンの同じ席（ボイス）に入る形にする**: コンパイラによっては、掛け算と足し算を 1 つの命令（FMA）にまとめるので、席が違うと、最後の桁が変わる（GCC 15 で 3e-08）。席が変わる場面（位置を飛ばした後など）は、小さい許容で比べる。
- **結果が、関数の引数を作る順による書き方をしない**: 1 つの呼び出しの引数の中に、物を変える式（`insert`・`erase`・`std::move`、乱数を引く、ストリームから読む）と、同じ物を使う別の式を並べない。先に変数に取ってから渡す。引数をどちらから作るかは、C++ では決まっていなくて、コンパイラで違う（2026-12-06: `std::distance (hits.begin(), hits.insert (…))` が、Clang でだけ、でたらめな番号を返した。GCC と MSVC ＝ Windows 版と CI では、たまたま正しかった）。CI は GCC と MSVC だけで（macOS のジョブは、プラグインをコンパイルするだけ）、この種類の誤りは、上の決まりの「検査付きのビルドを Clang でも通す」でしか拾えない。省かない。
- **画面の部品を作るときに、OS の資源（マウスの印など）を作らない**: 要るときに作る（`getMouseCursor()` で返す）。Linux の検査付きのビルドで、画面を作っただけで解放し忘れの報告が出る（JUCE が、X のライブラリを終わりに外すため）。
- **CI で pluginval を呼ぶときは、終了コードと「SUCCESS」の行の両方を確かめる**（`.github/workflows/build.yml`）: `pluginval.exe` はウィンドウを持つアプリで、PowerShell は `&` だけで呼ぶと、終わるのを待たず、終了コードも受け取らない（落ちても段が緑になる）。出力をパイプに通して待つ。最初に、無いプラグインを検査させて、失敗を拾えることを確かめる。乱数の種を変えて何回か回す（1 回だけだと、まれに落ちる不具合を見逃す）。
- **CI に足すシェルの段は、root でない利用者でも試す**: クラウドの作業環境は root で動く。CI の計算機は root ではない（`sudo` はある）。root でしか読めないもの（`/proc/sys` の一部など）に触る段は、手元では通って、CI でだけ止まる（2026-12-06、`95718ff`）。`su nobody -s /bin/bash -c 'cd <フォルダ> && bash -e step.sh'` の形で試す。確かめていない「念のため」の段は足さない。
- **JUCE に渡す日本語の文字列は `drum::utf8()` を通す**（`plugin/Source/Text.h`）: `juce::String ("日本語")`、`"日本語" + juce::String`、`juce::TextButton { "日本語" }` は、バイト列を ASCII として読むので文字化けする。確認用のプログラムの出力は、UTF-8 の `std::string` のまま `std::cout` に書く（Windows は `Tools/Console.h` の `useUtf8Console`、引数は `wmain` で受ける）。
- 範囲が膨らんだら、追加の要望は機能 C に入れて次の版で判断する（R6）。

## 資料の場所

| 資料 | 場所 |
|---|---|
| 開発計画（初版、2026-10-22） | `docs/plan/ドラム音源プラグイン開発計画.md` |
| Phase 1 の作業順と進み具合 | `docs/plan/Phase1作業順.md` |
| Phase 0 の作業順と進み具合（終了） | `docs/plan/Phase0作業順.md` |
| M0 判定（Phase 0 の結論） | `docs/phase0/M0判定.md` |
| ライセンス一覧（Phase 0） | `docs/phase0/ライセンス一覧.md` |
| 評価用ステム一覧（Phase 0） | `docs/phase0/評価用ステム一覧.md` |
| 手元（Windows）で評価を走らせる手順（7〜9 は、プラグインを DAW で確かめる手順。9 が M1 の判定） | `docs/phase0/手元での評価の手順.md` |
| E-GMD で採譜モデルを学習する手順 | `docs/phase0/E-GMD学習の手順.md` |
| 学習した採譜モデルの置き場（非公開のリポジトリ）と、そこに置く道具 | `Takahironron/drum-sampler-models`（中の `README.md` に、モデルの一覧と使い方）、`analysis/put_model.py` |
| 評価の結果の記録 | `docs/phase0/結果/`（手元の出力は `data/results/`、コミットしない） |
| 採点スクリプト（F 値、STFT 距離） | `analysis/`（`analysis/README.md`） |
| 採譜だけを、入力の音量としきい値を変えて測る（パート分けをしないので、12 曲で 1 分ほど。標本でも区分 A でも。条件に `squash:0` と書くと、圧縮して最大値を 0 dBFS に上げた音） | `analysis/sweep_transcription.py` |
| 正解つきの標本から、**曲から分けたステムに近い音**の評価用ステムを作る（合成の伴奏を混ぜて、Demucs で分け直す。できたフォルダは、標本と同じ形 ＝ `sweep_transcription.py` と `run_eval.py` が、そのまま読む。Demucs の重みは非商用 ＝ 評価にだけ使い、分けた音を学習に使わない。Demucs は、プロジェクトの venv に入れない。数字の高さは、区分 A の目安にならない ＝ モデルどうしの比べに使う） | `analysis/make_separated_stems.py`（`analysis/README.md` の「曲から分けたステムに近い音の評価用ステム」） |
| E-GMD の音の頭の打が、MIDI の時刻と、ずれを足した時刻の、どちらで鳴っているかを調べる（ずれの一覧 `label_offsets.csv` が要る。全部のデータでの結果と、それで決めた正解の読み方は、2026-12-20 の記録の 4。頭に打がいくつもある演奏では、この道具の判定は当てにならない ＝ 音を 1 つずつ見る） | `analysis/egmd_first_hits.py` |
| クラウドでも使える実データの評価セット（CC BY 4.0。`data/` に取ってくる。コミットしない） | `analysis/fetch_egmd_sample.py`（E-GMD の 14 本。正解 MIDI、タム・シンバル・電子系のキット）、`analysis/fetch_stemgmd_sample.py`（StemGMD の 12 曲。パート別の単独録音 = 分離の本当の正解）。取った後 `python analysis/run_eval.py data/stemgmd_stems --parts nmfd-oracle`。E-GMD の標本は、正解と音の時刻のずれを `label_offset.txt` に書いてある（`run_eval.py` が直して使う） |
| 学習に混ぜる生音のキットの材料（StemGMD の「1 打ずつの音」。CC BY 4.0、0.2 GB。`data/stemgmd_single_hits/` に取ってくる。コミットしない。音を製品に入れない） | `analysis/fetch_stemgmd_single_hits.py`（読んで鳴らすのは `analysis/drumeval/samplekit.py`） |
| E-GMD の演奏（MIDI）を、生音のキットで鳴らして採点する（タムとシンバルの打の多い試験。`--squash` で、圧縮して音量を上げた音でも） | `analysis/eval_egmd.py … --sample-kit bluebird,brooklyn [--squash]` |
| 解析の参照実装（ステム 1 本 → キットと MIDI）と、キットと MIDI の約束 | `analysis/analyze_stem.py`、`analysis/drumeval/analyzer.py`、`analysis/README.md` |
| 解析の回帰テスト（基準と比べる） | `analysis/check_regression.py`、`analysis/regression_baseline.json`（CI: `analysis-regression.yml`） |
| Python と C++ のエンジンとミキサーの一致の検査（鳴らし方と、種類ごとのチャンネルの設定 3 通り） | `analysis/engine_parity.py run`、`plugin/Tools/KitRenderTest.cpp`（CI: `build.yml` の Windows と Linux、`engine-parity.yml`） |
| 種類ごとのチャンネル（EQ → コンプ → 音量 → 定位）の参照実装と、`mix.json` | `analysis/drumeval/mixer.py`（プラグインの側は `plugin/Source/Mixer.*`、`MixParameters.*`、`MixFile.*`） |
| Python と C++ の採譜の一致の検査 | `analysis/transcribe_parity.py`、`plugin/Tools/TranscribeTest.cpp`（CI: `transcribe-parity.yml`、Windows と Linux） |
| Python と C++ の解析（パート分け〜キット）の一致の検査 | `analysis/analyze_parity.py`、`plugin/Tools/AnalyzeTest.cpp`（CI: `analyze-parity.yml`、Windows と Linux） |
| Python と C++ の解析の全体（ステム → 結果のフォルダ）の一致の検査と、3 分のステムの所要時間（1 分以内） | `analysis/pipeline_parity.py`（`run`、`time`）、`plugin/Tools/AnalyzeStem.cpp`（CI: `transcribe-parity.yml`、Windows と Linux） |
| プラグインの裏の解析（キットの差し替え、中止、解析の途中で閉じる）の確認。画面の PNG も書ける | `plugin/Tools/PluginJobTest.cpp`（CI: `transcribe-parity.yml`、Windows と Linux。Linux は、メモリ検査とスレッドの検査を付けたビルドでも（`build.yml`）） |
| プラグインの中の再生（元のステム／再現）、打点の手直し、MIDI の書き出しの確認（B の音は MIDI で送った音と差 0、A はステムのサンプルそのもの、状態の保存と復元、音を鳴らす処理の中でメモリの確保も解放もしないこと）。`--snapshots` で、画面の操作（タブ、打点のレーン、詳細欄、キットのパッド）の確認と PNG | `plugin/Tools/PluginPreviewTest.cpp`（CI: `build.yml`、Windows と Linux。Linux は、メモリ検査とスレッドの検査を付けたビルドでも） |
| プラグインのミキサーと出力の確認（パラメータ、個別出力、鳴っている途中の変更、状態の保存、`mix.json`、キットの差し替えと鳴っている音、音を鳴らす処理の中でメモリの確保も解放もしないこと）。`--snapshots` で、画面の操作の確認と PNG | `plugin/Tools/PluginMixTest.cpp`（CI: `build.yml`、Windows と Linux。Windows は PNG を成果物に残す。Linux は、メモリ検査（`-DDRUM_SANITIZE=ON`）とスレッドの検査（`-DDRUM_SANITIZE=thread`）を付けたビルドでも） |
| JUCE のプラグイン（ステムを裏のスレッドで解析してキットを作り、MIDI で鳴らす。kit.json も読める。解析の C++ 版は `plugin/Source/Analysis/`、通しの関数は `plugin/Source/StemAnalysis.*`、裏のスレッドは `AnalysisJob.*`。鳴った音は、種類ごとのチャンネル（`Mixer.*`）を通って、メインか個別の出力に出る。画面は、作業の順の 3 つのタブ: 「① 解析」（`AnalysisPage.*`、打点のレーン `HitLaneView.*`）、「② キット」（`KitPage.*`）、「③ ミックス」（`MixerPanel.*`）。上の段に、再生と「元のステム／再現」（`Preview.*`）。打点と手直しは `Transcription.*`、元のステムは `StemAudio.*`。採譜モデルはまだ同梱せず、画面で選ぶ） | `plugin/`（`plugin/README.md`） |
| 市販ドラム音源の機能比較（25製品×32機能、出典48件、ジャンル別キット） | `docs/research/ドラム音源_機能比較.xlsx` |
| 物理モデリング系プラグイン46件＋D3 先行事例の比較 | `docs/research/ドラム音源プラグイン比較.xlsx`（生成スクリプトは無い。元データは D1_products.md の表A〜C） |
| 機能比較 Excel の生成スクリプト（データはスクリプト内） | `scripts/build_feature_matrix.py`（`pip install openpyxl` の後 `python scripts/build_feature_matrix.py`） |

- 機能比較 Excel の空欄は「確認した出典に記載なし」で、機能が無いという意味ではない。

## 関連リポジトリ

- `Takahironron/drum-sampler-models`（非公開）: 製品に入れる採譜モデルの置き場（v6 から）。コードと記録は、このリポジトリに置く。
- `Takahironron/music-genre-verification` の `research/drum-physical-modeling/`: ドラム物理モデリング研究。
  - `D1_products.md`: 製品・実装、OSS のライセンス、製品のパラメータ比較
  - `D2_methods.md`: 手法・文献、部位ごとのモデル化、JUCE で実時間に実装する選択肢
  - `D3_novelty.md`: 新規性・空白地帯、仮説1〜3、特許の確認状況
