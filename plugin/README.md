# plugin — JUCE のプラグイン（Phase 1 の最小版）

ドラムのステムを解析してキット（`kit.json` と代表音の WAV）と打点の MIDI（`hits.mid`）を作り、MIDI で鳴らす VST3／Standalone。解析は裏のスレッドで走り、進み具合が出て、途中で止められる（Phase 1 の段階 2。2026-12-06）。鳴った音は、種類（キック、スネア、ハイハット、タム、シンバル）ごとのチャンネル（EQ → コンプ → 音量 → 定位）を通って、メインの出力か、種類ごとの個別の出力に出る（段階 3。同日）。画面は、作業の順の 3 つのタブ（「① 解析」「② キット」「③ ミックス」）で、プラグインの中で「元のステム」と「再現」を同じ位置で聞き比べ、打点を直し、MIDI で DAW に渡せる（段階 4。同日）。Python の解析（`analysis/analyze_stem.py`）が作ったキットも、そのまま読める。Phase 0 では「コード合成の 3 音を鳴らすだけの空のプラグイン」だった。

## 中身

| ファイル | 役目 |
|---|---|
| `Source/KitModel.h/.cpp` | キットのデータ（計画書のモジュール `KitModel`）。`kit.json` を読み、WAV をメモリに載せる。種類（kick／snare／hihat／tom／cymbal）→ GM ノート（36／38／42／45／49。周辺のノートも同じ種類に寄せる）。読み込みはメッセージスレッド。音は、`drum::openAudioFile`（`AudioFileChecks.h`）で開く。数でない値（NaN、無限大）や、桁外れに大きい値（±1000 を超える値）の入った音は、読み込みを断る。壊れた kit.json と、壊れた音声ファイル（項目の形が違う、入れ子が深すぎる、数の桁が多すぎる、ヘッダーの言うチャンネル数や長さが桁外れ、読めないビット数、メモリの確保の失敗）も、落ちずに断る（音 1 つは、10 分・64 チャンネル・768 kHz まで）。kit.json のピークと強さの範囲は、数（絶対値が 1000 以下）でなければ、使わない（下の「壊れたファイル」）。「その強さで鳴る音」を選ぶ関数（`sampleForLevel`）は、エンジンと画面（「② キット」）で共通に使う |
| `Source/SampleEngine.h/.cpp` | 音を鳴らすエンジン（`Engine` の最小版）。32 ボイスの固定プール。**鳴らし方は Python の参照実装（`analysis/drumeval/extract.py` の `render_midi`）と同じ**: 強さ 1〜127 → 目標のピーク dB（`kit.json` の `level_range_db` の範囲で dB に線形）→ ピークが最も近い音を選び、残りの差を音量で合わせる（持ち上げは +12 dB まで）。シンバル以外は、同じ種類の次の打の立ち上がりから 5 ms で前の音を止める（チョーク）。鳴らした音は、種類ごとのモノラルのバッファに分けて出す（`renderParts`。その先は `Mixer`）。キットの差し替えはロックの試行で受け渡し、音を鳴らすスレッドではメモリの確保と解放・ロック待ち・ファイル入出力をしない。**キットの寿命**: 差し替えた後も、鳴っている音は、前のキットの音を 5 ms のフェードが終わるまで読む。そこで、鳴っている音（`SampleVoice`）が自分のキットへの参照を持ち、エンジンも、渡されたキットを全部、保管に入れておく（音を鳴らすスレッドが最後の参照を手放すことが無いので、そこでキットが解放されることも無い）。だれも使わなくなったキットは、`releaseUnusedKits` が、音を鳴らすスレッドの外で解放する。サンプリング周波数は、音を鳴らすスレッドがブロックの頭で取り込み、変わったら、鳴っている音を止める |
| `Source/Mixer.h/.cpp` | 種類ごとのチャンネル（計画書のモジュール `Engine` の「FX チェーン、バス、個別出力」の最小版）。エンジンが種類ごとに分けて出した音（`SampleEngine::renderParts`）を、EQ（ローカット、低域・高域のシェルフ、中域のピーク）→ コンプ → 音量 → 定位 に通し、メインか、その種類の個別の出力に足す。ミュートとソロ。**設定を変えたときの音は、Python の参照実装（`analysis/drumeval/mixer.py`）と同じ式で、同じ結果になる**（`analysis/engine_parity.py` の「ミキサー」。差の最大 5e-7）。鳴っている途中でつまみを動かしたときは、20 ms かけて新しい値に動かす（音が段にならない）。行き先の切り替えは、音量を 0 まで下げてから行う。メモリ確保・ロック・ファイル入出力をしない |
| `Source/MixParameters.h/.cpp` | ミキサーの設定を、プラグインのパラメータ（ホストのオートメーションと、プロジェクトの保存の対象）にする。種類ごとに 20 個（下の「ミックスと個別出力」の表）。**ID、範囲、刻みは、後から変えない**（変えると、保存したプロジェクトとオートメーションが合わなくなる）。パラメータの値（float）は、その項目の刻みの桁に丸めて使う（ホストが持つ値は、−1.5 が −1.4999992 のように少しずれている。丸めないと、既定の設定でも音量がちょうど 1 倍にならない）。数でない値（NaN）のパラメータは、読むときに、既定値として扱う（JUCE は、範囲の外の値を端に寄せるが、NaN は通す。通すと、出力の全部が NaN になる） |
| `Source/MixFile.h/.cpp` | ミキサーの設定を、キットのフォルダの `mix.json` に書く・読む（Python の `mixer.save_mix`／`load_mix` と同じ形。項目の名前は `StripSettings` と同じ）。書いていない項目は既定値。読めないファイル（JSON でない、数の所に文字、入れ子が深すぎる、など）は、理由を返して、設定を変えない（読むのは `JsonFile.h` の `readJsonFile`）。範囲の外の値は、パラメータに書くときに端に寄る |
| `Source/BuiltInSounds.*` | コード合成の仮の音（`kit.json` が無いときの既定のキット） |
| `Source/PluginProcessor.*` | パラメータ（全体の音量 `gain` ＋ ミキサーの 100 個）、出力（メインと、種類ごとの個別の出力 5 つ）、解析の開始と中止（`startAnalysis`、`cancelAnalysis`）、終わったキットの読み込み、プレビュー（`Preview`）、打点（`Transcription`）と手直し（`editHits`）、元のステム（`StemLoader`）、画面からの試し打ち（`audition`）、MIDI の書き出し（`exportMidi`、`exportMidiForDrag`）。状態の保存: 全部のパラメータ、キットの場所、元のステムの場所、直した打点。**キット・ステムの場所と打点は、パラメータの木には置かず、鍵で守った写しから、保存のときに足す**（ホストは、メッセージスレッド以外からも保存に来る）。メッセージスレッド以外から渡された状態は、パラメータだけをその場で読み、キット・打点・ステムはメッセージスレッドで読む。プロジェクトが覚えていたキットが見つからないときは、仮の音で鳴らし、覚えていた場所は残す（保存し直しても失わない）。使わなくなったキット・打点・ステムは、0.5 秒ごとのタイマー（メッセージスレッド）で解放する。仮の音のキットを作り直すのは、サンプリング周波数が変わったときだけ |
| `Source/Preview.h/.cpp` | プラグインの中の再生（プレビュー。計画書 5 章の A/B）。**A ＝ 元のステム**（読み込んだステムの音をそのまま。ミキサーも全体の音量も通さない。メインの出力にだけ）、**B ＝ 再現**（打点でキットを鳴らす。DAW が同じ MIDI を送ったときと同じ音）。ホストの再生とは別に動く。再生している間は、どちらを聞いていても打点でキットを鳴らし続けて、出す方だけを 10 ms で入れ替える。**A を聞いている間は、キットの音（ホストの MIDI や試し打ちの分も）は、どの出力にも出ない。** ステムは、キットの立ち上がりまでの長さ（遅れ）だけ遅らせて出すので、A と B の立ち上がりは重なる。音を鳴らすスレッドの側では、メモリの確保・解放・ロック待ちをしない |
| `Source/Transcription.h/.cpp` | 打点の一覧と、その手直し（足す、消す、時刻と種類を動かす、強さ。元に戻す・やり直す 200 回、解析の結果に戻す）。打点は、キットのフォルダの `hits.mid` から読む（ほかの道具が書いた MIDI も、テンポで秒に直して読む）。**画面で直した結果は、プロジェクトの状態に保存し、キットのフォルダの `hits.mid` は解析の結果のまま残す**（「解析の結果に戻す」の行き先）。メッセージスレッドで使う。`hits.mid` を読む所（`readHitsMidi`）は、2 MB を超えるファイルと、テンポと拍子の変わり目が多すぎるファイル（イベントの数 × 変わり目の数が 1 億を超える）を、読まない（JUCE の MIDI の読み手は、テンポの換算と、音の始まりと終わりの対を作る所で、数の 2 乗の時間が掛かる ＝ 560 KB のファイルで 23 秒、固まる。対は、作らせない。下の「壊れたファイル」） |
| `Source/StemAudio.h/.cpp` | 元のステムの音をメモリに載せる（`StemLoader` が裏のスレッドで読む。2 チャンネルまで、10 分まで。画面の波形のための表も作る）。音は、`drum::openAudioFile`（`AudioFileChecks.h`）で開く。数でない値（NaN、無限大）や、桁外れに大きい値（±1000 を超える値）の入ったファイルは、読み込みを断る（「元のステム」は、サンプルをそのまま出すので）。ヘッダーの言う形が桁外れのファイル、読めないビット数のファイルと、メモリの確保に失敗したときも、断る。壊すときは、止める合図を出して、止まるのを待つ |
| `Source/AudioFileChecks.h` | 音声ファイルを読む所の守り。**音声ファイルは、`drum::openAudioFile` で開く**（JUCE の `AudioFormatManager` と、形式ごとの `createReaderFor` を、直接呼ばない）: WAV・AIFF・FLAC・OGG の 4 つの読み手だけを使う（OS の読み手 ＝ Windows Media、CoreAudio には、渡さない）。WAV・AIFF は、読み手を作る前に、塊の並びを、JUCE の読み手と同じ進み方で、自分でたどって（`scanAudioFile`）、ビット数（8・16・24・32 の整数か、32 bit の浮動小数点だけ。JUCE の読み手は、12 bit や 20 bit も受け付けて、サンプルを 1 つも写さない ＝ 確保しただけのメモリが、音になる）、途中で切れた fmt・COMM、塊の数（1 万個まで）、bext・smpl・inst・cue・INST の長さ（16 MB まで）を確かめ、付属の塊（iXML・axml・LIST・MARK・COMT など）は、名前を、害のない別の名前に見せて、読み手に、中を読ませない（`MetadataHidingStream`。JUCE の読み手は、深い入れ子の iXML で落ち、長さ 0 の MARK の塊を 100 個（800 バイト）足した AIFF に、10 秒ほど掛かる）。OGG は、途中でチャンネル数かサンプリング周波数が変わる、つなぎ合わせたファイルを断る（`oggChainProblem`。JUCE の読み手は、確保の外を読んで、落ちる）。読み手を作った後に、WAV・AIFF の長さを、ファイルにある分に詰める（`limitLengthToFile`。2026-12-26。JUCE の読み手は、長さを、ファイルの大きさと突き合わせない。長さを書かずに流しながら書いた WAV ＝ 長さの欄が 0xFFFFFFFF、や、途中で切れたファイルを、Python の参照実装（libsndfile）と同じ長さに読む。詰めるだけで、伸ばさない）。その後に、ヘッダーの言う形（チャンネル数 64 まで、サンプリング周波数 768 kHz まで、長さが負でない・上限の秒数まで）を、確保の前に確かめる（`audioShapeProblem`。壊れたヘッダーは、桁外れの値を言う。JUCE の読み手は、それを、そのまま返す）。読んだ値は、数でない値（NaN、無限大）と、桁外れに大きい値（絶対値が 1000 を超える値）を数えて（`BadSamples`。bit の並びで見るので、コンパイラの浮動小数点の最適化の設定によらない）、1 つでもあれば断る。断るときの文も、ここ（読めない形式の文には、読める形式を書いてある）。理由と、確かめたことは、頭の注釈の 1〜7。音声ファイルを読む 3 か所（解析の `readMono`、プレビューの `readStemAudio`、キットの `KitModel::loadFromJson`）が使う。**JUCE の版を上げるときは、WAV と AIFF の読み手の、塊のたどり方が変わっていないかを見比べる**（`scanAudioFile` は、それを写してある。いまは 8.0.15） |
| `Source/JsonFile.h` | JSON のファイルを読む所の、共通の守り（`readJsonFile`）: 読む前に、大きさ（8 MB まで）と、入れ子の深さ（64 段まで）と、項目（名前と値の組）の数（5 万個まで）と、数の桁（整数の部分が、64 bit の整数に収まること。指数は、9 桁まで）を確かめる。JUCE の JSON の読み手は、入れ子を、関数の呼び出しの入れ子で読むので、`[` が 10 万個並んだファイルで、スタックがあふれて落ちる。名前の違う項目が多いと、読む時間が、数の 2 乗で伸びる（40 万個・6 MB で 85 秒）。読んだ値 1 つごとに 16 バイト以上を使うので、中身が `[0,0,…]` のファイルは、大きさの 15〜25 倍のメモリを使う（8 MB で 140〜210 MB）。数は、頭の数字の並びと、指数の数字の並びを、あふれを確かめずに足し込むので、桁の多すぎる数は、でたらめな値になる（保存した状態のパラメータの値も、同じ確かめを通す ＝ `jsonShape (…).hugeNumber`）。kit.json、mix.json、source.json、採譜モデルの json を読む所が使う（**JSON を読む所を足すときは、`juce::JSON::parse` を直接呼ばずに、これを使う**） |
| `Source/StateXml.h` | 保存した状態（ホストが渡すバイト列）を読む所の守り（`readStateXml`。`setStateInformation` が、JUCE の `getXmlFromBinary` の代わりに呼ぶ）: JUCE の XML の読み手は、深い入れ子でスタックがあふれ（1 MB のスタックで 4,000 段）、要素の中の処理命令で読み終わらず、名前や属性の多い状態で、読む・保存する時間が、数の 2 乗で伸びる。プラグインが書く状態は、形が決まっている（ASCII だけ、コメント・CDATA・DTD・処理命令が無い、子を持つ要素は根だけ）ので、読む前に、バイト列が、その形から大きく外れていないかを、字を数えて確かめる（「/」の後でない「>」が 64 個まで、「<」と「=」が、合わせて 2 万個まで。読んだ後で、1 つの要素の属性が 4,096 個まで）。外れていれば、読まない（状態は、変えない）。読んだ後、要素の中の字は、外す（プラグインが書く状態には無い。JUCE は、検査用のビルドで、そこで assert に掛かる）。**状態に、子を持つ要素や、数の増える要素・属性を足すときは、この上限を見直す**（数の増えるものは、打点のように、属性 1 つの値に詰める） |
| `Source/Handoff.h` | 音を鳴らすスレッドへ、作った後は変えないデータ（打点の一覧、元のステム）を渡す。待たないロックで渡し、渡したものは保管にも入れておく（音を鳴らすスレッドの中で解放されない）。だれも使わなくなったものは、`releaseUnused` が、音を鳴らすスレッドの外で解放する。キットの受け渡し（`SampleEngine`）と同じ形 |
| `Source/PluginEditor.h/.cpp` | 画面の枠（960 × 700）。上の段: タブ（「① 解析」「② キット」「③ ミックス」）、再生、位置、「元のステム」「再現」（A/B）、全体の音量。その下に、知らせの行（解析の進み具合と「中止」、知らせの文）。タブの中身は下の 3 つ。画面が覚えること（開いているタブ、レーンの拡大、選んでいる種類）は、プロセッサーの `uiMemory` に置く（画面を閉じて開き直しても同じ。プロジェクトには保存しない） |
| `Source/AnalysisPage.h/.cpp` | 「① 解析」の画面。上に「ステムを解析…」「kit.json を読む」「仮の音に戻す」「キットのフォルダを開く」、採譜モデルを選ぶ。左に打点のレーン（`HitLaneView`）、右に詳細欄（選んだ打の種類・時刻・強さ・「この打を消す」、手直しの履歴、MIDI で DAW に渡す）。ステム・`kit.json`・`.onnx` は画面に落としてもよい。詳細欄は右の 1 か所だけで、浮き窓は作らない（計画書 5 章） |
| `Source/HitLaneView.h/.cpp` | 打点のレーン。目盛り、元のステムの波形、種類ごとの 5 段（打は縦の棒で、高さが強さ）、再生の位置の線、横のスクロール。押すと選んで鳴らす、なぞると時刻と種類が動く、空いた所をダブルクリックで足す、Delete で消す、Ctrl ＋ ホイールで拡大、目盛りを押すと再生の位置が動く |
| `Source/KitPage.h/.cpp` | 「② キット」の画面。種類ごとのパッド（押すと鳴る。上の方を押すほど強い）、鳴った音の波形、右の詳細欄に、その種類の強さ別の音の一覧（行を押すと、その音が鳴る強さで鳴る）。見ることと鳴らすことだけ（候補の切り替えと、信頼度の色は Phase 2） |
| `Source/UiCommon.h` | 画面で共通に使う名前と色（種類の名前、種類ごとの色、時刻の書き方、音の形の小さい絵） |
| `Source/MixerPanel.h/.cpp` | 「③ ミックス」の画面（ミキサーの最小版）。左に、種類ごとの列（音量、定位、M、S、EQ・コンプの入切、個別出力）、右に、選んだ種類の詳細欄（EQ とコンプのつまみ。基本の表示は 6 個、「詳しく」で 13 個）。詳細欄は右の 1 か所だけで、浮き窓は作らない（計画書 5 章）。「キットに保存」「キットから読む」（`mix.json`）。いまのキットに音が無い種類は、薄く出す |
| `Source/StemAnalysis.h/.cpp` | ステム 1 本 → 結果のフォルダ（`kit.json` と WAV、`hits.mid`、`analysis.json`）を 1 回の呼び出しで通す関数 `analyzeStem`: 音声ファイルを読む（JUCE）→ 採譜 → 解析 → 書き出し。**Python の `analyze_stem.py`（`analyze` → `save_analysis`）と同じフォルダを作る**（`analysis/pipeline_parity.py`）。WAV と FLAC は、整数のまま読んで 2^(bit 数 − 1) で割るので、Python（libsndfile）と同じ値になる（JUCE の単精度での読み方は、32 bit の整数で下の桁が落ちる）。10 分より長いファイルは断る（パート分けのメモリが、長さとサンプリング周波数に、ほぼ比例する。v6 で、44.1 kHz の 3 分で 0.7 GB、10 分で 2.1 GB、96 kHz の 10 分で 4.5 GB ＝ 2026-12-25、クラウド。`docs/phase0/結果/2026-12-25_変わった入力での解析.md` の 5）。数でない値（NaN、無限大）や、桁外れに大きい値（±1000 を超える値）の入った浮動小数点のファイルも、読む所で断る（`AudioFileChecks.h`。そのまま解析すると、エラー無しで、全部の音が無音のキットや、ピークが +100 dB を超えるキットになる。Python の `load_mono` も、同じ所で、同じ数を数えて断る ＝ `pipeline_parity.py` が確かめる）。ヘッダーの言う形が桁外れのファイルと、読めないビット数のファイルも、確保の前に断る（音は、`drum::openAudioFile` で開く）。採譜モデルの json は、`features` の数字が桁外れ（`sr` が 768,000 より上、`n_fft` が 65,536 より上、`hop` が 2^20 より上、`n_mels` が 1,024 より上、1 秒のコマ ＝ `sr` ÷ `hop` が 1,000 より上）なら断る（通すと、メモリが尽きるまで確保しに行くか、採譜の段が、何分も掛かる）。採譜の段は、間引きと対数メルの途中でも、進み具合の関数を呼ぶ（false が返ったら、そこで止まる）。例外は投げず、失敗の理由を文で返す |
| `Source/AnalysisJob.h/.cpp` | `analyzeStem` を裏のスレッドで動かす（プロセッサーが 1 つ持つ）。進み具合は atomic で渡し、画面はタイマーで読む。終わりは、メッセージスレッドで知らせる。中止のときと、プラグインを閉じるときは、止める合図を出して止まるのを待つ（スレッドを強制終了しない）。パート分けの間は 1 回の更新ごと（3 分の曲で 0.4 秒ほど）に合図を見る。採譜の間（ふつうのモデルで 1〜2 秒）は、間引きと対数メルの途中で見る（推論 ＝ ONNX Runtime の 1 回の呼び出し、の間は、見ない） |
| `Source/Text.h` | `drum::utf8()`。**日本語の文字列を JUCE に渡すときは、これを通す**（`juce::String ("日本語")` や `"日本語" + juce::String` は、バイト列を ASCII として読むので文字化けする。MSVC には `/utf-8` を付けてある）。`drum::utf8Lossy()` は、ほかのライブラリから来た文（例外の文など。ファイルの中のバイト列が、そのまま入っていることがある）用: 正しくない UTF-8 のバイトを「?」に置き換える |
| `Source/Analysis/Features.h/.cpp` | 解析の入口（計画書のモジュール `Analyzer` の最初の部分）。間引き、入力の音量をそろえる倍率（`inputGain`。使うのは、モデルの `.json` に `input_level` があるときだけ）、対数メル（`log(1 + logScale × パワー)`。`logScale` は json の `features.log_scale`、無ければ 1000）、確率から打点を拾う処理。**Python の参照実装（`analysis/drumeval/features.py`、`infer.py`）と同じ結果を出す**（`scipy.signal.resample_poly` と `stft` の決まりをそのまま移した）。間引きと対数メルは、途中で止められる（続けるかを答える関数 `KeepGoing` を渡すと、間引きは出力の 4,096 サンプルごと、対数メルはコマごとに呼ぶ。false が返ったら、そこで止めて、空の結果を返す。渡さなければ、止めない ＝ 結果は同じ）。JUCE に依らない |
| `Source/Analysis/Transcriber.h/.cpp` | 採譜（ステム → 打点）。ONNX のモデルを ONNX Runtime（MIT）で動かす。モデルの設定（`ModelInfo`）に入力の音量の目標があれば（`.json` の `input_level`。下の「採譜モデルの `.json`」）、間引いた後の音の最大値をその値にそろえてから、対数メルを作る（Python の `transcribe_onnx` と同じ。無ければ、音量に手を付けない）。裏のスレッドで呼ぶ（音を鳴らすスレッドでは呼ばない）。先に `loadOnnxRuntime` を呼んでおく。ONNX Runtime の利用状況の送信（テレメトリ）は、API でも切る。モデルの出力は、形（`[1, コマ, 種類]`）と型（単精度の浮動小数点）を確かめてから読む（型の違う出力を、単精度として読むと、確保の外を読む）。`transcribe` に `KeepGoing` を渡すと、間引きと対数メルの途中で止められる（`Transcription::cancelled`。推論の間は、止められない） |
| `Source/Analysis/OnnxRuntimeLoader.h/.cpp` | ONNX Runtime の共有ライブラリを、**リンクせずに、実行時に絶対パスで読み込む**（`loadOnnxRuntime`。既定は、実行ファイルやプラグインの本体の隣。ビルドがそこに写す）。プラグインは DAW のプロセスの中で動くので、リンクしておくと、Windows に元から入っている古い `onnxruntime.dll`（System32）や、他のプラグインが読み込んだ別の版を掴む。絶対パスなら、別の版が既に読み込まれていても、隣のファイルを使う（CI の transcribe-parity で、別の ONNX Runtime を先に読み込んだ状態でも同じ結果になることを確かめている）。ライブラリが無くても、プラグインそのものは読み込める。読み込む前に、利用状況の送信を切る環境変数を置く。JUCE に依らない |
| `Source/Analysis/Nmfd.h/.cpp`（と `Fft.*`、`NumpyRandom.*`、`Parallel.h`、`Types.*`） | パート分け（計画書の解析 ③。打点で縛った NMFD）。**Python の参照実装（`analysis/drumeval/nmfd.py` の `separate`）と同じ結果を出す**（倍精度。`scipy.signal.stft`／`istft` の決まりと、`numpy.random.default_rng` の乱数の列をそのまま移した。差は丸めの分だけ）。重い行列の積はスレッドに分けるが、足す順を固定してあるので、スレッドの数に依らず同じ結果になる。進み具合を受け取る関数が false を返すと途中で止まる。JUCE にも ONNX Runtime にも依らない（`Source/Analysis/CMakeLists.txt` だけでビルドできる） |
| `Source/Analysis/Extract.h/.cpp` | 打点の合わせ直し（種類ごとの立ち上がりの形に、相互相関でそろえる。音の頭と終わりの間際の打は、音の外を無音として比べる）、音の無い打の除外、一打の切り出し（音の終わりで切れた打は切り出さない）、キットの音の候補の絞り込み（位置を合わせられなかった打を外す ＝ `alignedSegments`）、キット作り（音量の順の区分から普通の音を 1 つずつ。切れた音しか無い区分では、最も長い音 ＝ 次の打で止める種類だけ。2026-12-24）、強さ ↔ 音量。**Python の参照実装（`analysis/drumeval/extract.py` のうち、製品の経路が使う部分）と同じ結果を出す**（`numpy` の足し方・中央値・百分位・`fft.rfft` の決まりをそのまま移した）。JUCE に依らない |
| `Source/Analysis/Analyzer.h/.cpp` | 解析の全体（計画書のモジュール `Analyzer`）。ステムと打点 → パート分け → 打点の合わせ直し → 切り出し → キット → 強さ。**Python の `drumeval.analyzer.analyze` と同じ結果を出す**。進み具合を受け取る関数が false を返すと途中で止まる。裏のスレッドで呼ぶ。JUCE に依らない |
| `Source/Analysis/KitFile.h/.cpp` | キットをフォルダに書く（`kit.json` と 24 bit の WAV）。Python の `save_kit` と同じ形式・同じ丸め方（libsndfile と同じ）なので、`KitModel` と Python がそのまま読める。JUCE に依らない |
| `Source/Analysis/MidiFile.h/.cpp`、`AnalysisFile.h/.cpp`（と `JsonText.h`） | 打点の MIDI（`hits.mid`。120 BPM。Python の `write_midi` と同じバイト列）と `analysis.json` を書く。`saveAnalysis` が、結果のフォルダの全体を書く（Python の `save_analysis` と同じ）。JUCE に依らない |
| `Tools/AnalyzeStem.cpp` | DAW 無しで、プラグインの「ステムを解析」と同じ処理（`analyzeStem`）を通す確認用のコンソールプログラム（ステム → 結果のフォルダ。各段の所要時間も出す）。**Python の `analyze_stem.py` と同じ手順の結果と突き合わせる**（`analysis/pipeline_parity.py`。16／24／32 bit の整数と 32 bit 浮動小数点の WAV、FLAC、ステレオ、日本語の入ったパス、E-GMD の実録音で、キットに選ぶ音は同じ、書き出した 24 bit の WAV は全サンプルが同じ値、`hits.mid` は同じバイト列、`analysis.json` も同じ。Windows（MSVC）と Linux の CI） |
| `Tools/PluginJobTest.cpp` | プラグインのプロセッサーを画面なしで動かす確認用のコンソールプログラム（DAW の代わり）。音を鳴らす処理（`processBlock`）を別のスレッドで回したまま解析 → キットの差し替え（打点と元のステムも、キットと一緒に切り替わる。`source.json` を書く）、途中で中止、解析の途中でプロセッサーを壊す（プラグインを閉じる場面）、失敗の知らせ（採譜モデルが無い、音声ファイルでない、結果のフォルダを作れない）、採譜の段の途中での中止（進み具合の関数が、採譜の段の 50 回目の知らせで false を返すと、そこで止まる ＝ 間引きと対数メルの間も、中止を見ている）、2 つのプラグインが、同時に解析する（DAW で、2 つのトラックのプラグインで、続けて「解析」を押した場面。プロセッサーを 2 つ作って、同じステムを、別々のフォルダに、同時に解析する。結果は、2 つとも、1 つずつ解析したときと、バイト単位で同じ。ONNX Runtime と、その読み込みの状態は、プロセスに 1 つ。2026-12-26）、2 つのプラグインが解析している間に、片方を中止する・片方のプロセッサーを壊す（DAW で、片方のプラグインをトラックから外した場面。残った方は、最後まで進んで、結果は、1 つずつ解析したときと、バイト単位で同じ。止めた方の結果のフォルダは、できない）、解析の途中で、ホストが、保存した状態を渡してくる（DAW で、解析の途中に、プリセットを切り替えた・「元に戻す」を押した場面。メッセージスレッドからと、別のスレッドからの 2 通り。状態のキット・打点・元のステムが載り、解析は、そのまま続いて、終わると、できたキットに切り替わる ＝ 後から起きた方が残る。解析の結果は、1 つずつ解析したときと、バイト単位で同じ。2026-12-26）、解析が終わった直後（終わりの知らせが、まだ配られていない間）に、別のスレッドから、キットを読み込まない状態（キットが見つからない／仮の音で保存した状態）が渡される（鳴っているキットと、保存される状態のキットの場所が、食い違わない。2026-12-26 に、ここで、食い違いを見つけて直した）。`--snapshots <フォルダ>` を付けると、画面の各場面を PNG に書く（Linux は `xvfb-run -a` を前に付ける）。`--check-settings` を付けると、採譜モデルの場所を設定ファイルに覚える所と、画面の「ステムを解析」と同じ呼び方での解析（採譜モデルは、覚えた場所から。結果のフォルダは、利用者の Documents の下の `DrumSamplerPlugin/Kits` に、決まりの名前で作る。結果は、フォルダを引数で渡したときと、バイト単位で同じ。2026-12-26）も確かめる（その機械の設定ファイルを書き換えて、終わったら元に戻す。Documents の下に、結果のフォルダを 1 つ作って、終わったら、そのフォルダだけを消す）。Windows と Linux の CI（`transcribe-parity.yml`。Linux は、メモリ検査とスレッドの検査を付けたビルドでも。`build.yml`） |
| `Tools/TranscribeTest.cpp` | DAW 無しで採譜を通す確認用のコンソールプログラム（WAV → 対数メル → 推論 → 打点）。途中の値も書き出し、**Python の `transcribe_onnx` と突き合わせる**（`analysis/transcribe_parity.py`。6 通りのサンプリング周波数で、対数メルと確率の差 0、打点も同じ。Windows（MSVC）と Linux の CI で確認、2026-11-17。2026-12-20 から、入力の音量をそろえる経路も: `.json` に `input_level` を足したモデルの写しで、大きい音・小さい音・そのままの 3 本を採譜して、掛けた倍率も比べる。`input_level` が知らない書き方のときに、Python も C++ も止まることも確かめる）。`--preload-library <ファイル>` で、別の ONNX Runtime を先に読み込んだ場面を作れる |
| `Tools/AnalyzeTest.cpp`（と `WavFile.h`） | DAW 無しで解析（パート分け → 打点の合わせ直し → 切り出し → キット → 強さ）を通す確認用のコンソールプログラム（WAV と打点の CSV → キットのフォルダ、合わせ直した打点、パート別の波形）。JUCE を使わない。**Python の `analyze` と突き合わせる**（`analysis/analyze_parity.py`。合成音 5 本（4 本目は、音の頭と終わりの間際に打を並べたもの。2026-12-19。5 本目は、キックが、余韻の消える前に次の打が来る間隔で並ぶもの ＝ キットの音の選び方の「切れた音しか無い区分では、最も長い音」を通す。2026-12-24）と、実録音（E-GMD の 14 本、StemGMD の 12 曲）で、打の数・種類・強さは同じ、時刻の差は 1e-14 秒以下、キットは同じ音を選び、波形の差は 1e-14 以下、書き出した 24 bit の WAV は全サンプルが同じ値。Windows（MSVC）と Linux の CI） |
| `Tools/PluginMixTest.cpp` | プラグインのプロセッサーを DAW 無しで動かして、ミキサーと出力まわりを確かめる確認用のコンソールプログラム（DAW の代わり）。パラメータ（数、ID、範囲、既定値）、出力の組み合わせ（メインはモノラルかステレオ、個別の出力は無効・モノラル・ステレオ）、個別出力（入にした種類だけがその出力に出て、メインから抜ける。出力が無効ならメインに出る）、音量・定位・ミュート・ソロ・全体の音量、EQ とコンプ（`Mixer` を直に通した音と同じ）、鳴っている途中の変更で音が段にならないこと、状態の保存と復元、`mix.json`、準備したより大きいブロック、SysEx、48 kHz、**キットの差し替えと、鳴っている音**（pluginval の「Automation」と同じ手順 ＝ 準備し直して 1 ブロックだけ処理、を 60 通り。続けて差し替えても、鳴っている音のキットは音が消えるまで残り、消えた後に解放される）、**音を鳴らす処理の中でメモリの確保も解放もしないこと**（glibc の Linux だけ。`malloc` の仲間と `free` の呼び出しを数える）、処理の重さ。13 節、72 項目。メモリ検査やスレッドの検査を付けたビルド（`-DDRUM_SANITIZE=ON`、`-DDRUM_SANITIZE=thread`。下の「検査を付けたビルド」）でも通す。`--snapshots <フォルダ>` を付けると、画面も作って（「③ ミックス」のタブを開いて）、ミキサーの操作（「キットに保存」「キットから読む」、`kit.json` を落とす）を確かめ、各場面を PNG に書く（6 項目増える。Linux は `xvfb-run -a` を前に付ける）。Windows と Linux の CI（どちらも画面つき。Windows は PNG を成果物 `DrumSamplerPlugin-windows-screens` に残す。Linux は、メモリ検査とスレッドの検査を付けたビルドでも） |
| `Tools/PluginPreviewTest.cpp` | プレビュー、打点の手直し、MIDI の書き出しを、DAW 無しで確かめる確認用のコンソールプログラム。打点の MIDI ファイルと状態の文字列、手直しと履歴、**B の音が、同じ打点を MIDI で送った音と同じ**（差 0。ブロックの大きさ 64〜4096、48 kHz、ホストの MIDI と重なったとき）、**A の音が、ステムのサンプルそのもの**（差 0）、A/B の入れ替え（10 ms の坂）、位置を飛ばす・終わり・止める（A のときに、裏のキットの音が漏れない）、再生の途中の手直し、状態の保存と復元（段階 3 までの形、別のスレッドから渡された状態）、キットとステムの出し入れ、MIDI の書き出し（120 で書くと `hits.mid` と同じバイト列。ホストのテンポでの位置）、試し打ち、音を鳴らす処理を別のスレッドで回したまま操作を重ねる、**音を鳴らす処理の中でメモリの確保も解放もしないこと**、数でない値の入ったステムとキットの音を断ること、**壊れたファイルを、落ちずに断ること**（16 節: 配列だけの kit.json、深い入れ子、項目の多い JSON、数の桁が多すぎる JSON、ヘッダーの数字が桁外れの WAV、付属の塊の長さが桁外れの WAV と AIFF、ビット数が 12・20 などの WAV と AIFF、途中で切れた fmt・COMM、±1000 を超える値の入った音、中身の壊れた付属の塊（読み手に、読ませない）、塊が 1 万個を超えるファイル、ヘッダーの言う長さがファイルより長い WAV と AIFF（ファイルにある分だけ読む。流しながら書いた WAV、長さの欄が 2 倍、コマの途中で切れた、1 TB と書いた RF64、コマ数の大きすぎる AIFF、音の頭で切れた WAV）、途中で形の変わる、つなぎ合わせた OGG、名前の終わりが 4 つの形式でないファイル、壊れた mix.json・source.json・採譜モデルの json（上限のすぐ外と、上限いっぱい）、大きすぎる・テンポの変わり目の多すぎる `hits.mid`、壊れたキットを指す状態、パラメータの値が数でない・桁の多すぎる状態、形の外れた状態（深い入れ子、処理命令、DTD、要素や属性の多すぎるもの）、打点 10 万個の状態、間引きと対数メルを途中で止めること。下の「壊れたファイル」）。16 節、248 項目（16 節が 127）。`--snapshots <フォルダ>` を付けると、画面も作って、マウスとキーの操作（タブ、打を押す・なぞる・足す・消す、詳細欄、履歴、拡大、再生、A/B、「MIDI を保存…」、パッド。打をなぞっている途中・選んだ直後に、打点が外から入れ替わる場面 ＝ 状態の読み込み、キットの読み込み、で、古い番号のまま、別の打を動かさない・消さないこと、その後の変更も元に戻せること。2026-12-26）を通し、各場面を PNG に書く（39 項目増えて 287。Linux は `xvfb-run -a` を前に付ける）。Windows と Linux の CI（どちらも画面つき。Linux は、メモリ検査とスレッドの検査を付けたビルドでも） |
| `Tools/AllocationWatch.h` | `processBlock` の中の `malloc` の仲間と `free` の呼び出しを数える（glibc の Linux で、検査を付けていないビルドだけ）。`PluginMixTest` と `PluginPreviewTest` が使う |
| `Tools/tsan_suppressions.txt` | スレッドの検査（`-DDRUM_SANITIZE=thread`）で除く警告。ONNX Runtime の内側だけ（検査なしでビルドされた配布物なので、その中の同期が検査から見えない）。自分のコードと JUCE からの警告は除かない |
| `Tools/lsan_suppressions.txt` | メモリ検査（`-DDRUM_SANITIZE=ON`）の終わりの、解放し忘れの検査で除く報告。fontconfig（字を探す OS のライブラリ）が、自分の全体の設定を作るときの確保だけ（fontconfig 2.17 から、検査が見失う。解放し忘れではない。`docs/phase0/結果/2026-12-06_段階4_画面とプレビュー.md` の 8）。自分のコードと JUCE からの報告は除かない |
| `Tools/KitRenderTest.cpp` | DAW 無しでエンジンとミキサーを通す確認用のコンソールプログラム（`kit.json` → 8 ビートの MIDI → WAV）。`--events 打点.csv`（1 行に「サンプル位置,ノート番号,強さ」）で任意の打点を鳴らし、音量をそろえずに 32 bit float で書く。`--mix mix.json` で、ミキサーの設定を読んで、ステレオで書く。CI では Python の `make_demo_kit.py` が作ったキットで毎回通し、**同じ打点を Python の `render_midi`（鳴らし方）と `render_mix`（ミキサーの設定 3 通り）で鳴らした音と 1 サンプル単位で比べる**（`analysis/engine_parity.py run`。差の最大 5e-7。Windows と Linux） |

## ビルド（Windows、Visual Studio 2022）

```
cmake -S plugin -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --target DrumSamplerPlugin_VST3 DrumSamplerPlugin_Standalone KitRenderTest AnalyzeStem PluginMixTest PluginPreviewTest
```

出力: `build/DrumSamplerPlugin_artefacts/Release/VST3/DrumSamplerPlugin.vst3`、`.../Standalone/DrumSamplerPlugin.exe`、`build/KitRenderTest_artefacts/Release/KitRenderTest.exe`、`build/AnalyzeStem_artefacts/Release/AnalyzeStem.exe`、`build/PluginMixTest_artefacts/Release/PluginMixTest.exe`、`build/PluginPreviewTest_artefacts/Release/PluginPreviewTest.exe`

- **VST3 はフォルダ**（`DrumSamplerPlugin.vst3`）で、ONNX Runtime の DLL もその中に入る（`Contents\x86_64-win\onnxruntime.dll`。プラグインの本体の隣。ビルドが写す）。DAW に入れるときは、**フォルダごと** `C:\Program Files\Common Files\VST3\` に写す。Standalone も、exe の隣の `onnxruntime.dll` と一緒に使う。DLL が無くても、プラグインは読み込めて MIDI で鳴る。解析だけが「ONNX Runtime のライブラリが無い」で失敗する。
- ビルドせずに試すなら、GitHub Actions の `build` の成果物 `DrumSamplerPlugin-windows-standalone`（exe と DLL）と `DrumSamplerPlugin-windows-vst3`（フォルダ）を使う。
- JUCE は CMake の FetchContent で `8.0.15` を取る。手元の JUCE を使うなら `-DJUCE_SOURCE_DIR=<JUCE のフォルダ>`。
- ONNX Runtime は公式の配布物（NuGet のパッケージ、`1.31.0`。CI では Python 側の `onnxruntime` も同じ版にする）を CMake が取ってくる（最初の 1 回、160 MB）。手元のものを使うなら `-DONNXRUNTIME_ROOT=<include と lib のあるフォルダ>`。
- ONNX Runtime にはリンクしない。実行時に、プラグインの本体（か実行ファイル）の隣から絶対パスで読み込む（`Source/Analysis/OnnxRuntimeLoader.*`。Windows に元から入っている古い `onnxruntime.dll` や、他のプラグインが読み込んだ別の版を掴まないように）。
- **C++ の実行時ライブラリは、実行ファイルと VST3 の中に入れてある**（`/MT`。`CMakeLists.txt` の `CMAKE_MSVC_RUNTIME_LIBRARY`。2026-12-26）。プラグインの本体は、PC の「Microsoft Visual C++ 再頒布可能パッケージ」に頼らない。CI が、取り込む DLL を `dumpbin` で読んで、実行時 DLL（`MSVCP*`、`VCRUNTIME*`、UCRT）があれば、不合格にする。`/MD` に戻さない（戻すと、再頒布可能パッケージの無い PC で立ち上がらず、古い版の PC・DAW では、鍵を最初に使う所で落ちる）。
- **同梱の `onnxruntime.dll`（公式の配布物）は、Visual C++ の実行時 DLL に頼ったまま**（`MSVCP140.dll`、`MSVCP140_1.dll`、`VCRUNTIME140.dll`、`VCRUNTIME140_1.dll`）。その DLL が古いと、採譜で落ちるので、プラグインは、読み込む前に版を確かめて、古ければ、解析を断る（下の「解析が断られるとき（Windows の実行時 DLL）」）。

### 採譜の確認用のプログラム（ONNX Runtime）

```
cmake -S plugin -B build -G "Visual Studio 17 2022" -A x64
cmake --build build --config Release --target TranscribeTest
build\TranscribeTest_artefacts\Release\TranscribeTest.exe analysis\models\crnn_egmd_v6.onnx data\stems\a07\drum.wav out_a07
```

`out_a07\hits.csv` に打点（時刻・種類・確率）、`info.json` に各段の所要時間が出る（入力の音量をそろえたか ＝ `level_input` と、掛けた倍率 ＝ `input_gain` も）。モデルの設定は `.onnx` と同じ名前の `.json` から読む（下の「採譜モデルの `.json`」）。
3 分のステム（44.1 kHz）で、間引き 0.09 秒、対数メル 0.88 秒、推論 0.12 秒（合成音で学習した小さいモデル。クラウドの Linux、4 コア）。CI の Windows では 30 秒のステムで 0.013 秒、0.036 秒、0.017 秒。

### 解析の全体の確認用のプログラム（プラグインの「ステムを解析」と同じ処理）

```
cmake --build build --config Release --target AnalyzeStem
build\AnalyzeStem_artefacts\Release\AnalyzeStem.exe data\stems\a07\drum.wav data\kits\a07_cpp --model analysis\models\crnn_egmd_v6.onnx
```

出力フォルダに `kit.json`、種類ごとの WAV、`hits.mid`、`analysis.json` ができる（プラグインが作るものと同じ）。コンソールに、各段の所要時間が出る:

```
解析した長さ 180.0 秒（44100 Hz）、所要 17.9 秒（読み込み 0.2、採譜 1.4、パート分け 15.5、切り出しとキット 0.8、書き出し 0.0）
```

`--threads N` でスレッドの数（既定はコアの数）、`--kit-size N` で種類ごとの代表音の数（既定 24）。

### プラグインと同じ形での解析の確かめ（DLL の中で解析する）

プラグイン（VST3）は、DAW の実行ファイルとは別のフォルダの DLL で、ONNX Runtime を、自分の隣から読み込む。上の確認用のプログラムは、どれも実行ファイルで、ONNX Runtime が、その隣にある ＝ この形を通さない（pluginval は、プラグインを読み込むが、解析は動かさない）。DAW 無しで、この形を通すための 2 つ（2026-12-26。製品には入れない）:

- `AnalyzeStemModule`（`Tools/AnalyzeStemModule.cpp`）: 解析の全体（`AnalyzeStem` と同じ `analyzeStem`）を、共有ライブラリにしたもの。製品と同じく、実行時ライブラリを中に入れる（`/MT`）。
- `ModuleHostTest`（`Tools/ModuleHostTest.cpp`）: それを、別のフォルダから、絶対パスで読み込んで、解析を呼ぶ小さいホスト。JUCE を使わない。Windows では、このホストだけ `/MD`（多くの DAW と同じく、`MSVCP140.dll` を PC から読み込んでいる）。解析 → モジュールを外す → 読み込み直す → 解析、の 2 回（DAW が、プラグインを外して、入れ直す場面。ONNX Runtime は、読み込みに成功した後は、外さない作り）。

```
cmake --build build --config Release --target AnalyzeStem AnalyzeStemModule ModuleHostTest
python analysis\pipeline_parity.py module build\module_parity --tool build\AnalyzeStem_artefacts\Release\AnalyzeStem.exe --host build\ModuleHostTest\host\ModuleHostTest.exe --module build\ModuleHostTest\module\AnalyzeStemModule.dll
```

確かめること: ONNX Runtime が、モジュールの隣から読み込まれる（ホストの隣ではない）。Windows では、ONNX Runtime が、ホストが先に読み込んだ実行時 DLL につながる。モジュールが、外した後、プロセスに残っていない。結果のフォルダが、実行ファイル（`AnalyzeStem`）での解析と、バイト単位で同じ（`analysis.json` は、所要時間を除いて）。CI の Windows（`transcribe-parity.yml` の最後の段）で、毎回通す。**これは、VST3 の本体と、実際の DAW の代わりには、ならない**（JUCE の VST3 の包み、画面、DAW ごとの読み込み方は、通らない ＝ 手順書の 7 の 3 は、要る）。

### 検査を付けたビルド（確認用。Linux、GCC か Clang）

確認用のプログラム（`PluginMixTest`、`PluginPreviewTest`、`PluginJobTest`）を、誤りをその場で見つける検査を付けてビルドする。2 通りある。

**メモリ検査**（AddressSanitizer と UndefinedBehaviorSanitizer。`-DDRUM_SANITIZE=ON`）

```
cmake -S plugin -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DDRUM_SANITIZE=ON
cmake --build build-asan --target PluginMixTest PluginPreviewTest PluginJobTest
export ASAN_OPTIONS=halt_on_error=1:detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1
export LSAN_OPTIONS=suppressions=plugin/Tools/lsan_suppressions.txt
xvfb-run -a build-asan/PluginMixTest_artefacts/Debug/PluginMixTest out_mix --snapshots out_mix_png
xvfb-run -a build-asan/PluginPreviewTest_artefacts/Debug/PluginPreviewTest out_preview --snapshots out_preview_png
build-asan/PluginJobTest_artefacts/Debug/PluginJobTest <ステム.wav> analysis/models/crnn_synth_v0.onnx out_job
```

解放した後のメモリを読む、配列の外を読み書きする、といった誤りは、ふつうのビルドでは「たまに落ちる」だけで、落ちない回の方が多い。このビルドでは、その場で必ず止まって、読んだ場所と解放した場所が出る。終わりに、解放し忘れも調べる。`--snapshots` を付けると、画面も作って操作を通すので、画面のコードの誤りも止まる（`xvfb-run -a` は、仮の画面。画面なしで走らせるなら、`--snapshots` と `xvfb-run -a` を外す）。

- 解放し忘れの検査で除くのは、fontconfig（字を探す OS のライブラリ）が、自分の全体の設定を作るときの確保だけ（`Tools/lsan_suppressions.txt`）。fontconfig 2.17 以降（Ubuntu 26.04 など）で、画面を作るテストの終わりに「320 バイト、3 件」と出る。解放し忘れではなく、検査の見落とし。除いた分は、終わりに「Suppressions used」の表で出る。

**スレッドの検査**（ThreadSanitizer。`-DDRUM_SANITIZE=thread`）

```
cmake -S plugin -B build-tsan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DDRUM_SANITIZE=thread
cmake --build build-tsan --target PluginMixTest PluginPreviewTest PluginJobTest
export TSAN_OPTIONS=suppressions=plugin/Tools/tsan_suppressions.txt
xvfb-run -a build-tsan/PluginMixTest_artefacts/Debug/PluginMixTest out_mix --snapshots out_mix_png
xvfb-run -a build-tsan/PluginPreviewTest_artefacts/Debug/PluginPreviewTest out_preview --snapshots out_preview_png
build-tsan/PluginJobTest_artefacts/Debug/PluginJobTest <ステム.wav> analysis/models/crnn_synth_v0.onnx out_job
```

2 つのスレッドが、鍵を掛けずに同じメモリを読み書きする所（音を鳴らすスレッドと、画面や裏の解析のスレッドの間）を見つける。見つけると「WARNING: ThreadSanitizer: data race」と、両方のスレッドの呼び出しの経路を出して、終了コードが 66 になる。

- `TSAN_OPTIONS` の除外のファイルは、リポジトリの根から走らせるときの相対パス。読めないと、始めに止まる（黙って素通りはしない）。
- 除外するのは、ONNX Runtime の内側の警告だけ（`Tools/tsan_suppressions.txt`）。ONNX Runtime は検査なしでビルドされた配布物で、その中の作業スレッドの間の同期が検査から見えないので、推論のたびに警告が出る（除外なしで、`PluginJobTest` で 11 件。どれも、読み書きの片方か両方がライブラリの中）。`called_from_lib:` の形の除外は使わない（「掛けていない鍵を外した」という別の警告が 10 件出る）。

**どちらにも共通**

- CI の Linux で毎回通す（`build.yml` の「Linux (ASan + UBSan)」と「Linux (TSan)」。`PluginMixTest`・`PluginPreviewTest`（どちらも画面つき）と `PluginJobTest`。メモリ検査の方は、VST3 の本体を pluginval にも通す。下）。
- **JUCE の assert**: Debug のビルドでは、JUCE の使い方の誤りや、描けない字を、「JUCE Assertion failure in <ファイル>:<行>」の行で知らせる（出ても、プログラムは止まらず、テストは通ってしまう）。CI は、3 つのテストの出力にこの行が 1 行でもあれば、不合格にする。日本語の字が無い計算機では、画面の日本語を描くたびにこの行が出るので、CI は日本語の字（`fonts-ipafont-gothic`）を入れている。手元でも、この行が出ていないことを見る。
- **エンジン、キットの受け渡し、ミキサー、裏の解析とのやり取りに手を入れたら、これを通す。** 2026-12-06 に、差し替えで解放した後のキットを鳴っている音が読む不具合を、メモリ検査で突き止めた（`docs/phase0/結果/2026-12-06_段階3_ミキサーと個別出力.md` の 7）。
- `PluginMixTest` は、メモリの確保と解放を数える節（12 節）を飛ばす（検査の側が `malloc` を置き換えるので）。70 項目（画面つきで 76）になる。`PluginPreviewTest` も同じ節（14 節の 2 項目と、16 節の中の 1 項目）を飛ばして、245 項目（画面つきで 284）。**GCC で、メモリ検査を付けたビルドは、さらに、本物の OGG を作って読む 5 項目を飛ばす**（240 項目、画面つきで 279。数は、2026-12-26 に、数え直したもの。JUCE に同梱の libvorbis・libogg の中で、符号つきの数の左シフトの報告が出て、止まる。JUCE が、その中の検査を切れるのは、Clang だけ ＝ `JUCE_BEGIN_NO_SANITIZE`。Clang の同じ検査、スレッドの検査、ふつうのビルドは、通す。つなぎ合わせた OGG を断ることは、Vorbis の頭の印だけを手で作ったファイルで、どのビルドでも通す）。処理の重さ（13 節）の目安は、25% ではなく 100%（検査を付けると、ふつうのビルドの 4〜13 倍の時間が掛かる）。
- 実行は、クラウドの 4 コアで、メモリ検査が `PluginMixTest` 20 秒、`PluginPreviewTest` 25 秒、`PluginJobTest` 1 分半（前の 2 つは画面つき）、スレッドの検査が 1 分、3 分、3 分半（`PluginJobTest` は、2 つのプラグインの場面を 2 つ足した 2026-12-26 の数字。その前は 35 秒と 1 分）。
- GCC 13 と Clang 18 で確かめた（Clang は、`cmake` に `-DCMAKE_CXX_COMPILER=clang++` を足す。検査の実行時ライブラリ `libclang-rt-18-dev` が要る）。MSVC では使えない（CMake が止める）。
- **Clang でも通す**（CI が通すのは GCC だけ。macOS のジョブは、プラグインをコンパイルするだけ）。2026-12-06 に、Clang でだけ誤った値を返す書き方（1 つの呼び出しの引数を作る順に、結果がよる。GCC と MSVC では、たまたま正しい）を、これで見つけた（`docs/phase0/結果/2026-12-06_段階4_画面とプレビュー.md` の 7 の最後）。
- Windows のビルド（MSVC）には、検査を付けていない。VST3 の本体に、スレッドの検査は付けていない。確認用のプログラムは、本体と同じソース（`PluginProcessor` 以下）を取り込んでビルドしたもの。

**メモリ検査を付けた VST3 の本体を、pluginval に通す**（Linux）

```
cmake --build build-asan --target DrumSamplerPlugin_VST3
xvfb-run -a env LD_PRELOAD=$(readlink -f "$(c++ -print-file-name=libasan.so)") \
    ASAN_OPTIONS=halt_on_error=1:detect_leaks=0 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1 \
    <pluginval> --strictness-level 5 --validate-in-process --random-seed 0xfced9d \
    --validate build-asan/DrumSamplerPlugin_artefacts/Debug/VST3/DrumSamplerPlugin.vst3
```

DAW が読み込む形の本体を、本物の pluginval（Linux 版。https://github.com/Tracktion/pluginval/releases の `pluginval_Linux.zip`。CI は、Windows の検査と同じ版を使う）で検査する。

- pluginval は検査なしのプログラムなので、検査の実行時ライブラリを先に読み込ませる（`LD_PRELOAD`）。解放し忘れは調べない（`detect_leaks=0`。pluginval の側の分が混ざる）。`xvfb-run` は、画面の検査のための仮の画面（`apt install xvfb`）。
- **ふつうのビルドでは「たまに落ちる」だけの誤りが、この形では必ず止まる。** 2026-12-06 に直した不具合（解放した後のキットを読む）は、Windows の pluginval では 14 回のうち 2 回しか落ちなかった。直す前のコード（`419a114`）をこの形で通すと、落ちた 2 回の種（0xfced9d、0x1fe51d6）のどちらでも、「Automation」の検査の中で `heap-use-after-free` で止まる。直した後のコードは、強さ 5 と 10 のどちらも、報告なしで SUCCESS。
- CI（「Linux (ASan + UBSan)」の最後の段）は、無いプラグインで失敗を拾えることを確かめた後、強さ 5 を 3 回（上の 2 つの種と、毎回違う種）と、強さ 10 を 1 回。終了コード 0、「SUCCESS」の行、検査の報告が 0 件、の 3 つを確かめる。

## ステムを解析して鳴らす（プラグインの中で）

1. プラグイン（VST3 か Standalone）を立ち上げる。開いたときは「① 解析」のタブ。
2. **採譜モデルを選ぶ**（最初の 1 回だけ）。右上の「選ぶ…」で `.onnx` を選ぶか、`.onnx` を画面に落とす。同じ名前の `.json`（対数メルの設定、種類、しきい値。あれば、入力の音量の目標 ＝ `input_level`）が隣に要る。
   場所は利用者ごとの設定ファイルに覚えるので、次からは選ばなくてよい（Windows は `%APPDATA%\DrumSamplerPlugin\DrumSamplerPlugin.settings`）。
   モデルは、まだプラグインに同梱していない。いま手元で使うのは `analysis\models\crnn_egmd_v6.onnx`（権利の明確な音だけで学習した、製品に入れられる最初のモデル。区分 A の聞き比べで v5 より良かったので、2026-12-23 に v5 から替えた。`docs/phase0/結果/2026-12-23_採譜v6_聞き比べの結果と決めたこと.md`）。
   モデルの本体は、このリポジトリには無い（学習した PC の `analysis\models\` と、非公開の置き場 `Takahironron/drum-sampler-models`）。v5 までのモデルは、CD 曲のステムを増強に使ったので、評価用に限る。
   製品には、v6 か、その後のモデルを同梱して、この手順を無くす。
3. **「ステムを解析…」でドラムのステムを選ぶ**か、ファイルを画面に落とす（WAV、AIFF、FLAC、OGG。10 分まで）。ファイルの頭から最後までを解析する。
4. 解析の間は、進み具合（段の名前、%、経過秒）と「中止」が出る。解析は裏のスレッドで走るので、音は止まらない（前のキットが鳴り続ける）。
5. 終わると、できたキットが読み込まれて、MIDI で鳴る。打点のレーンに、解析が出した打点と、元のステムの波形が出る。知らせの行に、所要時間と打の数が出る。
   結果は、ドキュメントのフォルダの `DrumSamplerPlugin\Kits\<ステムのあるフォルダ>_<ステムの名前>_<日時>\` にできる
   （`kit.json`、`kick\`・`snare\`… の WAV、`hits.mid`、`analysis.json`。Python の `analyze_stem.py` が作るものと同じ形。プラグインは、これに加えて、
   元のステムの場所を `source.json` に書く）。「キットのフォルダを開く」で、そのフォルダが開く。
6. そのまま、プラグインの中で聞き比べて、打点を直して、MIDI で DAW に渡す（次の節）。

- DAW のプロジェクトには、キットの場所（`kit.json` のパス）、元のステムの場所、直した打点、ミックス（下の節）が保存される。プロジェクトを開き直すと、同じキット・打点・ステムが読み込まれる。
  キットのフォルダが見つからないとき（動かした、別の PC で開いた）は、仮の音で鳴らし、画面に元の場所を出す（場所は覚えたまま。フォルダを戻して開き直せば読める）。
- 解析が終わっても、ミックスは前のまま（新しいキットのフォルダには `mix.json` が無い）。
- 「中止」を押すと、3 分の曲で 0.4 秒ほどで止まる（キット・打点・元のステムは前のまま。結果のフォルダはできない）。解析の途中でプラグインを閉じても、同じように止まってから閉じる。
- 失敗したとき（採譜モデルの `.json` が無い、`.json` の `input_level` が読めない書き方、`.json` の `features` の数字が桁外れ、モデルの出力の形や型が違う、音声ファイルを読めない（形式、ビット数、つなぎ合わせた OGG）、音声ファイルのヘッダーが壊れている、音声ファイルに数でない値（NaN、無限大）や桁外れに大きい値（±1000 を超える値）が入っている、打点が 1 つも見つからない、10 分より長い、Windows で、Visual C++ の実行時 DLL が無い・古い（下の「解析が断られるとき」）、結果のフォルダに書けない（知らせの終わりに、書く先の場所が出る。フォルダを作れない、WAV・`kit.json`・`hits.mid`・`analysis.json` のどれかを書けない。2026-12-26 から）、など）は、画面に理由が出る。
- 所要時間（3 分のステム、44.1 kHz。合成音で学習した 3 種類の小さいモデル）: クラウドの Linux（4 コア）で 16〜20 秒（読み込み 0.1、採譜 1.3、パート分け 14〜17、
  切り出しとキット 0.9、書き出し 0.0）。1 スレッドだと 55 秒。最大メモリ 0.55 GB。CI の計算機（GitHub、4 コア）では、**Windows（MSVC）で 15〜31 秒**（4 回: 14.6、24.2、15.7、31.0。回によって計算機の速さが違う）、Linux で 13〜16 秒
  （2026-12-06。CI で毎回測り、1 分を超えたら落とす）。v6（5 種類）では、クラウドの Linux で、3 分が 15.6 秒・0.71 GB、10 分の上限の近く（9 分 55 秒）が、44.1 kHz で 54 秒・2.1 GB、**96 kHz で 117 秒・4.5 GB**（2026-12-25。メモリは、長さとサンプリング周波数に、ほぼ比例する。上限は、いまは、長さだけ）。
  5 種類のモデル（v5）ではパートが増えるぶん、パート分けが長くなる（解析だけの計測で、5 パートのとき 19 秒）。**Takahiro の PC では、6 分 52 秒（412.2 秒）のステムが 44.0 秒**
  （2026-12-30。プラグインの画面の「所要」: 採譜 2.4、パート分け 37.8、キット 3.2。Standalone で、v6 の回、と読んだ。3 分の曲なら、長さに比例するとして 19 秒ほどの見込み。
  `docs/phase0/結果/2026-12-30_PCでの解析の時間.md`）。実際の DAW の中での時間は、まだ測っていない（プラグインの画面の「所要」で分かる）。

### 解析が断られるとき（Windows の実行時 DLL）

同梱の `onnxruntime.dll`（ONNX Runtime 1.31.0 の公式の配布物）は、Visual C++ の実行時 DLL を、自分では持たない。プロセスが先に読み込んでいる `MSVCP140.dll`（DAW や、ほかのプラグインが、自分のフォルダから読み込んだもの）か、PC の System32 のものを使う。**14.38 より前の版では、採譜を始めた所で、アクセス違反で落ちる**（プラグインは DAW の中で動くので、DAW ごと落ちる。Microsoft の実物の DLL 8 版を、CI の Windows で、先に読み込ませて確かめた: 14.29・14.34・14.36 は落ち、14.38・14.40・14.42・14.44 は動く。古い版でも、読み込みそのものは成功する）。プラグインは、ONNX Runtime を読み込む前（と、読み込んだ後、その関数を呼ぶ前）に、その DLL の版を確かめて、古ければ、解析を断る（`Source/Analysis/OnnxRuntimeLoader.cpp`。2026-12-26）。**断るのは、解析だけ**: キットのフォルダの読み込み、再生、ミキサー、打点の手直し、MIDI の書き出しは、動く。

| 画面の文（「解析に失敗: 」の後） | 意味 | 直し方 |
|---|---|---|
| 「Visual C++ の実行時 DLL が古くて、ONNX Runtime を使えない…MSVCP140.dll の版 …。14.38 以上が要る。…古い DLL の場所: …」 | 使われることになる `MSVCP140.dll` が古い。文の終わりに、その DLL の場所が出る | 場所が `C:\Windows\System32` なら、Microsoft Visual C++ 再頒布可能パッケージ（x64）の最新版を入れて、アプリケーションを立ち上げ直す。DAW（か、ほかのプラグイン）のフォルダなら、その持ち主を新しい版にするか、Standalone 版で解析して、できたキットのフォルダを、DAW の中のプラグインで読み込む |
| 「ONNX Runtime のライブラリを読み込めない（Windows のエラー 126。このライブラリが頼る DLL が見つからない。…）」 | PC に、Visual C++ の実行時 DLL が無い | Microsoft Visual C++ 再頒布可能パッケージ（x64）の最新版を入れる |
| 「ONNX Runtime のライブラリを読み込めない（Windows のエラー 127。このライブラリが頼る DLL が古い見込み。…）」 | 頼る DLL に、要る関数が無い | 同じ（入れた後、アプリケーションを立ち上げ直す） |

- 文は長い。全部は、その文の上にマウスを置くと出る。
- **確かめたのは、CI の Windows の計算機だけ**: 古い版（14.36.32532）を先に読み込ませた場面と、ONNX Runtime と同じフォルダに置いた場面で、落ちずに断ること（同じフォルダの場面は、読み込む前の確かめだけを、テスト用の指定で飛ばした形でも ＝ 読み込んだ後の確かめで断って、落ちずに終わる）。動く版のうち、いちばん古いもの（14.38.33130）を先に読み込ませた場面で、断らずに、Python と一致すること（`transcribe-parity.yml` の Windows の段。DLL は `analysis/fetch_vc_runtime.py` が取ってくる。検査にだけ使い、コミットも同梱もしない）。ONNX Runtime が頼る DLL が見つからない場面（再頒布可能パッケージが無い PC の代わり: ONNX Runtime の写しの、取り込む DLL の名前を、無い名前に書き換える）で、落ちずに、上の表の 2 行目の文（Windows のエラー 126）が出ること。3 行目（エラー 127）は、動かしていない。**手元の Windows、実際の DAW、再頒布可能パッケージが、本当に無い PC、System32 の DLL が古い PC では、確かめていない。**
- 確認用のプログラム（`TranscribeTest`、`AnalyzeStem`）は、調べた DLL の場所と版を、1 行出す（「Visual C++ の実行時 DLL（MSVCP140.dll）: …（版 …）」）。
- ONNX Runtime の版を上げるときは、境目（14.38）を確かめ直す。製品での配り方（インストーラーが再頒布可能パッケージを入れる、ONNX Runtime を自前でビルドする、など）は、Phase 4 で決める。調べた記録と手順は `docs/phase0/結果/2026-12-26_Windowsの実行時ライブラリ.md`。

### 採譜モデルの `.json`

`.onnx` と同じ名前の `.json` に、モデルの設定がある（学習の道具が書く。`analysis/train_transcriber.py`、`analysis/eval_egmd.py --write-thresholds`）。プラグイン（`StemAnalysis.cpp` の `readModelInfo`）が読むのは、次の項目:

| 項目 | 中身 |
|---|---|
| `features` | 対数メルの設定（`sr`、`n_fft`、`hop`、`n_mels`、`f_min`、`f_max`、`log_scale`） |
| `classes` | 種類の名前の並び（モデルの出力の順） |
| `thresholds` | 種類ごとのしきい値（無ければ `threshold` の 1 つの値、それも無ければ 0.5） |
| `input_level` | 採譜の前に、入力の音量をそろえる目標。`{"stat": "peak", "dbfs": -15.0}` の形（間引いた後の音の、最大値を −15 dBFS にする）。無ければ、音量に手を付けない |

- `input_level` は 2026-12-20 に足した項目（採譜モデルは、入力の音量で答えが変わる。`docs/phase0/結果/2026-12-19_採譜v6_生音の標本と入力の音量.md`）。音量をそろえるのは採譜の入力だけで、パート分け・切り出し・キットの音は、元のステムの音量のまま。
- 物差しは `peak`（最大値）だけ。ほかの値や、形が違うときは、黙って無視せずに、解析を止めて理由を出す（Python の `drumeval.infer.model_input_level` も同じ。片方だけが別の音量で採譜しないように）。音が無い（最大値が −120 dBFS 以下）ときは、何も掛けない。
- **v6 の `.json` には、この項目を書かない**（2026-12-23 に決めた。区分 A の聞き比べで、そろえた方が良くはなかった。`docs/phase0/結果/2026-12-23_採譜v6_聞き比べの結果と決めたこと.md`）。仕組みは残してある。これからのモデルの json に書くときは、聞き比べで確かめてから（しきい値は、音量をそろえた状態で、検証の分割で選び直す）。
- `features.log_scale` は 2026-12-23 に足した項目。対数メルは `log(1 + log_scale × メルのパワー)`。**無ければ 1000**（v6 までのモデルは、今まで通り）。v7 からのモデルは 1e10（小さい音でも、対数の区間に入るように、床を 70 dB 下げる。`docs/phase0/結果/2026-12-23_採譜v7の準備_圧縮した音と対数メルの床と生音のキット.md` の 2 と 6）。0 以下の値のときは、解析を止めて理由を出す（Python の `drumeval.infer.load_meta` も同じ）。Python と C++ の一致は、CI の transcribe-parity が、`log_scale` を足したモデルの写しで確かめる。

## 聞き比べて、打点を直して、MIDI で DAW に渡す（Phase 1 の段階 4）

画面は、作業の順の 3 つのタブ: **「① 解析」「② キット」「③ ミックス」**。どのタブでも、上の段に、再生のボタン、位置（「0:02.7 / 0:05.0」）、**「元のステム」「再現」**、全体の音量がある。

### 元のステム／再現の聞き比べ

- 再生のボタンを押すと、プラグインの中で再生が始まる（DAW の再生とは別。DAW が止まっていても鳴る）。もう一度押すと止まる。
- **「再現」**は、打点でキットを鳴らした音（DAW が同じ MIDI を送ったときと同じ音。ミキサーを通る）。**「元のステム」**は、解析したステムそのもの（ミキサーも全体の音量も通らない。メインの出力にだけ出る）。
- 再生の途中で押し替えると、同じ位置のまま、10 ms で入れ替わる。
- 「元のステム」を聞いている間は、キットの音は、どの出力にも出ない（DAW から MIDI を送っても鳴らない）。止めると、いつもどおり鳴る。
- 「① 解析」のレーンの目盛りを押すと、再生の位置がそこへ動く。
- 元のステムが無いとき（Python で作ったキットを読んだ、ステムを動かした）は、「元のステム」は押せない。「① 解析」の「ステムを選ぶ…」で選ぶと、押せるようになる（解析はしない。聞き比べ用に読むだけ）。

### 打点の手直し（「① 解析」）

打点のレーンは、上から、目盛り、元のステムの波形、キック・スネア・ハイハット・タム・シンバルの 5 段。打は縦の棒で、高さが強さ。

| 操作 | 結果 |
|---|---|
| 打を押す | 選んで、その音が鳴る。右の詳細欄に、種類・時刻・強さが出る |
| 打をなぞる | 時刻が動く。別の段へ動かすと、種類が変わる |
| 段の空いた所をダブルクリック | そこに打を足す（強さ 100） |
| Delete（か Backspace）、詳細欄の「この打を消す」 | 選んだ打を消す |
| 詳細欄の「種類」「時刻」「強さ」 | 選んだ打を、数字で直す |
| 「+」「-」「全体」、Ctrl ＋ ホイール、ホイール | 拡大、縮小、全体、マウスの位置を中心に拡大、横に動く |
| 「元に戻す」「やり直す」 | 手直しを 1 つずつ戻す・やり直す（200 回まで。なぞっている間の変更は、1 回で戻る） |
| 「解析の結果に戻す」 | 解析が出した打点に戻す（これも、元に戻せる） |

- 直した打点は、DAW のプロジェクトに保存される。キットのフォルダの `hits.mid` は、解析の結果のまま変えない。
- 再生の途中で直すと、次の瞬間から、直した打点で鳴る。
- DAW によっては、Delete のキーがプラグインに届かない。そのときは「この打を消す」を使う。

### MIDI で DAW に渡す（「① 解析」の右下）

- **「ここからドラッグして DAW のトラックへ」の枠**を、DAW のプラグインのトラックへドラッグする。いまの打点の MIDI ファイルが、トラックに置かれる（OS のファイルのドラッグとして渡す。実際の DAW での受け取りは、まだ確かめていない。確かめたのは、ファイルの中身と置き場所まで）。
- **「MIDI を保存…」**で、ファイルに書く。
- MIDI は、**DAW のテンポ**で書く（枠の下に「テンポ … BPM（ホストのテンポ）で書く」と出る。DAW がテンポを知らせてこないときは 120 で書き、「ホストのテンポが、まだ分からない」と出る）。**そのテンポのプロジェクトの頭（1 小節目の頭）に置くと、打の位置がステムと重なる。** 途中でテンポが変わるプロジェクトには、合わせていない。
- チャンネル 10、ノートは GM のドラムマップ（36／38／42／45／49）、1 拍 960。
- ドラッグ用のファイルは、キットのフォルダに `<キットのフォルダの名前>_<テンポ>bpm.mid` の名前でできる（仮の音のキットのときと、キットのフォルダに書けないときは、一時フォルダ）。

### キットを見る・鳴らす（「② キット」）

- 種類ごとのパッドを押すと、その種類が鳴る。上の方を押すほど強い（上の端が 127、下の端が 30）。鳴った音の形が、下に大きく出る。
- 右の欄に、その種類の音が、小さい順に並ぶ（強さ別の層。それぞれの音量、長さ、その音が鳴る強さの範囲）。行を押すと、その音が鳴る。
- この画面は、見ることと鳴らすことだけ。音の差し替え、候補の切り替え、信頼度の色は Phase 2。

## ミックスと個別出力（Phase 1 の段階 3）

鳴った音は、種類ごとのチャンネルを通る: **EQ → コンプ → 音量 → 定位**。チャンネルは 5 つで固定（キック、スネア、ハイハット、タム、シンバル。`kit.json` の種類の名前で決まる）。
既定の設定（EQ とコンプは切、0 dB、中央）では、何も通さないのと同じ音がメインの左右に出る（段階 2 までと同じ音。Python の `render_midi` と 1 サンプル単位で同じ）。

「③ ミックス」のタブがミキサー。

- 左の列（種類ごと）: 音量（縦のスライダー）、定位、**M**（ミュート）、**S**（ソロ。ソロにした種類だけを鳴らす。ミュートはソロより強い）、**EQ**・**コンプ**の入切、**個別出力**。
  種類の名前を押すと、右の欄がその種類に替わる。いまのキットに音が無い種類は、薄く出る。
- 右の欄（選んだ種類の EQ とコンプ）: 基本の表示は 6 個（低域・中域・高域、しきい値・比・メイクアップ）。「詳しく」で、残り（ローカット、3 つの周波数、中域の幅、アタック、リリース）も出る。
- どのつまみも、ダブルクリックで既定値に戻る。数字の欄には、値を打ち込める。
- 上の段の「全体の音量」は、メインの出力にだけ掛かる（「元のステム」には掛からない）。

| 項目（パラメータの ID は `<種類>_<下の名前>`。種類は `kick`、`snare`、`hihat`、`tom`、`cymbal`） | 範囲 | 既定値 |
|---|---|---|
| `gain` 音量 | −60〜+12 dB | 0 |
| `pan` 定位 | −1（左）〜+1（右） | 0（中央で左右とも 1 倍、端で片方が √2 倍） |
| `mute`、`solo` | 入・切 | 切 |
| `out` 個別出力 | 入・切（オートメーションの対象にしない） | 切 |
| `eq_on` | 入・切 | 切 |
| `eq_lowcut` ローカット（12 dB/oct） | 20〜500 Hz（20 は「Off」で、通さない） | Off |
| `eq_low_gain`、`eq_low_freq` 低域（シェルフ） | ±15 dB、30〜600 Hz | 0 dB、キック 60／スネア 200／ハイハット 300／タム 100／シンバル 300 Hz |
| `eq_mid_gain`、`eq_mid_freq`、`eq_mid_q` 中域（ピーク） | ±15 dB、100〜8,000 Hz、Q 0.3〜8 | 0 dB、400／1,000／3,000／500／3,000 Hz、0.9 |
| `eq_high_gain`、`eq_high_freq` 高域（シェルフ） | ±15 dB、1,000〜16,000 Hz | 0 dB、4,000／6,000／10,000／5,000／10,000 Hz |
| `comp_on` | 入・切 | 切 |
| `comp_threshold` しきい値 | −60〜0 dB | −18 |
| `comp_ratio` 比 | 1〜20 : 1 | 4 |
| `comp_attack`、`comp_release` | 0.1〜100 ms、10〜1,000 ms | 10、120 |
| `comp_makeup` メイクアップ | 0〜24 dB | 0 |

全部で 101 個（種類ごとに 20 個 × 5 ＋ 全体の音量 `gain`）。ホストのオートメーションで動かせる（個別出力の切り替えを除く）。
EQ の式は Audio EQ Cookbook（Robert Bristow-Johnson）のもの。コンプは、1 サンプルごとの大きさ（dB）がしきい値を超えた分を比で下げる（折れ目は 6 dB の幅でなだらか。先読みは無い）。
バスコンプ、リバーブ、センド、歪み、ゲートは、まだ無い（Phase 2 の「エフェクトの当てはめ」で入れる）。

### 個別出力

出力は 6 系統: **Main**（ステレオ）と、**Kick**・**Snare**・**HiHat**・**Tom**・**Cymbal**（どれもステレオ。既定では無効）。

1. DAW の側で、プラグインの出力（Kick など）を有効にする（DAW によって、最初から全部が有効のものと、メニューから有効にするものがある）。
2. プラグインの画面で、その種類の「個別出力」を入にする。

- 種類を個別の出力に出すのは、**「個別出力」が入で、DAW がその出力を有効にしているときだけ**。それ以外は、メインに出る。DAW の側で出力を有効にしただけでは、メインの音は変わらない（音が消えない）。
- 「個別出力」が入なのに DAW がその出力を有効にしていないときは、列の下に「メインに出ている」と出る。
- 個別の出力に出した種類は、メインから抜ける。EQ・コンプ・音量・定位は、個別の出力でも掛かる。全体の音量は掛からない。
- 個別の出力をモノラルにする DAW では、左右の平均が出る。メインは、モノラルかステレオ。
- 鳴っている途中で切り替えたときは、その種類の音量をいったん 0 まで下げてから（20 ms）、行き先を替える。

### ミックスの保存

- **DAW のプロジェクト**: 全部のパラメータ（ミックスと、個別出力の入切）と、キットの場所（と、元のステムの場所、直した打点）が保存される。
- **キットのフォルダ**（`mix.json`）: 「キットに保存」で、いまのミックスを `kit.json` の隣に書く。別のプロジェクトで「kit.json を読む」（か、画面に落とす）と、`mix.json` があれば、それも読んで同じミックスで始まる。
  「キットから読む」は、いまのミックスを `mix.json` の中身で置き換える。プロジェクトを開き直したときは、プロジェクトの方のミックスを使う（`mix.json` は読まない）。
  個別出力の入切は、`mix.json` には書かない（DAW の配線の話なので、プロジェクトにだけ保存する）。
- `mix.json` は、種類の名前 → 項目の表（Python の `analysis/drumeval/mixer.py` の `save_mix`／`load_mix` と同じ形。書いていない項目は既定値）:

  ```json
  {
    "kick": { "gain_db": -1.5, "pan": 0.0, "mute": false, "solo": false,
              "eq_on": true, "low_cut_hz": 30.0, "low_gain_db": 4.0, "low_freq": 70.0,
              "mid_gain_db": -5.0, "mid_freq": 350.0, "mid_q": 1.4, "high_gain_db": 3.0, "high_freq": 4500.0,
              "comp_on": true, "threshold_db": -14.0, "ratio": 4.0, "attack_ms": 12.0, "release_ms": 90.0, "makeup_db": 3.0 },
    "snare": { "gain_db": 1.0, "pan": -0.25 }
  }
  ```

DAW 無しで、ミックスを掛けた音を聞くなら（`--mix` を付けると、ステレオで書く）:

```
build\KitRenderTest_artefacts\Release\KitRenderTest.exe data\kits\a04\kit.json out.wav --mix data\kits\a04\mix.json 8
```

## Python で作ったキットを鳴らす

1. 実ステムからキットと MIDI を作る（解析の参照実装。代表音は種類ごとに 24 音）。

   ```
   python analysis\analyze_stem.py data\stems\a04\drum.wav data\kits\a04 --model analysis\models\crnn_egmd_v6.onnx --start 71 --seconds 60 --preview
   ```

   `data\kits\a04\kit.json`、`kick\`、`snare\`… の WAV、`hits.mid`（打点。時刻は元のステムの先頭から、120 BPM）ができる。`--preview` を付けると、
   このキットを `hits.mid` だけで鳴らした音（`preview_midi.wav`。プラグインで鳴る音の予想）と、同じ区間の元の音（`original_cut.wav`）も書く。
   `--start` は解析を始める位置（秒。`run_eval.py` の表の「開始秒」か、曲フォルダの `start.txt` の値。a04 は 71）、`--seconds` は解析する長さ（省略すると最後まで）。合成音のデモなら `python analysis\make_demo_kit.py data\kits\demo`。

2. DAW でプラグイン（VST3）を立ち上げ、「kit.json を読む」からその `kit.json` を選ぶ。フォルダの `hits.mid` が、打点としてレーンに出る。「② キット」に、種類ごとの音と、
   強さ 1〜127 が対応する音量の範囲が出る。
3. プラグインの中で聞き比べるなら、「ステムを選ぶ…」で元のステム（`drum.wav`）を選んで、再生する（上の節）。
   DAW の側で聞き比べるなら、MIDI を DAW のトラックへ渡して（上の節。`hits.mid` をそのまま置くなら、DAW のテンポを 120 BPM にして、トラックの先頭に）、
   元のステムを別のトラックの先頭に置く。プラグインは 2 ms の遅れをホストに伝えるので、立ち上がりは元のステムと同じ位置に来る。
4. MIDI の 36（キック）、38（スネア）、42（ハイハット）、45（タム）、49（シンバル）で鳴る。強さ 127 がその曲のその種類の最も大きい打、1 がそこから 30 dB 下
   （それより小さい打がある曲では、その音量）。

DAW 無しで確かめるなら:

```
build\KitRenderTest_artefacts\Release\KitRenderTest.exe data\stems\a07\kit\kit.json out.wav 8
```

## 壊れたファイル（読み込みを断る場面）

プラグインが読むファイル（kit.json とキットの音、ステム、`hits.mid`、`mix.json`、`source.json`、採譜モデルの `.json` と `.onnx`、ホストが渡す状態）は、壊れていても、**DAW ごと落ちない・固まらない・数でない値やでたらめな音を出さない**ようにしてある（2026-12-25。壊したファイルを、読む経路ごとに、のべ 3,366 通りと、JUCE の音声の読み手のソースを読んで作った 85 場面（キットの音・プレビュー・解析の 3 つの経路）を読ませて、見つけた所を直した。記録は `docs/phase0/結果/2026-12-25_壊れたファイルでの読み込み.md`）。断るときは、理由の文を出して、**前のキット・前の設定・前の状態のまま**にする。ふつうのファイルの読み方は、変えていない。

| ファイル | 断る場面 | 断らずに、その項目だけ使わない場面 |
|---|---|---|
| `kit.json` | 無い、空、JSON として読めない、いちばん外や `parts` が項目の表でない（配列など）、入れ子が 64 段を超える、項目（名前と値の組）が 5 万個を超える、8 MB を超える、数の桁が多すぎる（整数の部分が、64 bit の整数に収まらない。指数が 9 桁を超える）、音が 1 つも無い（「kit.json を読めない: …（理由）」「kit.json に parts が無い」「kit.json に音が無い」） | `peaks_db` が、数でない・絶対値が 1000 を超える（音から測ったピークを使う）。`level_range_db` が、数 2 つでない・上が下以下・絶対値が 1000 を超える（その種類は、既定の範囲）。知らない種類、形の違う層は、読み飛ばす |
| キットの音、ステム | 読めない形式（読むのは、WAV・AIFF・FLAC・OGG だけ。名前の終わりが、それ以外のファイルも）、WAV・AIFF のビット数が、8・16・24・32 の整数か、32 bit の浮動小数点でない（「音声ファイルを読めない（12 bit の WAV・AIFF。読めるのは、…）」）、ヘッダーの言うチャンネル数が 64 を超える・サンプリング周波数が 0 以下か 768 kHz を超える・長さが負、fmt・COMM の塊が途中で切れている、塊が 1 万個を超える、WAV の bext・smpl・inst・cue と AIFF の INST の塊の長さが 16 MB を超える（「音声ファイルのヘッダーが壊れている（…）」）、長さが 10 分を超える（「長すぎる」）、OGG（WAV の入れ物の中のものも）が、つなぎ合わせたファイルで、途中から、チャンネル数かサンプリング周波数が変わる（「音声ファイルを読めない（つなぎ合わせた OGG で、…）」）、数でない値が入っている、±1000 を超える値が入っている（「桁外れに大きい値（±1000 を超える値）が … 個入っている」）、メモリが足りない（「メモリが足りなくて、読めない」） | 付属の塊（WAV の bext・smpl・inst・cue・LIST・iXML・axml・Trkn、AIFF の MARK・COMT・INST・cate）の中身は、読まない（壊れていても、音は読む）。同じ形のものをつないだ OGG は、読む。ヘッダーの言う音の長さが、ファイルにある分より長い WAV・AIFF（途中で切れた、長さを書かずに流しながら書いた）は、ファイルにある分だけ読む（音が 1 バイトも無ければ、ステムは「音が入っていない」で断り、キットの音は、空の音になる）。±1 を超えて、±1000 までの値は、ファイルの言う通りの大きさで読む。ヘッダーの言う長さが、ファイルより長い WAV は、ヘッダーの通りに読む（無い所は無音。Python の参照実装は、ファイルにある分だけ読む ＝ ここは、読む長さが違う） |
| `hits.mid` | — | MIDI ファイルとして読めない、2 MB を超える、イベントの数 × テンポと拍子の変わり目の数が 1 億を超える（読むのに、何十秒も掛かる形）、メモリが足りない、のどれでも、打点なしで、キットだけ読む |
| `source.json` | — | 読めない・項目の表でない・`stem` が無ければ、ステムの場所を引き継がない |
| `mix.json` | 無い、JSON として読めない（入れ子と大きさの上限は、kit.json と同じ）、種類ごとの表でない、値が数でない・true か false でない（「ミックスの設定を読めない: …」など）。設定は、変えない | 書いていない種類・項目は、既定値。範囲の外の数は、パラメータの端に寄る |
| 採譜モデルの `.json` | 無い、JSON として読めない、項目の表でない、`features` の数が範囲の外（`sr` は 1〜768,000、`n_fft` は 1〜65,536、`hop` は 1〜2^20、`n_mels` は 1〜1,024、1 秒のコマ ＝ `sr` ÷ `hop` は 1,000 まで、`log_scale` は 0 より大きい。ふつうのモデルは、22,050・1,024・220・64 ＝ 1 秒に 100 コマ）、`classes` が無い、`input_level` が知らない書き方 | — |
| 採譜モデルの `.onnx` | ONNX Runtime が読めない、入力の形が合わない、出力の形が `[1, コマ, 種類]` でない、出力の型が単精度の浮動小数点でない（Python の `transcribe_onnx` も、同じ所で断る ＝ 一致の検査の「断るモデル」） | — |
| 状態（プロジェクト、プリセット） | 状態の形でない、XML として読めない、プラグインが書く形から大きく外れている（ASCII でない字がある、コメント・CDATA・DTD がある、頭以外に処理命令がある、「/」の後でない「>」が 64 個を超える ＝ 入れ子が深い、「<」と「=」が合わせて 2 万個を超える ＝ 要素と属性が多い、1 つの要素の属性が 4,096 個を超える）。どれも、文は出さずに、何も変えない（状態は、丸ごと読まない） | 値が数でないパラメータ（`nan`、`inf`）と、値の桁が多すぎるパラメータ（指数が 10 桁以上など）は、既定値。範囲の外の数は、端に寄る。要素の中の字は、外して読む。キットが読めなければ、場所だけ覚えておいて、仮の音で鳴らし、画面に「プロジェクトのキットが見つからない」と出す。ステムが読めなければ、「① 解析」に、その理由を出す |

JSON のファイルは、どれも `drum::readJsonFile`（`Source/JsonFile.h`）で読む（JUCE の JSON の読み手は、入れ子を、関数の呼び出しの入れ子で読むので、`[` が 10 万個のファイルで、スタックがあふれる ＝ 読む前に、深さを数える。名前の違う項目が多いファイルでは、読む時間が、数の 2 乗で伸びる ＝ 項目の数も数える。読んだ値 1 つごとに 16 バイト以上を使う ＝ 大きさも限る）。状態は `drum::readStateXml`（`Source/StateXml.h`）、`hits.mid` は `readHitsMidi`（`Source/Transcription.cpp`）で読む（JUCE の XML と MIDI の読み手にも、落ちる所・数の 2 乗の所がある）。音声ファイルは、`drum::openAudioFile`（`Source/AudioFileChecks.h`）で開く（JUCE の `AudioFormatManager` を、直接使わない。上の表）。音を鳴らす側は、パラメータの値が数でなくても、既定値として読む（ホストのオートメーションからも入りうる）。

**守っていないもの**: JUCE の入れ物の中の、メモリの確保の失敗（JUCE の配列は、伸ばすときに、確保できたかを確かめない ＝ メモリが足りないと、落ちる。読むものの大きさを限って、起きにくくしただけ ＝ 上限いっぱいの JSON で 140〜210 MB を使う）。推論（ONNX Runtime の 1 回の呼び出し）の間の中止（採譜の段の、間引きと対数メルの間は、中止が効く）。FLAC と OGG の読み手の中（JUCE の読み手に、そのまま渡す。守ったのは、つなぎ合わせた OGG だけ。ほかに見たのは、コメントや付属の塊の多い形の 7 通りと、でたらめに変えた 500 本で、ヘッダーの数字の守りの後は、落ちる・固まる場面は、無い）。±1 を超えて、±1000 までの値（ファイルの言う通りの大きさで鳴る ＝ 何バイトか化けた浮動小数点の WAV が、大きな音で鳴ることは、残る）。AIFF の、音の位置の欄（SSND の offset）が、ほかの所を指すファイル（ファイルの中の、ほかのバイトを、音として読む。落ちない）。`.mp3`・`.wma` などは、読まない（前は、Windows でだけ、OS の読み手に渡していた。画面が受け付けるのは、前から、WAV・AIFF・FLAC・OGG だけ）。

確かめは、`PluginPreviewTest` の 16 節（上の表の場面を、1 つずつ）と、`PluginJobTest` の 6 節（採譜の段の途中での中止）と、一致の検査の「断るステム」「断るモデル」。

## pluginval

```
pluginval --strictness-level 5 --validate-in-process --validate build/DrumSamplerPlugin_artefacts/Release/VST3/DrumSamplerPlugin.vst3
```

GitHub Actions（`.github/workflows/build.yml`）で、Windows は pluginval（強さ 5 を、乱数の種を変えて 5 回。強さ 10 を 1 回。どれも合格の条件）、Windows と Linux は Python の参照実装との一致（鳴らし方と、ミキサーの設定 3 通り。`engine_parity.py run`）、`PluginMixTest`（パラメータ、個別出力、状態の保存、キットの差し替え）、`PluginPreviewTest`（プレビュー、打点の手直し、MIDI の書き出し）。どちらも画面つき（`--snapshots`。Linux は仮の画面 xvfb の上で。Windows は PNG を成果物に残す）で、Linux は、音を鳴らす処理の中でメモリの確保も解放もしないことも確かめる。Linux は、メモリ検査（ASan と UBSan）を付けたビルドと、スレッドの検査（TSan）を付けたビルドでも `PluginMixTest`・`PluginPreviewTest`・`PluginJobTest`（JUCE の assert が 1 行も出ないことも。メモリ検査の方は、VST3 の本体を pluginval にも通す）、macOS はコンパイルの確認。`transcribe-parity.yml` は、Windows と Linux で `TranscribeTest`・`AnalyzeStem`・`PluginJobTest` をビルドして、(1) 採譜を Python と比べ、(2) 別の ONNX Runtime を先に読み込んだ場面でも同じ結果になることを確かめ、(3) 解析の全体（ステム → 結果のフォルダ）を Python と比べ、(4) 3 分のステムの所要時間を測り（1 分を超えたら落とす）、(5) プロセッサーの裏の解析（キットの差し替え、中止、途中で閉じる）を通す。採譜の後の段（パート分け〜キット）の一致は `analyze-parity.yml`。参照実装の側（`analysis/drumeval/extract.py`、`mixer.py` など）だけを変えたときは `engine-parity.yml` が同じ一致の検査をする。Linux でも、直した後のコードを pluginval（v1.0.4。仮の画面 `xvfb-run -a` の上で、画面の検査も含む）に通して、強さ 5 の 5 回と強さ 10 の 3 回が、全部 SUCCESS（2026-12-06、クラウドの Linux。ふつうのビルドの VST3）。メモリ検査を付けた VST3 の本体は、CI の Linux で毎回 pluginval に通す（上の「検査を付けたビルド」）。

**CI で pluginval を呼ぶときの注意**（2026-12-06）: `pluginval.exe` はウィンドウを持つアプリで、PowerShell は、そういうプログラムを `&` だけで呼ぶと、終わるのを待たず、終了コードも受け取らない。このため、2026-12-06 まで、CI の段は pluginval が途中で落ちても緑のままだった。キットのエンジンを入れてからの 14 回のうち 2 回、「Automation」の検査の途中で落ちていた（差し替えで解放した後のキットを、鳴っている音が読む。直した。`docs/phase0/結果/2026-12-06_段階3_ミキサーと個別出力.md` の 7）。いまの段は:

- 出力をパイプに通して終わるのを待ち、**終了コードが 0 で、出力に「SUCCESS」の行がある**ことの両方を確かめる。
- 最初に、無いプラグインを検査させて、この確かめ方が失敗を拾えることを確かめる。
- 乱数の種を変えて 5 回（`--random-seed`。前に落ちた 2 回の種と、毎回違う種で 3 回）。まれに落ちる不具合は、1 回では見逃す。
- 手元で同じ種を試すなら: `pluginval --strictness-level 5 --validate-in-process --random-seed 0xfced9d --validate <.vst3>`。PowerShell では、CI と同じように、後ろに `2>&1 | Tee-Object -FilePath log.txt | Out-Host` を付けて終わるのを待たせ、`$LASTEXITCODE` を見る（落ちた回は −1073741819 ＝ アクセス違反、通った回は 0 で、最後に「SUCCESS」の行が出る）。

### Standalone を起動する確かめ（CI の Windows）

CI の Windows のジョブは、成果物を上げた後に、Standalone の実行ファイルを、実際に起動する（`build.yml` の「Launch the Standalone」。2026-12-26 から）: ウィンドウが出る → 5 秒そのまま動く → ウィンドウを閉じる → 終了コード 0 → 設定ファイル（`%APPDATA%\DrumSamplerPlugin\DrumSamplerPlugin.settings`）に、プラグインの状態（`filterState`）が書かれている。2 回続ける（2 回目は、1 回目が書いた状態を読み戻して始まる）。最初に、すぐ終わるプログラムで、この確かめ方が失敗を拾えることを確かめる。確かめるのは、起動と終了だけ（音は、確かめていない。CI の計算機で、音の機器が開いたかは、分かっていない ＝ 設定ファイルの `audioSetup` は、利用者が機器を選んだときにだけ中身が入るので、空でも、どちらとも言えない）。Linux と macOS では、起動しない（Linux は、ウィンドウ マネージャーの無い仮の画面では、閉じる知らせが届かないことがある ＝ JUCE の X11 の部分の事情。クラウドの Linux のビルドでは、作業用の道具で、起動・状態の読み戻し・ステムの読み込みの途中で閉じる場面を、1 度確かめた ＝ `docs/plan/Phase1作業順.md` の進み具合）。

Standalone は、ウィンドウを閉じるとき（と、OS からの終了の求め）にだけ、プラグインの状態を設定ファイルに書いて、次の起動で読み戻す（JUCE の `StandaloneFilterWindow` の作り）。強制終了や、落ちたときは、書かない。同じファイルに、音の機器の設定と、ウィンドウの位置も入る。

## ライセンスの注意

- JUCE は AGPLv3 と商用ライセンスの二本立て。JUCE 8 の Starter（年 $20,000 まで）はスプラッシュ画面不要。販売前の条件は `docs/phase0/ライセンス一覧.md`。
- VST3 SDK は JUCE に同梱。JUCE 8.0.15 の同梱版は 3.8.0 で MIT。VST の名称・ロゴを使うなら Steinberg の商標ガイドラインに従う。
- ONNX Runtime は MIT。ビルドのときに、NuGet の公式パッケージ（Microsoft.ML.OnnxRuntime 1.31.0。160 MB）を取ってくる（`cmake/OnnxRuntime.cmake`。SHA-512 を確かめる。手元のものを使うなら `-DONNXRUNTIME_ROOT=<include と lib のあるフォルダ>`）。**公式の配布物は、利用状況を Microsoft に送る機能（テレメトリ）が既定で有効**（1.31.0 で確認）。このリポジトリでは初期化の前に切っている。製品では、テレメトリ無しで自前ビルドするかを販売前に決める（`docs/phase0/ライセンス一覧.md` の 6）。

## 次の段階

段階 2（解析の C++／ONNX への移植、裏のスレッド、進み具合の表示、途中で止める）は、クラウドと CI で確かめられる所まで済んだ（`docs/phase0/結果/2026-12-06_プラグインに解析を入れる.md`）。残るのは、Takahiro の PC（Windows）と実際の DAW での確認:

- 所要時間（v6 のモデルで、3 分の曲が 1 分以内か。v6 は、v5 と同じ大きさ）。
- 実際の DAW の中での動き（ファイルを選ぶ窓、画面に落とす操作、プロジェクトの保存と開き直し、他のプラグインと同時に使ったときの ONNX Runtime の読み込み）。

段階 3（エンジン: 種類ごとの EQ・コンプ・音量・定位、個別出力、ミックスの保存）も、クラウドと CI で確かめられる所まで済んだ（`docs/phase0/結果/2026-12-06_段階3_ミキサーと個別出力.md`）。段階 3 の判定は「pluginval、主要 DAW で動く」。pluginval は、まれに落ちていた原因（上の「pluginval」の節）を直した後、CI の Windows で、強さ 5 の 5 回と強さ 10 が通っている。残るのは、実際の DAW での確認（`docs/phase0/手元での評価の手順.md` の 8）:

- DAW が、個別の出力（Kick など）を有効にできるか。有効にして「個別出力」を入にすると、その種類がそこに出て、メインから抜けるか。
- オートメーション（音量、EQ のつまみ）で、音が段にならないか。
- プロジェクトの保存と開き直しで、ミックスと個別出力の入切が戻るか。
- 音を鳴らしながら、キットを続けて読み直す、DAW のサンプリング周波数やバッファの大きさを変える、で落ちないか（直した不具合の確かめ）。
- Windows の DAW の中での画面の見え方（字の大きさ、つまみ）。CI の成果物 `DrumSamplerPlugin-windows-screens` に、Windows で描いた PNG がある（配置は Linux と同じで、日本語は化けていない。カタカナが幅の狭い字で出る）。

バスコンプ、リバーブ、センドは、段階 3 には入れていない（Phase 2 の「エフェクトの当てはめ」と一緒に入れる。当てはめる先は、いまのチェーン ＝ `analysis/drumeval/mixer.py`）。

段階 4（UI の最小版: 3 つのタブ、元のステム／再現の聞き比べ、打点の手直し、MIDI の書き出し）も、クラウドと CI で確かめられる所まで済んだ（`docs/phase0/結果/2026-12-06_段階4_画面とプレビュー.md`）。段階 4 の判定は M1「ステムを落として 1 分以内にキットが鳴り、MIDI で DAW に渡せる」。残るのは、実際の DAW での確認（`docs/phase0/手元での評価の手順.md` の 9）:

- 「元のステム」と「再現」を、プラグインの中で聞き比べられるか（同じ位置で入れ替わるか、音が途切れないか）。
- 打点の手直し（押す、なぞる、ダブルクリックで足す、消す、元に戻す）が、DAW の中で効くか（Delete のキーが届くか）。
- MIDI を、画面から DAW のトラックへドラッグで渡せるか。そのテンポのプロジェクトの頭に置いて、打の位置がステムと重なるか。
- プロジェクトの保存と開き直しで、直した打点と元のステムが戻るか。
- v6 のモデルで、3 分の曲の解析が 1 分以内か。

次は、M1 の判定（上。採譜モデルは v6 で）と、Phase 1 の残り（M1 の受け入れ試験の中身、次の採譜モデル v7 の学習の準備）。順番は `docs/plan/Phase1作業順.md`。
