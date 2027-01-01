# E-GMD で採譜モデルを学習する手順（Windows、RTX 3060 6 GB）

E-GMD（Expanded Groove MIDI Dataset）は Google Magenta が CC BY 4.0 で公開する、電子ドラム（Roland TD-17、43 キット）の演奏 444 時間の音声と MIDI。**配布物の MIDI と音は、ファイルごとに一定量ずれているものがある**（2026-12-18 に全部の 45,537 本で測った: 10 ms 以上が 18%、50 ms 以上が 3%、最大 245 ms。2.5 節で測って直す）。**MIDI のノート番号は、キットのパッドが鳴らす音に合わせて書き換えてあり、タンバリン（54）とカウベル（56）もある**（2 つのキットはハイハットの打が全部 54。`drumeval.egmd.EGMD_NOTE_MAP` で読む。2.5 節）。出典: https://magenta.tensorflow.org/datasets/e-gmd 、Callender, Hawthorne, Engel (2020) arXiv:2004.00188。ライセンスの整理は `ライセンス一覧.md` #1。

## 1. ダウンロードと展開（初回だけ、数時間）

- 全体（音声 + MIDI）: https://storage.googleapis.com/magentadata/datasets/e-gmd/v1.0.0/e-gmd-v1.0.0.zip （**zip 90 GB、展開後 132 GB**。展開中は両方あるので 230 GB ほど空けておく。展開が終わったら zip を消してよい）
- 置き場の例: `D:\data\e-gmd-v1.0.0\`（中に `e-gmd-v1.0.0.csv` と `drummer1\...` がある状態）。
- 7-Zip なら一部のドラマーだけ展開することもできる（例: `drummer1`〜`drummer3` だけで数十 GB）。CSV は必ず展開する。学習スクリプトは、音声と MIDI の両方があるトラックだけを使う。

### D ドライブだけで行う（C に空きが無い場合）

ブラウザの既定の保存先は C の「ダウンロード」なので使わず、PowerShell の `curl.exe`（Windows 10 以降に入っている）で D に直接落とす。途中で切れても同じコマンドで続きから再開できる（`-C -`）。

```
New-Item -ItemType Directory -Force D:\data | Out-Null
cd D:\data
curl.exe -L -C - -o e-gmd-v1.0.0.zip https://storage.googleapis.com/magentadata/datasets/e-gmd/v1.0.0/e-gmd-v1.0.0.zip
```

- 90 GB なので回線によっては数時間。PowerShell の窓は閉じずに置いておく。切れたら同じ 3 行目をもう一度実行する。
- 終わったらサイズを確かめる: `(Get-Item D:\data\e-gmd-v1.0.0.zip).Length / 1GB`（約 90 と出ればよい）。

展開も D の中で行う（Windows 10 以降の `tar` は zip を展開できる。`Expand-Archive` は大きな zip に時間がかかり C の一時領域を使うことがあるので使わない）。

```
cd D:\data
tar -xf e-gmd-v1.0.0.zip
dir D:\data\e-gmd-v1.0.0
```

- `e-gmd-v1.0.0.csv` と `drummer1` … が見えれば成功。見えずに `D:\data\e-gmd-v1.0.0\e-gmd-v1.0.0\...` のように一段深くなっていたら、`--egmd` にはその深い方のフォルダを渡す（CSV のあるフォルダ）。
- 展開が終わって中身を確かめたら `Remove-Item D:\data\e-gmd-v1.0.0.zip` で 90 GB を空けてよい。
- 7-Zip が入っていれば一部だけの展開もできる: `& "C:\Program Files\7-Zip\7z.exe" x e-gmd-v1.0.0.zip -oD:\data "e-gmd-v1.0.0\e-gmd-v1.0.0.csv" "e-gmd-v1.0.0\drummer1" "e-gmd-v1.0.0\drummer3"`。

pip のキャッシュと一時フォルダも C に作られるので、CUDA 版 PyTorch（約 2.5 GB）を入れる前に D に向ける（その PowerShell の窓の中だけ有効）。

```
$env:PIP_CACHE_DIR = "D:\data\pip-cache"
$env:TEMP = "D:\data\tmp"; $env:TMP = "D:\data\tmp"
New-Item -ItemType Directory -Force D:\data\tmp | Out-Null
```

学習のチェックポイントと ONNX はリポジトリの `analysis\models\` に書かれる（リポジトリは D にあるので C は使わない）。

## 2. CUDA 版の PyTorch を入れる（初回だけ）

リポジトリのフォルダの PowerShell で（`.venv` を有効にした状態）:

```
pip uninstall -y torch
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r analysis\requirements-ml.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

最後の行が `True` と `NVIDIA GeForce RTX 3060 Laptop GPU` を出せばよい。`cu126` で入らなければ https://pytorch.org/get-started/locally/ で Windows / pip / CUDA 12.x の行を選んでそのコマンドを使う。NVIDIA のドライバーは最新にしておく。

## 2.5. 正解の時刻のずれを測る（v6 から。初回だけ）

E-GMD の配布物では、正解の MIDI と音が、ファイルごとに一定量ずれているものがある。ずれは 1 本の中では一定で、演奏（同じ MIDI を 43 のキットで録ったもの）と録音のまとまり（キット 1〜44 と 51〜58）で決まる。キットでは決まらない。
ずれたままだと、モデルは数フレームずれたラベルで学習し（学習のラベルは 10 ms 刻み、打点の後 20 ms）、採点（許容 ±50 ms）は正しい検出を誤りと数える。
`egmd_offsets.py` がファイルごとのずれを測り、E-GMD のフォルダに `label_offsets.csv` を書く。学習（`train_transcriber.py`）と採点（`eval_egmd.py`）は、
この一覧があれば自動で使う（打点の時刻にずれを足す）。

```
python analysis\egmd_offsets.py D:\data\e-gmd-v1.0.0 --split test
python analysis\eval_egmd.py analysis\models\crnn_egmd_v5.onnx D:\data\e-gmd-v1.0.0 --split test --max-tracks 60 --no-label-offsets
python analysis\eval_egmd.py analysis\models\crnn_egmd_v5.onnx D:\data\e-gmd-v1.0.0 --split test --max-tracks 60
python analysis\egmd_offsets.py D:\data\e-gmd-v1.0.0
```

- 1 行目: まず test 分割だけ測る（数分〜十数分の見込み）。最後に、ずれの分布（10／20／30／50 ms 以上の割合）が出る。**この 1 行を貼ってもらえれば記録する。**
- 2・3 行目: v5 を、直す前の正解（これまでの数字）と直した正解で採点する。**2 つの M0-1 の差が、これまでの採点がずれで損をしていた分。** 両方の出力を貼ってもらえれば記録する。
- 4 行目: 全部（学習と検証も）を測る。残りは約 4 万本で、test 分割の 7〜8 倍の時間。途中で止めても、同じコマンドで続きから。`--workers 8` で速くなる。最後に、ずれの分布、向き（音が遅い／早い）、探す範囲（±250 ms）の端に当たった本数、ずれが演奏（元の MIDI）とキットのどちらで決まっているかが出る。測り終えた後に同じコマンドを走らせると、要約だけが出る。
- **結果（2026-11-17、test 分割の全部 5,271 本）**: ずれの絶対値の中央 1.7 ms、10 ms 以上 31%、20 ms 以上 18%、30 ms 以上 13%、50 ms 以上 9%、最大 241 ms（山がはっきりせず使わないもの 18 本）。**v5 の M0-1（test の 60 本）は、直す前の正解で 0.773、直した正解で 0.819**（キック 0.888 → 0.946、スネア 0.793 → 0.825、ハイハット 0.637 → 0.687）。`結果/2026-11-17_EGMD_testのずれの測定_と_v5の採点し直し.md`。
- `eval_egmd.py` は、曲ごとの平均の表の下に、**打をまとめた値**（全部の曲の打を足して数える。表の方は、打の無い曲を 1 と数えるので、タムやシンバルは高く出る）と、**正解のずれが 10 ms 以上の曲と 10 ms 未満の曲の M0-1** を出す（直した後も「10 ms 以上」の側だけ低ければ、直し方が合っていない疑い）。`--worst 10` で、M0-1 の低い曲をずれ・確かさ・キットと一緒に出す。
- **学習（3 節）は、学習と検証に使うトラックにずれを測っていないものがあると、始まらない**（「まだ測っていない」と出て止まる）。test 分割だけ測った状態では学習できない。4 行目を最後まで走らせる。
- 測り方: 音の立ち上がりの強さ（約 1.5 ms 刻み）と、打点の列の相互相関が最大になるずれ（±250 ms）。`analysis/drumeval/align.py`。山がはっきりしないファイル（sharpness 1.5 未満）は直さない。
  標本 67 本で、別の測り方（キックとスネアの打点から最も近い音の立ち上がりまでの差の中央値）と 66 本が 6 ms 以内に一致した。
- 直さずに学習・採点したいとき（比較用）は `--no-label-offsets`。v5 までのモデルと数字は、直していない。
- **結果（2026-12-18、全部の 45,537 本）**: 測れた 45,048 本で、ずれの絶対値の中央 1.0 ms、10 ms 以上 18%、20 ms 以上 11%、30 ms 以上 8%、50 ms 以上 3%、最大 245 ms（山がはっきりせず使わないもの 489 本。うち約 280 本は打が 5 つ未満で、測っていない）。test 分割は、ずれの大きいものが多い。`結果/2026-12-18_EGMD_全体のずれ_と_正解の確かめ.md`。
- **正解の時刻が確かでないものは、学習にも採点にも使わない**（2026-12-18 から。`drumeval.egmd.check_offsets`）。同じ演奏・同じ録音のまとまりの他のキットと突き合わせて、測れないもの、山がはっきりしないもの、探す範囲の端のもの、まとまりの中で値が割れているもの（打が同じ間隔で並ぶフィルで、キットによって選ぶ山が分かれる）、まとまりの中央値と 10 ms より食い違うものを外す。クラウドの標本で 2.2〜2.9%。4 行目のコマンドをもう一度走らせると、要約の最後の行に、外す本数と理由が出る（測り直さないので数秒）。学習（`train_transcriber.py`）は「正解の時刻が確かでないので使わない」、採点（`eval_egmd.py`）は「採点しない」と、本数を出す。
- **タンバリンとカウベルも正解に数える**（2026-12-18 から）。E-GMD の MIDI は、パッドが鳴らす音に合わせてノート番号を書き換えてある。Compact Lite (w/ Tambourine HH) と Dark Hybrid はハイハットの打を全部 54（タンバリン）で書き、Deep Daft は開いたハイハットを 54 で書く。5 つのキットは、タムのパッドの打を 56（カウベル）で書く。これまでの道具はどちらも読み捨てていたので、1,598 本でハイハットの正解が 1 打も無かった。`EGMD_NOTE_MAP` で、54 はハイハット、56 はシンバルに数える（論文の打の分け方に合わせた）。測り直しは要らない。
- **v5 の基準を、この 2 つの変更の後の正解で測り直した（2026-12-18）**: test の 58 本（60 本から、正解の時刻が確かでない 2 本を外した）で、曲ごとの平均の M0-1 0.819、打をまとめた値 0.892（キック 0.971、スネア 0.854、ハイハット 0.851）。2026-12-06 の 0.898 より下がったのは、v5 がタンバリンの打の 8 割以上を取りこぼすため（v1〜v5 は、この打を「ハイハットでない」と教わって学習した）。v6 はこの数字と比べる。
- **ずれは、ファイルの頭の打には、全部は当てはまらない**（2026-12-20 に、全部のデータで確かめて、正解の読み方を直した。`結果/2026-12-20_採譜v6_区分Aでの結果と頭の打の正解.md` の 4）: ずれがあるのは、最初の打が頭から 100 ms 以内にある演奏だけ。ファイルの最初の打は MIDI の時刻のまま鳴り、最初の打から約 100 ms より後の打が、ずれの通りに動いている。その間の打は、ずれの一部だけ動いている。`drumeval.egmd.track_hits`（学習と採点が使う）は、最初の打を動かさず、最初の打から 100 ms かけて、ずれを 0 から全部まで直線で足す（`drumeval.align.shifted_time`）。v6 までは、全部の打にずれを足した正解で学習した（頭の打の正解が、ずれの分だけ間違っていた。ずれが 10 ms 以上のファイルで 1 本あたり 1.4 打）。v7 から、直した正解で学習する（学習したモデルの `.json` に、`label_head_ramp_ms`: 100.0 が書かれる。v6 までの json には無い）。**学習の前に、やることは無い**（`label_offsets.csv` は、そのまま使える。調べた道具は `analysis\egmd_first_hits.py`）。

## 3. 学習

### v7（2026-12-23 に準備。2026-12-31 に、Takahiro の PC で学習した: 5.9 時間、学習の中の検証 0.932）

**いまの状態（2026-12-31）**: 学習、しきい値の選び直し、置き場、クラウドの標本での v6 との比べ、Python と C++ の一致は、済（`結果/2026-12-31_採譜v7_クラウドの標本での比べ.md`。v6 より良い。心配していた、オープンで刻む所の崩れと、余分なタムは、無い。クラッシュがハイハットとして出る打は、増えた ＝ シンバルのしきい値 0.6 が候補）。PC での採点も済（E-GMD の test 58 本で 0.956／0.933。区分 A では、ハイハットと余分なタムが良くなり、シンバルとスネアが減った ＝ `結果/2026-12-31_採譜v7_区分Aでの結果と入力の床.md`。減ったシンバルの多くは、v6 の余分な打だった、と読んだ ＝ `結果/2026-12-31_区分Aの数だけのファイルと曲の全体の解析.md`）。まだなのは、聞き比べ。下は、次のモデルを学習するときのために残す。

```
git pull
python analysis\fetch_stemgmd_single_hits.py
python analysis\train_transcriber.py --egmd D:\data\e-gmd-v1.0.0 --bleed-dir data\bleed_synth --augment v7 --log-scale 1e10 --sample-kits data\stemgmd_single_hits --sample-kit-holdout bluebird,brooklyn --out analysis\models\crnn_egmd_v7.onnx
```

- **1 行目の `git pull` を、必ず先に**: 2026-12-31 に、学習の道具の不具合を直した。重みの移動平均（EMA）が、途中のエポックで最良になると、GPU では、次のエポックの最初で、学習が止まる形だった（書き出しのときに、EMA を CPU に移して、戻していなかった。v6 までの学習では、たまたま、起きていない ＝ v6 は、最後の 16 エポック目で、EMA が、最良に 0.002 まで近づいていた）。GPU での確かめは、クラウドではできない（CPU で、重みを移さないことと、直す前と後で、同じ学習の重みが、同じになることを確かめた）。
- 2 行目（初回だけ、数分）: StemGMD（CC BY 4.0）の「1 打ずつの音」（生音のキット 10 種 × 9 パート × 強さ 10 段。zip 0.2 GB、展開して 1 GB）を、`data\stemgmd_single_hits\` に取ってくる。学習データにだけ使う（音を製品に入れない。コミットしない。`ライセンス一覧.md` の 4a）。にじみの合成音（`data\bleed_synth`）は、v6 のときに作ったものを、そのまま使う（無ければ、v6 の 1 行目で作る）。
- 3 行目が学習。v6 との違いは 5 つ（1〜3 は、区分 A のような「曲から分けたステム」に寄せるため。クラウドの小さい学習で、1 つずつ効き方を確かめて決めた。測ったことは `結果/2026-12-23_採譜v7の準備_圧縮した音と対数メルの床と生音のキット.md`。決めたことは、その 8 節）:
  1. **対数メルの床を 70 dB 下げる**（`--log-scale 1e10`）。v6 までの `log(1 + 1000 × パワー)` は、E-GMD の小さい音では、打の 7〜9 割が「ほぼパワーに比例する」区間に入っていて、音量で入力の桁が変わっていた。1e6（30 dB）では足りない: 最大値が −12 dBFS より小さい音で、ハイハットを落とす（同じ記録の 6.6）。1e8 と 1e10 は、種を変えて 2 回ずつ比べて、1e10 にした（E-GMD の中と、小さい音で上がる。弱くなる条件は、見つからなかった。16 bit の丸めの誤差が入力に出始めるので、これより下げない。同じ記録の 6.8）。**2026-12-23 の最初の版の手順には、`--log-scale 1e8` と書いてあった。1e10 が正しい**。
  2. **増強に、コンプ・リミッター・長い残響・広い音量を足す**（`--augment v7`）。最後に、最大値を −30〜+6 dBFS の中の値にそろえる。v6 は、圧縮して音量を上げた音で、大きく崩れる（生音の標本で 0.911 → 0.734）。
  3. **生音のキットで鳴らした区間を 3 割混ぜる**（`--sample-kits`。割合の既定が 0.3）。E-GMD の演奏（MIDI）を、1 打ずつの音で鳴らす。v6 は、生音のキットの音で、タムとキックを余分に出す。`--sample-kit-holdout bluebird,brooklyn` の 2 キットは、学習に使わない（この 2 キットで、「見ていないキット」での精度を測るため。下の `--sample-kit` の採点と、クラウドにある StemGMD の標本）。
  4. **頭の打の正解**（2.5 節の最後の項目。`git pull` してあれば自動。モデルの `.json` に `label_head_ramp_ms` が残る）。
  5. **エポックごとに、区間の位置と増強を引き直す**（不具合の直し。`git pull` してあれば自動。`.json` に `new_chunks_each_epoch` が残る）。v6 までの学習は、ワーカーにエポックの番号が届かず、最初のエポックと同じ 16,000 個の区間を、同じ増強のまま、16 回見ていた（同じ記録の 5）。直した後は、エポックの初めに、ワーカーの立ち上げと、生音のキットの読み込みの分（数十秒）だけ待つ。
- **`--augment` は、`v7` のまま**（道具には、`v7sep` ＝ 分離の道具のまねを足す試し、もある。2026-12-31。v7 の学習には、使わない。本番の v7 で、区分 A の a10 のように、金物の刻みがハイハットとして出る形が残ったら、次に試す候補。`結果/2026-12-31_シンバルの取りこぼし_クラウドの標本での測定.md` の 7）。
- 学習の最初に、次の行が出ることを確かめる: 「生音のキット: 8 種（detroit_garage、east_bay、…）を、区間の 0.3 に使う。使わないキット: bluebird、brooklyn」。ログ（`.log.txt`）の 1 行目に「増強 v7、対数メルの log_scale 1e+10、…、生音のキット 8 種 × 0.3」。
- **途中で止まったら**（PC の再起動、停電など。2026-12-31 から）: 3 行目と同じコマンドの終わりに、`--resume` を付けて、もう一度走らせる。最後に終わったエポックの次から続く（エポックの終わりごとに `analysis\models\crnn_egmd_v7.resume.pt` を書いてある。止まったエポックは、頭からやり直し。学習が終わると、このファイルは消える）。条件が違うと、始めずに、違う所が出る。付けずに始めたときも、途中の学習があれば、最初に知らせが出る（そのまま走らせると、最初からになる）。寝ている間に走らせるときは、Windows のスリープと、自動の再起動（Windows Update）が入らないようにしておく。
- **学習が走っている間（止まったら、`--resume` で最後まで終わるまで）は、このフォルダで `git pull` をしない**: Windows では、エポックごとに作り直すワーカーが、コードをファイルから読み直す ＝ 途中から、新しいコードの混ざった学習になる（Windows と同じ始め方 ＝ spawn で、確かめた）。してしまったときは、ログに「注意: 学習の途中で、道具のコードが変わった」が出る。
- それ以外の設定（8,000 本、16 エポック、GRU 160 × 2 層、EMA、合成音 15% など）は v6 と同じ。時間も、ほぼ同じ見込み（v6 は約 6 時間。増強と、1 打ずつの音で鳴らす処理は、1 区間あたり 10〜20 ms 増えるだけ ＝ クラウドの CPU で測った値。エポックの変わり目の待ちは、16 エポックで 10 分ほど。ワーカーごとに、キットの音が 0.2 GB ほどメモリに載る）。
- **寝ている間に、採点と置き場まで、続けて走らせるとき**（2026-12-31）: 上の 3 行目の代わりに、次のかたまりを、そのまま貼る。学習が最後まで終わったとき（続きから始めるためのファイル `crnn_egmd_v7.resume.pt` が、消えているとき）だけ、続きが走る ＝ 途中で止まった学習の、途中のモデルを、採点したり、置き場に置いたりしない（止まっていたら、`--resume` を付けて続きから。最後まで終わったら、下の「終わったら」の行を打つ）。PowerShell での動きは、クラウドでは試せていない（うまく続かなくても、学習したモデルは残る）。**2026-12-31 の朝の版は、終了コード（`$LASTEXITCODE`）が 0 のときだけ続ける書き方で、PC では、学習が最後まで終わったのに、続きが走らなかった**（道具は 0 を返す作りなので、Python が閉じるときの終了コードが、0 でなかった、と読んだ。値は、見ていない）＝ 終了コードでは、見ない。朝、画面に出た結果と、`data\results\v7_run_eval.md` を渡してもらえれば、読む。
  ```
  python analysis\train_transcriber.py --egmd D:\data\e-gmd-v1.0.0 --bleed-dir data\bleed_synth --augment v7 --log-scale 1e10 --sample-kits data\stemgmd_single_hits --sample-kit-holdout bluebird,brooklyn --out analysis\models\crnn_egmd_v7.onnx
  if ((Test-Path analysis\models\crnn_egmd_v7.onnx) -and -not (Test-Path analysis\models\crnn_egmd_v7.resume.pt)) {
    python analysis\eval_egmd.py analysis\models\crnn_egmd_v7.onnx D:\data\e-gmd-v1.0.0 --split validation --max-tracks 160 --write-thresholds
    python analysis\eval_egmd.py analysis\models\crnn_egmd_v7.onnx D:\data\e-gmd-v1.0.0 --split test --max-tracks 60 --by-kit --worst 10 --diagnose --sweep
    python analysis\eval_egmd.py analysis\models\crnn_egmd_v7.onnx D:\data\e-gmd-v1.0.0 --split test --max-tracks 60 --seconds 60 --sample-kit bluebird,brooklyn
    python analysis\eval_egmd.py analysis\models\crnn_egmd_v7.onnx D:\data\e-gmd-v1.0.0 --split test --max-tracks 60 --seconds 60 --sample-kit bluebird,brooklyn --squash
    python analysis\put_model.py crnn_egmd_v7
    python analysis\run_eval.py data\stems --model analysis\models\crnn_egmd_v7.onnx --parts nmfd --render --tag v7 --save-kit kit_v7 --out data\results\v7_run_eval.md
  }
  ```
- 終わったら、4 節と同じ手順（名前を `crnn_egmd_v7` に変える）:
  ```
  python analysis\eval_egmd.py analysis\models\crnn_egmd_v7.onnx D:\data\e-gmd-v1.0.0 --split validation --max-tracks 160 --write-thresholds
  python analysis\eval_egmd.py analysis\models\crnn_egmd_v7.onnx D:\data\e-gmd-v1.0.0 --split test --max-tracks 60 --by-kit --worst 10 --diagnose --sweep
  python analysis\eval_egmd.py analysis\models\crnn_egmd_v7.onnx D:\data\e-gmd-v1.0.0 --split test --max-tracks 60 --seconds 60 --sample-kit bluebird,brooklyn
  python analysis\eval_egmd.py analysis\models\crnn_egmd_v7.onnx D:\data\e-gmd-v1.0.0 --split test --max-tracks 60 --seconds 60 --sample-kit bluebird,brooklyn --squash
  python analysis\put_model.py crnn_egmd_v7
  python analysis\run_eval.py data\stems --model analysis\models\crnn_egmd_v7.onnx --parts nmfd --render --tag v7 --save-kit kit_v7 --out data\results\YYYY-MM-DD_v7.md
  ```
  3〜4 行目（2026-12-23 に足した選択肢）は、E-GMD の test の演奏（MIDI）を、学習に使っていない生音のキット（bluebird、brooklyn）で鳴らして採点する。正解は、MIDI の時刻そのもの。`--squash` は、圧縮して、最大値を 0 dBFS に上げてから採譜する（区分 A のステムに近い音）。**同じ 2 行を、v6（`analysis\models\crnn_egmd_v6.onnx`）でも走らせて、並べる**（クラウドの一部では、v6 は、演奏 28 本のときに 0.892 と 0.750 ＝ 2026-12-23。フォルダにある test の演奏が 44 本に増えた後は、0.874 と 0.743 ＝ 2026-12-27。**使う演奏が違えば、数は変わる ＝ v6 と v7 は、同じフォルダで、同じ打ち方で測って、並べる**）。
  比べる相手は v6（test の 58 本で、打をまとめた値 0.936、曲ごとの平均 0.887。区分 A は `--tag v6` の回）。**区分 A は、距離の平均だけで決めない**: まとめの「打をまとめた数」（スネアとキックの当たり）と、聞き比べ（`rerender_midi_v7.wav` と `rerender_midi_v6.wav` を、`original_cut.wav` と）で決める。
  **ハイハットの「余分」の数も、v6 と比べる**: クラウドで、標本に合成の伴奏を混ぜて、分離の道具で分け直した音では、試しのモデルのハイハットは、当たりも余分も増えた（余分が v6 の 1.3〜2.5 倍。同じ記録の 6.9）。余分なハイハットが気になるときは、学習し直す前に、しきい値を上げた回を足して、聞き比べる（最後の行に `--thresholds hihat=0.9 --tag v7h --save-kit kit_v7h` を付けて、もう 1 回）。
  **キックとタムの取り違えも、v6 と比べる**（2026-12-25）: v6 は、音の大きい、生音のキットのステムで、1 つの音を、キックとタムの両方として出すことがある（キックの位置に、元に無いタム。タムの位置に、元に無いキック）。区分 A の結果のまとめの「キックと同じ位置のタム」の行（打点だけで数える ＝ 正解が要らない）と、「MIDI にする打の、打をまとめた数」のタムの余分を、v6 の回（`--tag v6k`）と並べる。割合の高い曲は、キックの位置で、タムが鳴っているかを聞く（`結果/2026-12-25_打の強さの正しさ.md` の 16）。
  **オープンのハイハットも、v6 と比べる**（2026-12-25。クラウドでも測れる ＝ 置き場に置いた後なら、PC で打たなくてよい）: (1) オープンのハイハットの位置に、シンバルが出ていないか（`sweep_transcription.py` の表 2 の「オープンのハイハットの位置」の列。順は、ハイハットだけ／両方／シンバルだけ／無い。v6 は、StemGMD の 12 曲で 35／6／4／5。「両方」が多ければ、学習し直す前に、シンバルのしきい値を試す ＝ `--thresholds cymbal=0.7`）。(2) **オープンで刻む所が、崩れていないか**（続けて叩かれるオープンのハイハット。同じ列の、かっこの中）。ふつうの標本には、この打が、ほとんど無いので、E-GMD の test の、オープンで刻む 4 つの演奏 × 3 キットを取って、測る:
  ```
  python analysis\fetch_egmd_sample.py --ids drummer8/session1/8,drummer7/session3/132,drummer7/session3/133,drummer9/session1/7 --kits "Acoustic Kit,Classic Rock,Jazz Funk" --out data\egmd_openhat_src --stems-out data\egmd_openhat
  python analysis\sweep_transcription.py analysis\models\crnn_egmd_v7.onnx data\egmd_openhat --conditions gain:0,peak:-15,squash:0 --out data\results\YYYY-MM-DD_v7_openhat.md
  ```
  v6 は、174 打のうち、ハイハットだけが、そのままの音で 163（163／1／0／10）、圧縮して音量を上げた音（表の「圧縮して、最大値を 0 dBFS に」の行）で 54（54／8／23／89 ＝ v6 は、圧縮した音で、ここが崩れる）。v7 は、どちらでも、ハイハットが出ることを期待する。クラウドで、v7 の条件で試しに学習した小さいモデルは、6〜31 だったが、これは、小さい学習に使ったデータに、この叩き方が無かったため（足して学習すると、出る。v7 の増強のせいではない ＝ v7 の条件は、変えていない。`結果/2026-12-25_パート分けの調べ_打の音の行き先と直せる範囲.md` の 12 節）。**本物の v7 で、ここが崩れていたら、v7 を使う前に、知らせてください。**
  **クラッシュの取りこぼしと、ハイハットとの取り違えも、v6 と比べる**（2026-12-31。クラウドで測る ＝ 置き場に置いた後なら、PC で打たなくてよい）: 正解のクラッシュ系の打の位置に、採譜が、シンバル／ハイハットだけ／どちらも無い、のどれを出したか（`sweep_transcription.py` の表 2 の最後の列、`run_eval.py` のまとめの行）。標本は、E-GMD の test の演奏を、学習に使っていない生音のキットで鳴らした、クラッシュの多い 36 曲（`data/egmd_crash`。作り方は `評価用ステム一覧.md`）と、それを分け直したステム。v6 は、190 打のうち、きれいな音で 158／3／29、圧縮して音量を上げた音で 84／2／104、分け直したステムで 58／41／91、それを圧縮した音で 49／19／122。クラウドで、v7 の条件で試しに学習した小さいモデルは、分け直したステムで、「どちらも無い」が減るかわりに、「ハイハットだけ」が 1.5〜2.6 倍に増えた（`結果/2026-12-31_シンバルの取りこぼし_クラウドの標本での測定.md`。**シンバルを正しく拾うほど、MIDI だけの距離は悪くなりうる** ＝ 距離が v6 より悪くても、それだけで退けない。同じ記録の 9.1）＝ 本物の v7 でも、**「ハイハットだけ」が、v6 より増えていないか**を見る（区分 A の a10 の「一番伸びのあるシンバルが、ハイハットとして分離されている」と、同じ形）。
  **置き場に置いた後の、クラウドでの v6 との比べは、1 つのコマンドにまとめてある**（2026-12-27。`analysis/model_report.py`。PC で打たなくてよい ＝ `put_model.py` で置いたら、知らせてください）: この節の、クラウドで測れる数（上の、オープンのハイハットの (1) と (2)、下の段落の、生音の標本・分け直したステム・製品の経路の数、3〜4 行目と同じ、生音のキットで鳴らした採点）を、まとめて走らせて、どの数にも、v6 の数を、かっこの中に並べた、1 つの表（作業フォルダの `report.md`）にする:
  ```
  python analysis/model_report.py <置き場>/crnn_egmd_v6.onnx --work data/results/model_report_v6 --egmd <E-GMD のフォルダ>
  python analysis/model_report.py <置き場>/crnn_egmd_v7.onnx --work data/results/model_report_v7 --baseline data/results/model_report_v6 --egmd <E-GMD のフォルダ>
  ```
  v6 では、走らせてあり（クラウドの 4 コアで、17 分ほど。ほとんどが、製品の経路の 2 つ）、表の数は、この節と、これまでの記録の v6 の数と、合った（`結果/2026-12-27_採譜モデルの比べ_v6の表.md` ＝ 突き合わせと、v6 の表そのもの）。**v7 を測るときは、v6 も、そのときの標本と、そのときの E-GMD のフォルダで、走らせ直す**（作業フォルダは、コミットしない。標本や、E-GMD のフォルダの中身が、相手と違えば、表の頭に出る ＝ その行は、比べない）。表は、クラウドの標本での数で、区分 A の結果と、聞き比べの代わりには、ならない（上の最後の行の `run_eval.py data\stems …` と、聞き比べは、PC で）。
  置き場に置いた後は、クラウドで、生音の標本（見ていないキットの曲、圧縮した音）と、分け直したステム（`analysis/make_separated_stems.py` で作った音。v6 と、同じ音で比べる）も測る。StemGMD の標本（`run_eval.py data/stemgmd_stems … --parts nmfd`）では、タムの余分（v6 は、12 曲で 36 打。正解のタムは 1 打）、キックの「強さの外れた打」（v6 は 36／19／729）、「キックと同じ位置のタム」（v6 は 34／36）を、v6 と比べる（同じ記録の 12）。分け直したステムでも、「強さの外れた打」を比べる（`python analysis/make_separated_stems.py data/stemgmd_stems data/sep/stemgmd_master --master --no-separate` で、本当のパート別の音を足してから、`run_eval.py data/sep/stemgmd_master … --parts nmfd`。v6 は、12 曲で、キック 75／23／723、スネア 26／15／483、ハイハット 480／284／911。スネアとハイハットは、比べた打の数も見る ＝ 当たりが増えると、弱い打が入って、割合は上がりうる。同じ記録の 17）。
- **プラグインで v7 を使う前に、Python と C++ の解析の全体が、v7 でも一致することを確かめる**（2026-12-27。`analysis/pipeline_parity.py real`）: CI の一致の検査が通すのは、合成音で学習した小さいモデルと、合成のステムだけ。v6 は、クラウドの標本の 122 本で、Python と C++ の結果が、全部一致した（`結果/2026-12-27_本物のモデルでの一致と解析の時間.md`）。v7 は、対数メルの式の中の定数（json の `log_scale`）が変わるので、あらためて通す。**置き場に置いた後なら、クラウドで走らせる**（PC で打たなくてよい）。PC でやるなら（区分 A のステムで。手元でビルドした `AnalyzeStem.exe` が要る）:
  ```
  python analysis\pipeline_parity.py real data\results\parity_v7 --tool build\AnalyzeStem_artefacts\Release\AnalyzeStem.exe --model analysis\models\crnn_egmd_v7.onnx --stems-dir data\stems
  ```
  最後の行が「…: 一致」で、終了コードが 0 なら、よい（「不一致」のときは、食い違ったステムの分が、作業フォルダに残る ＝ 行ごとに、何が違ったかが出るので、貼ってください）。
- **v7 のモデルは、2026-12-23 より前にビルドしたプラグインでは、正しく動かない**（古いプラグインは、json の `features.log_scale` を読まないので、対数メルが合わない。エラーにもならない）。DAW で v7 を選ぶ前に、`git pull` して、プラグインをビルドし直す。Python の道具は、`git pull` だけでよい。v6 は、新しいプラグインでも、今まで通りに動く。

### v6（製品に入れるモデル。2026-11-16 から）

```
python analysis\make_bleed_set.py data\bleed_synth --minutes 60
python analysis\train_transcriber.py --egmd D:\data\e-gmd-v1.0.0 --bleed-dir data\bleed_synth --out analysis\models\crnn_egmd_v6.onnx
```

- v5 との違いは 3 つ: (1) **正解の時刻のずれを直す**（2.5 節の `label_offsets.csv` があれば自動。学習の最初に「正解の時刻のずれの補正: 学習と検証の N 本のうち M 本を 5 ms 以上直す」と出る。2.5 節の 4 行目が終わっていないと、「まだ測っていない」と出て止まる。正解の時刻が確かでないものは使わない。「正解の時刻が確かでないので使わない: train と検証の分割の N 本」と出る）、
  (2) **タンバリンとカウベルも正解に数える**（2.5 節。ハイハットの正解が無かった 1,598 本に、ハイハットの正解が入る）、
  (3) **にじみを自作の合成音にする**（`make_bleed_set.py`。ベース・撥弦・鍵盤・パッド・リード・声の母音と子音を合成する。音声の素材も既存の曲の MIDI も使わない。60 分ぶんで 1 分ほど）。
  どれも権利の明確な材料だけなので、**v6 は製品に入れられる**（E-GMD は CC BY 4.0。出典の表示が要る）。モデルの `.json` に、にじみのフォルダ、ずれを直した本数、使わなかった本数（`label_offsets_excluded`）、ノートの読み方（`egmd_note_map`）が残る。
- それ以外の設定（8,000 本、16 エポック、GRU 160 × 2 層、EMA など）は v5 と同じ。7〜10 時間（夜に回す）。
- 終わったら、4 節の 3 行（検証の分割でしきい値を選んで書く → test → v5 にも検証で選んだしきい値を当てる）と、区分 A（`run_eval.py … --model analysis\models\crnn_egmd_v6.onnx --parts nmfd --render --tag v6`）で v5 と比べる。
  v5 はにじみに区分 A そのもののステムを使っていたので、区分 A では v5 が有利な条件だった。v6 が区分 A で下がるなら、にじみの材料の差（Slakh などの CC BY の音を足すかは `ライセンス一覧.md` #15）。

### v5 まで（評価用）


```
python analysis\train_transcriber.py --egmd D:\data\e-gmd-v1.0.0 --bleed-dir data\stems --out analysis\models\crnn_egmd_v5.onnx
```

- 既定（v5 から）: 学習トラック 8,000 本（乱数で選ぶ。キットが散る）、1 本から 8 秒の区間を 2 つ、バッチ 8、64 メル帯域・周波数方向の縮小 2 回、対数メルの時間差分のチャンネル、GRU 160 × 2 層、重みの移動平均（EMA 0.999。生と EMA の良い方を残す）、OneCycle、16 エポック、合成音の混ぜ込み 15%、検証 160 本、ワーカー 4。1 エポック 2,000 ステップ（約 25〜40 分、16 エポックで 7〜10 時間。夜に回す）。種類ごとのしきい値（0.3〜0.95。v6 までは 0.3〜0.8）を検証で選んで ONNX の設定に保存する。
- 時間を短くするなら `--max-tracks 4000`（v2 と同じ量、約 4 時間）。
- これまで（E-GMD test の M0-1）: v1 0.70、v2 0.74、v3 0.715（96 メル・縮小 1 回は効かなかった）、v4 0.773（時間差分のチャンネル、種類別しきい値、8,000 本。検証は 0.846）。v5 は EMA・2 層・重み・検証 160 本で 0.773（検証は 0.868）。**どれも直さない正解での数字**。v5 は、直した正解では 0.819（2026-11-17）。v6 からは直した正解で測る（2026-12-18 から、タンバリンとカウベルも正解に数え、正解の時刻が確かでない曲は外す。2.5 節）。**v6（2026-12-19）は、test の 58 本で、曲ごとの平均 0.887、打をまとめた値 0.936**（同じ正解での v5 は 0.819／0.892。検証は、曲ごとの平均 0.903、打をまとめた値 0.921）。`結果/2026-12-19_採譜v6_EGMDでの結果.md`。
- 診断: `python analysis\eval_egmd.py <model> D:\data\e-gmd-v1.0.0 --split test --max-tracks 60 --diagnose --sweep` で、取りこぼし（小さい打か、キック・スネアと同時の打か）と誤検出（他の種類との混同か）の内訳、しきい値 0.3〜0.95 の F が出る。`--min-velocity 40` で velocity 40 未満の打（ゴーストノート）を除いた F 値。
- エポックごとの検証の結果は `analysis\models\crnn_egmd_v5.log.txt` に残る（これを貼ればよい）。
- `--bleed-dir data\stems` は、区分 A のドラム以外のステム（ギター・ベース・ピアノ・ボーカル・その他）を「分離の残り」として混ぜる増強。ドラム系の名前のファイルは自動で除く。**CD 曲のステムを混ぜたモデルは評価用に限る**（製品のモデルは権利の明確な音だけで作る。R3）。
- 毎エポック、validation 分割 40 本 × 30 秒で種類ごとの F 値を出し、しきい値 0.3／0.4／0.5 のうち M0-1 が最も高いものを記録する。最良のエポックの ONNX が `--out` に残る（チェックポイントは `.pt`）。
- 時間の目安: 特徴量の計算が CPU なので、1 エポック 5〜15 分程度（ワーカー 2）。`--workers 4` で速くなることがある。DataLoader で止まるときは `--workers 0`。
- 学習データを増やすなら `--max-tracks 0`（全部。学習の分割は約 34,500 本で、1 エポックのステップが既定の 4 倍強になる。`--epochs 4` にすると、既定（8,000 本 × 16 エポック）とほぼ同じ計算量）、区間を増やすなら `--chunks-per-track 4`。
- メモリ: GRU 96 とバッチ 8 × 8 秒なら VRAM 1 GB 未満。`--batch 16 --hidden 128` でも 6 GB に収まる。

## 4. 評価

E-GMD の test 分割（正解は MIDI なので本当の F 値。ただし電子ドラムの音に対して）:

```
python analysis\eval_egmd.py analysis\models\crnn_egmd_v6.onnx D:\data\e-gmd-v1.0.0 --split validation --max-tracks 160 --write-thresholds
python analysis\eval_egmd.py analysis\models\crnn_egmd_v6.onnx D:\data\e-gmd-v1.0.0 --split test --max-tracks 60 --by-kit --worst 10 --diagnose --sweep
python analysis\eval_egmd.py analysis\models\crnn_egmd_v5.onnx D:\data\e-gmd-v1.0.0 --split validation --max-tracks 160 --sweep
```

- 1 行目（数分）: しきい値を選んで、モデルの設定（`.json` の `thresholds`）に書く。**しきい値は検証の分割で選ぶ**（test で選ぶと、test の数字が甘くなる。`--write-thresholds` は test の分割では止まる）。選び方は、種類ごとに、打をまとめた F が最も高い値（0.3〜0.95。学習は打のあるコマに 4〜8 倍の重みを掛けるので、良いしきい値は高い側に来る。v6 は 0.8 までの候補だと上限に当たった）。学習が選んだ値は、曲ごとの平均で選ぶので適合率の側に寄る（`結果/2026-12-06_EGMD_v5の基準_直した正解での内訳.md` の 4 節）。その値は `.json` の `thresholds_trained` に残る（戻すときは、その値を `thresholds` に書き戻す）。Python もプラグイン（C++）も `thresholds` を読むので、学習し直さずに替わる。
- 2 行目が本番の数字（1 行目で書いたしきい値で測る）。**「打をまとめた値」を主に見る**（全部の曲の打を足して数える）。上の表（曲ごとの平均）は、その種類の打が無い曲を 0 か 1 と数えるので、フィルのような短い曲に引かれる。v5 の基準は、曲ごとの平均で M0-1 0.819、打をまとめた値で 0.898（キック 0.971、スネア 0.855、ハイハット 0.868。`結果/2026-12-06_EGMD_v5の基準_直した正解での内訳.md`）。**この数字は 2026-12-18 の変更（正解の時刻が確かでない曲を外す、タンバリンをハイハットの正解に数える）の前のもの。新しい正解で測り直した v5 は、曲ごとの平均 0.819、打をまとめた値 0.892（キック 0.971、スネア 0.854、ハイハット 0.851。58 本。`結果/2026-12-18_EGMD_全体のずれ_と_正解の確かめ.md` の 9 節）。v6 は、曲ごとの平均 0.887、打をまとめた値 0.936（キック 0.978、スネア 0.875、ハイハット 0.955。`結果/2026-12-19_採譜v6_EGMDでの結果.md`）。これからのモデルは v6 と比べる。**
- `--by-kit` でキットごとの M0-1、`--worst 10` で低い曲（ずれ・確かさ・キットつき）、`--diagnose` で取りこぼしと誤検出の内訳、`--sweep` でしきい値ごとの F（曲ごとの平均と、打をまとめた値）。
- 3 行目は、比べ方をそろえるためのもの（v5 の `.json` は書き換えない）。v5 の基準（0.892）は、学習で選んだしきい値での数字。v5 にも検証の分割で選んだしきい値を当てた数字を出して、「モデルの差」と「しきい値の選び方の差」を分ける。ある種類の F は、その種類のしきい値だけで決まる（打は種類ごとに別に拾う）ので、どちらの組み合わせの数字も、test の `--sweep` の表から読める。

製品に入れるモデル（v6 から）は、しきい値を書いた後、モデルの置き場（非公開のリポジトリ `Takahironron/drum-sampler-models`）に置く（2026-12-19 から）:

```
python analysis\put_model.py crnn_egmd_v6
```

- `analysis\models\` の `.onnx`・`.json`・`.best.pt`・`.log.txt` を、置き場のクローン（隣のフォルダ `..\drum-sampler-models`。無ければ、最初にクローンする。非公開なので、GitHub のサインインを求められる）に写して、コミットして push する。モデルの設定（学習の材料、しきい値）も画面に出す。
- しきい値を選び直したら、もう一度走らせる（PC とクラウドで、同じ設定を使うため）。
- **このリポジトリは公開なので、学習したモデルをここにはコミットしない**（`analysis\models\` は、`crnn_synth_v0` のほかは全部 `.gitignore` で外してある）。評価用に限るモデル（v1〜v5、`crnn_ft_*`）は、置き場にも置かない（道具が断る）。
- クラウドのセッションでは、置き場のリポジトリをセッションにつないで、クローンの中のファイルを `--model` で直接指す。

区分 A の実ステム（疑似正解に対する目安）:

```
python analysis\run_eval.py data\stems --model analysis\models\crnn_egmd_v5.onnx --render --out data\results\YYYY-MM-DD_egmd_v5.md
```

出てきた数字（E-GMD test の M0-1、区分 A の M0-1）を貼ってもらえれば、`docs/phase0/結果/` に記録する。M0-1 の目安は 0.85（曲ごとの平均で決めた目安。2026-12-18 の正解で、v5 は曲ごとの平均 0.819、打をまとめた値 0.892。v6 は 0.887 と 0.936）。

## 5. 実ステムへの微調整（疑似ラベル、leave-one-out）

> **2026-11-15 の注意**: 疑似正解はキックを約 3 倍に数え過ぎていた（`結果/2026-11-15_初期値との混合_と_疑似正解の数え過ぎ.md`）。それより前に作った `crnn_ft_v5_*`、`crnn_ft_v5m_*` は、数え過ぎたラベルを学んでいる（キックを余分に出す）。打点の拾い方は作り直したので、微調整をやり直すときは `git pull` の後に下の 1 行目（`run_eval.py`）を走らせて `hits_pseudo.csv` を書き直してから行う。下の「区分 A の疑似正解 0.56」などの F 値も、数え過ぎた疑似正解に対する数字。`--mix-init` は試した結果、採らない（利得も悪化も半分になるだけ）。

E-GMD で学習したモデルは、CD 曲の分離済みステムでは取りこぼしが多い（E-GMD の検証 0.87 → 区分 A の疑似正解 0.56）。
区分 A の疑似正解（`run_eval.py` が各曲のフォルダに書く `hits_pseudo.csv`。分離ツールのパート別ステムの打点検出）で短く学習し直し、
実ステムに合わせる。正直に測るため、**曲ごとに「その曲以外の 9 曲で学習 → その曲で測る」**（leave-one-out）を繰り返す。

```
python analysis\run_eval.py data\stems --model analysis\models\crnn_egmd_v5.onnx --parts nmfd-oracle --out data\results\YYYY-MM-DD_nmfd_oracle.md
python analysis\train_transcriber.py --finetune-stems data\stems --init-from analysis\models\crnn_egmd_v5.pt --holdout all --egmd D:\data\e-gmd-v1.0.0 --out analysis\models\crnn_ft_v5.onnx
python analysis\run_eval.py data\stems --model "analysis\models\crnn_ft_v5_{id}.onnx" --parts nmfd --render --out data\results\YYYY-MM-DD_ft_nmfd.md
```

- 1 行目は、`hits_pseudo.csv` を最新の形式（先頭のコメント行に評価の開始位置・区間の長さ・ラベルのあるパート）で書き直すため。どの `run_eval.py` の実行でも書き直される（古い形式でも動くが、区間の決め方を `run_eval.py` と揃えるため）。
- 2 行目が微調整。曲ごとに `crnn_ft_v5_<曲ID>.onnx`（と `.json`、`.pt`）、前後の表 `crnn_ft_v5_loo.md`、ログ `crnn_ft_v5.log.txt` が `analysis\models\` にできる。**`crnn_ft_v5_loo.md` を貼ってもらえれば記録する。**
  - 既定: 6 エポック、学習率 1e-4、EMA なし、1 曲から 8 秒の区間を 40、E-GMD の train から 200 本（× 2 区間）を混ぜる（E-GMD を忘れないため。`--egmd` を省けば実ステムだけ）。E-GMD の validation 40 本 × 30 秒で忘れ具合も出す。
  - 「前」と「後」のしきい値は、どちらも学習した 9 曲で種類ごとに選ぶ（評価曲は見ない）。前の数字は `run_eval.py` の表（v5 の ONNX のしきい値）と少し違う。
  - パートの無い種類（タムのステムが無い曲のタム）は正解が無いので損失から外す。
  - 時間の目安: 1 曲あたり数分（GPU）、10 曲で 1 時間前後。`--holdout a01` のように 1 曲だけでも試せる。`--holdout` を省くと 10 曲全部で学習し、`crnn_ft_v5.onnx` 1 つと当てはまりの表 `crnn_ft_v5_fit.md` を書く（汎化の目安にはならない。M0-2 の聞き比べ用）。
  - 過剰適応（学習した曲に寄り過ぎて、初期値が良かった曲が悪くなる。2026-11-13 の a06）には `--mix-init 0.5`: 微調整の後に初期値の重みを半々で混ぜる（robust fine-tuning）。E-GMD の忘れが大きければ `--max-tracks 600` で混ぜ込みを増やす。
  - 表には「前（初期値のしきい値）」（run_eval.py の表と同じ条件）と、E-GMD の検証を初期値のしきい値で測った列も出る（しきい値の違いと忘れ具合を分けて見る）。
  - `--init-from` は `train_egmd` のチェックポイント。v5 までの `.pt` は最終エポックの重み（ONNX は最良エポック）。v6 からは最良エポックが `.best.pt` にも残るので、そちらを渡す。
- 3 行目は、曲ごとの微調整モデルで製品の経路（NMFD）を測る。推論の間引きは学習と同じ多相フィルタ（2026-11-13 から。それ以前の表とは数字が少し変わる）。`{id}` が曲 ID に置き換わる（PowerShell では引用符で囲む）。表の「推定」の列に `crnn_ft_v5_a01` のように出る。
- **CD 曲のステムで学習したモデルは評価用に限る**（製品のモデルは権利の明確な音だけで作る。R3）。区分 B（正解 MIDI 付き）が揃えば、同じ仕組みで本当の正解でも学習できる。

## 6. うまくいかないとき

- `CUDA out of memory` → `--batch 4` か `--hidden 64`。
- 学習が始まらない／ワーカーで止まる → `--workers 0`。
- 検証の F が上がらない → まず `--no-augment` で増強を切って比べる。増強が強すぎる場合は `drumeval/egmd.py` の `augment` の確率を下げる。
- E-GMD の CSV が見つからない → `--egmd` に渡すフォルダに `e-gmd-v1.0.0.csv` があるか確かめる。
