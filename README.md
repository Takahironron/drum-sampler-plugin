# drum-sampler-plugin

ドラムのステムからキットを自動で組み、エフェクト込みで再現し、基準パターンから曲の展開（Intro／Verse／Chorus など）を生成するドラム音源プラグイン（JUCE / VST3）。

Phase 0（技術検証）は M0 判定「続ける」で終わり（[`docs/phase0/M0判定.md`](docs/phase0/M0判定.md)）、現在は Phase 1（MVP）です。計画書は [`docs/plan/ドラム音源プラグイン開発計画.md`](docs/plan/ドラム音源プラグイン開発計画.md)、Phase 1 の作業順は [`docs/plan/Phase1作業順.md`](docs/plan/Phase1作業順.md)、Claude Code 向けの説明は [`CLAUDE.md`](CLAUDE.md) にあります。

## 構成

```
CLAUDE.md                     Claude Code が最初に読む説明（仕様・計画の要点・作業ルール）
docs/plan/                    開発計画、Phase 0 と Phase 1 の作業順と進み具合
docs/phase0/                  Phase 0 からの記録（ライセンス一覧、評価用ステム一覧、M0 の判定、評価の結果、手元での手順）
docs/research/                既存製品の比較 Excel
analysis/                     Python の解析の参照実装、採点スクリプト（F 値、STFT 距離）、C++ との一致の検査
plugin/                       JUCE のプラグイン（CMake、VST3／Standalone）。ステムを解析してキットを作り、MIDI で鳴らす。
                              種類ごとのミキサー（EQ・コンプ）と個別出力
.github/workflows/            ビルドと pluginval、Python と C++ の一致の検査、解析の回帰テスト、採点スクリプトのテスト
scripts/build_feature_matrix.py  機能比較 Excel の生成スクリプト
data/                         評価用ステム（コミットしない）
```

## ローカルの Claude Code で作業を始める

1. Claude Code を入れる（未導入の場合）。

   ```
   npm install -g @anthropic-ai/claude-code
   ```

2. リポジトリをクローンして、そのフォルダで `claude` を起動する。

   ```
   git clone https://github.com/Takahironron/drum-sampler-plugin.git
   cd drum-sampler-plugin
   claude
   ```

   `CLAUDE.md` は起動時に自動で読み込まれます。

3. 最初に次のように頼む。

   ```
   CLAUDE.md と docs/plan/Phase1作業順.md を読んで、次にやる作業を提案して。
   ```

## 必要になる道具（目安）

- Python 3.10 以上（`analysis/requirements.txt`。採譜モデルの学習には PyTorch。手順は `docs/phase0/手元での評価の手順.md`）
- CMake と Visual Studio 2022（C++ のデスクトップ開発）。JUCE と ONNX Runtime は、CMake が取ってくる（`plugin/README.md`）
- pluginval
- 評価用のドラムのステム（リポジトリの外、または `data/` に置く。`data/` はコミットされません）
