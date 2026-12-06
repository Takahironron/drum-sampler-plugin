// ドラムのステム 1 本 → 解析の結果のフォルダ（kit.json と WAV、hits.mid、analysis.json）。解析の全体を 1 回の呼び出しで通す。
//
//   読む（音声ファイル → モノラル）→ ② 採譜（ONNX Runtime）→ ③ パート分け → 打点の合わせ直し〜キット・強さ → 書き出し
//
// Python の `analysis/analyze_stem.py`（`drumeval.analyzer.analyze` → `save_analysis`）と同じ結果を出す
// （突き合わせる検査は analysis/pipeline_parity.py。確認用のプログラムは Tools/AnalyzeStem.cpp）。
// 各段の中身は Source/Analysis/（JUCE に依らない）。ここは、JUCE でファイルを読み、段をつなぐ所。
//
// 3 分の曲で数十秒かかる。裏のスレッドで呼ぶ（プラグインでは AnalysisJob）。オーディオスレッドからは呼ばない。
#pragma once

#include <juce_audio_formats/juce_audio_formats.h>

#include "Analysis/Transcriber.h"
#include "Analysis/Types.h"

#include <array>
#include <filesystem>
#include <functional>
#include <vector>

namespace drum
{
    /** モデルの json（.onnx と同じ名前の .json。対数メルの設定、種類、しきい値）を読む。Python の `drumeval.infer.load_meta` と同じ。 */
    bool readModelInfo (const juce::File& jsonFile, analysis::ModelInfo& info, juce::String& error);

    /** 解析できるステムの長さの上限（秒）。パート分けが、3 分のステムで 0.6〜0.8 GB のメモリを使う（長さに比例する）。 */
    constexpr double maxStemSeconds = 600.0;

    /** 音声ファイルを、モノラル（チャンネルの平均）の倍精度で読む。WAV と FLAC は、Python の `load_mono`（libsndfile）と同じ値になる
        （整数の形式は 2^(bit 数 − 1) で割るだけで、単精度を経由しない）。`maxSeconds` より長いファイルは、読まずに失敗にする。 */
    bool readMono (const juce::File& file, std::vector<double>& mono, int& sampleRate, juce::String& error, double maxSeconds = maxStemSeconds);

    /** juce::File → std::filesystem::path（Windows は UTF-16、ほかは UTF-8。日本語のパスをそのまま渡す）。空の File は空のパス。 */
    std::filesystem::path toStdPath (const juce::File& file);

    /** 解析の段（進み具合の表示用）。 */
    enum class AnalysisStage
    {
        reading = 0,  // 音声ファイルとモデルを読む
        transcribing, // ② 採譜
        separating,   // ③ パート分け（所要時間のほとんど）
        buildingKit,  // 打点の合わせ直し、切り出し、キット、強さ
        writing,      // 結果のフォルダに書く
    };

    /** 段の名前（「採譜」など。画面に出す用）。 */
    juce::String stageName (AnalysisStage stage);

    struct StemAnalysisRequest
    {
        juce::File stem;               // ドラムのステム（WAV、FLAC など）
        juce::File model;              // 採譜モデル（.onnx。同じ名前の .json が隣に要る）
        juce::File outputDir;          // 結果を書くフォルダ（無ければ作る）
        juce::File onnxRuntimeLibrary; // ONNX Runtime の共有ライブラリ。空なら、このコードの入っている実行ファイル（プラグインの本体）の隣
        int kitSize = 24;              // 種類ごとの代表音の数
        int numThreads = 0;            // 0 以下ならコアの数に合わせる
    };

    struct StemAnalysisResult
    {
        bool ok = false;
        bool cancelled = false; // `progress` が false を返して、途中で止めた
        juce::String error;     // 失敗の理由（ok でも cancelled でもないとき）
        juce::File kitFile;     // 書き出した kit.json（ok のとき）
        int sampleRate = 0;
        double seconds = 0.0;   // 解析した長さ
        int numDropped = 0;     // そのパートに音が無くて除いた打（採譜の誤検出）の数
        std::array<int, analysis::numCoarseClasses> hits {};      // 種類ごとの打の数
        std::array<int, analysis::numCoarseClasses> kitSounds {}; // 種類ごとのキットの音の数
        // 所要時間（秒）
        double readSeconds = 0.0, transcribeSeconds = 0.0, separationSeconds = 0.0, extractionSeconds = 0.0, writeSeconds = 0.0;
        double totalSeconds = 0.0;

        int numHits() const noexcept;
        int numKitSounds() const noexcept;
    };

    /** 進み具合の知らせ: いまの段と、全体の進み具合（0〜1）。false を返すと、途中で止める。解析のスレッドから呼ばれる。 */
    using StemAnalysisProgress = std::function<bool (AnalysisStage stage, double fraction)>;

    /** ステムを解析して、`request.outputDir` に結果を書く。例外は投げない（失敗は `error` に入る）。 */
    StemAnalysisResult analyzeStem (const StemAnalysisRequest& request, const StemAnalysisProgress& progress = {});
}
