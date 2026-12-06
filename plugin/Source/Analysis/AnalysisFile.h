// 解析の結果をフォルダに書く: キット（`kit.json` と WAV）、打点（`hits.mid`）、まとめ（`analysis.json`）。
// Python の `drumeval.analyzer.save_analysis` と同じ形（`analysis/analyze_stem.py` の出力フォルダと同じ）。
// プラグインは、このフォルダの `kit.json` を読んで鳴らす。JUCE に依らない。ファイル入出力なので、オーディオスレッドからは呼ばない。
#pragma once

#include "Analyzer.h"

#include <filesystem>
#include <string>

namespace drum::analysis
{
    struct AnalysisFileInfo
    {
        std::string modelName; // 採譜モデルのファイル名（`analysis.json` に書く。無ければ空）
        double offsetSec = 0.0; // 解析した区間が、ファイルの先頭から何秒目に始まるか（MIDI の時刻に足す）
        double transcriptionSeconds = 0.0; // 採譜の所要時間（`analysis.json` に書く）
    };

    /** `dir` に `kit.json`・WAV・`hits.mid`・`analysis.json` を書く（フォルダが無ければ作る）。失敗したら false と理由。 */
    bool saveAnalysis (const Analysis& analysis, const std::filesystem::path& dir, const AnalysisFileInfo& info, std::string& error);
}
