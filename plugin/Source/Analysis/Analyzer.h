// 解析の全体（計画書のモジュール `Analyzer`）: ドラムのステム 1 本と打点 → キットと、合わせ直した打点（時刻・種類・強さ）。
// Python の参照実装 `analysis/drumeval/analyzer.py` の `analyze (x, sr, hits=...)` の C++ 版。
//
//   ③ パート分け          打点で縛った NMFD（Nmfd.h）。タムの打が 4 つ以上あればタムのパートも作る
//   （打点の合わせ直し）   各打の時刻を、そのパートの音の立ち上がりに合わせ直す（Extract.h）
//   （音の無い打を除く）   そのパートに音の無い打（採譜の誤検出）を除く
//   ④ 一打の切り出し      同じ種類の前後に打の無い打を、次の同じ種類の打の手前まで切り出す
//   ⑤ キット              種類ごとに、音量の順に区分に分け、各区分から普通の音を 1 つずつ（分離の確からしさの低い打からは取らない）
//   （強さ）              各打の音量を、種類ごとの範囲（`KitPart::levelRange`）で MIDI の強さ 1〜127 に直す
//
// 打点（② 採譜）は、呼び出し側が `Transcriber`（ONNX Runtime）で出して渡す。
// 返り値の `hits` と `kit` があれば、MIDI だけで元に近い音を鳴らせる（プラグインの `SampleEngine`、Python の `render_midi`）。
//
// Python と同じ結果を出す（倍精度。差は丸めの分だけ）。突き合わせる検査は analysis/analyze_parity.py。変えるときは両方を変える。
// JUCE に依らない（標準ライブラリだけ）。裏のスレッドで動かす。オーディオスレッドからは呼ばない。
#pragma once

#include "Extract.h"
#include "Nmfd.h"

#include <optional>
#include <vector>

namespace drum::analysis
{
    struct AnalysisOptions
    {
        int kitSize = 24; // 種類ごとの代表音の数（Python の `kit_size`）
        int numThreads = 0; // パート分けに使うスレッドの数。0 以下ならコアの数（上限 8）。結果はスレッドの数に依らない
    };

    struct Analysis
    {
        int sampleRate = 0;
        double duration = 0.0; // 解析した長さ（秒）
        std::vector<Hit> hits; // 合わせ直した時刻（時刻の順）、種類、強さ（`kit` の `levelRange` の約束）
        std::vector<std::optional<double>> levelsDb; // 各打のピーク（dB）。`hits` と同じ順
        std::vector<std::optional<double>> confidence; // 各打の分離の確からしさ（0〜1）。`hits` と同じ順
        Kit kit;
        Separation separation; // パート別の音（残差を含む）と、確からしさの材料。3 分のステムで約 400 MB（倍精度）。要らなくなったら捨てる
        int numDropped = 0; // そのパートに音が無くて除いた打の数
        double separationSeconds = 0.0, extractionSeconds = 0.0; // 所要時間: パート分け、合わせ直し〜キット
        bool cancelled = false; // `progress` が false を返して途中で止めた（結果は空）
    };

    /** `analyze` の進み具合（0〜1）のうち、パート分けの分（所要時間のほとんどを占める）。これより先は、合わせ直し〜キット。 */
    constexpr double separationProgressShare = 0.95;

    /** ドラムのステム（モノラル）を解析する。`hits` は採譜の打点（時刻と種類。強さは使わない）。
        `progress` には進み具合（0〜1）が渡り、false を返すと途中で止める。 */
    Analysis analyze (const std::vector<double>& x, int sampleRate, const std::vector<Hit>& hits, const AnalysisOptions& options = {},
                      const Progress& progress = {});
}
