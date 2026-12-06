// 解析で共通に使う型（打点、種類）。Python の `drumeval.labels` に当たる。JUCE に依らない。
#pragma once

#include <string>

namespace drum::analysis
{
    /** 粗い種類。番号は Python の `labels.COARSE_CLASSES` の順。 */
    enum CoarseClass : int { kick = 0, snare, hihat, tom, cymbal, numCoarseClasses };

    /** 種類の名前（"kick" など）。範囲の外なら空の文字列。 */
    const char* className (int cls) noexcept;

    /** 名前 → 種類の番号。知らない名前は −1。 */
    int classIndex (const std::string& name) noexcept;

    /** 細かい種類の名前（"hihat_open"、"ride" など）も、粗い種類の番号に直す。知らない名前は −1。
        Python の `labels.to_coarse`（`FINE_TO_COARSE`）と同じ対応。採譜モデルの出力の列の名前に使う。 */
    int coarseClassIndex (const std::string& name) noexcept;

    /** 1 打。`velocity` は 1〜127（無ければ負の数）。 */
    struct Hit
    {
        double time = 0.0; // 秒
        int cls = kick;
        int velocity = -1;
    };
}
