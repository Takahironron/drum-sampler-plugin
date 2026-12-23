// キットをフォルダに書く（`kit.json` と、種類ごとの WAV）。Python の `drumeval.extract.save_kit` と同じ形式で、
// プラグインの `KitModel::loadFromJson` と Python の `load_kit` がそのまま読める（形式の説明は analysis/README.md）。
// WAV は 24 bit の PCM。丸め方は Python（libsndfile）と同じなので、同じキットなら同じ値のファイルになる。
// JUCE に依らない（標準ライブラリだけ）。ファイル入出力なので、オーディオスレッドからは呼ばない。
#pragma once

#include "Extract.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace drum::analysis
{
    /** `dir` に `kit.json` と `<種類>/layer1_rr<番号>.wav` を書く（フォルダが無ければ作る）。失敗したら false と理由。 */
    bool saveKit (const Kit& kit, const std::filesystem::path& dir, std::string& error);

    /** 倍精度の 1 サンプル → 24 bit の PCM の値（−8388608〜8388607）。libsndfile が 32 bit 浮動小数点から直すときと同じ丸め方
        （単精度に直し、2^31 倍して最も近い整数（半分は偶数へ）にし、下の 8 bit を捨てる）。 */
    std::int32_t toPcm24 (double sample) noexcept;

    /** モノラルの 24 bit PCM の WAV を書く。 */
    bool writeWavPcm24 (const std::filesystem::path& path, const std::vector<double>& mono, int sampleRate);
}
