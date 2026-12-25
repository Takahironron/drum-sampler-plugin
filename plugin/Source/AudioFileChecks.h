// 音声ファイルを読む所で、読み込みを断るときの補助（数でない値を数える関数と、断るときの文）。
//
// 1. 数でない値（NaN、無限大）
// 浮動小数点の形式（32 bit float の WAV など）には、書き出しに失敗した音で、数でない値が入っていることがある。そのまま通すと:
// - 解析は、エラー無しで、全部の音が無音のキットを書く（パート分けの計算が、全部、数でない値になる。2026-12-25 に確かめた）。
// - 「元のステム」のプレビューと、キットの音は、ファイルのサンプルをそのまま鳴らすので、数でない値がホストに出る。
// なので、音声ファイルを読む 3 か所（解析の `readMono`、プレビューの `readStemAudio`、キットの `KitModel::loadFromJson`）で数えて、
// 1 つでもあれば、読み込みを断る（Python の `stft_distance.load_mono` も、同じ所で断る）。整数の形式には、数でない値は無い。
//
// 2. 読めない形式
// JUCE が読むのは、WAV と AIFF（8〜32 bit の整数と、32 bit の浮動小数点）、FLAC、OGG（Vorbis）。DAW によっては書き出せる
// 64 bit の浮動小数点の WAV や、μ-law・ADPCM の WAV は、読めない（2026-12-25 に、形式を 20 通り作って確かめた。読めないものは、
// どれも、ここの文で断る ＝ でたらめな音として読むことは、無かった）。断る文に、読める形式を書いておく。
#pragma once

#include "Text.h"

#include <cstdint>
#include <cstring>

namespace drum
{
    /** 単精度の値が、数でない値（NaN、無限大）か。bit の並びで見る（コンパイラの浮動小数点の最適化の設定によらない）。 */
    inline bool isNonFinite (float value) noexcept
    {
        std::uint32_t bits;
        std::memcpy (&bits, &value, sizeof (bits));
        return (bits & 0x7f800000u) == 0x7f800000u; // 指数部が全部 1
    }

    /** `data` の `n` 個の中の、数でない値の数。 */
    inline juce::int64 countNonFinite (const float* data, int n) noexcept
    {
        juce::int64 count = 0;
        for (int i = 0; i < n; ++i)
            count += isNonFinite (data[i]) ? 1 : 0;
        return count;
    }

    /** 音声ファイルを開けなかったときの文（後ろに、ファイルの場所を続ける）。 */
    inline juce::String unreadableAudioMessage()
    {
        return utf8 ("音声ファイルを読めない（読めるのは、WAV と AIFF（8〜32 bit の整数か、32 bit の浮動小数点）、FLAC、OGG。"
                     "64 bit の浮動小数点などは、24 bit で書き出し直す）: ");
    }

    /** 数でない値の入った音声ファイルを断るときの文（後ろに、ファイルの場所を続ける）。 */
    inline juce::String nonFiniteMessage (juce::int64 count)
    {
        return utf8 ("音声ファイルに、数でない値（NaN や無限大）が ") + juce::String (count)
               + utf8 (" 個入っている（書き出しに失敗した音。元の道具で、書き出し直す）: ");
    }
}
