// 音声ファイルを読む所で、読み込みを断るときの補助（数でない値を数える関数、ヘッダーの言う形を確かめる関数、断るときの文）。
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
//
// 3. 壊れたヘッダー
// 壊れたファイル（途中で切れた、何バイトか化けた）は、ヘッダーが、桁外れのチャンネル数や長さを言うことがある。JUCE の読み手は、
// それを、そのまま返す: WAV のチャンネル数 32768 以上は、負の数を符号なしに直した値（40 億あまり）になり、長さは、ファイルの
// 大きさと突き合わせない（「データは 4 GB」と書いた 1 KB のファイルは、長さ 20 億サンプルの音になる）。そのまま確保すると、
// 負の長さの確保（メモリを壊す）か、数 GB の確保（std::bad_alloc。受け止めないと、DAW ごと落ちる）になる
// （2026-12-25 に、壊したファイルを 1,000 通りあまり読ませて確かめた。キットの音を読む所が、守られていなかった）。
// なので、音声ファイルを読む 3 か所とも、確保の前に `audioShapeProblem` で確かめる。確保に失敗したときも、断る
// （`outOfMemoryMessage`）。
//
// 4. 付属の塊の長さ（WAV の bext・smpl・inst・cue、AIFF の INST）
// JUCE の WAV と AIFF の読み手は、これらの塊を、ファイルに書いてある長さの通りに確保して、確保できたかを確かめずに、中を読む。
// 長さの数字が壊れていて（「2 GB」など）、確保できないと、空の場所を読んで、DAW ごと落ちる（例外ではないので、受け止められない。
// 2026-12-25 に、メモリの上限を小さくして読ませて、確かめた。確保できたときは、落ちない）。読み手を作るだけで起きるので、
// 読み手を作る前に、`audioChunkProblem` で、塊の並びを、読み手と同じ順にたどって、これらの塊の長さを確かめる。
// 本物のファイルでは、どれも小さい（bext は 602 バイトと履歴の文、cue は 1 点 24 バイト、inst は 7 バイト）。
#pragma once

#include "Text.h"

#include <juce_audio_formats/juce_audio_formats.h>

#include <cstdint>
#include <cstring>
#include <limits>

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

    /** 読むチャンネル数とサンプリング周波数の上限。壊れたヘッダーを見分けるための、広い値（ふつうの音声ファイルは、届かない）。 */
    constexpr unsigned int maxAudioChannels = 64;
    constexpr double maxAudioSampleRate = 768000.0;

    /** 読み手の言う形（チャンネル数、サンプリング周波数、長さ）が、読める範囲に無いときの文（後ろに、ファイルの場所を続ける）。
        読める範囲なら、空の文字列。通った後は、長さが `maxSeconds × maxAudioSampleRate` サンプル以下（int に収まる）で、
        チャンネル数が `maxAudioChannels` 以下。チャンネル数 0 と長さ 0 は、ここでは断らない（呼ぶ側が決める）。 */
    inline juce::String audioShapeProblem (const juce::AudioFormatReader& reader, double maxSeconds)
    {
        const auto broken = [] (const juce::String& what) { return utf8 ("音声ファイルのヘッダーが壊れている（") + what + utf8 ("）: "); };
        if (reader.numChannels > maxAudioChannels)
            return broken (utf8 ("チャンネル数 ") + juce::String (static_cast<juce::int64> (reader.numChannels)));
        if (! (reader.sampleRate > 0.0 && reader.sampleRate <= maxAudioSampleRate)) // 数でない値も、ここで外れる
            return broken (utf8 ("サンプリング周波数 ") + juce::String (reader.sampleRate, 0) + " Hz");
        if (reader.lengthInSamples < 0)
            return broken (utf8 ("長さ ") + juce::String (reader.lengthInSamples) + utf8 (" サンプル"));
        const double seconds = static_cast<double> (reader.lengthInSamples) / reader.sampleRate;
        if (seconds > maxSeconds)
            return utf8 ("長すぎる（") + juce::String (seconds / 60.0, 1) + utf8 (" 分。") + juce::String (maxSeconds / 60.0, 0) + utf8 (" 分まで）: ");
        return {};
    }

    /** 付属の塊（WAV の bext・smpl・inst・cue、AIFF の INST）の長さの上限。本物のファイルは、届かない（上の 4）。 */
    constexpr juce::uint32 maxMetadataChunkBytes = 16u * 1024u * 1024u;

    /** WAV と AIFF の、付属の塊の長さが桁外れのときの文（後ろに、ファイルの場所を続ける）。問題が無いか、WAV でも AIFF でも
        なければ、空の文字列。JUCE の読み手を作る前に呼ぶ（上の 4）。塊の並びは、JUCE の読み手（`WavAudioFormatReader`、
        `AiffAudioFormatReader` の作るところ）と同じ進み方でたどる ＝ 読み手が見る塊は、ここでも、同じ位置で見る
        （読み手が途中でやめる場面でも、ここは、終わりまでたどる）。開けないファイルは、ここでは断らない（読み手が断る）。 */
    inline juce::String audioChunkProblem (const juce::File& file)
    {
        juce::FileInputStream in (file);
        if (! in.openedOk())
            return {};

        const auto tag = [] (const char* name) noexcept { return static_cast<int> (juce::ByteOrder::littleEndianInt (name)); };
        const auto broken = [] (const juce::String& what) { return utf8 ("音声ファイルのヘッダーが壊れている（") + what + utf8 ("）: "); };
        const auto tooLong = [&broken] (const char* name, juce::uint32 length)
        {
            return broken (utf8 ("付属の塊 ") + juce::String (name).trim() + utf8 (" の長さ ") + juce::String (static_cast<juce::int64> (length)) + utf8 (" バイト"));
        };

        const int first = in.readInt();

        if (first == tag ("RIFF") || first == tag ("RF64"))
        {
            const bool rf64 = (first == tag ("RF64"));
            juce::uint64 end = 0;
            juce::int64 rf64DataLength = 0;
            if (rf64)
            {
                in.skipNextBytes (4);
            }
            else
            {
                const auto riffLength = static_cast<juce::uint64> (static_cast<juce::uint32> (in.readInt()));
                end = riffLength + static_cast<juce::uint64> (in.getPosition());
            }
            const juce::int64 riffStart = in.getPosition();
            if (in.readInt() != tag ("WAVE"))
                return {};
            if (rf64 && in.readInt() == tag ("ds64"))
            {
                const auto length = static_cast<juce::uint32> (in.readInt());
                if (length < 28)
                    return {};
                const juce::int64 chunkEnd = in.getPosition() + length + (length & 1);
                const auto riffLength = static_cast<juce::uint64> (in.readInt64());
                end = riffLength + static_cast<juce::uint64> (riffStart);
                rf64DataLength = in.readInt64();
                // 読み手は、データの塊の終わりを「位置 ＋ この長さ」で求める。足し算があふれる長さは、ここで断る
                if (rf64DataLength > std::numeric_limits<juce::int64>::max() / 4)
                    return broken (utf8 ("RF64 のデータの長さ ") + juce::String (rf64DataLength) + utf8 (" バイト"));
                in.setPosition (chunkEnd);
            }
            while (static_cast<juce::uint64> (in.getPosition()) < end && ! in.isExhausted())
            {
                const int type = in.readInt();
                const auto length = static_cast<juce::uint32> (in.readInt());
                juce::int64 chunkEnd = in.getPosition() + length + (length & 1);
                if (type == tag ("data"))
                {
                    if (rf64 && rf64DataLength > 0)
                        chunkEnd = in.getPosition() + rf64DataLength + (rf64DataLength & 1);
                }
                else if (length > maxMetadataChunkBytes)
                {
                    for (const char* name : { "bext", "smpl", "inst", "INST", "cue " })
                        if (type == tag (name))
                            return tooLong (name, length);
                }
                if (! in.setPosition (chunkEnd))
                    break;
            }
            return {};
        }

        if (first == tag ("FORM"))
        {
            const juce::int64 formLength = in.readIntBigEndian(); // 符号つき（読み手と同じ）
            const juce::int64 end = in.getPosition() + formLength;
            const int form = in.readInt();
            if (form != tag ("AIFF") && form != tag ("AIFC"))
                return {};
            while (in.getPosition() < end && ! in.isExhausted())
            {
                const int type = in.readInt();
                const auto length = static_cast<juce::uint32> (in.readIntBigEndian());
                const juce::int64 chunkEnd = in.getPosition() + length;
                if (type == tag ("INST") && length > maxMetadataChunkBytes)
                    return tooLong ("INST", length);
                if (! in.setPosition (chunkEnd + (chunkEnd & 1)))
                    break;
            }
            return {};
        }

        return {};
    }

    /** 読む途中で、メモリの確保に失敗したときの文（後ろに、ファイルの場所を続ける）。 */
    inline juce::String outOfMemoryMessage()
    {
        return utf8 ("メモリが足りなくて、読めない: ");
    }
}
