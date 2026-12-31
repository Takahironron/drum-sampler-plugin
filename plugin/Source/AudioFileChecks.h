// 音声ファイルを読む所の守り（開く関数、数でない値・桁外れの値を数える関数、ヘッダーの言う形を確かめる関数、断るときの文）。
// 音声ファイルを読む所は、`openAudioFile` で開く（JUCE の `AudioFormatManager` と、形式ごとの `createReaderFor` を、直接使わない）。
//
// 1. 数でない値（NaN、無限大）と、桁外れに大きい値
// 浮動小数点の形式（32 bit float の WAV など）には、書き出しに失敗した音で、数でない値が入っていることがある。そのまま通すと:
// - 解析は、エラー無しで、全部の音が無音のキットを書く（パート分けの計算が、全部、数でない値になる。2026-12-25 に確かめた）。
// - 「元のステム」のプレビューと、キットの音は、ファイルのサンプルをそのまま鳴らすので、数でない値がホストに出る。
// なので、音声ファイルを読む 3 か所（解析の `readMono`、プレビューの `readStemAudio`、キットの `KitModel::loadFromJson`）で数えて、
// 1 つでもあれば、読み込みを断る（Python の `stft_distance.load_mono` も、同じ所で断る）。整数の形式には、数でない値は無い。
// 数ではあるが、絶対値が 1000（+60 dBFS）を超える値も、同じ所で数えて、断る（`BadSamples`。Python も同じ）: 値が 1e30 の
// 浮動小数点の WAV は、プレビューとキットの音では、その値のままホストに出て、解析は、打点なしになるか、ピークが +120 dB の
// キットを書いた（2026-12-25 に確かめた）。±1 を少し超えるだけの値（浮動小数点で書き出した、大きめの音）は、断らない。
//
// 2. 読めない形式
// JUCE が読むのは、WAV と AIFF（8・16・24・32 bit の整数と、32 bit の浮動小数点）、FLAC、OGG（Vorbis）。DAW によっては
// 書き出せる 64 bit の浮動小数点の WAV や、μ-law・ADPCM の WAV は、読めない（2026-12-25 に、形式を 20 通り作って確かめた）。
// **JUCE の WAV と AIFF の読み手は、ビット数が 8・16・24・32 以外のファイル（12 bit、20 bit など）も、受け付ける。受け付けた上で、
// サンプルを 1 つも写さない**（読む関数は、成功を返す）ので、読む先の、確保しただけのメモリが、そのまま音になっていた
// （キットの音で確かめた。出る音が、メモリの中身で変わる）。AIFF は、もっと悪い: ビット数が 8 未満だと、1 フレームの
// バイト数が 0 になって、0 で割る（DAW ごと落ちる）。ビット数が大きいと、1 回に読むフレーム数が 0 になって、読み終わらない。
// 浮動小数点と書いてあって 32 bit でないファイルは、整数の bit の並びを、浮動小数点として読む（1e38 の値が出た）。
// なので、WAV と AIFF は、JUCE の読み手に渡す前に、ヘッダーのビット数を自分で読んで確かめ（`scanAudioFile`）、読み手を
// 作った後にも、読み手の言うビット数と、浮動小数点かどうかを確かめる（`audioShapeProblem`）。断る文に、読める形式を書いておく。
//
// 3. 壊れたヘッダー
// 壊れたファイル（途中で切れた、何バイトか化けた）は、ヘッダーが、桁外れのチャンネル数や長さを言うことがある。JUCE の読み手は、
// それを、そのまま返す: WAV のチャンネル数 32768 以上は、負の数を符号なしに直した値（40 億あまり）になり、長さは、ファイルの
// 大きさと突き合わせない（「データは 4 GB」と書いた 1 KB のファイルは、長さ 20 億サンプルの音になる。長さは、下の 7 で、
// ファイルにある分に詰める）。そのまま確保すると、
// 負の長さの確保（メモリを壊す）か、数 GB の確保（std::bad_alloc。受け止めないと、DAW ごと落ちる）になる
// （2026-12-25 に、壊したファイルを 1,000 通りあまり読ませて確かめた。キットの音を読む所が、守られていなかった）。
// なので、音声ファイルを読む 3 か所とも、確保の前に `audioShapeProblem` で確かめる（`openAudioFile` の中）。確保に失敗した
// ときも、断る（`outOfMemoryMessage`）。読む先は、読む前に 0 で埋めておく（読み手が写さなかった所が、音にならないように）。
//
// 4. 付属の塊（メタデータ）は、JUCE の読み手に、読ませない
// JUCE の WAV と AIFF の読み手は、読み手を作るときに、音と関係のない付属の塊（WAV の bext・smpl・inst・cue・LIST・iXML・axml・
// Trkn、AIFF の MARK・COMT・INST・cate）を、全部、中まで読む。プラグインは、その中身を使わない。そして、その読み方は、
// 壊れたファイルに弱い（2026-12-25 に、形を作って、キットの音・プレビュー・解析の 3 つの経路で確かめた）:
// - iXML・axml の中身は、JUCE の XML の読み手で読む。深い入れ子（10 万段。700 KB）で、スタックがあふれて、DAW ごと落ちる。
//   要素の中に処理命令と字がある形（31 バイト）で、読み終わらない。
// - AIFF の MARK・COMT は、塊 1 つごとに、数万回の繰り返しをする。長さ 0 の MARK を 100 個並べた 800 バイトで 10 秒、
//   1,000 個で、40 秒たっても終わらない。
// - bext・smpl・inst・cue と AIFF の INST は、書いてある長さの通りに確保して、確保できたかを確かめずに読む（長さが「2 GB」で、
//   確保できないと、DAW ごと落ちる）。16 MB の cue や smpl は、読むのに 20 秒あまり。LIST の中の 100 万個の札で、10 秒。
// なので、JUCE の読み手に渡す前に、塊の並びを、読み手と同じ進み方で、自分でたどって（`scanAudioFile`）、付属の塊の名前を、
// 読み手には、害のない別の名前（WAV は acid、AIFF は basc。どちらも、読み手は、決まった 24 バイトほどを読むだけ）に見せる
// （`MetadataHidingStream`）。読み手は、その塊を「知っている塊」として、今までと同じ位置へ読み進めるので、音の読み方は、
// 変わらない。塊の数にも、上限を置く（読み手は、塊 1 つごとに、ファイルの位置を動かす）。
// bext・smpl・inst・cue と AIFF の INST の長さが 16 MB を超えるファイルは、前からの通り、壊れたヘッダーとして断る（本物は、
// 数百バイト。こういうファイルは、たいてい、その塊の後ろの音にも、届かない）。
//
// 5. つなぎ合わせた OGG
// OGG は、ファイルをつなぐだけで、続けて鳴る 1 本になる（`cat a.ogg b.ogg`）。JUCE の OGG の読み手は、最初の 1 本のチャンネル数
// で読み続けるので、途中でチャンネル数が減ると（ステレオ ＋ モノラル）、無いチャンネルの場所を読んで、DAW ごと落ちる
// （2026-12-25 に確かめた）。ファイルの中の、Vorbis の頭の印を全部探して、チャンネル数かサンプリング周波数が、途中で変わる
// ものは、断る（`oggChainProblem`）。同じ形のものをつないだファイルは、読む。
//
// 6. 読む形式は、WAV・AIFF・FLAC・OGG の 4 つだけ
// JUCE の `AudioFormatManager::registerBasicFormats` は、OS の読み手も登録する（Windows は、Windows Media ＝ 名前の終わりが
// mp3・wma・asf・wmv・wm のファイル。macOS は、CoreAudio ＝ JUCE の読み手が断った WAV も、もう一度読む）。画面が受け付けるのは
// WAV・AIFF・FLAC・OGG だけなので、OS の読み手に行くのは、手で書いた kit.json や、保存した状態の中の場所だけ。OS の読み手は、
// クラウド（Linux）では試せず、Python の参照実装（libsndfile）とも、読んだ値が合わない。なので、`openAudioFile` は、
// ここで確かめた 4 つの形式の読み手だけを使う（どの OS でも、同じファイルを、同じ読み手で読む）。
//
// 7. ヘッダーの言う音の長さが、ファイルにある分より長い WAV・AIFF は、ファイルにある分だけ読む
// 長さを書かずに流しながら書いた WAV は、長さの欄が埋まっていない（ffmpeg がパイプに書いた WAV は、RIFF とデータの長さが
// 0xFFFFFFFF ＝ 16 bit・モノラル・44.1 kHz で 811 分と読める）。途中で切れたファイルも、ヘッダーの言う長さの方が長い。JUCE の
// 読み手は、長さを、ファイルの大きさと突き合わせないので（上の 3）、前は、8 秒の音を「長すぎる」と断り、切れたファイルは、
// 無い所を無音として読んでいた（2026-12-26 に確かめた）。Python の参照実装（libsndfile）は、ファイルにある分だけ読む。
// なので、`scanAudioFile` が、音の最初のバイトの位置（読み手が、そこから読む位置）を覚えて、`openAudioFile` が、読み手の言う
// 長さを、「（ファイルの大きさ − その位置）÷ 1 コマのバイト数」（端数は切り捨て）まで詰める。libsndfile と同じ数になる
// （WAV・AIFF の、切れたファイルと、長さの欄を大きくしたファイルの 11 通りで確かめた）。詰めるだけで、伸ばさない
// （長さの欄が 0 のファイルは、どちらも、空の音として読む）。ヘッダーの言う長さが正しいファイルは、何も変わらない。
#pragma once

#include "Text.h"

#include <juce_audio_formats/juce_audio_formats.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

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

    /** 音として読む値の、絶対値の上限（+60 dBFS）。これを超える値は、書き出しに失敗した音か、±1 に収めていない形式（上の 1）。
        Python の `stft_distance.load_mono` の `MAX_AUDIO_MAGNITUDE` と、同じ値。 */
    constexpr float maxAudioMagnitude = 1000.0f;

    /** 音声ファイルを開けなかったときの文（後ろに、ファイルの場所を続ける）。 */
    inline juce::String unreadableAudioMessage()
    {
        return utf8 ("音声ファイルを読めない（読めるのは、WAV と AIFF（8・16・24・32 bit の整数か、32 bit の浮動小数点）、FLAC、OGG。"
                     "64 bit の浮動小数点などは、24 bit で書き出し直す）: ");
    }

    /** WAV・AIFF のビット数が、読めないものだったときの文（後ろに、ファイルの場所を続ける）。 */
    inline juce::String unreadableBitDepthMessage (juce::int64 bits, bool isFloat)
    {
        return utf8 ("音声ファイルを読めない（") + juce::String (bits) + utf8 (isFloat ? " bit の浮動小数点の" : " bit の")
               + utf8 (" WAV・AIFF。読めるのは、8・16・24・32 bit の整数か、32 bit の浮動小数点。24 bit で書き出し直す）: ");
    }

    /** 数でない値の入った音声ファイルを断るときの文（後ろに、ファイルの場所を続ける）。 */
    inline juce::String nonFiniteMessage (juce::int64 count)
    {
        return utf8 ("音声ファイルに、数でない値（NaN や無限大）が ") + juce::String (count)
               + utf8 (" 個入っている（書き出しに失敗した音。元の道具で、書き出し直す）: ");
    }

    /** 桁外れに大きい値の入った音声ファイルを断るときの文（後ろに、ファイルの場所を続ける）。 */
    inline juce::String tooLargeMessage (juce::int64 count)
    {
        return utf8 ("音声ファイルに、桁外れに大きい値（±1000 を超える値）が ") + juce::String (count)
               + utf8 (" 個入っている（書き出しに失敗した音か、±1 に収めていない形式。元の道具で、書き出し直す）: ");
    }

    /** 読んだサンプルの中の、音として使えない値の数（上の 1）。音声ファイルを読む 3 か所が、読みながら足して、最後に確かめる。 */
    struct BadSamples
    {
        juce::int64 nonFinite = 0; // 数でない値（NaN、無限大）
        juce::int64 tooLarge = 0;  // 数ではあるが、絶対値が maxAudioMagnitude を超える値

        void add (float value) noexcept
        {
            if (isNonFinite (value))
                ++nonFinite;
            else if (std::abs (value) > maxAudioMagnitude)
                ++tooLarge;
        }

        void add (const float* data, int n) noexcept
        {
            for (int i = 0; i < n; ++i)
                add (data[i]);
        }

        bool any() const noexcept { return nonFinite > 0 || tooLarge > 0; }

        /** 断るときの文（後ろに、ファイルの場所を続ける）。数でない値があれば、その数を言う（Python と同じ順）。 */
        juce::String message() const { return nonFinite > 0 ? nonFiniteMessage (nonFinite) : tooLargeMessage (tooLarge); }
    };

    /** 読むチャンネル数とサンプリング周波数の上限。壊れたヘッダーを見分けるための、広い値（ふつうの音声ファイルは、届かない）。 */
    constexpr unsigned int maxAudioChannels = 64;
    constexpr double maxAudioSampleRate = 768000.0;

    /** JUCE の WAV・AIFF の読み手が、サンプルを写せるビット数か（上の 2）。 */
    constexpr bool isReadableBitDepth (unsigned int bits) noexcept { return bits == 8 || bits == 16 || bits == 24 || bits == 32; }

    /** 読み手の言う形（チャンネル数、サンプリング周波数、長さ、WAV・AIFF のビット数）が、読める範囲に無いときの文（後ろに、
        ファイルの場所を続ける）。読める範囲なら、空の文字列。通った後は、長さが `maxSeconds × maxAudioSampleRate` サンプル以下
        （int に収まる）で、チャンネル数が `maxAudioChannels` 以下。チャンネル数 0 と長さ 0 は、ここでは断らない（呼ぶ側が決める）。 */
    inline juce::String audioShapeProblem (const juce::AudioFormatReader& reader, double maxSeconds)
    {
        const auto broken = [] (const juce::String& what) { return utf8 ("音声ファイルのヘッダーが壊れている（") + what + utf8 ("）: "); };
        if (reader.numChannels > maxAudioChannels)
            return broken (utf8 ("チャンネル数 ") + juce::String (static_cast<juce::int64> (reader.numChannels)));
        if (! (reader.sampleRate > 0.0 && reader.sampleRate <= maxAudioSampleRate)) // 数でない値も、ここで外れる
            return broken (utf8 ("サンプリング周波数 ") + juce::String (reader.sampleRate, 0) + " Hz");
        if (reader.lengthInSamples < 0)
            return broken (utf8 ("長さ ") + juce::String (reader.lengthInSamples) + utf8 (" サンプル"));
        // WAV と AIFF の読み手は、8・16・24・32 bit の整数と、32 bit の浮動小数点のほかは、受け付けても、正しく読まない（上の 2）。
        // FLAC の読み手は、どのビット数も読む。OGG の読み手は、いつも「16 bit、浮動小数点」と言う。なので、WAV と AIFF だけ見る
        const auto format = reader.getFormatName();
        if (format == "WAV file" || format == "AIFF file")
            if (! isReadableBitDepth (reader.bitsPerSample) || (reader.usesFloatingPointData && reader.bitsPerSample != 32))
                return unreadableBitDepthMessage (static_cast<juce::int64> (reader.bitsPerSample), reader.usesFloatingPointData);
        const double seconds = static_cast<double> (reader.lengthInSamples) / reader.sampleRate;
        if (seconds > maxSeconds)
            return utf8 ("長すぎる（") + juce::String (seconds / 60.0, 1) + utf8 (" 分。") + juce::String (maxSeconds / 60.0, 0) + utf8 (" 分まで）: ");
        return {};
    }

    /** WAV・AIFF の塊の数の上限（読み手が、順にたどる数）。本物のファイルは、20 個もない。 */
    constexpr int maxAudioChunks = 10000;

    /** WAV の bext・smpl・inst・cue と、AIFF の INST の塊の、長さの上限。本物は、数百バイト（cue と smpl は、印 1 つに 24 バイト）なので、
        これを超える長さは、壊れたヘッダー（上の 4）。 */
    constexpr juce::uint32 maxMetadataChunkBytes = 16u * 1024u * 1024u;

    /** WAV・AIFF のファイルを、JUCE の読み手に渡す前に、自分でたどった結果（上の 2 と 4）。 */
    struct AudioFileScan
    {
        juce::String problem;                              // 空でなければ、開かない（後ろに、ファイルの場所を続ける）
        std::vector<juce::int64> hidden;                   // 読み手に見せない塊の、名前（4 バイト）の位置。小さい順
        std::array<char, 4> hiddenAs { { 0, 0, 0, 0 } };   // その位置に、代わりに見せる名前
        bool oggInside = false;                            // WAV の入れ物の中の OGG（WAV の読み手が、OGG の読み手に渡す）
        juce::int64 audioStart = -1;                       // 音の最初のバイトの位置（読み手が、そこから読む。上の 7）。音の塊が無ければ、負
    };

    /** ファイルを読む流れ。`AudioFileScan::hidden` の位置の 4 バイトだけ、`hiddenAs` に見せる（上の 4）。ほかは、ファイルのまま。 */
    class MetadataHidingStream final : public juce::InputStream
    {
    public:
        MetadataHidingStream (const juce::File& file, const AudioFileScan& scan)
            : in (file), hidden (scan.hidden), hiddenAs (scan.hiddenAs) {}

        bool openedOk() const noexcept { return in.openedOk(); }

        juce::int64 getTotalLength() override { return in.getTotalLength(); }
        bool isExhausted() override { return in.isExhausted(); }
        juce::int64 getPosition() override { return in.getPosition(); }
        bool setPosition (juce::int64 newPosition) override { return in.setPosition (newPosition); }

        int read (void* destBuffer, int maxBytesToRead) override
        {
            const juce::int64 start = in.getPosition();
            const int got = in.read (destBuffer, maxBytesToRead);
            if (got > 0)
            {
                // この読み出しに重なる位置（名前は 4 バイトなので、3 バイト手前から）
                for (auto it = std::lower_bound (hidden.begin(), hidden.end(), start - 3); it != hidden.end() && *it < start + got; ++it)
                    for (int k = 0; k < 4; ++k)
                        if (const juce::int64 at = *it + k; at >= start && at < start + got)
                            static_cast<char*> (destBuffer)[at - start] = hiddenAs[static_cast<size_t> (k)];
            }
            return got;
        }

    private:
        juce::FileInputStream in;
        std::vector<juce::int64> hidden;
        std::array<char, 4> hiddenAs;
    };

    /** WAV・AIFF の塊の並びを、1 回たどる（`scanAudioFile` の中身）。`in` は、ファイルの頭にある流れ。JUCE の読み手
        （`WavAudioFormatReader`、`AiffAudioFormatReader` の、作るところ）と同じ進み方で進んで、読み手がやめる所で、ここもやめる
        ＝ 同じ流れを渡せば、読み手が見る塊を、同じ位置で、同じ数だけ見る。
        見つけた付属の塊（上の 4）の位置を `scan.hidden` に足し、`scan.hiddenAs` と `scan.oggInside` を決める。断るときは、
        その文を返す（後ろに、ファイルの場所を続ける）。WAV でも AIFF でもない流れには、何もしない（読み手が断る）。 */
    inline juce::String walkAudioChunks (juce::InputStream& in, AudioFileScan& scan)
    {
        const auto tag = [] (const char* name) noexcept { return static_cast<int> (juce::ByteOrder::littleEndianInt (name)); };
        const auto isOneOf = [&tag] (int type, std::initializer_list<const char*> names) noexcept
        {
            for (const char* name : names)
                if (type == tag (name))
                    return true;
            return false;
        };
        const auto broken = [] (const juce::String& what) { return utf8 ("音声ファイルのヘッダーが壊れている（") + what + utf8 ("）: "); };
        const auto tooManyChunks = [&broken] { return broken (utf8 ("塊が ") + juce::String (maxAudioChunks) + utf8 (" 個を超える")); };
        const auto cutShort = [&broken] (const char* name) { return broken (juce::String (name) + utf8 (" の塊が、途中で切れている")); };
        const auto cannotSeek = [&broken] { return broken (utf8 ("塊の位置へ進めない")); };
        const auto tooLong = [&broken] (const char* name, juce::uint32 length)
        {
            return broken (utf8 ("付属の塊 ") + juce::String (name).trim() + utf8 (" の長さ ") + juce::String (static_cast<juce::int64> (length)) + utf8 (" バイト"));
        };

        const int first = in.readInt();

        if (first == tag ("RIFF") || first == tag ("RF64"))
        {
            scan.hiddenAs = { { 'a', 'c', 'i', 'd' } };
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
                if (! in.setPosition (chunkEnd))
                    return cannotSeek();
            }
            for (int chunks = 0; static_cast<juce::uint64> (in.getPosition()) < end && ! in.isExhausted(); ++chunks)
            {
                if (chunks >= maxAudioChunks)
                    return tooManyChunks();
                const juce::int64 typeAt = in.getPosition();
                const int type = in.readInt();
                const auto length = static_cast<juce::uint32> (in.readInt());
                juce::int64 chunkEnd = in.getPosition() + length + (length & 1);
                if (type == tag ("fmt "))
                {
                    // 読み手と同じ順: 形式（2 バイト）、チャンネル数（2）、サンプリング周波数（4）、1 秒のバイト数（4）、（2 バイト飛ばす）、ビット数（2）
                    const juce::int64 bodyAt = in.getPosition();
                    const auto format = static_cast<unsigned short> (in.readShort());
                    const auto channels = static_cast<unsigned int> (in.readShort());
                    const auto rate = static_cast<juce::uint32> (in.readInt());
                    const auto bytesPerSecond = static_cast<juce::uint32> (in.readInt());
                    in.skipNextBytes (2);
                    const auto bits = static_cast<unsigned int> (static_cast<int> (in.readShort()));
                    if (format == 0x674f || format == 0x6750 || format == 0x6751 || format == 0x676f || format == 0x6770 || format == 0x6771)
                    {
                        scan.oggInside = true; // 読み手は、ここで、たどるのをやめて、OGG の読み手に渡す
                        return {};
                    }
                    // 読み手は、塊の長さの欄にかかわらず、ここから 16 バイト（拡張の形式で、長さが 40 以上なら、40 バイト）を読む。
                    // ファイルが、その途中で終わっていると、読み手は、読めなかった分を、初期化していないメモリのまま、
                    // 形式の見分けに使う（拡張の形式の、細かい形式の 16 バイト）
                    if (bodyAt + ((format == 0xfffe && length >= 40) ? 40 : 16) > in.getTotalLength())
                        return cutShort ("fmt");
                    // PCM（1）、浮動小数点（3）、拡張（0xfffe）は、読み手が、音として読む。ほかの形式は、読み手が断る
                    if (format == 1 || format == 3 || format == 0xfffe)
                    {
                        bool readable = isReadableBitDepth (bits);
                        if (bits > 64 && rate > 0)
                        {
                            // 読み手は、ビット数の欄が 64 を超えるとき、1 フレームのバイト数を「1 秒のバイト数 ÷ サンプリング周波数」に
                            // して、ビット数を、そこから計算し直す（欄だけが壊れたファイルを、読むため）。読むのは、計算し直した
                            // 数が、ふつうの形（ビット数が読めるもので、1 フレームが、ちょうど チャンネル数 × ビット数 ÷ 8 バイト）の
                            // ときだけ。そうでないと、読み手は、1 フレームのバイト数が桁外れのまま読もうとして、読み終わらない
                            const juce::uint64 frameBytes = bytesPerSecond / rate;
                            const juce::uint64 newBits = (channels > 0 && channels <= 0xffffu) ? 8 * frameBytes / channels : 0;
                            readable = newBits <= 32 && isReadableBitDepth (static_cast<unsigned int> (newBits))
                                       && frameBytes == static_cast<juce::uint64> (channels) * newBits / 8;
                        }
                        if (! readable)
                            return unreadableBitDepthMessage (static_cast<juce::int64> (bits & 0xffffu), format == 3); // 欄は 16 bit
                    }
                }
                else if (type == tag ("data"))
                {
                    scan.audioStart = in.getPosition(); // 読み手は、データの塊を見るたびに、ここを、音の始まりにする
                    if (rf64 && rf64DataLength > 0)
                        chunkEnd = in.getPosition() + rf64DataLength + (rf64DataLength & 1);
                }
                else if (isOneOf (type, { "bext", "smpl", "inst", "INST", "cue ", "axml", "iXML", "LIST", "Trkn" }))
                {
                    if (length > maxMetadataChunkBytes)
                        for (const char* name : { "bext", "smpl", "inst", "INST", "cue " })
                            if (type == tag (name))
                                return tooLong (name, length);
                    scan.hidden.push_back (typeAt);
                }
                else if (type != tag ("acid") && length == 0)
                {
                    break; // 読み手は、知らない塊の長さが 0 なら、たどるのをやめる
                }
                if (! in.setPosition (chunkEnd)) // 読み手は、動かせなくても、先へ進む ＝ ここと、たどり方が分かれる
                    return cannotSeek();
            }
            return {};
        }

        if (first == tag ("FORM"))
        {
            scan.hiddenAs = { { 'b', 'a', 's', 'c' } };
            const juce::int64 formLength = in.readIntBigEndian(); // 符号つき（読み手と同じ）
            const juce::int64 end = in.getPosition() + formLength;
            const int form = in.readInt();
            if (form != tag ("AIFF") && form != tag ("AIFC"))
                return {};
            bool gotVersion = false, gotData = false, gotType = false;
            for (int chunks = 0; in.getPosition() < end; ++chunks)
            {
                if (chunks >= maxAudioChunks)
                    return tooManyChunks();
                const juce::int64 typeAt = in.getPosition();
                const int type = in.readInt();
                const auto length = static_cast<juce::uint32> (in.readIntBigEndian());
                const juce::int64 chunkEnd = in.getPosition() + length;
                if (type == tag ("FVER"))
                {
                    gotVersion = true;
                    const int version = in.readIntBigEndian();
                    if (version != 0 && version != static_cast<int> (0xa2805140))
                        break;
                }
                else if (type == tag ("COMM"))
                {
                    gotType = true;
                    // 読み手は、塊の長さの欄にかかわらず、ここから 18 バイト（チャンネル数 2、長さ 4、ビット数 2、サンプリング周波数 10）を
                    // 読む。ファイルが、その途中で終わっていると、読み手は、サンプリング周波数の、読めなかった分を、初期化して
                    // いないメモリのまま使う
                    if (in.getPosition() + 18 > in.getTotalLength())
                        return cutShort ("COMM");
                    in.skipNextBytes (6); // チャンネル数（2 バイト）、長さ（4）
                    const auto bits = static_cast<unsigned int> (in.readShortBigEndian());
                    if (! isReadableBitDepth (bits))
                        return unreadableBitDepthMessage (static_cast<juce::int64> (bits & 0xffffu), false); // 欄は 16 bit
                    unsigned char rate[10] = {};
                    if (in.read (rate, 10) != 10)
                        return cutShort ("COMM");
                    if ((rate[0] & 0x80) != 0 || rate[0] <= 0x3f || rate[0] > 0x40 || (rate[0] == 0x40 && rate[1] > 0x1c))
                        break;
                    if (length > 18)
                    {
                        const int compression = in.readInt();
                        if (! isOneOf (compression, { "NONE", "twos", "sowt", "fl32", "FL32" }))
                            break;
                    }
                }
                else if (type == tag ("SSND"))
                {
                    gotData = true;
                    const juce::int64 offset = in.readIntBigEndian(); // 符号つき（読み手と同じ）
                    scan.audioStart = in.getPosition() + 4 + offset;  // 読み手の、音の始まり（offset の後の 4 バイトは、区切りの大きさ）
                }
                else if (isOneOf (type, { "MARK", "COMT", "INST", "cate" }))
                {
                    if (type == tag ("INST") && length > maxMetadataChunkBytes)
                        return tooLong ("INST", length);
                    scan.hidden.push_back (typeAt);
                }
                else if (type != tag ("basc") && ((gotVersion && gotData && gotType) || in.isExhausted()))
                {
                    break; // 読み手は、知らない塊で、もう要るものがそろっているか、ファイルの終わりなら、たどるのをやめる
                }
                if (! in.setPosition (chunkEnd + (chunkEnd & 1)))
                    return cannotSeek();
            }
            return {};
        }

        return {};
    }

    /** WAV・AIFF のファイルを、JUCE の読み手に渡す前に、自分でたどる（上の 2 と 4）。
        - 付属の塊の位置を集める（`AudioFileScan::hidden`。読み手には、`MetadataHidingStream` で、別の名前に見せる）。
        - 読み手が音として読む形式なのに、ビット数が、読み手の写せないものなら、断る（上の 2）。
        - 塊が多すぎれば、断る。bext・smpl・inst・cue と AIFF の INST が、長すぎれば、断る。
        - 形の塊（WAV の fmt、AIFF の COMM）が、ファイルの終わりで切れていれば、断る（読み手は、読めなかった分を、
          初期化していないメモリのまま使う）。
        読み手は、形の塊を、その塊の長さの欄にかかわらず、決まったバイト数だけ読むので、長さの欄が短いと、次の塊の名前を、
        形の数字として読む。その名前を隠すと、読み手の見る数字も変わる。なので、隠す位置を決めた後、その位置を隠した流れで、
        もう一度たどって、同じ確かめをする（読み手が見るのと、同じ並びで確かめる）。たどり直して、隠す塊が新しく見つからなく
        なったら、終わり（ふつうのファイルは、付属の塊が無ければ 1 回、あれば 2 回）。
        WAV でも AIFF でもないファイルと、開けないファイルは、何もしない（読み手が断る）。 */
    inline AudioFileScan scanAudioFile (const juce::File& file)
    {
        AudioFileScan scan;
        constexpr int maxPasses = 4;
        for (int pass = 0; pass < maxPasses; ++pass)
        {
            MetadataHidingStream in (file, scan); // 隠す位置が無ければ、ファイルのまま
            if (! in.openedOk())
                return scan;
            AudioFileScan found;
            scan.problem = walkAudioChunks (in, found);
            scan.hiddenAs = found.hiddenAs;
            scan.oggInside = found.oggInside;
            scan.audioStart = found.audioStart;
            if (scan.problem.isNotEmpty() || found.hidden.empty())
                return scan;
            scan.hidden.insert (scan.hidden.end(), found.hidden.begin(), found.hidden.end());
            std::sort (scan.hidden.begin(), scan.hidden.end());
        }
        scan.problem = utf8 ("音声ファイルのヘッダーが壊れている（付属の塊の並びが、たどるたびに変わる）: ");
        return scan;
    }

    /** つなぎ合わせた OGG で、チャンネル数かサンプリング周波数が、途中で変わるときの文（後ろに、ファイルの場所を続ける。上の 5）。
        問題が無ければ、空の文字列。ファイルの全部から、Vorbis の頭の印（1 と "vorbis" の 7 バイト。その後ろに、版 4 バイト、
        チャンネル数 1 バイト、サンプリング周波数 4 バイト）を探す。 */
    inline juce::String oggChainProblem (const juce::File& file)
    {
        juce::FileInputStream in (file);
        if (! in.openedOk())
            return {};
        constexpr int blockSize = 1 << 16;
        constexpr int headSize = 16; // 印から、サンプリング周波数の終わりまで
        std::vector<char> buffer (static_cast<size_t> (blockSize + headSize));
        int carried = 0;
        int firstChannels = -1;
        juce::uint32 firstRate = 0;
        for (;;)
        {
            const int got = in.read (buffer.data() + carried, blockSize);
            if (got <= 0)
                break;
            const int have = carried + got;
            for (int i = 0; i + headSize <= have; ++i)
            {
                if (buffer[static_cast<size_t> (i)] != 1 || std::memcmp (buffer.data() + i + 1, "vorbis", 6) != 0)
                    continue;
                const int channels = static_cast<unsigned char> (buffer[static_cast<size_t> (i + 11)]);
                const juce::uint32 rate = juce::ByteOrder::littleEndianInt (buffer.data() + i + 12);
                if (firstChannels < 0)
                {
                    firstChannels = channels;
                    firstRate = rate;
                }
                else if (channels != firstChannels || rate != firstRate)
                {
                    return utf8 ("音声ファイルを読めない（つなぎ合わせた OGG で、途中から、チャンネル数かサンプリング周波数が変わる。"
                                 "1 本ずつに分けるか、同じ形に書き出し直す）: ");
                }
            }
            carried = juce::jmin (have, headSize - 1); // 印が、読んだ分の境目をまたぐ場合のために、終わりの 15 バイトを残す
            std::memmove (buffer.data(), buffer.data() + (have - carried), static_cast<size_t> (carried));
        }
        return {};
    }

    /** WAV・AIFF の読み手の言う長さが、ファイルにある分（`fileBytes` バイトのファイルの、音の最初のバイトから終わりまで）より
        長ければ、ファイルにある分に詰める（上の 7）。1 コマのバイト数は、読み手と同じ数え方（チャンネル数 × ビット数 ÷ 8）。
        音の塊の無いファイルと、長さが負のファイル（`audioShapeProblem` が断る）には、何もしない。 */
    inline void limitLengthToFile (juce::AudioFormatReader& reader, const AudioFileScan& scan, juce::int64 fileBytes) noexcept
    {
        const juce::int64 frameBytes = static_cast<juce::int64> (reader.numChannels) * static_cast<juce::int64> (reader.bitsPerSample) / 8;
        if (scan.audioStart < 0 || frameBytes <= 0)
            return;
        const juce::int64 available = fileBytes > scan.audioStart ? (fileBytes - scan.audioStart) / frameBytes : 0;
        if (reader.lengthInSamples > available)
            reader.lengthInSamples = available;
    }

    /** `openAudioFile` の答え。 */
    struct OpenedAudioFile
    {
        std::unique_ptr<juce::AudioFormatReader> reader; // 空なら、開けなかった
        juce::String problem; // 開けなかった理由（後ろに、ファイルの場所を続ける）。空なら、どの形式の読み手も、開けなかった
    };

    /** 音声ファイルを開く。音声ファイルを読む所は、ここを通る（上の 2〜7 の守りを、全部通す）。
        形式の選び方は、JUCE の `AudioFormatManager::createReaderFor (const File&)` と同じ（ファイルの名前の終わりで選んで、
        その形式の読み手に、ファイルの頭から読ませる）。ただし、形式は、WAV・AIFF・FLAC・OGG の 4 つだけ（上の 6）。
        開けたときは、読み手の言う形が `audioShapeProblem` を通っている（`maxSeconds` は、長さの上限）。WAV・AIFF の長さ
        （読み手の `lengthInSamples`）は、ファイルにある分に詰めてある（上の 7）。 */
    inline OpenedAudioFile openAudioFile (const juce::File& file, double maxSeconds)
    {
        OpenedAudioFile opened;
        const auto scan = scanAudioFile (file);
        if (scan.problem.isNotEmpty())
        {
            opened.problem = scan.problem;
            return opened;
        }
        juce::WavAudioFormat wav;
        juce::AiffAudioFormat aiff;
        juce::FlacAudioFormat flac;
        juce::OggVorbisAudioFormat ogg;
        // OGG の読み手が読むのは、名前の終わりが OGG のファイルと、WAV の入れ物の中の OGG
        if (scan.oggInside || ogg.canHandleFile (file))
        {
            opened.problem = oggChainProblem (file);
            if (opened.problem.isNotEmpty())
                return opened;
        }
        for (juce::AudioFormat* const format : { static_cast<juce::AudioFormat*> (&wav), static_cast<juce::AudioFormat*> (&aiff),
                                                 static_cast<juce::AudioFormat*> (&flac), static_cast<juce::AudioFormat*> (&ogg) })
        {
            if (! format->canHandleFile (file))
                continue;
            std::unique_ptr<juce::InputStream> stream;
            if (scan.hidden.empty())
            {
                stream = file.createInputStream(); // 隠す塊が無ければ、JUCE と同じ流れ
            }
            else if (auto hiding = std::make_unique<MetadataHidingStream> (file, scan); hiding->openedOk())
            {
                stream = std::move (hiding);
            }
            if (stream != nullptr)
                opened.reader.reset (format->createReaderFor (stream.release(), true)); // 開けなければ、読み手の側が、流れを消す
            if (opened.reader != nullptr)
            {
                // WAV・AIFF の読み手（WAV の入れ物の中の OGG は、OGG の読み手）: 長さを、ファイルにある分に詰める（上の 7）
                if ((format == &wav || format == &aiff) && ! scan.oggInside)
                    limitLengthToFile (*opened.reader, scan, file.getSize());
                break;
            }
        }
        if (opened.reader == nullptr)
            return opened;
        opened.problem = audioShapeProblem (*opened.reader, maxSeconds);
        if (opened.problem.isNotEmpty())
            opened.reader.reset();
        return opened;
    }

    /** 読む途中で、メモリの確保に失敗したときの文（後ろに、ファイルの場所を続ける）。 */
    inline juce::String outOfMemoryMessage()
    {
        return utf8 ("メモリが足りなくて、読めない: ");
    }
}
