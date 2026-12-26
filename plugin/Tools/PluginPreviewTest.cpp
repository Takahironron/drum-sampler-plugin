// プラグインのプロセッサーを画面なしで動かして、段階 4 の土台（プレビューの「元のステム／再現」、打点の手直し、MIDI の書き出し）を
// 確かめる確認用のプログラム（DAW の代わり）。
//
// 使い方:
//   PluginPreviewTest <作業フォルダ> [--snapshots <フォルダ>]
//
// `--snapshots` を付けると、最後に画面（PluginEditor）も作って操作し（15）、各場面の見た目を PNG に書く（DAW 無しで画面を確かめる。
// Linux では、仮の画面の上で動かす: `xvfb-run -a PluginPreviewTest …`）。
//
// 確かめること（1 つでも外れたら終了コード 1）:
//   1. 打点の MIDI ファイル: 解析が書く形（120 BPM、1 拍 960）を読むと、同じ打点が戻る。書き直すと、同じバイト列
//   2. 打点を、プロジェクトの状態に入れる文字列にして、読み直すと、同じ値
//   3. 手直しと履歴: 足す、消す、動かす、強さ、元に戻す、やり直す、ドラッグを 1 つにまとめる、解析の結果に戻す
//   4. 再現（B）: プレビューで鳴らした音が、同じ打点を MIDI で送ったときの音と同じ（差 0）。ブロックの大きさを変えても同じ
//   5. 元のステム（A）: ステムのサンプルを、そのまま出す（キットの立ち上がりと同じだけ遅らせる。差 0）。キットの音は、どの出力にも出ない。
//      全体の音量は掛からない。モノラルの出力には、左右の平均。サンプリング周波数の違うステムは、補間して出す
//   6. 再生の途中で A と B を入れ替える: 10 ms で入れ替わり、入れ替えた後は、もう片方が同じ位置で鳴っている
//   7. 位置を飛ばす、終わりまで来たら止まって頭に戻る、止めたときの消え方
//   8. 再生の途中の手直しが、次のブロックから効く
//   9. 状態の保存と復元: 打点（直したもの）、元のステムの場所。段階 3 までの形の状態、メッセージスレッド以外からの復元
//  10. キットを読んだときの打点とステム、仮の音に戻したとき、ステムが見つからない・長すぎるとき、読み込みの途中で閉じる
//  11. MIDI の書き出し: ホストのテンポで、打点の時刻を拍に直す。ホストがテンポを知らせなければ 120
//  12. 画面からの試し打ち
//  13. 音を鳴らす処理を別のスレッドで回したまま、打点の手直し・A/B・位置・ステムとキットの差し替え・状態の保存と復元を重ねる
//      （別のスレッドからの復元は、操作 1 回につき、多くて 1 回。理由は、その節の注釈）
//  14. 音を鳴らす処理（processBlock）の中で、メモリを確保も解放もしない（glibc の Linux だけ）
//  15. 画面（`--snapshots` のとき）: タブ、再生・停止と位置、A/B ボタン、打点のレーン（選ぶ・なぞって動かす・足す・消す・拡大）、
//      詳細欄（種類・時刻・強さ、元に戻す・やり直す・解析の結果に戻す）、MIDI の保存、キットの画面（パッドと、強さ別の音の一覧）。
//      打をなぞっている途中・選んだ直後に、打点が外から入れ替わっても（ホストが状態を渡した、キットが読み込まれた ＝ 裏の解析が
//      終わった時と同じ道）、古い番号で、入れ替わった打点の別の打を、動かさない・消さない。その後の変更も、元に戻せる
//  16. 壊れたファイルは、落ちずに断る: kit.json（配列、parts の形、深い入れ子、多すぎる項目、空）、キットの音とステムのヘッダー
//      （桁外れのチャンネル数・サンプリング周波数、負の長さ、付属の塊の長さ）、mix.json・source.json・採譜モデルの json（深い
//      入れ子、配列）、hits.mid（テンポの変わり目が多すぎる、終わりの無い音、大きすぎる）。kit.json の数でない値（ピーク、強さの範囲）は
//      使わず、音は、書いていないキットと同じ（差 0）。状態やパラメータの数でない値は、音に出ない。わざと作った状態（深い入れ子、
//      処理命令、DTD、コメント、ASCII でない字、多すぎる要素・属性）は、JUCE の XML の読み手に渡す前に断る。
//      音声ファイルの中身: ビット数が 8・16・24・32 以外（浮動小数点は、32 以外）の WAV・AIFF、途中で切れた fmt・COMM、±1000 を
//      超える値、1 万個を超える塊、途中でチャンネル数かサンプリング周波数の変わる、つなぎ合わせた OGG は、キットの音・プレビュー・
//      解析の、どれも断る。付属の塊（iXML・axml・LIST・cue・MARK・COMT など）は、中身がどうでも、読み手に渡さずに、音を読む。
//      ヘッダーの言う音の長さが、ファイルにある分より長い WAV・AIFF（流しながら書いた、途中で切れた）は、ファイルにある分だけ読む。
//      読む形式は、WAV・AIFF・FLAC・OGG だけ。JSON と状態の、桁の多すぎる数は、読まない。外から来た文の、正しくない UTF-8 は、
//      「?」にする（GCC で、メモリ検査を付けたビルドでは、本物の OGG を作って読む 5 項目を、通さない ＝ 下の DRUM_TEST_GCC_UBSAN）
//
// メモリ検査（cmake -DDRUM_SANITIZE=ON）とスレッドの検査（-DDRUM_SANITIZE=thread）を付けたビルドでも通す（CI の Linux）。
#include <juce_audio_utils/juce_audio_utils.h>

#include "../Source/Analysis/MidiFile.h"
#include "../Source/AudioFileChecks.h"
#include "../Source/JsonFile.h"
#include "../Source/PluginEditor.h"
#include "../Source/PluginProcessor.h"
#include "../Source/Preview.h"
#include "../Source/StateXml.h"
#include "../Source/StemAnalysis.h"
#include "../Source/StemAudio.h"
#include "../Source/Text.h"
#include "../Source/Transcription.h"
#include "AllocationWatch.h"

// GCC で、メモリ検査（ASan と UBSan。いつも一緒に付ける）を付けたビルドか。JUCE に同梱の OGG の読み書き（libvorbis、libogg）は、
// 符号つきの数の左シフトで、UBSan の報告が出る（psy.c:319、bitwise.c:402）。JUCE は、その中だけ、検査を切っているが
// （JUCE_BEGIN_NO_SANITIZE）、切れるのは Clang だけなので、GCC のそのビルドでは、本物の OGG を作って読む項目を、通さない
#if defined (__GNUC__) && ! defined (__clang__) && defined (__SANITIZE_ADDRESS__)
 #define DRUM_TEST_GCC_UBSAN 1
#else
 #define DRUM_TEST_GCC_UBSAN 0
#endif
#include "Console.h"

#include <array>
#include <atomic>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace
{
    constexpr double sampleRate = 44100.0;
    constexpr int numStrips = kit::numStrips;
    constexpr int noteFor[numStrips] = { 36, 38, 42, 45, 49 }; // kick、snare、hihat、tom、cymbal
    constexpr int leadSamples = 88;                             // キットの lead_sec（0.002 秒）を 44.1 kHz で
    constexpr int fadeSamples = 441;                            // Preview::fadeSeconds（0.010 秒）を 44.1 kHz で

    int failures = 0;

    void check (bool ok, const std::string& what)
    {
        std::cout << (ok ? "  ○ " : "  × ") << what << std::endl;
        if (! ok)
            ++failures;
    }

    std::string text (const juce::String& s) { return s.toStdString(); }
    std::string sci (double value) { return juce::String (value, 2, true).toStdString(); }
    std::string fixed (double value, int decimals) { return juce::String (value, decimals).toStdString(); }

    using Signal = std::vector<float>;
    using Hook = std::function<void (int blockStart)>;
    using Processor = DrumSamplerAudioProcessor;
    using drum::Hit;
    using drum::HitList;
    using drum::PreviewSource;

    const auto mono = juce::AudioChannelSet::mono();
    const auto stereo = juce::AudioChannelSet::stereo();
    const auto disabled = juce::AudioChannelSet::disabled();
    const std::array<juce::AudioChannelSet, numStrips> noAux { disabled, disabled, disabled, disabled, disabled };
    const std::array<juce::AudioChannelSet, numStrips> allAux { stereo, stereo, stereo, stereo, stereo };

    // ---- 確認用のキット、打点、ステム ----

    struct Tone
    {
        const char* cls;
        double hz, seconds, decaySeconds;
    };
    constexpr Tone tones[numStrips] = { { "kick", 60.0, 0.5, 0.12 }, { "snare", 330.0, 0.4, 0.08 }, { "hihat", 6000.0, 0.2, 0.03 },
                                        { "tom", 110.0, 0.5, 0.15 }, { "cymbal", 1000.0, 1.2, 2.0 } };

    bool writeWav (const juce::File& file, const juce::AudioBuffer<float>& buffer, double rate, int bits)
    {
        juce::WavAudioFormat wav;
        file.deleteFile();
        std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream> (file);
        auto writer = wav.createWriterFor (stream, juce::AudioFormatWriterOptions().withSampleRate (rate)
                                                       .withNumChannels (buffer.getNumChannels()).withBitsPerSample (bits)
                                                       .withSampleFormat (bits == 32 ? juce::AudioFormatWriterOptions::SampleFormat::floatingPoint
                                                                                     : juce::AudioFormatWriterOptions::SampleFormat::integral));
        return writer != nullptr && writer->writeFromAudioSampleBuffer (buffer, 0, buffer.getNumSamples());
    }

    /** 種類ごとに 1 音のキットを書いて、kit.json の場所を返す（PluginMixTest と同じキット）。 */
    juce::File writeTestKit (const juce::File& folder)
    {
        folder.createDirectory();
        auto* parts = new juce::DynamicObject();
        for (const auto& tone : tones)
        {
            const int n = (int) (tone.seconds * sampleRate);
            juce::AudioBuffer<float> buffer (1, n);
            const int fade = (int) (0.005 * sampleRate);
            for (int i = 0; i < n; ++i)
            {
                const double t = i / sampleRate;
                const double end = juce::jmin (1.0, (double) (n - 1 - i) / fade);
                buffer.setSample (0, i, (float) (0.5 * std::sin (juce::MathConstants<double>::twoPi * tone.hz * t) * std::exp (-t / tone.decaySeconds) * end));
            }
            const auto name = juce::String (tone.cls) + ".wav";
            if (! writeWav (folder.getChildFile (name), buffer, sampleRate, 24))
                return {};
            auto* layer = new juce::DynamicObject();
            layer->setProperty ("vel_lo", 1);
            layer->setProperty ("vel_hi", 127);
            layer->setProperty ("files", juce::Array<juce::var> { juce::var (name) });
            parts->setProperty (tone.cls, juce::Array<juce::var> { juce::var (layer) });
        }
        auto* root = new juce::DynamicObject();
        root->setProperty ("sr", (int) sampleRate);
        root->setProperty ("parts", juce::var (parts));
        root->setProperty ("lead_sec", 0.002);
        const auto kitJson = folder.getChildFile ("kit.json");
        return kitJson.replaceWithText (juce::JSON::toString (juce::var (root))) ? kitJson : juce::File();
    }

    /** ヘッダーの数字を、言われた通りに書いた WAV（PCM。中身は、無音の 64 バイト）。壊れたファイルの確かめ用。
        `rf64DataBytes` を渡すと、RF64 の形で書いて、データの長さ（64 bit）を、その値にする。 */
    bool writeRawWav (const juce::File& file, int channels, int rate, int bits, juce::uint32 dataBytes, const juce::int64* rf64DataBytes = nullptr)
    {
        juce::MemoryOutputStream out;
        const auto blockAlign = (juce::uint32) channels * (juce::uint32) bits / 8u;
        if (rf64DataBytes != nullptr)
        {
            out.write ("RF64", 4);
            out.writeInt (-1);
            out.write ("WAVE", 4);
            out.write ("ds64", 4);
            out.writeInt (28);
            out.writeInt64 (1000);           // RIFF の大きさ
            out.writeInt64 (*rf64DataBytes); // データの長さ
            out.writeInt64 (0);              // サンプルの数
            out.writeInt (0);                // 表の長さ
        }
        else
        {
            out.write ("RIFF", 4);
            out.writeInt (36 + 64);
            out.write ("WAVE", 4);
        }
        out.write ("fmt ", 4);
        out.writeInt (16);
        out.writeShort (1);
        out.writeShort ((short) (juce::uint16) channels);
        out.writeInt (rate);
        out.writeInt ((int) ((juce::uint32) rate * blockAlign));
        out.writeShort ((short) (juce::uint16) blockAlign);
        out.writeShort ((short) (juce::uint16) bits);
        out.write ("data", 4);
        out.writeInt ((int) dataBytes);
        out.writeRepeatedByte (0, 64);
        file.getParentDirectory().createDirectory();
        return file.replaceWithData (out.getData(), out.getDataSize());
    }

    /** 16 bit・モノラル・44.1 kHz の WAV（中身は、0.25 の 64 サンプル）に、付属の塊を 1 つ、データの塊の前に足したもの。
        塊の長さの欄には `statedBytes` を書き、中身は `bodyBytes` バイトの 0。壊れたファイルの確かめ用。 */
    bool writeWavWithChunk (const juce::File& file, const char* chunkId, juce::uint32 statedBytes, int bodyBytes)
    {
        juce::MemoryOutputStream out;
        const int padded = bodyBytes + (bodyBytes & 1);
        out.write ("RIFF", 4);
        out.writeInt (4 + (8 + 16) + (8 + padded) + (8 + 128));
        out.write ("WAVE", 4);
        out.write ("fmt ", 4);
        out.writeInt (16);
        out.writeShort (1);
        out.writeShort (1);
        out.writeInt (44100);
        out.writeInt (88200);
        out.writeShort (2);
        out.writeShort (16);
        out.write (chunkId, 4);
        out.writeInt ((int) statedBytes);
        out.writeRepeatedByte (0, (size_t) padded);
        out.write ("data", 4);
        out.writeInt (128);
        for (int i = 0; i < 64; ++i)
            out.writeShort (8192);
        file.getParentDirectory().createDirectory();
        return file.replaceWithData (out.getData(), out.getDataSize());
    }

    /** 16 bit・モノラル・44.1 kHz の AIFF（中身は、0.25 の 64 サンプル）に、INST の塊を、音の塊の前に足したもの。
        塊の長さの欄には `statedBytes` を書き、中身は 20 バイトの 0。 */
    bool writeAiffWithInst (const juce::File& file, juce::uint32 statedBytes)
    {
        juce::MemoryOutputStream out;
        out.write ("FORM", 4);
        out.writeIntBigEndian (4 + (8 + 18) + (8 + 20) + (8 + 8 + 128));
        out.write ("AIFF", 4);
        out.write ("COMM", 4);
        out.writeIntBigEndian (18);
        out.writeShortBigEndian (1);
        out.writeIntBigEndian (64);
        out.writeShortBigEndian (16);
        const unsigned char rate44100[10] = { 0x40, 0x0e, 0xac, 0x44, 0, 0, 0, 0, 0, 0 }; // 80 bit の浮動小数点
        out.write (rate44100, 10);
        out.write ("INST", 4);
        out.writeIntBigEndian ((int) statedBytes);
        out.writeRepeatedByte (0, 20);
        out.write ("SSND", 4);
        out.writeIntBigEndian (8 + 128);
        out.writeIntBigEndian (0);
        out.writeIntBigEndian (0);
        for (int i = 0; i < 64; ++i)
            out.writeShortBigEndian (8192);
        file.getParentDirectory().createDirectory();
        return file.replaceWithData (out.getData(), out.getDataSize());
    }

    /** 塊を 1 つ（名前、長さ、中身。中身が奇数バイトなら、0 を 1 つ足す）。`bigEndian` なら、長さを、上位のバイトから書く（AIFF）。 */
    juce::MemoryBlock audioChunk (const char* id, const juce::MemoryBlock& body, bool bigEndian = false)
    {
        juce::MemoryOutputStream out;
        out.write (id, 4);
        if (bigEndian)
            out.writeIntBigEndian ((int) body.getSize());
        else
            out.writeInt ((int) body.getSize());
        out.write (body.getData(), body.getSize());
        if (body.getSize() % 2 != 0)
            out.writeByte (0);
        return out.getMemoryBlock();
    }

    juce::MemoryBlock joined (std::initializer_list<juce::MemoryBlock> blocks)
    {
        juce::MemoryBlock all;
        for (const auto& block : blocks)
            all.append (block.getData(), block.getSize());
        return all;
    }

    juce::MemoryBlock repeatedBlock (const juce::MemoryBlock& block, int count)
    {
        juce::MemoryBlock all;
        all.ensureSize (block.getSize() * (size_t) count);
        for (int i = 0; i < count; ++i)
            all.copyFrom (block.getData(), (int) (block.getSize() * (size_t) i), block.getSize());
        return all;
    }

    juce::MemoryBlock textBlock (const std::string& text) { return juce::MemoryBlock (text.data(), text.size()); }

    /** 0.25 の `frames` 個を、整数の `bytes` バイト幅で書いたもの（1 バイトのとき、WAV は符号なし、AIFF は符号つき）。 */
    juce::MemoryBlock quarterPcm (int bytes, int frames, bool bigEndian)
    {
        juce::MemoryOutputStream out;
        for (int i = 0; i < frames; ++i)
        {
            if (bytes == 1)
            {
                out.writeByte ((char) (bigEndian ? 32 : 160));
                continue;
            }
            const juce::uint32 value = 0x20000000u >> (8 * (4 - bytes));
            for (int k = 0; k < bytes; ++k)
                out.writeByte ((char) ((value >> (8 * (bigEndian ? bytes - 1 - k : k))) & 0xffu));
        }
        return out.getMemoryBlock();
    }

    /** 16 bit の整数で、`frames` 個。i 番目（0 から）の値は (i + 1) ÷ 128（1 つずつ違うので、読む位置がずれると、値が合わない）。 */
    juce::MemoryBlock rampPcm16 (int frames, bool bigEndian)
    {
        juce::MemoryOutputStream out;
        for (int i = 0; i < frames; ++i)
        {
            if (bigEndian)
                out.writeShortBigEndian ((short) ((i + 1) * 256));
            else
                out.writeShort ((short) ((i + 1) * 256));
        }
        return out.getMemoryBlock();
    }

    /** `block` の `at` バイト目からの 4 バイトを、`value` に書き換えたもの（`bigEndian` なら、上位のバイトから）。 */
    juce::MemoryBlock withUint32At (juce::MemoryBlock block, size_t at, juce::uint32 value, bool bigEndian = false)
    {
        if (at + 4 <= block.getSize())
            for (size_t k = 0; k < 4; ++k)
                block[at + k] = (char) ((value >> (8 * (bigEndian ? 3 - k : k))) & 0xffu);
        return block;
    }

    /** `block` の頭の `bytes` バイト（途中で切れたファイル）。 */
    juce::MemoryBlock firstBytes (const juce::MemoryBlock& block, size_t bytes)
    {
        return juce::MemoryBlock (block.getData(), std::min (bytes, block.getSize()));
    }

    /** 単精度の値を、そのまま並べたもの（`bigEndian` なら、上位のバイトから）。 */
    juce::MemoryBlock floatData (const std::vector<float>& values, bool bigEndian = false)
    {
        juce::MemoryOutputStream out;
        for (const float value : values)
        {
            if (bigEndian)
                out.writeFloatBigEndian (value);
            else
                out.writeFloat (value);
        }
        return out.getMemoryBlock();
    }

    /** 拡張の形式（0xfffe）の WAV の、fmt の塊の残り（24 バイト）: 残りの長さ 22、有効なビット数、チャンネルの配置、細かい形式。 */
    juce::MemoryBlock extensibleTail (int validBits, bool isFloat)
    {
        juce::MemoryOutputStream out;
        out.writeShort (22);
        out.writeShort ((short) validBits);
        out.writeInt (4);
        const unsigned char guidTail[14] = { 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xaa, 0x00, 0x38, 0x9b, 0x71 };
        out.writeShort (isFloat ? 3 : 1);
        out.write (guidTail, sizeof (guidTail));
        return out.getMemoryBlock();
    }

    /** 言われた通りのヘッダーの WAV（壊れたファイル・変わったファイルの確かめ用）。`beforeData`・`afterData` は、データの塊の
        前と後ろに、そのまま書く。`bytesPerSecond` が負なら、サンプリング周波数 × 1 フレームのバイト数。`statedDataBytes` が
        負なら、データの長さの欄は、本当の長さ。 */
    juce::MemoryBlock wavBytes (int formatTag, int channels, int rate, int bits, const juce::MemoryBlock& data, const juce::MemoryBlock& beforeData = {},
                                const juce::MemoryBlock& afterData = {}, const juce::MemoryBlock& fmtTail = {}, juce::int64 bytesPerSecond = -1,
                                juce::int64 statedDataBytes = -1)
    {
        const int blockAlign = channels * ((bits + 7) / 8);
        juce::MemoryOutputStream fmt;
        fmt.writeShort ((short) (juce::uint16) formatTag);
        fmt.writeShort ((short) (juce::uint16) channels);
        fmt.writeInt (rate);
        fmt.writeInt ((int) (juce::uint32) (bytesPerSecond >= 0 ? bytesPerSecond : (juce::int64) rate * blockAlign));
        fmt.writeShort ((short) (juce::uint16) blockAlign);
        fmt.writeShort ((short) (juce::uint16) bits);
        fmt.write (fmtTail.getData(), fmtTail.getSize());
        juce::MemoryOutputStream dataChunk;
        dataChunk.write ("data", 4);
        dataChunk.writeInt ((int) (juce::uint32) (statedDataBytes >= 0 ? statedDataBytes : (juce::int64) data.getSize()));
        dataChunk.write (data.getData(), data.getSize());
        if (data.getSize() % 2 != 0)
            dataChunk.writeByte (0);
        const auto body = joined ({ textBlock ("WAVE"), audioChunk ("fmt ", fmt.getMemoryBlock()), beforeData, dataChunk.getMemoryBlock(), afterData });
        juce::MemoryOutputStream out;
        out.write ("RIFF", 4);
        out.writeInt ((int) body.getSize());
        out.write (body.getData(), body.getSize());
        return out.getMemoryBlock();
    }

    /** 言われた通りのヘッダーの AIFF（44.1 kHz）。`beforeSound` は、形の塊（COMM）と音の塊（SSND）の前に、そのまま書く。
        `commFirst` が false なら、音の塊を、形の塊より前に書く。`compression` を渡すと、AIFC の形で、圧縮の種類として書く。 */
    juce::MemoryBlock aiffBytes (int channels, int frames, int bits, const juce::MemoryBlock& data, const juce::MemoryBlock& beforeSound = {},
                                 bool commFirst = true, const char* compression = nullptr)
    {
        const unsigned char rate44100[10] = { 0x40, 0x0e, 0xac, 0x44, 0, 0, 0, 0, 0, 0 }; // 80 bit の浮動小数点
        juce::MemoryOutputStream comm;
        comm.writeShortBigEndian ((short) (juce::uint16) channels);
        comm.writeIntBigEndian (frames);
        comm.writeShortBigEndian ((short) (juce::uint16) bits);
        comm.write (rate44100, 10);
        if (compression != nullptr)
        {
            comm.write (compression, 4);
            comm.writeShort (0); // 空の名前
        }
        juce::MemoryOutputStream sound;
        sound.writeIntBigEndian (0);
        sound.writeIntBigEndian (0);
        sound.write (data.getData(), data.getSize());
        juce::MemoryOutputStream version;
        version.writeIntBigEndian ((int) 0xa2805140);
        const auto commChunk = audioChunk ("COMM", comm.getMemoryBlock(), true), soundChunk = audioChunk ("SSND", sound.getMemoryBlock(), true);
        const auto body = joined ({ textBlock (compression != nullptr ? "AIFC" : "AIFF"),
                                    compression != nullptr ? audioChunk ("FVER", version.getMemoryBlock(), true) : juce::MemoryBlock(), beforeSound,
                                    commFirst ? commChunk : soundChunk, commFirst ? soundChunk : commChunk });
        juce::MemoryOutputStream out;
        out.write ("FORM", 4);
        out.writeIntBigEndian ((int) body.getSize());
        out.write (body.getData(), body.getSize());
        return out.getMemoryBlock();
    }

   #if ! DRUM_TEST_GCC_UBSAN
    /** OGG（Vorbis）の中身（`frames` サンプルの、小さい正弦波）。 */
    juce::MemoryBlock oggBytes (int channels, double rate, int frames)
    {
        juce::MemoryBlock block;
        {
            juce::OggVorbisAudioFormat ogg;
            std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::MemoryOutputStream> (block, false);
            auto writer = ogg.createWriterFor (stream, juce::AudioFormatWriterOptions().withSampleRate (rate).withNumChannels (channels).withBitsPerSample (16));
            juce::AudioBuffer<float> buffer (channels, frames);
            for (int ch = 0; ch < channels; ++ch)
                for (int i = 0; i < frames; ++i)
                    buffer.setSample (ch, i, 0.25f * (float) std::sin (0.05 * (double) i * (double) (ch + 1)));
            if (writer == nullptr || ! writer->writeFromAudioSampleBuffer (buffer, 0, frames))
                return {};
        } // 書き手を消すと、残りが書かれる
        return block;
    }
   #endif

    bool allFinite (const juce::AudioBuffer<float>& buffer)
    {
        for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
            for (int i = 0; i < buffer.getNumSamples(); ++i)
                if (! std::isfinite (buffer.getSample (ch, i)))
                    return false;
        return true;
    }

    /** 4 秒ぶんの打点（全部の種類。強さもいろいろ。同じ時刻の打もある）。 */
    HitList makeHits()
    {
        HitList hits;
        for (int k = 0; k < 32; ++k)
            hits.push_back ({ 0.125 * k + 0.0031, drum::analysis::hihat, k % 2 == 0 ? 110 : 64 });
        for (int k = 0; k < 8; ++k)
            hits.push_back ({ 0.5 * k + 0.0017, drum::analysis::kick, 127 - 5 * k });
        for (int k = 0; k < 4; ++k)
            hits.push_back ({ 1.0 * k + 0.5008, drum::analysis::snare, 100 + 5 * k });
        hits.push_back ({ 0.0031, drum::analysis::cymbal, 120 }); // ハイハットと同じ時刻
        hits.push_back ({ 2.0, drum::analysis::cymbal, 90 });
        hits.push_back ({ 3.6, drum::analysis::tom, 96 });
        hits.push_back ({ 3.75, drum::analysis::tom, 80 });
        hits.push_back ({ 1.2345, drum::analysis::snare, -1 }); // 強さの無い打（100 として鳴る）
        drum::sortHits (hits);
        return hits;
    }

    /** 確認用のステム: 左右で違う、でたらめな値に、ゆっくりした山を掛けたもの（位置がずれると、すぐ分かる）。 */
    juce::AudioBuffer<float> makeStem (double seconds, double rate, int channels, juce::int64 seed)
    {
        const int n = (int) (seconds * rate);
        juce::AudioBuffer<float> buffer (channels, n);
        juce::Random random (seed);
        for (int ch = 0; ch < channels; ++ch)
            for (int i = 0; i < n; ++i)
                buffer.setSample (ch, i, (random.nextFloat() - 0.5f) * (0.3f + 0.2f * (float) std::sin (i * 0.0003 + ch)));
        return buffer;
    }

    // ---- DAW の代わり ----

    struct Event
    {
        int sample = 0;
        int note = 0;
        int velocity = 127;
    };

    std::unique_ptr<Processor> makeProcessor (const juce::File& kitJson)
    {
        auto p = std::make_unique<Processor>();
        juce::String error;
        if (kitJson != juce::File() && ! p->loadKit (kitJson, error))
            check (false, "確認用のキットを読める " + text (error));
        return p;
    }

    bool prepare (Processor& p, const juce::AudioChannelSet& main, const std::array<juce::AudioChannelSet, numStrips>& aux,
                  double rate = sampleRate, int blockSize = 256)
    {
        auto layout = p.getBusesLayout();
        layout.outputBuses.getReference (0) = main;
        for (int i = 0; i < numStrips; ++i)
            layout.outputBuses.getReference (1 + i) = aux[(size_t) i];
        if (! p.setBusesLayout (layout))
            return false;
        p.setRateAndBufferSizeDetails (rate, blockSize);
        p.prepareToPlay (rate, blockSize);
        return true;
    }

    /** processBlock を blockSize ずつ回して、全部の出力のチャンネルを返す。 */
    juce::AudioBuffer<float> render (Processor& p, const std::vector<Event>& events, int numSamples, int blockSize = 256, const Hook& beforeBlock = {})
    {
        const int channels = p.getTotalNumOutputChannels();
        juce::AudioBuffer<float> out (channels, numSamples);
        out.clear();
        juce::AudioBuffer<float> block (channels, blockSize);
        juce::MidiBuffer midi;
        for (int pos = 0; pos < numSamples; pos += blockSize)
        {
            const int n = juce::jmin (blockSize, numSamples - pos);
            juce::AudioBuffer<float> view (block.getArrayOfWritePointers(), channels, n);
            for (int ch = 0; ch < channels; ++ch) // ホストは、前の中身が残ったバッファを渡すことがある
                juce::FloatVectorOperations::fill (view.getWritePointer (ch), 0.25f, n);
            midi.clear();
            for (const auto& e : events)
                if (e.sample >= pos && e.sample < pos + n)
                    midi.addEvent (juce::MidiMessage::noteOn (10, e.note, (juce::uint8) e.velocity), e.sample - pos);
            if (beforeBlock)
                beforeBlock (pos);
            {
                const AllocationWatch watch;
                p.processBlock (view, midi);
            }
            for (int ch = 0; ch < channels; ++ch)
                out.copyFrom (ch, pos, view, ch, 0, n);
        }
        return out;
    }

    Signal channel (const juce::AudioBuffer<float>& out, int ch)
    {
        const auto* data = out.getReadPointer (ch);
        return Signal (data, data + out.getNumSamples());
    }

    Signal busChannel (const Processor& p, const juce::AudioBuffer<float>& out, int bus, int ch)
    {
        if (ch >= p.getChannelCountOfBus (false, bus))
            return {};
        return channel (out, p.getChannelIndexInProcessBlockBuffer (false, bus, ch));
    }

    double peak (const Signal& a, size_t from = 0)
    {
        double m = 0.0;
        for (size_t i = from; i < a.size(); ++i)
            m = std::max (m, (double) std::abs (a[i]));
        return m;
    }

    constexpr size_t toTheEnd = (size_t) -1;

    /** from から to の手前までの、差の最大。to を渡さなければ終わりまで（長さが違えば、大きな値）。to を渡したときは、
        どちらも to より長ければよい（長さの違う音の、頭の部分を比べる）。 */
    double maxDiff (const Signal& a, const Signal& b, size_t from = 0, size_t to = toTheEnd)
    {
        if (to == toTheEnd ? a.size() != b.size() : (a.size() < to || b.size() < to))
            return 1.0e9;
        double m = 0.0;
        for (size_t i = from; i < std::min (a.size(), to); ++i)
            m = std::max (m, (double) std::abs (a[i] - b[i]));
        return m;
    }

    double maxDiff (const juce::AudioBuffer<float>& a, const juce::AudioBuffer<float>& b, size_t from = 0)
    {
        if (a.getNumChannels() != b.getNumChannels())
            return 1.0e9;
        double m = 0.0;
        for (int ch = 0; ch < a.getNumChannels(); ++ch)
            m = std::max (m, maxDiff (channel (a, ch), channel (b, ch), from));
        return m;
    }

    /** 打点を、MIDI で送る形に直す（プレビューと同じ決め方: 時刻 × サンプリング周波数を、いちばん近い整数に）。from 秒より前の打は除き、
        残りを shift サンプルだけずらす。 */
    std::vector<Event> eventsFor (const HitList& hits, double rate = sampleRate, double fromSeconds = 0.0, juce::int64 shift = 0)
    {
        std::vector<Event> events;
        const auto fromSample = (juce::int64) std::llround (fromSeconds * rate);
        for (const auto& h : hits)
        {
            const auto at = (juce::int64) std::llround (h.time * rate);
            if (at >= fromSample)
                events.push_back ({ (int) (at - fromSample + shift), drum::analysis::midiNoteForClass (h.cls), drum::hitVelocity (h) });
        }
        return events;
    }

    bool sameHits (const HitList& a, const HitList& b, double timeTolerance = 0.0)
    {
        if (a.size() != b.size())
            return false;
        for (size_t i = 0; i < a.size(); ++i)
            if (std::abs (a[i].time - b[i].time) > timeTolerance || a[i].cls != b[i].cls || drum::hitVelocity (a[i]) != drum::hitVelocity (b[i]))
                return false;
        return true;
    }

    /** メッセージの仕組みを回しながら、条件が成り立つのを待つ。 */
    bool pumpUntil (const std::function<bool()>& done, int timeoutMs = 10000)
    {
        const auto start = juce::Time::getMillisecondCounter();
        while (! done())
        {
            if (juce::Time::getMillisecondCounter() - start > (juce::uint32) timeoutMs)
                return false;
            juce::MessageManager::getInstance()->runDispatchLoopUntil (10);
        }
        return true;
    }

    std::vector<std::uint8_t> readBytes (const juce::File& file)
    {
        juce::MemoryBlock block;
        file.loadFileAsData (block);
        const auto* data = static_cast<const std::uint8_t*> (block.getData());
        return std::vector<std::uint8_t> (data, data + block.getSize());
    }

    struct FixedTempo final : juce::AudioPlayHead
    {
        explicit FixedTempo (double b) : bpm (b) {}
        juce::Optional<PositionInfo> getPosition() const override
        {
            PositionInfo info;
            info.setBpm (bpm);
            return info;
        }
        double bpm;
    };

    // ---- 画面の確認の部品（`--snapshots` のとき） ----

    /** 種類ごとに 4 音（大きさ違い）のキット（音の一覧に、強さ別の層が並ぶ）。強さ 1〜127 は −30 〜 −3 dB。 */
    juce::File writeLayeredKit (const juce::File& folder)
    {
        folder.createDirectory();
        auto* parts = new juce::DynamicObject();
        auto* ranges = new juce::DynamicObject();
        const double levels[] = { 0.06, 0.14, 0.3, 0.6 };
        for (const auto& tone : tones)
        {
            juce::Array<juce::var> files;
            int index = 0;
            for (const double level : levels)
            {
                const int n = (int) (tone.seconds * sampleRate);
                juce::AudioBuffer<float> buffer (1, n);
                const int fade = (int) (0.005 * sampleRate);
                const double decay = tone.decaySeconds * (0.5 + 0.25 * index); // 大きい音ほど、長く鳴る
                for (int i = 0; i < n; ++i)
                {
                    const double t = i / sampleRate;
                    const double end = juce::jmin (1.0, (double) (n - 1 - i) / fade);
                    buffer.setSample (0, i, (float) (level * std::sin (juce::MathConstants<double>::twoPi * tone.hz * t) * std::exp (-t / decay) * end));
                }
                const auto name = juce::String (tone.cls) + "_" + juce::String (index++) + ".wav";
                if (! writeWav (folder.getChildFile (name), buffer, sampleRate, 24))
                    return {};
                files.add (name);
            }
            auto* layer = new juce::DynamicObject();
            layer->setProperty ("vel_lo", 1);
            layer->setProperty ("vel_hi", 127);
            layer->setProperty ("files", files);
            parts->setProperty (tone.cls, juce::Array<juce::var> { juce::var (layer) });
            ranges->setProperty (tone.cls, juce::Array<juce::var> { -30.0, -3.0 });
        }
        auto* root = new juce::DynamicObject();
        root->setProperty ("sr", (int) sampleRate);
        root->setProperty ("parts", juce::var (parts));
        root->setProperty ("lead_sec", 0.002);
        root->setProperty ("level_range_db", juce::var (ranges));
        const auto kitJson = folder.getChildFile ("kit.json");
        return kitJson.replaceWithText (juce::JSON::toString (juce::var (root))) ? kitJson : juce::File();
    }

    void saveSnapshot (juce::Component& component, const juce::File& folder, const char* name)
    {
        juce::MessageManager::getInstance()->runDispatchLoopUntil (150); // 画面がタイマーで状態を読むのを待つ
        // 2 倍の大きさで、ソフトウェアで描く（画面や GPU の無い計算機でも、同じように描ける）
        const float scale = 2.0f;
        juce::Image image (juce::Image::ARGB, juce::roundToInt (scale * (float) component.getWidth()),
                           juce::roundToInt (scale * (float) component.getHeight()), true, juce::SoftwareImageType());
        {
            juce::Graphics g (image);
            g.addTransform (juce::AffineTransform::scale (scale));
            component.paintEntireComponent (g, true);
        }
        const auto file = folder.getChildFile (name);
        file.deleteFile();
        juce::FileOutputStream out (file);
        if (out.openedOk())
            juce::PNGImageFormat().writeImageToStream (image, out);
    }

    template <typename Type>
    Type* findChild (juce::Component& parent)
    {
        for (auto* child : parent.getChildren())
            if (auto* found = dynamic_cast<Type*> (child))
                return found;
        return nullptr;
    }

    /** その ID のボタンを押す（押せる状態のときだけ。押したときの処理を、その場で呼ぶ）。 */
    bool pressId (juce::Component& parent, const char* id)
    {
        auto* button = dynamic_cast<juce::Button*> (parent.findChildWithID (id));
        if (button == nullptr || ! button->isEnabled() || button->onClick == nullptr)
            return false;
        button->onClick();
        return true;
    }

    /** その文字のボタンを押す（押せる状態のときだけ）。 */
    bool pressText (juce::Component& parent, const juce::String& buttonText)
    {
        for (auto* child : parent.getChildren())
            if (auto* button = dynamic_cast<juce::TextButton*> (child))
                if (button->getButtonText() == buttonText && button->isEnabled() && button->onClick != nullptr)
                {
                    button->onClick();
                    return true;
                }
        return false;
    }

    bool isOn (juce::Component& parent, const char* id)
    {
        auto* button = dynamic_cast<juce::Button*> (parent.findChildWithID (id));
        return button != nullptr && button->getToggleState();
    }

    bool isEnabledId (juce::Component& parent, const char* id)
    {
        auto* component = parent.findChildWithID (id);
        return component != nullptr && component->isEnabled();
    }

    /** 画面の直接の子の、見えている Label のどれかに、その文字が出ているか。 */
    bool showsText (juce::Component& parent, const juce::String& part)
    {
        for (auto* child : parent.getChildren())
            if (auto* label = dynamic_cast<juce::Label*> (child))
                if (label->isVisible() && label->getText().contains (part))
                    return true;
        return false;
    }

    /** マウスの出来事を作る（その部品の座標で）。 */
    juce::MouseEvent mouseAt (juce::Component& c, juce::Point<float> position, juce::Point<float> downPosition, bool dragged = false, int clicks = 1,
                              juce::ModifierKeys mods = juce::ModifierKeys (juce::ModifierKeys::leftButtonModifier))
    {
        const auto now = juce::Time::getCurrentTime();
        return juce::MouseEvent (juce::Desktop::getInstance().getMainMouseSource(), position, mods, juce::MouseInputSource::defaultPressure,
                                 juce::MouseInputSource::defaultOrientation, juce::MouseInputSource::defaultRotation,
                                 juce::MouseInputSource::defaultTiltX, juce::MouseInputSource::defaultTiltY, &c, &c, now, downPosition, now, clicks, dragged);
    }

    void click (juce::Component& c, juce::Point<float> position)
    {
        c.mouseDown (mouseAt (c, position, position));
        c.mouseUp (mouseAt (c, position, position));
    }

    void pump (int milliseconds = 120)
    {
        juce::MessageManager::getInstance()->runDispatchLoopUntil (milliseconds);
    }

    int indexOfHit (const HitList& hits, double time, int cls, double tolerance = 1.0e-9)
    {
        for (size_t i = 0; i < hits.size(); ++i)
            if (hits[i].cls == cls && std::abs (hits[i].time - time) <= tolerance)
                return (int) i;
        return -1;
    }

    void runScreenChecks (const juce::File& work, const juce::File& folder, const juce::File& stemFile, const HitList& hits);

    // ---- 検査 ----

    int run (juce::StringArray args)
    {
        drum::tools::useUtf8Console();
        juce::String snapshotText;
        if (const int flag = args.indexOf ("--snapshots"); flag >= 0 && flag + 1 < args.size())
        {
            snapshotText = args[flag + 1];
            args.removeRange (flag, 2);
        }
        if (args.size() != 1)
        {
            std::cerr << "使い方: PluginPreviewTest <作業フォルダ> [--snapshots <フォルダ>]" << std::endl;
            return 2;
        }
        const juce::ScopedJuceInitialiser_GUI juceInitialiser;
        const auto work = juce::File::getCurrentWorkingDirectory().getChildFile (args[0]);
        work.deleteRecursively();
        work.createDirectory();

        // キット（打点つき）、打点の無いキット、ステム
        const auto kitFolder = work.getChildFile (drum::utf8 ("キット"));
        const auto kitJson = writeTestKit (kitFolder);
        const auto bareKitJson = writeTestKit (work.getChildFile (drum::utf8 ("打点の無いキット")));
        const HitList written = makeHits();
        const bool wroteHits = drum::analysis::saveHitsMidi (written, drum::toStdPath (kitFolder.getChildFile ("hits.mid")), 120.0, 0.0);
        const auto stemBuffer = makeStem (5.0, sampleRate, 2, 1234);
        const auto stemFile = work.getChildFile (drum::utf8 ("ステム")).getChildFile ("drums.wav");
        stemFile.getParentDirectory().createDirectory();
        if (kitJson == juce::File() || bareKitJson == juce::File() || ! wroteHits || ! writeWav (stemFile, stemBuffer, sampleRate, 32))
        {
            std::cerr << "確認用のファイルを書けない: " << work.getFullPathName().toRawUTF8() << std::endl;
            return 1;
        }
        const Signal stemLeft = channel (stemBuffer, 0), stemRight = channel (stemBuffer, 1);
        const int total = (int) (5.2 * sampleRate);

        // ステムの i 番目のサンプルが出る位置は i + leadSamples。出力の位置 → ステムの値（範囲の外は 0）
        const auto stemAt = [] (const Signal& stem, juce::int64 outputIndex, juce::int64 stemOffset = 0)
        {
            const auto index = outputIndex - leadSamples + stemOffset;
            return index >= 0 && index < (juce::int64) stem.size() ? stem[(size_t) index] : 0.0f;
        };

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "1. 打点の MIDI ファイル" << std::endl;
        HitList hits;
        {
            juce::String error;
            const bool ok = drum::readHitsMidi (kitFolder.getChildFile ("hits.mid"), hits, error);
            check (ok && hits.size() == written.size(), "解析が書く形の hits.mid を読める（打 " + std::to_string (hits.size()) + " 個）" + text (error));
            // 書くときの刻みは 1/1920 秒（120 BPM、1 拍 960）
            HitList rounded (written);
            for (auto& h : rounded)
                h.time = std::nearbyint (h.time * 1920.0) / 1920.0;
            drum::sortHits (rounded);
            check (sameHits (hits, rounded, 1.0e-12), "時刻（書いたときの刻みに丸めた値）、種類、強さが戻る。強さの無い打は 100");
            const auto again = drum::analysis::hitsToMidi (hits, 120.0, 0.0);
            check (again == readBytes (kitFolder.getChildFile ("hits.mid")), "読んだ打点を書き直すと、同じバイト列（" + std::to_string (again.size()) + " バイト）");

            HitList none;
            check (! drum::readHitsMidi (work.getChildFile ("no_such.mid"), none, error) && error.isNotEmpty(), "無いファイルは、理由を付けて断る");
            work.getChildFile ("broken.mid").replaceWithText ("this is not a MIDI file");
            check (! drum::readHitsMidi (work.getChildFile ("broken.mid"), none, error) && none.empty(), "MIDI でないファイルは断る");

            // ほかの道具が書いた MIDI: 形式 1、テンポ 90、1 拍 480、ドラムマップの別のノート（35 = キック、40 = スネア、46 = ハイハット、57 = シンバル）、
            // ドラムでないノート（60）は捨てる
            juce::MidiMessageSequence tempoTrack, noteTrack;
            tempoTrack.addEvent (juce::MidiMessage::tempoMetaEvent (666667), 0.0); // 90 BPM
            const int notes[] = { 35, 40, 46, 57, 60 };
            for (int k = 0; k < 5; ++k)
            {
                noteTrack.addEvent (juce::MidiMessage::noteOn (10, notes[k], (juce::uint8) (50 + 10 * k)), 480.0 * k);
                noteTrack.addEvent (juce::MidiMessage::noteOff (10, notes[k]), 480.0 * k + 100.0);
            }
            juce::MidiFile other;
            other.setTicksPerQuarterNote (480);
            other.addTrack (tempoTrack);
            other.addTrack (noteTrack);
            const auto otherFile = work.getChildFile ("other.mid");
            {
                juce::FileOutputStream out (otherFile);
                other.writeTo (out, 1);
            }
            HitList fromOther;
            const bool readOther = drum::readHitsMidi (otherFile, fromOther, error);
            const HitList expected { { 0.0, drum::analysis::kick, 50 }, { 0.666667, drum::analysis::snare, 60 }, { 1.333334, drum::analysis::hihat, 70 },
                                     { 2.000001, drum::analysis::cymbal, 80 } };
            check (readOther && sameHits (fromOther, expected, 1.0e-9), "ほかの道具が書いた MIDI（形式 1、90 BPM、1 拍 480）も、テンポで秒に直して読む。ドラムでないノートは捨てる");
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "2. 打点を、状態に入れる文字列にする" << std::endl;
        {
            HitList awkward (hits);
            awkward.push_back ({ 1.0 / 3.0, drum::analysis::tom, 1 });
            awkward.push_back ({ 3599.999999999, drum::analysis::cymbal, 127 });
            awkward.push_back ({ 0.1 + 0.2, drum::analysis::kick, -1 });
            drum::sortHits (awkward);
            const auto encoded = drum::encodeHits (awkward);
            HitList decoded;
            const bool ok = drum::decodeHits (encoded, decoded);
            bool exact = ok && decoded.size() == awkward.size();
            for (size_t i = 0; exact && i < awkward.size(); ++i)
                exact = juce::exactlyEqual (decoded[i].time, awkward[i].time) && decoded[i].cls == awkward[i].cls && decoded[i].velocity == awkward[i].velocity;
            check (exact, "読み直すと、時刻（倍精度のまま）、種類、強さが同じ（" + std::to_string (awkward.size()) + " 打で " + std::to_string (encoded.length()) + " 文字）");
            HitList junk;
            check (! drum::decodeHits ("@@@ not base64 @@@", junk) && junk.empty(), "文字列が壊れていたら断る");
            check (! drum::decodeHits (encoded.dropLastCharacters (4), junk) && junk.empty(), "長さが合わなければ断る");
            HitList empty;
            check (drum::decodeHits (drum::encodeHits ({}), empty) && empty.empty(), "打が無いときは、空のまま");
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "3. 手直しと履歴" << std::endl;
        {
            drum::Transcription t;
            check (t.size() == 0 && ! t.isEdited() && ! t.canUndo() && ! t.canRedo(), "始めは空で、履歴も無い");
            t.reset (hits);
            const auto original = t.hits();
            check (t.size() == (int) hits.size() && ! t.isEdited() && ! t.canUndo(), "解析の結果を置く（履歴は無い）");

            const int added = t.add (2.2, drum::analysis::snare, 99);
            check (t.size() == (int) hits.size() + 1 && added >= 0 && juce::exactlyEqual ((*t.hits())[(size_t) added].time, 2.2) && t.isEdited() && t.canUndo(),
                   "打を足す（並びの中の正しい位置に入る。番号 " + std::to_string (added) + "）");
            bool sorted = true;
            for (size_t i = 1; i < t.hits()->size(); ++i)
                sorted = sorted && (*t.hits())[i - 1].time <= (*t.hits())[i].time;
            check (sorted, "足した後も、時刻の順");

            const int moved = t.move (added, 0.01, drum::analysis::tom);
            check (moved >= 0 && moved < added && (*t.hits())[(size_t) moved].cls == drum::analysis::tom && juce::exactlyEqual ((*t.hits())[(size_t) moved].time, 0.01)
                       && (*t.hits())[(size_t) moved].velocity == 99,
                   "打の時刻と種類を変える（位置が前に移る。強さはそのまま）");
            t.setVelocity (moved, 300);
            check ((*t.hits())[(size_t) moved].velocity == 127, "強さは 1〜127 に収める");
            t.remove (moved);
            check (t.size() == (int) hits.size() && ! t.isEdited(), "足した打を消すと、解析の結果と同じに戻る（「直してある」の印も消える）");

            t.undo();
            check (t.size() == (int) hits.size() + 1 && t.canRedo(), "元に戻す（消した打が戻る）");
            t.undo();
            t.undo();
            t.undo();
            check (t.hits() == original && ! t.canUndo(), "全部戻すと、最初の一覧そのもの");
            t.redo();
            t.redo();
            check (t.size() == (int) hits.size() + 1 && (*t.hits())[(size_t) moved].cls == drum::analysis::tom, "やり直す");
            t.add (1.0, drum::analysis::kick, 100);
            check (! t.canRedo(), "新しい手直しをすると、やり直しの分は消える");

            // ドラッグ: 細かい移動が続いても、履歴は 1 つ
            const auto before = t.hits();
            int index = 5;
            {
                const drum::Transcription::Gesture gesture (t);
                for (int step = 1; step <= 20; ++step)
                    index = t.move (index, (*before)[5].time + 0.001 * step, (*before)[5].cls);
            }
            check (juce::exactlyEqual ((*t.hits())[(size_t) index].time, (*before)[5].time + 0.02), "ドラッグの間の移動が効いている");
            t.undo();
            check (t.hits() == before, "ドラッグは、1 回の「元に戻す」で、始める前に戻る");

            t.revertToAnalysis();
            check (! t.isEdited() && sameHits (*t.hits(), hits) && t.canUndo(), "解析の結果に戻す（これも、元に戻せる）");
            t.undo();
            check (t.isEdited(), "「解析の結果に戻す」を、元に戻す");

            const int size = t.size();
            t.remove (-1);
            t.remove (size);
            t.setVelocity (size, 10);
            check (t.move (size + 3, 1.0, 0) == -1 && t.size() == size, "無い番号の打への操作は、何もしない");
            const int clamped = t.add (-5.0, 99, 0);
            check (juce::exactlyEqual ((*t.hits())[(size_t) clamped].time, 0.0) && (*t.hits())[(size_t) clamped].cls == drum::analysis::cymbal
                       && (*t.hits())[(size_t) clamped].velocity == 1,
                   "範囲の外の値（負の時刻、無い種類、強さ 0）は、端に寄せる");

            drum::Transcription many;
            many.reset (hits);
            for (int k = 0; k < drum::Transcription::maxHistory + 50; ++k)
                many.setVelocity (0, 1 + k % 127);
            int undone = 0;
            while (many.canUndo())
            {
                many.undo();
                ++undone;
            }
            check (undone == drum::Transcription::maxHistory, "履歴は " + std::to_string (drum::Transcription::maxHistory) + " 回まで（それより前は捨てる）");
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "4. 再現（B）: 打点でキットを鳴らす" << std::endl;
        juce::AudioBuffer<float> kitReference; // 打点を MIDI で送ったときの音（全部の出力）
        {
            auto host = makeProcessor (bareKitJson);
            prepare (*host, stereo, noAux);
            kitReference = render (*host, eventsFor (hits), total);
            check (peak (channel (kitReference, 0)) > 0.3, "比べる相手（同じ打点を MIDI で送った音）が鳴っている（ピーク " + fixed (peak (channel (kitReference, 0)), 3) + "）");

            auto p = makeProcessor (kitJson);
            check (sameHits (*p->transcription().hits(), hits), "キットを読むと、フォルダの hits.mid が打点になる（" + std::to_string (p->transcription().size()) + " 個）");
            check (p->stemFile() == juce::File() && p->stemAudio() == nullptr, "source.json の無いキットでは、元のステムは「無し」");
            check (std::abs (p->previewLength() - (hits.back().time + drum::Preview::tailSeconds)) < 1.0e-9,
                   "ステムが無いときの長さは、最後の打の 2 秒後（" + fixed (p->previewLength(), 3) + " 秒）");
            prepare (*p, stereo, noAux);
            const auto idle = render (*p, {}, 4096);
            check (peak (channel (idle, 0)) <= 0.0 && ! p->previewPlaying(), "再生を始めるまでは、何も鳴らない");

            p->setPreviewSource (PreviewSource::kit);
            p->setPreviewPlaying (true);
            const auto out = render (*p, {}, total);
            check (maxDiff (out, kitReference) <= 0.0, "プレビューで鳴らした音が、同じ打点を MIDI で送った音と同じ（差 " + sci (maxDiff (out, kitReference)) + "）");
            check (std::abs (p->previewPosition() - total / sampleRate) < 1.0e-9, "再生の位置が進む（" + fixed (p->previewPosition(), 3) + " 秒）");

            for (int blockSize : { 64, 1000, 4096 })
            {
                auto q = makeProcessor (kitJson);
                prepare (*q, stereo, noAux, sampleRate, blockSize);
                q->setPreviewPlaying (true);
                const auto other = render (*q, {}, total, blockSize);
                check (maxDiff (other, kitReference) <= 0.0, "ブロックの大きさ " + std::to_string (blockSize) + " でも同じ（差 " + sci (maxDiff (other, kitReference)) + "）");
            }

            // 48 kHz: 打の位置は、その周波数でのいちばん近いサンプル
            auto host48 = makeProcessor (bareKitJson);
            prepare (*host48, stereo, noAux, 48000.0);
            const int total48 = (int) (5.2 * 48000.0);
            const auto reference48 = render (*host48, eventsFor (hits, 48000.0), total48);
            auto p48 = makeProcessor (kitJson);
            prepare (*p48, stereo, noAux, 48000.0);
            p48->setPreviewPlaying (true);
            const auto out48 = render (*p48, {}, total48);
            check (maxDiff (out48, reference48) <= 0.0 && peak (channel (out48, 0)) > 0.3, "48 kHz でも同じ（差 " + sci (maxDiff (out48, reference48)) + "）");

            // ホストの MIDI と一緒でも鳴る（同じ打が、両方から来る ＝ 2 倍にはならない: 同じ種類の前の音を止めるので。ここでは、別の位置の打で確かめる）
            auto both = makeProcessor (kitJson);
            prepare (*both, stereo, noAux);
            both->setPreviewPlaying (true);
            const std::vector<Event> extra { { 30000, noteFor[3], 100 } };
            auto merged = eventsFor (hits);
            merged.push_back (extra[0]);
            std::stable_sort (merged.begin(), merged.end(), [] (const Event& a, const Event& b) { return a.sample < b.sample; });
            auto hostBoth = makeProcessor (bareKitJson);
            prepare (*hostBoth, stereo, noAux);
            const auto wantBoth = render (*hostBoth, merged, total);
            const auto gotBoth = render (*both, extra, total);
            check (maxDiff (gotBoth, wantBoth) <= 0.0, "ホストの MIDI と重なっても、位置の順に鳴らす（差 " + sci (maxDiff (gotBoth, wantBoth)) + "）");
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "5. 元のステム（A）" << std::endl;
        {
            auto p = makeProcessor (kitJson);
            p->setStemFile (stemFile);
            check (p->stemLoading() && p->stemAudio() == nullptr, "ステムは、裏で読む（読んでいる間は、まだ無い）");
            const bool loaded = pumpUntil ([&p] { return p->stemAudio() != nullptr; });
            check (loaded && p->stemMessage().isEmpty() && ! p->stemLoading(), "読み終わると、使えるようになる");
            if (! loaded)
                return 1;
            const auto stem = p->stemAudio();
            check (stem->numSamples() == stemBuffer.getNumSamples() && stem->audio.getNumChannels() == 2 && juce::exactlyEqual (stem->sampleRate, sampleRate)
                       && maxDiff (channel (stem->audio, 0), stemLeft) <= 0.0 && maxDiff (channel (stem->audio, 1), stemRight) <= 0.0,
                   "読んだ音は、ファイルのサンプルと同じ値（" + std::to_string (stem->numSamples()) + " サンプル、2 チャンネル）");
            bool peaksOk = stem->peakMax.size() == (size_t) ((stem->numSamples() + 255) / 256) && stem->peakMin.size() == stem->peakMax.size();
            for (size_t k = 0; peaksOk && k < stem->peakMax.size(); k += 97)
            {
                float lo = 1.0e9f, hi = -1.0e9f;
                for (size_t i = k * 256; i < std::min ((k + 1) * 256, stemLeft.size()); ++i)
                {
                    lo = std::min (lo, 0.5f * (stemLeft[i] + stemRight[i]));
                    hi = std::max (hi, 0.5f * (stemLeft[i] + stemRight[i]));
                }
                peaksOk = juce::exactlyEqual (stem->peakMin[k], lo) && juce::exactlyEqual (stem->peakMax[k], hi);
            }
            check (peaksOk, "波形の表（256 サンプルごとの、左右の平均の最小と最大）ができている（" + std::to_string (stem->peakMax.size()) + " 点）");
            check (std::abs (p->previewLength() - (5.0 + 0.002)) < 1.0e-9, "長さは、ステムの長さ（＋ 立ち上がりまでの 2 ms）: " + fixed (p->previewLength(), 3) + " 秒");

            prepare (*p, stereo, allAux);
            p->getState().getParameter (drum::mix::parameterId (1, drum::mix::Item::separateOut))->setValueNotifyingHost (1.0f); // スネアは個別の出力へ
            p->getState().getParameter ("gain")->setValueNotifyingHost (p->getState().getParameter ("gain")->convertTo0to1 (-12.0f));
            // 比べる相手: 同じ設定で B を鳴らしたときの、キットの音（全体の音量 −12 dB、スネアは個別の出力）
            auto kitOnly = makeProcessor (kitJson);
            prepare (*kitOnly, stereo, allAux);
            kitOnly->getState().getParameter (drum::mix::parameterId (1, drum::mix::Item::separateOut))->setValueNotifyingHost (1.0f);
            kitOnly->getState().getParameter ("gain")->setValueNotifyingHost (kitOnly->getState().getParameter ("gain")->convertTo0to1 (-12.0f));
            kitOnly->setPreviewPlaying (true);
            const auto kitOut = render (*kitOnly, {}, total);

            p->setPreviewSource (PreviewSource::stem);
            p->setPreviewPlaying (true);
            const auto out = render (*p, {}, total);
            const auto left = busChannel (*p, out, 0, 0), right = busChannel (*p, out, 0, 1);
            double worstAfter = 0.0, worstFade = 0.0;
            for (int i = 0; i < total; ++i)
            {
                if (i >= fadeSamples)
                {
                    worstAfter = std::max ({ worstAfter, (double) std::abs (left[(size_t) i] - stemAt (stemLeft, i)), (double) std::abs (right[(size_t) i] - stemAt (stemRight, i)) });
                }
                else
                {
                    // 始めの 10 ms は、キットからステムへ入れ替わる
                    const float m = (float) i / (float) fadeSamples;
                    const float want = busChannel (*kitOnly, kitOut, 0, 0)[(size_t) i] * (1.0f - m) + stemAt (stemLeft, i) * m;
                    worstFade = std::max (worstFade, (double) std::abs (left[(size_t) i] - want));
                }
            }
            check (worstAfter <= 0.0, "始めの 10 ms より後は、ステムのサンプルそのもの（" + std::to_string (leadSamples) + " サンプル遅らせて。差 " + sci (worstAfter)
                                          + "）。全体の音量（−12 dB）は掛からない");
            check (worstFade < 2.0e-6, "始めの 10 ms は、まっすぐな坂で入る（差 " + sci (worstFade) + "）");
            const auto snareBus = busChannel (*p, out, 2, 0);
            check (peak (busChannel (*kitOnly, kitOut, 2, 0)) > 0.05 && peak (snareBus, (size_t) fadeSamples) <= 0.0,
                   "A を聞いている間は、個別の出力にも、キットの音は出ない（B のときのピーク " + fixed (peak (busChannel (*kitOnly, kitOut, 2, 0)), 3) + "）");
            check (! p->previewPlaying() && p->previewPosition() <= 0.0, "ステムの終わりまで来たら、止まって、頭に戻る");

            // モノラルの出力
            auto monoP = makeProcessor (bareKitJson);
            monoP->setStemFile (stemFile);
            pumpUntil ([&monoP] { return monoP->stemAudio() != nullptr; });
            prepare (*monoP, mono, noAux);
            monoP->setPreviewSource (PreviewSource::stem);
            monoP->setPreviewPlaying (true);
            const auto monoOut = channel (render (*monoP, {}, 20000), 0);
            double worstMono = 0.0;
            for (int i = fadeSamples; i < 20000; ++i)
                worstMono = std::max (worstMono, (double) std::abs (monoOut[(size_t) i] - 0.5f * (stemAt (stemLeft, i) + stemAt (stemRight, i))));
            check (worstMono <= 0.0, "モノラルの出力には、左右の平均（差 " + sci (worstMono) + "）");

            // モノラルのステムは、左右に同じ音。サンプリング周波数の違うステム（48 kHz、1 kHz のサイン波）は、補間して出す
            const int n48 = 48000 * 2;
            juce::AudioBuffer<float> sine (1, n48);
            for (int i = 0; i < n48; ++i)
                sine.setSample (0, i, (float) (0.5 * std::sin (juce::MathConstants<double>::twoPi * 1000.0 * i / 48000.0)));
            const auto sineFile = work.getChildFile ("sine_48k.wav");
            writeWav (sineFile, sine, 48000.0, 24);
            auto sineP = makeProcessor (bareKitJson);
            sineP->setStemFile (sineFile);
            pumpUntil ([&sineP] { return sineP->stemAudio() != nullptr; });
            prepare (*sineP, stereo, noAux);
            sineP->setPreviewSource (PreviewSource::stem);
            sineP->setPreviewPlaying (true);
            const auto sineOut = render (*sineP, {}, 44100);
            double worstSine = 0.0;
            for (int i = fadeSamples; i < 44100; ++i)
                worstSine = std::max (worstSine, std::abs ((double) sineOut.getSample (0, i)
                                                           - 0.5 * std::sin (juce::MathConstants<double>::twoPi * 1000.0 * (i - leadSamples) / sampleRate)));
            check (worstSine < 1.0e-3 && maxDiff (channel (sineOut, 0), channel (sineOut, 1)) <= 0.0,
                   "48 kHz のモノラルのステムを 44.1 kHz で: 同じ高さで、左右に同じ音（サイン波との差 " + sci (worstSine) + "）");
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "6. 再生の途中で、A と B を入れ替える" << std::endl;
        {
            auto p = makeProcessor (kitJson);
            p->setStemFile (stemFile);
            pumpUntil ([&p] { return p->stemAudio() != nullptr; });
            prepare (*p, stereo, noAux);
            const int toStem = 256 * 80, toKit = 256 * 300; // 入れ替えるブロックの頭
            p->setPreviewSource (PreviewSource::kit);
            p->setPreviewPlaying (true);
            const auto out = render (*p, {}, total, 256, [&p, toStem, toKit] (int pos)
            {
                if (pos == toStem)
                    p->setPreviewSource (PreviewSource::stem);
                if (pos == toKit)
                    p->setPreviewSource (PreviewSource::kit);
            });
            const auto left = channel (out, 0);
            const auto kitLeft = channel (kitReference, 0);
            double worst = 0.0, worstInStem = 0.0, worstBack = 0.0;
            for (int i = 0; i < total; ++i)
            {
                float m = 0.0f; // 0 = キット、1 = ステム
                if (i >= toStem && i < toKit)
                    m = juce::jmin (1.0f, (float) (i - toStem) / (float) fadeSamples);
                else if (i >= toKit)
                    m = juce::jmax (0.0f, 1.0f - (float) (i - toKit) / (float) fadeSamples);
                const float want = kitLeft[(size_t) i] * (1.0f - m) + stemAt (stemLeft, i) * m;
                const double diff = std::abs (left[(size_t) i] - want);
                worst = std::max (worst, diff);
                if (i >= toStem + fadeSamples && i < toKit)
                    worstInStem = std::max (worstInStem, (double) std::abs (left[(size_t) i] - stemAt (stemLeft, i)));
                if (i >= toKit + fadeSamples)
                    worstBack = std::max (worstBack, (double) std::abs (left[(size_t) i] - kitLeft[(size_t) i]));
            }
            check (worst < 2.0e-6, "入れ替えは、10 ms のまっすぐな坂（キット ×（1 − m）＋ ステム × m との差 " + sci (worst) + "）");
            check (worstInStem <= 0.0, "A に入れ替えた後は、ステムのサンプルそのもの（差 " + sci (worstInStem) + "）");
            check (worstBack <= 0.0, "B に戻した後は、止めずに鳴らし続けたときの音そのもの（シンバルの余韻も途中から。差 " + sci (worstBack) + "）");
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "7. 位置を飛ばす、終わり、止める" << std::endl;
        {
            // B: 1 秒のあたりで、2.5 秒へ飛ぶ
            auto p = makeProcessor (kitJson);
            prepare (*p, stereo, noAux);
            p->setPreviewPlaying (true);
            const int jumpAt = 256 * 170;
            const double jumpTo = 2.5;
            const int length = 256 * 400;
            const auto out = render (*p, {}, length, 256, [&p, jumpAt, jumpTo] (int pos)
            {
                if (pos == jumpAt)
                    p->seekPreview (jumpTo);
            });
            check (maxDiff (channel (out, 0), channel (kitReference, 0), 0, (size_t) jumpAt) <= 0.0, "飛ぶ前は、頭から鳴らしたときと同じ");
            auto host = makeProcessor (bareKitJson);
            prepare (*host, stereo, noAux);
            const auto after = render (*host, eventsFor (hits, sampleRate, jumpTo, jumpAt), length);
            const int chokeFade = 220; // 飛ぶ前に鳴っていた音は、5 ms（220 サンプル）で消える
            const size_t settled = (size_t) (jumpAt + chokeFade);
            // ここは「全サンプルが同じ値」にはならない: 飛ぶ前の音が消えるまでの間に鳴り始めた音は、エンジンの中の置き場所（ボイスの
            // 番号）が、頭から鳴らしたときと違う。重なった音を足す順が変わるので、掛け算と足し算を 1 つの命令（FMA）でするコンパイラ
            // （CI の Linux の GCC 15。手元は -mfma で再現）では、丸めが 1 つ変わる（2.98e-08 = 0.25〜0.5 の値の、最後の 1 桁）
            const double jumpDiff = maxDiff (channel (out, 0), channel (after, 0), settled);
            check (jumpDiff < 2.0e-6 && peak (channel (out, 0), settled) > 0.3,
                   "飛んだ後は、2.5 秒からの打が鳴る（飛んだ先からの打を MIDI で送った音との差 " + sci (jumpDiff) + "）");
            // 消えていく間の音 = 飛んだ先の音 ＋ 飛ばなかったときの音 ×（1 から 0 へ、まっすぐな坂）
            double worstFade = 0.0, oldPeak = 0.0;
            for (int i = jumpAt; i < jumpAt + chokeFade; ++i)
            {
                const float old = kitReference.getSample (0, i);
                const float want = after.getSample (0, i) + old * (1.0f - (float) (i - jumpAt) / (float) chokeFade);
                worstFade = std::max (worstFade, (double) std::abs (out.getSample (0, i) - want));
                oldPeak = std::max (oldPeak, (double) std::abs (old));
            }
            check (worstFade < 2.0e-6 && oldPeak > 0.05,
                   "飛ぶ前に鳴っていた音（ピーク " + fixed (oldPeak, 3) + "）は、プチッと切れずに、5 ms の坂で消える（差 " + sci (worstFade) + "）");
            check (std::abs (p->previewPosition() - (jumpTo + (length - jumpAt) / sampleRate)) < 1.0e-9, "位置は、飛んだ先から進む（" + fixed (p->previewPosition(), 3) + " 秒）");

            // 止めている間に位置を変える → そこから鳴る
            auto q = makeProcessor (kitJson);
            prepare (*q, stereo, noAux);
            q->seekPreview (2.5);
            check (std::abs (q->previewPosition() - 2.5) < 1.0e-12, "止めている間も、位置を変えられる（すぐ読める）");
            render (*q, {}, 512);
            check (std::abs (q->previewPosition() - 2.5) < 1.0e-9 && ! q->previewPlaying(), "止めている間は、位置は進まない");
            q->setPreviewPlaying (true);
            const auto fromMiddle = render (*q, {}, 256 * 100);
            auto host2 = makeProcessor (bareKitJson);
            prepare (*host2, stereo, noAux);
            const auto middleReference = render (*host2, eventsFor (hits, sampleRate, 2.5, 0), 256 * 100);
            check (maxDiff (fromMiddle, middleReference) <= 0.0, "2.5 秒から再生すると、そこからの打が鳴る（差 " + sci (maxDiff (fromMiddle, middleReference)) + "）");

            // 終わり: ステムが無いとき、最後の打の 2 秒後で止まって、頭に戻る
            q->seekPreview (hits.back().time + 1.9);
            render (*q, {}, 256 * 40);
            check (! q->previewPlaying() && q->previewPosition() <= 0.0, "終わりまで来たら、止まって、頭に戻る");
            q->setPreviewPlaying (true);
            const auto again = render (*q, {}, 256 * 60);
            const double againDiff = maxDiff (channel (again, 0), channel (kitReference, 0), 0, (size_t) (256 * 60));
            check (againDiff <= 0.0 && q->previewPlaying(), "もう一度再生すると、頭から鳴る（頭から鳴らした音との差 " + sci (againDiff) + "）");

            // A: 飛ぶときは、10 ms で消してから飛び、10 ms で戻す。止めるときも 10 ms で消す。打点のあるキットで確かめる:
            // その間、裏で鳴らしているキットの音が漏れない
            auto a = makeProcessor (kitJson);
            a->setStemFile (stemFile);
            pumpUntil ([&a] { return a->stemAudio() != nullptr; });
            prepare (*a, stereo, allAux);
            a->getState().getParameter (drum::mix::parameterId (0, drum::mix::Item::separateOut))->setValueNotifyingHost (1.0f); // キックは個別の出力へ
            a->setPreviewSource (PreviewSource::stem);
            a->setPreviewPlaying (true);
            const int seekAt = 256 * 60, stopAt = 256 * 200, stemLength = 256 * 260;
            const double seekTo = 3.0;
            const auto aOut = render (*a, {}, stemLength, 256, [&a, seekAt, stopAt, seekTo] (int pos)
            {
                if (pos == seekAt)
                    a->seekPreview (seekTo);
                if (pos == stopAt)
                    a->setPreviewPlaying (false);
            });
            const auto stemOut = busChannel (*a, aOut, 0, 0);
            // 頼んだブロックから 441 サンプルで消え、消えた次のブロックの頭（頼んでから 512 サンプル後）で飛ぶ
            const int jumped = seekAt + 512;
            const auto offset = (juce::int64) std::llround (seekTo * sampleRate) - jumped;
            double worst = 0.0;
            for (int i = fadeSamples; i < stemLength; ++i)
            {
                float want = 0.0f;
                if (i < seekAt)
                    want = stemAt (stemLeft, i);
                else if (i < seekAt + fadeSamples)
                    want = stemAt (stemLeft, i) * (1.0f - (float) (i - seekAt) / (float) fadeSamples);
                else if (i < jumped)
                    want = 0.0f;
                else if (i < stopAt)
                    want = stemAt (stemLeft, i, offset) * juce::jmin (1.0f, (float) (i - jumped) / (float) fadeSamples);
                else
                    want = stemAt (stemLeft, i, offset) * juce::jmax (0.0f, 1.0f - (float) (i - stopAt) / (float) fadeSamples);
                worst = std::max (worst, (double) std::abs (stemOut[(size_t) i] - want));
            }
            check (worst < 2.0e-6, "A で飛ぶ: 10 ms で消してから飛び、10 ms で戻す。止めるときも 10 ms で消す。その間も、裏で鳴らしているキットの音は漏れない（差 "
                                       + sci (worst) + "）");
            check (peak (busChannel (*a, aOut, 1, 0), (size_t) fadeSamples) <= 0.0, "個別の出力（キック）にも、漏れない");
            const double stopped = a->previewPosition();
            const auto afterStop = render (*a, {}, 8192);
            check (! a->previewPlaying() && std::abs (a->previewPosition() - stopped) < 1.0e-12, "止めた後は、位置は進まない（" + fixed (stopped, 3) + " 秒）");
            check (peak (channel (afterStop, 0)) <= 0.0 && peak (busChannel (*a, afterStop, 1, 0)) <= 0.0,
                   "A の途中で止めた後、裏で鳴らしていたキットの音（シンバルの余韻など）が出てこない");
            a->audition (38, 100);
            auto host3 = makeProcessor (bareKitJson);
            prepare (*host3, stereo, allAux);
            const auto auditioned = render (*a, {}, 8192);
            const auto wantAuditioned = render (*host3, { { 0, 38, 100 } }, 8192);
            check (maxDiff (channel (auditioned, 0), channel (wantAuditioned, 0)) <= 0.0 && peak (channel (auditioned, 0)) > 0.1,
                   "止めた後は、キットの音はふつうに出る（試し打ち。差 " + sci (maxDiff (channel (auditioned, 0), channel (wantAuditioned, 0))) + "）");

            // B の途中で止める: 新しい打は鳴らないが、鳴っていた音は、最後まで鳴る（切らない）
            auto b = makeProcessor (kitJson);
            prepare (*b, stereo, noAux);
            b->setPreviewPlaying (true);
            const int stopB = 256 * 20; // 0.116 秒（シンバル、キック、ハイハットが鳴っている）
            const auto bOut = render (*b, {}, 256 * 300, 256, [&b, stopB] (int pos)
            {
                if (pos == stopB)
                    b->setPreviewPlaying (false);
            });
            auto host4 = makeProcessor (bareKitJson);
            prepare (*host4, stereo, noAux);
            std::vector<Event> early;
            for (const auto& e : eventsFor (hits))
                if (e.sample < stopB)
                    early.push_back (e);
            const auto wantB = render (*host4, early, 256 * 300);
            check (maxDiff (bOut, wantB) <= 0.0 && peak (channel (bOut, 0), (size_t) stopB + 4410) > 0.01,
                   "B の途中で止めると、新しい打は鳴らず、鳴っていた音は最後まで鳴る（" + std::to_string (early.size()) + " 打だけを送った音との差 "
                       + sci (maxDiff (bOut, wantB)) + "）");

            // A の途中で、ステムを差し替える（解析が終わって、次のステムに切り替わる場面）: 鳴っているステムを 10 ms で消してから、次を出す
            const auto secondStem = makeStem (2.0, sampleRate, 2, 4321);
            const auto secondFile = work.getChildFile ("second.wav");
            writeWav (secondFile, secondStem, sampleRate, 32);
            auto c = makeProcessor (bareKitJson);
            c->setStemFile (stemFile);
            pumpUntil ([&c] { return c->stemAudio() != nullptr; });
            prepare (*c, stereo, noAux);
            c->setPreviewSource (PreviewSource::stem);
            c->setPreviewPlaying (true);
            render (*c, {}, 256 * 40);
            c->setStemFile (secondFile); // 前のステムは、ここで外れる（次のステムは、裏で読んでいる）
            const auto swapOut = channel (render (*c, {}, 256 * 4), 0);
            const int swapAt = 256 * 40;
            double worstSwap = 0.0;
            for (int i = 0; i < 256 * 4; ++i)
            {
                const float want = stemAt (stemLeft, swapAt + i) * juce::jmax (0.0f, 1.0f - (float) i / (float) fadeSamples);
                worstSwap = std::max (worstSwap, (double) std::abs (swapOut[(size_t) i] - want));
            }
            check (worstSwap < 2.0e-6, "A の途中でステムを外すと、鳴っているステムは、プチッと切れずに 10 ms で消える（差 " + sci (worstSwap) + "）");
            check (! c->previewPlaying() && c->previewPosition() <= 0.0, "鳴らすもの（ステムも打点も）が無くなったら、止まって、頭に戻る");
            const bool swapped = pumpUntil ([&c, &secondFile] { return c->stemAudio() != nullptr && c->stemAudio()->file == secondFile; });
            c->setPreviewPlaying (true);
            const auto second = channel (render (*c, {}, 256 * 8), 0);
            double worstSecond = 0.0;
            const Signal secondLeft = channel (secondStem, 0);
            for (int i = fadeSamples; i < 256 * 8; ++i)
                worstSecond = std::max (worstSecond, (double) std::abs (second[(size_t) i] - stemAt (secondLeft, i)));
            check (swapped && worstSecond <= 0.0 && peak (second) > 0.05, "次のステムが載ってから再生すると、それが頭から鳴る（差 " + sci (worstSecond) + "）");

            // キットを読み直す（解析が終わって、キット・打点・ステムが入れ替わる場面）と、プレビューは止まって、頭に戻る
            auto d = makeProcessor (kitJson);
            prepare (*d, stereo, noAux);
            d->setPreviewPlaying (true);
            render (*d, {}, 256 * 100);
            juce::String loadError;
            const bool reloaded = d->loadKit (kitJson, loadError);
            check (reloaded && ! d->previewPlaying() && d->previewPosition() <= 0.0, "キットを読み込むと、プレビューは止まって、頭に戻る");
            render (*d, {}, 256 * 100); // 前のキットの音が消えるのを待つ
            d->setPreviewPlaying (true);
            const auto fromTop = render (*d, {}, 256 * 60);
            check (maxDiff (channel (fromTop, 0), channel (kitReference, 0), 0, (size_t) (256 * 60)) <= 0.0, "もう一度再生すると、頭から鳴る");
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "8. 再生の途中の手直し" << std::endl;
        HitList editedHits;
        juce::MemoryBlock editedState;
        juce::AudioBuffer<float> editedReference;
        {
            auto p = makeProcessor (kitJson);
            p->setStemFile (stemFile);
            pumpUntil ([&p] { return p->stemAudio() != nullptr; });
            prepare (*p, stereo, noAux);
            p->setPreviewPlaying (true);
            const int editAt = 256 * 100; // 0.58 秒のあたり
            const auto out = render (*p, {}, total, 256, [&p, editAt] (int pos)
            {
                if (pos != editAt)
                    return;
                p->editHits ([] (drum::Transcription& t)
                {
                    t.add (1.111, drum::analysis::tom, 120);  // 先の打を足す
                    const auto list = t.hits();
                    for (int i = 0; i < (int) list->size(); ++i)
                        if ((*list)[(size_t) i].cls == drum::analysis::cymbal && std::abs ((*list)[(size_t) i].time - 2.0) < 1.0e-3)
                        {
                            t.remove (i); // 2 秒のシンバルを消す
                            break;
                        }
                });
                p->beginHitGesture();
                for (int step = 1; step <= 5; ++step)
                    p->editHits ([step] (drum::Transcription& t)
                    {
                        const auto list = t.hits();
                        for (int i = 0; i < (int) list->size(); ++i)
                            if ((*list)[(size_t) i].cls == drum::analysis::snare && (*list)[(size_t) i].time > 1.4 && (*list)[(size_t) i].time < 1.6)
                            {
                                t.move (i, 1.5008 + 0.01 * step, drum::analysis::snare); // 1.5 秒のスネアを、0.05 秒後ろへ（ドラッグ）
                                break;
                            }
                    });
                p->endHitGesture();
            });
            editedHits = *p->transcription().hits();
            check ((int) editedHits.size() == (int) hits.size() && p->transcription().isEdited(), "打を 1 つ足し、1 つ消し、1 つ動かした（" + std::to_string (editedHits.size()) + " 個）");
            auto host = makeProcessor (bareKitJson);
            prepare (*host, stereo, noAux);
            editedReference = render (*host, eventsFor (editedHits), total);
            check (maxDiff (out, kitReference, 0) > 0.01, "手直しの後の音は、前と違う");
            check (maxDiff (channel (out, 0), channel (kitReference, 0), 0, (size_t) editAt) <= 0.0
                       && maxDiff (channel (out, 0), channel (editedReference, 0), (size_t) editAt) <= 0.0,
                   "手直しは、次のブロックから効く（その先は、直した打点を MIDI で送った音と同じ）");
            p->editHits ([] (drum::Transcription& t) { t.undo(); });
            check ((int) p->transcription().size() == (int) hits.size() && p->transcription().canRedo(), "ドラッグは、1 回の「元に戻す」で戻る");
            p->editHits ([] (drum::Transcription& t) { t.redo(); });
            p->getStateInformation (editedState);
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "9. 状態の保存と復元" << std::endl;
        {
            auto q = std::make_unique<Processor>();
            q->setStateInformation (editedState.getData(), (int) editedState.getSize());
            check (q->currentKitFile() == kitJson && q->stemFile() == stemFile, "キットの場所と、元のステムの場所が戻る");
            bool exact = q->transcription().hits()->size() == editedHits.size();
            for (size_t i = 0; exact && i < editedHits.size(); ++i)
                exact = juce::exactlyEqual ((*q->transcription().hits())[i].time, editedHits[i].time) && (*q->transcription().hits())[i].cls == editedHits[i].cls
                        && (*q->transcription().hits())[i].velocity == editedHits[i].velocity;
            check (exact, "直した打点が、同じ値で戻る（" + std::to_string (editedHits.size()) + " 個）");
            check (q->transcription().isEdited() && sameHits (*q->transcription().analysisHits(), hits), "「解析の結果に戻す」の行き先は、キットのフォルダの hits.mid");
            check (pumpUntil ([&q] { return q->stemAudio() != nullptr; }), "元のステムも読み込まれる");
            prepare (*q, stereo, noAux);
            q->setPreviewPlaying (true);
            const auto out = render (*q, {}, total);
            check (maxDiff (out, editedReference) <= 0.0, "復元した後の B の音が、保存する前と同じ（差 " + sci (maxDiff (out, editedReference)) + "）");
            juce::MemoryBlock again;
            q->getStateInformation (again);
            check (again == editedState, "保存し直すと、同じ中身（" + std::to_string (again.getSize()) + " バイト）");
            q->editHits ([] (drum::Transcription& t) { t.revertToAnalysis(); });
            check (sameHits (*q->transcription().hits(), hits) && ! q->transcription().isEdited(), "解析の結果に戻せる");

            // 段階 3 までの形の状態（打点も、ステムの場所も無い）: 打点は hits.mid、ステムは source.json
            auto xml = juce::AudioProcessor::getXmlFromBinary (editedState.getData(), (int) editedState.getSize());
            check (xml != nullptr && xml->hasAttribute ("hits") && xml->hasAttribute ("stemPath"), "状態に、打点と、ステムの場所が入っている");
            if (xml != nullptr)
            {
                xml->removeAttribute ("hits");
                xml->removeAttribute ("stemPath");
                juce::MemoryBlock old;
                juce::AudioProcessor::copyXmlToBinary (*xml, old);
                auto r = std::make_unique<Processor>();
                r->setStateInformation (old.getData(), (int) old.getSize());
                check (sameHits (*r->transcription().hits(), hits) && ! r->transcription().isEdited() && r->stemFile() == juce::File(),
                       "段階 3 までの形の状態: 打点は、キットのフォルダの hits.mid から。ステムは「無し」");
                auto* source = new juce::DynamicObject();
                source->setProperty ("stem", stemFile.getFullPathName());
                kitFolder.getChildFile ("source.json").replaceWithText (juce::JSON::toString (juce::var (source)));
                auto s = std::make_unique<Processor>();
                s->setStateInformation (old.getData(), (int) old.getSize());
                check (s->stemFile() == stemFile, "キットのフォルダに source.json があれば、ステムの場所は、そこから（日本語の入ったパス）");
            }

            // メッセージスレッド以外からの復元: パラメータはすぐ戻り、キット・打点・ステムは、メッセージスレッドで読み込む
            auto t = std::make_unique<Processor>();
            std::thread other ([&t, &editedState] { t->setStateInformation (editedState.getData(), (int) editedState.getSize()); });
            other.join();
            check (t->currentKitFile() == juce::File() && t->transcription().size() == 0, "別のスレッドから渡された状態は、その場では読み込まない");
            juce::MemoryBlock early;
            t->getStateInformation (early);
            check (early == editedState, "読み込む前に保存し直しても、渡された状態がそのまま出る");
            const bool applied = pumpUntil ([&t, &kitJson] { return t->currentKitFile() == kitJson; });
            check (applied && sameHits (*t->transcription().hits(), editedHits) && t->stemFile() == stemFile, "メッセージスレッドが回ると、キット・打点・ステムが読み込まれる");

            // こわれた状態
            auto broken = std::make_unique<Processor>();
            if (xml != nullptr)
            {
                auto bad = juce::AudioProcessor::getXmlFromBinary (editedState.getData(), (int) editedState.getSize());
                bad->setAttribute ("hits", "@@@@");
                juce::MemoryBlock block;
                juce::AudioProcessor::copyXmlToBinary (*bad, block);
                broken->setStateInformation (block.getData(), (int) block.getSize());
                check (sameHits (*broken->transcription().hits(), hits), "状態の打点が壊れていたら、キットのフォルダの hits.mid を使う");
            }
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "10. キットとステムの出し入れ" << std::endl;
        {
            auto p = makeProcessor (kitJson); // 9 節で source.json を書いた
            check (p->stemFile() == stemFile && sameHits (*p->transcription().hits(), hits), "キットを読むと、フォルダの打点と、source.json のステムが付いてくる");
            pumpUntil ([&p] { return p->stemAudio() != nullptr; });
            p->editHits ([] (drum::Transcription& t) { t.add (0.5, 0, 100); });
            juce::String error;
            p->loadKit (bareKitJson, error);
            check (p->transcription().size() == 0 && p->stemFile() == juce::File() && p->stemAudio() == nullptr && ! p->transcription().canUndo(),
                   "別のキットを読むと、前のキットの打点・ステム・履歴は持ち越さない");
            p->loadKit (kitJson, error);
            pumpUntil ([&p] { return p->stemAudio() != nullptr; });
            p->useBuiltInKit();
            check (p->transcription().size() == 0 && p->stemFile() == juce::File() && p->stemAudio() == nullptr && p->previewLength() <= 0.0,
                   "仮の音に戻すと、打点もステムも「無し」");
            prepare (*p, stereo, noAux);
            p->setPreviewPlaying (true);
            render (*p, {}, 512);
            check (! p->previewPlaying(), "打点もステムも無いときは、再生を押しても、すぐ止まる");

            p->setStemFile (work.getChildFile ("no_such.wav"));
            check (p->stemAudio() == nullptr && ! p->stemLoading() && p->stemMessage().contains (drum::utf8 ("見つからない")), "ステムが見つからないときは、知らせる: " + text (p->stemMessage()));
            p->setPreviewSource (PreviewSource::stem);
            p->editHits ([] (drum::Transcription& t) { t.add (0.01, drum::analysis::kick, 127); });
            p->setPreviewPlaying (true);
            const auto withoutStem = render (*p, {}, 4096);
            check (peak (channel (withoutStem, 0)) > 0.01, "A を選んでいても、ステムが無ければ、キットの音を出す（無音にしない）");

            // 長すぎるステム（10 分まで）: 8 kHz、8 bit、モノラルで 601 秒
            juce::AudioBuffer<float> longBuffer (1, 8000 * 601);
            longBuffer.clear();
            const auto longFile = work.getChildFile ("long.wav");
            writeWav (longFile, longBuffer, 8000.0, 8);
            p->setStemFile (longFile);
            pumpUntil ([&p] { return ! p->stemLoading(); });
            check (p->stemAudio() == nullptr && p->stemMessage().contains (drum::utf8 ("長すぎる")), "長すぎるステムは断る: " + text (p->stemMessage()));
            work.getChildFile ("not_audio.wav").replaceWithText ("hello");
            p->setStemFile (work.getChildFile ("not_audio.wav"));
            pumpUntil ([&p] { return ! p->stemLoading(); });
            check (p->stemAudio() == nullptr && p->stemMessage().isNotEmpty(), "音声でないファイルは断る: " + text (p->stemMessage()));

            // 数でない値（NaN、無限大）の入った float の WAV: 「元のステム」もキットの音も、サンプルをそのまま鳴らすので、読み込まない
            auto nanBuffer = makeStem (2.0, sampleRate, 2, 78);
            nanBuffer.setSample (1, 1000, std::numeric_limits<float>::quiet_NaN());
            nanBuffer.setSample (0, 2000, std::numeric_limits<float>::infinity());
            const auto nanFile = work.getChildFile ("nan.wav");
            const bool wroteNanStem = writeWav (nanFile, nanBuffer, sampleRate, 32);
            p->setStemFile (nanFile);
            pumpUntil ([&p] { return ! p->stemLoading(); });
            check (wroteNanStem && p->stemAudio() == nullptr && p->stemMessage().contains (drum::utf8 ("数でない値（NaN や無限大）が 2 個")),
                   "数でない値の入ったステムは断る: " + text (p->stemMessage()));
            auto loudBuffer = makeStem (2.0, sampleRate, 2, 79);
            loudBuffer.applyGain (8.0f); // ±1 を超える値は、数なので、読む
            const auto loudFile = work.getChildFile ("loud.wav");
            const bool wroteLoudStem = writeWav (loudFile, loudBuffer, sampleRate, 32);
            p->setStemFile (loudFile);
            pumpUntil ([&p] { return ! p->stemLoading(); });
            check (wroteLoudStem && p->stemAudio() != nullptr && p->stemMessage().isEmpty(), "±1 を超える値のステムは、読む: " + text (p->stemMessage()));
            const auto nanKitJson = writeTestKit (work.getChildFile ("nan_kit"));
            juce::AudioBuffer<float> nanTone (1, 2048);
            nanTone.clear();
            nanTone.setSample (0, 100, std::numeric_limits<float>::quiet_NaN());
            const bool wroteNanTone = writeWav (nanKitJson.getSiblingFile (juce::String (tones[0].cls) + ".wav"), nanTone, sampleRate, 32);
            const auto kitBefore = p->currentKit();
            juce::String nanKitError;
            const bool loadedNanKit = p->loadKit (nanKitJson, nanKitError);
            check (wroteNanTone && ! loadedNanKit && nanKitError.contains (drum::utf8 ("数でない値（NaN や無限大）が 1 個")) && p->currentKit() == kitBefore,
                   "数でない値の入ったキットの音は断る（前のキットのまま）: " + text (nanKitError));

            // 続けて選び直す: 最後に選んだものが残る。読み込みの途中で閉じても、待たされない
            const auto bigBuffer = makeStem (120.0, sampleRate, 2, 77);
            const auto bigFile = work.getChildFile ("big.wav");
            writeWav (bigFile, bigBuffer, sampleRate, 16);
            p->setStemFile (bigFile);
            p->setStemFile (stemFile);
            const bool settled = pumpUntil ([&p] { return p->stemAudio() != nullptr; });
            check (settled && p->stemAudio()->file == stemFile && p->stemMessage().isEmpty(), "続けて選び直すと、最後に選んだステムが載る");
            auto closing = makeProcessor (bareKitJson);
            closing->setStemFile (bigFile);
            const auto start = juce::Time::getMillisecondCounterHiRes();
            closing = nullptr;
            const double closeSeconds = (juce::Time::getMillisecondCounterHiRes() - start) / 1000.0;
            check (closeSeconds < 2.0, "120 秒のステムを読んでいる途中で閉じても、すぐ閉じる（" + fixed (closeSeconds, 3) + " 秒）");
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "11. MIDI の書き出し" << std::endl;
        {
            auto p = makeProcessor (kitJson);
            prepare (*p, stereo, noAux);
            render (*p, {}, 256);
            check (p->hostTempo() <= 0.0 && juce::exactlyEqual (p->exportTempo(), 120.0), "ホストがテンポを知らせないときは、120 で書く");
            const auto file120 = work.getChildFile ("export_120.mid");
            juce::String error;
            check (p->exportMidi (file120, error) && readBytes (file120) == readBytes (kitFolder.getChildFile ("hits.mid")),
                   "手直しの前の打点を 120 で書くと、解析が書いた hits.mid と同じバイト列");

            FixedTempo tempo (140.0);
            p->setPlayHead (&tempo);
            render (*p, {}, 256);
            check (juce::exactlyEqual (p->hostTempo(), 140.0) && juce::exactlyEqual (p->exportTempo(), 140.0), "ホストのテンポ（140）を拾う");
            p->editHits ([] (drum::Transcription& t) { t.add (4.321, drum::analysis::snare, 77); });
            const auto dragged = p->exportMidiForDrag (error);
            check (dragged != juce::File() && dragged.existsAsFile() && dragged.getParentDirectory() == kitFolder && dragged.getFileName().endsWith ("_140bpm.mid"),
                   "ドラッグ用の MIDI は、キットのフォルダに、テンポの入った名前で書く: " + text (dragged.getFileName()));
            juce::MidiFile midi;
            {
                juce::FileInputStream in (dragged);
                midi.readFrom (in);
            }
            const auto current = *p->transcription().hits();
            std::vector<juce::int64> ticks;
            int tempoMicros = 0;
            for (int t = 0; t < midi.getNumTracks(); ++t)
                for (int i = 0; i < midi.getTrack (t)->getNumEvents(); ++i)
                {
                    const auto& m = midi.getTrack (t)->getEventPointer (i)->message;
                    if (m.isNoteOn())
                        ticks.push_back ((juce::int64) std::llround (m.getTimeStamp()));
                    if (m.isTempoMetaEvent())
                        tempoMicros = juce::roundToInt (m.getTempoSecondsPerQuarterNote() * 1.0e6);
                }
            bool ticksOk = ticks.size() == current.size();
            for (size_t i = 0; ticksOk && i < current.size(); ++i)
                ticksOk = ticks[i] == (juce::int64) std::nearbyint (current[i].time * 140.0 / 60.0 * 960.0);
            check (midi.getTimeFormat() == 960 && tempoMicros == 428571 && ticksOk,
                   "テンポ 140、1 拍 960 で、打の位置は 時刻 × 140 ÷ 60 × 960 の拍（140 のプロジェクトに置くと、元の時刻に重なる）");
            HitList back;
            check (drum::readHitsMidi (dragged, back, error) && sameHits (back, current, 4.0e-4), "書いた MIDI を読み直すと、同じ打点（時刻の差は、刻みの半分 0.22 ms と、テンポの丸めの分まで）");

            // キットのフォルダに書けないとき（ここでは、同じ名前のフォルダを置いて、書けなくする）は、一時フォルダに書く
            dragged.deleteFile();
            dragged.createDirectory();
            const auto fallback = p->exportMidiForDrag (error);
            check (fallback != juce::File() && fallback.existsAsFile() && fallback.getParentDirectory() != kitFolder && fallback.getFileName() == dragged.getFileName()
                       && readBytes (fallback).size() > 100,
                   "キットのフォルダに書けないときは、一時フォルダに書く: " + text (fallback.getFullPathName()));
            fallback.deleteFile();
            dragged.deleteRecursively();

            FixedTempo odd (97.5);
            p->setPlayHead (&odd);
            render (*p, {}, 256);
            const auto oddFile = p->exportMidiForDrag (error);
            check (oddFile.getFileName().endsWith ("_97.50bpm.mid"), "半端なテンポは、小数 2 桁で名前に入れる: " + text (oddFile.getFileName()));
            p->setPlayHead (nullptr);

            auto builtIn = std::make_unique<Processor>();
            error = {};
            const bool wroteEmpty = builtIn->exportMidi (work.getChildFile ("empty.mid"), error);
            check (! wroteEmpty && error.isNotEmpty() && ! work.getChildFile ("empty.mid").existsAsFile(), "打が無いときは、書かずに知らせる: " + text (error));
            builtIn->editHits ([] (drum::Transcription& t) { t.add (0.5, drum::analysis::kick, 100); });
            const auto temp = builtIn->exportMidiForDrag (error);
            check (temp != juce::File() && temp.existsAsFile() && temp.getFileName() == "drums_120bpm.mid", "仮の音のキットのときは、一時フォルダに書く: " + text (temp.getFullPathName()));
            temp.deleteFile();
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "12. 画面からの試し打ち" << std::endl;
        {
            auto p = makeProcessor (bareKitJson);
            prepare (*p, stereo, noAux);
            p->audition (38, 90);
            p->audition (49, 127);
            const auto out = render (*p, {}, 8192);
            auto host = makeProcessor (bareKitJson);
            prepare (*host, stereo, noAux);
            const auto want = render (*host, { { 0, 38, 90 }, { 0, 49, 127 } }, 8192);
            check (maxDiff (out, want) <= 0.0 && peak (channel (out, 0)) > 0.1, "試し打ちは、次のブロックの頭で、MIDI のノートと同じに鳴る（差 " + sci (maxDiff (out, want)) + "）");
            // 受け渡しの入れ物（64 個）より多く頼んでも、こわれない（入らない分は捨てる）。その後も、ふつうに鳴る
            auto flooded = makeProcessor (bareKitJson);
            prepare (*flooded, stereo, noAux);
            for (int i = 0; i < 200; ++i)
                flooded->audition (36, 100);
            render (*flooded, {}, 44100);
            flooded->audition (38, 90);
            flooded->audition (49, 127);
            auto host2 = makeProcessor (bareKitJson);
            prepare (*host2, stereo, noAux);
            render (*host2, { { 0, 36, 100 } }, 44100);
            const auto afterFlood = render (*flooded, {}, 8192);
            const auto wantAfterFlood = render (*host2, { { 0, 38, 90 }, { 0, 49, 127 } }, 8192);
            check (maxDiff (afterFlood, wantAfterFlood) <= 0.0 && peak (channel (afterFlood, 0)) > 0.1,
                   "入れ物（64 個）より多く頼んでも、こわれない。その後の試し打ちも、同じに鳴る（差 " + sci (maxDiff (afterFlood, wantAfterFlood)) + "）");
            auto quiet = makeProcessor (bareKitJson);
            prepare (*quiet, stereo, noAux);
            for (int i = 0; i < 64; ++i)
                quiet->audition (36, 100);
            juce::Thread::sleep (600);
            check (peak (channel (render (*quiet, {}, 4096), 0)) <= 0.0, "音を鳴らす処理が止まっていた間（0.5 秒より前）の試し打ちは、後からまとめて鳴らさない");
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "13. 音を鳴らす処理を別のスレッドで回したまま、操作を重ねる" << std::endl;
        {
            auto p = makeProcessor (kitJson);
            pumpUntil ([&p] { return p->stemAudio() != nullptr; });
            prepare (*p, stereo, allAux);
            const auto otherStem = work.getChildFile ("other_stem.wav");
            writeWav (otherStem, makeStem (3.0, 48000.0, 1, 99), 48000.0, 16);

            std::atomic<bool> stop { false };
            std::atomic<int> blocks { 0 };
            std::atomic<bool> finite { true };
            std::thread audio ([&p, &stop, &blocks, &finite]
            {
                const int channels = p->getTotalNumOutputChannels();
                juce::AudioBuffer<float> buffer (channels, 256);
                juce::MidiBuffer midi;
                while (! stop.load())
                {
                    midi.clear();
                    if (blocks.load() % 50 == 0)
                        midi.addEvent (juce::MidiMessage::noteOn (10, 36, (juce::uint8) 100), 3);
                    {
                        const AllocationWatch watch;
                        p->processBlock (buffer, midi);
                    }
                    for (int ch = 0; ch < channels; ++ch)
                        if (! std::isfinite (buffer.getMagnitude (ch, 0, 256)) || buffer.getMagnitude (ch, 0, 256) > 8.0f)
                            finite.store (false);
                    blocks.fetch_add (1);
                }
            });
            std::atomic<bool> stopState { false };
            std::atomic<int> stateRounds { 0 }, stateRestores { 0 }, roundsDone { 0 };
            std::thread stateThread ([&p, &stopState, &stateRounds, &stateRestores, &roundsDone, &editedState]
            {
                // ホストによっては、状態の保存と復元を、別のスレッドから呼ぶ。
                // 復元は、下の操作 1 回につき、多くて 1 回にする: 復元のたびに、メッセージスレッドは、キットを読み直す。読み直すより速く
                // 復元を送り続けると、メッセージスレッドが、復元の処理だけで埋まって、操作が進まなくなる（Linux の JUCE は、たまっている
                // 知らせを、空になるまで続けて配る ＝ juce_Messaging_linux.cpp）。スレッドの検査を付けたビルドは、読み直しが遅いので、
                // そうなることがある（2026-12-26 に、クラウドの機械で、23 分たっても、操作 144 回のうち 26 回しか進まなかった。
                // 同じ日の CI の機械では、この節の全部で 11 秒。止まっていたのではなく、検査の作りのせい）
                int restoredInRound = -1;
                while (! stopState.load())
                {
                    juce::MemoryBlock block;
                    p->getStateInformation (block);
                    const int round = roundsDone.load();
                    if (stateRounds.load() % 4 == 3 && round != restoredInRound)
                    {
                        restoredInRound = round;
                        p->setStateInformation (editedState.getData(), (int) editedState.getSize());
                        stateRestores.fetch_add (1);
                    }
                    stateRounds.fetch_add (1);
                    std::this_thread::sleep_for (std::chrono::milliseconds (3));
                }
            });

            // 操作は、決まった回数だけ回す（検査を付けたビルドは遅いので、時間では切らない。キットの差し替えも 6 回入る）
            juce::Random random (4);
            const int numRounds = 144;
            int rounds = 0;
            juce::String error;
            p->setPreviewPlaying (true);
            while (rounds < numRounds)
            {
                switch (rounds % 8)
                {
                    case 0: p->setPreviewSource (PreviewSource::stem); break;
                    case 1:
                    {
                        // 乱数は、1 つずつ先に引く（1 つの呼び出しの引数の中で 3 つ引くと、引く順がコンパイラで変わる）
                        const double time = random.nextDouble() * 5.0;
                        const int cls = random.nextInt (5);
                        const int velocity = 1 + random.nextInt (127);
                        p->editHits ([time, cls, velocity] (drum::Transcription& t) { t.add (time, cls, velocity); });
                        break;
                    }
                    case 2: p->seekPreview (random.nextDouble() * 4.0); break;
                    case 3: p->setPreviewSource (PreviewSource::kit); break;
                    case 4: p->editHits ([] (drum::Transcription& t) { if (t.size() > 0) t.remove (t.size() / 2); }); break;
                    case 5: p->setStemFile (rounds % 16 == 5 ? otherStem : stemFile); break;
                    case 6: p->setPreviewPlaying (true); p->audition (38, 100); break;
                    case 7:
                        if (rounds % 24 == 7)
                            p->loadKit (rounds % 48 == 7 ? bareKitJson : kitJson, error);
                        else
                            p->editHits ([] (drum::Transcription& t) { t.undo(); });
                        break;
                    default: break;
                }
                ++rounds;
                roundsDone.store (rounds);
                juce::MessageManager::getInstance()->runDispatchLoopUntil (5);
            }
            stopState.store (true);
            stateThread.join();
            stop.store (true);
            audio.join();
            pumpUntil ([] { return false; }, 100); // 残っている知らせ（ステムの読み込み、状態の読み込み）を流す
            check (finite.load() && blocks.load() > 100 && rounds == numRounds && stateRounds.load() > 20 && stateRestores.load() >= 5,
                   "こわれない、音が数でない値にならない（ブロック " + std::to_string (blocks.load()) + " 個、操作 " + std::to_string (rounds) + " 回、状態の保存 "
                       + std::to_string (stateRounds.load()) + " 回、復元 " + std::to_string (stateRestores.load()) + " 回）");
            p->setPreviewPlaying (false);
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "14. 音を鳴らす処理の中の、メモリの確保と解放" << std::endl;
       #if DRUM_WATCH_ALLOCATIONS
        check (watchedAllocations.load() == 0 && watchedFrees.load() == 0,
               "ここまでの processBlock の中で、メモリを確保も解放もしていない（確保 " + std::to_string (watchedAllocations.load()) + " 回、解放 "
                   + std::to_string (watchedFrees.load()) + " 回）");
        {
            const AllocationWatch watch;
            auto* leak = new int[16];
            leak[0] = failures;
            std::cout << "";
            delete[] leak;
        }
        check (watchedAllocations.load() >= 1 && watchedFrees.load() >= 1, "見張りは働いている（わざと確保して解放すると、数える）");
       #else
        std::cout << "  （この環境では数えない: glibc の Linux で、検査を付けていないビルドだけ）" << std::endl;
       #endif

        if (snapshotText.isNotEmpty())
        {
            std::cout << "15. 画面" << std::endl;
            const auto folder = juce::File::getCurrentWorkingDirectory().getChildFile (snapshotText);
            folder.createDirectory();
            runScreenChecks (work, folder, stemFile, hits);
            std::cout << "  " << text (folder.getFullPathName()) << std::endl;
        }

        // ------------------------------------------------------------------------------------------------------------
        std::cout << "16. 壊れたファイル" << std::endl;
        {
           #if DRUM_WATCH_ALLOCATIONS
            const int allocationsBefore = watchedAllocations.load(), freesBefore = watchedFrees.load();
           #endif
            const auto brokenFolder = work.getChildFile (drum::utf8 ("壊れたファイル"));
            brokenFolder.createDirectory();
            const auto deepText = [] (int depth) { return juce::String::repeatedString ("[", depth) + juce::String::repeatedString ("]", depth); };

            // JSON を読む所の共通の守り（JsonFile.h）
            check (drum::jsonDepth (R"({"a": [1, {"b": "[[[[{{{{"}], "c": '[[['})") == 3, "入れ子の深さ: 文字列の中のかっこは、数えない");
            check (drum::jsonDepth (R"(["\"[[[[", "\\", [[]]])") == 3, "入れ子の深さ: 文字列の中の \\\" と \\\\ を読み飛ばす");
            check (drum::jsonDepth ("") == 0 && drum::jsonDepth ("]]]][[") == 2, "入れ子の深さ: 空の文字列は 0。閉じるかっこが多くても、負にならない");
            juce::var value;
            const auto jsonFile = brokenFolder.getChildFile ("any.json");
            jsonFile.replaceWithText (deepText (drum::maxJsonDepth));
            auto read = drum::readJsonFile (jsonFile, value);
            check (read.wasOk() && value.isArray(), "入れ子が " + std::to_string (drum::maxJsonDepth) + " 段の JSON は、読む");
            jsonFile.replaceWithText (deepText (drum::maxJsonDepth + 1));
            read = drum::readJsonFile (jsonFile, value);
            check (read.failed() && read.getErrorMessage().contains (drum::utf8 ("入れ子が深すぎる")) && value.isVoid(),
                   "入れ子が " + std::to_string (drum::maxJsonDepth + 1) + " 段の JSON は、断る: " + text (read.getErrorMessage()));
            jsonFile.replaceWithText (deepText (100000));
            read = drum::readJsonFile (jsonFile, value);
            check (read.failed() && value.isVoid(), "入れ子が 10 万段の JSON は、読み手に渡さずに断る（渡すと、スタックがあふれる）: " + text (read.getErrorMessage()));
            jsonFile.replaceWithText ("");
            const bool refusedEmpty = drum::readJsonFile (jsonFile, value).failed();
            const bool refusedMissing = drum::readJsonFile (brokenFolder.getChildFile ("no_such.json"), value).failed();
            check (refusedEmpty && refusedMissing, "空のファイルと、無いファイルは、断る");
            jsonFile.replaceWithText ("{\"a\": [1, 2");
            read = drum::readJsonFile (jsonFile, value);
            check (read.failed() && value.isVoid(), "途中で切れた JSON は、断る: " + text (read.getErrorMessage()));

            // 桁の多すぎる数: JUCE の読み手は、数の頭の数字の並びを 64 bit の整数に、指数を 32 bit の整数に、あふれを確かめずに足し込む
            {
                const char* const fineNumbers[] = { "[9223372036854775807, -9223372036854775807]", "[0009223372036854775807]", "[0.99999999999999999999999999999]",
                                                    "[1e000000000000000000000000000009, 1.5e-123456789, 2E+308]", "[\"123456789012345678901234567890\", \"1e99999999999\"]",
                                                    "{\"a\": 1.0e-5, \"b\": [-12, 3.25, 44100]}" };
                const char* const hugeNumbers[] = { "[9223372036854775808]", "[-9223372036854775808]", "[12345678901234567890]", "[12345678901234567890.5e-3]",
                                                    "[1e1234567890]", "[1E+1234567890]", "{\"a\": 2.5e-12345678901}" };
                bool fineOk = true, hugeOk = true;
                for (const auto* fineText : fineNumbers)
                    fineOk = fineOk && ! drum::jsonShape (fineText).hugeNumber;
                for (const auto* hugeText : hugeNumbers)
                    hugeOk = hugeOk && drum::jsonShape (hugeText).hugeNumber;
                jsonFile.replaceWithText ("{\"sr\": 44100, \"lead_sec\": 1e1234567890}");
                read = drum::readJsonFile (jsonFile, value);
                const bool refusedHuge = read.failed() && read.getErrorMessage().contains (drum::utf8 ("数の桁が多すぎる")) && value.isVoid();
                jsonFile.replaceWithText (fineNumbers[0]);
                read = drum::readJsonFile (jsonFile, value);
                check (fineOk && hugeOk && refusedHuge && read.wasOk() && value.isArray() && value[0] == juce::var ((juce::int64) 9223372036854775807LL),
                       "桁の多すぎる数（64 bit の整数に収まらない整数、指数が 10 桁以上）のある JSON は、断る。64 bit の整数の上限・長い小数・9 桁の指数は、読む: "
                           + text (read.getErrorMessage()));
            }

            // 外から来た文（ほかのライブラリの例外の文）: UTF-8 として正しくないバイトと、途中の 0 は、「?」に置き換える（Text.h）
            {
                const auto lossy = drum::utf8Lossy (std::string ("ab\xff\xfe" "cd\0ef\xc0\xbc\xe6\x97", 13));
                const std::string japanese = "日本語 abc";
                check (lossy == juce::String ("ab??cd?ef????") && drum::utf8Lossy (japanese) == drum::utf8 (japanese) && drum::utf8Lossy ({}).isEmpty(),
                       "正しくないバイトの入った文は、そのバイトを「?」に置き換えて読む（" + text (lossy) + "）。正しい文は、そのまま");
            }

            // 項目（名前と値の組）の数。JUCE の読み手は、名前の違う項目が多いと、時間が、数の 2 乗で伸びる
            check (drum::jsonShape (R"({"a": [1, {"b": ":::"}], "c": ':', "d\":": 2})").members == 4, "項目の数: 文字列の中の : は、数えない");
            const auto pairsText = [] (juce::int64 pairs) // 同じ名前の項目 2 つの表を、並べたもの（読み手の時間は、数に比例）
            {
                juce::MemoryOutputStream out;
                out << "[";
                for (juce::int64 i = 0; i < pairs / 2; ++i)
                    out << (i > 0 ? "," : "") << "{\"a\":1,\"b\":2}";
                out << "]";
                return out.toString();
            };
            jsonFile.replaceWithText (pairsText (drum::maxJsonMembers));
            read = drum::readJsonFile (jsonFile, value);
            check (read.wasOk() && value.isArray() && value.size() == (int) (drum::maxJsonMembers / 2),
                   "項目が " + std::to_string (drum::maxJsonMembers) + " 個の JSON は、読む");
            jsonFile.replaceWithText (pairsText (drum::maxJsonMembers + 2));
            read = drum::readJsonFile (jsonFile, value);
            check (read.failed() && read.getErrorMessage().contains (drum::utf8 ("項目が多すぎる")) && value.isVoid(),
                   "項目が " + std::to_string (drum::maxJsonMembers + 2) + " 個の JSON は、断る: " + text (read.getErrorMessage()));
            const auto manyNamesText = [] (int names) // 名前の違う項目が並んだ表（読み手に渡すと、時間が、数の 2 乗で伸びる）
            {
                juce::MemoryOutputStream out;
                out << "{\"parts\": {";
                for (int i = 0; i < names; ++i)
                    out << (i > 0 ? "," : "") << "\"c" << i << "\":[]";
                out << "}}";
                return out.toString();
            };

            // kit.json の形
            auto p = makeProcessor (bareKitJson);
            const auto kitBefore = p->currentKit();
            struct BadText
            {
                const char* name;
                juce::String json;
                const char* expected;
            };
            const BadText badKits[] = {
                { "array", "[]", "kit.json を読めない" },
                { "parts_array", "{\"parts\": []}", "parts が無い" },
                { "parts_number", "{\"parts\": 3}", "parts が無い" },
                { "deep", "{\"parts\": " + deepText (100000) + "}", "入れ子が深すぎる" },
                { "many_names", manyNamesText (400000), "項目が多すぎる" },
                { "empty", "", "kit.json を読めない" },
                { "not_json", "hello", "kit.json を読めない" },
                { "no_sounds", "{\"parts\": {\"kick\": [{\"files\": []}], \"snare\": 5, \"hihat\": [7, [8]]}}", "音が無い" },
            };
            for (const auto& bad : badKits)
            {
                const auto file = brokenFolder.getChildFile (juce::String ("kit_") + bad.name).getChildFile ("kit.json");
                file.getParentDirectory().createDirectory();
                file.replaceWithText (bad.json);
                juce::String error;
                const bool loaded = p->loadKit (file, error);
                check (! loaded && error.contains (drum::utf8 (bad.expected)) && p->currentKit() == kitBefore,
                       std::string ("壊れた kit.json は断る（") + bad.name + "。前のキットのまま）: " + text (error.substring (0, 60)));
            }

            // キットの音と、ステムの、壊れたヘッダー（JUCE の読み手は、ヘッダーの言う数を、そのまま返す）
            const juce::int64 negativeBytes = -8;
            struct BadWav
            {
                const char* name;
                int channels, rate, bits;
                juce::uint32 dataBytes;
                const juce::int64* rf64DataBytes;
                const char* expected;
            };
            const BadWav badWavs[] = {
                { "channels_65535", 65535, 44100, 16, 64, nullptr, "ヘッダーが壊れている（チャンネル数" },
                { "channels_200", 200, 44100, 8, 64, nullptr, "ヘッダーが壊れている（チャンネル数 200" },
                { "rate_4MHz", 1, 4000000, 16, 64, nullptr, "ヘッダーが壊れている（サンプリング周波数" },
                { "rf64_negative", 1, 44100, 16, 0xffffffffu, &negativeBytes, "ヘッダーが壊れている（長さ -4" },
            };
            for (const auto& bad : badWavs)
            {
                // キットの音として
                const auto badKitJson = writeTestKit (brokenFolder.getChildFile (juce::String ("wav_") + bad.name));
                const bool wrote = writeRawWav (badKitJson.getSiblingFile ("kick.wav"), bad.channels, bad.rate, bad.bits, bad.dataBytes, bad.rf64DataBytes);
                juce::String error;
                const bool loaded = p->loadKit (badKitJson, error);
                check (wrote && ! loaded && error.contains (drum::utf8 (bad.expected)) && p->currentKit() == kitBefore,
                       std::string ("ヘッダーの壊れたキットの音は断る（") + bad.name + "。前のキットのまま）: " + text (error.upToFirstOccurrenceOf (":", false, false)));
                // ステムとして（プレビューの読み手と、解析の読み手）
                const auto badStem = badKitJson.getSiblingFile ("kick.wav");
                p->setStemFile (badStem);
                pumpUntil ([&p] { return ! p->stemLoading(); });
                std::vector<double> monoSamples;
                int monoRate = 0;
                juce::String monoError;
                const bool readForAnalysis = drum::readMono (badStem, monoSamples, monoRate, monoError);
                check (p->stemAudio() == nullptr && p->stemMessage().contains (drum::utf8 (bad.expected)) && ! readForAnalysis
                           && monoError.contains (drum::utf8 (bad.expected)),
                       std::string ("ヘッダーの壊れたステムは、プレビューも解析も断る（") + bad.name + "）: " + text (p->stemMessage().upToFirstOccurrenceOf (":", false, false)));
            }
            p->setStemFile ({});

            // 付属の塊（WAV の bext・smpl・inst・cue、AIFF の INST）の長さが桁外れのファイル: JUCE の読み手は、その長さの通りに確保して、
            // 確かめずに読む（確保できないと、落ちる）ので、読み手を作る前に断る。ふつうの長さの塊は、今まで通り読む
            struct BadChunk
            {
                const char* name;
                const char* chunkId; // nullptr なら、AIFF の INST
                juce::uint32 statedBytes;
                const char* expected;
            };
            const BadChunk badChunks[] = {
                { "bext_2GB", "bext", 0x7ffffff0u, "ヘッダーが壊れている（付属の塊 bext の長さ 2147483632 バイト" },
                { "smpl_4GB", "smpl", 0xffffffffu, "ヘッダーが壊れている（付属の塊 smpl の長さ 4294967295 バイト" },
                { "inst_1GB", "inst", 0x40000000u, "ヘッダーが壊れている（付属の塊 inst の長さ" },
                { "cue_17MB", "cue ", 17u * 1024u * 1024u, "ヘッダーが壊れている（付属の塊 cue の長さ" },
                { "aiff_inst_2GB", nullptr, 0x80000000u, "ヘッダーが壊れている（付属の塊 INST の長さ 2147483648 バイト" },
            };
            for (const auto& bad : badChunks)
            {
                const auto badKitJson = writeTestKit (brokenFolder.getChildFile (juce::String ("chunk_") + bad.name));
                const auto soundName = juce::String (bad.chunkId != nullptr ? "kick.wav" : "kick.aiff");
                const auto badSound = badKitJson.getSiblingFile (soundName);
                const bool wrote = bad.chunkId != nullptr ? writeWavWithChunk (badSound, bad.chunkId, bad.statedBytes, 40)
                                                           : writeAiffWithInst (badSound, bad.statedBytes);
                if (bad.chunkId == nullptr)
                    badKitJson.replaceWithText (badKitJson.loadFileAsString().replace ("kick.wav", "kick.aiff"));
                juce::String error;
                const bool loaded = p->loadKit (badKitJson, error);
                check (wrote && ! loaded && error.contains (drum::utf8 (bad.expected)) && p->currentKit() == kitBefore,
                       std::string ("付属の塊の長さが桁外れのキットの音は断る（") + bad.name + "。前のキットのまま）: " + text (error.upToFirstOccurrenceOf (":", false, false)));
                p->setStemFile (badSound);
                pumpUntil ([&p] { return ! p->stemLoading(); });
                std::vector<double> monoSamples;
                int monoRate = 0;
                juce::String monoError;
                const bool readForAnalysis = drum::readMono (badSound, monoSamples, monoRate, monoError);
                check (p->stemAudio() == nullptr && p->stemMessage().contains (drum::utf8 (bad.expected)) && ! readForAnalysis
                           && monoError.contains (drum::utf8 (bad.expected)),
                       std::string ("付属の塊の長さが桁外れのステムは、プレビューも解析も断る（") + bad.name + "）");
            }
            {
                // ふつうの長さの塊（bext 602 バイト、cue 28 バイト、長さ 0 の塊、奇数の長さの塊、AIFF の INST 20 バイト）は、断らない
                const auto fineFolder = brokenFolder.getChildFile ("chunk_fine");
                struct FineChunk
                {
                    const char* file;
                    const char* chunkId;
                    juce::uint32 bytes;
                };
                const FineChunk fineChunks[] = {
                    { "bext.wav", "bext", 602 }, { "cue.wav", "cue ", 28 }, { "empty.wav", "smpl", 0 }, { "odd.wav", "junk", 7 }, { "inst.aiff", nullptr, 20 },
                };
                bool allRead = true;
                std::string detail;
                for (const auto& fine : fineChunks)
                {
                    const auto file = fineFolder.getChildFile (fine.file);
                    const bool wrote = fine.chunkId != nullptr ? writeWavWithChunk (file, fine.chunkId, fine.bytes, (int) fine.bytes)
                                                                : writeAiffWithInst (file, fine.bytes);
                    std::vector<double> monoSamples;
                    int monoRate = 0;
                    juce::String monoError;
                    const bool readFine = drum::readMono (file, monoSamples, monoRate, monoError);
                    const bool right = wrote && readFine && monoRate == 44100 && monoSamples.size() == 64 && std::abs (monoSamples[10] - 0.25) < 1e-4
                                       && drum::scanAudioFile (file).problem.isEmpty();
                    if (! right)
                        detail += std::string (" ") + fine.file + "（" + text (monoError) + "）";
                    allRead = allRead && right;
                }
                check (allRead, "ふつうの長さの付属の塊のある WAV と AIFF は、今まで通り読む" + detail);
            }
            p->setStemFile ({});

            // ---- 音声ファイルを、JUCE の読み手に渡す前の確かめ（AudioFileChecks.h の 1〜7）----
            {
                // キットの音・プレビュー・解析の、3 つの読む所とも、同じ理由で断る（前のキットのまま）
                const auto refusedEverywhere = [&] (const char* name, const char* extension, const juce::MemoryBlock& bytes, const char* expected)
                {
                    const auto soundKitJson = writeTestKit (brokenFolder.getChildFile (juce::String ("audio_") + name));
                    const auto sound = soundKitJson.getSiblingFile (juce::String ("kick") + extension);
                    if (juce::String (extension) != ".wav")
                    {
                        soundKitJson.getSiblingFile ("kick.wav").deleteFile();
                        soundKitJson.replaceWithText (soundKitJson.loadFileAsString().replace ("kick.wav", juce::String ("kick") + extension));
                    }
                    const bool wrote = bytes.getSize() > 0 && sound.replaceWithData (bytes.getData(), bytes.getSize());
                    juce::String error;
                    const bool loaded = p->loadKit (soundKitJson, error);
                    p->setStemFile (sound);
                    pumpUntil ([&p] { return ! p->stemLoading(); });
                    std::vector<double> monoSamples;
                    int monoRate = 0;
                    juce::String monoError;
                    const bool readForAnalysis = drum::readMono (sound, monoSamples, monoRate, monoError);
                    const auto want = drum::utf8 (expected);
                    check (wrote && ! loaded && error.contains (want) && p->currentKit() == kitBefore && p->stemAudio() == nullptr
                               && p->stemMessage().contains (want) && ! readForAnalysis && monoError.contains (want),
                           std::string ("キットの音・プレビュー・解析の、どれも断る（") + name + "。前のキットのまま）: "
                               + text ((error.isNotEmpty() ? error : monoError).upToFirstOccurrenceOf (":", false, false)));
                };
                // 3 つの読む所とも、読む。長さと、11 個目の値（`at10`。数でない値を渡すと、比べない）が、どこでも合う
                auto fine = std::make_unique<Processor>();
                const auto readEverywhere = [&] (const char* name, const char* extension, const juce::MemoryBlock& bytes, int frames, double at10)
                {
                    const auto soundKitJson = writeTestKit (brokenFolder.getChildFile (juce::String ("audio_") + name));
                    const auto sound = soundKitJson.getSiblingFile (juce::String ("kick") + extension);
                    if (juce::String (extension) != ".wav")
                    {
                        soundKitJson.getSiblingFile ("kick.wav").deleteFile();
                        soundKitJson.replaceWithText (soundKitJson.loadFileAsString().replace ("kick.wav", juce::String ("kick") + extension));
                    }
                    const bool wrote = bytes.getSize() > 0 && sound.replaceWithData (bytes.getData(), bytes.getSize());
                    const auto closeTo = [at10] (double got) { return std::isnan (at10) || std::abs (got - at10) <= 1.0e-4 * std::max (1.0, std::abs (at10)); };
                    juce::String error;
                    const bool loaded = fine->loadKit (soundKitJson, error);
                    const auto* kick = loaded ? fine->currentKit()->partForNote (36) : nullptr;
                    const bool kitRight = kick != nullptr && kick->samples.size() == 1 && kick->samples[0].buffer.getNumSamples() == frames
                                          && closeTo (kick->samples[0].buffer.getSample (0, 10));
                    fine->setStemFile (sound);
                    pumpUntil ([&fine] { return ! fine->stemLoading(); });
                    const auto stem = fine->stemAudio();
                    const bool previewRight = stem != nullptr && stem->numSamples() == frames && closeTo (stem->audio.getSample (0, 10));
                    std::vector<double> monoSamples;
                    int monoRate = 0;
                    juce::String monoError;
                    const bool readForAnalysis = drum::readMono (sound, monoSamples, monoRate, monoError);
                    const bool analysisRight = readForAnalysis && (int) monoSamples.size() == frames && (extension != std::string (".ogg") ? closeTo (monoSamples[10]) : true);
                    const bool right = wrote && kitRight && previewRight && analysisRight;
                    if (! right)
                        std::cout << "    " << name << ": キット " << kitRight << "（" << text (error.substring (0, 60)) << "）、プレビュー " << previewRight << "（"
                                  << text (fine->stemMessage().substring (0, 60)) << "）、解析 " << analysisRight << "（" << text (monoError.substring (0, 60)) << "）" << std::endl;
                    return right;
                };

                const int frames = 64;
                const auto pcm16 = quarterPcm (2, frames, false), pcm24 = quarterPcm (3, frames, false);
                const auto big16 = quarterPcm (2, frames, true), big24 = quarterPcm (3, frames, true);

                // (2) 読めないビット数: JUCE の読み手は、受け付けて、サンプルを 1 つも写さない（読む先の、確保しただけのメモリが、音になる）。
                // AIFF は、8 未満で 0 で割り、大きい数で読み終わらない。浮動小数点で 32 bit でないものは、整数の並びを、浮動小数点として読む
                refusedEverywhere ("wav_12bit", ".wav", wavBytes (1, 1, 44100, 12, pcm16), "音声ファイルを読めない（12 bit の WAV・AIFF。読めるのは、8・16・24・32 bit の整数か");
                refusedEverywhere ("wav_20bit", ".wav", wavBytes (1, 1, 44100, 20, pcm24), "音声ファイルを読めない（20 bit の WAV・AIFF。");
                refusedEverywhere ("wav_float_16bit", ".wav", wavBytes (3, 1, 44100, 16, pcm16), "16 bit の浮動小数点の WAV・AIFF。");
                refusedEverywhere ("wav_extensible_20bit", ".wav", wavBytes (0xfffe, 1, 44100, 20, pcm24, {}, {}, extensibleTail (20, false)), "20 bit の WAV・AIFF。");
                refusedEverywhere ("wav_extensible_float_16bit", ".wav", wavBytes (0xfffe, 1, 44100, 16, pcm16, {}, {}, extensibleTail (16, true)),
                                   "16 bit の浮動小数点の WAV・AIFF。");
                refusedEverywhere ("aiff_12bit", ".aiff", aiffBytes (1, frames, 12, big16), "12 bit の WAV・AIFF。");
                refusedEverywhere ("aiff_20bit", ".aiff", aiffBytes (1, frames, 20, big24), "20 bit の WAV・AIFF。");
                refusedEverywhere ("aiff_4bit_sound_first", ".aiff", aiffBytes (1, frames, 4, big16, {}, false), "4 bit の WAV・AIFF。"); // 0 で割る形
                refusedEverywhere ("aiff_32767bit_64ch", ".aiff", aiffBytes (64, frames, 32767, big16, {}, false), "32767 bit の WAV・AIFF。"); // 読み終わらない形
                refusedEverywhere ("aiff_float_16bit", ".aiff", aiffBytes (1, frames, 16, big16, {}, true, "fl32"), "16 bit の浮動小数点の WAV・AIFF。");
                // ビット数の欄が 64 を超える WAV: 読み手は、1 フレームのバイト数を「1 秒のバイト数 ÷ サンプリング周波数」にする。
                // 1 Hz、1 秒に 2^29 + 2 バイト、と書くと、1 フレームが 2^29 + 2 バイト（ビット数は、あふれて 16）になって、読み終わらない
                refusedEverywhere ("wav_bits_4096_endless", ".wav", wavBytes (1, 1, 1, 4096, pcm16, {}, {}, {}, 536870914, 0xffffffffLL), "4096 bit の WAV・AIFF。");
                // 欄だけが壊れていて、計算し直した数が、ふつうの 16 bit になるものは、今まで通り読む。形の塊が 14 バイトの古い WAV も、同じ道を通る
                // （読み手は、ビット数の欄の位置で、次の塊の名前を読む）。次の塊が、付属の塊（読み手には、別の名前に見せる）でも、同じ
                check (readEverywhere ("wav_bits_4096_plain", ".wav", wavBytes (1, 1, 44100, 4096, pcm16, {}, {}, {}, 88200), frames, 0.25),
                       "ビット数の欄だけが壊れた WAV（1 秒のバイト数から、16 bit と分かる）は、今まで通り読む");
                const auto oldHeaderWav = [&pcm16] (const juce::MemoryBlock& beforeData)
                {
                    juce::MemoryOutputStream fmt;
                    fmt.writeShort (1);
                    fmt.writeShort (1);
                    fmt.writeInt (44100);
                    fmt.writeInt (88200);
                    fmt.writeShort (2);
                    const auto body = joined ({ textBlock ("WAVE"), audioChunk ("fmt ", fmt.getMemoryBlock()), beforeData, audioChunk ("data", pcm16) });
                    juce::MemoryOutputStream out;
                    out.write ("RIFF", 4);
                    out.writeInt ((int) body.getSize());
                    out.write (body.getData(), body.getSize());
                    return out.getMemoryBlock();
                };
                const auto labelList = audioChunk ("LIST", joined ({ textBlock ("adtl"), audioChunk ("labl", textBlock (std::string ("\x01\x00\x00\x00", 4) + "ab")) }));
                check (readEverywhere ("wav_fmt_14", ".wav", oldHeaderWav ({}), frames, 0.25)
                           && readEverywhere ("wav_fmt_14_then_list", ".wav", oldHeaderWav (labelList), frames, 0.25),
                       "形の塊が 14 バイトの古い WAV は、今まで通り読む（次の塊が、付属の塊でも）");

                // (3) 形の塊が、ファイルの終わりで切れている: 読み手は、読めなかった分を、初期化していないメモリのまま使う
                {
                    juce::MemoryOutputStream fixed; // 拡張の形式の、fmt の頭の 16 バイト
                    fixed.writeShort (static_cast<short> (-2)); // 0xfffe
                    fixed.writeShort (1);
                    fixed.writeInt (44100);
                    fixed.writeInt (88200);
                    fixed.writeShort (2);
                    fixed.writeShort (16);
                    const auto tail = extensibleTail (16, false);
                    juce::MemoryOutputStream cut; // ふつうの fmt、データ、拡張の fmt（長さ 40 と書いて、36 バイト目で、ファイルが終わる）
                    cut.write ("RIFF", 4);
                    cut.writeInt (1000);
                    cut.write ("WAVE", 4);
                    const auto plainFmt = audioChunk ("fmt ", juce::MemoryBlock (static_cast<const char*> (wavBytes (1, 1, 44100, 16, {}).getData()) + 20, 16));
                    cut.write (plainFmt.getData(), plainFmt.getSize());
                    const auto dataChunk = audioChunk ("data", pcm16);
                    cut.write (dataChunk.getData(), dataChunk.getSize());
                    cut.write ("fmt ", 4);
                    cut.writeInt (40);
                    cut.write (fixed.getData(), fixed.getDataSize());
                    cut.write (tail.getData(), tail.getSize() - 4);
                    refusedEverywhere ("wav_extensible_cut", ".wav", cut.getMemoryBlock(), "ヘッダーが壊れている（fmt の塊が、途中で切れている");

                    juce::MemoryOutputStream cutAiff; // 音の塊、形の塊（サンプリング周波数の 10 バイトの、4 バイト目で、ファイルが終わる）
                    cutAiff.write ("FORM", 4);
                    cutAiff.writeIntBigEndian (1000);
                    cutAiff.write ("AIFF", 4);
                    juce::MemoryOutputStream sound;
                    sound.writeIntBigEndian (0);
                    sound.writeIntBigEndian (0);
                    sound.write (big16.getData(), big16.getSize());
                    const auto soundChunk = audioChunk ("SSND", sound.getMemoryBlock(), true);
                    cutAiff.write (soundChunk.getData(), soundChunk.getSize());
                    cutAiff.write ("COMM", 4);
                    cutAiff.writeIntBigEndian (18);
                    cutAiff.writeShortBigEndian (1);
                    cutAiff.writeIntBigEndian (frames);
                    cutAiff.writeShortBigEndian (16);
                    const unsigned char rateStart[4] = { 0x40, 0x0e, 0xac, 0x44 };
                    cutAiff.write (rateStart, sizeof (rateStart));
                    refusedEverywhere ("aiff_comm_cut", ".aiff", cutAiff.getMemoryBlock(), "ヘッダーが壊れている（COMM の塊が、途中で切れている");
                }

                // (1) 桁外れに大きい値（数ではある）: ±1000 を超える値が 1 つでもあれば、断る。ちょうど ±1000 は、読む
                std::vector<float> floats ((size_t) frames, 0.25f);
                floats[10] = 1000.5f;
                refusedEverywhere ("wav_float_1000_5", ".wav", wavBytes (3, 1, 44100, 32, floatData (floats)), "桁外れに大きい値（±1000 を超える値）が 1 個");
                floats[10] = -2.0e30f;
                floats[11] = 1.0e6f;
                refusedEverywhere ("aiff_float_huge", ".aiff", aiffBytes (1, frames, 32, floatData (floats, true), {}, true, "fl32"),
                                   "桁外れに大きい値（±1000 を超える値）が 2 個");
                floats[10] = 1000.0f;
                floats[11] = -1000.0f;
                check (readEverywhere ("wav_float_1000", ".wav", wavBytes (3, 1, 44100, 32, floatData (floats)), frames, 1000.0),
                       "値が、ちょうど ±1000 の浮動小数点の WAV は、読む（断るのは、±1000 を超える値）");

                // (4) 付属の塊: JUCE の読み手に、中を読ませない（読ませると、深い入れ子の iXML・axml で落ち、処理命令と字のある
                // iXML・axml、数の多い AIFF の MARK・COMT で、読み終わらない）。音は、付属の塊の無いファイルと同じに読める
                {
                    const auto deepXml = textBlock ([] { std::string all; for (int i = 0; i < 100000; ++i) all += "<a>"; for (int i = 0; i < 100000; ++i) all += "</a>"; return all; }());
                    juce::MemoryOutputStream marks; // 印 2 つ
                    marks.writeShortBigEndian (2);
                    for (int i = 1; i <= 2; ++i)
                    {
                        marks.writeShortBigEndian ((short) i);
                        marks.writeIntBigEndian (i * 8);
                        marks.writeByte (1);
                        marks.writeByte ('m');
                    }
                    const auto start = juce::Time::getMillisecondCounterHiRes();
                    const bool allRead =
                        readEverywhere ("wav_ixml_deep", ".wav", wavBytes (1, 1, 44100, 16, pcm16, audioChunk ("iXML", deepXml)), frames, 0.25)
                        && readEverywhere ("wav_axml_deep_after_data", ".wav", wavBytes (1, 1, 44100, 16, pcm16, {}, audioChunk ("axml", deepXml)), frames, 0.25)
                        && readEverywhere ("wav_ixml_instruction", ".wav", wavBytes (1, 1, 44100, 16, pcm16, audioChunk ("iXML", textBlock ("<BWFXML><a><?x?> t</a></BWFXML>"))), frames, 0.25)
                        && readEverywhere ("wav_axml_instruction", ".wav", wavBytes (1, 1, 44100, 16, pcm16, audioChunk ("axml", textBlock ("<a><?x?> t</a>"))), frames, 0.25)
                        && readEverywhere ("wav_list_labels", ".wav", wavBytes (1, 1, 44100, 16, pcm16, repeatedBlock (labelList, 3)), frames, 0.25)
                        && readEverywhere ("wav_every_chunk", ".wav",
                                           wavBytes (1, 1, 44100, 16, pcm16,
                                                     joined ({ audioChunk ("bext", juce::MemoryBlock ((size_t) 602, true)), audioChunk ("smpl", juce::MemoryBlock ((size_t) 36, true)),
                                                               audioChunk ("inst", juce::MemoryBlock ((size_t) 7, true)), audioChunk ("cue ", juce::MemoryBlock ((size_t) 28, true)),
                                                               audioChunk ("acid", juce::MemoryBlock ((size_t) 24, true)), audioChunk ("Trkn", textBlock ("abc")),
                                                               audioChunk ("LIST", {}), audioChunk ("bext", {}), audioChunk ("iXML", {}) }),
                                                     audioChunk ("LIST", joined ({ textBlock ("INFO"), audioChunk ("INAM", textBlock ("name")) }))),
                                           frames, 0.25)
                        && readEverywhere ("aiff_mark_x1000", ".aiff", aiffBytes (1, frames, 16, big16, repeatedBlock (audioChunk ("MARK", {}, true), 1000)), frames, 0.25)
                        && readEverywhere ("aiff_comt_x1000", ".aiff", aiffBytes (1, frames, 16, big16, repeatedBlock (audioChunk ("COMT", {}, true), 1000)), frames, 0.25)
                        && readEverywhere ("aiff_every_chunk", ".aiff",
                                           aiffBytes (1, frames, 16, big16,
                                                      joined ({ audioChunk ("MARK", marks.getMemoryBlock(), true), audioChunk ("COMT", juce::MemoryBlock ((size_t) 12, true), true),
                                                                audioChunk ("INST", juce::MemoryBlock ((size_t) 20, true), true), audioChunk ("basc", juce::MemoryBlock ((size_t) 84, true), true),
                                                                audioChunk ("cate", juce::MemoryBlock ((size_t) 832, true), true) })),
                                           frames, 0.25);
                    const double seconds = (juce::Time::getMillisecondCounterHiRes() - start) / 1000.0;
                    check (allRead && seconds < 20.0, "付属の塊（深い入れ子の iXML・axml、処理命令のある iXML・axml、LIST、bext・smpl・inst・cue・acid・Trkn、AIFF の MARK・COMT・INST・"
                                                      "basc・cate。1,000 個の MARK・COMT）のある WAV と AIFF は、付属の塊を読まずに、音を読む（9 本 × 3 か所で "
                                                          + std::to_string (seconds).substr (0, 4) + " 秒）");
                }

                // 塊の数: 1 万個まで
                const auto smallChunk = audioChunk ("junk", textBlock ("ab"));
                check (readEverywhere ("wav_chunks_9990", ".wav", wavBytes (1, 1, 44100, 16, pcm16, repeatedBlock (smallChunk, 9990)), frames, 0.25),
                       "塊が 9,990 個あまりの WAV は、読む");
                refusedEverywhere ("wav_chunks_10010", ".wav", wavBytes (1, 1, 44100, 16, pcm16, repeatedBlock (smallChunk, 10010)), "ヘッダーが壊れている（塊が 10000 個を超える");
                refusedEverywhere ("aiff_chunks_10010", ".aiff", aiffBytes (1, frames, 16, big16, repeatedBlock (audioChunk ("MARK", {}, true), 10010)),
                                   "ヘッダーが壊れている（塊が 10000 個を超える");

                // (7) ヘッダーの言う音の長さが、ファイルにある分より長い WAV・AIFF: ファイルにある分だけ読む（Python の libsndfile と同じ数。
                // JUCE の読み手は、長さを、ファイルの大きさと突き合わせない ＝ 前は、「長すぎる」と断るか、無い所を無音として読んでいた）。
                // 音は、値が 1 つずつ違う 16 bit（11 個目は 11 ÷ 128）。WAV のヘッダーは 44 バイト、AIFF は、音の最初のバイトが 54 バイト目
                {
                    const double at10 = 11.0 / 128.0;
                    const auto ramp = rampPcm16 (frames, false), bigRamp = rampPcm16 (frames, true);
                    const auto plainWav = wavBytes (1, 1, 44100, 16, ramp);
                    const auto plainAiff = aiffBytes (1, frames, 16, bigRamp);
                    // 長さを書かずに流しながら書いた WAV（ffmpeg がパイプに書く形: RIFF とデータの長さが 0xFFFFFFFF ＝ 811 分と読める）
                    const auto streamed = withUint32At (wavBytes (1, 1, 44100, 16, ramp, {}, {}, {}, -1, 0xffffffffLL), 4, 0xffffffffu);
                    // RF64 で、データの長さが 1 TB と書いてあるもの（中身は 64 バイト ＝ 32 コマ。0 のままだと、位置のずれが見えないので、
                    // 同じ 16 bit の音の頭の 32 コマに書き換える）
                    const juce::int64 terabyte = (juce::int64) 1 << 40;
                    const auto rf64File = brokenFolder.getChildFile ("rf64_1TB.wav");
                    juce::MemoryBlock rf64Long;
                    const bool wroteRf64 = writeRawWav (rf64File, 1, 44100, 16, 0xffffffffu, &terabyte) && rf64File.loadFileAsData (rf64Long)
                                           && rf64Long.getSize() > 64;
                    if (wroteRf64)
                        rf64Long.copyFrom (ramp.getData(), (int) rf64Long.getSize() - 64, 64);
                    // AIFF で、形の塊（COMM）の言うコマ数と、音の塊（SSND）の長さの、両方が大きすぎるもの（SSND の長さの欄は 42 バイト目）
                    const auto aiffBothLong = withUint32At (aiffBytes (1, 1000000, 16, bigRamp), 42, 0x7ffffff0u, true);
                    const bool allRead =
                        readEverywhere ("wav_streamed", ".wav", streamed, frames, at10)
                        && readEverywhere ("wav_stated_double", ".wav", wavBytes (1, 1, 44100, 16, ramp, {}, {}, {}, -1, 4 * frames), frames, at10)
                        && readEverywhere ("wav_cut_in_a_frame", ".wav", firstBytes (plainWav, 44 + 2 * 40 + 1), 40, at10)
                        && readEverywhere ("wav_cut_24bit_stereo", ".wav", firstBytes (wavBytes (1, 2, 44100, 24, quarterPcm (3, 2 * frames, false)), 44 + 6 * 20 + 5), 20, 0.25)
                        && wroteRf64 && readEverywhere ("wav_rf64_1TB", ".wav", rf64Long, 32, at10)
                        && readEverywhere ("aiff_cut_in_a_frame", ".aiff", firstBytes (plainAiff, 54 + 2 * 40 + 1), 40, at10)
                        && readEverywhere ("aiff_comm_too_many", ".aiff", aiffBytes (1, 1000000, 16, bigRamp), frames, at10)
                        && readEverywhere ("aiff_both_too_many", ".aiff", aiffBothLong, frames, at10);
                    check (allRead, "ヘッダーの言う音の長さが、ファイルにある分より長い WAV・AIFF（流しながら書いた WAV、長さの欄が 2 倍、コマの途中で切れた、"
                                    "1 TB と書いた RF64、コマ数の大きすぎる AIFF）は、ファイルにある分だけ読む（8 本 × 3 か所）");
                    // 詰めるだけで、伸ばさない: 長さの欄が、ファイルにある分より短ければ、欄の通りに読む（後ろに、ほかの塊のある WAV も）
                    check (readEverywhere ("wav_stated_half", ".wav", wavBytes (1, 1, 44100, 16, ramp, {}, {}, {}, -1, frames), frames / 2, at10)
                               && readEverywhere ("wav_chunks_after_data", ".wav",
                                                  wavBytes (1, 1, 44100, 16, ramp, {}, joined ({ audioChunk ("junk", juce::MemoryBlock ((size_t) 300, true)),
                                                                                                 audioChunk ("LIST", juce::MemoryBlock ((size_t) 40, true)) })),
                                                  frames, at10)
                               && readEverywhere ("aiff_comm_fewer", ".aiff", aiffBytes (1, frames / 2, 16, bigRamp), frames / 2, at10),
                           "ヘッダーの言う音の長さが、ファイルにある分より短い WAV・AIFF と、音の後ろに塊のある WAV は、ヘッダーの通りに読む（伸ばさない）");
                    // 音の塊の頭で切れた WAV（ヘッダーは 64 コマと言うが、音は 1 バイトも無い）: 長さ 0 の音になる（長さの欄が 0 のファイルと同じ）。
                    // キットは、空の音として読んで、鳴らしても、何も出ない。プレビューと解析は、「音が入っていない」と断る
                    {
                        const auto emptyKitJson = writeTestKit (brokenFolder.getChildFile ("audio_wav_cut_before_audio"));
                        const auto emptySound = emptyKitJson.getSiblingFile ("kick.wav");
                        const auto headerOnly = firstBytes (plainWav, 44);
                        const bool wrote = emptySound.replaceWithData (headerOnly.getData(), headerOnly.getSize());
                        auto quiet = makeProcessor ({});
                        juce::String kitError;
                        const bool loaded = quiet->loadKit (emptyKitJson, kitError);
                        const auto* kick = loaded ? quiet->currentKit()->partForNote (36) : nullptr;
                        const bool emptyKick = kick != nullptr && kick->samples.size() == 1 && kick->samples[0].buffer.getNumSamples() == 0;
                        prepare (*quiet, stereo, allAux);
                        const auto played = render (*quiet, { { 16, 36, 127 }, { 700, 36, 40 }, { 1500, 36, 1 } }, 4096);
                        bool silent = true;
                        for (int ch = 0; ch < played.getNumChannels(); ++ch)
                            for (int i = 0; i < played.getNumSamples(); ++i)
                                silent = silent && juce::exactlyEqual (played.getSample (ch, i), 0.0f); // 数でない値も、ここで外れる
                        quiet->setStemFile (emptySound);
                        pumpUntil ([&quiet] { return ! quiet->stemLoading(); });
                        std::vector<double> monoSamples;
                        int monoRate = 0;
                        juce::String monoError;
                        const bool readForAnalysis = drum::readMono (emptySound, monoSamples, monoRate, monoError);
                        const auto want = drum::utf8 ("音が入っていない");
                        check (wrote && emptyKick && silent && quiet->stemAudio() == nullptr && quiet->stemMessage().contains (want)
                                   && ! readForAnalysis && monoError.contains (want),
                               "音の塊の頭で切れた WAV（音が 1 バイトも無い）は、キットでは、空の音になって、鳴らしても何も出ない。プレビューと解析は、"
                               "「音が入っていない」と断る" + std::string (wrote && emptyKick ? "" : "（キット: ") + (wrote && emptyKick ? "" : text (kitError) + "）"));
                    }
                }

                // (5) つなぎ合わせた OGG: 途中で、チャンネル数かサンプリング周波数が変わるものは、断る（JUCE の読み手は、チャンネル数が
                // 減ると、無いチャンネルの場所を読んで、落ちる）。同じ形のものをつないだファイルと、WAV の入れ物の中の OGG は、読む
                {
                    const char* const chainRefusal = "音声ファイルを読めない（つなぎ合わせた OGG で、途中から、チャンネル数かサンプリング周波数が変わる";
                    // Vorbis の頭の印のあるページだけを、手で作ったもの（音は入っていない）。断るのは、読み手を作る前なので、これで、同じ道を通る
                    const auto markPage = [] (int channels, int rate)
                    {
                        juce::MemoryOutputStream out;
                        out.write ("OggS", 4);
                        out.writeByte (0);  // 版
                        out.writeByte (2);  // 流れの最初のページ
                        out.writeInt64 (0); // 位置
                        out.writeInt (1);   // 流れの通し番号
                        out.writeInt (0);   // ページの番号
                        out.writeInt (0);   // 検査の数（ここでは、合わせない）
                        out.writeByte (1);  // 区切り 1 つ
                        out.writeByte (30); // その長さ
                        out.writeByte (1);
                        out.write ("vorbis", 6);
                        out.writeInt (0); // 版
                        out.writeByte ((char) channels);
                        out.writeInt (rate);
                        out.writeInt (0);
                        out.writeInt (0);
                        out.writeInt (0);       // ビットレートの 3 つ
                        out.writeByte (0x76);    // ブロックの大きさ（64 と 128）
                        out.writeByte (1);
                        return out.getMemoryBlock();
                    };
                    refusedEverywhere ("ogg_marks_stereo_mono", ".ogg", joined ({ markPage (2, 44100), markPage (1, 44100) }), chainRefusal);
                    refusedEverywhere ("ogg_marks_mono_stereo", ".ogg", joined ({ markPage (1, 44100), markPage (2, 44100) }), chainRefusal);
                    refusedEverywhere ("ogg_marks_rate", ".ogg", joined ({ markPage (1, 44100), markPage (1, 48000) }), chainRefusal);
                    refusedEverywhere ("wav_ogg_marks_inside", ".wav", wavBytes (0x674f, 2, 44100, 16, joined ({ markPage (2, 44100), markPage (1, 44100) })), chainRefusal);
                    // 印を探す所は、ファイルを 64 KB ずつ読む。2 つ目の印が、その境目のどこにあっても、見つける。同じ形の印なら、断らない
                    {
                        const auto markFile = brokenFolder.getChildFile ("ogg_marks_boundary.ogg");
                        const auto firstPage = markPage (2, 44100);
                        bool foundAll = true, sameIsFine = true;
                        for (int markAt = 65536 - 40; markAt <= 65536 + 2; ++markAt)
                        {
                            // 2 つ目のページの印（ページの頭から 28 バイト目）が、ファイルの markAt バイト目から始まる
                            const juce::MemoryBlock filler ((size_t) markAt - 28 - firstPage.getSize(), true);
                            auto bytes = joined ({ firstPage, filler, markPage (1, 44100) });
                            markFile.replaceWithData (bytes.getData(), bytes.getSize());
                            foundAll = foundAll && drum::oggChainProblem (markFile).contains (drum::utf8 ("つなぎ合わせた OGG"));
                            bytes = joined ({ firstPage, filler, markPage (2, 44100) });
                            markFile.replaceWithData (bytes.getData(), bytes.getSize());
                            sameIsFine = sameIsFine && drum::oggChainProblem (markFile).isEmpty();
                        }
                        check (foundAll && sameIsFine, "OGG の頭の印は、読む区切り（64 KB）の境目にあっても、見つける（形が変わるものだけ、断る）");
                    }
                   #if ! DRUM_TEST_GCC_UBSAN
                    // 本物の OGG（JUCE の書き手で作る）
                    const int oggFrames = 4000;
                    const auto stereoOgg = oggBytes (2, 44100.0, oggFrames), monoOgg = oggBytes (1, 44100.0, oggFrames), mono48Ogg = oggBytes (1, 48000.0, oggFrames);
                    const auto anotherStereoOgg = oggBytes (2, 44100.0, oggFrames); // 書くたびに、流れの通し番号が変わる（つなぐには、違う番号が要る）
                    const double anyValue = std::numeric_limits<double>::quiet_NaN(); // 圧縮した音なので、値は比べない
                    check (readEverywhere ("ogg_plain", ".ogg", stereoOgg, oggFrames, anyValue)
                               && readEverywhere ("ogg_chain_same", ".ogg", joined ({ stereoOgg, anotherStereoOgg }), 2 * oggFrames, anyValue)
                               && readEverywhere ("wav_ogg_inside", ".wav", wavBytes (0x674f, 2, 44100, 16, stereoOgg), oggFrames, anyValue),
                           "ふつうの OGG、同じ形のものをつないだ OGG、WAV の入れ物の中の OGG は、読む");
                    refusedEverywhere ("ogg_chain_stereo_mono", ".ogg", joined ({ stereoOgg, monoOgg }), chainRefusal);
                    refusedEverywhere ("ogg_chain_mono_stereo", ".ogg", joined ({ monoOgg, stereoOgg }), chainRefusal);
                    refusedEverywhere ("ogg_chain_rate", ".ogg", joined ({ monoOgg, mono48Ogg }), chainRefusal);
                    refusedEverywhere ("wav_ogg_inside_chain", ".wav", wavBytes (0x674f, 2, 44100, 16, joined ({ stereoOgg, monoOgg })), chainRefusal);
                   #else
                    std::cout << "  （GCC で、メモリ検査を付けたビルドでは、本物の OGG を作って読む 5 項目は、通さない: JUCE に同梱の libvorbis と libogg の中で、"
                                 "符号つきの数の左シフトの報告が出る。Clang の同じ検査と、ふつうのビルドと、スレッドの検査を付けたビルドが、通す）" << std::endl;
                   #endif
                }

                // (6) 読む形式は、WAV・AIFF・FLAC・OGG だけ（名前の終わりが、ほかのものは、どの OS でも、読まない）
                {
                    const auto soundKitJson = writeTestKit (brokenFolder.getChildFile ("audio_other_extension"));
                    const auto renamed = soundKitJson.getSiblingFile ("kick.mp3");
                    soundKitJson.getSiblingFile ("kick.wav").moveFileTo (renamed);
                    soundKitJson.replaceWithText (soundKitJson.loadFileAsString().replace ("kick.wav", "kick.mp3"));
                    juce::String error;
                    const bool loaded = p->loadKit (soundKitJson, error);
                    std::vector<double> monoSamples;
                    int monoRate = 0;
                    juce::String monoError;
                    const bool readForAnalysis = drum::readMono (renamed, monoSamples, monoRate, monoError);
                    check (! loaded && p->currentKit() == kitBefore && ! readForAnalysis && monoError.contains (drum::utf8 ("読めるのは、WAV と AIFF")),
                           "名前の終わりが WAV・AIFF・FLAC・OGG でないファイルは、読まない: " + text (monoError.upToFirstOccurrenceOf (":", false, false)));
                }
                p->setStemFile ({});
            }

            // kit.json の数でない値（1e999 は、読むと無限大。±1e308 は、引き算で無限大）と、形の違う値: 使わない ＝ 書いていないキットと同じ音
            const auto oddKitJson = writeTestKit (brokenFolder.getChildFile ("odd_numbers"));
            auto oddText = oddKitJson.loadFileAsString();
            const bool hasFiles = oddText.contains ("\"files\"");
            oddText = oddText.replace ("\"files\"", "\"peaks_db\": [1e999], \"files\"");
            oddText = oddText.replaceFirstOccurrenceOf ("{", "{\"level_range_db\": {\"kick\": [-1e308, 1e308], \"snare\": [-20, 1e999], \"hihat\": [-1e999, 0], "
                                                                 "\"tom\": [\"a\", \"b\"], \"cymbal\": [5, -5]}, ");
            oddKitJson.replaceWithText (oddText);
            std::vector<Event> everyNote;
            for (int strip = 0; strip < numStrips; ++strip)
                for (int k = 0; k < 4; ++k)
                    everyNote.push_back ({ (int) ((strip * 4 + k) * 0.25 * sampleRate), noteFor[strip], std::array<int, 4> { 1, 40, 100, 127 }[(size_t) k] });
            const int everyNoteSamples = (int) (5.5 * sampleRate);
            auto plain = makeProcessor (bareKitJson);
            prepare (*plain, stereo, noAux);
            const auto plainOut = render (*plain, everyNote, everyNoteSamples);
            auto odd = std::make_unique<Processor>();
            juce::String oddError;
            const bool oddLoaded = odd->loadKit (oddKitJson, oddError);
            prepare (*odd, stereo, noAux);
            const auto oddOut = render (*odd, everyNote, everyNoteSamples);
            check (hasFiles && oddLoaded && allFinite (oddOut) && peak (channel (plainOut, 0)) > 0.01 && maxDiff (oddOut, plainOut) <= 0.0,
                   "kit.json のピークと強さの範囲が、数でない値・形の違う値のとき: 使わない（書いていないキットと、差 " + sci (maxDiff (oddOut, plainOut)) + "）" + text (oddError));

            // キットのフォルダの source.json と mix.json
            const auto sideKitJson = writeTestKit (brokenFolder.getChildFile ("side_files"));
            const char* const badSources[] = { "[]", "\"text\"", "{\"stem\": 5}", "{\"stem\": \"relative.wav\"}", "{\"stem\": [1]}", "" };
            bool sourcesOk = true;
            for (const auto* source : badSources)
            {
                sideKitJson.getSiblingFile ("source.json").replaceWithText (source);
                auto q = std::make_unique<Processor>();
                juce::String error;
                sourcesOk = sourcesOk && q->loadKit (sideKitJson, error) && q->stemFile() == juce::File();
            }
            sideKitJson.getSiblingFile ("source.json").replaceWithText ("{\"stem\": " + deepText (100000) + "}");
            auto side = std::make_unique<Processor>();
            juce::String sideError;
            const bool sideLoaded = side->loadKit (sideKitJson, sideError);
            check (sourcesOk && sideLoaded && side->stemFile() == juce::File(), "形の違う source.json・入れ子の深い source.json は、無いものとして読む（キットは読む）");
            const BadText badMixes[] = { { "array", "[]", "" }, { "deep", deepText (100000), "入れ子が深すぎる" }, { "empty", "", "" }, { "not_json", "hello", "" } };
            for (const auto& bad : badMixes)
            {
                side->kitMixFile().replaceWithText (bad.json);
                juce::MemoryBlock stateBefore, stateAfter;
                side->getStateInformation (stateBefore);
                juce::String error;
                const bool loaded = side->loadMixFromKit (error);
                side->getStateInformation (stateAfter);
                check (! loaded && error.isNotEmpty() && error.contains (drum::utf8 (bad.expected)) && stateAfter == stateBefore,
                       std::string ("壊れた mix.json は断る（") + bad.name + "。設定は、そのまま）: " + text (error.substring (0, 50)));
            }

            // キットのフォルダの hits.mid: JUCE の MIDI の読み手は、テンポの変わり目が多いと（換算）、終わりの無い音が多いと
            // （始まりと終わりの対を作る所）、時間が、数の 2 乗で伸びる。前のものは、換算の前に数えて断り、後のものは、対を作らせない
            {
                const auto midiBytes = [] (const juce::MemoryBlock& track)
                {
                    juce::MemoryOutputStream out;
                    out.write ("MThd", 4);
                    out.writeIntBigEndian (6);
                    out.writeShortBigEndian (1); // 形式 1
                    out.writeShortBigEndian (1); // トラック 1 本
                    out.writeShortBigEndian (480);
                    out.write ("MTrk", 4);
                    out.writeIntBigEndian ((int) track.getSize());
                    out.write (track.getData(), track.getSize());
                    return out.getMemoryBlock();
                };
                const unsigned char tempoEvent[] = { 0x01, 0xff, 0x51, 0x03, 0x07, 0xa1, 0x20 }; // 1 刻み後に、テンポ 120
                const unsigned char kickOn[] = { 0x01, 0x99, 0x24, 0x64 };                       // 1 刻み後に、キック（終わりは、書かない）
                const unsigned char trackEnd[] = { 0x00, 0xff, 0x2f, 0x00 };
                const auto repeated = [&trackEnd] (const unsigned char* event, size_t eventBytes, int count, const unsigned char* last, size_t lastBytes)
                {
                    juce::MemoryBlock track;
                    for (int i = 0; i < count; ++i)
                        track.append (event, eventBytes);
                    track.append (last, lastBytes);
                    track.append (trackEnd, sizeof (trackEnd));
                    return track;
                };
                const auto midiFolder = brokenFolder.getChildFile ("midi");
                midiFolder.createDirectory();
                const auto writeBlock = [] (const juce::File& file, const juce::MemoryBlock& block) { return file.replaceWithData (block.getData(), block.getSize()); };
                drum::HitList list;
                juce::String error;

                const auto fewTempos = midiFolder.getChildFile ("tempo_100.mid");
                writeBlock (fewTempos, midiBytes (repeated (tempoEvent, sizeof (tempoEvent), 100, kickOn, sizeof (kickOn))));
                const bool readFew = drum::readHitsMidi (fewTempos, list, error);
                check (readFew && list.size() == 1 && std::abs (list[0].time - 101.0 / 960.0) < 1.0e-9,
                       "テンポの変わり目が 100 個の MIDI は、読む（1 打、" + std::to_string (list.empty() ? -1.0 : list[0].time) + " 秒）" + text (error));

                const auto manyTempos = midiFolder.getChildFile ("tempo_30000.mid");
                writeBlock (manyTempos, midiBytes (repeated (tempoEvent, sizeof (tempoEvent), 30000, kickOn, sizeof (kickOn))));
                error.clear();
                const bool readMany = drum::readHitsMidi (manyTempos, list, error);
                check (! readMany && list.empty() && error.contains (drum::utf8 ("変わり目が多すぎる")),
                       "テンポの変わり目が 3 万個の MIDI は、換算の前に断る（換算に、数の 2 乗の時間が掛かる）: " + text (error.substring (0, 40)));

                const auto unmatched = midiFolder.getChildFile ("unmatched_50000.mid");
                writeBlock (unmatched, midiBytes (repeated (kickOn, sizeof (kickOn), 49999, kickOn, sizeof (kickOn))));
                error.clear();
                const bool readUnmatched = drum::readHitsMidi (unmatched, list, error);
                check (readUnmatched && list.size() == 50000 && list.front().cls == 0 && std::abs (list.back().time - 50000.0 / 960.0) < 1.0e-9,
                       "終わりの無い音が 5 万個の MIDI は、打点として読む（" + std::to_string (list.size()) + " 打。始まりと終わりの対は、作らせない）" + text (error));

                const auto huge = midiFolder.getChildFile ("huge.mid");
                writeBlock (huge, juce::MemoryBlock ((size_t) 2 * 1024 * 1024 + 1, true));
                error.clear();
                const bool readHuge = drum::readHitsMidi (huge, list, error);
                check (! readHuge && list.empty() && error.contains (drum::utf8 ("大きすぎる")), "2 MB を超える MIDI は、断る: " + text (error.substring (0, 30)));
                huge.deleteFile();

                // キットのフォルダにあるとき: キットは読む。打点は、無いものとして読む
                manyTempos.copyFileTo (sideKitJson.getSiblingFile ("hits.mid"));
                auto withBadMidi = std::make_unique<Processor>();
                juce::String kitError;
                const bool kitLoaded = withBadMidi->loadKit (sideKitJson, kitError);
                check (kitLoaded && withBadMidi->transcription().hits()->empty(), "読めない hits.mid のあるキットは、読む（打点は、無し）" + text (kitError));
                sideKitJson.getSiblingFile ("hits.mid").deleteFile();
            }

            // 採譜モデルの json
            // （features の数字が桁外れのものも: そのまま通すと、メモリが尽きるまで確保しに行く）
            const auto modelWith = [] (const std::string& features)
            { return "{\"features\": {" + features + "}, \"classes\": [\"kick\", \"snare\", \"hihat\"], \"threshold\": 0.5}"; };
            const BadText badModels[] = { { "array", "[]", "採譜モデルの json を読めない" }, { "deep", "{\"features\": " + deepText (100000) + "}", "入れ子が深すぎる" },
                                          { "empty", "", "採譜モデルの json を読めない" },
                                          { "sr_1e9", modelWith ("\"sr\": 1000000000, \"n_fft\": 1024, \"hop\": 220, \"n_mels\": 64"), "features がおかしい" },
                                          { "n_fft_2^30", modelWith ("\"sr\": 22050, \"n_fft\": 1073741824, \"hop\": 220, \"n_mels\": 64"), "features がおかしい" },
                                          { "hop_2^30", modelWith ("\"sr\": 22050, \"n_fft\": 1024, \"hop\": 1073741824, \"n_mels\": 64"), "features がおかしい" },
                                          { "n_mels_1e9", modelWith ("\"sr\": 22050, \"n_fft\": 1024, \"hop\": 220, \"n_mels\": 1000000000"), "features がおかしい" },
                                          { "hop_0", modelWith ("\"sr\": 22050, \"n_fft\": 1024, \"hop\": 0, \"n_mels\": 64"), "features がおかしい" },
                                          // コマが細かすぎる（1 秒に 1,000 コマより多い ＝ 推論が、その分だけ長く掛かる）
                                          { "hop_22", modelWith ("\"sr\": 22050, \"n_fft\": 1024, \"hop\": 22, \"n_mels\": 64"), "features がおかしい" },
                                          // 窓とメルの数は、上限（65,536 と 1,024）のすぐ上（採譜の段が、何分も掛かる・メモリを、何 GB も取りに行く）
                                          { "n_fft_2^17", modelWith ("\"sr\": 22050, \"n_fft\": 131072, \"hop\": 220, \"n_mels\": 64"), "features がおかしい" },
                                          { "n_mels_1025", modelWith ("\"sr\": 22050, \"n_fft\": 1024, \"hop\": 220, \"n_mels\": 1025"), "features がおかしい" } };
            for (const auto& bad : badModels)
            {
                const auto file = brokenFolder.getChildFile (juce::String ("model_") + bad.name + ".json");
                file.replaceWithText (bad.json);
                drum::analysis::ModelInfo info;
                juce::String error;
                const bool readInfo = drum::readModelInfo (file, info, error);
                check (! readInfo && error.contains (drum::utf8 (bad.expected)),
                       std::string ("壊れた採譜モデルの json は断る（") + bad.name + "）: " + text (error.substring (0, 16)));
            }
            {
                // ふつうの値（同梱の合成音のモデルと同じ）は、通る
                const auto file = brokenFolder.getChildFile ("model_plain.json");
                file.replaceWithText (modelWith ("\"sr\": 22050, \"n_fft\": 1024, \"hop\": 220, \"n_mels\": 64, \"f_min\": 30.0, \"f_max\": 11000.0"));
                drum::analysis::ModelInfo info;
                juce::String error;
                const bool readInfo = drum::readModelInfo (file, info, error);
                check (readInfo && info.features.sampleRate == 22050 && info.features.fftSize == 1024 && info.features.hop == 220 && info.features.numMels == 64
                           && info.classes.size() == 3,
                       "ふつうの採譜モデルの json は、読める" + std::string (readInfo ? "" : "（" + text (error.substring (0, 40)) + "）"));
                // 上限ちょうど・上限の手前（窓 65,536、メル 1,024、1 秒に 958 コマ）も、通る
                file.replaceWithText (modelWith ("\"sr\": 22050, \"n_fft\": 65536, \"hop\": 23, \"n_mels\": 1024"));
                error.clear();
                const bool readFine = drum::readModelInfo (file, info, error);
                check (readFine && info.features.hop == 23 && info.features.fftSize == 65536 && info.features.numMels == 1024,
                       "上限いっぱいの json（窓 65,536、メル 1,024、1 秒に 958 コマ）は、読める" + std::string (readFine ? "" : "（" + text (error.substring (0, 40)) + "）"));
            }

            // 間引きと対数メルは、途中で止められる（渡した関数が false を返したら、そこで止まって、もう呼ばない）
            {
                std::vector<double> tone ((size_t) 44100);
                for (size_t i = 0; i < tone.size(); ++i)
                    tone[i] = 0.5 * std::sin (0.05 * (double) i);
                int calls = 0;
                const drum::analysis::KeepGoing stopAtThird = [&calls] { return ++calls < 3; };
                const auto resampled = drum::analysis::resampleTo (tone, 44100, 22050, stopAtThird);
                const int resampleCalls = calls;
                calls = 0;
                const auto mel = drum::analysis::logMel (tone, drum::analysis::FeatureConfig(), stopAtThird);
                const int melCalls = calls;
                const auto whole = drum::analysis::logMel (tone, drum::analysis::FeatureConfig());
                calls = 0;
                const auto watched = drum::analysis::logMel (tone, drum::analysis::FeatureConfig(), [&calls] { ++calls; return true; });
                check (resampled.empty() && resampleCalls == 3 && mel.data.empty() && mel.numFrames == 0 && melCalls == 3,
                       "間引きと対数メルは、止めると、そこで止まる（呼んだ数 " + std::to_string (resampleCalls) + "、" + std::to_string (melCalls) + "）");
                check (whole.numFrames > 0 && calls == whole.numFrames && watched.data == whole.data,
                       "止めなければ、結果は、関数を渡さないときと同じ（" + std::to_string (whole.numFrames) + " コマ。コマごとに 1 回呼ぶ）");
            }

            // 状態: 壊れたキットを指している（開いたときに、落ちない。仮の音で鳴らして、場所は覚えておく）
            juce::MemoryBlock stateBlock;
            plain->getStateInformation (stateBlock);
            for (const char* name : { "kit_array", "kit_deep", "wav_channels_65535", "wav_rf64_negative" })
            {
                auto xml = juce::AudioProcessor::getXmlFromBinary (stateBlock.getData(), (int) stateBlock.getSize());
                const auto badPath = brokenFolder.getChildFile (name).getChildFile ("kit.json").getFullPathName();
                bool restoredSafely = xml != nullptr;
                if (xml != nullptr)
                {
                    xml->setAttribute ("kitPath", badPath);
                    juce::MemoryBlock block;
                    juce::AudioProcessor::copyXmlToBinary (*xml, block);
                    auto r = std::make_unique<Processor>();
                    r->setStateInformation (block.getData(), (int) block.getSize());
                    prepare (*r, stereo, noAux);
                    const auto out = render (*r, everyNote, 8192);
                    restoredSafely = r->currentKitFile() == juce::File() && r->missingKitPath() == badPath && r->currentKit() != nullptr && allFinite (out);
                }
                check (restoredSafely, std::string ("状態が、壊れたキットを指していても、開ける（") + name + "。仮の音で鳴らし、場所は覚えておく）");
            }

            // 状態: パラメータの値が、数でない（value=\"nan\"）。そのパラメータは、既定値に戻る ＝ 音は、既定の設定と同じ
            {
                auto xml = juce::AudioProcessor::getXmlFromBinary (stateBlock.getData(), (int) stateBlock.getSize());
                int changed = 0;
                if (xml != nullptr)
                    for (auto* child : xml->getChildIterator())
                        if (child->hasAttribute ("value"))
                        {
                            child->setAttribute ("value", changed % 3 == 0 ? "nan" : (changed % 3 == 1 ? "-nan" : "NaN"));
                            ++changed;
                        }
                juce::MemoryBlock block;
                if (xml != nullptr)
                    juce::AudioProcessor::copyXmlToBinary (*xml, block);
                auto r = std::make_unique<Processor>();
                r->setStateInformation (block.getData(), (int) block.getSize());
                bool valuesAreDefaults = changed == r->getParameters().size();
                auto fresh = std::make_unique<Processor>();
                for (auto* parameter : r->getParameters())
                    if (auto* withId = dynamic_cast<juce::AudioProcessorParameterWithID*> (parameter))
                    {
                        const float restoredValue = r->getState().getRawParameterValue (withId->paramID)->load();
                        valuesAreDefaults = valuesAreDefaults && std::isfinite (restoredValue)
                                            && juce::exactlyEqual (restoredValue, fresh->getState().getRawParameterValue (withId->paramID)->load());
                    }
                prepare (*r, stereo, noAux);
                const auto out = render (*r, everyNote, everyNoteSamples);
                check (valuesAreDefaults && r->currentKitFile() == bareKitJson && allFinite (out) && maxDiff (out, plainOut) <= 0.0,
                       "状態のパラメータの値が数でない（" + std::to_string (changed) + " 個）とき: 既定値に戻り、音は、既定の設定と同じ（差 " + sci (maxDiff (out, plainOut)) + "）");

                // 桁の多すぎる値（指数が 10 桁以上。JUCE の、文字列から小数を読む所が、あふれを確かめずに足し込む）も、既定値に戻る
                {
                    auto hugeXml = juce::AudioProcessor::getXmlFromBinary (stateBlock.getData(), (int) stateBlock.getSize());
                    int hugeChanged = 0;
                    if (hugeXml != nullptr)
                        for (auto* child : hugeXml->getChildIterator())
                            if (child->hasAttribute ("value"))
                            {
                                child->setAttribute ("value", hugeChanged % 2 == 0 ? "1e12345678901" : "-5.0E-99999999999");
                                ++hugeChanged;
                            }
                    juce::MemoryBlock hugeBlock;
                    if (hugeXml != nullptr)
                        juce::AudioProcessor::copyXmlToBinary (*hugeXml, hugeBlock);
                    auto h = std::make_unique<Processor>();
                    h->setStateInformation (hugeBlock.getData(), (int) hugeBlock.getSize());
                    bool hugeAreDefaults = hugeChanged == h->getParameters().size();
                    for (auto* parameter : h->getParameters())
                        if (auto* withId = dynamic_cast<juce::AudioProcessorParameterWithID*> (parameter))
                            hugeAreDefaults = hugeAreDefaults && juce::exactlyEqual (h->getState().getRawParameterValue (withId->paramID)->load(),
                                                                                    fresh->getState().getRawParameterValue (withId->paramID)->load());
                    check (hugeAreDefaults && h->currentKitFile() == bareKitJson,
                           "状態のパラメータの値の桁が多すぎる（指数が 10 桁以上。" + std::to_string (hugeChanged) + " 個）とき: 既定値に戻る");
                }

                // パラメータが、数でない値を持ってしまったとき（ホストや画面から入った場合）: その項目は使わず、音に、数でない値を出さない
                for (auto* parameter : r->getParameters())
                    if (auto* withId = dynamic_cast<juce::AudioProcessorParameterWithID*> (parameter))
                        r->getState().getRawParameterValue (withId->paramID)->store (std::numeric_limits<float>::quiet_NaN());
                const auto nanOut = render (*r, everyNote, everyNoteSamples);
                check (allFinite (nanOut) && peak (channel (nanOut, 0)) > 0.01, "パラメータが数でない値を持っていても、音に、数でない値を出さない（無音にもしない）");
            }

            // 状態: JUCE の XML の読み手が落ちる・固まる形（深い入れ子、「<」で始まる実体の名前、処理命令、DTD、コメント、
            // ASCII でない字）と、保存が固まる形（多すぎる属性）は、読む前に断る（状態は、変えない）。StateXml.h
            {
                const auto blobOf = [] (const std::string& stateText)
                {
                    juce::MemoryBlock block;
                    {
                        juce::MemoryOutputStream out (block, false);
                        out.writeInt (0x21324356);
                        out.writeInt ((int) stateText.size());
                        out.write (stateText.data(), stateText.size());
                        out.writeByte (0);
                    }
                    return block;
                };
                const auto textOf = [] (const juce::MemoryBlock& block)
                {
                    return block.getSize() > 9 ? std::string (static_cast<const char*> (block.getData()) + 8, block.getSize() - 9) : std::string();
                };
                const auto repeated = [] (const std::string& piece, int count)
                {
                    std::string all;
                    all.reserve (piece.size() * (size_t) count);
                    for (int i = 0; i < count; ++i)
                        all += piece;
                    return all;
                };

                // プラグインが書く状態の形（場所に、日本語と、XML の記号が入っていても）
                const auto oddPath = drum::utf8 ("/無い フォルダ/it's \"<a>\" & b=c/kit.json");
                juce::MemoryBlock oddBlock;
                {
                    auto xml = juce::AudioProcessor::getXmlFromBinary (stateBlock.getData(), (int) stateBlock.getSize());
                    if (xml != nullptr)
                    {
                        xml->setAttribute ("kitPath", oddPath);
                        juce::AudioProcessor::copyXmlToBinary (*xml, oddBlock);
                    }
                }
                const auto oddStateText = textOf (oddBlock);
                int openTagEnds = 0, names = 0;
                bool ascii = ! oddStateText.empty();
                for (size_t i = 0; i < oddStateText.size(); ++i)
                {
                    ascii = ascii && static_cast<unsigned char> (oddStateText[i]) < 0x80;
                    if (oddStateText[i] == '>' && (i == 0 || oddStateText[i - 1] != '/'))
                        ++openTagEnds;
                    if (oddStateText[i] == '<' || oddStateText[i] == '=')
                        ++names;
                }
                // パラメータ 1 つに、「<」が 1 つと「=」が 2 つ。ほかに、頭・根の始まりと終わりの「<」が 3 つ、頭の「=」が 2 つ、根の属性の「=」が
                // 2 つ（このキットは、打点が無い。あれば 3 つと、打点の文字列の終わりの詰め物が 0〜2 個）、場所の中の 1 つ（b=c）
                const int parameterCount = plain->getParameters().size();
                check (ascii && openTagEnds == 3 && names == 3 * parameterCount + 8 && 10 * names < drum::maxStateNames
                           && oddStateText.find ("<!") == std::string::npos && oddStateText.rfind ("<?") == 0 && blobOf (oddStateText) == oddBlock,
                       "プラグインが書く状態の形: ASCII だけ、「<!」は無い、「<?」は頭だけ、「/」の後でない「>」は " + std::to_string (openTagEnds) + " つ（上限 "
                           + std::to_string (drum::maxStateOpenTags) + "）、「<」と「=」は " + std::to_string (names) + " 個（上限 " + std::to_string (drum::maxStateNames) + "）");
                juce::String problem;
                const auto oddXml = drum::readStateXml (oddBlock.getData(), (int) oddBlock.getSize(), &problem);
                const auto oddByJuce = juce::AudioProcessor::getXmlFromBinary (oddBlock.getData(), (int) oddBlock.getSize());
                check (oddXml != nullptr && oddByJuce != nullptr && oddXml->getStringAttribute ("kitPath") == oddPath && oddXml->isEquivalentTo (oddByJuce.get(), false),
                       "その状態は、守りを通って、JUCE の読み方と同じ木になる（場所の、日本語と記号も戻る）" + text (problem));

                // 断る形
                const auto stateText = textOf (stateBlock);
                const auto closeAt = stateText.rfind ("</STATE>");
                const auto openAt = stateText.find ("<STATE");
                const auto withInside = [&] (const std::string& inside) { return closeAt == std::string::npos ? std::string() : std::string (stateText).insert (closeAt, inside); };
                const auto withBeforeRoot = [&] (const std::string& before) { return openAt == std::string::npos ? std::string() : std::string (stateText).insert (openAt, before); };
                const auto withRootAttributes = [&] (int count)
                {
                    std::string attributes;
                    for (int i = 0; i < count; ++i)
                        attributes += " x" + std::to_string (i) + "=\"\"";
                    return openAt == std::string::npos ? std::string() : std::string (stateText).insert (openAt + 6, attributes);
                };
                struct BadState
                {
                    const char* name;
                    std::string stateText;
                    const char* expected;
                };
                const BadState badStates[] = {
                    { "入れ子 2,000 段", withInside (repeated ("<a>", 2000) + repeated ("</a>", 2000)), "子を持つ要素が多すぎる" },
                    { "「<」で始まる実体の名前の中の、入れ子 2,000 段", withInside ("&" + repeated ("<a>", 2000) + ";"), "子を持つ要素が多すぎる" },
                    { "要素の中の処理命令と字", withInside ("<?x?> t"), "処理命令" },
                    { "DTD", withInside ("&e;").insert (openAt == std::string::npos ? 0 : openAt, "<!DOCTYPE STATE [<!ENTITY e \"<a>&e;</a>\">]>"), "DTD" },
                    { "コメント", withInside ("<!-- c -->"), "コメント" },
                    { "CDATA", withInside ("<![CDATA[ c ]]>"), "CDATA" },
                    { "根の前の処理命令", withBeforeRoot ("<?x?>"), "処理命令" },
                    { "ASCII でない字（長すぎる形の UTF-8 の「<」）", withInside (repeated ("\xc0\xbc" "a>", 2000)), "ASCII でない字" },
                    { "根の属性 5,000 個", withRootAttributes (5000), "属性が多すぎる" },
                    { "名前の違う要素 2 万個", withInside ([] { std::string all; for (int i = 20000; --i >= 0;) all += "<t" + std::to_string (i) + "/>"; return all; }()), "要素と属性が多すぎる" },
                };
                auto guarded = std::make_unique<Processor>();
                guarded->setStateInformation (stateBlock.getData(), (int) stateBlock.getSize());
                juce::MemoryBlock guardedBefore;
                guarded->getStateInformation (guardedBefore);
                for (const auto& bad : badStates)
                {
                    const auto block = blobOf (bad.stateText);
                    problem.clear();
                    const bool refused = ! bad.stateText.empty() && drum::readStateXml (block.getData(), (int) block.getSize(), &problem) == nullptr
                                         && problem.contains (drum::utf8 (bad.expected));
                    juce::MemoryBlock after;
                    if (refused) // 断れなかったときは、渡さない（落ちるか、固まる）
                    {
                        guarded->setStateInformation (block.getData(), (int) block.getSize());
                        guarded->getStateInformation (after);
                    }
                    check (refused && after == guardedBefore && guarded->currentKitFile() == bareKitJson,
                           std::string ("わざと作った状態は、読む前に断る（") + bad.name + "。状態は、そのまま）: " + text (problem));
                }

                // 上限の手前は、読む（入れ子 30 段 ＝ 「>」 63 個。根の属性 4,000 個。属性 1 つの要素 9,000 個 ＝ 「<」と「=」 18,000 個あまり）
                const std::pair<const char*, std::string> nearLimits[] = {
                    { "入れ子 30 段", withInside (repeated ("<a>", 30) + repeated ("</a>", 30)) },
                    { "要素の中の字（読むときに、外す）", withInside (" abc <P a=\"1\">def</P> ghi ") },
                    { "根の属性 4,000 個", withRootAttributes (4000) },
                    { "属性 1 つの要素 9,000 個", withInside (repeated ("<P a=\"1\"/>", 9000)) },
                };
                for (const auto& [name, nearText] : nearLimits)
                {
                    const auto block = blobOf (nearText);
                    problem.clear();
                    const bool readable = drum::readStateXml (block.getData(), (int) block.getSize(), &problem) != nullptr;
                    auto r = std::make_unique<Processor>();
                    r->setStateInformation (block.getData(), (int) block.getSize());
                    juce::MemoryBlock saved;
                    r->getStateInformation (saved);
                    auto again = std::make_unique<Processor>();
                    again->setStateInformation (saved.getData(), (int) saved.getSize());
                    check (readable && r->currentKitFile() == bareKitJson && again->currentKitFile() == bareKitJson,
                           std::string ("上限の手前の状態は、読める（") + name + "。保存して、読み直せる）" + text (problem));
                }

                // 打点の多い状態（10 万打 ＝ 10 分の曲でありそうな数の、何倍か）は、守りを通る。打点は、属性 1 つに詰めてあるので、要素と属性の
                // 数に入らない（打点を、1 打 1 要素の形で保存するように変えると、ここが通らなくなる ＝ StateXml.h の上限を見直す合図）
                {
                    const int manyCount = 100000;
                    drum::HitList many;
                    many.reserve ((size_t) manyCount);
                    for (int i = 0; i < manyCount; ++i)
                        many.push_back ({ i / 160.0, i % 5, 1 + i % 127 });
                    auto xml = juce::AudioProcessor::getXmlFromBinary (guardedBefore.getData(), (int) guardedBefore.getSize());
                    juce::MemoryBlock block;
                    if (xml != nullptr)
                    {
                        xml->setAttribute ("hits", drum::encodeHits (many));
                        juce::AudioProcessor::copyXmlToBinary (*xml, block);
                    }
                    problem.clear();
                    const bool readable = xml != nullptr && drum::readStateXml (block.getData(), (int) block.getSize(), &problem) != nullptr;
                    auto r = std::make_unique<Processor>();
                    juce::MemoryBlock saved;
                    if (readable)
                    {
                        r->setStateInformation (block.getData(), (int) block.getSize());
                        r->getStateInformation (saved);
                    }
                    auto again = std::make_unique<Processor>();
                    again->setStateInformation (saved.getData(), (int) saved.getSize());
                    check (readable && r->transcription().size() == manyCount && again->transcription().size() == manyCount,
                           "打点 10 万個の状態（" + std::to_string (block.getSize() / 1024) + " KB）は、守りを通る（保存して、読み直せる）" + text (problem));
                }
            }
           #if DRUM_WATCH_ALLOCATIONS
            check (watchedAllocations.load() == allocationsBefore && watchedFrees.load() == freesBefore, "この節の processBlock の中でも、メモリを確保も解放もしていない");
           #endif
        }

        std::cout << (failures == 0 ? "合格" : "不合格（× の数: " + std::to_string (failures) + "）") << std::endl;
        return failures == 0 ? 0 : 1;
    }

    // ----------------------------------------------------------------------------------------------------------------
    // 15. 画面: 画面（PluginEditor）を作って、部品を直に操作する（マウスの出来事は、こちらで作って渡す）。
    void runScreenChecks (const juce::File& work, const juce::File& folder, const juce::File& stemFile, const HitList& hits)
    {
        using Editor = DrumSamplerAudioProcessorEditor;

        // 強さ別の層のあるキット（打点つき）と、元のステム
        const auto layeredFolder = work.getChildFile (drum::utf8 ("画面用のキット"));
        const auto layeredJson = writeLayeredKit (layeredFolder);
        drum::analysis::saveHitsMidi (hits, drum::toStdPath (layeredFolder.getChildFile ("hits.mid")), 120.0, 0.0);
        auto p = makeProcessor (layeredJson);
        p->setStemFile (stemFile);
        pumpUntil ([&p] { return p->stemAudio() != nullptr; });
        prepare (*p, stereo, noAux);
        auto host = makeProcessor (layeredJson); // 同じキットを、MIDI で鳴らす（比べる相手）
        prepare (*host, stereo, noAux);

        const auto currentHits = [&p] { return *p->transcription().hits(); };

        {
            std::unique_ptr<juce::AudioProcessorEditor> base (p->createEditor());
            auto* editor = dynamic_cast<Editor*> (base.get());
            auto* analysisPage = editor != nullptr ? findChild<drum::AnalysisPage> (*editor) : nullptr;
            auto* kitPage = editor != nullptr ? findChild<drum::KitPage> (*editor) : nullptr;
            auto* mixerPanel = editor != nullptr ? findChild<drum::MixerPanel> (*editor) : nullptr;
            check (editor != nullptr && analysisPage != nullptr && kitPage != nullptr && mixerPanel != nullptr, "画面に、解析・キット・ミックスの 3 つがある");
            if (editor == nullptr || analysisPage == nullptr || kitPage == nullptr || mixerPanel == nullptr)
                return;
            auto& lanes = analysisPage->hitLanes();
            pump();

            // ---- タブ ----
            check (editor->currentPage() == Editor::analysisPageIndex && analysisPage->isVisible() && ! kitPage->isVisible() && ! mixerPanel->isVisible()
                       && isOn (*editor, "tabAnalysis") && ! isOn (*editor, "tabKit"),
                   "開いたときは、解析の画面（作業の順の、最初）");
            saveSnapshot (*editor, folder, "ui_1_analysis.png");
            const bool toKit = pressId (*editor, "tabKit");
            const bool kitShown = editor->currentPage() == Editor::kitPageIndex && kitPage->isVisible() && ! analysisPage->isVisible() && isOn (*editor, "tabKit");
            const bool toMix = pressId (*editor, "tabMix");
            const bool mixShown = editor->currentPage() == Editor::mixPageIndex && mixerPanel->isVisible() && ! kitPage->isVisible() && isOn (*editor, "tabMix");
            const bool toAnalysis = pressId (*editor, "tabAnalysis");
            check (toKit && kitShown && toMix && mixShown && toAnalysis && analysisPage->isVisible() && ! mixerPanel->isVisible(),
                   "タブを押すと、その画面だけが見える（解析 → キット → ミックス → 解析）");

            // ---- 打点のレーン: 選ぶ ----
            check (std::abs (lanes.totalLength() - p->previewLength()) < 1.0e-9 && lanes.viewStart() <= 0.0 && std::abs (lanes.viewLength() - lanes.totalLength()) < 1.0e-9,
                   "打点のレーンは、開いたとき、曲の全体を見せる（" + fixed (lanes.totalLength(), 3) + " 秒）");
            // 打点の時刻は、hits.mid の刻み（1/1920 秒）に丸まっている
            const int snareIndex = indexOfHit (hits, 1.5008, drum::analysis::snare, 1.0e-3);
            const int kickIndex = indexOfHit (hits, 1.0017, drum::analysis::kick, 1.0e-3);
            if (snareIndex < 0 || kickIndex < 0)
            {
                check (false, "確認用の打点に、1.5 秒のスネアと 1.0 秒のキックがある");
                return;
            }
            const double snareTime = hits[(size_t) snareIndex].time, kickTime = hits[(size_t) kickIndex].time;
            const int snareVelocity = drum::hitVelocity (hits[(size_t) snareIndex]);
            click (lanes, lanes.hitPosition (snareIndex));
            const auto heard = render (*p, {}, 8192);
            const auto want = render (*host, { { 0, 38, snareVelocity } }, 8192);
            check (lanes.selectedHit() == snareIndex && maxDiff (heard, want) <= 0.0 && peak (channel (heard, 0)) > 0.05,
                   "打を押すと、選んで、その音が鳴る（スネア、強さ " + std::to_string (snareVelocity) + "。MIDI で送った音との差 " + sci (maxDiff (heard, want)) + "）");
            auto* classBox = findChild<juce::ComboBox> (*analysisPage);
            auto* velocitySlider = findChild<juce::Slider> (*analysisPage);
            check (classBox != nullptr && velocitySlider != nullptr && classBox->isVisible() && classBox->getSelectedId() == drum::analysis::snare + 1
                       && juce::roundToInt (velocitySlider->getValue()) == snareVelocity,
                   "右の詳細欄に、選んだ打の種類と強さが出る");
            saveSnapshot (*editor, folder, "ui_2_hit_selected.png");

            // ---- 詳細欄: 強さ、種類 ----
            if (classBox != nullptr && velocitySlider != nullptr)
            {
                velocitySlider->setValue (64.0, juce::sendNotificationSync);
                check (drum::hitVelocity (currentHits()[(size_t) lanes.selectedHit()]) == 64 && p->transcription().canUndo(), "詳細欄で強さを変えると、打点が変わる（元に戻せる）");
                classBox->setSelectedId (drum::analysis::tom + 1, juce::sendNotificationSync);
                const int moved = lanes.selectedHit();
                check (moved >= 0 && currentHits()[(size_t) moved].cls == drum::analysis::tom && std::abs (currentHits()[(size_t) moved].time - snareTime) < 1.0e-9
                           && drum::hitVelocity (currentHits()[(size_t) moved]) == 64 && indexOfHit (currentHits(), snareTime, drum::analysis::snare) < 0,
                       "詳細欄で種類を変えると、その打が別の種類になる（時刻と強さはそのまま。選んだまま）");
                render (*p, {}, 8192);
            }
            const bool undid1 = pressText (*analysisPage, drum::utf8 ("元に戻す"));
            const bool undid2 = pressText (*analysisPage, drum::utf8 ("元に戻す"));
            check (undid1 && undid2 && sameHits (currentHits(), hits) && lanes.selectedHit() == snareIndex && ! p->transcription().isEdited(),
                   "「元に戻す」を 2 回押すと、解析の結果に戻る（選んでいた打も、選んだまま）");
            const bool redid = pressText (*analysisPage, drum::utf8 ("やり直す"));
            check (redid && drum::hitVelocity (currentHits()[(size_t) snareIndex]) == 64, "「やり直す」で、強さの変更が戻ってくる");
            const bool reverted = pressText (*analysisPage, drum::utf8 ("解析の結果に戻す"));
            check (reverted && sameHits (currentHits(), hits) && p->transcription().canUndo(), "「解析の結果に戻す」で、解析が出した打点に戻る（これも、元に戻せる）");

            // ---- 詳細欄: 時刻を数字で直す ----
            juce::Label* timeEdit = nullptr;
            for (auto* child : analysisPage->getChildren())
                if (auto* label = dynamic_cast<juce::Label*> (child))
                    if (label->isEditable())
                        timeEdit = label;
            if (timeEdit != nullptr && lanes.selectedHit() == snareIndex)
            {
                const double songLength = lanes.totalLength(); // ステムの長さ
                timeEdit->setText ("2.25", juce::sendNotificationSync);
                const int typed = lanes.selectedHit();
                const bool movedByNumber = typed >= 0 && currentHits()[(size_t) typed].cls == drum::analysis::snare && std::abs (currentHits()[(size_t) typed].time - 2.25) < 1.0e-9
                                           && timeEdit->getText() == "2.250";
                timeEdit->setText ("9999", juce::sendNotificationSync);
                const int clamped = lanes.selectedHit();
                const bool keptInside = clamped >= 0 && std::abs (currentHits()[(size_t) clamped].time - songLength) < 1.0e-9
                                        && std::abs (lanes.totalLength() - songLength) < 1.0e-9 && std::abs (p->previewLength() - songLength) < 1.0e-9;
                const auto shown = timeEdit->getText();
                timeEdit->setText (drum::utf8 ("あ"), juce::sendNotificationSync);
                const bool ignored = timeEdit->getText() == shown && lanes.selectedHit() == clamped;
                check (movedByNumber && keptInside && ignored,
                       "詳細欄の時刻に数字を入れると、その時刻へ動く（2.25 秒）。曲より後ろの数字は、曲の終わりに収める。数字でない文字は、無視して元の表示に戻す");
                p->editHits ([] (drum::Transcription& t) { t.undo(); t.undo(); });
                pump();
                check (sameHits (currentHits(), hits) && lanes.selectedHit() == snareIndex, "時刻の変更も、1 回ずつ元に戻せる");
            }
            else
            {
                check (false, "詳細欄に、時刻を数字で直す欄がある");
            }

            // ---- 打点のレーン: なぞって動かす（1 つの履歴になる）、足す、消す ----
            const auto from = lanes.hitPosition (kickIndex);
            const auto to = juce::Point<float> (from.x + 40.0f, (float) lanes.laneBounds (drum::analysis::tom).getCentreY());
            lanes.mouseDown (mouseAt (lanes, from, from));
            lanes.mouseDrag (mouseAt (lanes, from + juce::Point<float> (2.0f, 0.0f), from, true));
            const bool stillThere = sameHits (currentHits(), hits);
            for (int step = 1; step <= 8; ++step)
                lanes.mouseDrag (mouseAt (lanes, from + (to - from) * ((float) step / 8.0f), from, true));
            lanes.mouseUp (mouseAt (lanes, to, from, true));
            const double movedTime = kickTime + (lanes.timeForX (to.x) - lanes.timeForX (from.x));
            const int movedIndex = lanes.selectedHit();
            check (stillThere && movedIndex >= 0 && currentHits()[(size_t) movedIndex].cls == drum::analysis::tom
                       && std::abs (currentHits()[(size_t) movedIndex].time - movedTime) < 1.0e-6 && currentHits().size() == hits.size(),
                   "打をなぞると、時刻と種類が動く（3 px までは動かない。40 px 右のタムのレーンへ: " + fixed (movedTime, 4) + " 秒）");
            p->editHits ([] (drum::Transcription& t) { t.undo(); });
            check (sameHits (currentHits(), hits), "なぞっている間の変更は、1 回の「元に戻す」で戻る");
            pump();
            check (lanes.selectedHit() == kickIndex, "元に戻すと、選んでいた打は、元の場所で選ばれている");

            const auto empty = juce::Point<float> (lanes.xForTime (2.8), (float) lanes.laneBounds (drum::analysis::cymbal).getCentreY());
            lanes.mouseDoubleClick (mouseAt (lanes, empty, empty, false, 2));
            const int added = lanes.selectedHit();
            check (currentHits().size() == hits.size() + 1 && added >= 0 && currentHits()[(size_t) added].cls == drum::analysis::cymbal
                       && std::abs (currentHits()[(size_t) added].time - 2.8) < 0.02 && drum::hitVelocity (currentHits()[(size_t) added]) == 100,
                   "レーンの空いた所をダブルクリックすると、そこに打が足されて、選ばれる（強さ 100）");
            saveSnapshot (*editor, folder, "ui_3_hit_added.png");
            const bool deleted = lanes.keyPressed (juce::KeyPress (juce::KeyPress::deleteKey));
            check (deleted && sameHits (currentHits(), hits) && lanes.selectedHit() < 0, "Delete キーで、選んだ打が消える");
            render (*p, {}, 16384);

            // ---- 見える範囲 ----
            const double all = lanes.totalLength();
            const bool zoomedIn = pressText (*analysisPage, "+");
            const bool halved = std::abs (lanes.viewLength() - 0.5 * all) < 1.0e-9 && std::abs (lanes.viewStart() - 0.25 * all) < 1.0e-9;
            const float anchorX = (float) lanes.laneBounds (0).getX() + 100.0f;
            const double anchorTime = lanes.timeForX (anchorX);
            juce::MouseWheelDetails wheel;
            wheel.deltaX = 0.0f;
            wheel.deltaY = 0.5f;
            wheel.isReversed = false;
            wheel.isSmooth = false;
            wheel.isInertial = false;
            const juce::Point<float> wheelAt (anchorX, 200.0f);
            lanes.mouseWheelMove (mouseAt (lanes, wheelAt, wheelAt, false, 0, juce::ModifierKeys (juce::ModifierKeys::commandModifier)), wheel);
            const bool anchored = lanes.viewLength() < 0.5 * all - 1.0e-6 && std::abs (lanes.timeForX (anchorX) - anchorTime) < 1.0e-6;
            const double startBefore = lanes.viewStart();
            lanes.mouseWheelMove (mouseAt (lanes, wheelAt, wheelAt, false, 0, juce::ModifierKeys()), wheel);
            const bool scrolled = lanes.viewStart() < startBefore;
            const bool memorised = std::abs (p->uiMemory.viewStart - lanes.viewStart()) < 1.0e-12 && std::abs (p->uiMemory.viewLength - lanes.viewLength()) < 1.0e-12;
            saveSnapshot (*editor, folder, "ui_4_zoomed.png");
            const bool showedAll = pressText (*analysisPage, drum::utf8 ("全体"));
            check (zoomedIn && halved && anchored && scrolled && memorised && showedAll && lanes.viewStart() <= 0.0 && std::abs (lanes.viewLength() - all) < 1.0e-9,
                   "「+」で半分の範囲に、Ctrl ＋ ホイールでマウスの位置を中心に拡大、ホイールで横に動く、「全体」で戻る");

            // ---- 再生・停止、位置、A/B ----
            const auto ruler = juce::Point<float> (lanes.xForTime (2.0), (float) lanes.rulerBounds().getCentreY());
            click (lanes, ruler);
            check (std::abs (p->previewPosition() - 2.0) < 0.01, "目盛りを押すと、再生の位置が、そこへ動く（" + fixed (p->previewPosition(), 3) + " 秒）");
            pump();
            check (showsText (*editor, "0:02.0 / 0:05.0"), "上の段に、位置と長さが出る（0:02.0 / 0:05.0）");
            const bool startedPlaying = pressId (*editor, "play");
            render (*p, {}, 22050);
            pump();
            check (startedPlaying && p->previewPlaying() && isOn (*editor, "play") && showsText (*editor, "0:02.5 / 0:05.0"),
                   "再生のボタンを押すと、再生が始まって、位置が進む（0.5 秒ぶん回して 0:02.5）");
            check (isEnabledId (*editor, "sourceStem") && isOn (*editor, "sourceKit") && ! isOn (*editor, "sourceStem") && p->previewSource() == PreviewSource::kit,
                   "始めは「再現」を聞いている。元のステムがあるので、「元のステム」を押せる");
            const bool toStem = pressId (*editor, "sourceStem");
            const auto stemBlock = render (*p, {}, 8192);
            pump();
            const bool stemSelected = p->previewSource() == PreviewSource::stem && isOn (*editor, "sourceStem") && ! isOn (*editor, "sourceKit");
            saveSnapshot (*editor, folder, "ui_5_playing_stem.png");
            const bool toKit2 = pressId (*editor, "sourceKit");
            check (toStem && stemSelected && toKit2 && p->previewSource() == PreviewSource::kit && isOn (*editor, "sourceKit") && peak (channel (stemBlock, 0)) > 0.01,
                   "「元のステム」「再現」を押すと、聞く方が入れ替わる（ボタンの色も）");
            const bool stopped = pressId (*editor, "play");
            render (*p, {}, 44100);
            pump();
            check (stopped && ! p->previewPlaying() && ! isOn (*editor, "play"), "もう一度押すと、止まる");

            // ---- MIDI の保存 ----
            const auto midiFile = work.getChildFile (drum::utf8 ("画面から保存.mid"));
            midiFile.deleteFile();
            const bool savedMidi = analysisPage->saveMidi (midiFile);
            HitList reread;
            juce::String error;
            const bool rereadOk = drum::readHitsMidi (midiFile, reread, error);
            check (savedMidi && rereadOk && sameHits (reread, hits, 1.0e-3) && showsText (*editor, drum::utf8 ("MIDI を書いた")),
                   "「MIDI を保存…」で選んだ場所に、いまの打点の MIDI ファイルができて、知らせが出る");

            // ---- キットの画面 ----
            pressId (*editor, "tabKit");
            pump();
            saveSnapshot (*editor, folder, "ui_6_kit.png");
            render (*p, {}, 44100);
            const auto padArea = kitPage->padBounds (drum::analysis::snare);
            auto* pad = kitPage->getComponentAt (padArea.getCentre());
            const float padY = 0.25f * (float) padArea.getHeight();
            const int padVelocity = drum::KitPage::velocityForPadHeight (0.25f);
            bool padPlayed = false;
            if (pad != nullptr && pad != kitPage)
            {
                const juce::Point<float> at (0.5f * (float) padArea.getWidth(), padY);
                pad->mouseDown (mouseAt (*pad, at, at));
                const auto padHeard = render (*p, {}, 8192);
                auto padHost = makeProcessor (layeredJson);
                prepare (*padHost, stereo, noAux);
                const auto padWant = render (*padHost, { { 0, 38, padVelocity } }, 8192);
                padPlayed = maxDiff (padHeard, padWant) < 2.0e-6 && peak (channel (padHeard, 0)) > 0.05;
            }
            // 上から 1/4 の所の強さ（103）で鳴るのは、4 つのうち 3 番目の音。それが、下に大きく出る
            const bool padShown = kitPage->shownSample() == 2;
            check (padPlayed && padShown && kitPage->selectedPart() == drum::analysis::snare && p->uiMemory.selectedPart == drum::analysis::snare,
                   "パッドを押すと、その種類を選んで、押した高さの強さで鳴る（上から 1/4 の所 = 強さ " + std::to_string (padVelocity)
                       + "）。鳴った音（" + std::to_string (kitPage->shownSample() + 1) + " 番目）の形が、下に大きく出る");
            check (drum::KitPage::velocityForPadHeight (0.0f) == 127 && drum::KitPage::velocityForPadHeight (1.0f) == 30, "パッドは、上の端が強さ 127、下の端が 30");

            // 詳細欄: 強さ別の音の一覧。どの行も、その行の音が鳴る強さで試し打ちする
            const auto kitModel = p->currentKit();
            const kit::Part* snarePart = nullptr;
            for (const auto& part : kitModel->parts())
                if (part.strip == drum::analysis::snare)
                    snarePart = &part;
            bool rowsOk = snarePart != nullptr && kitPage->numSampleRows() == 4;
            std::string rowText;
            for (int row = 0; rowsOk && row < kitPage->numSampleRows(); ++row)
            {
                render (*p, {}, 44100); // 前の音が消えるまで
                const int v = kitPage->auditionSample (row);
                const auto rowHeard = render (*p, {}, 8192);
                const size_t picked = kit::KitModel::sampleForLevel (*snarePart, kit::KitModel::levelForVelocity (v, snarePart->levelLoDb, snarePart->levelHiDb));
                rowsOk = v >= 1 && v <= 127 && picked == (size_t) row && peak (channel (rowHeard, 0)) > 0.01 && kitPage->shownSample() == row;
                rowText += (row > 0 ? "、" : "") + std::to_string (v);
            }
            check (rowsOk, "詳細欄に、選んだ種類の音が、小さい順に 4 つ並ぶ。行を押すと、その音が鳴る強さで鳴る（強さ " + rowText + "）");
            saveSnapshot (*editor, folder, "ui_7_kit_snare.png");

            // ---- ミックスの画面、開き直し ----
            pressId (*editor, "tabMix");
            saveSnapshot (*editor, folder, "ui_8_mix.png");
        }
        {
            // 画面を閉じて、開き直す: 同じタブ、同じ種類
            std::unique_ptr<juce::AudioProcessorEditor> base (p->createEditor());
            auto* editor = dynamic_cast<Editor*> (base.get());
            auto* kitPage = editor != nullptr ? findChild<drum::KitPage> (*editor) : nullptr;
            check (editor != nullptr && kitPage != nullptr && editor->currentPage() == Editor::mixPageIndex && kitPage->selectedPart() == drum::analysis::snare,
                   "画面を閉じて開き直すと、同じタブ（ミックス）と、キットの画面で選んでいた種類（スネア）のまま");
        }
        {
            // 打点も、元のステムも無いとき（仮の音）
            auto bare = makeProcessor ({});
            prepare (*bare, stereo, noAux);
            std::unique_ptr<juce::AudioProcessorEditor> base (bare->createEditor());
            pump();
            check (base != nullptr && ! isEnabledId (*base, "play") && ! isEnabledId (*base, "sourceStem") && isOn (*base, "sourceKit") && showsText (*base, "0:00.0 / 0:00.0"),
                   "打点もステムも無いときは、再生と「元のステム」は押せない");
            if (base != nullptr)
            {
                saveSnapshot (*base, folder, "ui_9_empty.png");
                // 打を 1 つ足すと、再生できる
                auto* analysisPage = findChild<drum::AnalysisPage> (*base);
                if (analysisPage != nullptr)
                {
                    auto& lanes = analysisPage->hitLanes();
                    const auto at = juce::Point<float> (lanes.xForTime (1.0), (float) lanes.laneBounds (drum::analysis::kick).getCentreY());
                    lanes.mouseDoubleClick (mouseAt (lanes, at, at, false, 2));
                    pump();
                    check (bare->transcription().size() == 1 && isEnabledId (*base, "play") && showsText (*base, "0:00.0 / 0:03.0"),
                           "空のレーンに打を足すと、再生できるようになる（長さは、最後の打の 2 秒後まで）");
                }
            }
        }
        {
            // なぞっている途中・選んだ直後に、ホストが状態を渡して、打点が入れ替わる（プリセットの切り替え、DAW の「元に戻す」）。
            // 画面は、選んだ打を、番号で持っていて、画面の次の更新（タイマー）までは、番号が古い。その間の操作で、入れ替わった打点の、
            // 別の打を、動かさない・消さない（2026-12-26 まで、動かして・消していた。なぞっている途中の分は、元に戻すこともできなかった）
            auto q = makeProcessor (layeredJson);
            q->setStemFile (stemFile);
            pumpUntil ([&q] { return q->stemAudio() != nullptr; });
            prepare (*q, stereo, noAux);
            std::unique_ptr<juce::AudioProcessorEditor> base (q->createEditor());
            auto* analysisPage = base != nullptr ? findChild<drum::AnalysisPage> (*base) : nullptr;
            const int kickIndex = indexOfHit (hits, 1.0017, drum::analysis::kick, 1.0e-3);
            const int snareIndex = indexOfHit (hits, 1.5008, drum::analysis::snare, 1.0e-3);
            juce::MemoryBlock original, other;
            q->getStateInformation (original);
            // 渡す状態: 頭の 2 つの打を除いた打点（番号が、2 つずれる）
            const HitList fewer (hits.begin() + std::min<std::ptrdiff_t> (2, (std::ptrdiff_t) hits.size()), hits.end());
            if (auto xml = juce::AudioProcessor::getXmlFromBinary (original.getData(), (int) original.getSize()))
            {
                xml->setAttribute ("hits", drum::encodeHits (fewer));
                juce::AudioProcessor::copyXmlToBinary (*xml, other);
            }
            if (analysisPage == nullptr || kickIndex < 2 || snareIndex < 2 || other.getSize() == 0)
            {
                check (false, "打点が入れ替わる場面の準備（画面、2 つ目より後ろのキックとスネア、渡す状態）");
            }
            else
            {
                auto& lanes = analysisPage->hitLanes();
                pump();
                const auto now = [&q] { return *q->transcription().hits(); };

                // (1) なぞっている途中に、入れ替わる
                const auto from = lanes.hitPosition (kickIndex);
                const auto to = juce::Point<float> (from.x + 40.0f, (float) lanes.laneBounds (drum::analysis::tom).getCentreY());
                lanes.mouseDown (mouseAt (lanes, from, from));
                for (int step = 1; step <= 4; ++step)
                    lanes.mouseDrag (mouseAt (lanes, from + (to - from) * ((float) step / 8.0f), from, true));
                const bool movedSoFar = ! sameHits (now(), hits) && now().size() == hits.size();
                q->setStateInformation (other.getData(), (int) other.getSize()); // メッセージスレッドから: その場で載る。画面の更新（タイマー）は、まだ
                const bool replaced = sameHits (now(), fewer);
                for (int step = 5; step <= 8; ++step)
                    lanes.mouseDrag (mouseAt (lanes, from + (to - from) * ((float) step / 8.0f), from, true));
                lanes.mouseUp (mouseAt (lanes, to, from, true));
                check (movedSoFar && replaced && sameHits (now(), fewer) && lanes.selectedHit() < 0,
                       "打をなぞっている途中に、状態が読み込まれて、打点が入れ替わったら、なぞるのは、そこで終わる（入れ替わった打点の、別の打を動かさない）");
                pump();

                // (2) 選んだ直後（画面の次の更新の前）に、入れ替わって、Delete が押される
                q->setStateInformation (original.getData(), (int) original.getSize());
                pump();
                click (lanes, lanes.hitPosition (snareIndex));
                const bool selectedSnare = lanes.selectedHit() == snareIndex && sameHits (now(), hits);
                q->setStateInformation (other.getData(), (int) other.getSize());
                lanes.keyPressed (juce::KeyPress (juce::KeyPress::deleteKey));
                const bool keptAll = sameHits (now(), fewer);
                const int found = lanes.selectedHit(); // 選んでいたスネアは、入れ替わった打点にもある（番号は、2 つ前）: 探し直して、選んだまま
                check (selectedSnare && keptAll && found == snareIndex - 2,
                       "打を選んだ直後に、状態が読み込まれて、打点が入れ替わったら、その時の Delete は、何も消さない（古い番号で、別の打を消さない。選んでいた打は、探し直す）");
                lanes.keyPressed (juce::KeyPress (juce::KeyPress::deleteKey));
                HitList withoutSnare (fewer);
                if (found >= 0 && found < (int) withoutSnare.size())
                    withoutSnare.erase (withoutSnare.begin() + found);
                check (sameHits (now(), withoutSnare) && q->transcription().canUndo(), "もう一度 Delete を押すと、選んでいた打（スネア）が消える（元に戻せる）");
                pump();

                // (3) なぞっている途中に、同じ打点の状態が読み込まれて（履歴は、そこで消える）、なぞり続けた分も、元に戻せる
                q->setStateInformation (original.getData(), (int) original.getSize());
                pump();
                const double kickTime = hits[(size_t) kickIndex].time;
                int movedIndex = -1;
                q->beginHitGesture();
                q->editHits ([&movedIndex, kickIndex, kickTime] (drum::Transcription& t) { movedIndex = t.move (kickIndex, kickTime + 0.01, drum::analysis::kick); });
                juce::MemoryBlock mid;
                q->getStateInformation (mid);
                q->setStateInformation (mid.getData(), (int) mid.getSize());
                const auto midHits = now();
                q->editHits ([movedIndex, kickTime] (drum::Transcription& t) { t.move (movedIndex, kickTime + 0.02, drum::analysis::kick); });
                q->endHitGesture();
                const bool changedAfter = ! sameHits (now(), midHits);
                const bool undoable = q->transcription().canUndo();
                q->editHits ([] (drum::Transcription& t) { t.undo(); });
                check (movedIndex >= 0 && changedAfter && undoable && sameHits (now(), midHits),
                       "なぞっている途中に、状態が読み込まれた後の変更も、元に戻せる（読み込まれた打点に戻る）");
                pump();

                // (4) なぞっている途中に、キットが読み込まれる（裏の解析が終わって、できたキットに切り替わる時と、同じ道）
                juce::String reloadError;
                const bool reloadedFirst = q->loadKit (layeredJson, reloadError);
                pump();
                const auto kickAt = lanes.hitPosition (kickIndex);
                const auto kickTo = juce::Point<float> (kickAt.x + 40.0f, kickAt.y);
                lanes.mouseDown (mouseAt (lanes, kickAt, kickAt));
                for (int step = 1; step <= 4; ++step)
                    lanes.mouseDrag (mouseAt (lanes, kickAt + (kickTo - kickAt) * ((float) step / 8.0f), kickAt, true));
                const bool draggedSoFar = ! sameHits (now(), hits);
                const bool reloaded = q->loadKit (layeredJson, reloadError); // 打点は、キットのフォルダの hits.mid のものに、入れ替わる
                const bool freshHits = sameHits (now(), hits);
                for (int step = 5; step <= 8; ++step)
                    lanes.mouseDrag (mouseAt (lanes, kickAt + (kickTo - kickAt) * ((float) step / 8.0f), kickAt, true));
                lanes.mouseUp (mouseAt (lanes, kickTo, kickAt, true));
                check (reloadedFirst && draggedSoFar && reloaded && freshHits && sameHits (now(), hits) && ! q->transcription().isEdited()
                           && ! q->transcription().canUndo(),
                       "打をなぞっている途中に、キットが読み込まれたら（解析が終わった時と同じ）、なぞるのは、そこで終わる（読み込まれた打点を、動かさない）");
                // その後は、ふつうに、なぞれる（1 回の「元に戻す」で戻る）
                pump();
                const auto again = lanes.hitPosition (kickIndex);
                lanes.mouseDown (mouseAt (lanes, again, again));
                for (int step = 1; step <= 8; ++step)
                    lanes.mouseDrag (mouseAt (lanes, again + juce::Point<float> (5.0f * (float) step, 0.0f), again, true));
                lanes.mouseUp (mouseAt (lanes, again + juce::Point<float> (40.0f, 0.0f), again, true));
                const bool movedAgain = ! sameHits (now(), hits) && now().size() == hits.size() && q->transcription().canUndo();
                q->editHits ([] (drum::Transcription& t) { t.undo(); });
                check (movedAgain && sameHits (now(), hits) && ! q->transcription().canUndo(), "その後は、ふつうに、なぞって動かせる（1 回の「元に戻す」で戻る）");

                // (5) まとめている操作（詳細欄の強さのつまみ、など）の途中に、キットが読み込まれた後の変更も、元に戻せる
                int firstIndex = -1;
                q->beginHitGesture();
                q->editHits ([&firstIndex, kickIndex, kickTime] (drum::Transcription& t) { firstIndex = t.move (kickIndex, kickTime + 0.01, drum::analysis::kick); });
                const bool reloadedInGesture = q->loadKit (layeredJson, reloadError);
                q->editHits ([kickIndex, kickTime] (drum::Transcription& t) { t.move (kickIndex, kickTime + 0.02, drum::analysis::kick); });
                q->endHitGesture();
                const bool changedInGesture = ! sameHits (now(), hits);
                const bool undoableInGesture = q->transcription().canUndo();
                q->editHits ([] (drum::Transcription& t) { t.undo(); });
                check (firstIndex >= 0 && reloadedInGesture && changedInGesture && undoableInGesture && sameHits (now(), hits),
                       "まとめている操作の途中に、キットが読み込まれた後の変更も、元に戻せる（読み込まれた打点に戻る）");
            }
        }
    }
}

#if JUCE_WINDOWS
int wmain (int argc, wchar_t** argv)
{
    juce::StringArray args;
    for (int i = 1; i < argc; ++i)
        args.add (juce::String (argv[i]));
    return run (args);
}
#else
int main (int argc, char** argv)
{
    juce::StringArray args;
    for (int i = 1; i < argc; ++i)
        args.add (juce::String::fromUTF8 (argv[i]));
    return run (args);
}
#endif
