// プレビューの「元のステム」（A/B の A）の音を、メモリに載せる。
//
// 読むのは裏のスレッド（StemLoader）。3 分のステレオのステムで、単精度で 64 MB ほど。読んだものは、作った後は変えない
// （音を鳴らすスレッドと画面が、参照で読む）。画面に波形を描くための、粗い山と谷の表も一緒に作る。
// 解析（StemAnalysis の readMono）とは別に読む: 解析はモノラルの倍精度、こちらは元のチャンネルのまま（2 チャンネルまで）の単精度。
#pragma once

#include <juce_audio_formats/juce_audio_formats.h>
#include <juce_events/juce_events.h>

#include <atomic>
#include <functional>
#include <memory>
#include <vector>

namespace drum
{
    struct StemAudio
    {
        /** 波形の表の 1 点が表すサンプルの数。 */
        static constexpr int peakBlock = 256;

        juce::File file;
        double sampleRate = 44100.0;
        juce::AudioBuffer<float> audio;       // 1 か 2 チャンネル
        std::vector<float> peakMin, peakMax;  // peakBlock サンプルごとの、チャンネルの平均の最小と最大（表示用）

        int numSamples() const noexcept { return audio.getNumSamples(); }
        double lengthSeconds() const noexcept { return sampleRate > 0.0 ? audio.getNumSamples() / sampleRate : 0.0; }
    };

    /** 音声ファイルを読んで StemAudio を作る（呼んだスレッドで読む。裏のスレッドから）。`shouldStop` が true を返したら、途中でやめて
        nullptr を返す（error は空のまま）。読めなければ nullptr と理由。3 チャンネル以上のファイルは、頭の 2 チャンネルを使う。 */
    std::shared_ptr<const StemAudio> readStemAudio (const juce::File& file, juce::String& error, const std::function<bool()>& shouldStop = {});

    /** ステムを裏のスレッドで読む。プロセッサーが 1 つ持つ。`load`・`cancel`・`onLoaded` は、メッセージスレッドで使う。
        壊すときは、止める合図を出して、止まるまで待つ（64k サンプルを読むごとに合図を見る）。 */
    class StemLoader final : private juce::Thread,
                             private juce::AsyncUpdater
    {
    public:
        StemLoader();
        ~StemLoader() override;

        /** 読み始める（前の読み込みの途中なら、止めてから）。終わると、メッセージスレッドで `onLoaded` が呼ばれる。 */
        void load (const juce::File& file);
        /** 読み込みを止めて、止まるのを待つ。`onLoaded` は呼ばれない。 */
        void cancel();
        bool isLoading() const noexcept { return loading.load(); }
        /** いま読んでいる（か、最後に読んだ）ファイル。 */
        juce::File file() const { return requested; }

        /** 読み終わった（audio が nullptr なら失敗で、error に理由）。メッセージスレッドで呼ばれる。 */
        std::function<void (std::shared_ptr<const StemAudio> audio, const juce::String& error)> onLoaded;

    private:
        void run() override;
        void handleAsyncUpdate() override;

        juce::File requested;                    // `load` で置く。スレッドは読むだけ
        std::shared_ptr<const StemAudio> result; // スレッドが書き、スレッドが終わってからメッセージスレッドが読む
        juce::String resultError;
        std::atomic<bool> loading { false };

        JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (StemLoader)
    };
}
