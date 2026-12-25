#include "StemAudio.h"

#include "AudioFileChecks.h"
#include "StemAnalysis.h"
#include "Text.h"

#include <algorithm>
#include <cmath>

namespace drum
{
    std::shared_ptr<const StemAudio> readStemAudio (const juce::File& file, juce::String& error, const std::function<bool()>& shouldStop)
    {
        error = {};
        juce::AudioFormatManager formats;
        formats.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> reader (formats.createReaderFor (file));
        if (reader == nullptr)
        {
            error = unreadableAudioMessage() + file.getFullPathName();
            return nullptr;
        }
        const int channels = juce::jmin (2, (int) reader->numChannels);
        const juce::int64 length = reader->lengthInSamples;
        if (channels <= 0 || length <= 0 || reader->sampleRate <= 0.0)
        {
            error = utf8 ("音が入っていない: ") + file.getFullPathName();
            return nullptr;
        }
        const double seconds = (double) length / reader->sampleRate;
        if (seconds > maxStemSeconds)
        {
            error = utf8 ("長すぎる（") + juce::String (seconds / 60.0, 1) + utf8 (" 分。") + juce::String (maxStemSeconds / 60.0, 0) + utf8 (" 分まで）: ")
                    + file.getFullPathName();
            return nullptr;
        }

        auto stem = std::make_shared<StemAudio>();
        stem->file = file;
        stem->sampleRate = reader->sampleRate;
        stem->audio.setSize (channels, (int) length);
        const int numPeaks = (int) ((length + StemAudio::peakBlock - 1) / StemAudio::peakBlock);
        stem->peakMin.assign ((size_t) numPeaks, 0.0f);
        stem->peakMax.assign ((size_t) numPeaks, 0.0f);

        constexpr int blockSize = 1 << 16; // peakBlock の倍数
        juce::int64 nonFinite = 0; // 数でない値（NaN、無限大）の数。「元のステム」は、サンプルをそのまま出すので、1 つでもあれば断る（AudioFileChecks.h）
        for (juce::int64 pos = 0; pos < length; pos += blockSize)
        {
            if (shouldStop != nullptr && shouldStop())
                return nullptr;
            const int n = (int) juce::jmin ((juce::int64) blockSize, length - pos);
            if (! reader->read (&stem->audio, (int) pos, n, pos, true, channels > 1))
            {
                error = utf8 ("音声ファイルを途中までしか読めない: ") + file.getFullPathName();
                return nullptr;
            }
            for (int ch = 0; ch < channels; ++ch)
                nonFinite += countNonFinite (stem->audio.getReadPointer (ch, (int) pos), n);
            // 波形の表: チャンネルの平均の、最小と最大
            const float* const left = stem->audio.getReadPointer (0, (int) pos);
            const float* const right = channels > 1 ? stem->audio.getReadPointer (1, (int) pos) : left;
            for (int start = 0; start < n; start += StemAudio::peakBlock)
            {
                const int end = juce::jmin (n, start + StemAudio::peakBlock);
                float lo = 1.0e9f, hi = -1.0e9f;
                for (int i = start; i < end; ++i)
                {
                    const float v = 0.5f * (left[i] + right[i]);
                    lo = juce::jmin (lo, v);
                    hi = juce::jmax (hi, v);
                }
                const auto index = (size_t) ((pos + start) / StemAudio::peakBlock);
                stem->peakMin[index] = lo;
                stem->peakMax[index] = hi;
            }
        }
        if (nonFinite > 0)
        {
            error = nonFiniteMessage (nonFinite) + file.getFullPathName();
            return nullptr;
        }
        return stem;
    }

    StemLoader::StemLoader() : juce::Thread ("DrumSampler stem loader")
    {
    }

    StemLoader::~StemLoader()
    {
        cancel();
    }

    void StemLoader::load (const juce::File& file)
    {
        cancel();
        requested = file;
        result = nullptr;
        resultError = {};
        loading.store (true);
        startThread();
    }

    void StemLoader::cancel()
    {
        // 止める合図を出して、止まるまで待つ（強制終了しない）。読み終わっていて、まだ知らせていない結果は捨てる
        stopThread (-1);
        cancelPendingUpdate();
        loading.store (false);
    }

    void StemLoader::run()
    {
        juce::String error;
        auto audio = readStemAudio (requested, error, [this] { return threadShouldExit(); });
        if (threadShouldExit())
            return;
        result = std::move (audio);
        resultError = error;
        triggerAsyncUpdate();
    }

    void StemLoader::handleAsyncUpdate()
    {
        // メッセージスレッド。スレッドは、結果を置いてから知らせて終わる（ここで待つのは、終わりぎわの一瞬）
        stopThread (-1);
        loading.store (false);
        auto audio = std::move (result);
        result = nullptr;
        if (onLoaded != nullptr)
            onLoaded (std::move (audio), resultError);
    }
}
