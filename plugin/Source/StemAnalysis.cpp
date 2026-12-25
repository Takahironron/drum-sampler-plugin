#include "StemAnalysis.h"

#include "Analysis/AnalysisFile.h"
#include "Analysis/Analyzer.h"
#include "Analysis/OnnxRuntimeLoader.h"
#include "AudioFileChecks.h"
#include "JsonFile.h"
#include "Text.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <new>
#include <numeric>
#include <string>

namespace drum
{
    namespace
    {
        using Clock = std::chrono::steady_clock;

        // 全体の進み具合（0〜1）のうち、各段の終わりの位置（所要時間のおおよその割合。パート分けがほとんどを占める）
        constexpr double readEnd = 0.02, transcribeEnd = 0.08, analysisEnd = 0.98;

        double secondsSince (Clock::time_point start)
        {
            return std::chrono::duration<double> (Clock::now() - start).count();
        }
    }

    bool readModelInfo (const juce::File& jsonFile, analysis::ModelInfo& info, juce::String& error)
    {
        juce::var root;
        const auto read = readJsonFile (jsonFile, root);
        if (root.getDynamicObject() == nullptr) // isObject() は、配列でも true を返す
        {
            error = utf8 ("採譜モデルの json を読めない（.onnx と同じ名前の .json が隣に要る）: ") + jsonFile.getFullPathName();
            if (read.failed())
                error += utf8 ("（") + read.getErrorMessage() + utf8 ("）");
            return false;
        }
        const auto features = root["features"];
        if (features.isObject())
        {
            info.features.sampleRate = static_cast<int> (features.getProperty ("sr", info.features.sampleRate));
            info.features.fftSize = static_cast<int> (features.getProperty ("n_fft", info.features.fftSize));
            info.features.hop = static_cast<int> (features.getProperty ("hop", info.features.hop));
            info.features.numMels = static_cast<int> (features.getProperty ("n_mels", info.features.numMels));
            info.features.fMin = static_cast<double> (features.getProperty ("f_min", info.features.fMin));
            info.features.fMax = static_cast<double> (features.getProperty ("f_max", info.features.fMax));
            info.features.logScale = static_cast<double> (features.getProperty ("log_scale", info.features.logScale));
        }
        // 上限は、壊れた json を見分けるための、広い値（ふつうのモデルは、届かない: 22050 Hz、窓 1024、コマ 220、メル 64）。
        // 桁外れの値を通すと、メモリが尽きるまで確保しに行くか、採譜の段が、何分も掛かる（2026-12-25 に測った: 16 秒のステムで、
        // 窓が 2^20 だと 162 秒、コマが 1 サンプルだと 21 秒）。窓は 65,536（2^16）まで、メルは 1,024 まで（メルのフィルタの表は、
        // メルの数 × 窓の半分。上限いっぱいで 270 MB）、コマの数は、1 秒に 1,000 まで（ふつうは 100。コマが細かいと、推論が、
        // その分だけ長く掛かり、推論の間は、中止が効かない）
        if (info.features.sampleRate <= 0 || info.features.fftSize <= 0 || info.features.hop <= 0 || info.features.numMels <= 0
            || info.features.sampleRate > 768000 || info.features.fftSize > (1 << 16) || info.features.hop > (1 << 20) || info.features.numMels > 1024
            || static_cast<juce::int64> (info.features.hop) * 1000 < info.features.sampleRate
            || ! (info.features.logScale > 0.0))
        {
            error = utf8 ("採譜モデルの json の features がおかしい: ") + jsonFile.getFullPathName();
            return false;
        }
        info.classes.clear();
        info.thresholds.clear();
        if (const auto* classes = root["classes"].getArray())
            for (const auto& c : *classes)
                info.classes.push_back (c.toString().toStdString());
        if (info.classes.empty())
        {
            error = utf8 ("採譜モデルの json に classes が無い: ") + jsonFile.getFullPathName();
            return false;
        }
        // しきい値: "thresholds"（種類別。空でないとき）があればそれ、無ければ "threshold"（1 つ）、どちらも無ければ 0.5
        const float common = static_cast<float> (static_cast<double> (root.getProperty ("threshold", 0.5)));
        const auto perClass = root["thresholds"];
        const bool hasPerClass = perClass.isObject() && perClass.getDynamicObject() != nullptr && perClass.getDynamicObject()->getProperties().size() > 0;
        for (const auto& c : info.classes)
        {
            float t = common;
            if (hasPerClass)
            {
                const juce::Identifier key { juce::String (c) };
                t = perClass.hasProperty (key) ? static_cast<float> (static_cast<double> (perClass[key])) : 0.5f; // Python の pick_hits と同じ: 辞書に無い種類は 0.5
            }
            info.thresholds.push_back (t);
        }
        // 入力の音量: "input_level": {"stat": "peak", "dbfs": -15.0}（Python の drumeval.infer.model_input_level と同じ読み方）。
        // 無ければ、そろえない。知らない物差しや形は、黙って無視しない（Python と違う音量で採譜することになる）
        info.levelInput = false;
        info.inputLevelDbfs = 0.0;
        const auto level = root["input_level"];
        if (! level.isVoid())
        {
            const auto dbfs = level.isObject() ? level["dbfs"] : juce::var();
            const bool isNumber = dbfs.isInt() || dbfs.isInt64() || dbfs.isDouble();
            if (! level.isObject() || level["stat"].toString() != "peak" || ! isNumber || ! std::isfinite (static_cast<double> (dbfs)))
            {
                error = utf8 ("採譜モデルの json の input_level を読めない（{\"stat\": \"peak\", \"dbfs\": 数} の形。新しいモデルなら、プラグインも新しい版にする）: ")
                        + jsonFile.getFullPathName();
                return false;
            }
            info.levelInput = true;
            info.inputLevelDbfs = static_cast<double> (dbfs);
        }
        return true;
    }

    bool readMono (const juce::File& file, std::vector<double>& mono, int& sampleRate, juce::String& error, double maxSeconds)
    {
        // 付属の塊の長さを、読み手を作る前に確かめる（読み手は、書いてある長さの通りに確保して、確かめずに読む。AudioFileChecks.h の 4）
        if (const auto chunkProblem = audioChunkProblem (file); chunkProblem.isNotEmpty())
        {
            error = chunkProblem + file.getFullPathName();
            return false;
        }
        juce::AudioFormatManager formats;
        formats.registerBasicFormats();
        std::unique_ptr<juce::AudioFormatReader> reader (formats.createReaderFor (file));
        if (reader == nullptr)
        {
            error = unreadableAudioMessage() + file.getFullPathName();
            return false;
        }
        // ヘッダーの言う形（チャンネル数、サンプリング周波数、長さ）を、確保の前に確かめる（壊れたヘッダーは、桁外れの値を言う。
        // 長すぎるファイルも、ここで断る。AudioFileChecks.h の 3）
        if (const auto problem = audioShapeProblem (*reader, maxSeconds); problem.isNotEmpty())
        {
            error = problem + file.getFullPathName();
            return false;
        }
        const int numChannels = static_cast<int> (reader->numChannels);
        const juce::int64 numSamples = reader->lengthInSamples;
        sampleRate = static_cast<int> (std::lround (reader->sampleRate));
        if (numChannels <= 0 || numSamples <= 0 || sampleRate <= 0)
        {
            error = utf8 ("音が入っていない: ") + file.getFullPathName();
            return false;
        }

        // 整数の形式は、左に詰めた 32 bit の整数で読んで 2^31 で割る（libsndfile と同じ値）。`read (AudioBuffer<float>*)` は単精度を
        // 経由するので使わない（32 bit の整数の WAV で、下の桁が落ちる）
        mono.assign (static_cast<size_t> (numSamples), 0.0);
        constexpr int blockSize = 1 << 16;
        std::vector<int> block (static_cast<size_t> (numChannels) * blockSize);
        std::vector<int*> channels (static_cast<size_t> (numChannels));
        for (int ch = 0; ch < numChannels; ++ch)
            channels[static_cast<size_t> (ch)] = block.data() + static_cast<size_t> (ch) * blockSize;
        const bool isFloat = reader->usesFloatingPointData;
        juce::int64 nonFinite = 0; // 数でない値（NaN、無限大）の数。浮動小数点の形式にだけ、ありうる（AudioFileChecks.h）
        for (juce::int64 pos = 0; pos < numSamples; pos += blockSize)
        {
            const int n = static_cast<int> (std::min<juce::int64> (blockSize, numSamples - pos));
            if (! reader->read (channels.data(), numChannels, pos, n, false))
            {
                error = utf8 ("音声ファイルを途中までしか読めない: ") + file.getFullPathName();
                return false;
            }
            double* const dest = mono.data() + pos;
            for (int ch = 0; ch < numChannels; ++ch)
            {
                const int* const source = channels[static_cast<size_t> (ch)];
                if (isFloat)
                {
                    for (int i = 0; i < n; ++i)
                    {
                        float value;
                        std::memcpy (&value, source + i, sizeof (value)); // 浮動小数点の形式は、同じ場所に float の bit の並びが入る
                        nonFinite += isNonFinite (value) ? 1 : 0;
                        dest[i] += static_cast<double> (value);
                    }
                }
                else
                {
                    for (int i = 0; i < n; ++i)
                        dest[i] += static_cast<double> (source[i]) / 2147483648.0;
                }
            }
        }
        if (nonFinite > 0) // そのまま解析すると、エラー無しで、全部の音が無音のキットになる（Python の load_mono も、ここで断る）
        {
            error = nonFiniteMessage (nonFinite) + file.getFullPathName();
            return false;
        }
        if (numChannels > 1)
            for (auto& v : mono) // チャンネルの平均（Python の load_mono と同じ）
                v /= numChannels;
        return true;
    }

    std::filesystem::path toStdPath (const juce::File& file)
    {
        if (file == juce::File())
            return {};
       #if JUCE_WINDOWS
        return std::filesystem::path (std::wstring (file.getFullPathName().toWideCharPointer()));
       #else
        return std::filesystem::path (file.getFullPathName().toStdString());
       #endif
    }

    juce::String stageName (AnalysisStage stage)
    {
        switch (stage)
        {
            case AnalysisStage::reading:      return utf8 ("読み込み");
            case AnalysisStage::transcribing: return utf8 ("採譜");
            case AnalysisStage::separating:   return utf8 ("パート分け");
            case AnalysisStage::buildingKit:  return utf8 ("切り出しとキット");
            case AnalysisStage::writing:      return utf8 ("書き出し");
        }
        return {};
    }

    int StemAnalysisResult::numHits() const noexcept { return std::accumulate (hits.begin(), hits.end(), 0); }
    int StemAnalysisResult::numKitSounds() const noexcept { return std::accumulate (kitSounds.begin(), kitSounds.end(), 0); }

    namespace
    {
        void run (const StemAnalysisRequest& request, const StemAnalysisProgress& progress, StemAnalysisResult& result)
        {
            const auto wanted = [&] (AnalysisStage stage, double fraction)
            {
                if (! progress || progress (stage, fraction))
                    return true;
                result.cancelled = true;
                return false;
            };

            // 読む: ONNX Runtime、採譜モデル、ステム
            auto start = Clock::now();
            if (! wanted (AnalysisStage::reading, 0.0))
                return;
            if (! request.model.existsAsFile())
            {
                result.error = utf8 ("採譜モデル（.onnx）が無い: ") + request.model.getFullPathName();
                return;
            }
            std::string loadError;
            if (! analysis::loadOnnxRuntime (toStdPath (request.onnxRuntimeLibrary), loadError))
            {
                result.error = utf8 (loadError);
                return;
            }
            analysis::ModelInfo info;
            if (! readModelInfo (request.model.withFileExtension (".json"), info, result.error))
                return;
            juce::MemoryBlock modelBytes;
            if (! request.model.loadFileAsData (modelBytes) || modelBytes.isEmpty())
            {
                result.error = utf8 ("採譜モデルを読めない: ") + request.model.getFullPathName();
                return;
            }
            std::vector<double> mono;
            int sampleRate = 0;
            if (! readMono (request.stem, mono, sampleRate, result.error))
                return;
            result.sampleRate = sampleRate;
            result.seconds = static_cast<double> (mono.size()) / sampleRate;
            result.readSeconds = secondsSince (start);

            // ② 採譜（間引き → 対数メル → 推論 → 打点を拾う）
            if (! wanted (AnalysisStage::transcribing, readEnd))
                return;
            start = Clock::now();
            std::vector<analysis::Hit> hits;
            {
                const analysis::Transcriber transcriber (modelBytes.getData(), modelBytes.getSize(), info, request.numThreads);
                // 間引きと対数メルの間も、進み具合の関数を呼ぶ（中止を見る。ふつうのモデルでは、この段は数秒だが、json の数字が
                // 極端だと、何分も掛かる）
                const auto transcription = transcriber.transcribe (mono, sampleRate, [&wanted] { return wanted (AnalysisStage::transcribing, readEnd); });
                if (transcription.cancelled)
                    return;
                hits.reserve (transcription.hits.size());
                for (const auto& onset : transcription.hits)
                {
                    // モデルの出力の列の名前 → 粗い種類（知らない名前の列は使わない。Python の analyze と同じ）
                    const int cls = analysis::coarseClassIndex (info.classes[static_cast<size_t> (onset.classIndex)]);
                    if (cls >= 0)
                        hits.push_back ({ onset.time, cls, -1 });
                }
            }
            modelBytes.reset();
            result.transcribeSeconds = secondsSince (start);
            if (hits.empty())
            {
                result.error = utf8 ("打点が 1 つも見つからなかった（ドラムのステムではないか、音が小さすぎる）");
                return;
            }

            // ③ パート分け → 打点の合わせ直し → ④ 切り出し → ⑤ キット → 強さ
            if (! wanted (AnalysisStage::separating, transcribeEnd))
                return;
            analysis::AnalysisOptions options;
            options.kitSize = request.kitSize;
            options.numThreads = request.numThreads;
            auto analysed = analysis::analyze (mono, sampleRate, hits, options, [&] (double p)
            {
                return wanted (p < analysis::separationProgressShare ? AnalysisStage::separating : AnalysisStage::buildingKit,
                               transcribeEnd + (analysisEnd - transcribeEnd) * p);
            });
            if (analysed.cancelled || result.cancelled)
            {
                result.cancelled = true;
                return;
            }
            // パート別の波形（3 分のステムで約 400 MB）と元の音は、もう要らない
            analysed.separation = analysis::Separation();
            std::vector<double>().swap (mono);

            result.separationSeconds = analysed.separationSeconds;
            result.extractionSeconds = analysed.extractionSeconds;
            result.numDropped = analysed.numDropped;
            for (const auto& h : analysed.hits)
                if (h.cls >= 0 && h.cls < analysis::numCoarseClasses)
                    ++result.hits[static_cast<size_t> (h.cls)];
            for (const auto& part : analysed.kit.parts)
                if (part.cls >= 0 && part.cls < analysis::numCoarseClasses)
                    result.kitSounds[static_cast<size_t> (part.cls)] = static_cast<int> (part.samples.size());
            if (result.numKitSounds() == 0)
            {
                result.error = utf8 ("キットを作れなかった（切り出せる打が無い）");
                return;
            }

            // 書き出し: kit.json と WAV、hits.mid、analysis.json
            if (! wanted (AnalysisStage::writing, analysisEnd))
                return;
            start = Clock::now();
            analysis::AnalysisFileInfo fileInfo;
            fileInfo.modelName = request.model.getFileName().toStdString();
            fileInfo.transcriptionSeconds = result.transcribeSeconds;
            std::string saveError;
            if (! analysis::saveAnalysis (analysed, toStdPath (request.outputDir), fileInfo, saveError))
            {
                result.error = utf8 ("解析の結果を書けない: ") + utf8 (saveError);
                return;
            }
            result.writeSeconds = secondsSince (start);
            result.kitFile = request.outputDir.getChildFile ("kit.json");
            result.ok = true;
            if (progress)
                progress (AnalysisStage::writing, 1.0);
        }
    }

    StemAnalysisResult analyzeStem (const StemAnalysisRequest& request, const StemAnalysisProgress& progress)
    {
        StemAnalysisResult result;
        const auto start = Clock::now();
        try
        {
            run (request, progress, result);
        }
        catch (const std::bad_alloc&)
        {
            result.ok = false;
            result.error = utf8 ("メモリが足りない（ステムが長すぎる）");
        }
        catch (const std::exception& e)
        {
            result.ok = false;
            result.error = utf8 ("解析の途中で失敗した: ") + utf8 (std::string (e.what()));
        }
        if (result.cancelled)
            result.ok = false;
        result.totalSeconds = secondsSince (start);
        return result;
    }
}
