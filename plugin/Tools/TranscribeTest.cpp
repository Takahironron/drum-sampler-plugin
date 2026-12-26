// ドラムのステム（WAV）を採譜して、途中の値と打点を書き出す確認用のプログラム（DAW 無しで解析の入口を通す）。
//
// 使い方:
//   TranscribeTest <model.onnx> <in.wav> <出力フォルダ> [--threads N] [--preload-library <ファイル>] [--skip-vc-runtime-check-before-load]
//
// ONNX Runtime は、このプログラムの隣に置いた共有ライブラリを実行時に読み込む（ビルドが写す。Source/Analysis/OnnxRuntimeLoader.h）。
// `--preload-library` は、先に別の ONNX Runtime を読み込んでおく（DAW の中で、他のプラグインや Windows が別の版を読み込んでいる
// 場面を作る。それでも隣のライブラリを使うことの確認用）。決まった版の Visual C++ の実行時 DLL（MSVCP140.dll）を渡すと、
// DAW が古い版を先に読み込んでいる場面になる（Windows。古ければ、ONNX Runtime を読み込まずに断る）。
// `--skip-vc-runtime-check-before-load` は、テスト用: 読み込む前の、実行時 DLL の確かめを飛ばして、読み込んだ後の確かめ
// だけにする（その枝を、CI で通すため。OnnxRuntimeLoader.h の skipVcRuntimeCheckBeforeLoadForTests）。
//
// 出力フォルダにできるもの:
//   features.f32   対数メル（float32、行優先の [フレーム × メル]）
//   probs.f32      モデルの出力の確率（float32、行優先の [フレーム × 種類]）
//   hits.csv       打点（time_sec,class,probability）
//   info.json      フレーム数、メルの数、種類、音の長さ、入力の音量をそろえたか（level_input）と掛けた倍率（input_gain）、各段の所要時間（ミリ秒）
//
// モデルの設定（対数メルの設定、種類、しきい値、入力の音量）は、.onnx と同じ名前の .json から読む（Python の drumeval.infer の
// load_meta、model_input_level と同じ）。
// Python の参照実装（analysis/drumeval/infer.py の transcribe_onnx）と突き合わせるためのもの（analysis/transcribe_parity.py）。
#include <juce_audio_utils/juce_audio_utils.h>

#include "../Source/Analysis/OnnxRuntimeLoader.h"
#include "../Source/Analysis/Transcriber.h"
#include "../Source/StemAnalysis.h"
#include "Console.h"

#include <iostream>

namespace
{
    using namespace drum::analysis;
    using drum::readModelInfo; // モデルの json と音声ファイルの読み込みは、プラグインと同じ関数（Source/StemAnalysis）
    using drum::readMono;

    bool writeFloats (const juce::File& file, const std::vector<float>& data)
    {
        file.deleteFile();
        juce::FileOutputStream out (file);
        return out.openedOk() && (data.empty() || out.write (data.data(), data.size() * sizeof (float)));
    }

    double millisecondsSince (juce::int64 startTicks)
    {
        return juce::Time::highResolutionTicksToSeconds (juce::Time::getHighResolutionTicks() - startTicks) * 1000.0;
    }
}

int main (int argc, char** argv)
{
    drum::tools::useUtf8Console();
    juce::StringArray args;
    for (int i = 1; i < argc; ++i)
        args.add (juce::String (juce::CharPointer_UTF8 (argv[i])));
    if (args.size() < 3)
    {
        std::cerr << "使い方: TranscribeTest <model.onnx> <in.wav> <出力フォルダ> [--threads N] [--preload-library <ファイル>]" << std::endl;
        return 2;
    }
    const auto cwd = juce::File::getCurrentWorkingDirectory();
    const auto modelFile = cwd.getChildFile (args[0]);
    const auto wavFile = cwd.getChildFile (args[1]);
    const auto outDir = cwd.getChildFile (args[2]);
    int numThreads = 0;
    const int threadsAt = args.indexOf ("--threads");
    if (threadsAt >= 0 && threadsAt + 1 < args.size())
        numThreads = args[threadsAt + 1].getIntValue();

    juce::String error;
    ModelInfo info;
    if (! readModelInfo (modelFile.withFileExtension (".json"), info, error))
    {
        std::cerr << error.toRawUTF8() << std::endl;
        return 1;
    }
    juce::MemoryBlock modelBytes;
    if (! modelFile.loadFileAsData (modelBytes))
    {
        std::cerr << "モデルを読めない: " << modelFile.getFullPathName().toRawUTF8() << std::endl;
        return 1;
    }
    std::vector<double> mono;
    int sampleRate = 0;
    if (! readMono (wavFile, mono, sampleRate, error))
    {
        std::cerr << error.toRawUTF8() << std::endl;
        return 1;
    }
    if (! outDir.createDirectory())
    {
        std::cerr << "出力フォルダを作れない: " << outDir.getFullPathName().toRawUTF8() << std::endl;
        return 1;
    }

    juce::DynamicLibrary preloaded; // プログラムが終わるまで読み込んだままにする
    const int preloadAt = args.indexOf ("--preload-library");
    if (preloadAt >= 0 && preloadAt + 1 < args.size())
    {
        if (! preloaded.open (args[preloadAt + 1]))
        {
            std::cerr << "先に読み込むライブラリを読み込めない: " << args[preloadAt + 1].toRawUTF8() << std::endl;
            return 1;
        }
        // OrtApiBase の 2 つ目の関数が、版の文字列を返す（onnxruntime_c_api.h）
        struct ApiBaseHead
        {
            const void* (*getApi) (juce::uint32);
            const char* (*getVersionString)();
        };
        using GetApiBase = const ApiBaseHead* (*)();
        const auto getApiBase = reinterpret_cast<GetApiBase> (preloaded.getFunction ("OrtGetApiBase"));
        const auto* base = getApiBase != nullptr ? getApiBase() : nullptr;
        if (base != nullptr)
            std::cout << "先に読み込んだ別の ONNX Runtime: " << args[preloadAt + 1].toRawUTF8() << "（版 " << base->getVersionString() << "）" << std::endl;
        else // ONNX Runtime ではないライブラリ（決まった版の Visual C++ の実行時 DLL など。analysis/fetch_vc_runtime.py）
            std::cout << "先に読み込んだライブラリ: " << args[preloadAt + 1].toRawUTF8() << std::endl;
    }

    if (args.contains ("--skip-vc-runtime-check-before-load"))
    {
        skipVcRuntimeCheckBeforeLoadForTests();
        std::cout << "読み込む前の、実行時 DLL の確かめを飛ばす（テスト用。読み込んだ後の確かめだけ）" << std::endl;
    }
    std::string loadError;
    if (! loadOnnxRuntime ({}, loadError)) // このプログラムの隣に置いた共有ライブラリを読み込む（ビルドが写す）
    {
        std::cerr << loadError << std::endl;
        return 1;
    }
    std::cout << "ONNX Runtime " << onnxRuntimeVersion() << "（" << pathToUtf8 (onnxRuntimeLocation()) << "）" << std::endl;
    if (const auto note = onnxRuntimeVcRuntimeNote(); ! note.empty()) // Windows だけ
        std::cout << "Visual C++ の実行時 DLL（MSVCP140.dll）: " << note << std::endl;

    try
    {
        const auto t0 = juce::Time::getHighResolutionTicks();
        const Transcriber transcriber (modelBytes.getData(), modelBytes.getSize(), info, numThreads);
        const double loadMs = millisecondsSince (t0);

        // transcribe() と同じ手順を、所要時間を測りながら 1 段ずつ行う
        auto t = juce::Time::getHighResolutionTicks();
        auto resampled = resampleTo (mono, sampleRate, info.features.sampleRate);
        double inputGainUsed = 1.0; // モデルの json に input_level があれば、音量をそろえる
        if (info.levelInput)
        {
            inputGainUsed = inputGain (resampled, info.inputLevelDbfs);
            for (auto& v : resampled)
                v *= inputGainUsed;
        }
        const double resampleMs = millisecondsSince (t);
        t = juce::Time::getHighResolutionTicks();
        const auto features = logMel (resampled, info.features);
        const double featuresMs = millisecondsSince (t);
        t = juce::Time::getHighResolutionTicks();
        int numFrames = 0;
        const auto probabilities = transcriber.run (features, numFrames);
        const double inferenceMs = millisecondsSince (t);
        const auto hits = pickHits (probabilities.data(), numFrames, static_cast<int> (info.classes.size()), info.features, info.thresholds);

        if (! writeFloats (outDir.getChildFile ("features.f32"), features.data) || ! writeFloats (outDir.getChildFile ("probs.f32"), probabilities))
        {
            std::cerr << "書き出せない: " << outDir.getFullPathName().toRawUTF8() << std::endl;
            return 1;
        }
        juce::String csv = "time_sec,class,probability\n";
        for (const auto& h : hits)
            csv << juce::String (h.time, 9) << "," << juce::String (info.classes[static_cast<size_t> (h.classIndex)]) << "," << juce::String (h.probability, 6) << "\n";
        outDir.getChildFile ("hits.csv").replaceWithText (csv, false, false, "\n");

        auto* obj = new juce::DynamicObject();
        obj->setProperty ("sample_rate", sampleRate);
        obj->setProperty ("seconds", static_cast<double> (mono.size()) / sampleRate);
        obj->setProperty ("frames", features.numFrames);
        obj->setProperty ("mels", features.numMels);
        obj->setProperty ("output_frames", numFrames);
        juce::Array<juce::var> classes;
        for (const auto& c : info.classes)
            classes.add (juce::String (c));
        obj->setProperty ("classes", classes);
        obj->setProperty ("hits", static_cast<int> (hits.size()));
        obj->setProperty ("level_input", info.levelInput);
        obj->setProperty ("input_gain", juce::String (inputGainUsed, 17)); // 桁を落とさないように、文字で書く
        auto* ms = new juce::DynamicObject();
        ms->setProperty ("load_model", loadMs);
        ms->setProperty ("resample", resampleMs);
        ms->setProperty ("features", featuresMs);
        ms->setProperty ("inference", inferenceMs);
        obj->setProperty ("milliseconds", juce::var (ms));
        outDir.getChildFile ("info.json").replaceWithText (juce::JSON::toString (juce::var (obj)), false, false, "\n");

        std::cout << "音の長さ " << juce::String (static_cast<double> (mono.size()) / sampleRate, 2) << " 秒（" << sampleRate << " Hz）、フレーム " << features.numFrames
                  << "、打 " << hits.size() << "  所要: 間引き " << juce::String (resampleMs, 1) << " ms、対数メル " << juce::String (featuresMs, 1)
                  << " ms、推論 " << juce::String (inferenceMs, 1) << " ms（モデルの読み込み " << juce::String (loadMs, 1) << " ms）" << std::endl;
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
