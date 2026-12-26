// ドラムのステム 1 本を解析して、キットと MIDI のフォルダを作る（プラグインの「ステムを解析」と同じ処理を、DAW 無しで通す）。
// Python の `analysis/analyze_stem.py` の C++ 版。
//
// 使い方:
//   AnalyzeStem <ステム（WAV など）> <出力フォルダ> --model <model.onnx> [--kit-size N] [--threads N] [--onnxruntime <ライブラリ>]
//
// 出力フォルダにできるもの（Python の `save_analysis` と同じ形。プラグインの「kit.json を読む」で開ける）:
//   kit.json と <種類>/layer1_rrN.wav   キット
//   hits.mid                             打点（GM ドラムマップ、チャンネル 10、120 BPM）
//   analysis.json                        打の数、キットの音の数、強さと音量の対応、所要時間
//
// 採譜モデルは、.onnx と同じ名前の .json が隣に要る。ONNX Runtime は、このプログラムの隣に置いた共有ライブラリを実行時に読み込む
// （ビルドが写す。`--onnxruntime` で別の場所を指定できる）。
// 所要時間（段ごと）を表示するので、「3 分の曲を 1 分以内」（Phase 1 段階 2 の判定）を手元で測るのにも使う。
// Python の参照実装と突き合わせる検査は analysis/pipeline_parity.py。
#include <juce_audio_formats/juce_audio_formats.h>

#include "../Source/Analysis/OnnxRuntimeLoader.h"
#include "../Source/StemAnalysis.h"
#include "Console.h"

#include <iostream>

namespace
{
    [[maybe_unused]] juce::String argumentText (const char* text) { return juce::String (juce::CharPointer_UTF8 (text)); }
    [[maybe_unused]] juce::String argumentText (const wchar_t* text) { return juce::String (text); }

    template <typename Char>
    int run (int argc, Char** argv)
    {
        drum::tools::useUtf8Console();
        juce::StringArray positional;
        juce::String modelText, libraryText;
        drum::StemAnalysisRequest request;
        for (int i = 1; i < argc; ++i)
        {
            const auto arg = argumentText (argv[i]);
            const bool hasValue = i + 1 < argc;
            if (arg == "--model" && hasValue)
                modelText = argumentText (argv[++i]);
            else if (arg == "--onnxruntime" && hasValue)
                libraryText = argumentText (argv[++i]);
            else if (arg == "--kit-size" && hasValue)
                request.kitSize = argumentText (argv[++i]).getIntValue();
            else if (arg == "--threads" && hasValue)
                request.numThreads = argumentText (argv[++i]).getIntValue();
            else
                positional.add (arg);
        }
        if (positional.size() != 2 || modelText.isEmpty())
        {
            std::cerr << "使い方: AnalyzeStem <ステム（WAV など）> <出力フォルダ> --model <model.onnx> [--kit-size N] [--threads N] [--onnxruntime <ライブラリ>]" << std::endl;
            return 2;
        }
        const auto cwd = juce::File::getCurrentWorkingDirectory();
        request.stem = cwd.getChildFile (positional[0]);
        request.outputDir = cwd.getChildFile (positional[1]);
        request.model = cwd.getChildFile (modelText);
        if (libraryText.isNotEmpty())
            request.onnxRuntimeLibrary = cwd.getChildFile (libraryText);

        auto lastStage = static_cast<drum::AnalysisStage> (-1);
        const auto result = drum::analyzeStem (request, [&lastStage] (drum::AnalysisStage stage, double)
        {
            if (stage != lastStage) // 段が変わったときだけ書く
            {
                lastStage = stage;
                std::cout << "  … " << drum::stageName (stage).toRawUTF8() << std::endl;
            }
            return true;
        });
        if (! result.ok)
        {
            std::cerr << result.error.toRawUTF8() << std::endl;
            return 1;
        }

        using drum::analysis::className;
        using drum::analysis::numCoarseClasses;
        std::cout << "ONNX Runtime " << drum::analysis::onnxRuntimeVersion() << "（" << drum::analysis::pathToUtf8 (drum::analysis::onnxRuntimeLocation()) << "）\n";
        if (const auto note = drum::analysis::onnxRuntimeVcRuntimeNote(); ! note.empty()) // Windows だけ
            std::cout << "Visual C++ の実行時 DLL（MSVCP140.dll）: " << note << "\n";
        std::cout << "解析した長さ " << juce::String (result.seconds, 1) << " 秒（" << result.sampleRate << " Hz）、所要 " << juce::String (result.totalSeconds, 1)
                  << " 秒（読み込み " << juce::String (result.readSeconds, 1) << "、採譜 " << juce::String (result.transcribeSeconds, 1)
                  << "、パート分け " << juce::String (result.separationSeconds, 1) << "、切り出しとキット " << juce::String (result.extractionSeconds, 1)
                  << "、書き出し " << juce::String (result.writeSeconds, 1) << "）\n";
        std::cout << "打の数:";
        for (int c = 0; c < numCoarseClasses; ++c)
            if (result.hits[static_cast<size_t> (c)] > 0)
                std::cout << " " << className (c) << " " << result.hits[static_cast<size_t> (c)];
        std::cout << "（音が無くて除いた打 " << result.numDropped << "） ／ キットの音の数:";
        for (int c = 0; c < numCoarseClasses; ++c)
            if (result.kitSounds[static_cast<size_t> (c)] > 0)
                std::cout << " " << className (c) << " " << result.kitSounds[static_cast<size_t> (c)];
        std::cout << "\n書き出した: " << request.outputDir.getFullPathName().toRawUTF8() << "（kit.json、hits.mid、analysis.json）" << std::endl;
        return 0;
    }
}

// Windows は、引数を UTF-16 で受け取る（日本語のファイル名を、コンソールの文字コードに依らず正しく受け取る）
#if defined (_WIN32)
int wmain (int argc, wchar_t** argv) { return run (argc, argv); }
#else
int main (int argc, char** argv) { return run (argc, argv); }
#endif
