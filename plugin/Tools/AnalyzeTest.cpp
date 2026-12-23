// ドラムのステム（WAV）と打点（CSV）から、解析（パート分け → 打点の合わせ直し → 切り出し → キット → 強さ）の結果を書き出す
// 確認用のプログラム（DAW 無しで解析を通す）。JUCE も ONNX Runtime も使わない（打点は Python かプラグインの採譜が出したものを渡す）。
//
// 使い方:
//   AnalyzeTest <in.wav> <hits.csv> <出力フォルダ> [--threads N] [--kit-size N] [--midi-offset 秒] [--wav]
//
// hits.csv は 1 行 1 打の「時刻（秒）,種類（kick／snare／hihat／tom／cymbal）」。数で始まらない行（見出し）は読み飛ばす。
// 出力フォルダにできるもの:
//   kit/             解析の結果のフォルダ（kit.json と WAV、hits.mid、analysis.json。Python の save_analysis と同じ形。
//                    プラグインと Python がそのまま読める）。--midi-offset の秒数は、hits.mid の時刻に足す
//   hits.csv         合わせ直した打点（時刻,種類,強さ,ピーク dB,分離の確からしさ）。値の無い欄は空
//   kit_samples.f64  キットの音（float64。丸める前の値。info.json の kit_lengths の順に並べたもの）
//   parts.f64        パート別の波形（float64。info.json の names の順に、1 パートずつ並べたもの。最後は残差）
//   kept.f64         分離の確からしさの材料（float64、[パート × フレーム]。残差を除く）
//   claimed.f64      同上
//   info.json        サンプリング周波数、長さ、フレーム数、パートの名前、除いた打の数、キットの音の長さ、スレッドの数、各段の所要時間（ミリ秒）
//   <パート>.wav     --wav を付けたとき（聞く用。32 bit 浮動小数点）
//
// Python の参照実装（analysis/drumeval/analyzer.py の analyze）と突き合わせるためのもの（analysis/analyze_parity.py）。
#include "../Source/Analysis/AnalysisFile.h"
#include "../Source/Analysis/Analyzer.h"
#include "../Source/Analysis/Parallel.h"
#include "WavFile.h"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <sstream>
#include <string>
#include <system_error>
#include <vector>

namespace
{
    using namespace drum::analysis;

    std::vector<Hit> readHits (const std::filesystem::path& path)
    {
        std::vector<Hit> hits;
        std::ifstream in (path);
        std::string line;
        while (std::getline (in, line))
        {
            std::stringstream fields (line);
            std::string timeText, name;
            if (! std::getline (fields, timeText, ',') || ! std::getline (fields, name, ','))
                continue;
            char* end = nullptr;
            const double time = std::strtod (timeText.c_str(), &end);
            if (end == timeText.c_str())
                continue; // 見出しの行
            while (! name.empty() && (name.back() == '\r' || name.back() == ' '))
                name.pop_back();
            const int cls = classIndex (name);
            if (cls >= 0)
                hits.push_back ({ time, cls, -1 });
        }
        return hits;
    }

    /** 数を、読み戻すと同じ値になる桁数で書く流れを開く。 */
    std::ofstream openText (const std::filesystem::path& path)
    {
        std::ofstream out (path, std::ios::binary);
        out.imbue (std::locale::classic());
        out << std::setprecision (17);
        return out;
    }
}

int main (int argc, char** argv)
{
    std::vector<std::string> positional;
    AnalysisOptions options;
    bool writeWavs = false;
    double midiOffset = 0.0;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc)
            options.numThreads = std::atoi (argv[++i]);
        else if (arg == "--kit-size" && i + 1 < argc)
            options.kitSize = std::atoi (argv[++i]);
        else if (arg == "--midi-offset" && i + 1 < argc)
            midiOffset = std::strtod (argv[++i], nullptr);
        else if (arg == "--wav")
            writeWavs = true;
        else
            positional.push_back (arg);
    }
    if (positional.size() != 3)
    {
        std::cerr << "使い方: AnalyzeTest <in.wav> <hits.csv> <出力フォルダ> [--threads N] [--kit-size N] [--midi-offset 秒] [--wav]\n";
        return 2;
    }
    const std::filesystem::path wavPath (positional[0]), hitsPath (positional[1]), outDir (positional[2]);

    drum::tools::WavData wav;
    std::string error;
    if (! drum::tools::readWav (wavPath, wav, error))
    {
        std::cerr << "WAV を読めない: " << positional[0] << "（" << error << "）\n";
        return 1;
    }
    const auto inputHits = readHits (hitsPath);
    const auto analysis = analyze (wav.mono, wav.sampleRate, inputHits, options);
    const auto& separation = analysis.separation;
    if (separation.parts.empty())
    {
        std::cerr << "打点が無い: " << positional[1] << "\n";
        return 1;
    }

    std::error_code ec;
    std::filesystem::create_directories (outDir, ec);
    std::vector<std::string> names;
    {
        std::ofstream out (outDir / "parts.f64", std::ios::binary);
        for (size_t k = 0; k < separation.parts.size(); ++k)
        {
            names.push_back (className (separation.parts[k]));
            drum::tools::appendDoubles (out, separation.audio[k]);
        }
        if (! separation.residual.empty())
        {
            names.push_back ("residual");
            drum::tools::appendDoubles (out, separation.residual);
        }
        if (! out)
        {
            std::cerr << "書けない: " << (outDir / "parts.f64").string() << "\n";
            return 1;
        }
    }
    {
        std::ofstream kept (outDir / "kept.f64", std::ios::binary), claimed (outDir / "claimed.f64", std::ios::binary);
        for (size_t k = 0; k < separation.parts.size(); ++k)
        {
            drum::tools::appendDoubles (kept, separation.stats.kept[k]);
            drum::tools::appendDoubles (claimed, separation.stats.claimed[k]);
        }
    }
    if (writeWavs)
    {
        for (size_t k = 0; k < separation.parts.size(); ++k)
            drum::tools::writeWavFloat (outDir / (names[k] + ".wav"), separation.audio[k], wav.sampleRate);
        if (! separation.residual.empty())
            drum::tools::writeWavFloat (outDir / "residual.wav", separation.residual, wav.sampleRate);
    }

    // 合わせ直した打点
    {
        auto out = openText (outDir / "hits.csv");
        out << "time_sec,class,velocity,level_db,confidence\n";
        for (size_t i = 0; i < analysis.hits.size(); ++i)
        {
            const auto& h = analysis.hits[i];
            out << h.time << ',' << className (h.cls) << ',' << h.velocity << ',';
            if (analysis.levelsDb[i])
                out << *analysis.levelsDb[i];
            out << ',';
            if (analysis.confidence[i])
                out << *analysis.confidence[i];
            out << '\n';
        }
    }

    // キット・MIDI・まとめ（製品の形式）と、キットの音の丸める前の値
    AnalysisFileInfo fileInfo;
    fileInfo.offsetSec = midiOffset;
    if (! saveAnalysis (analysis, outDir / "kit", fileInfo, error))
    {
        std::cerr << "解析の結果を書けない: " << error << "\n";
        return 1;
    }
    size_t numKitSamples = 0;
    {
        std::ofstream out (outDir / "kit_samples.f64", std::ios::binary);
        for (const auto& part : analysis.kit.parts)
            for (const auto& sample : part.samples)
            {
                drum::tools::appendDoubles (out, sample.audio);
                ++numKitSamples;
            }
    }

    const size_t numFrames = separation.stats.kept.empty() ? 0 : separation.stats.kept[0].size();
    const auto& ms = separation.milliseconds;
    const int threads = resolveThreadCount (options.numThreads);
    {
        auto info = openText (outDir / "info.json");
        info << "{\n  \"sr\": " << wav.sampleRate << ",\n  \"samples\": " << wav.mono.size() << ",\n  \"seconds\": " << analysis.duration
             << ",\n  \"frames\": " << numFrames << ",\n  \"input_hits\": " << inputHits.size() << ",\n  \"hits\": " << analysis.hits.size()
             << ",\n  \"dropped\": " << analysis.numDropped << ",\n  \"names\": [";
        for (size_t i = 0; i < names.size(); ++i)
            info << (i ? ", " : "") << '"' << names[i] << '"';
        info << "],\n  \"kit_lengths\": {";
        for (size_t p = 0; p < analysis.kit.parts.size(); ++p)
        {
            info << (p ? ", " : "") << '"' << className (analysis.kit.parts[p].cls) << "\": [";
            for (size_t j = 0; j < analysis.kit.parts[p].samples.size(); ++j)
                info << (j ? ", " : "") << analysis.kit.parts[p].samples[j].audio.size();
            info << ']';
        }
        info << "},\n  \"threads\": " << threads
             << ",\n  \"milliseconds\": {\"prepare\": " << ms[0] << ", \"iterate\": " << ms[1] << ", \"synthesize\": " << ms[2]
             << ", \"extract\": " << analysis.extractionSeconds * 1000.0 << "}\n}\n";
    }

    std::cout << positional[0] << ": " << analysis.duration << " 秒、打 " << analysis.hits.size() << "（音が無くて除いた打 " << analysis.numDropped
              << "）、パート " << separation.parts.size() << "、キットの音 " << numKitSamples << "、スレッド " << threads
              << "、所要 " << analysis.separationSeconds + analysis.extractionSeconds << " 秒（パート分け: 準備 " << ms[0] / 1000.0 << "、更新 " << ms[1] / 1000.0
              << "、逆変換 " << ms[2] / 1000.0 << "。合わせ直し〜キット " << analysis.extractionSeconds << "）\n";
    return 0;
}
