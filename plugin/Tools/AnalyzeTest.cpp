// ドラムのステム（WAV）と打点（CSV）から、解析（パート分け）の結果を書き出す確認用のプログラム（DAW 無しで解析を通す）。
// JUCE も ONNX Runtime も使わない（打点は Python かプラグインの採譜が出したものを渡す）。
//
// 使い方:
//   AnalyzeTest <in.wav> <hits.csv> <出力フォルダ> [--threads N] [--wav]
//
// hits.csv は 1 行 1 打の「時刻（秒）,種類（kick／snare／hihat／tom／cymbal）」。数で始まらない行（見出し）は読み飛ばす。
// 出力フォルダにできるもの:
//   parts.f64      パート別の波形（float64。info.json の names の順に、1 パートずつ並べたもの。最後は残差）
//   kept.f64       分離の確からしさの材料（float64、[パート × フレーム]。残差を除く）
//   claimed.f64    同上
//   info.json      サンプリング周波数、長さ、フレーム数、パートの名前、スレッドの数、各段の所要時間（ミリ秒）
//   <パート>.wav   --wav を付けたとき（聞く用。32 bit 浮動小数点）
//
// Python の参照実装（analysis/drumeval/nmfd.py の separate）と突き合わせるためのもの（analysis/analyze_parity.py）。
#include "../Source/Analysis/Nmfd.h"
#include "../Source/Analysis/Parallel.h"
#include "WavFile.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <sstream>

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
}

int main (int argc, char** argv)
{
    std::vector<std::string> positional;
    int threads = 0;
    bool writeWavs = false;
    for (int i = 1; i < argc; ++i)
    {
        const std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc)
            threads = std::atoi (argv[++i]);
        else if (arg == "--wav")
            writeWavs = true;
        else
            positional.push_back (arg);
    }
    if (positional.size() != 3)
    {
        std::cerr << "使い方: AnalyzeTest <in.wav> <hits.csv> <出力フォルダ> [--threads N] [--wav]\n";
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
    const auto& x = wav.mono;
    const double duration = static_cast<double> (x.size()) / wav.sampleRate;

    // Python の analyzer.analyze と同じ: 音のある範囲の打だけを、時刻の順に
    std::vector<Hit> hits;
    for (const auto& h : readHits (hitsPath))
        if (h.time >= 0.0 && h.time < duration)
            hits.push_back (h);
    std::stable_sort (hits.begin(), hits.end(), [] (const Hit& a, const Hit& b) { return a.time < b.time; });
    if (hits.empty())
    {
        std::cerr << "打点が無い: " << positional[1] << "\n";
        return 1;
    }

    const auto parts = partsForHits (hits);
    const auto config = NmfdConfig::forSampleRate (wav.sampleRate);
    const auto separation = separate (x, wav.sampleRate, hits, config, parts, threads);

    std::error_code ec;
    std::filesystem::create_directories (outDir, ec);
    std::vector<std::string> names;
    {
        std::ofstream out (outDir / "parts.f64", std::ios::binary);
        for (size_t k = 0; k < parts.size(); ++k)
        {
            names.push_back (className (parts[k]));
            drum::tools::appendDoubles (out, separation.audio[k]);
        }
        if (config.residual)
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
        for (size_t k = 0; k < parts.size(); ++k)
        {
            drum::tools::appendDoubles (kept, separation.stats.kept[k]);
            drum::tools::appendDoubles (claimed, separation.stats.claimed[k]);
        }
    }
    if (writeWavs)
    {
        for (size_t k = 0; k < parts.size(); ++k)
            drum::tools::writeWavFloat (outDir / (names[k] + ".wav"), separation.audio[k], wav.sampleRate);
        if (config.residual)
            drum::tools::writeWavFloat (outDir / "residual.wav", separation.residual, wav.sampleRate);
    }

    const size_t numFrames = separation.stats.kept.empty() ? 0 : separation.stats.kept[0].size();
    const auto& ms = separation.milliseconds;
    std::ofstream info (outDir / "info.json");
    info << "{\n  \"sr\": " << wav.sampleRate << ",\n  \"samples\": " << x.size() << ",\n  \"seconds\": " << duration
         << ",\n  \"frames\": " << numFrames << ",\n  \"hits\": " << hits.size() << ",\n  \"names\": [";
    for (size_t i = 0; i < names.size(); ++i)
        info << (i ? ", " : "") << '"' << names[i] << '"';
    info << "],\n  \"threads\": " << resolveThreadCount (threads)
         << ",\n  \"milliseconds\": {\"prepare\": " << ms[0] << ", \"iterate\": " << ms[1] << ", \"synthesize\": " << ms[2] << "}\n}\n";

    std::cout << positional[0] << ": " << duration << " 秒、打 " << hits.size() << "、パート " << parts.size() << "、スレッド " << resolveThreadCount (threads)
              << "、所要 " << (ms[0] + ms[1] + ms[2]) / 1000.0 << " 秒（準備 " << ms[0] / 1000.0 << "、更新 " << ms[1] / 1000.0 << "、逆変換 " << ms[2] / 1000.0 << "）\n";
    return 0;
}
