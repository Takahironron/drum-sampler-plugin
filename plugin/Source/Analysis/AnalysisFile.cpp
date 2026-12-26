#include "AnalysisFile.h"

#include "JsonText.h"
#include "KitFile.h"
#include "MidiFile.h"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <vector>

namespace drum::analysis
{
    namespace
    {
        /** 小数点以下 `digits` 桁に丸めた数の文字列（Python の `round (x, digits)` を JSON に書いたものと同じ値になる）。 */
        std::string rounded (double value, int digits)
        {
            char buffer[64];
            std::snprintf (buffer, sizeof (buffer), "%.*f", digits, value);
            std::string text (buffer);
            std::replace (text.begin(), text.end(), ',', '.'); // ホストがロケールを変えていても、小数点は "."
            return text;
        }

        /** 中央値（偶数個なら中央の 2 つの平均。numpy.median と同じ）。空なら呼ばない。 */
        double median (std::vector<double> values)
        {
            std::sort (values.begin(), values.end());
            const size_t n = values.size();
            return n % 2 == 1 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2.0;
        }

        /** JSON の文字列の中身（" と \ と制御文字を逃がす。UTF-8 はそのまま）。 */
        std::string escaped (const std::string& text)
        {
            std::string out;
            for (const char c : text)
            {
                if (c == '"' || c == '\\')
                    out += std::string ("\\") + c;
                else if (static_cast<unsigned char> (c) < 0x20)
                {
                    char buffer[8];
                    std::snprintf (buffer, sizeof (buffer), "\\u%04x", static_cast<unsigned> (static_cast<unsigned char> (c)));
                    out += buffer;
                }
                else
                    out += c;
            }
            return out;
        }
    }

    bool saveAnalysis (const Analysis& analysis, const std::filesystem::path& dir, const AnalysisFileInfo& info, std::string& error)
    {
        if (! saveKit (analysis.kit, dir, error))
            return false;
        if (! saveHitsMidi (analysis.hits, dir / "hits.mid", 120.0, info.offsetSec))
        {
            error = "hits.mid を書けない";
            return false;
        }

        JsonText json;
        json << "{\n  \"sr\": " << analysis.sampleRate << ",\n  \"seconds\": " << analysis.duration << ",\n  \"offset_sec\": " << info.offsetSec
             << ",\n  \"model\": \"" << escaped (info.modelName) << "\",\n  \"hits\": {";
        bool first = true;
        for (int cls = 0; cls < numCoarseClasses; ++cls)
        {
            const auto count = std::count_if (analysis.hits.begin(), analysis.hits.end(), [cls] (const Hit& h) { return h.cls == cls; });
            if (count == 0)
                continue;
            json << (first ? "\n" : ",\n") << "    \"" << className (cls) << "\": " << static_cast<int> (count);
            first = false;
        }
        json << (first ? "" : "\n  ") << "},\n  \"dropped_silent_hits\": " << analysis.numDropped;

        // 分離の確からしさ（0〜1）の中央値。低い種類は、他の音と重なっていて、切り出した音や強さが当てにならない
        json << ",\n  \"confidence_median\": {";
        first = true;
        for (int cls = 0; cls < numCoarseClasses; ++cls)
        {
            std::vector<double> values;
            for (size_t i = 0; i < analysis.hits.size() && i < analysis.confidence.size(); ++i)
                if (analysis.hits[i].cls == cls && analysis.confidence[i])
                    values.push_back (*analysis.confidence[i]);
            if (values.empty())
                continue;
            json << (first ? "\n" : ",\n") << "    \"" << className (cls) << "\": " << rounded (median (std::move (values)), 3);
            first = false;
        }
        json << (first ? "" : "\n  ") << "},\n  \"kit\": {";
        for (size_t p = 0; p < analysis.kit.parts.size(); ++p)
            json << (p ? ",\n" : "\n") << "    \"" << className (analysis.kit.parts[p].cls) << "\": " << static_cast<int> (analysis.kit.parts[p].samples.size());
        json << (analysis.kit.parts.empty() ? "" : "\n  ") << "},\n  \"level_range_db\": {";
        for (size_t p = 0; p < analysis.kit.parts.size(); ++p)
        {
            const auto& part = analysis.kit.parts[p];
            json << (p ? ",\n" : "\n") << "    \"" << className (part.cls) << "\": [" << rounded (part.levelRange.first, 2) << ", "
                 << rounded (part.levelRange.second, 2) << "]";
        }
        json << (analysis.kit.parts.empty() ? "" : "\n  ") << "},\n  \"timings_sec\": {\n    \"採譜\": " << rounded (info.transcriptionSeconds, 2)
             << ",\n    \"パート分け\": " << rounded (analysis.separationSeconds, 2) << ",\n    \"切り出しとキット\": "
             << rounded (analysis.extractionSeconds, 2) << "\n  }\n}\n";

        std::ofstream out (dir / "analysis.json", std::ios::binary);
        out << json.str();
        out.close(); // 閉じてから確かめる（小さいファイルは、閉じる時に、初めてディスクに出る。KitFile.cpp の writeWavPcm24 の注釈）
        if (! out)
        {
            error = "analysis.json を書けない";
            return false;
        }
        return true;
    }
}
