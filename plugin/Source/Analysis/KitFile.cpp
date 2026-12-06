#include "KitFile.h"

#include <cmath>
#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>

namespace drum::analysis
{
    namespace
    {
        /** JSON の文字列を組み立てる。数は、読み戻すと同じ値になる桁数で書く（ホストがロケールを変えていても小数点は "."）。 */
        class JsonText
        {
        public:
            JsonText()
            {
                text.imbue (std::locale::classic());
                text << std::setprecision (17);
            }

            JsonText& operator<< (const char* s)
            {
                text << s;
                return *this;
            }

            JsonText& operator<< (const std::string& s)
            {
                text << s;
                return *this;
            }

            JsonText& operator<< (int v)
            {
                text << v;
                return *this;
            }

            JsonText& operator<< (double v)
            {
                if (std::isfinite (v))
                    text << v;
                else
                    text << "null"; // JSON には無限大と非数が無い
                return *this;
            }

            JsonText& operator<< (const std::optional<double>& v)
            {
                return v ? (*this << *v) : (*this << "null");
            }

            template <typename Container, typename Write>
            JsonText& list (const Container& items, Write&& write)
            {
                text << '[';
                bool first = true;
                for (const auto& item : items)
                {
                    if (! first)
                        text << ", ";
                    first = false;
                    write (item);
                }
                text << ']';
                return *this;
            }

            std::string str() const { return text.str(); }

        private:
            std::ostringstream text;
        };
    }

    std::int32_t toPcm24 (double sample) noexcept
    {
        const double scaled = static_cast<double> (static_cast<float> (sample)) * 2147483648.0;
        if (! (scaled < 2147483647.0)) // 1.0 以上（と非数）は上限
            return std::isnan (scaled) ? 0 : 8388607;
        if (scaled <= -2147483648.0)
            return -8388608;
        return static_cast<std::int32_t> (std::floor (std::nearbyint (scaled) / 256.0));
    }

    bool writeWavPcm24 (const std::filesystem::path& path, const std::vector<double>& mono, int sampleRate)
    {
        std::ofstream out (path, std::ios::binary);
        if (! out)
            return false;
        const std::uint32_t dataSize = static_cast<std::uint32_t> (mono.size() * 3);
        const std::uint32_t padding = dataSize & 1u; // チャンクの長さが奇数なら 1 バイト足す
        const auto put32 = [&] (std::uint32_t v)
        {
            const char bytes[4] = { static_cast<char> (v & 0xFF), static_cast<char> ((v >> 8) & 0xFF), static_cast<char> ((v >> 16) & 0xFF), static_cast<char> ((v >> 24) & 0xFF) };
            out.write (bytes, 4);
        };
        const auto put16 = [&] (std::uint32_t v)
        {
            const char bytes[2] = { static_cast<char> (v & 0xFF), static_cast<char> ((v >> 8) & 0xFF) };
            out.write (bytes, 2);
        };
        out.write ("RIFF", 4);
        put32 (36 + dataSize + padding);
        out.write ("WAVEfmt ", 8);
        put32 (16);
        put16 (1); // PCM
        put16 (1); // モノラル
        put32 (static_cast<std::uint32_t> (sampleRate));
        put32 (static_cast<std::uint32_t> (sampleRate) * 3);
        put16 (3);
        put16 (24);
        out.write ("data", 4);
        put32 (dataSize);
        std::vector<char> bytes (mono.size() * 3);
        for (size_t i = 0; i < mono.size(); ++i)
        {
            const auto v = static_cast<std::uint32_t> (toPcm24 (mono[i]));
            bytes[3 * i] = static_cast<char> (v & 0xFF);
            bytes[3 * i + 1] = static_cast<char> ((v >> 8) & 0xFF);
            bytes[3 * i + 2] = static_cast<char> ((v >> 16) & 0xFF);
        }
        out.write (bytes.data(), static_cast<std::streamsize> (bytes.size()));
        if (padding)
            out.put ('\0');
        return static_cast<bool> (out);
    }

    bool saveKit (const Kit& kit, const std::filesystem::path& dir, std::string& error)
    {
        std::error_code ec;
        std::filesystem::create_directories (dir, ec);
        if (ec)
        {
            error = "フォルダを作れない: " + ec.message();
            return false;
        }

        JsonText json;
        json << "{\n  \"sr\": " << kit.sampleRate << ",\n  \"parts\": {";
        for (size_t p = 0; p < kit.parts.size(); ++p)
        {
            const auto& part = kit.parts[p];
            const std::string cls = className (part.cls);
            std::filesystem::create_directories (dir / cls, ec);
            std::vector<std::string> files;
            for (size_t j = 0; j < part.samples.size(); ++j)
            {
                files.push_back (cls + "/layer1_rr" + std::to_string (j + 1) + ".wav");
                if (ec || ! writeWavPcm24 (dir / cls / ("layer1_rr" + std::to_string (j + 1) + ".wav"), part.samples[j].audio, kit.sampleRate))
                {
                    error = "WAV を書けない: " + files.back();
                    return false;
                }
            }
            json << (p ? ",\n" : "\n") << "    \"" << cls << "\": [\n      {\n        \"vel_lo\": 1,\n        \"vel_hi\": 127,\n        \"files\": ";
            json.list (files, [&] (const std::string& f) { json << "\"" << f << "\""; });
            json << ",\n        \"source_times\": ";
            json.list (part.samples, [&] (const KitSample& s) { json << s.sourceTime; });
            json << ",\n        \"peaks_db\": ";
            json.list (part.samples, [&] (const KitSample& s) { json << s.peakDb; });
            json << ",\n        \"features\": ";
            json.list (part.samples, [&] (const KitSample& s) { json.list (s.features, [&] (double v) { json << v; }); });
            json << ",\n        \"confidence\": ";
            json.list (part.samples, [&] (const KitSample& s) { json << s.confidence; });
            json << "\n      }\n    ]";
        }
        json << "\n  },\n  \"feat_norm\": {";
        for (size_t p = 0; p < kit.parts.size(); ++p)
        {
            const auto& part = kit.parts[p];
            json << (p ? ",\n" : "\n") << "    \"" << className (part.cls) << "\": [";
            json.list (part.featureMean, [&] (double v) { json << v; });
            json << ", ";
            json.list (part.featureStd, [&] (double v) { json << v; });
            json << "]";
        }
        json << "\n  },\n  \"level_range_db\": {";
        for (size_t p = 0; p < kit.parts.size(); ++p)
        {
            const auto& part = kit.parts[p];
            json << (p ? ",\n" : "\n") << "    \"" << className (part.cls) << "\": [" << part.levelRange.first << ", " << part.levelRange.second << "]";
        }
        json << "\n  },\n  \"lead_sec\": " << sampleLeadSec << "\n}\n"; // 各音は打点のこの秒数だけ前から始まる

        std::ofstream out (dir / "kit.json", std::ios::binary);
        out << json.str();
        if (! out)
        {
            error = "kit.json を書けない";
            return false;
        }
        return true;
    }
}
