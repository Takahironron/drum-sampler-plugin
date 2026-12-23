// 確認用のプログラムのための、小さな WAV の読み書き（JUCE を使わないプログラム用。標準ライブラリだけ）。
// 読めるのは PCM（16／24／32 bit）と浮動小数点（32／64 bit）。モノラルにするときはチャンネルの平均（Python の `load_mono` と同じ）。
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

namespace drum::tools
{
    struct WavData
    {
        int sampleRate = 0;
        int channels = 0;
        std::vector<double> mono;
    };

    inline bool readWav (const std::filesystem::path& path, WavData& out, std::string& error)
    {
        std::ifstream in (path, std::ios::binary);
        if (! in)
        {
            error = "ファイルを開けない";
            return false;
        }
        const std::vector<char> bytes ((std::istreambuf_iterator<char> (in)), std::istreambuf_iterator<char>());
        const auto u16 = [&] (size_t p) { std::uint16_t v; std::memcpy (&v, bytes.data() + p, 2); return v; };
        const auto u32 = [&] (size_t p) { std::uint32_t v; std::memcpy (&v, bytes.data() + p, 4); return v; };
        if (bytes.size() < 12 || std::memcmp (bytes.data(), "RIFF", 4) != 0 || std::memcmp (bytes.data() + 8, "WAVE", 4) != 0)
        {
            error = "WAV ではない";
            return false;
        }
        int format = 0, bits = 0;
        size_t dataPos = 0, dataSize = 0;
        for (size_t p = 12; p + 8 <= bytes.size();)
        {
            const size_t size = u32 (p + 4), body = p + 8;
            if (std::memcmp (bytes.data() + p, "fmt ", 4) == 0 && body + 16 <= bytes.size())
            {
                format = u16 (body);
                out.channels = u16 (body + 2);
                out.sampleRate = static_cast<int> (u32 (body + 4));
                bits = u16 (body + 14);
                if (format == 0xFFFE && size >= 26) // WAVE_FORMAT_EXTENSIBLE: 本当の形式は SubFormat の頭の 2 バイト
                    format = u16 (body + 24);
            }
            else if (std::memcmp (bytes.data() + p, "data", 4) == 0)
            {
                dataPos = body;
                dataSize = std::min (size, bytes.size() - body);
                break;
            }
            p = body + size + (size & 1u);
        }
        const bool isFloat = format == 3, isPcm = format == 1;
        if (dataPos == 0 || out.channels <= 0 || ! ((isFloat && (bits == 32 || bits == 64)) || (isPcm && (bits == 16 || bits == 24 || bits == 32))))
        {
            error = "読めない形式の WAV（PCM 16/24/32 bit か、浮動小数点 32/64 bit だけ）";
            return false;
        }
        const size_t bytesPerSample = static_cast<size_t> (bits / 8);
        const size_t numFrames = dataSize / (bytesPerSample * static_cast<size_t> (out.channels));
        out.mono.assign (numFrames, 0.0);
        const unsigned char* p = reinterpret_cast<const unsigned char*> (bytes.data()) + dataPos;
        for (size_t i = 0; i < numFrames; ++i)
        {
            double sum = 0.0;
            for (int c = 0; c < out.channels; ++c, p += bytesPerSample)
            {
                double v = 0.0;
                if (isFloat && bits == 32)
                {
                    float f;
                    std::memcpy (&f, p, 4);
                    v = f;
                }
                else if (isFloat)
                    std::memcpy (&v, p, 8);
                else if (bits == 16)
                    v = static_cast<std::int16_t> (static_cast<std::uint16_t> (p[0] | (p[1] << 8))) / 32768.0;
                else if (bits == 24)
                    v = (static_cast<std::int32_t> ((static_cast<std::uint32_t> (p[0]) << 8) | (static_cast<std::uint32_t> (p[1]) << 16) | (static_cast<std::uint32_t> (p[2]) << 24)) >> 8) / 8388608.0;
                else
                {
                    std::int32_t s;
                    std::memcpy (&s, p, 4);
                    v = s / 2147483648.0;
                }
                sum += v;
            }
            out.mono[i] = out.channels == 1 ? sum : sum / out.channels;
        }
        return true;
    }

    /** モノラルの 32 bit 浮動小数点の WAV を書く。 */
    inline bool writeWavFloat (const std::filesystem::path& path, const std::vector<double>& mono, int sampleRate)
    {
        std::ofstream out (path, std::ios::binary);
        if (! out)
            return false;
        const std::uint32_t dataSize = static_cast<std::uint32_t> (mono.size() * 4);
        const auto put32 = [&] (std::uint32_t v) { out.write (reinterpret_cast<const char*> (&v), 4); };
        const auto put16 = [&] (std::uint16_t v) { out.write (reinterpret_cast<const char*> (&v), 2); };
        out.write ("RIFF", 4);
        put32 (36 + dataSize);
        out.write ("WAVEfmt ", 8);
        put32 (16);
        put16 (3); // IEEE float
        put16 (1);
        put32 (static_cast<std::uint32_t> (sampleRate));
        put32 (static_cast<std::uint32_t> (sampleRate) * 4);
        put16 (4);
        put16 (32);
        out.write ("data", 4);
        put32 (dataSize);
        for (double v : mono)
        {
            const float f = static_cast<float> (v);
            out.write (reinterpret_cast<const char*> (&f), 4);
        }
        return static_cast<bool> (out);
    }

    /** 倍精度の並びをそのまま書く（Python の `numpy.fromfile (..., dtype=numpy.float64)` で読む）。 */
    inline bool appendDoubles (std::ofstream& out, const std::vector<double>& values)
    {
        out.write (reinterpret_cast<const char*> (values.data()), static_cast<std::streamsize> (values.size() * sizeof (double)));
        return static_cast<bool> (out);
    }
}
