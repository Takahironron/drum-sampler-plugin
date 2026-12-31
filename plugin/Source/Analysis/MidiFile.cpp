#include "MidiFile.h"

#include <algorithm>
#include <cmath>
#include <fstream>

namespace drum::analysis
{
    namespace
    {
        constexpr int midiChannel = 9; // チャンネル 10（0 から数えて 9）= ドラム

        struct Event
        {
            long long tick = 0;
            int isNoteOn = 0; // 同じ時刻では、ノートオフ（0）を先に
            int note = 0;
            int velocity = 0;
        };

        void putBigEndian (std::vector<std::uint8_t>& out, std::uint32_t value, int numBytes)
        {
            for (int i = numBytes - 1; i >= 0; --i)
                out.push_back (static_cast<std::uint8_t> ((value >> (8 * i)) & 0xff));
        }

        /** 可変長の数（7 bit ずつ、上の桁から。最後のバイト以外は最上位の bit を立てる）。 */
        void putVariableLength (std::vector<std::uint8_t>& out, long long value)
        {
            std::uint8_t bytes[10];
            int n = 0;
            bytes[n++] = static_cast<std::uint8_t> (value & 0x7f);
            while ((value >>= 7) > 0)
                bytes[n++] = static_cast<std::uint8_t> ((value & 0x7f) | 0x80);
            while (n > 0)
                out.push_back (bytes[--n]);
        }
    }

    int midiNoteForClass (int cls) noexcept
    {
        switch (cls)
        {
            case kick:   return 36;
            case snare:  return 38;
            case hihat:  return 42;
            case tom:    return 45;
            case cymbal: return 49;
            default:     return 39;
        }
    }

    std::vector<std::uint8_t> hitsToMidi (const std::vector<Hit>& hits, double bpm, double offsetSec)
    {
        const int tpb = midiTicksPerBeat;
        std::vector<Event> events;
        events.reserve (hits.size() * 2);
        for (const auto& h : hits)
        {
            // Python: max(0, int(round((h.time + offset_sec) * bpm / 60.0 * tpb)))。round も nearbyint も、ちょうど半分は偶数へ
            const auto tick = std::max (0LL, static_cast<long long> (std::nearbyint ((h.time + offsetSec) * bpm / 60.0 * tpb)));
            const int note = midiNoteForClass (h.cls);
            const int velocity = h.velocity > 0 ? std::min (h.velocity, 127) : 100;
            events.push_back ({ tick, 1, note, velocity });
            events.push_back ({ tick + tpb / 10, 0, note, 0 });
        }
        std::stable_sort (events.begin(), events.end(), [] (const Event& a, const Event& b)
        {
            return a.tick != b.tick ? a.tick < b.tick : a.isNoteOn < b.isNoteOn;
        });

        std::vector<std::uint8_t> track;
        // テンポ（4 分音符の長さ、マイクロ秒）。mido の bpm2tempo と同じ丸め
        const auto tempo = static_cast<std::uint32_t> (std::nearbyint (60.0 * 1e6 / bpm));
        track.insert (track.end(), { 0x00, 0xff, 0x51, 0x03 });
        putBigEndian (track, tempo, 3);
        long long last = 0;
        int runningStatus = -1; // 前と同じ状態バイトは省く（mido と同じ。メタイベントの後は省かない）
        for (const auto& e : events)
        {
            putVariableLength (track, e.tick - last);
            last = e.tick;
            const int status = (e.isNoteOn ? 0x90 : 0x80) | midiChannel;
            if (status != runningStatus)
                track.push_back (static_cast<std::uint8_t> (status));
            runningStatus = status;
            track.push_back (static_cast<std::uint8_t> (e.note));
            track.push_back (static_cast<std::uint8_t> (e.velocity));
        }
        track.insert (track.end(), { 0x00, 0xff, 0x2f, 0x00 }); // トラックの終わり

        std::vector<std::uint8_t> out { 'M', 'T', 'h', 'd' };
        putBigEndian (out, 6, 4);
        putBigEndian (out, 0, 2); // 形式 0
        putBigEndian (out, 1, 2); // トラック 1 本
        putBigEndian (out, static_cast<std::uint32_t> (tpb), 2);
        out.insert (out.end(), { 'M', 'T', 'r', 'k' });
        putBigEndian (out, static_cast<std::uint32_t> (track.size()), 4);
        out.insert (out.end(), track.begin(), track.end());
        return out;
    }

    bool saveHitsMidi (const std::vector<Hit>& hits, const std::filesystem::path& file, double bpm, double offsetSec)
    {
        const auto bytes = hitsToMidi (hits, bpm, offsetSec);
        std::ofstream out (file, std::ios::binary);
        out.write (reinterpret_cast<const char*> (bytes.data()), static_cast<std::streamsize> (bytes.size()));
        out.close(); // 閉じてから確かめる（小さいファイルは、閉じる時に、初めてディスクに出る。KitFile.cpp の writeWavPcm24 の注釈）
        return static_cast<bool> (out);
    }
}
