#include "Analyzer.h"

#include <algorithm>
#include <chrono>
#include <numeric>

namespace drum::analysis
{
    namespace
    {
        double secondsSince (std::chrono::steady_clock::time_point start)
        {
            return std::chrono::duration<double> (std::chrono::steady_clock::now() - start).count();
        }

        void sortByTime (std::vector<Hit>& hits)
        {
            std::stable_sort (hits.begin(), hits.end(), [] (const Hit& a, const Hit& b) { return a.time < b.time; });
        }

        /** 打を時刻の順に並べ（同じ時刻は元の順）、打ごとの印 `flags` も同じ順に並べ替える。 */
        void sortByTime (std::vector<Hit>& hits, std::vector<bool>& flags)
        {
            std::vector<size_t> order (hits.size());
            std::iota (order.begin(), order.end(), size_t (0));
            std::stable_sort (order.begin(), order.end(), [&] (size_t a, size_t b) { return hits[a].time < hits[b].time; });
            std::vector<Hit> sortedHits;
            std::vector<bool> sortedFlags;
            for (size_t i : order)
            {
                sortedHits.push_back (hits[i]);
                sortedFlags.push_back (i < flags.size() && flags[i]);
            }
            hits = std::move (sortedHits);
            flags = std::move (sortedFlags);
        }
    }

    Analysis analyze (const std::vector<double>& x, int sampleRate, const std::vector<Hit>& inputHits, const AnalysisOptions& options,
                      const Progress& progress)
    {
        Analysis out;
        out.sampleRate = sampleRate;
        if (sampleRate <= 0)
            return out;
        out.duration = static_cast<double> (x.size()) / sampleRate;

        // 音のある範囲の打だけを、時刻の順に
        std::vector<Hit> hits;
        for (const auto& h : inputHits)
            if (h.time >= 0.0 && h.time < out.duration && h.cls >= 0 && h.cls < numCoarseClasses)
                hits.push_back ({ h.time, h.cls, -1 });
        sortByTime (hits);
        if (hits.empty())
            return out;

        // ③ パート分け
        auto start = std::chrono::steady_clock::now();
        const auto partClasses = partsForHits (hits);
        out.separation = separate (x, sampleRate, hits, NmfdConfig::forSampleRate (sampleRate), partClasses, options.numThreads,
                                   progress ? Progress ([&progress] (double p) { return progress (separationProgressShare * p); }) : Progress());
        out.separationSeconds = secondsSince (start);
        if (out.separation.cancelled)
        {
            out.cancelled = true;
            return out;
        }
        std::vector<PartAudio> parts;
        for (size_t k = 0; k < out.separation.parts.size(); ++k)
            parts.push_back ({ out.separation.parts[k], &out.separation.audio[k] });
        const auto stillWanted = [&] (double share)
        {
            if (! progress || progress (separationProgressShare + (1.0 - separationProgressShare) * share))
                return true;
            out = Analysis();
            out.sampleRate = sampleRate;
            out.cancelled = true;
            return false;
        };

        // 打点の合わせ直し（パートの無い種類の打は、ここで除かれる）
        start = std::chrono::steady_clock::now();
        std::vector<Hit> withPart;
        for (const auto& h : hits)
            if (std::find (partClasses.begin(), partClasses.end(), h.cls) != partClasses.end())
                withPart.push_back (h);
        std::vector<bool> aligned; // 種類の立ち上がりの形に合わせられた打の印（`hits` と同じ順）
        hits = refineOnsets (parts, sampleRate, withPart, &aligned);
        sortByTime (hits, aligned);
        if (! stillWanted (0.3))
            return out;

        // そのパートに音の無い打（誤検出）を除く。除くと、前の打の区間が次の打まで伸びる
        auto levels = ownLevels (parts, sampleRate, hits);
        const auto drop = silentHits (hits, levels);
        out.numDropped = static_cast<int> (std::count (drop.begin(), drop.end(), true));
        if (out.numDropped > 0)
        {
            std::vector<Hit> kept;
            std::vector<bool> keptAligned;
            for (size_t i = 0; i < hits.size(); ++i)
                if (! drop[i])
                {
                    kept.push_back (hits[i]);
                    keptAligned.push_back (aligned[i]);
                }
            hits = std::move (kept);
            aligned = std::move (keptAligned);
            levels = ownLevels (parts, sampleRate, hits);
        }

        // ④ 一打の切り出しと ⑤ キット（他の音と重なった打は、代表音の候補から外れる。位置を合わせられなかった打も、キットの音にしない）
        out.confidence = hitConfidence (out.separation.stats, hits, sampleRate);
        const auto segments = alignedSegments (cutSegments (parts, sampleRate, hits, out.confidence), hits, aligned);
        if (! stillWanted (0.5))
            return out;
        out.kit = buildKitByLevel (segments, sampleRate, options.kitSize);

        // 強さ: 種類ごとの音量の範囲を決めて、各打の音量を 1〜127 に直す
        for (auto& part : out.kit.parts)
        {
            std::vector<double> ofClass;
            for (size_t i = 0; i < hits.size(); ++i)
                if (hits[i].cls == part.cls && levels[i])
                    ofClass.push_back (*levels[i]);
            part.levelRange = levelRangeFor (ofClass);
        }
        for (size_t i = 0; i < hits.size(); ++i)
        {
            const auto part = std::find_if (out.kit.parts.begin(), out.kit.parts.end(), [&] (const KitPart& p) { return p.cls == hits[i].cls; });
            hits[i].velocity = levels[i] && part != out.kit.parts.end() ? velocityForLevel (*levels[i], part->levelRange) : 100;
        }
        out.hits = std::move (hits);
        out.levelsDb = std::move (levels);
        out.extractionSeconds = secondsSince (start);
        if (progress)
            progress (1.0);
        return out;
    }
}
