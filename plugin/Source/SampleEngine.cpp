#include "SampleEngine.h"

#include <algorithm>
#include <cmath>
#include <iterator>

namespace kit
{
    std::atomic<juce::int64> SampleVoice::counter { 0 };

    void SampleVoice::start (const std::shared_ptr<const KitModel>& owner, const Sample* s, double hostRate, float g, int part, int strip) noexcept
    {
        kitRef = owner; // 参照の数を増やすだけ（メモリの確保もロックも無い）
        sample = s;
        position = 0.0;
        increment = s->sampleRate / hostRate;
        gain = g;
        chokeCountdown = -1;
        fadePos = 0;
        ownerPart = part;
        stripIndex = strip;
        startOrder = ++counter;
    }

    void SampleVoice::stop() noexcept
    {
        // キットへの参照を手放す。最後の 1 つはエンジンの保管（SampleEngine::kept）が持つので、ここでキットが解放されることは無い
        sample = nullptr;
        kitRef.reset();
    }

    void SampleVoice::choke (int delaySamples, int fadeSamples) noexcept
    {
        if (sample == nullptr || chokeCountdown >= 0)
            return;
        chokeCountdown = juce::jmax (0, delaySamples);
        fadePos = 0;
        fadeLength = juce::jmax (1, fadeSamples);
    }

    void SampleVoice::render (float* dest, int numSamples) noexcept
    {
        if (sample == nullptr)
            return;
        const auto* src = sample->buffer.getReadPointer (0);
        const int n = sample->buffer.getNumSamples();
        for (int i = 0; i < numSamples; ++i)
        {
            const int idx = (int) position;
            if (idx >= n)
            {
                stop();
                return;
            }
            float g = gain;
            if (chokeCountdown > 0)
            {
                --chokeCountdown;
            }
            else if (chokeCountdown == 0)
            {
                // フェード: 1 から始まり、fadeLength サンプル目で 0（そこで止める）
                if (fadePos >= fadeLength)
                {
                    stop();
                    return;
                }
                g *= 1.0f - (float) fadePos / (float) fadeLength;
                ++fadePos;
            }
            const float frac = (float) (position - idx);
            const float next = idx + 1 < n ? src[idx + 1] : 0.0f;
            dest[i] += (src[idx] + (next - src[idx]) * frac) * g;
            position += increment;
        }
    }

    void SampleEngine::prepare (double hostRate) noexcept
    {
        requestedRate.store (hostRate);
    }

    void SampleEngine::updateTimings() noexcept
    {
        leadSamples = kit != nullptr ? (int) std::lround (kit->leadSeconds() * sampleRate) : 0;
        fadeSamples = juce::jmax (1, (int) (chokeFadeSeconds * sampleRate));
    }

    void SampleEngine::setKit (std::shared_ptr<const KitModel> newKit)
    {
        if (newKit == nullptr)
            return;
        {
            // 先に保管へ入れる（音を鳴らすスレッドが持つキットは、いつも保管にも入っている）
            const juce::ScopedLock keep (keptLock);
            if (std::find (kept.begin(), kept.end(), newKit) == kept.end())
                kept.push_back (newKit);
        }
        {
            const juce::SpinLock::ScopedLockType lock (pendingLock);
            pendingKit.swap (newKit);
        }
        newKit.reset(); // 取り込まれないまま差し替えられた、前の保留（あれば）
        releaseUnusedKits();
    }

    int SampleEngine::releaseUnusedKits()
    {
        // 参照が保管の 1 つだけになったキットは、もうだれも使っていない（保管からしか参照を作れないので、この後に使われることも無い）
        std::vector<std::shared_ptr<const KitModel>> unused; // 解放は、ロックの外で
        const juce::ScopedLock keep (keptLock);
        const auto firstUnused = std::stable_partition (kept.begin(), kept.end(), [] (const auto& k) { return k.use_count() > 1; });
        unused.assign (std::make_move_iterator (firstUnused), std::make_move_iterator (kept.end()));
        kept.erase (firstUnused, kept.end());
        return juce::jmax (0, (int) kept.size() - 1);
    }

    void SampleEngine::beginBlock() noexcept
    {
        const double rate = requestedRate.load();
        if (! juce::exactlyEqual (rate, sampleRate))
        {
            for (auto& v : voices)
                v.stop();
            sampleRate = rate;
            updateTimings();
        }

        const juce::SpinLock::ScopedTryLockType lock (pendingLock);
        if (lock.isLocked() && pendingKit != nullptr)
        {
            // 前のキットは、ここでは解放されない（保管が参照を持っている）。鳴っている音は、自分のキットを読みながら 5 ms で消える
            kit = std::move (pendingKit);
            pendingKit = nullptr;
            updateTimings();
            for (auto& v : voices)
                v.choke (0, fadeSamples);
        }
    }

    void SampleEngine::noteOn (int midiNote, int velocity) noexcept
    {
        if (kit == nullptr)
            return;
        const Part* part = kit->partForNote (midiNote);
        if (part == nullptr || part->samples.empty() || part->strip < 0)
            return;
        const int partIndex = (int) (part - kit->parts().data());

        // 強さ → 目標のピーク dB。ピークが目標に最も近い音を選び（同じ近さなら小さい方）、残りの差を音量で合わせる
        const double targetDb = KitModel::levelForVelocity (velocity, part->levelLoDb, part->levelHiDb);
        size_t pick = 0;
        double best = std::abs (part->samples[0].peakDb - targetDb);
        for (size_t i = 1; i < part->samples.size(); ++i)
        {
            const double d = std::abs (part->samples[i].peakDb - targetDb);
            if (d < best)
            {
                best = d;
                pick = i;
            }
        }
        const Sample& s = part->samples[pick];
        const float gain = (float) std::pow (10.0, juce::jmin (targetDb - s.peakDb, maxBoostDb) / 20.0);

        if (part->choke)
            for (auto& v : voices)
                if (v.isActive() && v.owner() == partIndex)
                    v.choke (leadSamples, fadeSamples);

        SampleVoice* target = nullptr;
        for (auto& v : voices)
            if (! v.isActive()) { target = &v; break; }
        if (target == nullptr)
        {
            target = &voices[0];
            for (auto& v : voices)
                if (v.startedAt() < target->startedAt())
                    target = &v;
        }
        target->start (kit, &s, sampleRate, gain, partIndex, part->strip);
    }

    void SampleEngine::chokeAll() noexcept
    {
        for (auto& v : voices)
            v.choke (0, fadeSamples);
    }

    void SampleEngine::renderParts (juce::AudioBuffer<float>& parts, int numSamples) noexcept
    {
        jassert (parts.getNumChannels() >= numStrips && parts.getNumSamples() >= numSamples);
        for (auto& v : voices)
            if (v.isActive())
                v.render (parts.getWritePointer (v.strip()), numSamples);
    }
}
