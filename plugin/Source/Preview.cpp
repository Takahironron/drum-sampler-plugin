#include "Preview.h"

#include "Analysis/MidiFile.h"

#include <algorithm>
#include <cmath>

namespace drum
{
    namespace
    {
        float sampleAt (const float* source, juce::int64 length, juce::int64 index) noexcept
        {
            return index >= 0 && index < length ? source[index] : 0.0f;
        }

        /** 4 点の補間（Catmull-Rom）。index と index + 1 の間の、frac の位置の値。範囲の外のサンプルは 0。 */
        float interpolate (const float* source, juce::int64 length, juce::int64 index, float frac) noexcept
        {
            const float y0 = sampleAt (source, length, index - 1);
            const float y1 = sampleAt (source, length, index);
            const float y2 = sampleAt (source, length, index + 1);
            const float y3 = sampleAt (source, length, index + 2);
            const float c1 = 0.5f * (y2 - y0);
            const float c2 = y0 - 2.5f * y1 + 2.0f * y2 - 0.5f * y3;
            const float c3 = 0.5f * (y3 - y0) + 1.5f * (y1 - y2);
            return ((c3 * frac + c2) * frac + c1) * frac + y1;
        }
    }

    void Preview::Ramp::begin (float newTarget, int fadeLength) noexcept
    {
        target = newTarget;
        if (juce::exactlyEqual (value, target))
        {
            step = 0.0f;
            length = 0;
        }
        else
        {
            step = (target > value ? 1.0f : -1.0f) / (float) fadeLength;
            length = juce::jmax (1, (int) std::ceil (std::abs (target - value) * (float) fadeLength));
        }
    }

    void Preview::Ramp::end (int numSamples) noexcept
    {
        if (length > 0)
            value = numSamples >= length ? target : juce::jlimit (0.0f, 1.0f, value + step * (float) numSamples);
    }

    double Preview::position() const noexcept
    {
        const double pending = seekRequest.load();
        return pending >= 0.0 ? pending : positionSeconds.load();
    }

    juce::int64 Preview::hitSample (const Hit& h) const noexcept
    {
        return (juce::int64) std::llround (h.time * hostRate);
    }

    juce::int64 Preview::lengthSamples() const noexcept
    {
        if (const auto* stem = stemHandoff.get())
            return (juce::int64) std::llround (stem->lengthSeconds() * hostRate) + leadSamples;
        if (const auto* hits = hitsHandoff.get(); hits != nullptr && ! hits->empty())
            return (juce::int64) std::llround ((hits->back().time + tailSeconds) * hostRate);
        return 0;
    }

    void Preview::beginBlock (int numSamples) noexcept
    {
        blockSamples = numSamples;
        blockHitCount = 0;
        chokeNow = false;

        // サンプリング周波数が変わったら、位置を同じ時刻に直す
        const double rate = requestedRate.load();
        if (rate > 0.0 && ! juce::exactlyEqual (rate, hostRate))
        {
            playPosition = (juce::int64) std::llround ((double) playPosition * rate / hostRate);
            if (pendingJump >= 0)
                pendingJump = (juce::int64) std::llround ((double) pendingJump * rate / hostRate);
            hostRate = rate;
            cursorValid = false;
        }
        fadeSamples = juce::jmax (1, (int) (fadeSeconds * hostRate));

        // ステムと、ステムを遅らせる長さの差し替え: ステムが鳴っていれば、先に消してから取り込む（鳴っている音を、途中で切らない）
        const int wantedLead = (int) std::lround (leadSeconds.load() * hostRate);
        bool stemChanging = false;
        if (stemGain.value <= 0.0f)
        {
            stemHandoff.take();
            leadSamples = wantedLead;
        }
        else
        {
            stemChanging = wantedLead != leadSamples || stemHandoff.hasPendingChange();
        }
        if (hitsHandoff.take())
            cursorValid = false;

        const double seekTo = seekRequest.exchange (-1.0);
        if (seekTo >= 0.0)
            pendingJump = (juce::int64) std::llround (seekTo * hostRate);

        const bool wasPlaying = playing;
        playing = playRequested.load();
        const juce::int64 length = lengthSamples();

        // 終わりまで来たら、止めて頭に戻す
        if (playing && pendingJump < 0 && playPosition >= length)
        {
            playRequested.store (false);
            playing = false;
            pendingJump = 0;
        }

        // 止めた（か、終わりまで来た）とき、キットの音を出していなかったら: 裏で鳴らしていた音を止める。止まり切るまで
        //（エンジンが音を止めるのは 5 ms。同じ種類の次の打で止める音は、その前に leadSamples 待つ）、キットの音量は 0 のまま
        if (wasPlaying && ! playing && kitGain.value < 1.0f)
        {
            chokeNow = true;
            kitHold = fadeSamples + juce::jmax (0, leadSamples);
        }

        // 位置を飛ばすのは、ステムの音が消えているとき（鳴っていれば、先に 10 ms で消す。その間は、打を鳴らさない）
        if (pendingJump >= 0 && stemGain.value <= 0.0f)
        {
            playPosition = juce::jlimit ((juce::int64) 0, juce::jmax ((juce::int64) 0, length), pendingJump);
            pendingJump = -1;
            cursorValid = false;
            if (playing)
                chokeNow = true; // 飛ぶ前に鳴っていたキットの音を止める
        }

        // A を聞いている（再生の途中で、A を選んでいて、ステムがある）間は、キットを出さない。位置を飛ばす途中も
        const bool listeningToStem = playing && stemSelected.load() && stemHandoff.get() != nullptr;
        stemGain.begin (listeningToStem && pendingJump < 0 && ! stemChanging ? 1.0f : 0.0f, fadeSamples);
        kitGain.begin (listeningToStem || kitHold > 0 ? 0.0f : 1.0f, fadeSamples);
        rolling = playing || stemGain.value > 0.0f; // 止めた後も、ステムが消えるまでは進む

        if (playing && pendingJump < 0)
        {
            if (const auto* hits = hitsHandoff.get())
            {
                if (! cursorValid)
                {
                    // いまの位置か、それより後の、最初の打
                    const auto first = std::lower_bound (hits->begin(), hits->end(), playPosition,
                                                         [this] (const Hit& h, juce::int64 at) { return hitSample (h) < at; });
                    hitCursor = (size_t) std::distance (hits->begin(), first);
                    cursorValid = true;
                }
                blockFirstHit = hitCursor;
                const juce::int64 end = playPosition + numSamples;
                while (hitCursor < hits->size() && hitSample ((*hits)[hitCursor]) < end)
                    ++hitCursor;
                blockHitCount = (int) (hitCursor - blockFirstHit);
            }
        }
    }

    Preview::BlockHit Preview::blockHit (int i) const noexcept
    {
        const auto& h = (*hitsHandoff.get())[blockFirstHit + (size_t) i];
        const auto offset = juce::jlimit ((juce::int64) 0, (juce::int64) juce::jmax (0, blockSamples - 1), hitSample (h) - playPosition);
        return { (int) offset, analysis::midiNoteForClass (h.cls), hitVelocity (h) };
    }

    void Preview::applyKitGain (juce::AudioBuffer<float>& buffer, int numSamples) const noexcept
    {
        if (! kitGain.moving())
        {
            // 動いていない: 1（B か、止めている）ならそのまま、0（A）ならキットの音を出さない
            if (kitGain.value <= 0.0f)
                buffer.clear (0, numSamples);
            return;
        }
        for (int ch = 0; ch < buffer.getNumChannels(); ++ch)
        {
            float* const data = buffer.getWritePointer (ch);
            for (int i = 0; i < numSamples; ++i)
                data[i] *= kitGain.at (i);
        }
    }

    void Preview::addStem (float* left, float* right, int numSamples) const noexcept
    {
        const auto* stem = stemHandoff.get();
        if (stem == nullptr || left == nullptr || (! stemGain.moving() && stemGain.value <= 0.0f))
            return;
        const juce::int64 length = stem->numSamples();
        const float* const sourceLeft = stem->audio.getReadPointer (0);
        const float* const sourceRight = stem->audio.getNumChannels() > 1 ? stem->audio.getReadPointer (1) : sourceLeft;
        const bool sameRate = juce::exactlyEqual (stem->sampleRate, hostRate);
        const double ratio = stem->sampleRate / hostRate;

        for (int i = 0; i < numSamples; ++i)
        {
            const float gain = stemGain.at (i);
            if (gain <= 0.0f)
                continue;
            // キットの音は、ノートオンから leadSamples 後に立ち上がる。ステムも同じだけ遅らせる
            const juce::int64 at = playPosition + i - leadSamples;
            float l = 0.0f, r = 0.0f;
            if (sameRate)
            {
                if (at < 0 || at >= length)
                    continue;
                l = sourceLeft[at];
                r = sourceRight[at];
            }
            else
            {
                const double exact = (double) at * ratio;
                const auto index = (juce::int64) std::floor (exact);
                if (index < -2 || index > length)
                    continue;
                const float frac = (float) (exact - (double) index);
                l = interpolate (sourceLeft, length, index, frac);
                r = sourceRight != sourceLeft ? interpolate (sourceRight, length, index, frac) : l;
            }
            if (right != nullptr)
            {
                left[i] += l * gain;
                right[i] += r * gain;
            }
            else
            {
                left[i] += 0.5f * (l + r) * gain;
            }
        }
    }

    void Preview::endBlock() noexcept
    {
        if (rolling)
            playPosition += blockSamples;
        stemGain.end (blockSamples);
        kitGain.end (blockSamples);
        kitHold = juce::jmax (0, kitHold - blockSamples);
        positionSeconds.store ((double) playPosition / hostRate);
    }
}
