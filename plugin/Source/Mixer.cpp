#include "Mixer.h"

#include "SampleEngine.h"

#include <cmath>

namespace kit
{
    namespace
    {
        constexpr double pi = 3.14159265358979323846;
        constexpr double quarterPi = pi / 4.0;
        constexpr double shelfQ = 0.70710678118654752440; // 1/√2（ローカットとシェルフ）

        // フィルターの周波数は、サンプリング周波数の半分の少し手前まで
        double usableFrequency (double hz, double sampleRate) noexcept
        {
            return juce::jlimit (10.0, 0.45 * sampleRate, hz);
        }

        BiquadCoefficients normalised (double b0, double b1, double b2, double a0, double a1, double a2) noexcept
        {
            return { b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0 };
        }

        double gainForDb (double db) noexcept
        {
            return std::pow (10.0, db / 20.0);
        }
    }

    // ---- 係数（Audio EQ Cookbook の式。Python の mixer.py と同じ順で計算する） ----

    BiquadCoefficients lowCutCoefficients (double hz, double sampleRate) noexcept
    {
        const double w0 = 2.0 * pi * usableFrequency (hz, sampleRate) / sampleRate;
        const double cosw = std::cos (w0);
        const double alpha = std::sin (w0) / (2.0 * shelfQ);
        return normalised ((1.0 + cosw) / 2.0, -(1.0 + cosw), (1.0 + cosw) / 2.0, 1.0 + alpha, -2.0 * cosw, 1.0 - alpha);
    }

    BiquadCoefficients lowShelfCoefficients (double hz, double gainDb, double sampleRate) noexcept
    {
        const double a = std::pow (10.0, gainDb / 40.0);
        const double w0 = 2.0 * pi * usableFrequency (hz, sampleRate) / sampleRate;
        const double cosw = std::cos (w0);
        const double beta = 2.0 * std::sqrt (a) * (std::sin (w0) / (2.0 * shelfQ));
        return normalised (a * ((a + 1.0) - (a - 1.0) * cosw + beta),
                           2.0 * a * ((a - 1.0) - (a + 1.0) * cosw),
                           a * ((a + 1.0) - (a - 1.0) * cosw - beta),
                           (a + 1.0) + (a - 1.0) * cosw + beta,
                           -2.0 * ((a - 1.0) + (a + 1.0) * cosw),
                           (a + 1.0) + (a - 1.0) * cosw - beta);
    }

    BiquadCoefficients peakCoefficients (double hz, double gainDb, double q, double sampleRate) noexcept
    {
        const double a = std::pow (10.0, gainDb / 40.0);
        const double w0 = 2.0 * pi * usableFrequency (hz, sampleRate) / sampleRate;
        const double cosw = std::cos (w0);
        const double alpha = std::sin (w0) / (2.0 * juce::jmax (0.05, q));
        return normalised (1.0 + alpha * a, -2.0 * cosw, 1.0 - alpha * a, 1.0 + alpha / a, -2.0 * cosw, 1.0 - alpha / a);
    }

    BiquadCoefficients highShelfCoefficients (double hz, double gainDb, double sampleRate) noexcept
    {
        const double a = std::pow (10.0, gainDb / 40.0);
        const double w0 = 2.0 * pi * usableFrequency (hz, sampleRate) / sampleRate;
        const double cosw = std::cos (w0);
        const double beta = 2.0 * std::sqrt (a) * (std::sin (w0) / (2.0 * shelfQ));
        return normalised (a * ((a + 1.0) + (a - 1.0) * cosw + beta),
                           -2.0 * a * ((a - 1.0) + (a + 1.0) * cosw),
                           a * ((a + 1.0) + (a - 1.0) * cosw - beta),
                           (a + 1.0) - (a - 1.0) * cosw + beta,
                           2.0 * ((a - 1.0) - (a + 1.0) * cosw),
                           (a + 1.0) - (a - 1.0) * cosw - beta);
    }

    void panGains (double pan, double& left, double& right) noexcept
    {
        // 足した強さが一定の定位（左 = cos、右 = sin）を、中央で両方がちょうど 1 になるように割る。端では片方が √2（+3 dB）
        const double theta = (juce::jlimit (-1.0, 1.0, pan) + 1.0) * quarterPi;
        left = std::cos (theta) / std::cos (quarterPi);
        right = std::sin (theta) / std::sin (quarterPi);
    }

    StripSettings StripSettings::defaultsFor (int strip) noexcept
    {
        StripSettings s;
        switch (strip)
        {
            case 0: s.lowFreq = 60.0;  s.midFreq = 400.0;  s.highFreq = 4000.0;  break; // kick
            case 1: s.lowFreq = 200.0; s.midFreq = 1000.0; s.highFreq = 6000.0;  break; // snare
            case 2: s.lowFreq = 300.0; s.midFreq = 3000.0; s.highFreq = 10000.0; break; // hihat
            case 3: s.lowFreq = 100.0; s.midFreq = 500.0;  s.highFreq = 5000.0;  break; // tom
            case 4: s.lowFreq = 300.0; s.midFreq = 3000.0; s.highFreq = 10000.0; break; // cymbal
            default: break;
        }
        return s;
    }

    // ---- 1 つのチャンネル ----

    void ChannelStrip::prepare (double rate) noexcept
    {
        sampleRate = rate;
        rampSamples = juce::jmax (1, (int) (0.02 * rate));
    }

    void ChannelStrip::reset (const StripSettings& s, bool audible) noexcept
    {
        settings = s;
        gain.reset (audible ? gainForDb (s.gainDb) : 0.0);
        pan.reset (s.pan);
        eqMix.reset (s.eqOn ? 1.0 : 0.0);
        compMix.reset (s.compOn ? 1.0 : 0.0);
        makeupDb.reset (s.makeupDb);
        lowCutHz.reset (s.lowCutHz);
        lowGainDb.reset (s.lowGainDb);
        lowFreq.reset (s.lowFreq);
        midGainDb.reset (s.midGainDb);
        midFreq.reset (s.midFreq);
        midQ.reset (s.midQ);
        highGainDb.reset (s.highGainDb);
        highFreq.reset (s.highFreq);
        lowCut.reset();
        lowShelf.reset();
        mid.reset();
        highShelf.reset();
        lowCutActive = false;
        updateEqCoefficients();
        updatePanGains();
        thresholdDb = s.thresholdDb;
        slope = 1.0 - 1.0 / juce::jmax (1.0, s.ratio);
        attackCoeff = std::exp (-1.0 / (juce::jmax (0.01, s.attackMs) * 0.001 * sampleRate));
        releaseCoeff = std::exp (-1.0 / (juce::jmax (0.01, s.releaseMs) * 0.001 * sampleRate));
        envelopeDb = 0.0;
    }

    void ChannelStrip::setTarget (const StripSettings& s, bool audible) noexcept
    {
        const bool eqWasOff = eqMix.current() <= 0.0 && ! eqMix.isMoving();
        const bool compWasOff = compMix.current() <= 0.0 && ! compMix.isMoving();
        settings = s;
        gain.setTarget (audible ? gainForDb (s.gainDb) : 0.0, rampSamples);
        pan.setTarget (s.pan, rampSamples);

        if (eqWasOff)
        {
            // 切っていた間は通していないので、前の状態を残さず、いまの設定から始める
            lowCutHz.reset (s.lowCutHz);
            lowGainDb.reset (s.lowGainDb);
            lowFreq.reset (s.lowFreq);
            midGainDb.reset (s.midGainDb);
            midFreq.reset (s.midFreq);
            midQ.reset (s.midQ);
            highGainDb.reset (s.highGainDb);
            highFreq.reset (s.highFreq);
            if (s.eqOn)
            {
                lowCut.reset();
                lowShelf.reset();
                mid.reset();
                highShelf.reset();
                lowCutActive = false;
                updateEqCoefficients();
            }
        }
        else
        {
            lowCutHz.setTarget (s.lowCutHz, rampSamples);
            lowGainDb.setTarget (s.lowGainDb, rampSamples);
            lowFreq.setTarget (s.lowFreq, rampSamples);
            midGainDb.setTarget (s.midGainDb, rampSamples);
            midFreq.setTarget (s.midFreq, rampSamples);
            midQ.setTarget (s.midQ, rampSamples);
            highGainDb.setTarget (s.highGainDb, rampSamples);
            highFreq.setTarget (s.highFreq, rampSamples);
        }
        eqMix.setTarget (s.eqOn ? 1.0 : 0.0, rampSamples);

        // しきい値と比は、すぐに変える（下げる量そのものが、アタックとリリースでなだらかに動く）
        thresholdDb = s.thresholdDb;
        slope = 1.0 - 1.0 / juce::jmax (1.0, s.ratio);
        attackCoeff = std::exp (-1.0 / (juce::jmax (0.01, s.attackMs) * 0.001 * sampleRate));
        releaseCoeff = std::exp (-1.0 / (juce::jmax (0.01, s.releaseMs) * 0.001 * sampleRate));
        if (compWasOff)
        {
            makeupDb.reset (s.makeupDb);
            envelopeDb = 0.0;
        }
        else
        {
            makeupDb.setTarget (s.makeupDb, rampSamples);
        }
        compMix.setTarget (s.compOn ? 1.0 : 0.0, rampSamples);
    }

    void ChannelStrip::updateEqCoefficients() noexcept
    {
        const bool active = lowCutHz.current() > lowCutOffHz;
        if (active)
        {
            if (! lowCutActive)
                lowCut.reset();
            lowCut.set (lowCutCoefficients (lowCutHz.current(), sampleRate));
        }
        lowCutActive = active;
        lowShelf.set (lowShelfCoefficients (lowFreq.current(), lowGainDb.current(), sampleRate));
        mid.set (peakCoefficients (midFreq.current(), midGainDb.current(), midQ.current(), sampleRate));
        highShelf.set (highShelfCoefficients (highFreq.current(), highGainDb.current(), sampleRate));
    }

    void ChannelStrip::updatePanGains() noexcept
    {
        panGains (pan.current(), panLeft, panRight);
    }

    void ChannelStrip::process (const float* in, float* left, float* right, int n) noexcept
    {
        int done = 0;
        while (done < n)
        {
            const int len = juce::jmin (controlBlock, n - done);

            const bool eqActive = eqMix.current() > 0.0 || eqMix.isMoving();
            if (eqActive)
            {
                const bool moving = lowCutHz.isMoving() || lowGainDb.isMoving() || lowFreq.isMoving() || midGainDb.isMoving()
                                    || midFreq.isMoving() || midQ.isMoving() || highGainDb.isMoving() || highFreq.isMoving();
                if (moving)
                {
                    lowCutHz.skip (len);
                    lowGainDb.skip (len);
                    lowFreq.skip (len);
                    midGainDb.skip (len);
                    midFreq.skip (len);
                    midQ.skip (len);
                    highGainDb.skip (len);
                    highFreq.skip (len);
                    updateEqCoefficients();
                }
            }
            const bool compActive = compMix.current() > 0.0 || compMix.isMoving();

            for (int i = 0; i < len; ++i)
            {
                double x = (double) in[done + i];

                if (eqActive)
                {
                    double wet = x;
                    if (lowCutActive)
                        wet = lowCut.process (wet);
                    wet = lowShelf.process (wet);
                    wet = mid.process (wet);
                    wet = highShelf.process (wet);
                    const double m = eqMix.next();
                    x = m >= 1.0 ? wet : x + m * (wet - x);
                }

                if (compActive)
                {
                    // 大きさ（dB）→ しきい値を超えた分を比で下げる（折れ目は compKneeDb の幅でなだらか）→ 下げる量をアタックとリリースでならす
                    const double level = 20.0 * std::log10 (juce::jmax (std::abs (x), compFloor));
                    const double over = level - thresholdDb;
                    double reduce = 0.0;
                    if (2.0 * over >= compKneeDb)
                    {
                        reduce = slope * over;
                    }
                    else if (2.0 * over > -compKneeDb)
                    {
                        const double t = over + compKneeDb / 2.0;
                        reduce = slope * t * t / (2.0 * compKneeDb);
                    }
                    const double c = reduce > envelopeDb ? attackCoeff : releaseCoeff;
                    envelopeDb = c * (envelopeDb - reduce) + reduce;
                    const double wet = x * std::pow (10.0, (makeupDb.next() - envelopeDb) / 20.0);
                    const double m = compMix.next();
                    x = m >= 1.0 ? wet : x + m * (wet - x);
                }

                x *= gain.next();
                if (pan.isMoving())
                {
                    pan.next();
                    updatePanGains();
                }
                if (right != nullptr)
                {
                    left[done + i] += (float) (x * panLeft);
                    right[done + i] += (float) (x * panRight);
                }
                else if (left != nullptr)
                {
                    left[done + i] += (float) (x * (0.5 * (panLeft + panRight)));
                }
            }
            done += len;
        }
    }

    // ---- 5 つのチャンネル ----

    void Mixer::prepare (double sampleRate, int maxBlockSize)
    {
        scratch.setSize (numStrips, juce::jmax (64, maxBlockSize));
        for (auto& strip : strips)
            strip.prepare (sampleRate);
        prepared = true;
        reset();
    }

    bool Mixer::anySolo() const noexcept
    {
        for (const auto& s : pending)
            if (s.solo)
                return true;
        return false;
    }

    void Mixer::reset() noexcept
    {
        const bool solo = anySolo();
        nowSeparate = wantSeparate;
        for (int i = 0; i < numStrips; ++i)
        {
            const auto& s = pending[(size_t) i];
            strips[(size_t) i].reset (s, ! s.mute && (! solo || s.solo));
        }
    }

    void Mixer::applySettings() noexcept
    {
        const bool solo = anySolo();
        for (int i = 0; i < numStrips; ++i)
        {
            const auto& s = pending[(size_t) i];
            auto& strip = strips[(size_t) i];
            bool audible = ! s.mute && (! solo || s.solo);
            if (nowSeparate[(size_t) i] != wantSeparate[(size_t) i])
            {
                // 行き先を変える: 鳴っている音を別の出力へいきなり移すと、両方の出力で音が段になる。
                // 音量が 0 になるまで待ってから（それまでは下げる）切り替える
                if (strip.isSilent())
                    nowSeparate[(size_t) i] = wantSeparate[(size_t) i];
                else
                    audible = false;
            }
            strip.setTarget (s, audible);
        }
    }

    void Mixer::render (SampleEngine& engine, int startSample, int numSamples) noexcept
    {
        if (! prepared)
            return;
        const int capacity = scratch.getNumSamples();
        int done = 0;
        while (done < numSamples)
        {
            const int len = juce::jmin (capacity, numSamples - done);
            for (int s = 0; s < numStrips; ++s)
                juce::FloatVectorOperations::clear (scratch.getWritePointer (s), len);
            engine.renderParts (scratch, len);
            for (int s = 0; s < numStrips; ++s)
            {
                const auto& d = outputs[nowSeparate[(size_t) s] ? (size_t) (1 + s) : (size_t) 0];
                strips[(size_t) s].process (scratch.getReadPointer (s), d.left != nullptr ? d.left + startSample + done : nullptr,
                                            d.right != nullptr ? d.right + startSample + done : nullptr, len);
            }
            done += len;
        }
    }
}
