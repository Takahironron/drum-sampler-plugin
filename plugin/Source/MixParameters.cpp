#include "MixParameters.h"

#include "AudioFileChecks.h"

#include <cmath>

namespace drum::mix
{
    namespace
    {
        using Settings = kit::StripSettings;

        struct ItemInfo
        {
            const char* suffix;          // ID の後ろ（"<種類>_" に続ける）
            const char* name;            // ホストに見せる名前の後ろ（"Kick " などに続ける）
            double Settings::* number;   // 数の項目なら、StripSettings の中の場所
            bool Settings::* flag;       // 入・切の項目なら、その場所（個別出力は StripSettings に無いので、両方 nullptr）
            float lo, hi, step;          // 範囲と刻み
            float centre;                // つまみの真ん中に来る値（lo と同じなら、端から端まで直線）
            const char* unit;
            int decimals;                // 刻みの小数の桁（刻み 1 → 0、0.1 → 1、0.01 → 2）。表示もこの桁で、値を読むときもこの桁に丸める
        };

        // 並びは Item と同じ。ID（suffix）、範囲、刻みは、後から変えない
        const ItemInfo items[numItems] = {
            { "gain", "Gain", &Settings::gainDb, nullptr, -60.0f, 12.0f, 0.1f, -60.0f, "dB", 1 },
            { "pan", "Pan", &Settings::pan, nullptr, -1.0f, 1.0f, 0.01f, -1.0f, "", 2 },
            { "mute", "Mute", nullptr, &Settings::mute, 0, 0, 0, 0, "", 0 },
            { "solo", "Solo", nullptr, &Settings::solo, 0, 0, 0, 0, "", 0 },
            { "out", "Separate Out", nullptr, nullptr, 0, 0, 0, 0, "", 0 },
            { "eq_on", "EQ On", nullptr, &Settings::eqOn, 0, 0, 0, 0, "", 0 },
            { "eq_lowcut", "Low Cut", &Settings::lowCutHz, nullptr, 20.0f, 500.0f, 1.0f, 100.0f, "Hz", 0 },
            { "eq_low_gain", "Low Gain", &Settings::lowGainDb, nullptr, -15.0f, 15.0f, 0.1f, -15.0f, "dB", 1 },
            { "eq_low_freq", "Low Freq", &Settings::lowFreq, nullptr, 30.0f, 600.0f, 1.0f, 130.0f, "Hz", 0 },
            { "eq_mid_gain", "Mid Gain", &Settings::midGainDb, nullptr, -15.0f, 15.0f, 0.1f, -15.0f, "dB", 1 },
            { "eq_mid_freq", "Mid Freq", &Settings::midFreq, nullptr, 100.0f, 8000.0f, 1.0f, 900.0f, "Hz", 0 },
            { "eq_mid_q", "Mid Q", &Settings::midQ, nullptr, 0.3f, 8.0f, 0.01f, 1.5f, "", 2 },
            { "eq_high_gain", "High Gain", &Settings::highGainDb, nullptr, -15.0f, 15.0f, 0.1f, -15.0f, "dB", 1 },
            { "eq_high_freq", "High Freq", &Settings::highFreq, nullptr, 1000.0f, 16000.0f, 1.0f, 4000.0f, "Hz", 0 },
            { "comp_on", "Comp On", nullptr, &Settings::compOn, 0, 0, 0, 0, "", 0 },
            { "comp_threshold", "Comp Threshold", &Settings::thresholdDb, nullptr, -60.0f, 0.0f, 0.1f, -60.0f, "dB", 1 },
            { "comp_ratio", "Comp Ratio", &Settings::ratio, nullptr, 1.0f, 20.0f, 0.1f, 4.0f, ": 1", 1 },
            { "comp_attack", "Comp Attack", &Settings::attackMs, nullptr, 0.1f, 100.0f, 0.1f, 10.0f, "ms", 1 },
            { "comp_release", "Comp Release", &Settings::releaseMs, nullptr, 10.0f, 1000.0f, 1.0f, 120.0f, "ms", 0 },
            { "comp_makeup", "Comp Makeup", &Settings::makeupDb, nullptr, 0.0f, 24.0f, 0.1f, 0.0f, "dB", 1 },
        };

        const char* const displayNames[kit::numStrips] = { "Kick", "Snare", "HiHat", "Tom", "Cymbal" };

        const ItemInfo& info (Item item) noexcept { return items[(size_t) item]; }

        juce::NormalisableRange<float> rangeFor (const ItemInfo& i)
        {
            juce::NormalisableRange<float> range (i.lo, i.hi, i.step);
            if (i.centre > i.lo)
                range.setSkewForCentre (i.centre);
            return range;
        }

        // パラメータの値（float）を、その項目の刻みの 10 進数に丸める（-1.4999962 → -1.5、3999.9998 → 4000）。
        // ホストが持つ値は float で、範囲の計算（つまみの真ん中を寄せる pow、刻みに寄せる割り算と掛け算）も通るので、少しずれている
        // （既定値は、刻みに寄せる所も通らない）。そのまま使うと、既定の設定でも音量がちょうど 1 倍にならず、mix.json の値とも合わない
        double tidy (float value, int decimals) noexcept
        {
            const double scale = decimals <= 0 ? 1.0 : (decimals == 1 ? 10.0 : 100.0);
            return std::round ((double) value * scale) / scale + 0.0; // + 0.0 は、-0.0 を 0.0 にする
        }
    }

    juce::String parameterId (int strip, Item item)
    {
        return juce::String (kit::stripName (strip)) + "_" + info (item).suffix;
    }

    void addParameters (juce::AudioProcessorValueTreeState::ParameterLayout& layout)
    {
        for (int strip = 0; strip < kit::numStrips; ++strip)
        {
            const auto defaults = Settings::defaultsFor (strip);
            auto group = std::make_unique<juce::AudioProcessorParameterGroup> (kit::stripName (strip), displayNames[strip], " | ");
            for (int k = 0; k < numItems; ++k)
            {
                const auto item = (Item) k;
                const auto& i = info (item);
                const juce::ParameterID id { parameterId (strip, item), 1 };
                const auto name = juce::String (displayNames[strip]) + " " + i.name;
                if (i.number == nullptr)
                {
                    // 個別出力の切り替えは配線の話なので、オートメーションの対象にしない（鳴っている途中で切り替えると、音量をいったん下げる）
                    const bool defaultOn = i.flag != nullptr && defaults.*(i.flag);
                    group->addChild (std::make_unique<juce::AudioParameterBool> (
                        id, name, defaultOn, juce::AudioParameterBoolAttributes().withAutomatable (item != Item::separateOut)));
                    continue;
                }
                const int decimals = i.decimals;
                auto attributes = juce::AudioParameterFloatAttributes().withLabel (i.unit);
                if (item == Item::lowCut)
                {
                    // いちばん下（20 Hz）は「通さない」
                    attributes = attributes
                                     .withStringFromValueFunction ([] (float v, int) { return v <= (float) kit::lowCutOffHz ? juce::String ("Off") : juce::String (juce::roundToInt (v)); })
                                     .withValueFromStringFunction ([] (const juce::String& text) { return text.trim().startsWithIgnoreCase ("off") ? (float) kit::lowCutOffHz : text.getFloatValue(); });
                }
                else
                {
                    attributes = attributes.withStringFromValueFunction ([decimals] (float v, int) { return juce::String (v, decimals); });
                }
                group->addChild (std::make_unique<juce::AudioParameterFloat> (id, name, rangeFor (i), (float) (defaults.*(i.number)), attributes));
            }
            layout.add (std::move (group));
        }
    }

    StripParameters attach (juce::AudioProcessorValueTreeState& state, int strip)
    {
        StripParameters p;
        for (int k = 0; k < numItems; ++k)
        {
            p.values[(size_t) k] = state.getRawParameterValue (parameterId (strip, (Item) k));
            jassert (p.values[(size_t) k] != nullptr);
        }
        return p;
    }

    kit::StripSettings StripParameters::read() const noexcept
    {
        Settings s;
        for (int k = 0; k < numItems; ++k)
        {
            const auto& i = items[(size_t) k];
            const float v = values[(size_t) k]->load (std::memory_order_relaxed);
            // 数でない値（NaN）は、使わない（その項目は、StripSettings の初めの値のまま）。JUCE は、範囲の外の値を端に寄せるが、NaN は
            // そのまま通す（壊れた状態の value="nan" や、ホストのオートメーションから入りうる）。通すと、EQ とコンプの係数が NaN に
            // なって、出力の全部が NaN になる
            if (drum::isNonFinite (v))
                continue;
            if (i.number != nullptr)
                s.*(i.number) = tidy (v, i.decimals);
            else if (i.flag != nullptr)
                s.*(i.flag) = v >= 0.5f;
        }
        return s;
    }

    kit::MixSettings readMix (juce::AudioProcessorValueTreeState& state)
    {
        kit::MixSettings mix;
        for (int strip = 0; strip < kit::numStrips; ++strip)
            mix[(size_t) strip] = attach (state, strip).read();
        return mix;
    }

    void applyMix (juce::AudioProcessorValueTreeState& state, const kit::MixSettings& mix)
    {
        for (int strip = 0; strip < kit::numStrips; ++strip)
        {
            const auto& s = mix[(size_t) strip];
            for (int k = 0; k < numItems; ++k)
            {
                const auto& i = items[(size_t) k];
                if (i.number == nullptr && i.flag == nullptr)
                    continue; // 個別出力
                auto* parameter = state.getParameter (parameterId (strip, (Item) k));
                if (parameter == nullptr)
                    continue;
                const float value = i.number != nullptr ? (float) (s.*(i.number)) : (s.*(i.flag) ? 1.0f : 0.0f);
                const float normalised = parameter->convertTo0to1 (value); // 範囲の外は端に寄る
                if (! juce::approximatelyEqual (parameter->getValue(), normalised))
                    parameter->setValueNotifyingHost (normalised);
            }
        }
    }
}
