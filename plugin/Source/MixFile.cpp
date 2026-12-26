#include "MixFile.h"

#include "JsonFile.h"
#include "Text.h"

#include <cmath>

namespace kit
{
    namespace
    {
        // 項目の名前（Python の mixer.StripSettings と同じ）と、StripSettings の中の場所
        struct NumberField
        {
            const char* key;
            double StripSettings::* member;
        };
        struct FlagField
        {
            const char* key;
            bool StripSettings::* member;
        };

        constexpr NumberField numberFields[] = {
            { "gain_db", &StripSettings::gainDb },
            { "pan", &StripSettings::pan },
            { "low_cut_hz", &StripSettings::lowCutHz },
            { "low_gain_db", &StripSettings::lowGainDb },
            { "low_freq", &StripSettings::lowFreq },
            { "mid_gain_db", &StripSettings::midGainDb },
            { "mid_freq", &StripSettings::midFreq },
            { "mid_q", &StripSettings::midQ },
            { "high_gain_db", &StripSettings::highGainDb },
            { "high_freq", &StripSettings::highFreq },
            { "threshold_db", &StripSettings::thresholdDb },
            { "ratio", &StripSettings::ratio },
            { "attack_ms", &StripSettings::attackMs },
            { "release_ms", &StripSettings::releaseMs },
            { "makeup_db", &StripSettings::makeupDb },
        };
        constexpr FlagField flagFields[] = {
            { "mute", &StripSettings::mute },
            { "solo", &StripSettings::solo },
            { "eq_on", &StripSettings::eqOn },
            { "comp_on", &StripSettings::compOn },
        };

        bool isNumber (const juce::var& v) noexcept
        {
            return v.isDouble() || v.isInt() || v.isInt64();
        }
    }

    MixSettings defaultMix() noexcept
    {
        MixSettings mix;
        for (int i = 0; i < numStrips; ++i)
            mix[(size_t) i] = StripSettings::defaultsFor (i);
        return mix;
    }

    juce::var mixToVar (const MixSettings& mix)
    {
        auto* root = new juce::DynamicObject();
        for (int i = 0; i < numStrips; ++i)
        {
            const auto& s = mix[(size_t) i];
            auto* obj = new juce::DynamicObject();
            for (const auto& f : numberFields)
                obj->setProperty (f.key, s.*(f.member));
            for (const auto& f : flagFields)
                obj->setProperty (f.key, s.*(f.member));
            root->setProperty (stripName (i), juce::var (obj));
        }
        return juce::var (root);
    }

    bool mixFromVar (const juce::var& v, MixSettings& mix, juce::String& error)
    {
        if (! v.isObject() || v.getDynamicObject() == nullptr)
        {
            error = drum::utf8 ("ミックスの設定が、種類ごとの表になっていない");
            return false;
        }
        auto result = defaultMix();
        for (int i = 0; i < numStrips; ++i)
        {
            const auto strip = v.getProperty (stripName (i), juce::var());
            if (strip.isVoid())
                continue; // 書いていない種類は既定値
            if (! strip.isObject() || strip.getDynamicObject() == nullptr)
            {
                error = drum::utf8 ("ミックスの設定の ") + stripName (i) + drum::utf8 (" が、項目の表になっていない");
                return false;
            }
            auto& s = result[(size_t) i];
            for (const auto& f : numberFields)
            {
                const auto value = strip.getProperty (f.key, juce::var());
                if (value.isVoid())
                    continue;
                if (! isNumber (value) || ! std::isfinite ((double) value))
                {
                    error = drum::utf8 ("ミックスの設定の ") + stripName (i) + "." + f.key + drum::utf8 (" が数でない");
                    return false;
                }
                s.*(f.member) = (double) value;
            }
            for (const auto& f : flagFields)
            {
                const auto value = strip.getProperty (f.key, juce::var());
                if (value.isVoid())
                    continue;
                if (! value.isBool())
                {
                    error = drum::utf8 ("ミックスの設定の ") + stripName (i) + "." + f.key + drum::utf8 (" が true か false でない");
                    return false;
                }
                s.*(f.member) = (bool) value;
            }
        }
        mix = result;
        return true;
    }

    bool saveMixFile (const juce::File& file, const MixSettings& mix, juce::String& error)
    {
        // 途中まで書いたファイルを残さない（一時ファイルに書いてから置き換える）。
        // 置き換える前に、一時ファイルを読み戻して、書いた文と比べる: JUCE の replaceWithText は、書き込みの失敗（ディスクがいっぱい、
        // など）を返さない（小さい文は、ファイルを閉じる時に、初めてディスクに出て、JUCE は、その結果を見ない）。比べないと、
        // 空のファイルで、前の mix.json を置き換えて、「書けた」と返す
        juce::TemporaryFile temp (file);
        // 行の終わりは "\n" にそろえる（JUCE の JSON は "\r\n" で作る。前からの書き方 ＝ replaceWithText に "\n" を渡す、と同じバイト列）
        const auto text = (juce::JSON::toString (mixToVar (mix)) + "\n").removeCharacters ("\r");
        const bool written = temp.getFile().replaceWithText (text, false, false, "\n") && temp.getFile().loadFileAsString() == text;
        if (! written || ! temp.overwriteTargetFileWithTemporary())
        {
            error = drum::utf8 ("ミックスの設定を書けない: ") + file.getFullPathName();
            return false;
        }
        return true;
    }

    bool loadMixFile (const juce::File& file, MixSettings& mix, juce::String& error)
    {
        if (! file.existsAsFile())
        {
            error = drum::utf8 ("ミックスの設定のファイルが無い: ") + file.getFullPathName();
            return false;
        }
        juce::var parsed;
        const auto result = drum::readJsonFile (file, parsed);
        if (result.failed())
        {
            error = drum::utf8 ("ミックスの設定を読めない: ") + file.getFullPathName() + drum::utf8 ("（") + result.getErrorMessage() + drum::utf8 ("）");
            return false;
        }
        return mixFromVar (parsed, mix, error);
    }
}
