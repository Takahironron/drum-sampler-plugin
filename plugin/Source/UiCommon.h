// 画面の部品で共通に使う、名前と色。
#pragma once

#include <juce_gui_basics/juce_gui_basics.h>

#include "KitModel.h"
#include "Text.h"

#include <vector>

namespace drum::ui
{
    /** 種類（0 = キック … 4 = シンバル。kit::numStrips と同じ並び）の、画面の名前。 */
    inline juce::String stripLabel (int strip)
    {
        static const char* const labels[kit::numStrips] = { "キック", "スネア", "ハイハット", "タム", "シンバル" };
        return juce::isPositiveAndBelow (strip, kit::numStrips) ? utf8 (labels[strip]) : juce::String();
    }

    /** 種類ごとの色（打点のレーン、キットのパッド）。 */
    inline juce::Colour stripColour (int strip)
    {
        static const juce::uint32 colours[kit::numStrips] = { 0xffe07a5f, 0xffe9c46a, 0xff6fbf9c, 0xff6aa5d8, 0xffb79be0 };
        return juce::Colour (juce::isPositiveAndBelow (strip, kit::numStrips) ? colours[strip] : 0xff808080);
    }

    constexpr juce::uint32 onArgb = 0xff2e6f8e;       // 入のボタン（タブ、「再現」）
    constexpr juce::uint32 stemArgb = 0xffa8742a;     // 「元のステム」を選んでいるとき
    constexpr juce::uint32 selectedArgb = 0xff4a5f6b; // 選んでいるもの

    /** 秒 → "1:23.4"。 */
    inline juce::String timeText (double seconds)
    {
        seconds = juce::jmax (0.0, seconds);
        const int tenths = juce::roundToInt (seconds * 10.0);
        return juce::String (tenths / 600) + ":" + juce::String ((tenths / 10) % 60).paddedLeft ('0', 2) + "." + juce::String (tenths % 10);
    }

    /** 音の形の小さい絵: 横の 1 点ごとの最小と最大（いちばん大きい所が ±1 になるように、そろえてある）。 */
    struct Thumbnail
    {
        std::vector<float> lo, hi;
        bool isEmpty() const noexcept { return lo.empty(); }
    };

    inline Thumbnail makeThumbnail (const float* samples, int numSamples, int columns)
    {
        Thumbnail t;
        if (samples == nullptr || numSamples <= 0 || columns <= 0)
            return t;
        t.lo.assign ((size_t) columns, 0.0f);
        t.hi.assign ((size_t) columns, 0.0f);
        float loudest = 1.0e-9f;
        for (int c = 0; c < columns; ++c)
        {
            const int from = (int) ((juce::int64) c * numSamples / columns);
            const int to = juce::jmin (numSamples, juce::jmax (from + 1, (int) ((juce::int64) (c + 1) * numSamples / columns)));
            float lo = samples[from], hi = samples[from];
            for (int i = from + 1; i < to; ++i)
            {
                lo = juce::jmin (lo, samples[i]);
                hi = juce::jmax (hi, samples[i]);
            }
            t.lo[(size_t) c] = lo;
            t.hi[(size_t) c] = hi;
            loudest = juce::jmax (loudest, hi, -lo);
        }
        for (size_t c = 0; c < t.lo.size(); ++c)
        {
            t.lo[c] /= loudest;
            t.hi[c] /= loudest;
        }
        return t;
    }

    /** 小さい絵を、いまの色で描く。 */
    inline void paintThumbnail (juce::Graphics& g, juce::Rectangle<float> area, const Thumbnail& t)
    {
        if (t.isEmpty() || area.isEmpty())
            return;
        const float centre = area.getCentreY(), half = 0.5f * area.getHeight();
        const float step = area.getWidth() / (float) t.lo.size();
        for (size_t c = 0; c < t.lo.size(); ++c)
        {
            const float top = centre - t.hi[c] * half, bottom = centre - t.lo[c] * half;
            g.fillRect (area.getX() + step * (float) c, top, juce::jmax (1.0f, step), juce::jmax (1.0f, bottom - top));
        }
    }

    /** 右の詳細欄などの、薄い枠。 */
    inline void paintPanel (juce::Graphics& g, juce::Rectangle<int> bounds)
    {
        const auto area = bounds.toFloat().reduced (0.5f);
        g.setColour (juce::Colours::white.withAlpha (0.04f));
        g.fillRoundedRectangle (area, 5.0f);
        g.setColour (juce::Colours::white.withAlpha (0.2f));
        g.drawRoundedRectangle (area, 5.0f, 1.0f);
    }
}
