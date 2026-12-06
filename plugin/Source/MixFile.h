#pragma once

#include "Mixer.h"

#include <array>

// ミックスの設定（種類ごとの音量・定位・EQ・コンプ）を、JSON のファイルに書く・読む。
// キットのフォルダに `mix.json` として置く（`kit.json` は音のデータで、解析が書いたまま変えない）。
// 形と項目の名前は、Python の `analysis/drumeval/mixer.py`（`save_mix`、`load_mix`）と同じ:
//   { "kick": { "gain_db": -3.0, "pan": 0.0, "eq_on": true, … }, "snare": { … }, … }
// 無い種類と無い項目は、その種類の既定値（StripSettings::defaultsFor）。知らない項目は読み飛ばす。
// メッセージスレッドか、確認用のプログラムから使う（音を鳴らすスレッドでは使わない）。
namespace kit
{
    using MixSettings = std::array<StripSettings, numStrips>;

    /** 5 つの種類の既定値。 */
    MixSettings defaultMix() noexcept;

    juce::var mixToVar (const MixSettings& mix);
    /** 読めない形なら false と理由（mix は変えない）。 */
    bool mixFromVar (const juce::var& v, MixSettings& mix, juce::String& error);

    bool saveMixFile (const juce::File& file, const MixSettings& mix, juce::String& error);
    bool loadMixFile (const juce::File& file, MixSettings& mix, juce::String& error);
}
