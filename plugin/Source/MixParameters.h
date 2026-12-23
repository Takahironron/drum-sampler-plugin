#pragma once

#include <juce_audio_utils/juce_audio_utils.h>

#include "MixFile.h"
#include "Mixer.h"

#include <array>
#include <atomic>

// ミキサーのパラメータ（ホストから見えて、オートメーションできる値）。種類（kick、snare、hihat、tom、cymbal）ごとに 20 個。
//
// ID は「<種類>_<項目>」（例: kick_gain、snare_eq_mid_freq）。値はプロジェクトに保存され、ホストのオートメーションも ID と範囲で
// 記録されるので、ID・範囲・刻みは後から変えない（変えると、保存済みのプロジェクトと合わなくなる）。項目を足すのはよい。
// ホストに見せる名前は英語（"Kick Gain" など）。画面の表示は日本語（PluginEditor）。
namespace drum::mix
{
    /** 1 つのチャンネルの項目。並びは、ホストに見せる順。 */
    enum class Item
    {
        gain, pan, mute, solo, separateOut,
        eqOn, lowCut, lowGain, lowFreq, midGain, midFreq, midQ, highGain, highFreq,
        compOn, threshold, ratio, attack, release, makeup,
        count
    };
    constexpr int numItems = (int) Item::count;

    /** パラメータの ID（例: "kick_gain"）。 */
    juce::String parameterId (int strip, Item item);

    /** 5 つの種類の全部のパラメータを、種類ごとのグループにして足す。 */
    void addParameters (juce::AudioProcessorValueTreeState::ParameterLayout& layout);

    /** 音を鳴らすスレッドが値を読むための置き場（パラメータの値への参照。準備のときに 1 度だけ作る）。 */
    struct StripParameters
    {
        std::array<std::atomic<float>*, (size_t) numItems> values {};

        float get (Item item) const noexcept { return values[(size_t) item]->load (std::memory_order_relaxed); }
        bool isOn (Item item) const noexcept { return get (item) >= 0.5f; }
        /** いまの値 → チャンネルの設定（メモリ確保なし）。数は、その項目の刻みの 10 進数に丸める（0 dB はちょうど 0、-1.5 はちょうど -1.5、
            4000 Hz はちょうど 4000。ホストが持つ float の値は、少しずれている）。 */
        kit::StripSettings read() const noexcept;
    };
    StripParameters attach (juce::AudioProcessorValueTreeState& state, int strip);

    /** いまのパラメータの値 → ミックスの設定（`mix.json` に書く形）。メッセージスレッドから。 */
    kit::MixSettings readMix (juce::AudioProcessorValueTreeState& state);
    /** ミックスの設定をパラメータに書く（範囲の外の値は端に寄せる。ホストに知らせる）。メッセージスレッドから。
        個別出力の切り替え（separateOut）は、キットではなくプロジェクトの配線の話なので、変えない。 */
    void applyMix (juce::AudioProcessorValueTreeState& state, const kit::MixSettings& mix);
}
