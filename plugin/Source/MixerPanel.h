#pragma once

#include "PluginProcessor.h"

#include <array>
#include <functional>
#include <memory>

namespace drum
{
    /** ミキサーの画面（Phase 1 段階 3 の最小版。作り込みは段階 4）。

        左に、種類（キック、スネア、ハイハット、タム、シンバル）ごとの列: 音量、定位、ミュート（M）、ソロ（S）、EQ とコンプの入切、
        個別出力。右に、選んだ種類の詳細欄（EQ とコンプのつまみ）。詳細欄は右の 1 か所だけで、浮き窓は作らない（計画書 5 章）。
        詳細欄のつまみは、基本の表示では 6 個（低域・中域・高域、しきい値・比・メイクアップ）、「詳しく」で全部（13 個）。

        どの操作も、プラグインのパラメータを動かす（ホストのオートメーションと、プロジェクトの保存の対象。MixParameters）。
        「キットに保存」「キットから読む」は、キットのフォルダの mix.json（MixFile）。 */
    class MixerPanel final : public juce::Component
    {
    public:
        explicit MixerPanel (DrumSamplerAudioProcessor&);
        ~MixerPanel() override;

        void paint (juce::Graphics&) override;
        void resized() override;

        /** キット、ホストの出力の有効・無効、mix.json の有無に合わせて、表示を直す（画面のタイマーから呼ぶ。変わっていなければ何もしない）。 */
        void refresh();

        /** 詳細欄に出す種類（0 = キック … 4 = シンバル）。 */
        void selectStrip (int strip);
        int selectedStrip() const noexcept { return selected; }

        /** 詳細欄に、全部のつまみを出すか（「詳しく」）。 */
        void setShowAll (bool showAll);
        bool showsAll() const noexcept;

        /** 「キットに保存」「キットから読む」の結果の知らせ（画面の知らせの欄に出してもらう）。 */
        std::function<void (const juce::String&)> onMessage;

    private:
        class Strip;
        class Detail;

        void saveMix();
        void loadMix();

        DrumSamplerAudioProcessor& processor;
        juce::Label title;
        juce::TextButton saveButton, loadButton;
        std::array<std::unique_ptr<Strip>, kit::numStrips> strips;
        std::unique_ptr<Detail> detail;
        int selected = -1;
        int seenRevision = -1;
        std::array<int, kit::numStrips> seenHint {}; // 0 = まだ見ていない、1 = 出していない、2 = 出している

        JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (MixerPanel)
    };
}
