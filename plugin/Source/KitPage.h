#pragma once

#include "PluginProcessor.h"
#include "UiCommon.h"

#include <array>
#include <memory>
#include <vector>

namespace drum
{
    /** ② キットの画面（計画書 5 章）: キットの絵（種類ごとのパッド）。パッドを押すと、その音が鳴って、右の詳細欄が、その種類の
        中身に切り替わる。

        左: 5 つのパッド（キック、スネア、ハイハット、タム、シンバル。名前、MIDI のノート、音の数、いまの打点での打の数、いちばん
            大きい音の形）。押した高さで強さが変わる（上ほど強い）。その下に、キットの名前と場所、いま鳴らした音の形（大きく）。
        右（詳細欄。1 か所だけ）: 選んだ種類の音の一覧（強さ別の層）。音の形、ピーク、長さ、その音が鳴る強さの範囲。行を押すと、
            その音が鳴る。

        ここでは、キットの中身は変えない（見るのと、聞くのだけ。音の差し替えや、候補 (b)(c) との切り替えは Phase 2）。 */
    class KitPage final : public juce::Component,
                          private juce::ListBoxModel
    {
    public:
        explicit KitPage (DrumSamplerAudioProcessor&);
        ~KitPage() override;

        void paint (juce::Graphics&) override;
        void resized() override;

        /** キットと打点に合わせて、表示を直す（画面のタイマーから。変わっていなければ、ほとんど何もしない）。 */
        void refresh();

        /** 詳細欄に出す種類（0 = キック … 4 = シンバル）。 */
        void selectPart (int strip);
        int selectedPart() const noexcept { return selected; }

        // ---- 確認用のプログラムからも使う ----

        /** その種類のパッドの場所（この画面の座標）。 */
        juce::Rectangle<int> padBounds (int strip) const;
        /** パッドを押した高さ（0 = 上の端 … 1 = 下の端）→ 試し打ちの強さ（上ほど強い。127〜30）。 */
        static int velocityForPadHeight (float proportionFromTop) noexcept;
        /** 詳細欄の一覧の行の数（選んだ種類の音の数）。 */
        int numSampleRows() const noexcept { return (int) rows.size(); }
        /** 一覧の行を押したのと同じ: その音が鳴る強さで、試し打ちする。鳴らした強さを返す（どの強さでも鳴らない音なら 0）。 */
        int auditionSample (int row);
        /** 大きく見せている音（一覧の行の番号。無ければ −1）。パッドか行を押すと、鳴った音に替わる。 */
        int shownSample() const noexcept { return shownRow; }

    private:
        class Pad;

        struct SampleRow
        {
            juce::String line1, line2, file;
            ui::Thumbnail thumbnail;
            int velocityLo = 0, velocityHi = 0; // この音が鳴る強さの範囲（0 なら、どの強さでも鳴らない）
            int auditionVelocity = 0;           // 試し打ちの強さ（範囲の中で、音のピークにいちばん近い強さ）
        };

        int getNumRows() override { return (int) rows.size(); }
        void paintListBoxItem (int row, juce::Graphics&, int width, int height, bool rowIsSelected) override;
        void listBoxItemClicked (int row, const juce::MouseEvent&) override;
        juce::String getTooltipForRow (int row) override;

        const kit::Part* partForStrip (int strip) const;
        void rebuild();
        void updateDetail();
        void padPressed (int strip, int velocity);
        void showSample (int row);

        DrumSamplerAudioProcessor& processor;
        std::array<std::unique_ptr<Pad>, kit::numStrips> pads;
        juce::Label padHint, kitInfo;
        juce::Rectangle<int> detailArea, sampleArea;
        ui::Thumbnail shownThumbnail; // 大きく見せている音の形
        juce::String shownTitle;
        double shownSeconds = 0.0;
        int shownRow = -1;
        juce::Label detailTitle, detailInfo, listTitle;
        juce::ListBox sampleList;
        std::vector<SampleRow> rows;
        std::shared_ptr<const kit::KitModel> shownKit; // 一覧と絵の元（表示している間、生かしておく）
        int selected = 0;
        int seenRevision = -1;

        JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (KitPage)
    };
}
