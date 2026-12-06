#include "MixerPanel.h"

#include "MixParameters.h"
#include "Text.h"

#include <cmath>
#include <vector>

namespace drum
{
    namespace
    {
        using mix::Item;
        using SliderAttachment = juce::AudioProcessorValueTreeState::SliderAttachment;
        using ButtonAttachment = juce::AudioProcessorValueTreeState::ButtonAttachment;

        // 画面の名前（日本語）と、ホストから見える出力の名前（PluginProcessor の出力の並びと同じ）
        const char* const stripLabels[kit::numStrips] = { "キック", "スネア", "ハイハット", "タム", "シンバル" };
        const char* const busNames[kit::numStrips] = { "Kick", "Snare", "HiHat", "Tom", "Cymbal" };

        // 入のときのボタンの色
        constexpr juce::uint32 selectedArgb = 0xff4a5f6b; // 選んでいる種類
        constexpr juce::uint32 onArgb = 0xff2e6f8e;       // EQ、コンプ、「詳しく」
        constexpr juce::uint32 muteArgb = 0xffb5483f;
        constexpr juce::uint32 soloArgb = 0xffb8941f;
        constexpr juce::uint32 outArgb = 0xff3d8b5a;

        void makeToggle (juce::TextButton& button, const juce::String& text, juce::uint32 onColour, const juce::String& tooltip)
        {
            button.setButtonText (text);
            button.setClickingTogglesState (true);
            button.setColour (juce::TextButton::buttonOnColourId, juce::Colour (onColour));
            button.setTooltip (tooltip);
        }

        /** スライダーの数字の後ろに単位を付ける（「Off」のような語には付けない）。Attachment を作った後で呼ぶ
            （Attachment が、パラメータの文字列を出す関数をスライダーに入れる。その関数を包む）。 */
        void addUnit (juce::Slider& slider, const juce::String& unit)
        {
            if (unit.isNotEmpty())
            {
                const auto base = slider.textFromValueFunction;
                slider.textFromValueFunction = [base, unit] (double value)
                {
                    const auto text = base != nullptr ? base (value) : juce::String (value);
                    return text.containsAnyOf ("0123456789") ? text + " " + unit : text;
                };
            }
            slider.updateText();
        }

        juce::String unitOf (juce::AudioProcessorValueTreeState& state, const juce::String& id)
        {
            const auto* parameter = state.getParameter (id);
            return parameter != nullptr ? parameter->getLabel() : juce::String();
        }

        /** 詳細欄のつまみの絵。JUCE の既定（LookAndFeel_V4）は、周りに 10 px の余白を取るので、小さい枠ではつまみが点になる。
            同じ形（溝の弧、値までの弧、丸い指標）を、余白 3 px で描く。 */
        class KnobLook final : public juce::LookAndFeel_V4
        {
        public:
            void drawRotarySlider (juce::Graphics& g, int x, int y, int width, int height, float position,
                                   float startAngle, float endAngle, juce::Slider& slider) override
            {
                const auto bounds = juce::Rectangle<int> (x, y, width, height).toFloat().reduced (3.0f);
                const float radius = juce::jmin (bounds.getWidth(), bounds.getHeight()) * 0.5f;
                if (radius < 4.0f)
                    return;
                const float lineWidth = juce::jmin (6.0f, radius * 0.35f);
                const float arcRadius = radius - lineWidth * 0.5f;
                const float angle = startAngle + position * (endAngle - startAngle);
                const auto centre = bounds.getCentre();
                const juce::PathStrokeType stroke (lineWidth, juce::PathStrokeType::curved, juce::PathStrokeType::rounded);

                juce::Path groove;
                groove.addCentredArc (centre.x, centre.y, arcRadius, arcRadius, 0.0f, startAngle, endAngle, true);
                g.setColour (slider.findColour (juce::Slider::rotarySliderOutlineColourId));
                g.strokePath (groove, stroke);

                if (slider.isEnabled())
                {
                    juce::Path value;
                    value.addCentredArc (centre.x, centre.y, arcRadius, arcRadius, 0.0f, startAngle, angle, true);
                    g.setColour (slider.findColour (juce::Slider::rotarySliderFillColourId));
                    g.strokePath (value, stroke);
                }

                const float thumb = lineWidth * 2.0f;
                const juce::Point<float> at (centre.x + arcRadius * std::cos (angle - juce::MathConstants<float>::halfPi),
                                             centre.y + arcRadius * std::sin (angle - juce::MathConstants<float>::halfPi));
                g.setColour (slider.findColour (juce::Slider::thumbColourId));
                g.fillEllipse (juce::Rectangle<float> (thumb, thumb).withCentre (at));
            }
        };
    }

    // ---- 1 つの種類の列 ----

    class MixerPanel::Strip final : public juce::Component
    {
    public:
        Strip (DrumSamplerAudioProcessor& p, int index, std::function<void()> select)
        {
            auto& state = p.getState();
            const auto id = [index] (Item item) { return mix::parameterId (index, item); };

            name.setButtonText (utf8 (stripLabels[index]));
            name.setTooltip (utf8 ("この種類の EQ とコンプのつまみを、右の欄に出す"));
            name.setColour (juce::TextButton::buttonOnColourId, juce::Colour (selectedArgb));
            name.onClick = std::move (select);
            addAndMakeVisible (name);

            note.setFont (juce::FontOptions (11.0f));
            note.setJustificationType (juce::Justification::centred);
            note.setColour (juce::Label::textColourId, juce::Colours::lightgrey);
            addAndMakeVisible (note);

            gain.setSliderStyle (juce::Slider::LinearVertical);
            gain.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 70, 18);
            gain.setTooltip (utf8 ("音量。ダブルクリックで 0 dB に戻る"));
            addAndMakeVisible (gain);
            gainAttachment = std::make_unique<SliderAttachment> (state, id (Item::gain), gain);
            addUnit (gain, unitOf (state, id (Item::gain)));

            pan.setSliderStyle (juce::Slider::LinearHorizontal);
            pan.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 70, 16);
            pan.setTooltip (utf8 ("定位（左右の位置）。ダブルクリックで中央に戻る。個別の出力がモノラルのときは、左右の平均が出る"));
            addAndMakeVisible (pan);
            panAttachment = std::make_unique<SliderAttachment> (state, id (Item::pan), pan);
            // 表示は「左 30」「中央」「右 30」（パラメータの値は −1〜+1）
            pan.textFromValueFunction = [] (double value)
            {
                const int percent = juce::roundToInt (value * 100.0);
                if (percent == 0)
                    return utf8 ("中央");
                return (percent < 0 ? utf8 ("左 ") : utf8 ("右 ")) + juce::String (std::abs (percent));
            };
            pan.valueFromTextFunction = [] (const juce::String& text)
            {
                const auto t = text.trim();
                if (t.startsWith (utf8 ("中")) || t.startsWithIgnoreCase ("c"))
                    return 0.0;
                const double amount = std::abs (t.retainCharacters ("0123456789.").getDoubleValue()) / 100.0;
                const bool left = t.startsWith (utf8 ("左")) || t.startsWithIgnoreCase ("l") || t.startsWithChar ('-');
                return juce::jlimit (-1.0, 1.0, left ? -amount : amount);
            };
            pan.updateText();

            makeToggle (mute, "M", muteArgb, utf8 ("ミュート（この種類を鳴らさない）"));
            makeToggle (solo, "S", soloArgb, utf8 ("ソロ（ソロにした種類だけを鳴らす）"));
            makeToggle (eq, "EQ", onArgb, utf8 ("EQ の入・切（つまみは右の欄）"));
            makeToggle (comp, utf8 ("コンプ"), onArgb, utf8 ("コンプの入・切（つまみは右の欄）"));
            makeToggle (out, utf8 ("個別出力"), outArgb,
                        utf8 ("この種類を、メインではなく、個別の出力「") + busNames[index]
                            + utf8 ("」に出す。ホスト（DAW）の側で、その出力を有効にしておく（無効の間は、メインに出る）"));
            for (auto* button : { &mute, &solo, &eq, &comp, &out })
                addAndMakeVisible (*button);
            muteAttachment = std::make_unique<ButtonAttachment> (state, id (Item::mute), mute);
            soloAttachment = std::make_unique<ButtonAttachment> (state, id (Item::solo), solo);
            eqAttachment = std::make_unique<ButtonAttachment> (state, id (Item::eqOn), eq);
            compAttachment = std::make_unique<ButtonAttachment> (state, id (Item::compOn), comp);
            outAttachment = std::make_unique<ButtonAttachment> (state, id (Item::separateOut), out);

            hint.setFont (juce::FontOptions (11.0f));
            hint.setJustificationType (juce::Justification::centred);
            hint.setColour (juce::Label::textColourId, juce::Colour (0xffe0b050));
            hint.setText (utf8 ("メインに出ている"), juce::dontSendNotification);
            hint.setTooltip (utf8 ("ホスト（DAW）が、このプラグインの出力「") + busNames[index]
                             + utf8 ("」を有効にしていない。有効にすると、そこに出る"));
            hint.setMinimumHorizontalScale (0.7f);
            addChildComponent (hint);
        }

        void setSelected (bool isSelected)
        {
            if (selectedNow == isSelected)
                return;
            selectedNow = isSelected;
            name.setToggleState (isSelected, juce::dontSendNotification);
            repaint();
        }

        /** いまのキットで、この種類に割り当たっている MIDI ノート（無ければ空）。 */
        void setNotes (const juce::String& notes)
        {
            note.setText (notes.isNotEmpty() ? "MIDI " + notes : utf8 ("（音が無い）"), juce::dontSendNotification);
            note.setTooltip (notes.isNotEmpty() ? juce::String() : utf8 ("いまのキットには、この種類の音が無い"));
            setAlpha (notes.isNotEmpty() ? 1.0f : 0.55f); // 音が無い種類は薄く出す（操作はできる。設定は残る）
        }

        void setHint (bool show) { hint.setVisible (show); }

        void paint (juce::Graphics& g) override
        {
            const auto area = getLocalBounds().toFloat().reduced (0.5f);
            g.setColour (juce::Colours::white.withAlpha (selectedNow ? 0.10f : 0.04f));
            g.fillRoundedRectangle (area, 5.0f);
            if (selectedNow)
            {
                g.setColour (juce::Colours::white.withAlpha (0.35f));
                g.drawRoundedRectangle (area, 5.0f, 1.0f);
            }
        }

        void resized() override
        {
            auto area = getLocalBounds().reduced (5);
            name.setBounds (area.removeFromTop (22));
            note.setBounds (area.removeFromTop (15));
            hint.setBounds (area.removeFromBottom (14));
            out.setBounds (area.removeFromBottom (22));
            area.removeFromBottom (4);
            auto fx = area.removeFromBottom (22);
            eq.setBounds (fx.removeFromLeft (fx.getWidth() * 2 / 5).withTrimmedRight (2));
            comp.setBounds (fx.withTrimmedLeft (2));
            area.removeFromBottom (4);
            auto toggles = area.removeFromBottom (22);
            mute.setBounds (toggles.removeFromLeft (toggles.getWidth() / 2).withTrimmedRight (2));
            solo.setBounds (toggles.withTrimmedLeft (2));
            area.removeFromBottom (4);
            pan.setBounds (area.removeFromBottom (36));
            area.removeFromBottom (2);
            gain.setBounds (area);
        }

    private:
        juce::TextButton name, mute, solo, eq, comp, out;
        juce::Label note, hint;
        juce::Slider gain, pan;
        std::unique_ptr<SliderAttachment> gainAttachment, panAttachment;
        std::unique_ptr<ButtonAttachment> muteAttachment, soloAttachment, eqAttachment, compAttachment, outAttachment;
        bool selectedNow = false;

        JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (Strip)
    };

    // ---- 右の詳細欄（選んだ種類の EQ とコンプ） ----

    class MixerPanel::Detail final : public juce::Component
    {
    public:
        explicit Detail (DrumSamplerAudioProcessor& p) : processor (p)
        {
            title.setFont (juce::FontOptions (14.0f));
            addAndMakeVisible (title);

            makeToggle (more, utf8 ("詳しく"), onArgb, utf8 ("全部のつまみを出す（ローカット、周波数、中域の幅、アタック、リリース）"));
            more.onClick = [this] { layoutKnobs(); };
            addAndMakeVisible (more);

            makeToggle (eqOn, utf8 ("EQ"), onArgb, utf8 ("EQ の入・切"));
            makeToggle (compOn, utf8 ("コンプ"), onArgb, utf8 ("コンプの入・切"));
            addAndMakeVisible (eqOn);
            addAndMakeVisible (compOn);

            // 並びは、EQ（低い方から）→ コンプ。basic が、基本の表示に出す 6 個
            const struct { Item item; const char* label; bool basic; bool isComp; const char* tooltip; } defs[] = {
                { Item::lowCut, "ローカット", false, false, "この周波数より下を切る（12 dB/oct）。いちばん下では切らない（Off）" },
                { Item::lowGain, "低域", true, false, "低域（シェルフ）を上げ下げする" },
                { Item::lowFreq, "低域の周波数", false, false, "低域（シェルフ）の境目の周波数" },
                { Item::midGain, "中域", true, false, "中域（山）を上げ下げする" },
                { Item::midFreq, "中域の周波数", false, false, "中域の山の中心の周波数" },
                { Item::midQ, "中域の幅（Q）", false, false, "中域の山の鋭さ（大きいほど狭い）" },
                { Item::highGain, "高域", true, false, "高域（シェルフ）を上げ下げする" },
                { Item::highFreq, "高域の周波数", false, false, "高域（シェルフ）の境目の周波数" },
                { Item::threshold, "しきい値", true, true, "これより大きい音を下げる" },
                { Item::ratio, "比", true, true, "下げる割合（4 : 1 なら、しきい値を 4 dB 超えた音が、1 dB だけ超える）" },
                { Item::attack, "アタック", false, true, "下げ始めの速さ（短いほど、打の頭もつぶす）" },
                { Item::release, "リリース", false, true, "戻りの速さ" },
                { Item::makeup, "メイクアップ", true, true, "コンプの後で持ち上げる音量" },
            };
            for (const auto& d : defs)
            {
                auto knob = std::make_unique<Knob>();
                knob->item = d.item;
                knob->basic = d.basic;
                knob->isComp = d.isComp;
                knob->caption.setText (utf8 (d.label), juce::dontSendNotification);
                knob->caption.setFont (juce::FontOptions (12.0f));
                knob->caption.setJustificationType (juce::Justification::centred);
                knob->caption.setMinimumHorizontalScale (0.7f);
                knob->slider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
                knob->slider.setLookAndFeel (&knobLook);
                knob->slider.setTooltip (utf8 (d.tooltip) + utf8 ("。ダブルクリックで既定値に戻る"));
                addChildComponent (knob->caption);
                addChildComponent (knob->slider);
                knobs.push_back (std::move (knob));
            }
        }

        ~Detail() override
        {
            for (auto& knob : knobs)
                knob->slider.setLookAndFeel (nullptr); // 絵（knobLook）より先に、つまみから外す
        }

        /** 出す種類を替える（つまみとボタンを、その種類のパラメータにつなぎ直す）。 */
        void setStrip (int strip)
        {
            auto& state = processor.getState();
            title.setText (utf8 (stripLabels[strip]) + utf8 (" の EQ とコンプ"), juce::dontSendNotification);
            eqAttachment.reset();
            compAttachment.reset();
            eqAttachment = std::make_unique<ButtonAttachment> (state, mix::parameterId (strip, Item::eqOn), eqOn);
            compAttachment = std::make_unique<ButtonAttachment> (state, mix::parameterId (strip, Item::compOn), compOn);
            for (auto& knob : knobs)
            {
                const auto id = mix::parameterId (strip, knob->item);
                knob->attachment.reset();
                knob->attachment = std::make_unique<SliderAttachment> (state, id, knob->slider);
                addUnit (knob->slider, unitOf (state, id));
            }
        }

        void setShowAll (bool showAll)
        {
            more.setToggleState (showAll, juce::dontSendNotification);
            layoutKnobs();
        }

        bool showsAll() const noexcept { return more.getToggleState(); }

        void paint (juce::Graphics& g) override
        {
            const auto area = getLocalBounds().toFloat().reduced (0.5f);
            g.setColour (juce::Colours::white.withAlpha (0.04f));
            g.fillRoundedRectangle (area, 5.0f);
            g.setColour (juce::Colours::white.withAlpha (0.2f));
            g.drawRoundedRectangle (area, 5.0f, 1.0f);
        }

        void resized() override { layoutKnobs(); }

    private:
        struct Knob
        {
            Item item = Item::gain;
            bool basic = false;
            bool isComp = false;
            juce::Label caption;
            juce::Slider slider;
            std::unique_ptr<SliderAttachment> attachment;
        };

        void layoutKnobs()
        {
            const bool all = showsAll();
            auto area = getLocalBounds().reduced (8);
            auto header = area.removeFromTop (22);
            more.setBounds (header.removeFromRight (70));
            title.setBounds (header);
            area.removeFromTop (4);

            // 基本の表示は 3 列（EQ 3 個、コンプ 3 個）。「詳しく」は 5 列（EQ 8 個で 2 行、コンプ 5 個で 1 行）
            const int columns = all ? 5 : 3;
            int eqCount = 0, compCount = 0;
            for (const auto& knob : knobs)
                if (all || knob->basic)
                    (knob->isComp ? compCount : eqCount)++;
            const int eqRows = (eqCount + columns - 1) / columns;
            const int compRows = (compCount + columns - 1) / columns;
            const int toggleHeight = 22, gap = 4;
            const int rowHeight = juce::jmax (40, (area.getHeight() - 2 * toggleHeight - gap) / juce::jmax (1, eqRows + compRows));
            const int cellWidth = area.getWidth() / columns;

            const auto place = [&] (bool isComp, juce::TextButton& toggle, int rows)
            {
                toggle.setBounds (area.removeFromTop (toggleHeight).removeFromLeft (80));
                auto grid = area.removeFromTop (rows * rowHeight);
                int index = 0;
                for (auto& knob : knobs)
                {
                    if (knob->isComp != isComp)
                        continue;
                    const bool shown = all || knob->basic;
                    knob->caption.setVisible (shown);
                    knob->slider.setVisible (shown);
                    if (! shown)
                        continue;
                    auto cell = juce::Rectangle<int> (grid.getX() + (index % columns) * cellWidth, grid.getY() + (index / columns) * rowHeight,
                                                     cellWidth, rowHeight).reduced (2, 1);
                    knob->caption.setBounds (cell.removeFromTop (14));
                    knob->slider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, juce::jmin (76, cell.getWidth()), 16);
                    knob->slider.setBounds (cell);
                    ++index;
                }
            };
            place (false, eqOn, eqRows);
            area.removeFromTop (gap);
            place (true, compOn, compRows);
        }

        DrumSamplerAudioProcessor& processor;
        KnobLook knobLook;
        juce::Label title;
        juce::TextButton more, eqOn, compOn;
        std::unique_ptr<ButtonAttachment> eqAttachment, compAttachment;
        std::vector<std::unique_ptr<Knob>> knobs;

        JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (Detail)
    };

    // ---- 全体 ----

    MixerPanel::MixerPanel (DrumSamplerAudioProcessor& p) : processor (p)
    {
        title.setText (utf8 ("ミックス"), juce::dontSendNotification);
        title.setFont (juce::FontOptions (15.0f));
        addAndMakeVisible (title);

        saveButton.setButtonText (utf8 ("キットに保存"));
        saveButton.setTooltip (utf8 ("いまのミックス（音量・定位・EQ・コンプ）を、キットのフォルダの mix.json に書く。"
                                     "別のプロジェクトでこのキットを読むと、同じミックスで始まる（ミックスは、プロジェクトにも保存される）"));
        saveButton.onClick = [this] { saveMix(); };
        addAndMakeVisible (saveButton);

        loadButton.setButtonText (utf8 ("キットから読む"));
        loadButton.setTooltip (utf8 ("キットのフォルダの mix.json を読んで、いまのミックスを置き換える"));
        loadButton.onClick = [this] { loadMix(); };
        addAndMakeVisible (loadButton);

        for (int s = 0; s < kit::numStrips; ++s)
        {
            strips[(size_t) s] = std::make_unique<Strip> (processor, s, [this, s] { selectStrip (s); });
            addAndMakeVisible (*strips[(size_t) s]);
        }
        detail = std::make_unique<Detail> (processor);
        addAndMakeVisible (*detail);

        selectStrip (0);
        refresh();
    }

    MixerPanel::~MixerPanel() = default;

    void MixerPanel::selectStrip (int strip)
    {
        strip = juce::jlimit (0, kit::numStrips - 1, strip);
        if (strip == selected)
            return;
        selected = strip;
        for (int s = 0; s < kit::numStrips; ++s)
            strips[(size_t) s]->setSelected (s == selected);
        detail->setStrip (selected);
    }

    void MixerPanel::setShowAll (bool showAll) { detail->setShowAll (showAll); }

    bool MixerPanel::showsAll() const noexcept { return detail->showsAll(); }

    void MixerPanel::saveMix()
    {
        juce::String error;
        const bool ok = processor.saveMixToKit (error);
        if (onMessage != nullptr)
            onMessage (ok ? utf8 ("ミックスをキットに保存した: ") + processor.kitMixFile().getFullPathName() : utf8 ("ミックスを保存できない: ") + error);
    }

    void MixerPanel::loadMix()
    {
        juce::String error;
        const bool ok = processor.loadMixFromKit (error);
        if (onMessage != nullptr)
            onMessage (ok ? utf8 ("キットのミックス（mix.json）を読んだ")
                          : (error.isNotEmpty() ? error : utf8 ("このキットには、保存したミックス（mix.json）が無い")));
    }

    void MixerPanel::refresh()
    {
        // キットが変わった（か、mix.json を書いた）: 種類ごとの MIDI ノートと、保存・読み込みのボタン
        if (processor.revision() != seenRevision)
        {
            seenRevision = processor.revision();
            std::array<juce::String, kit::numStrips> notes;
            if (const auto model = processor.currentKit())
                for (const auto& part : model->parts())
                    if (part.strip >= 0 && part.strip < kit::numStrips)
                        notes[(size_t) part.strip] << (notes[(size_t) part.strip].isEmpty() ? "" : ", ") << part.midiNote;
            for (int s = 0; s < kit::numStrips; ++s)
                strips[(size_t) s]->setNotes (notes[(size_t) s]);

            const auto mixFile = processor.kitMixFile();
            saveButton.setEnabled (mixFile != juce::File());
            loadButton.setEnabled (mixFile != juce::File() && mixFile.existsAsFile());
        }

        // 「個別出力」が入なのに、ホストがその出力を有効にしていない: メインに出ていることを知らせる
        auto& state = processor.getState();
        for (int s = 0; s < kit::numStrips; ++s)
        {
            const auto* value = state.getRawParameterValue (mix::parameterId (s, Item::separateOut));
            const bool show = value != nullptr && value->load() >= 0.5f && ! processor.separateOutputEnabled (s);
            if (seenHint[(size_t) s] != (show ? 2 : 1))
            {
                seenHint[(size_t) s] = show ? 2 : 1;
                strips[(size_t) s]->setHint (show);
            }
        }
    }

    void MixerPanel::paint (juce::Graphics&) {}

    void MixerPanel::resized()
    {
        auto area = getLocalBounds();
        auto header = area.removeFromTop (24);
        loadButton.setBounds (header.removeFromRight (120));
        header.removeFromRight (8);
        saveButton.setBounds (header.removeFromRight (120));
        title.setBounds (header);
        area.removeFromTop (6);

        const int stripWidth = 88, stripGap = 4;
        for (int s = 0; s < kit::numStrips; ++s)
        {
            strips[(size_t) s]->setBounds (area.removeFromLeft (stripWidth));
            area.removeFromLeft (stripGap);
        }
        area.removeFromLeft (8);
        detail->setBounds (area);
    }
}
