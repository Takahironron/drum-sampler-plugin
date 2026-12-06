#include "KitPage.h"

#include <cmath>

namespace drum
{
    namespace
    {
        constexpr int detailWidth = 300;  // 右の詳細欄の幅
        constexpr int padHeight = 188;
        constexpr int padGap = 8;
        constexpr int rowHeight = 46;     // 音の一覧の 1 行
        constexpr int rowThumbWidth = 96;
        constexpr int padThumbColumns = 110;
        constexpr int largeThumbColumns = 600;
        constexpr int flashMilliseconds = 140;

        void setUpLabel (juce::Label& label, float size, juce::Colour colour, juce::Justification justification = juce::Justification::centredLeft)
        {
            label.setFont (juce::FontOptions (size));
            label.setColour (juce::Label::textColourId, colour);
            label.setJustificationType (justification);
            label.setMinimumHorizontalScale (0.7f);
            label.setBorderSize ({ 0, 0, 0, 0 });
        }
    }

    /** 種類ごとのパッド。押すと、その種類を選んで、試し打ちする（押した高さが強さ: 上ほど強い）。 */
    class KitPage::Pad final : public juce::Component,
                               public juce::SettableTooltipClient
    {
    public:
        Pad (KitPage& p, int stripIndex) : page (p), strip (stripIndex)
        {
            setTooltip (utf8 ("押すと鳴る（上の方を押すほど強い）。右の欄に、この種類の音の一覧が出る"));
        }

        void setContent (const kit::Part* part, int hitCount)
        {
            hasSound = part != nullptr && ! part->samples.empty();
            midiNote = part != nullptr ? part->midiNote : 0;
            numSamples = part != nullptr ? (int) part->samples.size() : 0;
            hits = hitCount;
            thumbnail = {};
            if (hasSound)
            {
                // いちばん大きい音の形（一覧は、ピークの小さい順）
                const auto& loudest = part->samples.back();
                thumbnail = ui::makeThumbnail (loudest.buffer.getReadPointer (0), loudest.buffer.getNumSamples(), padThumbColumns);
            }
            repaint();
        }

        void setSelected (bool shouldBeSelected)
        {
            if (isSelected == shouldBeSelected)
                return;
            isSelected = shouldBeSelected;
            repaint();
        }

        /** 押した後の光り方を消す（画面のタイマーから）。 */
        void tick()
        {
            if (flashing && juce::Time::getMillisecondCounter() - flashStart > (juce::uint32) flashMilliseconds)
            {
                flashing = false;
                repaint();
            }
        }

        void paint (juce::Graphics& g) override
        {
            const auto area = getLocalBounds().toFloat().reduced (1.0f);
            const auto colour = ui::stripColour (strip);
            g.setColour (colour.withAlpha (flashing ? 0.55f : (isSelected ? 0.3f : 0.16f)).withMultipliedAlpha (hasSound ? 1.0f : 0.5f));
            g.fillRoundedRectangle (area, 7.0f);
            g.setColour (isSelected ? juce::Colours::white.withAlpha (0.9f) : colour.withAlpha (0.55f));
            g.drawRoundedRectangle (area, 7.0f, isSelected ? 2.0f : 1.0f);

            auto inner = getLocalBounds().reduced (10, 8);
            g.setColour (juce::Colours::white.withAlpha (hasSound ? 1.0f : 0.5f));
            g.setFont (juce::FontOptions (15.0f));
            g.drawText (ui::stripLabel (strip), inner.removeFromTop (20), juce::Justification::centredLeft);
            g.setColour (juce::Colours::lightgrey.withAlpha (hasSound ? 1.0f : 0.5f));
            g.setFont (juce::FontOptions (11.0f));
            if (! hasSound)
            {
                g.drawFittedText (utf8 ("このキットに、音が無い"), inner, juce::Justification::centred, 2);
                return;
            }
            g.drawText ("MIDI " + juce::String (midiNote), inner.removeFromTop (15), juce::Justification::centredLeft);
            g.drawText (juce::String (numSamples) + utf8 (" 音   ") + juce::String (hits) + utf8 (" 打"), inner.removeFromBottom (15),
                        juce::Justification::centredLeft);
            g.setColour (colour.withAlpha (0.95f));
            ui::paintThumbnail (g, inner.reduced (0, 6).toFloat(), thumbnail);
        }

        void mouseDown (const juce::MouseEvent& e) override
        {
            if (! hasSound)
            {
                page.selectPart (strip);
                return;
            }
            page.padPressed (strip, velocityForPadHeight (e.position.y / (float) juce::jmax (1, getHeight())));
            flashing = true;
            flashStart = juce::Time::getMillisecondCounter();
            repaint();
        }

    private:
        KitPage& page;
        const int strip;
        ui::Thumbnail thumbnail;
        int midiNote = 0, numSamples = 0, hits = 0;
        bool hasSound = false, isSelected = false, flashing = false;
        juce::uint32 flashStart = 0;
    };

    KitPage::KitPage (DrumSamplerAudioProcessor& p) : processor (p)
    {
        selected = juce::jlimit (0, kit::numStrips - 1, processor.uiMemory.selectedPart);
        for (int s = 0; s < kit::numStrips; ++s)
        {
            pads[(size_t) s] = std::make_unique<Pad> (*this, s);
            addAndMakeVisible (*pads[(size_t) s]);
        }

        setUpLabel (padHint, 12.0f, juce::Colours::lightgrey);
        padHint.setText (utf8 ("パッドを押すと鳴る（上の方を押すほど強い）。DAW から MIDI で鳴らすときは、パッドに書いてあるノート（GM のドラムマップ）で。"),
                         juce::dontSendNotification);
        addAndMakeVisible (padHint);
        setUpLabel (kitInfo, 13.0f, juce::Colours::white, juce::Justification::topLeft);
        addAndMakeVisible (kitInfo);

        setUpLabel (detailTitle, 16.0f, juce::Colours::white);
        addAndMakeVisible (detailTitle);
        setUpLabel (detailInfo, 12.0f, juce::Colours::lightgrey, juce::Justification::topLeft);
        addAndMakeVisible (detailInfo);
        setUpLabel (listTitle, 13.0f, juce::Colours::white);
        addAndMakeVisible (listTitle);

        sampleList.setModel (this);
        sampleList.setRowHeight (rowHeight);
        sampleList.setColour (juce::ListBox::backgroundColourId, juce::Colours::transparentBlack);
        addAndMakeVisible (sampleList);

        refresh();
    }

    KitPage::~KitPage()
    {
        sampleList.setModel (nullptr);
    }

    int KitPage::velocityForPadHeight (float proportionFromTop) noexcept
    {
        return juce::jlimit (30, 127, juce::roundToInt (127.0f - 97.0f * juce::jlimit (0.0f, 1.0f, proportionFromTop)));
    }

    juce::Rectangle<int> KitPage::padBounds (int strip) const
    {
        return juce::isPositiveAndBelow (strip, kit::numStrips) ? pads[(size_t) strip]->getBounds() : juce::Rectangle<int>();
    }

    const kit::Part* KitPage::partForStrip (int strip) const
    {
        if (shownKit != nullptr)
            for (const auto& part : shownKit->parts())
                if (part.strip == strip)
                    return &part;
        return nullptr;
    }

    void KitPage::selectPart (int strip)
    {
        strip = juce::jlimit (0, kit::numStrips - 1, strip);
        if (strip == selected)
            return;
        selected = strip;
        processor.uiMemory.selectedPart = strip;
        updateDetail();
    }

    void KitPage::padPressed (int strip, int velocity)
    {
        selectPart (strip);
        const auto* part = partForStrip (strip);
        if (part == nullptr || part->samples.empty())
            return;
        processor.audition (part->midiNote, velocity);
        // その強さで鳴った音を、大きく見せる
        showSample ((int) kit::KitModel::sampleForLevel (*part, kit::KitModel::levelForVelocity (velocity, part->levelLoDb, part->levelHiDb)));
    }

    void KitPage::showSample (int row)
    {
        const auto* part = partForStrip (selected);
        if (part == nullptr || ! juce::isPositiveAndBelow (row, (int) part->samples.size()) || row >= (int) rows.size())
        {
            shownRow = -1;
            shownThumbnail = {};
            shownTitle = {};
            shownSeconds = 0.0;
        }
        else
        {
            const auto& sample = part->samples[(size_t) row];
            shownRow = row;
            shownThumbnail = ui::makeThumbnail (sample.buffer.getReadPointer (0), sample.buffer.getNumSamples(), largeThumbColumns);
            shownSeconds = sample.sampleRate > 0.0 ? sample.buffer.getNumSamples() / sample.sampleRate : 0.0;
            shownTitle = ui::stripLabel (selected) + utf8 ("の音 ") + juce::String (row + 1) + " / " + juce::String ((int) rows.size()) + utf8 ("（")
                         + rows[(size_t) row].line1 + utf8 ("、") + rows[(size_t) row].line2 + utf8 ("）  ") + sample.file;
            sampleList.selectRow (row); // 一覧が長いときは、その行が見える所まで送る
        }
        repaint (sampleArea);
    }

    void KitPage::refresh()
    {
        for (auto& pad : pads)
            pad->tick();
        if (processor.revision() == seenRevision)
            return;
        seenRevision = processor.revision();
        rebuild();
    }

    void KitPage::rebuild()
    {
        shownKit = processor.currentKit();

        std::array<int, kit::numStrips> counts {};
        for (const auto& hit : *processor.transcription().hits())
            if (juce::isPositiveAndBelow (hit.cls, kit::numStrips))
                ++counts[(size_t) hit.cls];
        for (int s = 0; s < kit::numStrips; ++s)
            pads[(size_t) s]->setContent (partForStrip (s), counts[(size_t) s]);

        juce::String text;
        if (shownKit != nullptr)
        {
            const auto file = processor.currentKitFile();
            int numSounds = 0;
            for (const auto& part : shownKit->parts())
                numSounds += (int) part.samples.size();
            if (file == juce::File())
                text << utf8 ("キット: 仮の音（コードで合成した音。ステムを解析すると、ステムから切り出した音に替わる）\n");
            else
                text << utf8 ("キット: ") << shownKit->name() << "\n" << file.getParentDirectory().getFullPathName() << "\n";
            text << utf8 ("音は全部で ") << numSounds << utf8 ("。ノートオンから立ち上がりまで ") << juce::String (shownKit->leadSeconds() * 1000.0, 1)
                 << utf8 (" ms（プラグインが、この長さを遅れとしてホストに伝える）");
        }
        kitInfo.setText (text, juce::dontSendNotification);
        updateDetail();
    }

    void KitPage::updateDetail()
    {
        for (int s = 0; s < kit::numStrips; ++s)
            pads[(size_t) s]->setSelected (s == selected);

        rows.clear();
        const auto* part = partForStrip (selected);
        detailTitle.setText (ui::stripLabel (selected), juce::dontSendNotification);
        if (part == nullptr || part->samples.empty())
        {
            detailInfo.setText (utf8 ("このキットには、この種類の音が無い（ステムに、この種類の打が無かった）。"), juce::dontSendNotification);
            listTitle.setText ({}, juce::dontSendNotification);
        }
        else
        {
            detailInfo.setText (utf8 ("MIDI のノート ") + juce::String (part->midiNote) + "\n"
                                    + utf8 ("強さ 1〜127 = ") + juce::String (part->levelLoDb, 1) + utf8 (" 〜 ") + juce::String (part->levelHiDb, 1)
                                    + utf8 (" dB（打のピーク）\n")
                                    + (part->choke ? utf8 ("次の打で、前の音を止める（チョーク）") : utf8 ("前の音を止めない（余韻が重なる）")),
                                juce::dontSendNotification);
            listTitle.setText (utf8 ("音（強さ別の層。") + juce::String ((int) part->samples.size()) + utf8 (" 音）。押すと鳴る"), juce::dontSendNotification);

            rows.resize (part->samples.size());
            // どの強さで、どの音が鳴るか（エンジンと同じ選び方）
            for (int v = 1; v <= 127; ++v)
            {
                auto& row = rows[kit::KitModel::sampleForLevel (*part, kit::KitModel::levelForVelocity (v, part->levelLoDb, part->levelHiDb))];
                if (row.velocityLo == 0)
                    row.velocityLo = v;
                row.velocityHi = v;
            }
            for (size_t i = 0; i < rows.size(); ++i)
            {
                const auto& sample = part->samples[i];
                auto& row = rows[i];
                row.file = sample.file;
                row.thumbnail = ui::makeThumbnail (sample.buffer.getReadPointer (0), sample.buffer.getNumSamples(), rowThumbWidth);
                const double seconds = sample.sampleRate > 0.0 ? sample.buffer.getNumSamples() / sample.sampleRate : 0.0;
                row.line1 = juce::String (sample.peakDb, 1) + " dB   " + juce::String (seconds, 2) + utf8 (" 秒");
                if (row.velocityLo > 0)
                {
                    row.line2 = utf8 ("強さ ") + juce::String (row.velocityLo) + (row.velocityHi > row.velocityLo ? utf8 ("〜") + juce::String (row.velocityHi) : juce::String());
                    // 試し打ちは、この音が鳴る強さのうち、音量をいちばん変えずに鳴る強さで
                    const double span = part->levelHiDb - part->levelLoDb;
                    const int ideal = span > 0.0 ? juce::roundToInt (1.0 + 126.0 * (sample.peakDb - part->levelLoDb) / span) : 127;
                    row.auditionVelocity = juce::jlimit (row.velocityLo, row.velocityHi, ideal);
                }
                else
                {
                    row.line2 = utf8 ("どの強さでも鳴らない（近い音がある）");
                }
            }
        }
        sampleList.deselectAllRows();
        sampleList.updateContent();
        sampleList.repaint();
        showSample ((int) rows.size() - 1); // 始めは、いちばん大きい音
        repaint();
    }

    int KitPage::auditionSample (int row)
    {
        const auto* part = partForStrip (selected);
        if (part == nullptr || ! juce::isPositiveAndBelow (row, (int) rows.size()) || rows[(size_t) row].auditionVelocity <= 0)
            return 0;
        processor.audition (part->midiNote, rows[(size_t) row].auditionVelocity);
        showSample (row);
        return rows[(size_t) row].auditionVelocity;
    }

    void KitPage::listBoxItemClicked (int row, const juce::MouseEvent&)
    {
        auditionSample (row);
    }

    juce::String KitPage::getTooltipForRow (int row)
    {
        return juce::isPositiveAndBelow (row, (int) rows.size()) ? rows[(size_t) row].file : juce::String();
    }

    void KitPage::paintListBoxItem (int row, juce::Graphics& g, int width, int height, bool rowIsSelected)
    {
        if (! juce::isPositiveAndBelow (row, (int) rows.size()))
            return;
        const auto& item = rows[(size_t) row];
        auto area = juce::Rectangle<int> (0, 0, width, height).reduced (2, 2);
        g.setColour (rowIsSelected ? juce::Colour (ui::selectedArgb) : juce::Colours::white.withAlpha (0.05f));
        g.fillRoundedRectangle (area.toFloat(), 4.0f);

        const bool plays = item.velocityLo > 0;
        auto thumb = area.removeFromLeft (rowThumbWidth + 8).reduced (4, 4);
        g.setColour (ui::stripColour (selected).withAlpha (plays ? 0.95f : 0.4f));
        ui::paintThumbnail (g, thumb.toFloat(), item.thumbnail);

        area.removeFromLeft (6);
        g.setColour (juce::Colours::white.withAlpha (plays ? 1.0f : 0.5f));
        g.setFont (juce::FontOptions (13.0f));
        g.drawText (item.line1, area.removeFromTop (area.getHeight() / 2), juce::Justification::bottomLeft);
        g.setColour (juce::Colours::lightgrey.withAlpha (plays ? 1.0f : 0.5f));
        g.setFont (juce::FontOptions (11.5f));
        g.drawText (item.line2, area, juce::Justification::topLeft);
    }

    void KitPage::paint (juce::Graphics& g)
    {
        // いま見せている音の形（大きく）
        ui::paintPanel (g, sampleArea);
        auto area = sampleArea.reduced (12, 8);
        g.setColour (juce::Colours::white);
        g.setFont (juce::FontOptions (13.0f));
        g.drawText (shownRow >= 0 ? shownTitle : utf8 ("音の形（パッドか、右の一覧の行を押すと、鳴った音がここに出る）"), area.removeFromTop (20),
                    juce::Justification::centredLeft, true);
        auto axis = area.removeFromBottom (16);
        if (shownRow >= 0)
        {
            g.setColour (juce::Colours::white.withAlpha (0.15f));
            g.fillRect (area.getX(), area.getCentreY(), area.getWidth(), 1);
            g.setColour (ui::stripColour (selected).withAlpha (0.95f));
            ui::paintThumbnail (g, area.reduced (0, 4).toFloat(), shownThumbnail);
            g.setColour (juce::Colours::lightgrey);
            g.setFont (juce::FontOptions (11.0f));
            g.drawText ("0", axis, juce::Justification::centredLeft);
            g.drawText (juce::String (shownSeconds, 2) + utf8 (" 秒"), axis, juce::Justification::centredRight);
        }

        ui::paintPanel (g, detailArea);
        // 詳細欄の題の左に、種類の色
        g.setColour (ui::stripColour (selected));
        g.fillRect (detailArea.getX() + 12, detailTitle.getY() + 3, 4, detailTitle.getHeight() - 6);
    }

    void KitPage::resized()
    {
        auto area = getLocalBounds();
        detailArea = area.removeFromRight (detailWidth);
        area.removeFromRight (10);

        auto padRow = area.removeFromTop (padHeight);
        const int padWidth = (padRow.getWidth() - padGap * (kit::numStrips - 1)) / kit::numStrips;
        for (int s = 0; s < kit::numStrips; ++s)
        {
            pads[(size_t) s]->setBounds (padRow.removeFromLeft (padWidth));
            padRow.removeFromLeft (padGap);
        }
        area.removeFromTop (8);
        padHint.setBounds (area.removeFromTop (18));
        area.removeFromTop (12);
        kitInfo.setBounds (area.removeFromTop (60));
        area.removeFromTop (10);
        sampleArea = area;

        auto d = detailArea.reduced (12, 10);
        detailTitle.setBounds (d.removeFromTop (24).withTrimmedLeft (10));
        d.removeFromTop (6);
        detailInfo.setBounds (d.removeFromTop (52));
        d.removeFromTop (8);
        listTitle.setBounds (d.removeFromTop (20));
        d.removeFromTop (4);
        sampleList.setBounds (d);
    }
}
