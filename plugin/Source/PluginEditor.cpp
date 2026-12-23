#include "PluginEditor.h"

#include "Text.h"
#include "UiCommon.h"

using drum::utf8;

namespace
{
    constexpr int editorWidth = 960, editorHeight = 700;
    constexpr int mixerHeight = 400; // ミキサーは、タブの中身の上の方に置く（縦に伸ばすと、つまみが間延びする）

    /** プレビューの再生・停止のボタン（三角と四角を、線で描く: 記号の文字が、フォントに無い計算機でも同じに見える）。 */
    class PlayButton final : public juce::Button
    {
    public:
        PlayButton() : juce::Button ("play") {}

        void paintButton (juce::Graphics& g, bool highlighted, bool down) override
        {
            const auto area = getLocalBounds().toFloat().reduced (1.0f);
            const float alpha = isEnabled() ? 1.0f : 0.4f;
            g.setColour (juce::Colour (getToggleState() ? drum::ui::onArgb : 0xff3a444b).brighter (down ? 0.25f : (highlighted ? 0.12f : 0.0f)).withMultipliedAlpha (alpha));
            g.fillRoundedRectangle (area, 4.0f);
            g.setColour (juce::Colours::white.withAlpha (alpha));
            const auto icon = area.withSizeKeepingCentre (12.0f, 12.0f);
            if (getToggleState())
            {
                g.fillRect (icon); // 再生している: 四角（押すと止まる）
            }
            else
            {
                juce::Path triangle;
                triangle.addTriangle (icon.getX() + 1.0f, icon.getY(), icon.getX() + 1.0f, icon.getBottom(), icon.getRight() + 1.0f, icon.getCentreY());
                g.fillPath (triangle);
            }
        }
    };

    /** 入・切を色で見せるボタン（タブ、A/B）。入・切は、こちらで付ける（押しただけでは変わらない）。 */
    void setUpSwitch (juce::TextButton& button, const juce::String& text, juce::uint32 onArgb, const char* id)
    {
        button.setButtonText (text);
        button.setComponentID (id);
        button.setColour (juce::TextButton::buttonOnColourId, juce::Colour (onArgb));
        button.setColour (juce::TextButton::textColourOnId, juce::Colours::white);
    }
}

DrumSamplerAudioProcessorEditor::DrumSamplerAudioProcessorEditor (DrumSamplerAudioProcessor& p)
    : AudioProcessorEditor (&p), processor (p), analysisPage (p), kitPage (p), mixerPanel (p)
{
    // ---- 上の段 ----
    static const char* const tabNames[numPages] = { "① 解析", "② キット", "③ ミックス" };
    static const char* const tabIds[numPages] = { "tabAnalysis", "tabKit", "tabMix" };
    static const char* const tabTips[numPages] = {
        "ステムを解析して、打点を見る・直す。MIDI で DAW に渡す",
        "キットの音を聞く・見る（種類ごとの、強さ別の音）",
        "種類ごとの音量・定位・EQ・コンプ、個別出力",
    };
    for (int i = 0; i < numPages; ++i)
    {
        auto& tab = tabButtons[(size_t) i];
        setUpSwitch (tab, utf8 (tabNames[i]), drum::ui::onArgb, tabIds[i]);
        tab.setTooltip (utf8 (tabTips[i]));
        tab.setConnectedEdges ((i > 0 ? juce::Button::ConnectedOnLeft : 0) | (i < numPages - 1 ? juce::Button::ConnectedOnRight : 0));
        tab.onClick = [this, i] { showPage (i); };
        addAndMakeVisible (tab);
    }

    playButton = std::make_unique<PlayButton>();
    playButton->setComponentID ("play");
    playButton->setTooltip (utf8 ("プラグインの中で再生・停止する（ホストの再生とは別）。「元のステム」と「再現」を、同じ位置で聞き比べる"));
    playButton->onClick = [this]
    {
        processor.setPreviewPlaying (! processor.previewPlaying());
        updateTransport();
    };
    addAndMakeVisible (*playButton);

    positionLabel.setComponentID ("position");
    positionLabel.setFont (juce::FontOptions (13.0f));
    positionLabel.setJustificationType (juce::Justification::centred);
    positionLabel.setTooltip (utf8 ("再生の位置 / 長さ。位置は、解析の画面の目盛りか波形を押して動かす"));
    addAndMakeVisible (positionLabel);

    setUpSwitch (stemButton, utf8 ("元のステム"), drum::ui::stemArgb, "sourceStem");
    stemButton.setConnectedEdges (juce::Button::ConnectedOnRight);
    stemButton.onClick = [this]
    {
        processor.setPreviewSource (drum::PreviewSource::stem);
        updateTransport();
    };
    addAndMakeVisible (stemButton);
    setUpSwitch (kitButton, utf8 ("再現"), drum::ui::onArgb, "sourceKit");
    kitButton.setConnectedEdges (juce::Button::ConnectedOnLeft);
    kitButton.setTooltip (utf8 ("再現を聞く: 打点でキットを鳴らした音（DAW が同じ MIDI を送ったときと同じ音。ミキサーを通る）"));
    kitButton.onClick = [this]
    {
        processor.setPreviewSource (drum::PreviewSource::kit);
        updateTransport();
    };
    addAndMakeVisible (kitButton);

    gainSlider.setSliderStyle (juce::Slider::LinearHorizontal);
    gainSlider.setTextBoxStyle (juce::Slider::TextBoxRight, false, 68, 22);
    addAndMakeVisible (gainSlider);
    gainAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (processor.getState(), "gain", gainSlider);
    gainSlider.setTextValueSuffix (" dB");
    gainSlider.setTooltip (utf8 ("全体の音量。メインの出力にだけ掛かる（個別の出力と、「元のステム」には掛からない）"));
    gainLabel.setText (utf8 ("全体の音量"), juce::dontSendNotification);
    gainLabel.setFont (juce::FontOptions (12.0f));
    gainLabel.setJustificationType (juce::Justification::centredRight);
    addAndMakeVisible (gainLabel);

    // ---- 知らせと、解析の進み具合 ----
    messageLabel.setFont (juce::FontOptions (13.0f));
    messageLabel.setJustificationType (juce::Justification::centredLeft);
    messageLabel.setMinimumHorizontalScale (0.7f);
    addAndMakeVisible (messageLabel);

    cancelButton.setButtonText (utf8 ("中止"));
    cancelButton.onClick = [this] { processor.cancelAnalysis(); };
    addChildComponent (cancelButton);

    progressBar.setPercentageDisplay (false);
    // 進んだ分を、つまみと同じ系統の青で塗る（既定の色は、溝より暗くて、進んだ分に見えにくい）
    progressBar.setColour (juce::ProgressBar::foregroundColourId, juce::Colour (drum::ui::onArgb));
    addChildComponent (progressBar);

    // ---- タブの中身 ----
    analysisPage.onMessage = [this] (const juce::String& text) { showMessage (text); };
    mixerPanel.onMessage = [this] (const juce::String& text) { showMessage (text); };
    addChildComponent (analysisPage);
    addChildComponent (kitPage);
    addChildComponent (mixerPanel);

    setSize (editorWidth, editorHeight);
    refresh();
    showPage (processor.uiMemory.page);
    startTimerHz (30);
}

DrumSamplerAudioProcessorEditor::~DrumSamplerAudioProcessorEditor()
{
    stopTimer();
}

void DrumSamplerAudioProcessorEditor::showPage (int newPage)
{
    page = juce::jlimit (0, (int) numPages - 1, newPage);
    processor.uiMemory.page = page;
    analysisPage.setVisible (page == analysisPageIndex);
    kitPage.setVisible (page == kitPageIndex);
    mixerPanel.setVisible (page == mixPageIndex);
    for (int i = 0; i < numPages; ++i)
        tabButtons[(size_t) i].setToggleState (i == page, juce::dontSendNotification);
    refreshPage();
}

void DrumSamplerAudioProcessorEditor::showMessage (const juce::String& text)
{
    localMessage = text;
    refresh();
}

bool DrumSamplerAudioProcessorEditor::isInterestedInFileDrag (const juce::StringArray& files)
{
    return files.size() == 1 && drum::AnalysisPage::acceptsFile (juce::File (files[0]));
}

void DrumSamplerAudioProcessorEditor::fileDragEnter (const juce::StringArray&, int, int)
{
    dragHighlight = true;
    repaint();
}

void DrumSamplerAudioProcessorEditor::fileDragExit (const juce::StringArray&)
{
    dragHighlight = false;
    repaint();
}

void DrumSamplerAudioProcessorEditor::filesDropped (const juce::StringArray& files, int, int)
{
    dragHighlight = false;
    repaint();
    if (files.size() == 1)
        analysisPage.fileDropped (juce::File (files[0]));
}

void DrumSamplerAudioProcessorEditor::timerCallback()
{
    const auto status = processor.analysisStatus();
    if (status.running)
    {
        progressValue = juce::jlimit (0.0, 1.0, status.progress);
        progressBar.setTextToDisplay ((status.cancelling ? utf8 ("中止している…  ") : juce::String())
                                      + drum::stageName (status.stage) + "  " + juce::String (juce::roundToInt (progressValue * 100.0)) + " %  "
                                      + juce::String (juce::roundToInt (status.elapsedSeconds)) + utf8 (" 秒"));
    }
    if (status.running != wasRunning || processor.revision() != seenRevision)
        refresh();
    updateTransport();
    refreshPage();
}

void DrumSamplerAudioProcessorEditor::refreshPage()
{
    // 見えているタブだけを直す（どれも、変わっていなければ、ほとんど何もしない）
    if (page == analysisPageIndex)
    {
        analysisPage.refresh();
        analysisPage.setPlayhead (processor.previewPosition(), processor.previewPlaying());
    }
    else if (page == kitPageIndex)
    {
        kitPage.refresh();
    }
    else
    {
        mixerPanel.refresh();
    }
}

void DrumSamplerAudioProcessorEditor::updateTransport()
{
    const double length = processor.previewLength();
    const bool hasStem = processor.stemAudio() != nullptr;
    const bool listeningToStem = hasStem && processor.previewSource() == drum::PreviewSource::stem;
    positionLabel.setText (drum::ui::timeText (juce::jmin (processor.previewPosition(), juce::jmax (0.0, length))) + " / " + drum::ui::timeText (length),
                           juce::dontSendNotification);
    playButton->setEnabled (length > 0.0);
    playButton->setToggleState (processor.previewPlaying(), juce::dontSendNotification);
    stemButton.setEnabled (hasStem);
    stemButton.setToggleState (listeningToStem, juce::dontSendNotification);
    kitButton.setToggleState (! listeningToStem, juce::dontSendNotification);
}

void DrumSamplerAudioProcessorEditor::refresh()
{
    seenRevision = processor.revision();
    const auto status = processor.analysisStatus();
    wasRunning = status.running;

    // 解析の途中: 進み具合と「中止」。それ以外: 直近の知らせ（画面の操作の知らせが無ければ、解析の結果）
    progressBar.setVisible (status.running);
    cancelButton.setVisible (status.running);
    cancelButton.setEnabled (! status.cancelling);
    messageLabel.setVisible (! status.running);

    juce::String text = localMessage.isNotEmpty() ? localMessage : processor.analysisMessage();
    if (const auto missing = processor.missingKitPath(); missing.isNotEmpty() && localMessage.isEmpty())
        text = utf8 ("プロジェクトのキットが見つからない（仮の音で鳴らしている）: ") + missing + "\n"
               + utf8 ("フォルダを元の場所に戻してプロジェクトを開き直すか、解析の画面の「kit.json を読む」で選び直す");
    messageLabel.setText (text, juce::dontSendNotification);
    messageLabel.setTooltip (text); // 長くて欄に収まらないときに、全部を読める

    stemButton.setTooltip (processor.stemAudio() != nullptr
                               ? utf8 ("元のステムを聞く（ステムそのままの音。ミキサーも、全体の音量も通さない。その間、キットの音は出ない）")
                               : (processor.stemLoading() ? utf8 ("元のステムを読んでいる…")
                                                          : utf8 ("元のステムが無い（ステムを解析するか、解析の画面の「ステムを選ぶ…」で選ぶ）")));
    updateTransport();
}

void DrumSamplerAudioProcessorEditor::paint (juce::Graphics& g)
{
    g.fillAll (getLookAndFeel().findColour (juce::ResizableWindow::backgroundColourId));
}

void DrumSamplerAudioProcessorEditor::paintOverChildren (juce::Graphics& g)
{
    if (dragHighlight) // ファイルを落とせることを、枠で知らせる
    {
        g.setColour (juce::Colours::white.withAlpha (0.6f));
        g.drawRect (getLocalBounds().reduced (4), 2);
    }
}

void DrumSamplerAudioProcessorEditor::resized()
{
    auto area = getLocalBounds().reduced (12, 10);

    auto header = area.removeFromTop (30);
    for (auto& tab : tabButtons)
        tab.setBounds (header.removeFromLeft (94));
    header.removeFromLeft (18);
    playButton->setBounds (header.removeFromLeft (36));
    header.removeFromLeft (6);
    positionLabel.setBounds (header.removeFromLeft (118));
    header.removeFromLeft (6);
    stemButton.setBounds (header.removeFromLeft (96));
    kitButton.setBounds (header.removeFromLeft (64));
    header.removeFromLeft (12);
    gainLabel.setBounds (header.removeFromLeft (72));
    header.removeFromLeft (4);
    gainSlider.setBounds (header);
    area.removeFromTop (6);

    // 知らせ（解析の途中は、進み具合と「中止」）。同じ場所に出す
    auto statusArea = area.removeFromTop (36);
    messageLabel.setBounds (statusArea);
    auto progressRow = statusArea.withSizeKeepingCentre (statusArea.getWidth(), 24);
    cancelButton.setBounds (progressRow.removeFromRight (70));
    progressRow.removeFromRight (8);
    progressBar.setBounds (progressRow);
    area.removeFromTop (6);

    analysisPage.setBounds (area);
    kitPage.setBounds (area);
    mixerPanel.setBounds (area.withHeight (juce::jmin (area.getHeight(), mixerHeight)));
}
