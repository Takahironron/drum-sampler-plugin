#include "PluginEditor.h"

#include "Text.h"

using drum::utf8;

namespace
{
    const char* const stemPatterns = "*.wav;*.aif;*.aiff;*.flac;*.ogg";

    bool isStemFile (const juce::File& file)
    {
        return file.hasFileExtension ("wav;aif;aiff;flac;ogg");
    }
}

DrumSamplerAudioProcessorEditor::DrumSamplerAudioProcessorEditor (DrumSamplerAudioProcessor& p)
    : AudioProcessorEditor (&p), processor (p), mixerPanel (p)
{
    gainSlider.setSliderStyle (juce::Slider::RotaryHorizontalVerticalDrag);
    gainSlider.setTextBoxStyle (juce::Slider::TextBoxBelow, false, 80, 20);
    addAndMakeVisible (gainSlider);
    gainAttachment = std::make_unique<juce::AudioProcessorValueTreeState::SliderAttachment> (
        processor.getState(), "gain", gainSlider);

    gainSlider.setTextValueSuffix (" dB");
    gainSlider.setTooltip (utf8 ("全体の音量。メインの出力にだけ掛かる（個別の出力には掛からない）"));
    gainLabel.setText (utf8 ("全体の音量"), juce::dontSendNotification);
    gainLabel.setJustificationType (juce::Justification::centred);
    addAndMakeVisible (gainLabel);

    analyzeButton.setButtonText (utf8 ("ステムを解析…"));
    analyzeButton.setTooltip (utf8 ("ドラムのステム（WAV など）を選んで解析し、できたキットを読み込む。ファイルをこの画面に落としてもよい"));
    analyzeButton.onClick = [this] { chooseStem(); };
    addAndMakeVisible (analyzeButton);

    loadButton.setButtonText (utf8 ("kit.json を読む"));
    loadButton.onClick = [this] { chooseKit(); };
    addAndMakeVisible (loadButton);

    builtInButton.setButtonText (utf8 ("仮の音に戻す"));
    builtInButton.onClick = [this]
    {
        processor.useBuiltInKit();
        showMessage ({});
    };
    addAndMakeVisible (builtInButton);

    modelButton.setButtonText (utf8 ("選ぶ…"));
    modelButton.onClick = [this] { chooseModel (false); };
    addAndMakeVisible (modelButton);

    cancelButton.setButtonText (utf8 ("中止"));
    cancelButton.onClick = [this] { processor.cancelAnalysis(); };
    addChildComponent (cancelButton);

    folderButton.setButtonText (utf8 ("キットのフォルダを開く"));
    folderButton.setTooltip (utf8 ("kit.json、打点の MIDI（hits.mid）、analysis.json のあるフォルダを開く。hits.mid を DAW のトラックに置くと、元のステムに近い音が鳴る"));
    folderButton.onClick = [this]
    {
        const auto folder = processor.currentKitFile().getParentDirectory();
        if (folder.isDirectory())
            folder.startAsProcess();
    };
    addAndMakeVisible (folderButton);

    modelLabel.setFont (juce::FontOptions (13.0f));
    modelLabel.setMinimumHorizontalScale (0.7f);
    addAndMakeVisible (modelLabel);

    messageLabel.setFont (juce::FontOptions (13.0f));
    messageLabel.setJustificationType (juce::Justification::topLeft);
    messageLabel.setMinimumHorizontalScale (0.7f);
    addAndMakeVisible (messageLabel);

    progressBar.setPercentageDisplay (false);
    // 進んだ分を、つまみと同じ系統の青で塗る（既定の色は、溝より暗くて、進んだ分に見えにくい）
    progressBar.setColour (juce::ProgressBar::foregroundColourId, juce::Colour (0xff2e6f8e));
    addChildComponent (progressBar);

    kitInfo.setJustificationType (juce::Justification::topLeft);
    kitInfo.setFont (juce::FontOptions (13.0f));
    kitInfo.setMinimumHorizontalScale (0.7f);
    addAndMakeVisible (kitInfo);

    mixerPanel.onMessage = [this] (const juce::String& text) { showMessage (text); };
    addAndMakeVisible (mixerPanel);

    setSize (900, 690);
    refresh();
    startTimerHz (15);
}

void DrumSamplerAudioProcessorEditor::chooseStem()
{
    if (processor.analysisStatus().running)
        return;
    if (! processor.transcriberModel().existsAsFile())
    {
        chooseModel (true); // 採譜モデルがまだ無い。先に選んでもらい、続けてステムを選ぶ
        return;
    }
    chooser = std::make_unique<juce::FileChooser> (utf8 ("解析するドラムのステムを選ぶ"), juce::File(), stemPatterns);
    chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                          [this] (const juce::FileChooser& fc)
                          {
                              const auto file = fc.getResult();
                              if (file != juce::File())
                                  analyze (file);
                          });
}

void DrumSamplerAudioProcessorEditor::chooseModel (bool thenChooseStem)
{
    const auto current = processor.transcriberModel();
    chooser = std::make_unique<juce::FileChooser> (utf8 ("採譜モデル（.onnx。同じ名前の .json が隣に要る）を選ぶ"),
                                                   current != juce::File() ? current.getParentDirectory() : juce::File(), "*.onnx");
    chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                          [this, thenChooseStem] (const juce::FileChooser& fc)
                          {
                              const auto file = fc.getResult();
                              if (file == juce::File())
                                  return;
                              processor.setTranscriberModel (file);
                              if (! file.withFileExtension (".json").existsAsFile())
                                  showMessage (utf8 ("採譜モデルと同じ名前の .json が隣に無い: ") + file.withFileExtension (".json").getFullPathName());
                              else if (thenChooseStem)
                              {
                                  // この呼び出しが戻ってから、次の選ぶ窓を開く（いまの窓の処理の中で、窓そのものを作り直さない）。
                                  // SafePointer は、ラムダの外で作る（入れ子のラムダの取り込みの中の this を、MSVC は外側のラムダと読む）
                                  const juce::Component::SafePointer<DrumSamplerAudioProcessorEditor> safe (this);
                                  juce::MessageManager::callAsync ([safe]
                                  {
                                      if (safe != nullptr)
                                          safe->chooseStem();
                                  });
                              }
                              else
                              {
                                  showMessage ({});
                              }
                          });
}

void DrumSamplerAudioProcessorEditor::chooseKit()
{
    chooser = std::make_unique<juce::FileChooser> (utf8 ("kit.json を選ぶ"), processor.currentKitFile().getParentDirectory(), "*.json");
    chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                          [this] (const juce::FileChooser& fc)
                          {
                              const auto file = fc.getResult();
                              if (file != juce::File())
                                  loadKit (file);
                          });
}

void DrumSamplerAudioProcessorEditor::analyze (const juce::File& stem)
{
    juce::String error;
    if (processor.startAnalysis (stem, error))
        showMessage ({});
    else
        showMessage (utf8 ("解析を始められない: ") + error);
}

void DrumSamplerAudioProcessorEditor::loadKit (const juce::File& kitJson)
{
    juce::String error;
    if (! processor.loadKit (kitJson, error))
    {
        showMessage (utf8 ("読み込み失敗: ") + error);
        return;
    }
    // キットのフォルダに、保存したミックス（mix.json）があれば、それで始める（解析したばかりのキットには無い）
    if (processor.loadMixFromKit (error))
        showMessage (utf8 ("キットと、キットに保存したミックス（mix.json）を読んだ"));
    else
        showMessage (error.isNotEmpty() ? utf8 ("キットは読んだが、ミックスは読めない: ") + error : juce::String());
}

void DrumSamplerAudioProcessorEditor::showMessage (const juce::String& text)
{
    localMessage = text;
    refresh();
}

bool DrumSamplerAudioProcessorEditor::isInterestedInFileDrag (const juce::StringArray& files)
{
    if (files.size() != 1)
        return false;
    const juce::File file (files[0]);
    return isStemFile (file) || file.hasFileExtension ("json;onnx");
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
    if (files.size() != 1)
        return;
    const juce::File file (files[0]);
    if (file.hasFileExtension ("json"))
    {
        loadKit (file);
    }
    else if (file.hasFileExtension ("onnx"))
    {
        processor.setTranscriberModel (file);
        showMessage (file.withFileExtension (".json").existsAsFile()
                         ? juce::String()
                         : utf8 ("採譜モデルと同じ名前の .json が隣に無い: ") + file.withFileExtension (".json").getFullPathName());
    }
    else if (isStemFile (file))
    {
        if (processor.transcriberModel().existsAsFile())
            analyze (file);
        else
            showMessage (utf8 ("先に採譜モデル（.onnx）を選ぶ（「選ぶ…」を押すか、.onnx をこの画面に落とす）"));
    }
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
    mixerPanel.refresh(); // 変わっていなければ、何もしない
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
    analyzeButton.setEnabled (! status.running);
    modelButton.setEnabled (! status.running);
    messageLabel.setText (localMessage.isNotEmpty() ? localMessage : processor.analysisMessage(), juce::dontSendNotification);

    const auto model = processor.transcriberModel();
    juce::String modelText = utf8 ("採譜モデル: ");
    if (model == juce::File())
        modelText << utf8 ("（選んでいない）");
    else if (! model.existsAsFile())
        modelText << utf8 ("（無い）") << model.getFullPathName();
    else
        modelText << model.getFileName();
    modelLabel.setText (modelText, juce::dontSendNotification);
    modelLabel.setTooltip (model.getFullPathName());

    juce::String text;
    if (const auto missing = processor.missingKitPath(); missing.isNotEmpty())
        text << utf8 ("プロジェクトのキットが見つからない（仮の音で鳴らしている）: ") << missing << "\n"
             << utf8 ("フォルダを元の場所に戻してプロジェクトを開き直すか、「kit.json を読む」で選び直す\n\n");
    if (auto kit = processor.currentKit())
    {
        const auto file = processor.currentKitFile();
        text << utf8 ("キット: ") << kit->name() << "\n";
        for (const auto& part : kit->parts())
            text << "  MIDI " << part.midiNote << "  " << part.cls << "  " << (int) part.samples.size() << utf8 (" 音  強さ 1～127 = ")
                 << juce::String (part.levelLoDb, 1) << utf8 (" ～ ") << juce::String (part.levelHiDb, 1) << " dB"
                 << (part.choke ? utf8 ("  チョーク") : juce::String()) << "\n";
        if (file != juce::File())
            text << "\n" << file.getParentDirectory().getFullPathName() << "\n";
    }
    kitInfo.setText (text, juce::dontSendNotification);
    folderButton.setEnabled (processor.currentKitFile() != juce::File());
}

void DrumSamplerAudioProcessorEditor::paint (juce::Graphics& g)
{
    g.fillAll (getLookAndFeel().findColour (juce::ResizableWindow::backgroundColourId));
    g.setColour (juce::Colours::white);
    g.setFont (juce::FontOptions (16.0f));
    g.drawText ("DrumSamplerPlugin (Phase 1)", getLocalBounds().removeFromTop (30), juce::Justification::centred);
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
    auto area = getLocalBounds().reduced (16);
    area.removeFromTop (24);
    mixerPanel.setBounds (area.removeFromBottom (340));
    area.removeFromBottom (10);
    auto right = area.removeFromRight (120);
    gainLabel.setBounds (right.removeFromTop (20));
    gainSlider.setBounds (right.removeFromTop (110));
    area.removeFromRight (12);

    auto buttons = area.removeFromTop (28);
    analyzeButton.setBounds (buttons.removeFromLeft (140));
    buttons.removeFromLeft (8);
    loadButton.setBounds (buttons.removeFromLeft (130));
    buttons.removeFromLeft (8);
    builtInButton.setBounds (buttons.removeFromLeft (120));
    area.removeFromTop (8);

    auto modelRow = area.removeFromTop (24);
    modelButton.setBounds (modelRow.removeFromRight (70));
    modelRow.removeFromRight (8);
    modelLabel.setBounds (modelRow);
    area.removeFromTop (8);

    // 進み具合（解析の途中）か、知らせ（それ以外）。同じ場所に出す
    auto statusArea = area.removeFromTop (54);
    messageLabel.setBounds (statusArea);
    auto progressRow = statusArea.removeFromTop (24);
    cancelButton.setBounds (progressRow.removeFromRight (70));
    progressRow.removeFromRight (8);
    progressBar.setBounds (progressRow);
    area.removeFromTop (8);

    auto bottom = area.removeFromBottom (26);
    folderButton.setBounds (bottom.removeFromLeft (190));
    area.removeFromBottom (6);
    kitInfo.setBounds (area);
}
