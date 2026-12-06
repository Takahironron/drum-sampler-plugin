#pragma once

#include "MixerPanel.h"
#include "PluginProcessor.h"

// Phase 1 の最小の画面。
// 上（段階 2）: ステムを選ぶ（か、画面に落とす）と裏で解析が走り、進み具合が出て、途中で止められる。終わると、できたキットが
// 読み込まれて MIDI で鳴る。
// 下（段階 3）: ミキサー（MixerPanel。種類ごとの音量・定位・ミュート・ソロ・EQ・コンプ・個別出力）。
// 画面の作り込み（4 画面、A/B ボタン、採譜の修正）は段階 4。
class DrumSamplerAudioProcessorEditor final : public juce::AudioProcessorEditor,
                                              public juce::FileDragAndDropTarget,
                                              private juce::Timer
{
public:
    explicit DrumSamplerAudioProcessorEditor (DrumSamplerAudioProcessor&);
    ~DrumSamplerAudioProcessorEditor() override = default;

    void paint (juce::Graphics&) override;
    void paintOverChildren (juce::Graphics&) override;
    void resized() override;

    // 音声ファイル（ステム）、kit.json、採譜モデル（.onnx）を画面に落とせる
    bool isInterestedInFileDrag (const juce::StringArray& files) override;
    void fileDragEnter (const juce::StringArray& files, int x, int y) override;
    void fileDragExit (const juce::StringArray& files) override;
    void filesDropped (const juce::StringArray& files, int x, int y) override;

private:
    void timerCallback() override;
    void chooseStem();
    void chooseKit();
    void chooseModel (bool thenChooseStem);
    void analyze (const juce::File& stem);
    void loadKit (const juce::File& kitJson);
    void refresh();
    void showMessage (const juce::String& text);

    DrumSamplerAudioProcessor& processor;
    juce::Slider gainSlider;
    juce::Label gainLabel;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> gainAttachment;
    juce::TextButton analyzeButton, loadButton, builtInButton, modelButton, cancelButton, folderButton;
    juce::Label modelLabel, messageLabel, kitInfo;
    drum::MixerPanel mixerPanel;
    double progressValue = 0.0;
    juce::ProgressBar progressBar { progressValue };
    std::unique_ptr<juce::FileChooser> chooser;
    juce::TooltipWindow tooltipWindow { this }; // ボタンの説明（マウスを乗せると出る）
    juce::String localMessage; // 画面の操作で出た知らせ（読み込みの失敗など）。解析の結果より後なら、こちらを出す
    int seenRevision = -1;
    bool wasRunning = false;
    bool dragHighlight = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (DrumSamplerAudioProcessorEditor)
};
