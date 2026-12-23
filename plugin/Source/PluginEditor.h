#pragma once

#include "AnalysisPage.h"
#include "KitPage.h"
#include "MixerPanel.h"
#include "PluginProcessor.h"

#include <array>
#include <memory>

// Phase 1 段階 4 の画面（UI の最小版。計画書 5 章）。
//
// 上の段（どのタブでも、いつも見える）: タブ（① 解析 ② キット ③ ミックス）、プレビューの再生・停止と位置、
// 「元のステム／再現」の A/B ボタン、全体の音量。
// その下（これも、いつも見える）: 知らせ（1〜2 行）か、解析の進み具合と「中止」。
// 残り: 選んだタブの画面（AnalysisPage、KitPage、MixerPanel）。作業の順に並べてある（解析 → キット → ミックス。④ 展開は Phase 3）。
// どの画面も、詳細欄は右の 1 か所だけで、浮き窓は作らない。
class DrumSamplerAudioProcessorEditor final : public juce::AudioProcessorEditor,
                                              public juce::FileDragAndDropTarget,
                                              private juce::Timer
{
public:
    enum Page
    {
        analysisPageIndex = 0,
        kitPageIndex = 1,
        mixPageIndex = 2,
        numPages = 3,
    };

    explicit DrumSamplerAudioProcessorEditor (DrumSamplerAudioProcessor&);
    ~DrumSamplerAudioProcessorEditor() override;

    void paint (juce::Graphics&) override;
    void paintOverChildren (juce::Graphics&) override;
    void resized() override;

    /** タブを切り替える（0 = 解析、1 = キット、2 = ミックス）。開いていたタブは、プロセッサーが覚えている（画面を開き直したとき）。 */
    void showPage (int newPage);
    int currentPage() const noexcept { return page; }

    // 音声ファイル（ステム）、kit.json、採譜モデル（.onnx）を画面に落とせる（どのタブでも）
    bool isInterestedInFileDrag (const juce::StringArray& files) override;
    void fileDragEnter (const juce::StringArray& files, int x, int y) override;
    void fileDragExit (const juce::StringArray& files) override;
    void filesDropped (const juce::StringArray& files, int x, int y) override;

private:
    void timerCallback() override;
    void refresh();
    void refreshPage();
    void updateTransport();
    void showMessage (const juce::String& text);

    DrumSamplerAudioProcessor& processor;

    // 上の段
    std::array<juce::TextButton, numPages> tabButtons;
    std::unique_ptr<juce::Button> playButton;
    juce::Label positionLabel;
    juce::TextButton stemButton, kitButton; // A（元のステム）と B（再現）
    juce::Slider gainSlider;
    juce::Label gainLabel;
    std::unique_ptr<juce::AudioProcessorValueTreeState::SliderAttachment> gainAttachment;

    // 知らせと、解析の進み具合
    juce::Label messageLabel;
    juce::TextButton cancelButton;
    double progressValue = 0.0;
    juce::ProgressBar progressBar { progressValue };

    // タブの中身（どれも、この画面の直接の子）
    drum::AnalysisPage analysisPage;
    drum::KitPage kitPage;
    drum::MixerPanel mixerPanel;

    juce::TooltipWindow tooltipWindow { this }; // ボタンの説明（マウスを乗せると出る）
    juce::String localMessage; // 画面の操作で出た知らせ（読み込みの失敗など）。解析の結果より後なら、こちらを出す
    int page = analysisPageIndex;
    int seenRevision = -1;
    bool wasRunning = false;
    bool dragHighlight = false;

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (DrumSamplerAudioProcessorEditor)
};
