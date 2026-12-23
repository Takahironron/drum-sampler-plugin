#pragma once

#include "HitLaneView.h"
#include "PluginProcessor.h"

#include <functional>
#include <memory>

namespace drum
{
    /** ① 解析の画面（計画書 5 章）: ステムを解析する（か、キットを読む）→ 結果の打点を見る → 採譜を直す → MIDI で DAW に渡す。

        上: ステムを解析、kit.json を読む、仮の音に戻す、キットのフォルダを開く、採譜モデル。
        左: 元のステムの波形と、種類ごとの打点のレーン（HitLaneView）。
        右（詳細欄。1 か所だけ）: 選んだ打の種類・時刻・強さ、消す、元に戻す・やり直す・解析の結果に戻す、MIDI の書き出し。

        解析の進み具合と「中止」、知らせ（1〜2 行）は、どのタブでも見える所（PluginEditor）に出す。ここは、知らせを `onMessage` で渡す。 */
    class AnalysisPage final : public juce::Component
    {
    public:
        explicit AnalysisPage (DrumSamplerAudioProcessor&);
        ~AnalysisPage() override;

        void paint (juce::Graphics&) override;
        void resized() override;

        /** プロセッサーの中身に合わせて、表示を直す（画面のタイマーから。変わっていなければ、ほとんど何もしない）。 */
        void refresh();
        /** プレビューの再生の位置。 */
        void setPlayhead (double seconds, bool playing) { timeline.setPlayhead (seconds, playing); }

        /** 画面に落とせるファイルか（音声 = ステム、.json = キット、.onnx = 採譜モデル）。 */
        static bool acceptsFile (const juce::File& file);
        /** 画面に落とされたファイル（PluginEditor が、どのタブを開いていても、ここへ渡す）。 */
        void fileDropped (const juce::File& file);

        /** 知らせ（読み込みの失敗、書き出した場所など）。空の文字列は「知らせを消す」。 */
        std::function<void (const juce::String&)> onMessage;

        /** いまの打点を、その場所に MIDI ファイルで書く（「MIDI を保存…」で場所を選んだ後。結果は知らせに出す）。 */
        bool saveMidi (const juce::File& file);

        /** 打点のレーン（確認用のプログラムからも使う）。 */
        HitLaneView& hitLanes() noexcept { return timeline; }

    private:
        class MidiDragBox;

        void chooseStemToAnalyze();
        void chooseKit();
        void chooseModel (bool thenChooseStem);
        void chooseStemForPreview();
        void chooseMidiFile();
        void analyze (const juce::File& stem);
        void loadKit (const juce::File& kitJson);
        void message (const juce::String& text);
        void auditionSelected();
        void editHistory (const std::function<void (Transcription&)>& edit);
        void updateTop();
        void updateDetail();
        void updateTempo();

        DrumSamplerAudioProcessor& processor;

        // 上の段
        juce::TextButton analyzeButton, loadButton, builtInButton, folderButton, modelButton;
        juce::Label modelLabel;
        // ステムの段
        juce::Label stemLabel;
        juce::TextButton stemButton, zoomOutButton, zoomInButton, zoomAllButton;

        HitLaneView timeline;

        // 詳細欄
        juce::Rectangle<int> detailArea;
        juce::Label summaryLabel, hitTitle, hintLabel, classLabel, timeLabel, velocityLabel, timeUnitLabel;
        juce::ComboBox classBox;
        juce::Label timeEdit;
        juce::Slider velocitySlider;
        juce::TextButton deleteButton, undoButton, redoButton, revertButton, saveMidiButton;
        juce::Label historyTitle, midiTitle, tempoLabel;
        std::unique_ptr<MidiDragBox> midiDragBox;

        std::unique_ptr<juce::FileChooser> chooser;
        int seenRevision = -1;
        bool seenRunning = false;
        double seenTempo = -1.0;
        bool velocityDragging = false;

        JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (AnalysisPage)
    };
}
