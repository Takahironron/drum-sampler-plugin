#pragma once

#include <juce_audio_utils/juce_audio_utils.h>

#include "AnalysisJob.h"
#include "KitModel.h"
#include "SampleEngine.h"

// Phase 1: ドラムのステムを解析してキットを作り（裏のスレッド。AnalysisJob）、MIDI で鳴らす。
// kit.json（Python の解析や、前の解析が作ったキット）を読むこともできる。
class DrumSamplerAudioProcessor final : public juce::AudioProcessor
{
public:
    DrumSamplerAudioProcessor();
    ~DrumSamplerAudioProcessor() override;

    void prepareToPlay (double sampleRate, int samplesPerBlock) override;
    void releaseResources() override {}
    bool isBusesLayoutSupported (const BusesLayout& layouts) const override;
    using AudioProcessor::processBlock;
    void processBlock (juce::AudioBuffer<float>&, juce::MidiBuffer&) override;

    juce::AudioProcessorEditor* createEditor() override;
    bool hasEditor() const override { return true; }

    const juce::String getName() const override { return JucePlugin_Name; }
    bool acceptsMidi() const override { return true; }
    bool producesMidi() const override { return false; }
    bool isMidiEffect() const override { return false; }
    double getTailLengthSeconds() const override { return 2.0; }

    int getNumPrograms() override { return 1; }
    int getCurrentProgram() override { return 0; }
    void setCurrentProgram (int) override {}
    const juce::String getProgramName (int) override { return {}; }
    void changeProgramName (int, const juce::String&) override {}

    void getStateInformation (juce::MemoryBlock& destData) override;
    void setStateInformation (const void* data, int sizeInBytes) override;

    juce::AudioProcessorValueTreeState& getState() { return state; }

    // メッセージスレッドから。kit.json を読んでエンジンに渡す。失敗したら false と理由
    bool loadKit (const juce::File& kitJson, juce::String& error);
    void useBuiltInKit();
    std::shared_ptr<const kit::KitModel> currentKit() const { return kitForDisplay; }
    juce::File currentKitFile() const { return kitFile; }

    // ---- 解析（ステム → キット）。どれもメッセージスレッドから ----

    /** 採譜モデル（.onnx。同じ名前の .json が隣に要る）。利用者ごとの設定ファイルに覚える。選んでいなければ空の File。 */
    juce::File transcriberModel();
    void setTranscriberModel (const juce::File& onnx);

    /** 解析の結果を置くフォルダ（書類フォルダの DrumSamplerPlugin/Kits）。解析ごとに、この下にフォルダを作る。 */
    static juce::File kitsFolder();

    /** ステムの解析を裏のスレッドで始める。終わると、できたキットを読み込む。始められなければ false と理由。 */
    bool startAnalysis (const juce::File& stem, juce::String& error);
    /** 採譜モデルと出力フォルダを指定して始める（確認用のプログラムから。設定ファイルを見ない）。 */
    bool startAnalysis (const juce::File& stem, const juce::File& model, const juce::File& outputDir, juce::String& error);
    void cancelAnalysis() { analysisJob.cancel(); }
    drum::AnalysisJob::Status analysisStatus() const noexcept { return analysisJob.status(); }

    /** 直近の解析の結果を 1〜2 行で（成功のまとめ、失敗の理由、中止）。まだ解析していなければ空。 */
    juce::String analysisMessage() const { return lastAnalysisMessage; }
    /** 直近の解析が成功したときの、結果のフォルダ（kit.json、hits.mid、analysis.json）。無ければ空の File。 */
    juce::File analysisFolder() const { return lastAnalysisFolder; }

    /** キットか解析の結果が変わるたびに増える（画面が、描き直すかどうかを決めるのに使う）。 */
    int revision() const noexcept { return revisionCounter.load(); }

private:
    static juce::AudioProcessorValueTreeState::ParameterLayout createLayout();
    void updateLatency();
    void analysisFinished (const drum::StemAnalysisResult& result);
    juce::PropertiesFile& settings();

    juce::AudioProcessorValueTreeState state;
    std::atomic<float>* gainParam = nullptr;

    kit::SampleEngine engine;
    std::shared_ptr<const kit::KitModel> kitForDisplay; // メッセージスレッドが持つ参照（表示と解放の責任）
    std::shared_ptr<const kit::KitModel> previousKit;   // 差し替え後も音を鳴らすスレッドが使い終わるまで保持
    juce::File kitFile;
    double currentSampleRate = 44100.0;

    std::unique_ptr<juce::PropertiesFile> settingsFile; // 利用者ごとの設定（採譜モデルの場所）。最初に使うときに開く
    juce::String lastAnalysisMessage;
    juce::File lastAnalysisFolder;
    std::atomic<int> revisionCounter { 0 };
    drum::AnalysisJob analysisJob; // 最後に置く（先に壊れる。壊すときに、裏のスレッドが止まるのを待つ）

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (DrumSamplerAudioProcessor)
};
