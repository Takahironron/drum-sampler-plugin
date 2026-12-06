#pragma once

#include <juce_audio_utils/juce_audio_utils.h>

#include "AnalysisJob.h"
#include "KitModel.h"
#include "MixParameters.h"
#include "Mixer.h"
#include "SampleEngine.h"

// Phase 1: ドラムのステムを解析してキットを作り（裏のスレッド。AnalysisJob）、MIDI で鳴らす。
// kit.json（Python の解析や、前の解析が作ったキット）を読むこともできる。
//
// 鳴った音は、種類（kick、snare、hihat、tom、cymbal）ごとのチャンネル（EQ → コンプ → 音量 → 定位。Mixer）を通って出る。
// 出力は 6 系統: メイン（ステレオ）と、種類ごとの個別の出力（Kick、Snare、HiHat、Tom、Cymbal。既定では無効で、ホストが有効にする）。
// 種類を個別の出力に出すのは、「個別出力」のパラメータが入で、ホストがその出力を有効にしているときだけ。それ以外はメインに出す
// （出力を有効にしただけで、メインから音が消えることは無い）。全体の音量（gain）は、メインの出力にだけ掛かる。
//
// プロジェクトに保存するもの（getStateInformation）: 全部のパラメータ（ミキサーの設定を含む）と、キットの場所（kit.json のパス）。
// キットの音そのものは、キットのフォルダにある（プロジェクトには入れない。計画書 3.7 の「参照する方式」）。
class DrumSamplerAudioProcessor final : public juce::AudioProcessor,
                                        private juce::Timer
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
    /** 差し替える前のキットのうち、もうだれも使っていないもの（鳴っていた音が消えた後）を解放する。まだ解放できない数を返す。
        ふだんはタイマーが呼ぶ（0.5 秒ごと。音を鳴らすスレッドの中では解放しない）。 */
    int releaseUnusedKits() { return engine.releaseUnusedKits(); }
    juce::File currentKitFile() const { return kitFile; }
    /** プロジェクトが覚えていたキットが見つからなかったとき、その場所（仮の音で鳴らしている）。見つかっていれば空。 */
    juce::String missingKitPath() const { return missingKit; }

    // ---- ミックス（種類ごとの音量・定位・EQ・コンプ）。どれもメッセージスレッドから ----

    /** いまのキットのフォルダの、ミックスの設定のファイル（mix.json）。仮の音のキットなら空の File。 */
    juce::File kitMixFile() const;
    /** いまのミックスを、キットのフォルダの mix.json に書く（別のプロジェクトでそのキットを開いたときに、同じ設定で始められる）。 */
    bool saveMixToKit (juce::String& error);
    /** キットのフォルダの mix.json を読んで、パラメータに書く。mix.json が無ければ false で、error は空。読めなければ false と理由。 */
    bool loadMixFromKit (juce::String& error);
    /** ホストが、その種類の個別の出力を有効にしているか（無効なら、「個別出力」を入にしてもメインに出る）。 */
    bool separateOutputEnabled (int strip) const;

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
    void installBuiltInKit();
    void timerCallback() override;
    void updateLatency();
    void analysisFinished (const drum::StemAnalysisResult& result);
    juce::PropertiesFile& settings();
    float masterGainNow() const noexcept;
    kit::Mixer::Destination busDestination (juce::AudioBuffer<float>& buffer, int bus) const noexcept;
    void pushMixSettings (juce::AudioBuffer<float>* buffer) noexcept;

    juce::AudioProcessorValueTreeState state;
    std::atomic<float>* gainParam = nullptr;
    std::array<drum::mix::StripParameters, kit::numStrips> stripParams;

    kit::SampleEngine engine;
    kit::Mixer mixer;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> masterGain { 1.0f };
    std::shared_ptr<const kit::KitModel> kitForDisplay; // メッセージスレッドが持つ参照（表示用）。差し替える前のキットは、エンジンが、
                                                        // 鳴っている音が使い終わるまで生かしておく（SampleEngine.h の「キットの寿命」）
    double builtInKitRate = 0.0;                        // 仮の音のキットを作ったときのサンプリング周波数
    juce::File kitFile;
    juce::String missingKit;
    double currentSampleRate = 44100.0;

    std::unique_ptr<juce::PropertiesFile> settingsFile; // 利用者ごとの設定（採譜モデルの場所）。最初に使うときに開く
    juce::String lastAnalysisMessage;
    juce::File lastAnalysisFolder;
    std::atomic<int> revisionCounter { 0 };
    drum::AnalysisJob analysisJob; // 最後に置く（先に壊れる。壊すときに、裏のスレッドが止まるのを待つ）

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (DrumSamplerAudioProcessor)
};
