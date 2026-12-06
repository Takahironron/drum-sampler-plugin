#pragma once

#include <juce_audio_utils/juce_audio_utils.h>

#include "AnalysisJob.h"
#include "KitModel.h"
#include "MixParameters.h"
#include "Mixer.h"
#include "Preview.h"
#include "SampleEngine.h"
#include "StemAudio.h"
#include "Transcription.h"

#include <array>
#include <atomic>
#include <functional>
#include <memory>

// Phase 1: ドラムのステムを解析してキットを作り（裏のスレッド。AnalysisJob）、MIDI で鳴らす。
// kit.json（Python の解析や、前の解析が作ったキット）を読むこともできる。
//
// 鳴った音は、種類（kick、snare、hihat、tom、cymbal）ごとのチャンネル（EQ → コンプ → 音量 → 定位。Mixer）を通って出る。
// 出力は 6 系統: メイン（ステレオ）と、種類ごとの個別の出力（Kick、Snare、HiHat、Tom、Cymbal。既定では無効で、ホストが有効にする）。
// 種類を個別の出力に出すのは、「個別出力」のパラメータが入で、ホストがその出力を有効にしているときだけ。それ以外はメインに出す
// （出力を有効にしただけで、メインから音が消えることは無い）。全体の音量（gain）は、メインの出力にだけ掛かる。
//
// 段階 4: プラグインの中の再生（プレビュー。Preview）で、「元のステム／再現」を同じ位置で聞き比べる。再現は、採譜の結果の打点
// （Transcription。画面で直せる）でキットを鳴らした音。直した打点は、MIDI ファイルに書いて DAW に渡す。
//
// プロジェクトに保存するもの（getStateInformation）: 全部のパラメータ（ミキサーの設定を含む）、キットの場所（kit.json のパス）、
// 元のステムの場所、打点（直したもの）。キットとステムの音そのものは、元の場所にある（プロジェクトには入れない。計画書 3.7 の
// 「参照する方式」）。
class DrumSamplerAudioProcessor final : public juce::AudioProcessor,
                                        private juce::Timer,
                                        private juce::AsyncUpdater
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

    // メッセージスレッドから。kit.json を読んでエンジンに渡す。失敗したら false と理由。
    // キットのフォルダに、打点（hits.mid）と元のステムの場所（source.json）があれば、それも読む。プレビューは止めて、頭に戻す
    bool loadKit (const juce::File& kitJson, juce::String& error);
    // 仮の音に戻す（打点と元のステムも、無しにする）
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

    /** キット、解析の結果、打点、元のステムが変わるたびに増える（画面が、描き直すかどうかを決めるのに使う）。 */
    int revision() const noexcept { return revisionCounter.load(); }

    // ---- プレビュー（元のステム／再現の聞き比べ。Preview.h）。どれもメッセージスレッドから ----

    void setPreviewPlaying (bool shouldPlay);
    bool previewPlaying() const noexcept { return preview.isPlaying(); }
    void setPreviewSource (drum::PreviewSource source) noexcept { preview.setSource (source); }
    drum::PreviewSource previewSource() const noexcept { return preview.source(); }
    void seekPreview (double seconds) noexcept { preview.seek (seconds); }
    double previewPosition() const noexcept { return preview.position(); }
    /** プレビューの長さ（秒）: ステムの長さ。ステムが無ければ、最後の打の 2 秒後。どちらも無ければ 0。 */
    double previewLength() const;

    /** 元のステム（A）の場所（覚えているもの。無ければ空の File）。 */
    juce::File stemFile() const { return stemPath; }
    /** 元のステムの音（読み込めていれば。画面の波形にも使う）。 */
    std::shared_ptr<const drum::StemAudio> stemAudio() const { return stemForDisplay; }
    /** 元のステムを、裏で読んでいる途中か。 */
    bool stemLoading() const noexcept;
    /** 元のステムを読めなかった理由（読めていれば空）。 */
    juce::String stemMessage() const { return stemError; }
    /** 元のステムを選び直す（キットのフォルダだけを持ってきたとき、ステムを動かしたとき）。空の File で「無し」にする。 */
    void setStemFile (const juce::File& file);

    // ---- 打点（採譜の結果と、その手直し。Transcription.h）。どれもメッセージスレッドから ----

    const drum::Transcription& transcription() const noexcept { return transcript; }
    /** 打点を直す: 渡した関数の中で Transcription を変える。終わると、プレビューと、保存する状態に反映する。 */
    void editHits (const std::function<void (drum::Transcription&)>& edit);
    /** ドラッグのように続く手直しを、履歴の 1 つにまとめる（begin から end までの editHits が、1 回の「元に戻す」で戻る）。 */
    void beginHitGesture();
    void endHitGesture();

    /** 画面からの試し打ち（次のブロックの頭で鳴る）。 */
    void audition (int midiNote, int velocity) noexcept;

    // ---- MIDI の書き出し ----

    /** ホストのテンポ（BPM）。ホストが知らせてこなければ 0。 */
    double hostTempo() const noexcept { return hostBpm.load(); }
    /** 書き出しに使うテンポ: ホストのテンポ。分からなければ 120。 */
    double exportTempo() const noexcept;
    /** いまの打点を、標準 MIDI ファイルに書く（チャンネル 10、GM ドラムマップ。時刻は、`exportTempo` のテンポで拍に直す:
        そのテンポのプロジェクトに置くと、打点の時刻が、ステムの先頭からの秒と重なる）。 */
    bool exportMidi (const juce::File& file, juce::String& error);
    /** DAW へドラッグして渡すための MIDI ファイルを書いて、その場所を返す（キットのフォルダ。仮の音のキットのときと、
        キットのフォルダに書けないときは、一時フォルダ）。書けなければ空の File と理由。 */
    juce::File exportMidiForDrag (juce::String& error);

    // ---- 画面 ----

    /** 画面が覚えておくこと（画面を閉じて開き直しても、同じ所から続けられるように）。メッセージスレッドから。プロジェクトには
        保存しない。 */
    struct UiMemory
    {
        int page = 0;            // 開いているタブ（0 = 解析、1 = キット、2 = ミックス）
        double viewStart = 0.0;  // 打点のレーンの、見えている範囲（秒）。viewLength が 0 以下なら、全体
        double viewLength = 0.0;
        int selectedPart = 0;    // キットの画面で選んでいる種類（0 = キック … 4 = シンバル）
    };
    UiMemory uiMemory;

private:
    struct RestoredState
    {
        juce::String kitPath, stemPath;
        bool hasHits = false;
        drum::HitList hits;
    };

    static juce::AudioProcessorValueTreeState::ParameterLayout createLayout();
    void installBuiltInKit();
    bool loadKitModel (const juce::File& kitJson, juce::String& error);
    void timerCallback() override;
    void handleAsyncUpdate() override;
    void updateLatency();
    void analysisFinished (const drum::StemAnalysisResult& result);
    void stemLoaded (std::shared_ptr<const drum::StemAudio> audio, const juce::String& error);
    void applyRestoredState (const RestoredState& restored);
    void hitsChanged (bool byUser);
    void rewindPreview();
    drum::HitList readKitHits() const;
    juce::PropertiesFile& settings();
    float masterGainNow() const noexcept;
    kit::Mixer::Destination busDestination (juce::AudioBuffer<float>& buffer, int bus) const noexcept;
    void pushMixSettings (juce::AudioBuffer<float>* buffer) noexcept;

    juce::AudioProcessorValueTreeState state;
    std::atomic<float>* gainParam = nullptr;
    std::array<drum::mix::StripParameters, kit::numStrips> stripParams;

    kit::SampleEngine engine;
    kit::Mixer mixer;
    drum::Preview preview;
    juce::SmoothedValue<float, juce::ValueSmoothingTypes::Linear> masterGain { 1.0f };
    std::shared_ptr<const kit::KitModel> kitForDisplay; // メッセージスレッドが持つ参照（表示用）。差し替える前のキットは、エンジンが、
                                                        // 鳴っている音が使い終わるまで生かしておく（SampleEngine.h の「キットの寿命」）
    double builtInKitRate = 0.0;                        // 仮の音のキットを作ったときのサンプリング周波数
    juce::File kitFile;
    juce::String missingKit;
    double currentSampleRate = 44100.0;

    // 打点（メッセージスレッドが持つ）
    drum::Transcription transcript;
    bool hitGestureOpen = false, hitGestureChanged = false;
    std::unique_ptr<drum::Transcription::Gesture> hitGesture;

    // 保存のとき（getStateInformation は、ホストによっては別のスレッドから呼ばれる）に読む写し。stateLock で守る。
    // パラメータ以外で保存するもの（キットの場所、元のステムの場所、打点）は、状態の木（state.state）には置かず、ここに置く
    juce::CriticalSection stateLock;
    juce::String kitPathForState, stemPathForState; // kitFile と違って、見つからなかったキットの場所も覚えている
    std::shared_ptr<const drum::HitList> hitsForState;
    std::unique_ptr<RestoredState> pendingRestore; // メッセージスレッド以外から状態を渡されたとき、メッセージスレッドで反映するまで

    // 元のステム
    juce::File stemPath;                                    // 覚えている場所（プロジェクトに保存する）
    std::shared_ptr<const drum::StemAudio> stemForDisplay;  // プレビューに渡してある音
    std::shared_ptr<const drum::StemAudio> preloadedStem;   // 解析の途中に先に読んでおいた、次のステム（解析が終わるまで）
    juce::String stemError;

    // 画面からの試し打ち（メッセージスレッド → 音を鳴らすスレッド）
    struct Audition
    {
        juce::uint32 milliseconds = 0;
        juce::uint8 note = 0, velocity = 0;
    };
    juce::AbstractFifo auditionFifo { 64 };
    std::array<Audition, 64> auditions;

    std::atomic<double> hostBpm { 0.0 };

    std::unique_ptr<juce::PropertiesFile> settingsFile; // 利用者ごとの設定（採譜モデルの場所）。最初に使うときに開く
    juce::String lastAnalysisMessage;
    juce::File lastAnalysisFolder;
    std::atomic<int> revisionCounter { 0 };
    drum::StemLoader stemLoader;   // 後ろに置く（先に壊れる。壊すときに、裏のスレッドが止まるのを待つ）
    drum::AnalysisJob analysisJob; // 最後に置く

    JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (DrumSamplerAudioProcessor)
};
