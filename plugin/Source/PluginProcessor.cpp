#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "Text.h"

#include <cmath>

using drum::utf8;

DrumSamplerAudioProcessor::DrumSamplerAudioProcessor()
    // 出力: メインと、種類ごとの個別の出力（並びは種類の番号の順。既定では無効で、使うときにホストが有効にする）
    : AudioProcessor (BusesProperties()
                          .withOutput ("Main", juce::AudioChannelSet::stereo(), true)
                          .withOutput ("Kick", juce::AudioChannelSet::stereo(), false)
                          .withOutput ("Snare", juce::AudioChannelSet::stereo(), false)
                          .withOutput ("HiHat", juce::AudioChannelSet::stereo(), false)
                          .withOutput ("Tom", juce::AudioChannelSet::stereo(), false)
                          .withOutput ("Cymbal", juce::AudioChannelSet::stereo(), false)),
      state (*this, nullptr, "STATE", createLayout())
{
    gainParam = state.getRawParameterValue ("gain");
    for (int s = 0; s < kit::numStrips; ++s)
        stripParams[(size_t) s] = drum::mix::attach (state, s);
    useBuiltInKit();
    analysisJob.onFinished = [this] (const drum::StemAnalysisResult& result) { analysisFinished (result); };
    startTimer (500); // 使い終わったキットの解放（timerCallback）
}

DrumSamplerAudioProcessor::~DrumSamplerAudioProcessor()
{
    stopTimer();
    // analysisJob が、裏のスレッドが止まるのを待ってから壊れる
}

void DrumSamplerAudioProcessor::timerCallback()
{
    // 差し替える前のキットは、鳴っていた音が消えるまでエンジンが生かしている。消えた後の解放は、ここで（メッセージスレッド）
    engine.releaseUnusedKits();
}

juce::AudioProcessorValueTreeState::ParameterLayout DrumSamplerAudioProcessor::createLayout()
{
    juce::AudioProcessorValueTreeState::ParameterLayout layout;
    layout.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "gain", 1 }, "Gain",
        juce::NormalisableRange<float> (-60.0f, 6.0f, 0.1f), 0.0f,
        juce::AudioParameterFloatAttributes().withLabel ("dB")));
    drum::mix::addParameters (layout); // 種類ごとの音量・定位・EQ・コンプ・個別出力
    return layout;
}

void DrumSamplerAudioProcessor::installBuiltInKit()
{
    // 仮の音（合成）を、いまのサンプリング周波数で作って鳴らす。プロジェクトに保存する状態（キットの場所）には触らない
    auto model = kit::KitModel::makeBuiltIn (currentSampleRate);
    builtInKitRate = currentSampleRate;
    kitForDisplay = model;
    kitFile = juce::File();
    engine.setKit (model);
    updateLatency();
    ++revisionCounter;
}

void DrumSamplerAudioProcessor::useBuiltInKit()
{
    // 利用者が仮の音を選んだ（か、仮の音で保存した状態を読んだ）: キットの場所を空にする
    installBuiltInKit();
    missingKit = {};
    state.state.setProperty ("kitPath", "", nullptr);
}

void DrumSamplerAudioProcessor::updateLatency()
{
    // キットの音は、立ち上がりの少し前（leadSeconds）から始まる。その長さを遅れとして伝えると、ホストが補正して、
    // 立ち上がりが MIDI の打点（と、並べて置いた元のステム）に重なる
    const auto model = kitForDisplay;
    setLatencySamples (model != nullptr ? (int) std::lround (model->leadSeconds() * currentSampleRate) : 0);
}

bool DrumSamplerAudioProcessor::loadKit (const juce::File& kitJson, juce::String& error)
{
    auto model = std::make_shared<kit::KitModel>();
    if (! model->loadFromJson (kitJson, error))
        return false;
    kitForDisplay = model;
    kitFile = kitJson;
    missingKit = {};
    engine.setKit (model);
    state.state.setProperty ("kitPath", kitJson.getFullPathName(), nullptr);
    updateLatency();
    ++revisionCounter;
    return true;
}

// ---- ミックス ----

juce::File DrumSamplerAudioProcessor::kitMixFile() const
{
    return kitFile != juce::File() ? kitFile.getSiblingFile ("mix.json") : juce::File();
}

bool DrumSamplerAudioProcessor::saveMixToKit (juce::String& error)
{
    const auto file = kitMixFile();
    if (file == juce::File())
    {
        error = utf8 ("仮の音のキットには、保存する場所が無い（ステムを解析するか、kit.json を読んでから）");
        return false;
    }
    if (! kit::saveMixFile (file, drum::mix::readMix (state), error))
        return false;
    ++revisionCounter;
    return true;
}

bool DrumSamplerAudioProcessor::loadMixFromKit (juce::String& error)
{
    error = {};
    const auto file = kitMixFile();
    if (file == juce::File() || ! file.existsAsFile())
        return false;
    kit::MixSettings mix;
    if (! kit::loadMixFile (file, mix, error))
        return false;
    drum::mix::applyMix (state, mix);
    ++revisionCounter;
    return true;
}

bool DrumSamplerAudioProcessor::separateOutputEnabled (int strip) const
{
    const auto* bus = getBus (false, 1 + strip);
    return bus != nullptr && bus->isEnabled();
}

// ---- 解析（ステム → キット） ----

juce::PropertiesFile& DrumSamplerAudioProcessor::settings()
{
    if (settingsFile == nullptr)
    {
        // Windows: %APPDATA%\DrumSamplerPlugin\DrumSamplerPlugin.settings、macOS: ~/Library/Application Support/DrumSamplerPlugin/、
        // Linux: ~/.config/DrumSamplerPlugin/（JUCE の既定は、ホームの直下にフォルダを作る）
        juce::PropertiesFile::Options options;
        options.applicationName = "DrumSamplerPlugin";
        options.filenameSuffix = ".settings";
       #if JUCE_LINUX || JUCE_BSD
        options.folderName = "~/.config/DrumSamplerPlugin";
       #else
        options.folderName = "DrumSamplerPlugin";
       #endif
        options.osxLibrarySubFolder = "Application Support";
        options.millisecondsBeforeSaving = -1; // 変えたときに自分で保存する（タイマーを使わない）
        settingsFile = std::make_unique<juce::PropertiesFile> (options);
    }
    return *settingsFile;
}

juce::File DrumSamplerAudioProcessor::transcriberModel()
{
    auto path = settings().getValue ("transcriberModel");
    if (path.isEmpty())
    {
        // ほかのプラグイン（同じ曲の別のトラックなど）が、このプラグインを開いた後で選んだかもしれない。設定ファイルを読み直す
        settings().reload();
        path = settings().getValue ("transcriberModel");
    }
    return path.isNotEmpty() && juce::File::isAbsolutePath (path) ? juce::File (path) : juce::File();
}

void DrumSamplerAudioProcessor::setTranscriberModel (const juce::File& onnx)
{
    settings().setValue ("transcriberModel", onnx.getFullPathName());
    settings().saveIfNeeded();
    ++revisionCounter;
}

juce::File DrumSamplerAudioProcessor::kitsFolder()
{
    return juce::File::getSpecialLocation (juce::File::userDocumentsDirectory).getChildFile ("DrumSamplerPlugin").getChildFile ("Kits");
}

bool DrumSamplerAudioProcessor::startAnalysis (const juce::File& stem, juce::String& error)
{
    const auto model = transcriberModel();
    if (model == juce::File())
    {
        error = utf8 ("採譜モデル（.onnx）を先に選ぶ");
        return false;
    }
    // 結果のフォルダの名前: <ステムのあるフォルダ>_<ステムの名前>_<日時>（ステムの名前はどの曲も drums.wav のことがある）
    auto name = juce::File::createLegalFileName (stem.getParentDirectory().getFileName() + "_" + stem.getFileNameWithoutExtension());
    name = name.substring (0, 60).trim() + "_" + juce::Time::getCurrentTime().formatted ("%Y%m%d_%H%M%S");
    return startAnalysis (stem, model, kitsFolder().getChildFile (name), error);
}

bool DrumSamplerAudioProcessor::startAnalysis (const juce::File& stem, const juce::File& model, const juce::File& outputDir, juce::String& error)
{
    if (analysisJob.isRunning())
    {
        error = utf8 ("前の解析の途中（終わるのを待つか、中止する）");
        return false;
    }
    if (! stem.existsAsFile())
    {
        error = utf8 ("ステムのファイルが無い: ") + stem.getFullPathName();
        return false;
    }
    if (! model.existsAsFile())
    {
        error = utf8 ("採譜モデル（.onnx）が無い: ") + model.getFullPathName();
        return false;
    }
    drum::StemAnalysisRequest request;
    request.stem = stem;
    request.model = model;
    request.outputDir = outputDir;
    if (! analysisJob.start (request))
    {
        error = utf8 ("解析のスレッドを始められない");
        return false;
    }
    lastAnalysisMessage = {};
    ++revisionCounter;
    return true;
}

void DrumSamplerAudioProcessor::analysisFinished (const drum::StemAnalysisResult& result)
{
    // メッセージスレッド（AnalysisJob が、裏のスレッドが終わってから呼ぶ）
    const auto stemName = analysisJob.request().stem.getFileName();
    if (result.ok)
    {
        juce::String error;
        if (loadKit (result.kitFile, error))
        {
            lastAnalysisFolder = result.kitFile.getParentDirectory();
            juce::String hits;
            for (int c = 0; c < drum::analysis::numCoarseClasses; ++c)
                if (result.hits[(size_t) c] > 0)
                    hits << (hits.isEmpty() ? "" : utf8 ("、")) << drum::analysis::className (c) << " " << result.hits[(size_t) c];
            lastAnalysisMessage = utf8 ("解析した: ") + stemName + utf8 ("（") + juce::String (result.seconds, 1) + utf8 (" 秒）  所要 ")
                                  + juce::String (result.totalSeconds, 1) + utf8 (" 秒（採譜 ") + juce::String (result.transcribeSeconds, 1)
                                  + utf8 ("、パート分け ") + juce::String (result.separationSeconds, 1) + utf8 ("、キット ")
                                  + juce::String (result.extractionSeconds, 1) + utf8 ("）\n打の数: ") + hits;
            if (result.numDropped > 0)
                lastAnalysisMessage += utf8 ("（音が無くて除いた打 ") + juce::String (result.numDropped) + utf8 ("）");
            // キットの場所は、プラグインの状態（プロジェクトに保存される）の一部
            updateHostDisplay (juce::AudioProcessor::ChangeDetails().withNonParameterStateChanged (true));
        }
        else
        {
            lastAnalysisMessage = utf8 ("解析はできたが、キットを読めない: ") + error;
        }
    }
    else if (result.cancelled)
    {
        lastAnalysisMessage = utf8 ("解析を中止した: ") + stemName;
    }
    else
    {
        lastAnalysisMessage = utf8 ("解析に失敗: ") + result.error;
    }
    ++revisionCounter;
}

void DrumSamplerAudioProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    currentSampleRate = sampleRate;
    engine.prepare (sampleRate);
    pushMixSettings (nullptr);
    mixer.prepare (sampleRate, samplesPerBlock); // いまの設定と行き先から始める（動かしていく途中の値にしない）
    masterGain.reset (sampleRate, 0.02);
    masterGain.setCurrentAndTargetValue (masterGainNow());
    // 合成の仮の音は、サンプリング周波数に合わせて作り直す（周波数が変わったときだけ。見つからなかったキットの場所は、覚えたまま）
    if (kitFile == juce::File() && kitForDisplay != nullptr && kitForDisplay->name() == "Built-in"
        && ! juce::approximatelyEqual (builtInKitRate, sampleRate))
        installBuiltInKit();
    updateLatency();
}

bool DrumSamplerAudioProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    // メインはモノラルかステレオ。個別の出力は、無効か、モノラルか、ステレオ
    const auto mono = juce::AudioChannelSet::mono();
    const auto stereo = juce::AudioChannelSet::stereo();
    const auto& main = layouts.getMainOutputChannelSet();
    if (main != mono && main != stereo)
        return false;
    for (int i = 1; i < layouts.outputBuses.size(); ++i)
    {
        const auto& set = layouts.outputBuses.getReference (i);
        if (! set.isDisabled() && set != mono && set != stereo)
            return false;
    }
    return true;
}

float DrumSamplerAudioProcessor::masterGainNow() const noexcept
{
    // パラメータの値は 0.1 dB の刻みに丸めて使う（ホストが持つ値は、0 dB が -0.0000038 のように少しずれていることがある。
    // そのまま使うと、既定の設定でも、音がちょうど 1 倍にならない）
    return juce::Decibels::decibelsToGain (std::round (gainParam->load() * 10.0f) / 10.0f);
}

kit::Mixer::Destination DrumSamplerAudioProcessor::busDestination (juce::AudioBuffer<float>& buffer, int bus) const noexcept
{
    // その出力の、ブロックのバッファの中の場所。出力が無効（チャンネル数 0）なら、行き先なし
    if (bus >= getBusCount (false))
        return {};
    const int channels = getChannelCountOfBus (false, bus);
    const int offset = getChannelIndexInProcessBlockBuffer (false, bus, 0);
    if (channels <= 0 || offset + channels > buffer.getNumChannels())
        return {};
    return { buffer.getWritePointer (offset), channels > 1 ? buffer.getWritePointer (offset + 1) : nullptr };
}

void DrumSamplerAudioProcessor::pushMixSettings (juce::AudioBuffer<float>* buffer) noexcept
{
    // パラメータ → ミキサーの設定と行き先。buffer があれば（processBlock）、その中の出力の場所も渡す
    if (buffer != nullptr)
        mixer.setOutput (0, busDestination (*buffer, 0));
    for (int s = 0; s < kit::numStrips; ++s)
    {
        const auto& params = stripParams[(size_t) s];
        mixer.setSettings (s, params.read());
        // 個別の出力へ出すのは、利用者が選んでいて、ホストがその出力を有効にしているときだけ（無効ならメインに出す。音は消えない）
        bool separate = params.isOn (drum::mix::Item::separateOut) && getChannelCountOfBus (false, 1 + s) > 0;
        if (buffer != nullptr)
        {
            const auto own = busDestination (*buffer, 1 + s);
            mixer.setOutput (1 + s, own);
            separate = separate && own.left != nullptr;
        }
        mixer.setSeparate (s, separate);
    }
}

void DrumSamplerAudioProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi)
{
    juce::ScopedNoDenormals noDenormals;
    buffer.clear();
    engine.beginBlock();
    pushMixSettings (&buffer);
    mixer.applySettings();

    int pos = 0;
    const int total = buffer.getNumSamples();
    for (const auto meta : midi)
    {
        // ノートオン（強さ 1 以上）だけを拾う。juce::MidiMessage には直さない（長いメッセージ（SysEx）は、作るときにメモリを確保する）
        if (meta.numBytes != 3 || (meta.data[0] & 0xf0) != 0x90 || meta.data[2] == 0)
            continue;
        const int at = juce::jlimit (0, total, meta.samplePosition);
        if (at > pos)
        {
            mixer.render (engine, pos, at - pos);
            pos = at;
        }
        engine.noteOn (meta.data[1], meta.data[2]);
    }
    if (total > pos)
        mixer.render (engine, pos, total - pos);

    // 全体の音量は、メインの出力にだけ掛ける（個別の出力は、DAW の側で混ぜる）。動かしたときは 20 ms かけて変える
    masterGain.setTargetValue (masterGainNow());
    const int mainChannels = juce::jmin (getChannelCountOfBus (false, 0), buffer.getNumChannels());
    if (masterGain.isSmoothing())
    {
        for (int i = 0; i < total; ++i)
        {
            const float g = masterGain.getNextValue();
            for (int ch = 0; ch < mainChannels; ++ch)
                buffer.getWritePointer (ch)[i] *= g;
        }
    }
    else
    {
        const float g = masterGain.getTargetValue();
        for (int ch = 0; ch < mainChannels; ++ch)
            buffer.applyGain (ch, 0, total, g);
    }
}

juce::AudioProcessorEditor* DrumSamplerAudioProcessor::createEditor()
{
    return new DrumSamplerAudioProcessorEditor (*this);
}

void DrumSamplerAudioProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    if (auto xml = state.copyState().createXml())
        copyXmlToBinary (*xml, destData);
}

void DrumSamplerAudioProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    if (auto xml = getXmlFromBinary (data, sizeInBytes))
    {
        if (xml->hasTagName (state.state.getType()))
        {
            state.replaceState (juce::ValueTree::fromXml (*xml));
            const auto path = state.state.getProperty ("kitPath").toString();
            juce::String error;
            if (path.isEmpty())
            {
                useBuiltInKit(); // 仮の音で保存した状態
            }
            else if (! (juce::File::isAbsolutePath (path) && juce::File (path).existsAsFile() && loadKit (juce::File (path), error)))
            {
                // キットが見つからない（フォルダを動かした、別の PC で開いた、外付けのディスクをつないでいない）。仮の音で鳴らすが、
                // 覚えていた場所（状態の kitPath）は残す（このまま保存し直しても、キットの場所を失わない。フォルダが戻れば、
                // 次に開いたときに読める）
                installBuiltInKit();
                missingKit = path;
            }
        }
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new DrumSamplerAudioProcessor();
}
