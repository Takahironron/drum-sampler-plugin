#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "Text.h"

#include <cmath>

using drum::utf8;

DrumSamplerAudioProcessor::DrumSamplerAudioProcessor()
    : AudioProcessor (BusesProperties().withOutput ("Output", juce::AudioChannelSet::stereo(), true)),
      state (*this, nullptr, "STATE", createLayout())
{
    gainParam = state.getRawParameterValue ("gain");
    useBuiltInKit();
    analysisJob.onFinished = [this] (const drum::StemAnalysisResult& result) { analysisFinished (result); };
}

DrumSamplerAudioProcessor::~DrumSamplerAudioProcessor() = default; // analysisJob が、裏のスレッドが止まるのを待ってから壊れる

juce::AudioProcessorValueTreeState::ParameterLayout DrumSamplerAudioProcessor::createLayout()
{
    juce::AudioProcessorValueTreeState::ParameterLayout layout;
    layout.add (std::make_unique<juce::AudioParameterFloat> (
        juce::ParameterID { "gain", 1 }, "Gain",
        juce::NormalisableRange<float> (-60.0f, 6.0f, 0.1f), 0.0f,
        juce::AudioParameterFloatAttributes().withLabel ("dB")));
    return layout;
}

void DrumSamplerAudioProcessor::useBuiltInKit()
{
    auto model = kit::KitModel::makeBuiltIn (currentSampleRate);
    previousKit = kitForDisplay;
    kitForDisplay = model;
    kitFile = juce::File();
    engine.setKit (model);
    state.state.setProperty ("kitPath", "", nullptr);
    updateLatency();
    ++revisionCounter;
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
    previousKit = kitForDisplay;
    kitForDisplay = model;
    kitFile = kitJson;
    engine.setKit (model);
    state.state.setProperty ("kitPath", kitJson.getFullPathName(), nullptr);
    updateLatency();
    ++revisionCounter;
    return true;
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

void DrumSamplerAudioProcessor::prepareToPlay (double sampleRate, int)
{
    currentSampleRate = sampleRate;
    engine.prepare (sampleRate);
    if (kitFile == juce::File() && kitForDisplay != nullptr && kitForDisplay->name() == "Built-in")
        useBuiltInKit(); // 合成の仮の音はサンプリング周波数に合わせて作り直す
    updateLatency();
}

bool DrumSamplerAudioProcessor::isBusesLayoutSupported (const BusesLayout& layouts) const
{
    const auto& out = layouts.getMainOutputChannelSet();
    return out == juce::AudioChannelSet::mono() || out == juce::AudioChannelSet::stereo();
}

void DrumSamplerAudioProcessor::processBlock (juce::AudioBuffer<float>& buffer, juce::MidiBuffer& midi)
{
    juce::ScopedNoDenormals noDenormals;
    buffer.clear();
    engine.beginBlock();

    int pos = 0;
    const int total = buffer.getNumSamples();
    for (const auto meta : midi)
    {
        const auto msg = meta.getMessage();
        const int at = juce::jlimit (0, total, meta.samplePosition);
        if (at > pos)
        {
            engine.render (buffer, pos, at - pos);
            pos = at;
        }
        if (msg.isNoteOn())
            engine.noteOn (msg.getNoteNumber(), (int) msg.getVelocity());
    }
    if (total > pos)
        engine.render (buffer, pos, total - pos);

    buffer.applyGain (juce::Decibels::decibelsToGain (gainParam->load()));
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
            if (path.isNotEmpty())
            {
                juce::String error;
                const juce::File f (path);
                if (! (f.existsAsFile() && loadKit (f, error)))
                    useBuiltInKit();
            }
        }
    }
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new DrumSamplerAudioProcessor();
}
