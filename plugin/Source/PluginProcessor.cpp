#include "PluginProcessor.h"
#include "PluginEditor.h"
#include "Analysis/MidiFile.h"
#include "JsonFile.h"
#include "StateXml.h"
#include "Text.h"

#include <cmath>

using drum::utf8;

/** キットのフォルダの source.json（プラグインの解析が書く）にある、元のステムの場所。無い・読めない・絶対の場所でないなら、空。 */
static juce::File stemFromSourceJson (const juce::File& kitJson)
{
    juce::var source;
    if (drum::readJsonFile (kitJson.getSiblingFile ("source.json"), source).failed())
        return {};
    const auto path = source.getProperty ("stem", juce::var()).toString();
    return path.isNotEmpty() && juce::File::isAbsolutePath (path) ? juce::File (path) : juce::File();
}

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
    stemLoader.onLoaded = [this] (std::shared_ptr<const drum::StemAudio> audio, const juce::String& error) { stemLoaded (std::move (audio), error); };
    startTimer (500); // 使い終わったキット、ステム、打点の一覧の解放（timerCallback）
}

DrumSamplerAudioProcessor::~DrumSamplerAudioProcessor()
{
    stopTimer();
    cancelPendingUpdate();
    // analysisJob と stemLoader が、裏のスレッドが止まるのを待ってから壊れる
}

void DrumSamplerAudioProcessor::timerCallback()
{
    // 差し替える前のキットは、鳴っていた音が消えるまでエンジンが生かしている。消えた後の解放は、ここで（メッセージスレッド）。
    // プレビューのステムと打点の一覧も同じ
    engine.releaseUnusedKits();
    preview.releaseUnused();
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
    // 利用者が仮の音を選んだ: キットの場所を空にする。打点と元のステムも、無しにする（前のキットのものなので）
    installBuiltInKit();
    missingKit = {};
    {
        const juce::ScopedLock lock (stateLock);
        kitPathForState = {};
    }
    rewindPreview();
    transcript.reset ({});
    hitsChanged (false);
    setStemFile (juce::File());
}

void DrumSamplerAudioProcessor::rewindPreview()
{
    // キットと打点が入れ替わるとき: プレビューは止めて、頭に戻す（前の曲の位置のまま、次の曲を鳴らさない）
    preview.setPlaying (false);
    preview.seek (0.0);
    // 画面の打点のレーンも、次に開いたときは全体から
    uiMemory.viewStart = 0.0;
    uiMemory.viewLength = 0.0;
}

void DrumSamplerAudioProcessor::updateLatency()
{
    // キットの音は、立ち上がりの少し前（leadSeconds）から始まる。その長さを遅れとして伝えると、ホストが補正して、
    // 立ち上がりが MIDI の打点（と、並べて置いた元のステム）に重なる
    const auto model = kitForDisplay;
    setLatencySamples (model != nullptr ? (int) std::lround (model->leadSeconds() * currentSampleRate) : 0);
    // プレビューのステムも、同じ長さだけ遅らせる（立ち上がりを、キットの音にそろえる）
    preview.setLeadSeconds (model != nullptr ? model->leadSeconds() : 0.0);
}

bool DrumSamplerAudioProcessor::loadKitModel (const juce::File& kitJson, juce::String& error)
{
    auto model = std::make_shared<kit::KitModel>();
    if (! model->loadFromJson (kitJson, error))
        return false;
    kitForDisplay = model;
    kitFile = kitJson;
    missingKit = {};
    engine.setKit (model);
    {
        const juce::ScopedLock lock (stateLock);
        kitPathForState = kitJson.getFullPathName();
    }
    updateLatency();
    ++revisionCounter;
    return true;
}

drum::HitList DrumSamplerAudioProcessor::readKitHits() const
{
    // キットのフォルダの hits.mid（解析が書いた打点）。無ければ（読めなければ）空
    drum::HitList list;
    if (kitFile != juce::File())
    {
        const auto file = kitFile.getSiblingFile ("hits.mid");
        juce::String error;
        if (file.existsAsFile())
            drum::readHitsMidi (file, list, error);
    }
    return list;
}

bool DrumSamplerAudioProcessor::loadKit (const juce::File& kitJson, juce::String& error)
{
    if (! loadKitModel (kitJson, error))
        return false;
    // キットのフォルダにあるもの: 打点（hits.mid）と、元のステムの場所（source.json。プラグインの解析が書く）
    rewindPreview();
    transcript.reset (readKitHits());
    hitsChanged (false);
    setStemFile (stemFromSourceJson (kitJson));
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
    // 聞き比べ用に、同じステムを先に読んでおく（解析が終わったら、できたキットと一緒に切り替える。それまでは、前のステムのまま）
    preloadedStem = nullptr;
    if (! (stemForDisplay != nullptr && stemForDisplay->file == stem))
        stemLoader.load (stem);
    lastAnalysisMessage = {};
    ++revisionCounter;
    return true;
}

void DrumSamplerAudioProcessor::analysisFinished (const drum::StemAnalysisResult& result)
{
    // メッセージスレッド（AnalysisJob が、裏のスレッドが終わってから呼ぶ）
    const auto stem = analysisJob.request().stem;
    const auto stemName = stem.getFileName();
    if (result.ok)
    {
        // 元のステムの場所を、キットのフォルダに書いておく（別のプロジェクトでこのキットを読んだときも、聞き比べられる）。
        // loadKit が、これを読んで、ステムも切り替える
        auto* source = new juce::DynamicObject();
        source->setProperty ("stem", stem.getFullPathName());
        result.kitFile.getSiblingFile ("source.json").replaceWithText (juce::JSON::toString (juce::var (source)));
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
            setStemFile (stem); // source.json を書けなかったとき（書けない場所）も、このプロジェクトでは聞き比べられるように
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
    // 先に読んでおいたステムは、ここまでで使った（成功）か、使わない（失敗、中止）。持ち続けない（10 分のステムは 200 MB ある）
    preloadedStem = nullptr;
    // 解析が成功しなかったとき: いまのステムの読み込みを（次のステムを読むために）止めていたら、読み直す
    if (stemForDisplay == nullptr && stemPath != juce::File() && ! stemLoading() && stemError.isEmpty())
        setStemFile (stemPath);
    ++revisionCounter;
}

// ---- 元のステムとプレビュー ----

bool DrumSamplerAudioProcessor::stemLoading() const noexcept
{
    return stemLoader.isLoading() && stemLoader.file() == stemPath;
}

void DrumSamplerAudioProcessor::setStemFile (const juce::File& file)
{
    stemPath = file;
    {
        const juce::ScopedLock lock (stateLock);
        stemPathForState = file.getFullPathName();
    }
    stemError = {};
    ++revisionCounter;
    if (stemForDisplay != nullptr && stemForDisplay->file == file)
        return; // もう載っている
    stemForDisplay = nullptr;
    preview.setStem (nullptr);
    if (file == juce::File())
    {
        preview.setSource (drum::PreviewSource::kit); // 聞き比べる相手が無い
        return;
    }
    if (preloadedStem != nullptr && preloadedStem->file == file)
    {
        // 先に読んであった（解析の間に）
        stemForDisplay = std::move (preloadedStem);
        preloadedStem = nullptr;
        preview.setStem (stemForDisplay);
        return;
    }
    if (stemLoader.isLoading() && stemLoader.file() == file)
        return; // 読んでいる途中（終わったら、stemLoaded が載せる）
    if (! file.existsAsFile())
    {
        stemError = utf8 ("元のステムが見つからない: ") + file.getFullPathName();
        preview.setSource (drum::PreviewSource::kit);
        return;
    }
    stemLoader.load (file);
}

void DrumSamplerAudioProcessor::stemLoaded (std::shared_ptr<const drum::StemAudio> audio, const juce::String& error)
{
    // メッセージスレッド（StemLoader が、裏のスレッドが終わってから呼ぶ）
    if (stemLoader.file() == stemPath)
    {
        stemForDisplay = std::move (audio);
        preview.setStem (stemForDisplay);
        stemError = stemForDisplay == nullptr ? error : juce::String();
        if (stemForDisplay == nullptr)
            preview.setSource (drum::PreviewSource::kit); // 読めなかった: 聞き比べる相手が無い
    }
    else if (analysisJob.isRunning() && stemLoader.file() == analysisJob.request().stem)
    {
        // 解析の途中に先に読んだ、次のステム（解析が終わるまで持っておく）
        preloadedStem = std::move (audio);
    }
    // どちらでもなければ、もう要らない（読んでいる間に、選び直された）
    ++revisionCounter;
}

void DrumSamplerAudioProcessor::setPreviewPlaying (bool shouldPlay)
{
    if (shouldPlay && previewLength() > 0.0 && preview.position() >= previewLength())
        preview.seek (0.0); // 終わりにいたら、頭から
    preview.setPlaying (shouldPlay);
}

double DrumSamplerAudioProcessor::previewLength() const
{
    if (stemForDisplay != nullptr)
        return stemForDisplay->lengthSeconds() + (kitForDisplay != nullptr ? kitForDisplay->leadSeconds() : 0.0);
    const auto list = transcript.hits();
    return list->empty() ? 0.0 : list->back().time + drum::Preview::tailSeconds;
}

// ---- 打点 ----

void DrumSamplerAudioProcessor::hitsChanged (bool byUser)
{
    const auto list = transcript.hits();
    preview.setHits (list);
    {
        const juce::ScopedLock lock (stateLock);
        hitsForState = list;
    }
    ++revisionCounter;
    if (! byUser)
        return;
    // 打点は、プラグインの状態（プロジェクトに保存される）の一部。ドラッグの間は、終わったときに 1 回だけ知らせる
    if (hitGestureOpen)
        hitGestureChanged = true;
    else
        updateHostDisplay (juce::AudioProcessor::ChangeDetails().withNonParameterStateChanged (true));
}

void DrumSamplerAudioProcessor::editHits (const std::function<void (drum::Transcription&)>& edit)
{
    const int before = transcript.revision();
    edit (transcript);
    if (transcript.revision() != before)
        hitsChanged (true);
}

void DrumSamplerAudioProcessor::beginHitGesture()
{
    endHitGesture();
    hitGesture = std::make_unique<drum::Transcription::Gesture> (transcript);
    hitGestureOpen = true;
    hitGestureChanged = false;
}

void DrumSamplerAudioProcessor::endHitGesture()
{
    hitGesture = nullptr;
    if (hitGestureOpen && hitGestureChanged)
        updateHostDisplay (juce::AudioProcessor::ChangeDetails().withNonParameterStateChanged (true));
    hitGestureOpen = false;
    hitGestureChanged = false;
}

void DrumSamplerAudioProcessor::audition (int midiNote, int velocity) noexcept
{
    // メッセージスレッドから。音を鳴らすスレッドが、次のブロックの頭で取り出す。いっぱいなら捨てる
    const auto scope = auditionFifo.write (1);
    if (scope.blockSize1 > 0)
        auditions[(size_t) scope.startIndex1] = { juce::Time::getMillisecondCounter(), (juce::uint8) juce::jlimit (0, 127, midiNote),
                                                  (juce::uint8) juce::jlimit (1, 127, velocity) };
}

// ---- MIDI の書き出し ----

double DrumSamplerAudioProcessor::exportTempo() const noexcept
{
    const double bpm = hostBpm.load();
    return bpm >= 20.0 && bpm <= 999.0 ? bpm : 120.0;
}

bool DrumSamplerAudioProcessor::exportMidi (const juce::File& file, juce::String& error)
{
    const auto list = transcript.hits();
    if (list->empty())
    {
        error = utf8 ("書き出す打が無い（ステムを解析するか、打を足してから）");
        return false;
    }
    file.getParentDirectory().createDirectory();
    if (! drum::analysis::saveHitsMidi (*list, drum::toStdPath (file), exportTempo(), 0.0))
    {
        error = utf8 ("MIDI ファイルを書けない: ") + file.getFullPathName();
        return false;
    }
    return true;
}

juce::File DrumSamplerAudioProcessor::exportMidiForDrag (juce::String& error)
{
    // ファイルの名前に、テンポを入れる（DAW に置いたとき、どのテンポで書いたかが分かる）
    const double bpm = exportTempo();
    const auto tempoText = juce::approximatelyEqual (bpm, std::round (bpm)) ? juce::String (juce::roundToInt (bpm)) : juce::String (bpm, 2);
    juce::String baseName ("drums");
    if (kitFile != juce::File())
    {
        // キットのフォルダに書く（どのキットの打点かが分かる）
        const auto folder = kitFile.getParentDirectory();
        baseName = folder.getFileName();
        const auto file = folder.getChildFile (juce::File::createLegalFileName (baseName + "_" + tempoText + "bpm.mid"));
        if (exportMidi (file, error))
            return file;
        if (transcript.size() == 0)
            return {}; // 書き出す打が無い
    }
    // 仮の音のキットのときと、キットのフォルダに書けないとき（読み取り専用の場所）は、一時フォルダに書く
    // （Linux の一時フォルダは利用者で共用なので、フォルダの名前に、利用者の名前を入れる）
    const auto folder = juce::File::getSpecialLocation (juce::File::tempDirectory)
                            .getChildFile (juce::File::createLegalFileName ("DrumSamplerPlugin_" + juce::SystemStats::getLogonName()));
    const auto file = folder.getChildFile (juce::File::createLegalFileName (baseName + "_" + tempoText + "bpm.mid"));
    error = {};
    return exportMidi (file, error) ? file : juce::File();
}

void DrumSamplerAudioProcessor::prepareToPlay (double sampleRate, int samplesPerBlock)
{
    currentSampleRate = sampleRate;
    engine.prepare (sampleRate);
    preview.prepare (sampleRate);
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
    // そのまま使うと、既定の設定でも、音がちょうど 1 倍にならない）。数でない値（NaN）は、0 dB として読む（MixParameters.cpp の read と同じ理由）
    const float db = gainParam->load();
    return std::isfinite (db) ? juce::Decibels::decibelsToGain (std::round (db * 10.0f) / 10.0f) : 1.0f;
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
    const int total = buffer.getNumSamples();

    // ホストのテンポ（MIDI の書き出しに使う）
    if (auto* head = getPlayHead())
        if (const auto info = head->getPosition())
            if (const auto bpm = info->getBpm())
                hostBpm.store (*bpm, std::memory_order_relaxed);

    // 画面からの試し打ち（ブロックの頭で鳴らす。音を鳴らす処理が止まっていた間にたまった、古いものは捨てる）
    if (const int ready = auditionFifo.getNumReady(); ready > 0)
    {
        const auto now = juce::Time::getMillisecondCounter();
        const auto scope = auditionFifo.read (ready);
        scope.forEach ([this, now] (int index)
        {
            const auto& a = auditions[(size_t) index];
            if (now - a.milliseconds < 500u)
                engine.noteOn (a.note, a.velocity);
        });
    }

    // プレビュー: このブロックで鳴らす打（打点の一覧から）。再生の位置を飛ばしたとき（と、元のステムを聞いている途中で止めたとき）は、
    // 鳴っている音を止める
    preview.beginBlock (total);
    if (preview.shouldChokeKit())
        engine.chokeAll();
    const int numPreviewHits = preview.numBlockHits();
    int nextPreviewHit = 0;

    int pos = 0;
    const auto renderUpTo = [this, &pos] (int at)
    {
        if (at > pos)
        {
            mixer.render (engine, pos, at - pos);
            pos = at;
        }
    };
    // その位置までの、プレビューの打を鳴らす
    const auto playPreviewHitsUpTo = [this, &nextPreviewHit, numPreviewHits, &renderUpTo] (int at)
    {
        while (nextPreviewHit < numPreviewHits)
        {
            const auto hit = preview.blockHit (nextPreviewHit);
            if (hit.sample > at)
                break;
            renderUpTo (hit.sample);
            engine.noteOn (hit.note, hit.velocity);
            ++nextPreviewHit;
        }
    };
    for (const auto meta : midi)
    {
        // ノートオン（強さ 1 以上）だけを拾う。juce::MidiMessage には直さない（長いメッセージ（SysEx）は、作るときにメモリを確保する）
        if (meta.numBytes != 3 || (meta.data[0] & 0xf0) != 0x90 || meta.data[2] == 0)
            continue;
        const int at = juce::jlimit (0, total, meta.samplePosition);
        playPreviewHitsUpTo (at);
        renderUpTo (at);
        engine.noteOn (meta.data[1], meta.data[2]);
    }
    playPreviewHitsUpTo (total);
    renderUpTo (total);

    // プレビューで元のステム（A）を聞いている間は、キットの音を出さない（どの出力にも。入れ替えは 10 ms）
    preview.applyKitGain (buffer, total);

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

    // プレビューの元のステムは、メインの出力に、そのまま足す（ミキサーも、全体の音量も通さない）
    if (mainChannels > 0)
        preview.addStem (buffer.getWritePointer (0), mainChannels > 1 ? buffer.getWritePointer (1) : nullptr, total);
    preview.endBlock();
}

juce::AudioProcessorEditor* DrumSamplerAudioProcessor::createEditor()
{
    return new DrumSamplerAudioProcessorEditor (*this);
}

void DrumSamplerAudioProcessor::getStateInformation (juce::MemoryBlock& destData)
{
    // ホストによっては、メッセージスレッド以外から呼ばれる。パラメータは、状態の木の写し（APVTS が鍵を掛けて作る）。
    // キットの場所、元のステムの場所、打点は、鍵で守った写しから読んで、ここで足す（状態の木には置かない: メッセージスレッドが
    // 木に書くのと、別のスレッドが木を写すのが、重ならないように）
    auto copy = state.copyState();
    std::shared_ptr<const drum::HitList> list;
    juce::String kitPath, stemPathText;
    {
        const juce::ScopedLock lock (stateLock);
        list = hitsForState;
        kitPath = kitPathForState;
        stemPathText = stemPathForState;
    }
    copy.setProperty ("kitPath", kitPath, nullptr);
    copy.setProperty ("stemPath", stemPathText, nullptr);
    if (list != nullptr && ! list->empty())
        copy.setProperty ("hits", drum::encodeHits (*list), nullptr);
    else
        copy.removeProperty ("hits", nullptr);
    if (auto xml = copy.createXml())
        copyXmlToBinary (*xml, destData);
}

void DrumSamplerAudioProcessor::setStateInformation (const void* data, int sizeInBytes)
{
    // 読む前に、形を確かめる（わざと作った状態で、JUCE の XML の読み手が落ちる・固まるのを避ける。StateXml.h）
    auto xml = drum::readStateXml (data, sizeInBytes);
    if (xml == nullptr || ! xml->hasTagName ("STATE"))
        return;
    auto tree = juce::ValueTree::fromXml (*xml);
    auto restored = std::make_unique<RestoredState>();
    restored->kitPath = tree.getProperty ("kitPath").toString();
    restored->stemPath = tree.getProperty ("stemPath").toString();
    restored->hasHits = tree.hasProperty ("hits") && drum::decodeHits (tree.getProperty ("hits").toString(), restored->hits);
    // キットの場所、元のステムの場所、打点は、状態の木には置かない（保存のときに足す。getStateInformation）
    tree.removeProperty ("kitPath", nullptr);
    tree.removeProperty ("stemPath", nullptr);
    tree.removeProperty ("hits", nullptr);
    // 値が数でないパラメータ（value="nan" など。壊れた状態）は、木から外す（そのパラメータは、既定値に戻る）。
    // JUCE は、範囲の外の値を端に寄せるが、NaN は、そのままパラメータに入れる。桁の多すぎる数（指数が 10 桁以上など）も、
    // 数にする前に外す（JUCE の、文字列から小数を読む所は、指数の桁を、あふれを確かめずに足し込む。JsonFile.h）
    for (int i = tree.getNumChildren(); --i >= 0;)
    {
        const auto child = tree.getChild (i);
        if (! child.hasProperty ("value"))
            continue;
        const auto value = child.getProperty ("value");
        if ((value.isString() && drum::jsonShape (value.toString()).hugeNumber) || ! std::isfinite (static_cast<double> (value)))
            tree.removeChild (i, nullptr);
    }
    state.replaceState (tree);

    // パラメータは、ここまでで戻った。キット・打点・ステムは、メッセージスレッドで読み込む（ホストによっては、この関数を
    // 別のスレッドから呼ぶ。画面と同じスレッドでだけ触るものを、ここでは触らない）
    const bool onMessageThread = juce::MessageManager::existsAndIsCurrentThread();
    {
        // すぐ後に保存し直されても、渡された状態が出ていくように、保存用の写しを先に置き換える。キットが見つからなかったときも、
        // 覚えていた場所は、この写しに残る
        const juce::ScopedLock lock (stateLock);
        kitPathForState = restored->kitPath;
        stemPathForState = restored->stemPath;
        hitsForState = restored->hasHits ? std::make_shared<const drum::HitList> (restored->hits) : nullptr;
        if (onMessageThread)
            pendingRestore = nullptr;
        else
            pendingRestore = std::move (restored);
    }
    if (onMessageThread)
    {
        cancelPendingUpdate();
        applyRestoredState (*restored);
    }
    else
    {
        triggerAsyncUpdate();
    }
}

void DrumSamplerAudioProcessor::handleAsyncUpdate()
{
    std::unique_ptr<RestoredState> restored;
    {
        const juce::ScopedLock lock (stateLock);
        restored = std::move (pendingRestore);
    }
    if (restored != nullptr)
        applyRestoredState (*restored);
}

void DrumSamplerAudioProcessor::applyRestoredState (const RestoredState& restored)
{
    // メッセージスレッド
    const auto& path = restored.kitPath;
    juce::String error;
    if (path.isEmpty())
    {
        // 仮の音で保存した状態
        installBuiltInKit();
        missingKit = {};
    }
    else if (! (juce::File::isAbsolutePath (path) && juce::File (path).existsAsFile() && loadKitModel (juce::File (path), error)))
    {
        // キットが見つからない（フォルダを動かした、別の PC で開いた、外付けのディスクをつないでいない）。仮の音で鳴らすが、
        // 覚えていた場所（保存用の写しの kitPathForState）は残す（このまま保存し直しても、キットの場所を失わない。フォルダが戻れば、
        // 次に開いたときに読める）
        installBuiltInKit();
        missingKit = path;
    }
    if (kitFile == juce::File())
    {
        // 仮の音になった（状態が仮の音だった、キットが見つからなかった）: 保存用の写しのキットの場所を、渡された状態のものに、
        // 置き直す。写しは、渡された時（setStateInformation）に置き換えてあるが、別のスレッドから渡された状態は、ここに回って
        // くるまでの間に、ほかの出来事（解析が終わって、できたキットを読み込んだ、など）が、写しを書き換えていることがある
        // ＝ 置き直さないと、鳴っているのは仮の音なのに、保存されるのは、そのキットの場所になる（読み込めたときは、
        // loadKitModel が置く）
        const juce::ScopedLock lock (stateLock);
        kitPathForState = path;
    }

    // 打点: 状態にあれば、それ（直したもの）。「解析の結果に戻す」の行き先は、キットのフォルダの hits.mid（無ければ、状態の打点）。
    // 状態に無ければ（段階 3 までの版で保存したプロジェクト）、hits.mid
    rewindPreview();
    auto fromKit = readKitHits();
    if (restored.hasHits)
        transcript.restore (restored.hits, fromKit.empty() ? restored.hits : std::move (fromKit));
    else
        transcript.reset (std::move (fromKit));
    hitsChanged (false);

    // 元のステム: 状態の場所。無ければ（段階 3 までの版）、キットのフォルダの source.json
    juce::File stem;
    if (restored.stemPath.isNotEmpty() && juce::File::isAbsolutePath (restored.stemPath))
        stem = juce::File (restored.stemPath);
    else if (kitFile != juce::File())
        stem = stemFromSourceJson (kitFile);
    setStemFile (stem);
}

juce::AudioProcessor* JUCE_CALLTYPE createPluginFilter()
{
    return new DrumSamplerAudioProcessor();
}
