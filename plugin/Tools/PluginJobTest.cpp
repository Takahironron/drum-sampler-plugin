// プラグインのプロセッサーを画面なしで動かして、裏の解析（Source/AnalysisJob）を通す確認用のプログラム（DAW の代わり）。
//
// 使い方:
//   PluginJobTest <ステム（WAV。10 秒以上）> <model.onnx> <作業フォルダ> [--snapshots <フォルダ>] [--check-settings]
//
// `--snapshots` を付けると、画面（PluginEditor）も作り、各場面の見た目を PNG に書く（DAW 無しで画面を確かめる。
// Linux は X サーバーが要るので、画面の無い機械では `xvfb-run -a PluginJobTest …`）。
// `--check-settings` を付けると、採譜モデルの場所を利用者ごとの設定ファイルに覚える所（5）と、画面のボタンと同じ呼び方での
// 解析（9）も確かめる。その機械の設定ファイルを書き換える（終わったら元の値に戻す）のと、利用者の Documents の下に、結果の
// フォルダを 1 つ作る（終わったら、そのフォルダだけを消す）ので、付けたときだけ行う。CI では付ける。
//
// 確かめること（1 つでも外れたら終了コード 1）:
//   1. 解析を始めると、音を鳴らす処理（processBlock。別のスレッドで回し続ける）を止めずに裏で進み、進み具合が増えていき、
//      終わるとキットが差し替わって、MIDI で鳴る。打点（hits.mid）と、元のステム（聞き比べ用。解析の間に先に読んである）も
//      一緒に切り替わり、プレビュー（元のステム／再現）を再生できる。元のステムの場所を、キットのフォルダの source.json に書く
//   2. 途中で中止すると、すぐ止まり、キット・打点・元のステムは前のまま、結果のフォルダはできない
//   3. 解析の途中でプロセッサーを壊しても（DAW でプラグインを閉じる場面）、止まるのを待って、落ちない
//   4. 採譜モデルが無い、ステムが音声ファイルでない、結果のフォルダに書けない、のときは、理由の付いた失敗になる
//   6. 採譜の段（間引き、対数メル）の途中でも、中止が効く（進み具合の関数が false を返したら、そこで止まる）
//   7. 2 つのプラグインが、同時に解析しても（DAW で、2 つのトラックのプラグインで、続けて「解析」を押した場面）、どちらも終わり、
//      結果は、1 つずつ解析したとき（1 の結果）と、バイト単位で同じ（ONNX Runtime と、その読み込みの状態は、プロセスに 1 つ）
//   8. 2 つのプラグインが解析している間に、片方の解析を中止しても、片方のプロセッサーを壊しても（DAW で、片方のプラグインを
//      トラックから外した場面）、残った方の解析は、最後まで進んで、結果は、1 つずつ解析したとき（1 の結果）と、バイト単位で同じ
//  10. 解析の途中で、ホストが、保存した状態を渡してきても（プリセットの切り替え、「元に戻す」。メッセージスレッドからも、別の
//      スレッドからも）、状態のキット・打点・元のステムが載り、解析は、そのまま続いて、終わると、できたキットに切り替わる
//      （後から起きた方が残る）。解析の結果は、1 の結果と、バイト単位で同じ。
//      解析が終わった直後（終わりの知らせが、まだ配られていない間）に、別のスレッドから、キットを読み込まない状態（キットが
//      見つからない／仮の音で保存した状態）が渡されても、鳴っているキットと、保存される状態のキットの場所が、食い違わない
//      （2026-12-26 まで、鳴っているのは仮の音なのに、保存されるのは、解析の結果のキットの場所だった）
//   5. （`--check-settings`）選んだ採譜モデルの場所（日本語の入ったパス）を、別のプロセッサーも読める。先に作ってあった
//      プロセッサーも、まだ選んでいなければ読み直す
//   9. （`--check-settings`）画面の「ステムを解析」と同じ呼び方（採譜モデルは、覚えた場所から。結果のフォルダは、利用者の
//      Documents の下の DrumSamplerPlugin/Kits に、<ステムのあるフォルダ>_<ステムの名前>_<日時> の名前で作る）でも、解析が終わって、
//      キットが読み込まれ、結果は、1 の結果と、バイト単位で同じ（ほかの節は、結果のフォルダを、引数で渡す呼び方しか通さない）
//
// ONNX Runtime は、このプログラムの隣に置いた共有ライブラリを読み込む（ビルドが写す）。
#include <juce_audio_utils/juce_audio_utils.h>

#include "../Source/PluginProcessor.h"
#include "../Source/StemAnalysis.h"
#include "../Source/Text.h"
#include "../Source/Transcription.h"
#include "Console.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

namespace
{
    int failures = 0;

    // 文は UTF-8 の std::string で組み立てる（juce::String (const char*) は ASCII として読むので、日本語をそのまま渡さない）
    void check (bool ok, const std::string& what)
    {
        std::cout << (ok ? "  ○ " : "  × ") << what << std::endl;
        if (! ok)
            ++failures;
    }

    std::string text (const juce::String& s) { return s.toStdString(); }
    std::string number (double value, int decimals) { return juce::String (value, decimals).toStdString(); }

    double nowSeconds() { return juce::Time::getMillisecondCounterHiRes() / 1000.0; }

    /** 音を鳴らすスレッドの代わり: processBlock を回し続け、ときどきノートを入れる。出力のピークと、回した回数を覚える。 */
    class AudioRunner
    {
    public:
        explicit AudioRunner (DrumSamplerAudioProcessor& p) : processor (p), thread ([this] { run(); }) {}

        ~AudioRunner()
        {
            stop.store (true);
            thread.join();
        }

        int blocks() const noexcept { return numBlocks.load(); }
        float takePeak() noexcept { return peak.exchange (0.0f); }

    private:
        void run()
        {
            const int notes[] = { 36, 38, 42 };
            juce::AudioBuffer<float> buffer (2, 512);
            for (int block = 0; ! stop.load(); ++block)
            {
                juce::MidiBuffer midi;
                if (block % 30 == 0)
                    midi.addEvent (juce::MidiMessage::noteOn (10, notes[(block / 30) % 3], static_cast<juce::uint8> (100)), 0);
                processor.processBlock (buffer, midi);
                const float magnitude = buffer.getMagnitude (0, buffer.getNumSamples());
                if (magnitude > peak.load())
                    peak.store (magnitude);
                numBlocks.fetch_add (1);
                std::this_thread::sleep_for (std::chrono::milliseconds (2));
            }
        }

        DrumSamplerAudioProcessor& processor;
        std::atomic<bool> stop { false };
        std::atomic<int> numBlocks { 0 };
        std::atomic<float> peak { 0.0f };
        std::thread thread; // 最後に置く（ほかのメンバーができてから始める）
    };

    /** メッセージを配りながら、条件が成り立つまで待つ。時間切れなら false。 */
    template <typename Condition>
    bool pumpUntil (Condition&& done, double timeoutSeconds)
    {
        const double start = nowSeconds();
        while (! done())
        {
            if (nowSeconds() - start > timeoutSeconds)
                return false;
            juce::MessageManager::getInstance()->runDispatchLoopUntil (10);
        }
        return true;
    }

    void pumpFor (double seconds)
    {
        const double end = nowSeconds() + seconds;
        pumpUntil ([end] { return nowSeconds() >= end; }, seconds + 1.0);
    }

    /** 2 つのフォルダの中身（下のフォルダも）が同じなら、空の文。違えば、最初に見つけた違いの文。`skip` の名前のファイルは、比べない。 */
    std::string folderDifference (const juce::File& first, const juce::File& second, const juce::StringArray& skip)
    {
        const auto list = [&skip] (const juce::File& root)
        {
            juce::StringArray names;
            for (const auto& entry : juce::RangedDirectoryIterator (root, true, "*", juce::File::findFiles))
            {
                const auto file = entry.getFile();
                if (! skip.contains (file.getFileName()))
                    names.add (file.getRelativePathFrom (root).replaceCharacter ('\\', '/'));
            }
            names.sort (false);
            return names;
        };
        const auto namesFirst = list (first);
        const auto namesSecond = list (second);
        if (namesFirst.isEmpty())
            return "比べる元のフォルダに、ファイルが無い: " + text (first.getFullPathName());
        if (namesFirst != namesSecond)
            return "ファイルの並びが違う（" + std::to_string (namesFirst.size()) + " 個と " + std::to_string (namesSecond.size()) + " 個）";
        for (const auto& name : namesFirst)
        {
            juce::MemoryBlock dataFirst, dataSecond;
            const bool readFirst = first.getChildFile (name).loadFileAsData (dataFirst);
            const bool readSecond = second.getChildFile (name).loadFileAsData (dataSecond);
            if (! readFirst || ! readSecond)
                return "読めない: " + text (name);
            if (dataFirst != dataSecond)
                return "中身が違う: " + text (name);
        }
        return {};
    }

    /** 画面の見た目を PNG に書く（`--snapshots` のとき）。 */
    void saveSnapshot (juce::Component* component, const juce::File& folder, const char* name)
    {
        if (component == nullptr)
            return;
        pumpFor (0.15); // 画面がタイマーで状態を読むのを待つ
        const auto image = component->createComponentSnapshot (component->getLocalBounds(), true, 2.0f);
        const auto file = folder.getChildFile (name);
        file.deleteFile();
        juce::FileOutputStream out (file);
        if (out.openedOk())
            juce::PNGImageFormat().writeImageToStream (image, out);
    }

    int run (juce::StringArray args)
    {
        drum::tools::useUtf8Console();
        juce::String snapshotText;
        const int snapshotsAt = args.indexOf ("--snapshots");
        if (snapshotsAt >= 0 && snapshotsAt + 1 < args.size())
        {
            snapshotText = args[snapshotsAt + 1];
            args.removeRange (snapshotsAt, 2);
        }
        const int checkSettingsAt = args.indexOf ("--check-settings");
        const bool checkSettings = checkSettingsAt >= 0;
        if (checkSettings)
            args.remove (checkSettingsAt);
        if (args.size() != 3)
        {
            std::cerr << "使い方: PluginJobTest <ステム（WAV。10 秒以上）> <model.onnx> <作業フォルダ> [--snapshots <フォルダ>] [--check-settings]" << std::endl;
            return 2;
        }
        const juce::ScopedJuceInitialiser_GUI juceInitialiser; // メッセージの仕組みを用意する（画面は作らない）
        const auto cwd = juce::File::getCurrentWorkingDirectory();
        const auto stem = cwd.getChildFile (args[0]);
        const auto model = cwd.getChildFile (args[1]);
        const auto work = cwd.getChildFile (args[2]);
        work.deleteRecursively();
        work.createDirectory();
        const auto snapshots = snapshotText.isNotEmpty() ? cwd.getChildFile (snapshotText) : juce::File();
        if (snapshots != juce::File())
            snapshots.createDirectory();
        juce::String error;

        {
            DrumSamplerAudioProcessor processor;
            processor.setRateAndBufferSizeDetails (44100.0, 512);
            processor.prepareToPlay (44100.0, 512);
            // 画面（`--snapshots` のときだけ作る）。プロセッサーより先に壊れるよう、後に置く
            std::unique_ptr<juce::AudioProcessorEditor> editor (snapshots != juce::File() ? processor.createEditor() : nullptr);
            AudioRunner audio (processor);
            pumpFor (0.5);
            check (audio.takePeak() > 1.0e-3f, "仮の音が鳴る");
            const auto builtIn = processor.currentKit();
            saveSnapshot (editor.get(), snapshots, "1_start.png");

            std::cout << "1. 解析して、キットを差し替える" << std::endl;
            const auto job1 = work.getChildFile ("job1");
            const int blocksBefore = audio.blocks();
            const double start1 = nowSeconds();
            const bool started1 = processor.startAnalysis (stem, model, job1, error); // 引数の評価の順は決まっていないので、先に呼んでおく
            check (started1, "解析を始められる " + text (error));
            check (processor.analysisStatus().running, "始めた直後は「解析の途中」");
            check (processor.stemFile() == juce::File() && processor.transcription().size() == 0, "解析の間は、打点も元のステムも、前のまま（ここでは「無し」）");
            juce::String second;
            const bool startedSecond = processor.startAnalysis (stem, model, work.getChildFile ("job1b"), second);
            check (! startedSecond && second.isNotEmpty(), "途中にもう 1 つは始められない（" + text (second) + "）");
            double lastProgress = 0.0;
            bool progressNeverWentBack = true, sawSeparating = false, tookSnapshot = false;
            const bool finished1 = pumpUntil ([&]
            {
                const auto status = processor.analysisStatus();
                if (status.running)
                {
                    if (status.progress < lastProgress)
                        progressNeverWentBack = false;
                    lastProgress = status.progress;
                    if (status.stage == drum::AnalysisStage::separating)
                        sawSeparating = true;
                    if (! tookSnapshot && status.progress > 0.3)
                    {
                        tookSnapshot = true;
                        saveSnapshot (editor.get(), snapshots, "2_analysing.png");
                    }
                }
                return ! status.running;
            }, 600.0);
            const double seconds1 = nowSeconds() - start1;
            check (finished1, "解析が終わる（" + number (seconds1, 1) + " 秒）");
            check (progressNeverWentBack && sawSeparating && lastProgress > 0.5, "進み具合が増えていく（最後に見た値 " + number (lastProgress, 2) + "）");
            check (audio.blocks() - blocksBefore > 20, "解析の間も、音を鳴らす処理が回り続ける（" + std::to_string (audio.blocks() - blocksBefore) + " ブロック）");
            check (processor.currentKitFile() == job1.getChildFile ("kit.json") && processor.currentKit() != builtIn, "できたキットが読み込まれる");
            check (job1.getChildFile ("hits.mid").existsAsFile() && job1.getChildFile ("analysis.json").existsAsFile(), "hits.mid と analysis.json ができる");
            check (processor.analysisFolder() == job1, "結果のフォルダを覚えている");
            std::cout << "    " << processor.analysisMessage().replace ("\n", "\n    ").toRawUTF8() << std::endl;
            audio.takePeak();
            pumpFor (1.0);
            check (audio.takePeak() > 1.0e-3f, "解析したキットが MIDI で鳴る");
            const auto analysedKit = processor.currentKit();

            // 打点と、元のステム（プレビューの「元のステム／再現」に使う）
            drum::HitList fromFile;
            juce::String hitsError;
            const bool readHits = drum::readHitsMidi (job1.getChildFile ("hits.mid"), fromFile, hitsError);
            const int numHits = processor.transcription().size();
            check (readHits && numHits > 0 && numHits == (int) fromFile.size() && ! processor.transcription().isEdited(),
                   "解析の打点（hits.mid の " + std::to_string (fromFile.size()) + " 個）が載っている");
            const auto analysedStem = processor.stemAudio();
            check (processor.stemFile() == stem && analysedStem != nullptr && analysedStem->file == stem && processor.stemMessage().isEmpty(),
                   "元のステムも、キットと一緒に切り替わる（解析の間に、先に読んである）");
            const auto sourcePath = juce::JSON::parse (job1.getChildFile ("source.json")).getProperty ("stem", juce::var()).toString();
            check (sourcePath == stem.getFullPathName(), "元のステムの場所を、キットのフォルダの source.json に書く");
            check (std::abs (processor.previewLength() - (analysedStem != nullptr ? analysedStem->lengthSeconds() : 0.0)) < 0.01,
                   "プレビューの長さは、ステムの長さ（" + number (processor.previewLength(), 2) + " 秒）");
            processor.setPreviewSource (drum::PreviewSource::kit);
            processor.setPreviewPlaying (true);
            pumpFor (0.4);
            const double positionB = processor.previewPosition();
            processor.setPreviewSource (drum::PreviewSource::stem);
            audio.takePeak();
            pumpFor (0.4);
            const double positionA = processor.previewPosition();
            check (positionB > 0.0 && positionA > positionB && audio.takePeak() > 1.0e-3f,
                   "プレビューを再生できる（再現 → 元のステムに入れ替えても、位置は進み続ける: " + number (positionB, 2) + " → " + number (positionA, 2) + " 秒）");
            processor.setPreviewPlaying (false);
            processor.setPreviewSource (drum::PreviewSource::kit);
            processor.seekPreview (0.0);
            pumpFor (0.1);
            saveSnapshot (editor.get(), snapshots, "3_done.png");

            std::cout << "2. 途中で中止する" << std::endl;
            const auto job2 = work.getChildFile ("job2");
            // 別のステム（中身は同じ。場所が違う）を解析する: 聞き比べ用のステムは、解析が終わるまで、前のまま
            const auto otherStem = work.getChildFile ("other_stem" + stem.getFileExtension());
            stem.copyFileTo (otherStem);
            error.clear();
            const bool started2 = processor.startAnalysis (otherStem, model, job2, error);
            check (started2, "もう一度始められる " + text (error));
            const bool reached = pumpUntil ([&] { const auto s = processor.analysisStatus(); return ! s.running || s.stage == drum::AnalysisStage::separating; }, 120.0);
            check (reached && processor.analysisStatus().running, "パート分けの途中まで進む");
            const double cancelAt = nowSeconds();
            processor.cancelAnalysis();
            check (processor.analysisStatus().cancelling, "中止の合図を出した後は「中止している」");
            const bool stopped = pumpUntil ([&] { return ! processor.analysisStatus().running; }, 60.0);
            const double cancelSeconds = nowSeconds() - cancelAt;
            check (stopped && cancelSeconds < 5.0, "中止すると、すぐ止まる（" + number (cancelSeconds, 2) + " 秒）");
            check (processor.analysisMessage().startsWith (drum::utf8 ("解析を中止した")), "知らせ: " + text (processor.analysisMessage()));
            check (processor.currentKit() == analysedKit && ! job2.getChildFile ("kit.json").exists(), "キットは前のまま。結果のフォルダはできない");
            pumpFor (0.2);
            check (processor.stemFile() == stem && processor.stemAudio() == analysedStem && processor.transcription().size() == numHits,
                   "打点と元のステムも、前のまま（先に読んでおいた、次のステムは使わない）");
            saveSnapshot (editor.get(), snapshots, "4_cancelled.png");

            std::cout << "4. 失敗の知らせ" << std::endl;
            const bool startedWithoutModel = processor.startAnalysis (stem, work.getChildFile ("no_such_model.onnx"), work.getChildFile ("job4"), error);
            check (! startedWithoutModel && error.isNotEmpty(), "採譜モデルが無いときの知らせ: " + text (error));
            const bool startedNotAudio = processor.startAnalysis (model.withFileExtension (".json"), model, work.getChildFile ("job5"), error);
            check (startedNotAudio, "音声ファイルでないものを渡す");
            const bool failed = pumpUntil ([&] { return ! processor.analysisStatus().running; }, 60.0);
            check (failed && processor.analysisMessage().startsWith (drum::utf8 ("解析に失敗")) && processor.currentKit() == analysedKit,
                   "知らせ: " + text (processor.analysisMessage()));
            pumpFor (0.2);
            check (processor.stemFile() == stem && processor.stemAudio() == analysedStem && processor.stemMessage().isEmpty()
                       && processor.transcription().size() == numHits,
                   "失敗した後も、打点と元のステムは前のまま");
            // 結果を書けない場所（ここでは、途中がファイルのパス。読み取り専用の場所や、保護されたフォルダの代わり）: 解析は、最後の
            // 書き出しまで進んで、そこで、書く先の場所の付いた失敗になる
            const auto blocker = work.getChildFile ("not_a_folder");
            blocker.replaceWithText ("x");
            const auto unwritable = blocker.getChildFile (drum::utf8 ("書けない場所")).getChildFile ("job");
            error.clear();
            const bool startedUnwritable = processor.startAnalysis (stem, model, unwritable, error);
            check (startedUnwritable, "書けない場所を、結果のフォルダにして始める " + text (error));
            const bool failedToWrite = pumpUntil ([&] { return ! processor.analysisStatus().running; }, 300.0);
            const auto writeMessage = processor.analysisMessage();
            check (failedToWrite && writeMessage.startsWith (drum::utf8 ("解析に失敗")) && writeMessage.contains (drum::utf8 ("解析の結果を書けない"))
                       && writeMessage.contains (unwritable.getFullPathName()) && processor.currentKit() == analysedKit,
                   "結果を書けないときの知らせ（書く先の場所が出る。キットは前のまま）: " + text (writeMessage));
            pumpFor (0.2);
            check (processor.stemFile() == stem && processor.stemAudio() == analysedStem && processor.transcription().size() == numHits
                       && blocker.existsAsFile(),
                   "書けなかった後も、打点と元のステムは前のまま");
            saveSnapshot (editor.get(), snapshots, "5_failed.png");
        }

        std::cout << "3. 解析の途中で、プロセッサーを壊す" << std::endl;
        const auto job3 = work.getChildFile ("job3");
        double destroySeconds = 0.0;
        {
            auto processor = std::make_unique<DrumSamplerAudioProcessor>();
            processor->setRateAndBufferSizeDetails (44100.0, 512);
            processor->prepareToPlay (44100.0, 512);
            error.clear();
            const bool started3 = processor->startAnalysis (stem, model, job3, error);
            check (started3, "解析を始められる " + text (error));
            const bool reached = pumpUntil ([&] { const auto s = processor->analysisStatus(); return ! s.running || s.stage == drum::AnalysisStage::separating; }, 120.0);
            check (reached && processor->analysisStatus().running, "パート分けの途中まで進む");
            const double destroyAt = nowSeconds();
            processor.reset();
            destroySeconds = nowSeconds() - destroyAt;
        }
        check (destroySeconds < 5.0, "止まるのを待って壊れる（" + number (destroySeconds, 2) + " 秒）");
        pumpFor (0.3); // 壊した後に、残っていた知らせが届いても落ちない
        check (! job3.getChildFile ("kit.json").exists(), "結果のフォルダはできない");

        std::cout << "6. 採譜の段の途中で中止する" << std::endl;
        {
            // 解析の関数を、じかに呼ぶ。進み具合の関数は、採譜の段の 50 回目の知らせで、false を返す。採譜の段は、間引きと対数メルの
            // 間も、この関数を呼ぶ（段の頭の 1 回しか呼ばなければ、50 回目は来ないので、解析は、最後まで進む ＝ ここが × になる）
            drum::StemAnalysisRequest request;
            request.stem = stem;
            request.model = model;
            request.outputDir = work.getChildFile ("job6");
            int transcribingCalls = 0, callsAfterStop = 0;
            bool stopRequested = false;
            const auto result = drum::analyzeStem (request, [&] (drum::AnalysisStage stage, double)
            {
                if (stopRequested)
                {
                    ++callsAfterStop;
                    return false;
                }
                if (stage == drum::AnalysisStage::transcribing && ++transcribingCalls == 50)
                    stopRequested = true;
                return ! stopRequested;
            });
            check (result.cancelled && ! result.ok && transcribingCalls == 50 && callsAfterStop == 0,
                   "採譜の段の 50 回目の知らせで止めると、そこで止まる（その後の知らせ " + std::to_string (callsAfterStop) + " 回）" + text (result.error));
            check (! request.outputDir.getChildFile ("kit.json").exists(), "結果のフォルダは、できない");
        }

        std::cout << "7. 2 つのプラグインが、同時に解析する" << std::endl;
        {
            // DAW で、2 つのトラックにプラグインを置いて、続けて「解析」を押した場面。解析のスレッドは、プラグインごとに 1 本。
            // ONNX Runtime と、その読み込みの状態は、プロセスに 1 つで、2 つの解析が、同時に使う。同じステムなので、結果は、
            // 1 つずつ解析したとき（1 の job1）と、バイト単位で同じはず（analysis.json は、所要時間が入るので、比べない）
            DrumSamplerAudioProcessor first, second;
            for (auto* p : { &first, &second })
            {
                p->setRateAndBufferSizeDetails (44100.0, 512);
                p->prepareToPlay (44100.0, 512);
            }
            AudioRunner audioFirst (first), audioSecond (second);
            const auto job7a = work.getChildFile ("job7a");
            const auto job7b = work.getChildFile ("job7b");
            juce::String errorFirst, errorSecond;
            const double start7 = nowSeconds();
            const bool startedFirst = first.startAnalysis (stem, model, job7a, errorFirst);
            const bool startedSecond = second.startAnalysis (stem, model, job7b, errorSecond);
            check (startedFirst && startedSecond, "2 つとも始められる（ほかのプラグインが解析の途中でも） " + text (errorFirst) + text (errorSecond));
            bool separatingTogether = false;
            const bool finished7 = pumpUntil ([&]
            {
                const auto statusFirst = first.analysisStatus();
                const auto statusSecond = second.analysisStatus();
                if (statusFirst.running && statusSecond.running && statusFirst.stage == drum::AnalysisStage::separating
                    && statusSecond.stage == drum::AnalysisStage::separating)
                    separatingTogether = true;
                return ! statusFirst.running && ! statusSecond.running;
            }, 900.0);
            check (finished7, "2 つとも終わる（" + number (nowSeconds() - start7, 1) + " 秒）");
            check (separatingTogether, "2 つの解析が、同じ時に、パート分けの段にいた（同時に動いた）");
            check (first.currentKitFile() == job7a.getChildFile ("kit.json") && second.currentKitFile() == job7b.getChildFile ("kit.json"),
                   "それぞれ、自分の結果のキットを読み込む");
            const auto job1 = work.getChildFile ("job1");
            const juce::StringArray skip { "analysis.json" };
            const auto differenceFirst = folderDifference (job1, job7a, skip);
            const auto differenceSecond = folderDifference (job1, job7b, skip);
            check (differenceFirst.empty() && differenceSecond.empty(),
                   "結果は、2 つとも、1 つずつ解析したとき（1 の結果）と、バイト単位で同じ " + differenceFirst + " " + differenceSecond);
        }

        std::cout << "8. 2 つのプラグインが解析している間に、片方を中止する・閉じる" << std::endl;
        for (const bool close : { false, true })
        {
            // DAW で、片方の解析を中止する（close が false）、片方のプラグインをトラックから外す（true）場面。止める合図は、
            // プラグインごと。残った方の解析は、そのまま最後まで進んで、結果は、1 つずつ解析したとき（1 の job1）と、バイト単位で同じはず
            const std::string scene = close ? "閉じる: " : "中止する: ";
            auto leaving = std::make_unique<DrumSamplerAudioProcessor>();
            DrumSamplerAudioProcessor staying;
            for (auto* p : { leaving.get(), &staying })
            {
                p->setRateAndBufferSizeDetails (44100.0, 512);
                p->prepareToPlay (44100.0, 512);
            }
            auto audioLeaving = std::make_unique<AudioRunner> (*leaving);
            AudioRunner audioStaying (staying);
            const auto jobLeaving = work.getChildFile (close ? "job8_closed" : "job8_cancelled");
            const auto jobStaying = work.getChildFile (close ? "job8_beside_closed" : "job8_beside_cancelled");
            juce::String errorLeaving, errorStaying;
            const bool startedLeaving = leaving->startAnalysis (stem, model, jobLeaving, errorLeaving);
            const bool startedStaying = staying.startAnalysis (stem, model, jobStaying, errorStaying);
            check (startedLeaving && startedStaying, scene + "2 つとも始められる " + text (errorLeaving) + text (errorStaying));
            const bool reachedTogether = pumpUntil ([&]
            {
                const auto statusLeaving = leaving->analysisStatus();
                const auto statusStaying = staying.analysisStatus();
                return ! statusLeaving.running || ! statusStaying.running
                       || (statusLeaving.stage == drum::AnalysisStage::separating && statusStaying.stage == drum::AnalysisStage::separating);
            }, 300.0);
            check (reachedTogether && leaving->analysisStatus().running && staying.analysisStatus().running,
                   scene + "2 つとも、パート分けの途中まで進む");
            const double leaveAt = nowSeconds();
            bool left = false;
            if (close)
            {
                audioLeaving.reset(); // DAW は、音の処理を止めてから、プラグインを壊す
                leaving.reset();
                left = true;
            }
            else
            {
                leaving->cancelAnalysis();
                left = pumpUntil ([&] { return ! leaving->analysisStatus().running; }, 60.0)
                       && leaving->analysisMessage().startsWith (drum::utf8 ("解析を中止した"));
            }
            const double leaveSeconds = nowSeconds() - leaveAt;
            const bool stayingWasRunning = staying.analysisStatus().running;
            check (left && leaveSeconds < 15.0, scene + "片方は、すぐ止まる（" + number (leaveSeconds, 2) + " 秒）");
            const bool finished8 = pumpUntil ([&] { return ! staying.analysisStatus().running; }, 900.0);
            const bool loaded8 = finished8 && staying.currentKitFile() == jobStaying.getChildFile ("kit.json");
            check (loaded8, scene + "残った方は、最後まで進んで、自分の結果のキットを読み込む（片方が止まった時、残った方は、"
                                + (stayingWasRunning ? "まだ解析の途中" : "もう終わっていた") + "）"
                                + (loaded8 ? std::string() : " 知らせ: " + text (staying.analysisMessage())));
            const juce::StringArray skip { "analysis.json" };
            const auto difference = folderDifference (work.getChildFile ("job1"), jobStaying, skip);
            check (difference.empty(), scene + "残った方の結果は、1 つずつ解析したとき（1 の結果）と、バイト単位で同じ " + difference);
            check (! jobLeaving.getChildFile ("kit.json").exists() && (close || leaving->currentKitFile() != jobLeaving.getChildFile ("kit.json")),
                   scene + "止めた方の結果のフォルダは、できない");
            pumpFor (0.3); // 壊した後に、残っていた知らせが届いても落ちない
        }

        std::cout << "10. 解析の途中で、保存した状態を読み込む" << std::endl;
        {
            // DAW で、解析の途中に、プリセットを切り替えた・「元に戻す」を押した場面: ホストが、前に保存した状態を渡してくる
            // （メッセージスレッドからとは、限らない）。決まり: 状態のキット・打点・元のステムは、渡された時に（別のスレッドからなら、
            // メッセージスレッドに回ってから）載る。解析は、止まらずに続いて、終わったら、できたキットに切り替わる（後から起きた方が残る）
            const auto job1 = work.getChildFile ("job1");
            const auto otherStem = work.getChildFile ("other_stem" + stem.getFileExtension()); // 2 で作った写し（中身は同じ。場所が違う）
            // 保存しておく状態: 1 のキットと打点。元のステムは、写しの方（解析するステムとは、別のファイル ＝ 解析が先に読み始めた
            // ステムの読み込みを、止めて、入れ替える場面になる）
            juce::MemoryBlock saved;
            int savedHits = 0;
            {
                DrumSamplerAudioProcessor source;
                source.setRateAndBufferSizeDetails (44100.0, 512);
                source.prepareToPlay (44100.0, 512);
                juce::String loadError;
                const bool loadedKit = source.loadKit (job1.getChildFile ("kit.json"), loadError);
                source.setStemFile (otherStem);
                const bool loadedStem = pumpUntil ([&] { return source.stemAudio() != nullptr || source.stemMessage().isNotEmpty(); }, 120.0);
                savedHits = source.transcription().size();
                source.getStateInformation (saved);
                check (loadedKit && loadedStem && source.stemAudio() != nullptr && source.stemAudio()->file == otherStem && savedHits > 0,
                       "保存しておく状態を作る（1 のキット、打点 " + std::to_string (savedHits) + " 個、元のステムは、写し） " + text (loadError));
            }
            for (const bool otherThread : { false, true })
            {
                const std::string scene = otherThread ? "別のスレッドから: " : "メッセージスレッドから: ";
                DrumSamplerAudioProcessor processor;
                processor.setRateAndBufferSizeDetails (44100.0, 512);
                processor.prepareToPlay (44100.0, 512);
                AudioRunner audio (processor);
                const auto job10 = work.getChildFile (otherThread ? "job10_other_thread" : "job10");
                const auto restoredKit = job1.getChildFile ("kit.json");
                const auto analysedKit = job10.getChildFile ("kit.json");
                juce::String error10;
                const bool started10 = processor.startAnalysis (stem, model, job10, error10);
                check (started10, scene + "解析を始められる " + text (error10));
                // 解析の終わりの知らせは、メッセージを配るまで届かない ＝ ここから、次にメッセージを配るまでは、必ず「解析の途中」
                if (otherThread)
                {
                    std::thread host ([&processor, &saved] { processor.setStateInformation (saved.getData(), (int) saved.getSize()); });
                    host.join();
                    check (processor.analysisStatus().running && processor.currentKitFile() == juce::File() && processor.transcription().size() == 0,
                           scene + "渡された時には、キットと打点を読み込まない（メッセージスレッドに回す）。解析は、続く");
                }
                else
                {
                    processor.setStateInformation (saved.getData(), (int) saved.getSize());
                    check (processor.analysisStatus().running && processor.currentKitFile() == restoredKit
                               && processor.transcription().size() == savedHits && processor.stemFile() == otherStem,
                           scene + "渡された時に、状態のキット・打点・元のステムの場所になる。解析は、続く");
                }
                // 状態の元のステム（写し）が載るまで待つ。別のスレッドからのときは、この間に、状態が、メッセージスレッドに回ってくる
                bool sawRestored = false;
                pumpUntil ([&]
                {
                    const auto shown = processor.stemAudio();
                    if (processor.analysisStatus().running && processor.currentKitFile() == restoredKit && shown != nullptr && shown->file == otherStem)
                        sawRestored = true;
                    return sawRestored || ! processor.analysisStatus().running;
                }, 300.0);
                // ステムを読むのは、解析より、ずっと短い（10 秒のステムで、数十ミリ秒と、1 秒あまり）ので、解析が終わる前に、載る
                check (sawRestored && processor.transcription().size() == savedHits && processor.stemFile() == otherStem && processor.stemMessage().isEmpty(),
                       scene + "解析の途中に、状態のキット・打点・元のステム（写し）が載っている" + (sawRestored ? "" : "（載る前に、解析が終わった）"));
                const bool finished10 = pumpUntil ([&] { return ! processor.analysisStatus().running; }, 900.0);
                pumpUntil ([&] { return processor.stemAudio() != nullptr || processor.stemMessage().isNotEmpty(); }, 120.0);
                pumpFor (0.3); // 残っている知らせ（別のスレッドから渡した状態など）が、全部届くまで
                pumpUntil ([&] { return processor.stemAudio() != nullptr || processor.stemMessage().isNotEmpty(); }, 120.0);
                drum::HitList analysedHits;
                juce::String hitsError;
                const bool readHits = drum::readHitsMidi (job10.getChildFile ("hits.mid"), analysedHits, hitsError);
                const auto shownStem = processor.stemAudio();
                const auto shownStemFile = shownStem != nullptr ? shownStem->file : juce::File();
                // 後から起きた方が残る。キット・打点・元のステムは、同じ組のもの（解析の結果の組か、状態の組）
                const bool analysisLast = processor.currentKitFile() == analysedKit && processor.stemFile() == stem && shownStemFile == stem
                                          && readHits && processor.transcription().size() == (int) analysedHits.size();
                const bool restoreLast = processor.currentKitFile() == restoredKit && processor.stemFile() == otherStem && shownStemFile == otherStem
                                         && processor.transcription().size() == savedHits;
                // メッセージスレッドから渡したときは、順が決まっている（状態 → 解析の結果）。別のスレッドからのときは、状態が回ってくるのと、
                // 解析が終わるのと、どちらが後でもよい（ふつうは、解析が後）
                check (finished10 && ((analysisLast && ! processor.transcription().isEdited()) || (otherThread && restoreLast)),
                       scene + "解析が終わると、できたキット・打点・元のステムに切り替わる（残ったのは、"
                           + (analysisLast ? "解析の結果" : restoreLast ? "状態" : "どちらの組でもない") + "）" + text (hitsError));
                const auto difference10 = folderDifference (job1, job10, { "analysis.json" });
                check (difference10.empty(), scene + "解析の結果は、1 の結果と、バイト単位で同じ " + difference10);
                // 保存し直した状態は、いま載っている組を指す
                juce::MemoryBlock resaved;
                processor.getStateInformation (resaved);
                DrumSamplerAudioProcessor reopened;
                reopened.setRateAndBufferSizeDetails (44100.0, 512);
                reopened.prepareToPlay (44100.0, 512);
                reopened.setStateInformation (resaved.getData(), (int) resaved.getSize());
                check (reopened.currentKitFile() == processor.currentKitFile() && reopened.stemFile() == processor.stemFile()
                           && reopened.transcription().size() == processor.transcription().size(),
                       scene + "保存し直した状態を開くと、同じキット・打点・元のステムの場所になる");
                audio.takePeak();
                pumpFor (0.5);
                check (audio.takePeak() > 1.0e-3f, scene + "音を鳴らす処理は、回り続けて、キットが鳴る");
            }

            // 解析が終わった直後（終わりの知らせが、メッセージスレッドに届く前）に、別のスレッドから、キットを読み込まない状態（キットが
            // 見つからない／仮の音で保存した）が渡された場面。届く順は、解析の終わり（できたキットを読み込む）→ 渡された状態（仮の音に
            // なる）。後から起きたのは、状態 ＝ 保存用のキットの場所も、状態のもの（見つからない場所／空）でなければならない
            // （解析の結果のキットの場所が残ると、鳴っているのは仮の音なのに、保存して開き直すと、解析の結果のキットと、状態の打点、
            // という、食い違った組になる。2026-12-26 まで、そうなっていた）
            const auto kitPathInState = [] (DrumSamplerAudioProcessor& p)
            {
                juce::MemoryBlock block;
                p.getStateInformation (block);
                const auto xml = juce::AudioProcessor::getXmlFromBinary (block.getData(), (int) block.getSize());
                return xml != nullptr ? xml->getStringAttribute ("kitPath", "?") : juce::String ("?");
            };
            const auto movable = work.getChildFile ("job10_kit_to_move");
            const auto movedAway = work.getChildFile ("job10_kit_moved_away");
            const auto movableKit = movable.getChildFile ("kit.json");
            for (const bool builtIn : { false, true })
            {
                const std::string scene = builtIn ? "解析が終わった直後に、仮の音の状態: " : "解析が終わった直後に、キットの見つからない状態: ";
                // 渡す状態を作る
                juce::MemoryBlock given;
                int givenHits = 0;
                {
                    DrumSamplerAudioProcessor source;
                    source.setRateAndBufferSizeDetails (44100.0, 512);
                    source.prepareToPlay (44100.0, 512);
                    if (! builtIn)
                    {
                        // 1 のキットの写しを読み込んで、保存する。その後、写しのフォルダを動かす（状態のキットは、見つからなくなる）
                        juce::String loadError;
                        const bool copied = job1.copyDirectoryTo (movable);
                        const bool loadedKit = copied && source.loadKit (movableKit, loadError);
                        source.setStemFile (otherStem);
                        pumpUntil ([&] { return source.stemAudio() != nullptr || source.stemMessage().isNotEmpty(); }, 120.0);
                        givenHits = source.transcription().size();
                        source.getStateInformation (given);
                        const bool moved = movable.moveFileTo (movedAway);
                        check (loadedKit && givenHits > 0 && moved && ! movableKit.existsAsFile(),
                               scene + "渡す状態を作って、そのキットのフォルダを動かす " + text (loadError));
                    }
                    else
                    {
                        source.getStateInformation (given); // 作ったばかりのプラグイン（仮の音。打点も、元のステムも無い）
                    }
                }
                DrumSamplerAudioProcessor processor;
                processor.setRateAndBufferSizeDetails (44100.0, 512);
                processor.prepareToPlay (44100.0, 512);
                AudioRunner audio (processor);
                const auto job = work.getChildFile (builtIn ? "job10_then_built_in" : "job10_then_missing_kit");
                const auto analysedKit = job.getChildFile ("kit.json");
                juce::String errorStart;
                const bool started = processor.startAnalysis (stem, model, job, errorStart);
                check (started, scene + "解析を始められる " + text (errorStart));
                // メッセージを配らずに、解析のスレッドが、結果を書き終えるのを待つ（書き終えると、進み具合が、書き出しの段の 1.0 になって、
                // すぐ後に、終わりの知らせを、メッセージスレッドに送る）。配らないので、知らせは、届かないまま
                const double waitStart = nowSeconds();
                bool wrote = false;
                while (! wrote && nowSeconds() - waitStart < 300.0)
                {
                    const auto status = processor.analysisStatus();
                    wrote = status.stage == drum::AnalysisStage::writing && status.progress >= 1.0;
                    if (! wrote)
                        juce::Thread::sleep (10);
                }
                juce::Thread::sleep (500); // 終わりの知らせを送るまで（書き終えてから、数行の仕事。余裕を見る）
                check (wrote && processor.analysisStatus().running && processor.currentKitFile() == juce::File(),
                       scene + "解析のスレッドは、結果を書き終えた。終わりの知らせは、まだ届いていない（" + number (nowSeconds() - waitStart, 1) + " 秒）");
                std::thread host ([&processor, &given] { processor.setStateInformation (given.getData(), (int) given.getSize()); });
                host.join();
                const auto expectedPath = builtIn ? juce::String() : movableKit.getFullPathName();
                check (kitPathInState (processor) == expectedPath, scene + "渡された直後に保存すると、渡された状態のキットの場所が出ていく");
                // メッセージを配る: 解析の終わり → 渡された状態、の順に届く
                const bool finished = pumpUntil ([&] { return ! processor.analysisStatus().running; }, 60.0);
                pumpFor (0.3);
                pumpUntil ([&] { return processor.stemFile() == juce::File() || processor.stemAudio() != nullptr || processor.stemMessage().isNotEmpty(); }, 120.0);
                const auto pathAfter = kitPathInState (processor);
                const bool restoreLast = processor.currentKitFile() == juce::File() && processor.currentKit() != nullptr
                                         && processor.missingKitPath() == expectedPath && processor.transcription().size() == givenHits
                                         && processor.stemFile() == (builtIn ? juce::File() : otherStem);
                const bool analysisLast = processor.currentKitFile() == analysedKit && processor.stemFile() == stem;
                // 順は、ふつう、解析の終わり → 状態（残るのは、状態）。逆（解析のスレッドが、0.5 秒たっても、知らせを送っていなかった）でも、
                // 同じ組になっていればよい
                check (finished && ((restoreLast && pathAfter == expectedPath) || (analysisLast && pathAfter == analysedKit.getFullPathName())),
                       scene + "鳴っているキットと、保存用のキットの場所が、同じ組（残ったのは、"
                           + (restoreLast ? "状態" : analysisLast ? "解析の結果" : "どちらの組でもない") + "。保存用のキットの場所: "
                           + (pathAfter.isEmpty() ? std::string ("空") : text (pathAfter)) + "）");
                const auto difference = folderDifference (job1, job, { "analysis.json" });
                check (difference.empty(), scene + "解析の結果は、1 の結果と、バイト単位で同じ " + difference);
                if (! builtIn)
                {
                    // 見つからないまま保存し直しても、場所は失わない（フォルダが戻れば、次に開いたときに読める）
                    juce::MemoryBlock resaved;
                    processor.getStateInformation (resaved);
                    const bool movedBack = movedAway.moveFileTo (movable);
                    DrumSamplerAudioProcessor reopened;
                    reopened.setRateAndBufferSizeDetails (44100.0, 512);
                    reopened.prepareToPlay (44100.0, 512);
                    reopened.setStateInformation (resaved.getData(), (int) resaved.getSize());
                    check (movedBack && (! restoreLast || (reopened.currentKitFile() == movableKit && reopened.missingKitPath().isEmpty()
                                                             && reopened.transcription().size() == givenHits)),
                           scene + "キットのフォルダを戻して、保存し直した状態を開くと、状態のキットと打点が読み込まれる");
                }
                audio.takePeak();
                pumpFor (0.5);
                check (audio.takePeak() > 1.0e-3f, scene + "音を鳴らす処理は、回り続けて、キットが鳴る");
            }
        }

        if (checkSettings)
        {
            std::cout << "5. 採譜モデルの場所を覚える" << std::endl;
            const auto chosen = work.getChildFile (drum::utf8 ("日本語のモデル")).getChildFile ("model.onnx"); // ファイルは無くてよい
            juce::File before;
            {
                DrumSamplerAudioProcessor earlier; // 先に開いていたプラグイン
                before = earlier.transcriberModel();
                DrumSamplerAudioProcessor first;
                first.setTranscriberModel (chosen);
                check (first.transcriberModel() == chosen, "選んだ場所が返る");
                DrumSamplerAudioProcessor later; // 後から開いたプラグイン
                check (later.transcriberModel() == chosen, "後から作ったプロセッサーも、同じ場所を読む: " + text (later.transcriberModel().getFullPathName()));
                if (before == juce::File())
                    check (earlier.transcriberModel() == chosen, "先に作ってあったプロセッサーも、まだ選んでいなければ読み直す");
            }
            {
                DrumSamplerAudioProcessor last;
                last.setTranscriberModel (before); // 元の値に戻す
                DrumSamplerAudioProcessor again;
                check (again.transcriberModel() == before, "元の値に戻す（" + (before == juce::File() ? std::string ("選んでいない") : text (before.getFullPathName())) + "）");
            }

            std::cout << "9. 画面と同じ呼び方で解析する（採譜モデルは、覚えた場所から。結果は、利用者の Documents の下）" << std::endl;
            juce::File made; // この節が作った、結果のフォルダ（確かめが通ったときだけ入れる。終わりに、これだけを消す）
            {
                DrumSamplerAudioProcessor processor;
                processor.setRateAndBufferSizeDetails (44100.0, 512);
                processor.prepareToPlay (44100.0, 512);
                const auto modelBefore = processor.transcriberModel();
                processor.setTranscriberModel (model);
                const auto kits = DrumSamplerAudioProcessor::kitsFolder();
                std::cout << "    キットの置き場: " << text (kits.getFullPathName()) << std::endl;
                juce::String error9;
                const double start9 = nowSeconds();
                const bool started9 = processor.startAnalysis (stem, error9);
                check (started9, "始められる " + text (error9));
                const bool finished9 = pumpUntil ([&] { return ! processor.analysisStatus().running; }, 600.0);
                const auto kitFile = processor.currentKitFile();
                const auto folder = kitFile.getParentDirectory();
                // フォルダの名前の決まり（PluginProcessor.cpp の startAnalysis）を、ここにも書く（決まりが変わったら、ここで気付く）
                const auto prefix = juce::File::createLegalFileName (stem.getParentDirectory().getFileName() + "_" + stem.getFileNameWithoutExtension())
                                        .substring (0, 60).trim() + "_";
                const bool inKits = finished9 && kitFile.getFileName() == "kit.json" && folder.getParentDirectory() == kits
                                    && folder.getFileName().startsWith (prefix) && folder.getFileName().length() == prefix.length() + 15;
                check (inKits, "解析が終わって、置き場の下の、決まりの名前のフォルダのキットが読み込まれる（" + number (nowSeconds() - start9, 1) + " 秒）: "
                                   + text (folder.getFullPathName()) + (inKits ? std::string() : "。知らせ: " + text (processor.analysisMessage())));
                check (inKits && processor.analysisFolder() == folder && processor.stemFile() == stem && processor.transcription().size() > 0,
                       "結果のフォルダを覚えていて、打点と元のステムも載る");
                const auto difference9 = inKits ? folderDifference (work.getChildFile ("job1"), folder, { "analysis.json" }) : std::string ("（比べていない）");
                check (difference9.empty(), "結果は、1 の結果と、バイト単位で同じ " + difference9);
                processor.setTranscriberModel (modelBefore); // 元の値に戻す
                DrumSamplerAudioProcessor again;
                check (again.transcriberModel() == modelBefore, "採譜モデルの場所を、元の値に戻す");
                if (inKits)
                    made = folder;
            }
            // 片づけ（プロセッサーを壊した後で）: この節が作ったフォルダだけを消す（置き場のほかのフォルダには、触らない）
            if (made != juce::File())
                check (made.deleteRecursively() && ! made.exists(), "作った結果のフォルダを消す（プロセッサーを閉じた後は、中のファイルを、誰も開いていない）");
        }

        std::cout << (failures == 0 ? "合格" : "不合格") << std::endl;
        return failures == 0 ? 0 : 1;
    }
}

// Windows は、引数を UTF-16 で受け取る（日本語のファイル名を、コンソールの文字コードに依らず正しく受け取る）
#if defined (_WIN32)
int wmain (int argc, wchar_t** argv)
{
    juce::StringArray args;
    for (int i = 1; i < argc; ++i)
        args.add (juce::String (argv[i]));
    return run (args);
}
#else
int main (int argc, char** argv)
{
    juce::StringArray args;
    for (int i = 1; i < argc; ++i)
        args.add (juce::String (juce::CharPointer_UTF8 (argv[i])));
    return run (args);
}
#endif
