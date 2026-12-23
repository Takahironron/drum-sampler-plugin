#include "AnalysisPage.h"

#include "Analysis/MidiFile.h"
#include "UiCommon.h"

#include <cmath>

namespace drum
{
    namespace
    {
        const char* const stemPatterns = "*.wav;*.aif;*.aiff;*.flac;*.ogg";
        constexpr int detailWidth = 264; // 右の詳細欄の幅

        bool isStemFile (const juce::File& file)
        {
            return file.hasFileExtension ("wav;aif;aiff;flac;ogg");
        }

        juce::String tempoText (double bpm)
        {
            return juce::approximatelyEqual (bpm, std::round (bpm)) ? juce::String (juce::roundToInt (bpm)) : juce::String (bpm, 2);
        }

        void setUpLabel (juce::Label& label, const juce::String& text, float size, juce::Colour colour,
                         juce::Justification justification = juce::Justification::centredLeft)
        {
            label.setText (text, juce::dontSendNotification);
            label.setFont (juce::FontOptions (size));
            label.setColour (juce::Label::textColourId, colour);
            label.setJustificationType (justification);
            label.setMinimumHorizontalScale (0.7f);
            label.setBorderSize ({ 0, 0, 0, 0 });
        }
    }

    /** MIDI を DAW へ渡す箱: ここからなぞり始めると、いまの打点を MIDI ファイルに書いて、そのファイルを OS のドラッグで運ぶ
        （DAW のトラックに落とすと、MIDI のクリップになる）。 */
    class AnalysisPage::MidiDragBox final : public juce::Component,
                                            public juce::SettableTooltipClient
    {
    public:
        explicit MidiDragBox (AnalysisPage& p) : page (p) {}

        void setAvailable (bool canDrag)
        {
            if (available == canDrag)
                return;
            available = canDrag;
            if (isVisible())
                updateMouseCursor(); // マウスが乗っていれば、カーソルを直す
            repaint();
        }

        // 手の形のカーソル（「ここから持っていける」）。JUCE は、カーソルの値を作った時点で OS の資源を取るので、持っておかずに、
        // マウスが乗ったときに作る（画面を開いただけでは作らない）
        juce::MouseCursor getMouseCursor() override
        {
            return available ? juce::MouseCursor (juce::MouseCursor::DraggingHandCursor) : juce::MouseCursor (juce::MouseCursor::NormalCursor);
        }

        void paint (juce::Graphics& g) override
        {
            const auto area = getLocalBounds().toFloat().reduced (1.0f);
            g.setColour (juce::Colour (ui::onArgb).withAlpha (available ? (hover ? 0.6f : 0.38f) : 0.12f));
            g.fillRoundedRectangle (area, 5.0f);
            // 点線の枠: 「ここから持っていける」
            juce::Path outline, dashed;
            outline.addRoundedRectangle (area, 5.0f);
            const float dashes[] = { 5.0f, 4.0f };
            juce::PathStrokeType (1.2f).createDashedStroke (dashed, outline, dashes, 2);
            g.setColour (juce::Colours::white.withAlpha (available ? 0.75f : 0.25f));
            g.fillPath (dashed);
            g.setColour (juce::Colours::white.withAlpha (available ? 1.0f : 0.4f));
            g.setFont (juce::FontOptions (13.0f));
            g.drawFittedText (utf8 ("ここからドラッグして\nDAW のトラックへ"), getLocalBounds().reduced (6), juce::Justification::centred, 2);
        }

        void mouseEnter (const juce::MouseEvent&) override
        {
            hover = true;
            repaint();
        }

        void mouseExit (const juce::MouseEvent&) override
        {
            hover = false;
            repaint();
        }

        void mouseDown (const juce::MouseEvent&) override { dragging = false; }
        void mouseUp (const juce::MouseEvent&) override { dragging = false; }

        void mouseDrag (const juce::MouseEvent& e) override
        {
            if (dragging || ! available || e.getDistanceFromDragStart() < 5)
                return;
            dragging = true; // このなぞりの間は、1 回だけ（書けなかったときも、繰り返さない）
            juce::String error;
            const auto file = page.processor.exportMidiForDrag (error);
            if (file == juce::File())
            {
                page.message (error);
                return;
            }
            page.message (utf8 ("MIDI を書いた（テンポ ") + tempoText (page.processor.exportTempo()) + " BPM）: " + file.getFullPathName());
            // OS のドラッグは、JUCE が裏で動かす。終わったら（落とした、やめた）、次のドラッグを受けられるようにする
            const juce::Component::SafePointer<MidiDragBox> safe (this);
            juce::DragAndDropContainer::performExternalDragDropOfFiles ({ file.getFullPathName() }, false, this, [safe]
            {
                if (safe != nullptr)
                    safe->dragging = false;
            });
        }

    private:
        AnalysisPage& page;
        bool available = false, hover = false, dragging = false;
    };

    AnalysisPage::AnalysisPage (DrumSamplerAudioProcessor& p) : processor (p), timeline (p)
    {
        // ---- 上の段 ----
        analyzeButton.setButtonText (utf8 ("ステムを解析…"));
        analyzeButton.setTooltip (utf8 ("ドラムのステム（WAV など）を選んで解析し、できたキットを読み込む。ファイルをこの画面に落としてもよい"));
        analyzeButton.onClick = [this] { chooseStemToAnalyze(); };
        addAndMakeVisible (analyzeButton);

        loadButton.setButtonText (utf8 ("kit.json を読む"));
        loadButton.setTooltip (utf8 ("前に解析したキット（か、Python の解析が作ったキット）を読む。打点（hits.mid）と、元のステムの場所も読む"));
        loadButton.onClick = [this] { chooseKit(); };
        addAndMakeVisible (loadButton);

        builtInButton.setButtonText (utf8 ("仮の音に戻す"));
        builtInButton.onClick = [this]
        {
            processor.useBuiltInKit();
            message ({});
        };
        addAndMakeVisible (builtInButton);

        folderButton.setButtonText (utf8 ("キットのフォルダを開く"));
        folderButton.setTooltip (utf8 ("kit.json、解析の結果の打点（hits.mid）、analysis.json のあるフォルダを開く"));
        folderButton.onClick = [this]
        {
            const auto folder = processor.currentKitFile().getParentDirectory();
            if (folder.isDirectory())
                folder.startAsProcess();
        };
        addAndMakeVisible (folderButton);

        modelButton.setButtonText (utf8 ("選ぶ…"));
        modelButton.setTooltip (utf8 ("採譜モデル（.onnx。同じ名前の .json が隣に要る）を選ぶ"));
        modelButton.onClick = [this] { chooseModel (false); };
        addAndMakeVisible (modelButton);

        setUpLabel (modelLabel, {}, 12.0f, juce::Colours::lightgrey, juce::Justification::centredRight);
        addAndMakeVisible (modelLabel);

        // ---- ステムの段 ----
        setUpLabel (stemLabel, {}, 12.0f, juce::Colours::lightgrey);
        addAndMakeVisible (stemLabel);

        stemButton.setButtonText (utf8 ("ステムを選ぶ…"));
        stemButton.setTooltip (utf8 ("聞き比べる「元のステム」を選び直す（キットのフォルダだけを持ってきたとき、ステムを動かしたとき）。解析はしない"));
        stemButton.onClick = [this] { chooseStemForPreview(); };
        addAndMakeVisible (stemButton);

        zoomOutButton.setButtonText ("-");
        zoomOutButton.setTooltip (utf8 ("縮小（Ctrl ＋ ホイールでも）"));
        zoomOutButton.onClick = [this] { timeline.zoom (2.0); };
        addAndMakeVisible (zoomOutButton);
        zoomInButton.setButtonText ("+");
        zoomInButton.setTooltip (utf8 ("拡大（Ctrl ＋ ホイールでも）"));
        zoomInButton.onClick = [this] { timeline.zoom (0.5); };
        addAndMakeVisible (zoomInButton);
        zoomAllButton.setButtonText (utf8 ("全体"));
        zoomAllButton.setTooltip (utf8 ("曲の全体を見る"));
        zoomAllButton.onClick = [this] { timeline.showAll(); };
        addAndMakeVisible (zoomAllButton);

        timeline.onSelectionChanged = [this] { updateDetail(); };
        addAndMakeVisible (timeline);

        // ---- 詳細欄 ----
        setUpLabel (summaryLabel, {}, 13.0f, juce::Colours::white);
        addAndMakeVisible (summaryLabel);
        setUpLabel (hitTitle, utf8 ("選んだ打"), 13.0f, juce::Colours::white);
        addAndMakeVisible (hitTitle);
        setUpLabel (hintLabel, utf8 ("打を押すと選べて、ここで種類・時刻・強さを直せる。\nなぞると時刻と種類が動く。\nレーンの空いた所をダブルクリックすると、打を足せる。"),
                    12.0f, juce::Colours::lightgrey, juce::Justification::topLeft);
        addAndMakeVisible (hintLabel);

        setUpLabel (classLabel, utf8 ("種類"), 12.0f, juce::Colours::lightgrey);
        addChildComponent (classLabel);
        for (int c = 0; c < kit::numStrips; ++c)
            classBox.addItem (ui::stripLabel (c), c + 1);
        classBox.onChange = [this]
        {
            const int cls = classBox.getSelectedId() - 1;
            const int index = timeline.selectedHit();
            const auto hits = processor.transcription().hits();
            if (cls < 0 || ! juce::isPositiveAndBelow (index, (int) hits->size()) || (*hits)[(size_t) index].cls == cls)
                return;
            const int velocity = hitVelocity ((*hits)[(size_t) index]);
            timeline.setSelectedClass (cls);
            processor.audition (analysis::midiNoteForClass (cls), velocity);
        };
        addChildComponent (classBox);

        setUpLabel (timeLabel, utf8 ("時刻"), 12.0f, juce::Colours::lightgrey);
        addChildComponent (timeLabel);
        setUpLabel (timeEdit, {}, 13.0f, juce::Colours::white);
        timeEdit.setEditable (true);
        timeEdit.setColour (juce::Label::backgroundColourId, juce::Colours::black.withAlpha (0.25f));
        timeEdit.setColour (juce::Label::outlineColourId, juce::Colours::white.withAlpha (0.2f));
        timeEdit.setBorderSize ({ 1, 6, 1, 6 });
        timeEdit.setTooltip (utf8 ("ステムの頭からの秒。押すと、数字で直せる"));
        timeEdit.onTextChange = [this]
        {
            const auto text = timeEdit.getText().retainCharacters ("0123456789.");
            if (text.isNotEmpty())
                timeline.setSelectedTime (text.getDoubleValue());
            updateDetail(); // 読めない文字を入れたときも、元の値の表示に戻す
        };
        addChildComponent (timeEdit);
        setUpLabel (timeUnitLabel, utf8 ("秒"), 12.0f, juce::Colours::lightgrey);
        addChildComponent (timeUnitLabel);

        setUpLabel (velocityLabel, utf8 ("強さ"), 12.0f, juce::Colours::lightgrey);
        addChildComponent (velocityLabel);
        velocitySlider.setSliderStyle (juce::Slider::LinearHorizontal);
        velocitySlider.setRange (1.0, 127.0, 1.0);
        velocitySlider.setTextBoxStyle (juce::Slider::TextBoxRight, false, 44, 22);
        velocitySlider.setTooltip (utf8 ("MIDI の強さ（1〜127）。キットの、その強さの音が鳴る"));
        velocitySlider.onDragStart = [this]
        {
            velocityDragging = true;
            processor.beginHitGesture(); // なぞっている間の変更を、1 つの履歴にまとめる
        };
        velocitySlider.onValueChange = [this]
        {
            timeline.setSelectedVelocity (juce::roundToInt (velocitySlider.getValue()));
            if (! velocityDragging)
                auditionSelected();
        };
        velocitySlider.onDragEnd = [this]
        {
            velocityDragging = false;
            processor.endHitGesture();
            auditionSelected();
        };
        addChildComponent (velocitySlider);

        deleteButton.setButtonText (utf8 ("この打を消す"));
        deleteButton.setTooltip (utf8 ("Delete キーでも消せる"));
        deleteButton.onClick = [this] { timeline.deleteSelected(); };
        addChildComponent (deleteButton);

        setUpLabel (historyTitle, utf8 ("手直しの履歴"), 13.0f, juce::Colours::white);
        addAndMakeVisible (historyTitle);
        undoButton.setButtonText (utf8 ("元に戻す"));
        undoButton.onClick = [this] { editHistory ([] (Transcription& t) { t.undo(); }); };
        addAndMakeVisible (undoButton);
        redoButton.setButtonText (utf8 ("やり直す"));
        redoButton.onClick = [this] { editHistory ([] (Transcription& t) { t.redo(); }); };
        addAndMakeVisible (redoButton);
        revertButton.setButtonText (utf8 ("解析の結果に戻す"));
        revertButton.setTooltip (utf8 ("手直しを全部やめて、解析が出した打点に戻す（これも「元に戻す」で戻せる）"));
        revertButton.onClick = [this] { editHistory ([] (Transcription& t) { t.revertToAnalysis(); }); };
        addAndMakeVisible (revertButton);

        setUpLabel (midiTitle, utf8 ("MIDI で DAW に渡す"), 13.0f, juce::Colours::white);
        addAndMakeVisible (midiTitle);
        midiDragBox = std::make_unique<MidiDragBox> (*this);
        midiDragBox->setTooltip (utf8 ("いまの打点（手直しの後）を MIDI ファイルに書いて、DAW に渡す。そのテンポのプロジェクトの頭に置くと、打点の時刻が、"
                                       "ステムの頭からの秒と重なる"));
        addAndMakeVisible (*midiDragBox);
        setUpLabel (tempoLabel, {}, 12.0f, juce::Colours::lightgrey, juce::Justification::topLeft);
        addAndMakeVisible (tempoLabel);
        saveMidiButton.setButtonText (utf8 ("MIDI を保存…"));
        saveMidiButton.setTooltip (utf8 ("いまの打点を、場所を選んで MIDI ファイルに書く"));
        saveMidiButton.onClick = [this] { chooseMidiFile(); };
        addAndMakeVisible (saveMidiButton);

        refresh();
    }

    AnalysisPage::~AnalysisPage()
    {
        if (velocityDragging)
            processor.endHitGesture();
    }

    void AnalysisPage::message (const juce::String& text)
    {
        if (onMessage != nullptr)
            onMessage (text);
    }

    void AnalysisPage::auditionSelected()
    {
        const int index = timeline.selectedHit();
        const auto hits = processor.transcription().hits();
        if (juce::isPositiveAndBelow (index, (int) hits->size()))
            processor.audition (analysis::midiNoteForClass ((*hits)[(size_t) index].cls), hitVelocity ((*hits)[(size_t) index]));
    }

    // ---- ファイルを選ぶ ----

    void AnalysisPage::chooseStemToAnalyze()
    {
        if (processor.analysisStatus().running)
            return;
        if (! processor.transcriberModel().existsAsFile())
        {
            chooseModel (true); // 採譜モデルがまだ無い。先に選んでもらい、続けてステムを選ぶ
            return;
        }
        chooser = std::make_unique<juce::FileChooser> (utf8 ("解析するドラムのステムを選ぶ"), juce::File(), stemPatterns);
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                              [this] (const juce::FileChooser& fc)
                              {
                                  const auto file = fc.getResult();
                                  if (file != juce::File())
                                      analyze (file);
                              });
    }

    void AnalysisPage::chooseModel (bool thenChooseStem)
    {
        const auto current = processor.transcriberModel();
        chooser = std::make_unique<juce::FileChooser> (utf8 ("採譜モデル（.onnx。同じ名前の .json が隣に要る）を選ぶ"),
                                                       current != juce::File() ? current.getParentDirectory() : juce::File(), "*.onnx");
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                              [this, thenChooseStem] (const juce::FileChooser& fc)
                              {
                                  const auto file = fc.getResult();
                                  if (file == juce::File())
                                      return;
                                  processor.setTranscriberModel (file);
                                  updateTop();
                                  if (! file.withFileExtension (".json").existsAsFile())
                                  {
                                      message (utf8 ("採譜モデルと同じ名前の .json が隣に無い: ") + file.withFileExtension (".json").getFullPathName());
                                  }
                                  else if (thenChooseStem)
                                  {
                                      // この呼び出しが戻ってから、次の選ぶ窓を開く（いまの窓の処理の中で、窓そのものを作り直さない）。
                                      // SafePointer は、ラムダの外で作る（入れ子のラムダの取り込みの中の this を、MSVC は外側のラムダと読む）
                                      const juce::Component::SafePointer<AnalysisPage> safe (this);
                                      juce::MessageManager::callAsync ([safe]
                                      {
                                          if (safe != nullptr)
                                              safe->chooseStemToAnalyze();
                                      });
                                  }
                                  else
                                  {
                                      message ({});
                                  }
                              });
    }

    void AnalysisPage::chooseKit()
    {
        chooser = std::make_unique<juce::FileChooser> (utf8 ("kit.json を選ぶ"), processor.currentKitFile().getParentDirectory(), "*.json");
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                              [this] (const juce::FileChooser& fc)
                              {
                                  const auto file = fc.getResult();
                                  if (file != juce::File())
                                      loadKit (file);
                              });
    }

    void AnalysisPage::chooseStemForPreview()
    {
        const auto current = processor.stemFile();
        chooser = std::make_unique<juce::FileChooser> (utf8 ("聞き比べる、元のステムを選ぶ（解析はしない）"),
                                                       current != juce::File() ? current.getParentDirectory() : juce::File(), stemPatterns);
        chooser->launchAsync (juce::FileBrowserComponent::openMode | juce::FileBrowserComponent::canSelectFiles,
                              [this] (const juce::FileChooser& fc)
                              {
                                  const auto file = fc.getResult();
                                  if (file == juce::File())
                                      return;
                                  processor.setStemFile (file);
                                  message ({});
                              });
    }

    void AnalysisPage::chooseMidiFile()
    {
        const auto kitFile = processor.currentKitFile();
        const auto folder = kitFile != juce::File() ? kitFile.getParentDirectory() : juce::File::getSpecialLocation (juce::File::userDocumentsDirectory);
        const auto name = (kitFile != juce::File() ? folder.getFileName() : juce::String ("drums")) + "_" + tempoText (processor.exportTempo()) + "bpm.mid";
        chooser = std::make_unique<juce::FileChooser> (utf8 ("MIDI を保存"), folder.getChildFile (juce::File::createLegalFileName (name)), "*.mid");
        chooser->launchAsync (juce::FileBrowserComponent::saveMode | juce::FileBrowserComponent::canSelectFiles | juce::FileBrowserComponent::warnAboutOverwriting,
                              [this] (const juce::FileChooser& fc)
                              {
                                  auto file = fc.getResult();
                                  if (file == juce::File())
                                      return;
                                  if (! file.hasFileExtension ("mid;midi"))
                                      file = file.withFileExtension ("mid");
                                  saveMidi (file);
                              });
    }

    bool AnalysisPage::saveMidi (const juce::File& file)
    {
        juce::String error;
        const bool ok = processor.exportMidi (file, error);
        message (ok ? utf8 ("MIDI を書いた（テンポ ") + tempoText (processor.exportTempo()) + " BPM）: " + file.getFullPathName() : error);
        return ok;
    }

    void AnalysisPage::analyze (const juce::File& stem)
    {
        juce::String error;
        if (processor.startAnalysis (stem, error))
            message ({});
        else
            message (utf8 ("解析を始められない: ") + error);
    }

    void AnalysisPage::loadKit (const juce::File& kitJson)
    {
        juce::String error;
        if (! processor.loadKit (kitJson, error))
        {
            message (utf8 ("読み込み失敗: ") + error);
            return;
        }
        // キットのフォルダに、保存したミックス（mix.json）があれば、それで始める（解析したばかりのキットには無い）
        if (processor.loadMixFromKit (error))
            message (utf8 ("キットと、キットに保存したミックス（mix.json）を読んだ"));
        else
            message (error.isNotEmpty() ? utf8 ("キットは読んだが、ミックスは読めない: ") + error : juce::String());
    }

    bool AnalysisPage::acceptsFile (const juce::File& file)
    {
        return isStemFile (file) || file.hasFileExtension ("json;onnx");
    }

    void AnalysisPage::fileDropped (const juce::File& file)
    {
        if (file.hasFileExtension ("json"))
        {
            loadKit (file);
        }
        else if (file.hasFileExtension ("onnx"))
        {
            processor.setTranscriberModel (file);
            updateTop();
            message (file.withFileExtension (".json").existsAsFile()
                         ? juce::String()
                         : utf8 ("採譜モデルと同じ名前の .json が隣に無い: ") + file.withFileExtension (".json").getFullPathName());
        }
        else if (isStemFile (file))
        {
            if (processor.analysisStatus().running)
                message (utf8 ("解析の途中（終わるか、中止してから）"));
            else if (processor.transcriberModel().existsAsFile())
                analyze (file);
            else
                message (utf8 ("先に採譜モデル（.onnx）を選ぶ（「選ぶ…」を押すか、.onnx をこの画面に落とす）"));
        }
    }

    // ---- 表示を合わせる ----

    void AnalysisPage::editHistory (const std::function<void (Transcription&)>& edit)
    {
        processor.editHits (edit);
        timeline.refresh(); // 選んでいた打を、探し直す
        updateDetail();
    }

    void AnalysisPage::refresh()
    {
        timeline.refresh();
        updateTempo();
        const bool running = processor.analysisStatus().running;
        if (processor.revision() == seenRevision && running == seenRunning)
            return;
        seenRevision = processor.revision();
        seenRunning = running;
        updateTop();
        updateDetail();
    }

    void AnalysisPage::updateTop()
    {
        const bool running = processor.analysisStatus().running;
        analyzeButton.setEnabled (! running);
        modelButton.setEnabled (! running);
        folderButton.setEnabled (processor.currentKitFile() != juce::File());

        const auto model = processor.transcriberModel();
        juce::String modelText = utf8 ("採譜モデル: ");
        if (model == juce::File())
            modelText << utf8 ("（選んでいない）");
        else if (! model.existsAsFile())
            modelText << utf8 ("（無い）") << model.getFullPathName();
        else
            modelText << model.getFileName();
        modelLabel.setText (modelText, juce::dontSendNotification);
        modelLabel.setTooltip (model.getFullPathName());

        const auto stem = processor.stemFile();
        juce::String stemText = utf8 ("元のステム: ");
        if (const auto audio = processor.stemAudio())
            stemText << stem.getFileName() << utf8 ("（") << juce::String (audio->sampleRate / 1000.0, 1) << " kHz, " << audio->audio.getNumChannels() << " ch, "
                     << ui::timeText (audio->lengthSeconds()) << utf8 ("）");
        else if (processor.stemLoading())
            stemText << stem.getFileName() << utf8 ("（読んでいる…）");
        else if (processor.stemMessage().isNotEmpty())
            stemText = processor.stemMessage();
        else
            stemText << utf8 ("無い（ステムを解析すると付く。後から「ステムを選ぶ…」でも選べる）");
        stemLabel.setText (stemText, juce::dontSendNotification);
        stemLabel.setTooltip (stem.getFullPathName());
    }

    void AnalysisPage::updateDetail()
    {
        const auto& transcription = processor.transcription();
        const auto hits = transcription.hits();
        const int count = (int) hits->size();

        juce::String summary = utf8 ("打点 ") + juce::String (count) + utf8 (" 打");
        if (transcription.isEdited())
            summary << utf8 ("（手直しあり）");
        else if (count > 0)
            summary << utf8 ("（解析の結果のまま）");
        summaryLabel.setText (summary, juce::dontSendNotification);

        const int index = timeline.selectedHit();
        const bool hasHit = juce::isPositiveAndBelow (index, count);
        for (juce::Component* c : { (juce::Component*) &classLabel, (juce::Component*) &classBox, (juce::Component*) &timeLabel, (juce::Component*) &timeEdit,
                                    (juce::Component*) &timeUnitLabel, (juce::Component*) &velocityLabel, (juce::Component*) &velocitySlider,
                                    (juce::Component*) &deleteButton })
            c->setVisible (hasHit);
        hintLabel.setVisible (! hasHit);
        if (hasHit)
        {
            const auto& hit = (*hits)[(size_t) index];
            hitTitle.setText (utf8 ("選んだ打（") + juce::String (index + 1) + " / " + juce::String (count) + utf8 ("）"), juce::dontSendNotification);
            classBox.setSelectedId (hit.cls + 1, juce::dontSendNotification);
            if (! timeEdit.isBeingEdited())
                timeEdit.setText (juce::String (hit.time, 3), juce::dontSendNotification);
            if (! velocityDragging)
                velocitySlider.setValue ((double) hitVelocity (hit), juce::dontSendNotification);
        }
        else
        {
            hitTitle.setText (utf8 ("選んだ打"), juce::dontSendNotification);
        }

        undoButton.setEnabled (transcription.canUndo());
        redoButton.setEnabled (transcription.canRedo());
        revertButton.setEnabled (transcription.isEdited());
        saveMidiButton.setEnabled (count > 0);
        midiDragBox->setAvailable (count > 0);
    }

    void AnalysisPage::updateTempo()
    {
        // ホストのテンポは、再生の間に変わることがある（打点やキットが変わらなくても）
        const double tempo = processor.exportTempo();
        const bool fromHost = juce::approximatelyEqual (processor.hostTempo(), tempo);
        const double key = fromHost ? tempo : -tempo;
        if (juce::exactlyEqual (key, seenTempo))
            return;
        seenTempo = key;
        tempoLabel.setText (utf8 ("テンポ ") + tempoText (tempo) + " BPM"
                                + (fromHost ? utf8 ("（ホストのテンポ）で書く。") : utf8 (" で書く（ホストのテンポが、まだ分からない）。"))
                                + utf8 ("\nそのテンポのプロジェクトの頭に置く。"),
                            juce::dontSendNotification);
    }

    // ---- 描く、並べる ----

    void AnalysisPage::paint (juce::Graphics& g)
    {
        ui::paintPanel (g, detailArea);
        // 詳細欄の中の区切り
        g.setColour (juce::Colours::white.withAlpha (0.12f));
        for (const int y : { historyTitle.getY() - 8, midiTitle.getY() - 8 })
            g.fillRect (detailArea.getX() + 10, y, detailArea.getWidth() - 20, 1);
    }

    void AnalysisPage::resized()
    {
        auto area = getLocalBounds();
        auto top = area.removeFromTop (26);
        analyzeButton.setBounds (top.removeFromLeft (124));
        top.removeFromLeft (6);
        loadButton.setBounds (top.removeFromLeft (116));
        top.removeFromLeft (6);
        builtInButton.setBounds (top.removeFromLeft (104));
        top.removeFromLeft (6);
        folderButton.setBounds (top.removeFromLeft (164));
        top.removeFromLeft (12);
        modelButton.setBounds (top.removeFromRight (60));
        top.removeFromRight (6);
        modelLabel.setBounds (top);
        area.removeFromTop (8);

        detailArea = area.removeFromRight (detailWidth);
        area.removeFromRight (10);

        auto stemRow = area.removeFromTop (24);
        zoomAllButton.setBounds (stemRow.removeFromRight (48));
        stemRow.removeFromRight (4);
        zoomInButton.setBounds (stemRow.removeFromRight (28));
        stemRow.removeFromRight (4);
        zoomOutButton.setBounds (stemRow.removeFromRight (28));
        stemRow.removeFromRight (12);
        stemButton.setBounds (stemRow.removeFromRight (108));
        stemRow.removeFromRight (6);
        stemLabel.setBounds (stemRow);
        area.removeFromTop (6);
        timeline.setBounds (area);

        // 詳細欄
        auto d = detailArea.reduced (12, 10);
        summaryLabel.setBounds (d.removeFromTop (20));
        d.removeFromTop (8);
        hitTitle.setBounds (d.removeFromTop (20));
        d.removeFromTop (4);
        auto hitArea = d.removeFromTop (4 * 26 + 3 * 6);
        hintLabel.setBounds (hitArea);
        const int labelWidth = 44;
        auto row = hitArea.removeFromTop (26);
        classLabel.setBounds (row.removeFromLeft (labelWidth));
        classBox.setBounds (row);
        hitArea.removeFromTop (6);
        row = hitArea.removeFromTop (26);
        timeLabel.setBounds (row.removeFromLeft (labelWidth));
        timeEdit.setBounds (row.removeFromLeft (96));
        row.removeFromLeft (6);
        timeUnitLabel.setBounds (row);
        hitArea.removeFromTop (6);
        row = hitArea.removeFromTop (26);
        velocityLabel.setBounds (row.removeFromLeft (labelWidth));
        velocitySlider.setBounds (row);
        hitArea.removeFromTop (6);
        row = hitArea.removeFromTop (26);
        deleteButton.setBounds (row.removeFromRight (120));

        d.removeFromTop (18);
        historyTitle.setBounds (d.removeFromTop (20));
        d.removeFromTop (4);
        row = d.removeFromTop (26);
        undoButton.setBounds (row.removeFromLeft ((row.getWidth() - 6) / 2));
        row.removeFromLeft (6);
        redoButton.setBounds (row);
        d.removeFromTop (6);
        revertButton.setBounds (d.removeFromTop (26));

        d.removeFromTop (18);
        midiTitle.setBounds (d.removeFromTop (20));
        d.removeFromTop (4);
        midiDragBox->setBounds (d.removeFromTop (58));
        d.removeFromTop (6);
        tempoLabel.setBounds (d.removeFromTop (48)); // 3 行まで
        d.removeFromTop (6);
        saveMidiButton.setBounds (d.removeFromTop (26));
    }
}
