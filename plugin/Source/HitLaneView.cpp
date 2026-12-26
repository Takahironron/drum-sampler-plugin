#include "HitLaneView.h"

#include "Analysis/MidiFile.h"
#include "UiCommon.h"

#include <algorithm>
#include <cmath>

namespace drum
{
    namespace
    {
        constexpr int gutterWidth = 92;         // 左の、レーンの名前の欄
        constexpr int rulerHeight = 18;
        constexpr int waveHeight = 72;
        constexpr int scrollHeight = 12;
        constexpr int edgePad = 6;              // 時刻の欄の両端の余白（頭の打と、頭にいる再生の線が、端で切れない）
        constexpr float hitReach = 6.0f;        // 打を押すときの、横のゆとり（px）
        constexpr double minViewSeconds = 0.25; // いちばん拡大したときに見える長さ
        constexpr int numLanes = analysis::numCoarseClasses;

        constexpr juce::uint32 backgroundArgb = 0xff1b2024;
        constexpr juce::uint32 laneArgb = 0xff232a2f;
        constexpr juce::uint32 waveArgb = 0xff8fa3ad;

        bool sameHit (const Hit& a, const Hit& b) noexcept
        {
            return juce::exactlyEqual (a.time, b.time) && a.cls == b.cls;
        }

        /** 打点の並びの順（時刻、同じ時刻なら種類。sortHits と同じ）。 */
        bool comesBefore (const Hit& a, const Hit& b) noexcept
        {
            return a.time < b.time || (juce::exactlyEqual (a.time, b.time) && a.cls < b.cls);
        }

        /** 一覧が外から変わった（元に戻す、やり直す、解析の結果に戻す）後で、選んでいた打（old）を探す。
              1. 同じ時刻・同じ種類の打が残っていれば、それ（強さだけが変わったときも、ここ）。
              2. 残っていなくて、打の数が同じで、新しい一覧にだけある打が 1 つなら、それ（選んでいた打の、時刻か種類が変わった）。
              3. どちらでもなければ −1（選んでいた打は消えた）。 */
        int findAfterChange (const HitList& before, const HitList& after, int index, const Hit& old)
        {
            if (juce::isPositiveAndBelow (index, (int) after.size()) && sameHit (after[(size_t) index], old))
                return index;
            for (size_t i = 0; i < after.size(); ++i)
                if (sameHit (after[i], old))
                    return (int) i;
            if (before.size() != after.size())
                return -1;
            int added = -1, numAdded = 0;
            size_t i = 0;
            for (size_t j = 0; j < after.size();)
            {
                if (i < before.size() && sameHit (before[i], after[j]))
                {
                    ++i;
                    ++j;
                }
                else if (i < before.size() && comesBefore (before[i], after[j]))
                {
                    ++i; // 前の一覧にだけある打
                }
                else
                {
                    added = (int) j++; // 新しい一覧にだけある打
                    ++numAdded;
                }
            }
            return numAdded == 1 ? added : -1;
        }

        /** 目盛りの間隔（秒）: 隣の目盛りまでが minPixels 以上になる、いちばん細かいもの。 */
        double tickStep (double pixelsPerSecond, double minPixels) noexcept
        {
            static const double steps[] = { 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 15.0, 30.0, 60.0, 120.0, 300.0, 600.0 };
            for (const double step : steps)
                if (step * pixelsPerSecond >= minPixels)
                    return step;
            return 1200.0;
        }

        juce::String tickText (double seconds, double step)
        {
            const int decimals = step >= 1.0 ? 0 : (step >= 0.1 ? 1 : 2);
            const int minutes = (int) std::floor ((seconds + 1.0e-9) / 60.0);
            const double rest = juce::jmax (0.0, seconds - 60.0 * minutes);
            auto text = juce::String (rest, decimals);
            if (rest < 10.0 - 1.0e-9)
                text = "0" + text;
            return juce::String (minutes) + ":" + text;
        }
    }

    HitLaneView::HitLaneView (DrumSamplerAudioProcessor& p) : processor (p)
    {
        setWantsKeyboardFocus (true);
        scrollBar.setAutoHide (false);
        scrollBar.addListener (this);
        addAndMakeVisible (scrollBar);
        hits = processor.transcription().hits();
        if (processor.uiMemory.viewLength > 0.0)
        {
            viewStartSeconds = processor.uiMemory.viewStart;
            viewLengthSeconds = processor.uiMemory.viewLength;
        }
    }

    HitLaneView::~HitLaneView()
    {
        if (dragMoved)
            processor.endHitGesture();
        scrollBar.removeListener (this);
    }

    // ---- 並べ方と座標 ----

    void HitLaneView::resized()
    {
        auto area = getLocalBounds();
        scrollBar.setBounds (area.removeFromBottom (scrollHeight).withTrimmedLeft (gutterWidth));
        area.removeFromBottom (2);
        gutterArea = area.removeFromLeft (gutterWidth);
        rulerArea = area.removeFromTop (rulerHeight);
        waveArea = area.removeFromTop (waveHeight);
        area.removeFromTop (3);
        lanesArea = area;
    }

    float HitLaneView::xForTime (double seconds) const noexcept
    {
        const int width = juce::jmax (1, lanesArea.getWidth() - 2 * edgePad);
        return (float) (lanesArea.getX() + edgePad) + (float) ((seconds - viewStartSeconds) / viewLengthSeconds * (double) width);
    }

    double HitLaneView::timeForX (float x) const noexcept
    {
        const int width = juce::jmax (1, lanesArea.getWidth() - 2 * edgePad);
        return viewStartSeconds + (double) (x - (float) (lanesArea.getX() + edgePad)) / (double) width * viewLengthSeconds;
    }

    juce::Rectangle<int> HitLaneView::laneBounds (int cls) const noexcept
    {
        const int height = lanesArea.getHeight() / numLanes;
        cls = juce::jlimit (0, numLanes - 1, cls);
        return { lanesArea.getX(), lanesArea.getY() + cls * height, lanesArea.getWidth(), height };
    }

    int HitLaneView::laneAt (int y) const noexcept
    {
        const int height = juce::jmax (1, lanesArea.getHeight() / numLanes);
        return juce::jlimit (0, numLanes - 1, (y - lanesArea.getY()) / height);
    }

    float HitLaneView::barHeight (const Hit& hit, int laneHeight) const noexcept
    {
        return (float) juce::jmax (4, laneHeight - 6) * (0.2f + 0.8f * (float) hitVelocity (hit) / 127.0f);
    }

    juce::Point<float> HitLaneView::hitPosition (int index) const
    {
        if (hits == nullptr || ! juce::isPositiveAndBelow (index, (int) hits->size()))
            return {};
        const auto& hit = (*hits)[(size_t) index];
        const auto lane = laneBounds (hit.cls);
        return { xForTime (hit.time), (float) lane.getBottom() - 2.0f - 0.5f * barHeight (hit, lane.getHeight()) };
    }

    int HitLaneView::hitNear (juce::Point<float> position) const
    {
        if (hits == nullptr || hits->empty() || ! lanesArea.contains (position.toInt()))
            return -1;
        const int lane = laneAt ((int) position.y);
        const double from = timeForX (position.x - hitReach), to = timeForX (position.x + hitReach);
        auto it = std::lower_bound (hits->begin(), hits->end(), from, [] (const Hit& h, double t) { return h.time < t; });
        int best = -1;
        float bestDistance = hitReach + 1.0f;
        for (; it != hits->end() && it->time <= to; ++it)
        {
            if (it->cls != lane)
                continue;
            const float distance = std::abs (xForTime (it->time) - position.x);
            if (distance < bestDistance)
            {
                bestDistance = distance;
                best = (int) std::distance (hits->begin(), it);
            }
        }
        return best;
    }

    // ---- 見えている範囲 ----

    void HitLaneView::updateTotalLength()
    {
        // プレビューの長さ（ステムの長さ。ステムが無ければ、最後の打の 2 秒後）。ステムが無いときは、短くても 4 秒（打を足す場所）
        double total = processor.previewLength();
        if (processor.stemAudio() == nullptr)
            total = juce::jmax (4.0, total);
        // ステムの終わりより後ろに打があれば（短いステムに選び直したとき）、それも見えるように。打を動かす・足すのは、この長さの中だけ
        // （なぞっても、数字を入れても、長さは伸びない）
        if (hits != nullptr && ! hits->empty())
            total = juce::jmax (total, hits->back().time);
        totalSeconds = juce::jmax (minViewSeconds, total);
    }

    void HitLaneView::updateScrollBar()
    {
        scrollBar.setRangeLimits (0.0, totalSeconds, juce::dontSendNotification);
        scrollBar.setCurrentRange (viewStartSeconds, viewLengthSeconds, juce::dontSendNotification);
    }

    void HitLaneView::rememberView()
    {
        // 画面を閉じて開き直しても、同じ所が見えるように
        processor.uiMemory.viewStart = viewStartSeconds;
        processor.uiMemory.viewLength = viewLengthSeconds;
    }

    void HitLaneView::setView (double startSeconds, double lengthSeconds)
    {
        viewLengthSeconds = juce::jlimit (juce::jmin (minViewSeconds, totalSeconds), totalSeconds, lengthSeconds);
        viewStartSeconds = juce::jlimit (0.0, juce::jmax (0.0, totalSeconds - viewLengthSeconds), startSeconds);
        updateScrollBar();
        rememberView();
        repaint();
    }

    void HitLaneView::zoom (double factor)
    {
        const double centre = viewStartSeconds + 0.5 * viewLengthSeconds;
        const double length = juce::jlimit (juce::jmin (minViewSeconds, totalSeconds), totalSeconds, viewLengthSeconds * factor);
        setView (centre - 0.5 * length, length);
    }

    void HitLaneView::showAll()
    {
        setView (0.0, totalSeconds);
    }

    void HitLaneView::scrollBarMoved (juce::ScrollBar*, double newRangeStart)
    {
        viewStartSeconds = juce::jlimit (0.0, juce::jmax (0.0, totalSeconds - viewLengthSeconds), newRangeStart);
        rememberView();
        repaint();
    }

    // ---- 表示を、プロセッサーの中身に合わせる ----

    void HitLaneView::refresh()
    {
        const auto& transcription = processor.transcription();
        const bool hitsChanged = transcription.revision() != seenHitsRevision || hits != transcription.hits();
        if (! hitsChanged && processor.revision() == seenRevision && everLaidOut)
            return;
        seenRevision = processor.revision();

        if (hitsChanged)
        {
            const auto before = hits;
            seenHitsRevision = transcription.revision();
            hits = transcription.hits();
            if (selected >= 0)
            {
                // 一覧が外から変わった（元に戻す、解析の結果に戻す、別のキット）: 同じ打を探し直す。無ければ、選ぶのをやめる
                selected = before != nullptr ? findAfterChange (*before, *hits, selected, selectedCopy) : -1;
                if (selected >= 0)
                    selectedCopy = (*hits)[(size_t) selected];
                selectionChanged();
            }
        }

        // 長さが変わった（別のキット、ステムを読み終わった）: 全体を見ていたなら、全体を見せ直す。別のキットなら、いつも全体から
        const bool wasShowingAll = viewStartSeconds <= 0.0 && viewLengthSeconds >= totalSeconds - 1.0e-9;
        const bool newKit = processor.currentKitFile() != seenKit;
        const bool firstTime = ! everLaidOut;
        seenKit = processor.currentKitFile();
        seenStem = processor.stemFile();
        everLaidOut = true;
        updateTotalLength();
        if ((firstTime && processor.uiMemory.viewLength <= 0.0) || (! firstTime && (newKit || wasShowingAll)))
            showAll();
        else
            setView (viewStartSeconds, viewLengthSeconds);
        repaint();
    }

    void HitLaneView::setPlayhead (double seconds, bool playing)
    {
        if (juce::exactlyEqual (seconds, playhead))
            return;
        const float oldX = xForTime (playhead);
        playhead = seconds;
        // 再生の途中で、線が見えている範囲の外に出たら、範囲を送る（なぞっている間は動かさない）
        if (playing && dragMode == DragMode::none && viewLengthSeconds < totalSeconds
            && (seconds < viewStartSeconds || seconds > viewStartSeconds + viewLengthSeconds))
        {
            setView (seconds - 0.05 * viewLengthSeconds, viewLengthSeconds);
            return;
        }
        const int top = rulerArea.getY(), height = lanesArea.getBottom() - top;
        repaint (juce::Rectangle<int> ((int) oldX - 2, top, 5, height));
        repaint (juce::Rectangle<int> ((int) xForTime (playhead) - 2, top, 5, height));
    }

    // ---- 選んでいる打と、手直し ----

    void HitLaneView::selectionChanged()
    {
        if (onSelectionChanged != nullptr)
            onSelectionChanged();
    }

    void HitLaneView::selectHit (int index)
    {
        if (hits == nullptr || ! juce::isPositiveAndBelow (index, (int) hits->size()))
            index = -1;
        if (index == selected)
            return;
        selected = index;
        if (selected >= 0)
            selectedCopy = (*hits)[(size_t) selected];
        repaint();
        selectionChanged();
    }

    void HitLaneView::applyEdit (const std::function<int (Transcription&)>& edit)
    {
        // 手直しは、ここで表示している一覧（hits）の番号で作ってある。その一覧は、最後に refresh か、この関数が写したもの。その後で、
        // 打点が、外から入れ替わっていたら（ホストが状態を渡した、解析が終わって、できたキットを読み込んだ。画面の次の更新 ＝ タイマー
        // の前）、番号は、もう無い一覧のもの ＝ そのまま送ると、入れ替わった一覧の、別の打を、動かす・消す。その手直しは、送らずに
        // 捨てて、表示を合わせ直す（選んでいた打は、refresh が探し直す）。なぞっている途中なら、なぞるのも、そこで終える
        const auto& now = processor.transcription();
        if (now.revision() != seenHitsRevision || hits != now.hits())
        {
            if (dragMode == DragMode::hit)
            {
                if (dragMoved)
                    processor.endHitGesture();
                dragMode = DragMode::none;
                dragMoved = false;
            }
            refresh();
            return;
        }

        int newSelected = selected;
        processor.editHits ([&newSelected, &edit] (Transcription& t) { newSelected = edit (t); });

        // 自分で変えた分は、ここで表示に写す（次の refresh を待たない: なぞっている間も、打が指に付いてくる）
        const auto& transcription = processor.transcription();
        hits = transcription.hits();
        seenHitsRevision = transcription.revision();
        selected = juce::isPositiveAndBelow (newSelected, (int) hits->size()) ? newSelected : -1;
        if (selected >= 0)
            selectedCopy = (*hits)[(size_t) selected];
        const double start = viewStartSeconds, length = viewLengthSeconds;
        updateTotalLength();
        setView (start, length); // 見えている範囲は動かさない（全体の長さが変わったときに、収め直すだけ）
        selectionChanged();
    }

    void HitLaneView::setSelectedVelocity (int velocity)
    {
        if (selected < 0)
            return;
        applyEdit ([this, velocity] (Transcription& t) { t.setVelocity (selected, velocity); return selected; });
    }

    void HitLaneView::setSelectedClass (int cls)
    {
        if (selected < 0)
            return;
        const double time = (*hits)[(size_t) selected].time;
        applyEdit ([this, time, cls] (Transcription& t) { return t.move (selected, time, cls); });
    }

    void HitLaneView::setSelectedTime (double seconds)
    {
        if (selected < 0)
            return;
        const int cls = (*hits)[(size_t) selected].cls;
        seconds = juce::jlimit (0.0, totalSeconds, seconds); // なぞって動かすときと同じ範囲（曲の外に、打を置かない）
        applyEdit ([this, seconds, cls] (Transcription& t) { return t.move (selected, seconds, cls); });
    }

    void HitLaneView::deleteSelected()
    {
        if (selected < 0)
            return;
        applyEdit ([this] (Transcription& t) { t.remove (selected); return -1; });
    }

    void HitLaneView::addHit (double seconds, int cls, int velocity)
    {
        applyEdit ([seconds, cls, velocity] (Transcription& t) { return t.add (seconds, cls, velocity); });
    }

    // ---- マウスとキー ----

    void HitLaneView::mouseDown (const juce::MouseEvent& e)
    {
        if (isShowing())
            grabKeyboardFocus(); // Delete キーを受け取る
        dragMode = DragMode::none;
        dragMoved = false;
        if (e.x < lanesArea.getX())
            return;
        if (e.y < waveArea.getBottom())
        {
            // 目盛りか波形: 再生の位置を動かす
            dragMode = DragMode::seek;
            processor.seekPreview (juce::jlimit (0.0, totalSeconds, timeForX (e.position.x)));
            return;
        }
        const int index = hitNear (e.position);
        selectHit (index);
        if (index >= 0)
        {
            const auto& hit = (*hits)[(size_t) index];
            processor.audition (analysis::midiNoteForClass (hit.cls), hitVelocity (hit));
            dragMode = DragMode::hit;
            dragTimeOffset = hit.time - timeForX (e.position.x);
            dragStartClass = hit.cls;
        }
    }

    void HitLaneView::mouseDrag (const juce::MouseEvent& e)
    {
        if (dragMode == DragMode::seek)
        {
            processor.seekPreview (juce::jlimit (0.0, totalSeconds, timeForX (e.position.x)));
            return;
        }
        if (dragMode != DragMode::hit || selected < 0)
            return;
        if (! dragMoved)
        {
            if (e.getDistanceFromDragStart() < 3)
                return; // 押しただけ（選ぶ）のときに、打を動かさない
            dragMoved = true;
            processor.beginHitGesture(); // なぞっている間の変更を、1 つの履歴にまとめる
        }
        const double time = juce::jlimit (0.0, totalSeconds, timeForX (e.position.x) + dragTimeOffset);
        const int lane = laneAt (e.y);
        applyEdit ([this, time, lane] (Transcription& t) { return t.move (selected, time, lane); });
    }

    void HitLaneView::mouseUp (const juce::MouseEvent&)
    {
        if (dragMode == DragMode::hit && dragMoved)
        {
            processor.endHitGesture();
            // 別の種類へ動かしたら、その音を鳴らす
            if (selected >= 0 && (*hits)[(size_t) selected].cls != dragStartClass)
                processor.audition (analysis::midiNoteForClass ((*hits)[(size_t) selected].cls), hitVelocity ((*hits)[(size_t) selected]));
        }
        dragMode = DragMode::none;
        dragMoved = false;
    }

    void HitLaneView::mouseDoubleClick (const juce::MouseEvent& e)
    {
        // レーンの空いた所: 打を足す
        if (! lanesArea.contains (e.getPosition()) || hitNear (e.position) >= 0)
            return;
        const int lane = laneAt (e.y);
        addHit (juce::jlimit (0.0, totalSeconds, timeForX (e.position.x)), lane, 100);
        processor.audition (analysis::midiNoteForClass (lane), 100);
    }

    void HitLaneView::mouseWheelMove (const juce::MouseEvent& e, const juce::MouseWheelDetails& wheel)
    {
        if (e.mods.isCommandDown())
        {
            // マウスの位置の時刻を動かさずに、拡大・縮小
            const double anchor = timeForX (e.position.x);
            const double share = (anchor - viewStartSeconds) / viewLengthSeconds;
            const double length = juce::jlimit (juce::jmin (minViewSeconds, totalSeconds), totalSeconds, viewLengthSeconds * std::pow (2.0, -1.5 * (double) wheel.deltaY));
            setView (anchor - share * length, length);
        }
        else
        {
            const float delta = std::abs (wheel.deltaX) > std::abs (wheel.deltaY) ? wheel.deltaX : wheel.deltaY;
            setView (viewStartSeconds - 0.5 * (double) delta * viewLengthSeconds, viewLengthSeconds);
        }
    }

    bool HitLaneView::keyPressed (const juce::KeyPress& key)
    {
        if ((key == juce::KeyPress::deleteKey || key == juce::KeyPress::backspaceKey) && selected >= 0)
        {
            deleteSelected();
            return true;
        }
        return false;
    }

    // ---- 描く ----

    void HitLaneView::paintRuler (juce::Graphics& g, juce::Rectangle<int> clip)
    {
        if (! clip.intersects (rulerArea.getUnion (lanesArea)))
            return;
        const double pixelsPerSecond = (double) juce::jmax (1, lanesArea.getWidth() - 2 * edgePad) / viewLengthSeconds;
        const double step = tickStep (pixelsPerSecond, 70.0);
        const juce::Font font (juce::FontOptions (11.0f));
        g.setFont (font);
        const double first = std::floor (viewStartSeconds / step) * step;
        for (double t = first; t <= viewStartSeconds + viewLengthSeconds + 1.0e-9; t += step)
        {
            const float x = xForTime (t);
            if (x < (float) lanesArea.getX() - 0.5f)
                continue;
            g.setColour (juce::Colours::white.withAlpha (0.07f));
            g.drawVerticalLine (juce::roundToInt (x), (float) lanesArea.getY(), (float) lanesArea.getBottom());
            g.setColour (juce::Colours::white.withAlpha (0.35f));
            g.drawVerticalLine (juce::roundToInt (x), (float) rulerArea.getBottom() - 5.0f, (float) rulerArea.getBottom());
            // 数字は、欄の右の端までに収まるときだけ書く（切れた数字を出さない）
            const juce::String text = tickText (t, step);
            const int textX = juce::roundToInt (x) + 3;
            const int textWidth = juce::GlyphArrangement::getStringWidthInt (font, text) + 2;
            if (textX + textWidth > lanesArea.getRight())
                continue;
            g.setColour (juce::Colours::lightgrey);
            g.drawText (text, textX, rulerArea.getY(), textWidth, rulerArea.getHeight() - 2, juce::Justification::centredLeft);
        }
    }

    void HitLaneView::paintWaveform (juce::Graphics& g, juce::Rectangle<int> clip)
    {
        if (! clip.intersects (waveArea))
            return;
        g.setColour (juce::Colour (laneArgb));
        g.fillRect (waveArea);
        const auto stem = processor.stemAudio();
        if (stem == nullptr || stem->numSamples() <= 0)
        {
            juce::String text;
            if (processor.stemLoading())
                text = utf8 ("元のステムを読んでいる…");
            else if (processor.stemMessage().isNotEmpty())
                text = processor.stemMessage();
            else
                text = utf8 ("元のステムは、まだ無い（ステムを解析すると、ここに波形が出て、「元のステム」と聞き比べられる）");
            g.setColour (juce::Colours::lightgrey);
            g.setFont (juce::FontOptions (12.0f));
            g.drawFittedText (text, waveArea.reduced (8, 2), juce::Justification::centred, 2);
            return;
        }

        // 表示の高さは、ステムのいちばん大きい所に合わせる（小さい音のステムも、形が見えるように）
        float loudest = 1.0e-4f;
        for (size_t i = 0; i < stem->peakMax.size(); ++i)
            loudest = juce::jmax (loudest, stem->peakMax[i], -stem->peakMin[i]);
        const float centre = (float) waveArea.getCentreY();
        const float scale = 0.5f * (float) (waveArea.getHeight() - 4) / loudest;
        const double rate = stem->sampleRate;
        const juce::int64 length = stem->numSamples();
        const float* const left = stem->audio.getReadPointer (0);
        const float* const right = stem->audio.getNumChannels() > 1 ? stem->audio.getReadPointer (1) : left;

        g.setColour (juce::Colour (waveArgb));
        const int fromX = juce::jmax (waveArea.getX(), clip.getX()), toX = juce::jmin (waveArea.getRight(), clip.getRight());
        for (int x = fromX; x < toX; ++x)
        {
            const auto first = (juce::int64) std::floor (timeForX ((float) x) * rate);
            const auto last = juce::jmax (first + 1, (juce::int64) std::ceil (timeForX ((float) x + 1.0f) * rate));
            if (last <= 0 || first >= length)
                continue;
            const juce::int64 a = juce::jmax ((juce::int64) 0, first), b = juce::jmin (length, last);
            float lo = 1.0e9f, hi = -1.0e9f;
            if (b - a >= 2 * StemAudio::peakBlock)
            {
                // 粗い表から（1 点が 256 サンプル）
                const auto blockA = (size_t) (a / StemAudio::peakBlock);
                const auto blockB = juce::jmin (stem->peakMax.size(), (size_t) ((b + StemAudio::peakBlock - 1) / StemAudio::peakBlock));
                for (size_t k = blockA; k < blockB; ++k)
                {
                    lo = juce::jmin (lo, stem->peakMin[k]);
                    hi = juce::jmax (hi, stem->peakMax[k]);
                }
            }
            else
            {
                for (juce::int64 i = a; i < b; ++i)
                {
                    const float v = 0.5f * (left[i] + right[i]);
                    lo = juce::jmin (lo, v);
                    hi = juce::jmax (hi, v);
                }
            }
            if (lo > hi)
                continue;
            const float top = centre - hi * scale, bottom = centre - lo * scale;
            g.fillRect ((float) x, top, 1.0f, juce::jmax (1.0f, bottom - top));
        }
    }

    void HitLaneView::paintLanes (juce::Graphics& g, juce::Rectangle<int> clip)
    {
        if (! clip.intersects (lanesArea.getUnion (gutterArea)))
            return;
        std::array<int, numLanes> counts {};
        if (hits != nullptr)
            for (const auto& hit : *hits)
                if (juce::isPositiveAndBelow (hit.cls, numLanes))
                    ++counts[(size_t) hit.cls];

        for (int c = 0; c < numLanes; ++c)
        {
            const auto lane = laneBounds (c);
            g.setColour (juce::Colour (laneArgb).brighter (c % 2 == 0 ? 0.0f : 0.06f));
            g.fillRect (lane.reduced (0, 1));
            // 左の欄: 種類の名前と、打の数
            const auto label = juce::Rectangle<int> (gutterArea.getX(), lane.getY(), gutterArea.getWidth(), lane.getHeight()).reduced (0, 1);
            g.setColour (ui::stripColour (c));
            g.fillRect (label.withWidth (4));
            g.setColour (juce::Colours::white);
            g.setFont (juce::FontOptions (13.0f));
            g.drawText (ui::stripLabel (c), label.withTrimmedLeft (10).withTrimmedBottom (label.getHeight() / 2 - 2), juce::Justification::bottomLeft);
            g.setColour (juce::Colours::lightgrey);
            g.setFont (juce::FontOptions (11.0f));
            g.drawText (juce::String (counts[(size_t) c]) + utf8 (" 打"), label.withTrimmedLeft (10).withTrimmedTop (label.getHeight() / 2 + 2),
                        juce::Justification::topLeft);
        }
    }

    void HitLaneView::paint (juce::Graphics& g)
    {
        const auto clip = g.getClipBounds();
        g.fillAll (juce::Colour (backgroundArgb));

        // 左の欄の上の方: 何の行か
        g.setColour (juce::Colours::lightgrey);
        g.setFont (juce::FontOptions (11.0f));
        g.drawText (utf8 ("元のステム"), gutterArea.withTop (waveArea.getY()).withBottom (waveArea.getBottom()).withTrimmedLeft (10),
                    juce::Justification::centredLeft);

        paintWaveform (g, clip);
        paintLanes (g, clip);
        {
            // 時刻の線と打は、時刻の欄の中だけに描く（左の欄にはみ出さない）
            juce::Graphics::ScopedSaveState state (g);
            g.reduceClipRegion (juce::Rectangle<int> (lanesArea.getX(), rulerArea.getY(), lanesArea.getWidth(), lanesArea.getBottom() - rulerArea.getY()));
            paintRuler (g, clip);

            if (hits != nullptr && ! hits->empty())
            {
                const double from = timeForX ((float) juce::jmax (lanesArea.getX(), clip.getX()) - 4.0f);
                const double to = timeForX ((float) juce::jmin (lanesArea.getRight(), clip.getRight()) + 4.0f);
                auto it = std::lower_bound (hits->begin(), hits->end(), from, [] (const Hit& h, double t) { return h.time < t; });
                for (; it != hits->end() && it->time <= to; ++it)
                {
                    const auto lane = laneBounds (it->cls);
                    const float height = barHeight (*it, lane.getHeight());
                    const float x = xForTime (it->time);
                    const bool isSelected = selected >= 0 && (int) std::distance (hits->begin(), it) == selected;
                    const juce::Rectangle<float> bar (x - 1.5f, (float) lane.getBottom() - 2.0f - height, 3.0f, height);
                    g.setColour (ui::stripColour (it->cls));
                    g.fillRect (bar);
                    if (isSelected)
                    {
                        g.setColour (juce::Colours::white);
                        g.drawRect (bar.expanded (2.5f, 2.0f), 1.5f);
                    }
                }
            }
            else if (clip.intersects (lanesArea))
            {
                g.setColour (juce::Colours::lightgrey);
                g.setFont (juce::FontOptions (13.0f));
                g.drawFittedText (utf8 ("打点は、まだ無い（ステムを解析すると、ここに出る。レーンをダブルクリックすると、打を足せる）"),
                                  lanesArea.reduced (12), juce::Justification::centred, 2);
            }

            // 再生の位置
            const float x = xForTime (playhead);
            if (x >= (float) lanesArea.getX() && x <= (float) lanesArea.getRight())
            {
                g.setColour (juce::Colours::white);
                g.fillRect (x - 0.5f, (float) rulerArea.getY(), 1.5f, (float) (lanesArea.getBottom() - rulerArea.getY()));
            }
        }
    }
}
