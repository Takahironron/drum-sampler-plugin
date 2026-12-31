#include "Transcription.h"

#include "KitModel.h"
#include "Text.h"

#include <algorithm>
#include <cmath>
#include <new>

namespace drum
{
    namespace
    {
        bool hitBefore (const Hit& a, const Hit& b) noexcept
        {
            return ! juce::exactlyEqual (a.time, b.time) ? a.time < b.time : a.cls < b.cls;
        }

        bool sameHits (const HitList& a, const HitList& b) noexcept
        {
            if (a.size() != b.size())
                return false;
            for (size_t i = 0; i < a.size(); ++i)
                if (! juce::exactlyEqual (a[i].time, b[i].time) || a[i].cls != b[i].cls || a[i].velocity != b[i].velocity)
                    return false;
            return true;
        }

        double cleanTime (double time) noexcept
        {
            return std::isfinite (time) ? juce::jlimit (0.0, Transcription::maxSeconds, time) : 0.0;
        }

        int cleanClass (int cls) noexcept { return juce::jlimit (0, (int) analysis::numCoarseClasses - 1, cls); }

        /** 並びを保ったまま 1 打を入れて、入れた位置を返す（同じ時刻・同じ種類の打があれば、その後ろ）。 */
        int insertSorted (HitList& hits, const Hit& hit)
        {
            const auto at = std::upper_bound (hits.begin(), hits.end(), hit, hitBefore);
            // 位置は、入れる前に数える。insert は入れ物を取り直すことがあり、取り直した後は、前に取った begin() が使えない。
            // std::distance (hits.begin(), hits.insert (at, hit)) と 1 つの式に書くと、2 つの引数を作る順がコンパイラで違う
            // （Clang は begin() が先で、番号がでたらめになった。GCC と MSVC は insert が先で、たまたま正しかった）
            const auto index = std::distance (hits.begin(), at);
            hits.insert (at, hit);
            return (int) index;
        }

        constexpr int bytesPerHit = 10;

        // hits.mid を読む所の守り（壊れたファイル・わざと作ったファイルで、固まらないように。2026-12-25）。
        // JUCE の MIDI の読み手には、時間が、数の 2 乗で伸びる所が 2 つある（クラウドの Linux、ふつうのビルドで測った）:
        //  - テンポの換算（convertTimestampTicksToSeconds）は、イベント 1 つごとに、テンポと拍子の変わり目を、頭から順に見る
        //    （変わり目 2 万個・140 KB で 1.5 秒、8 万個・560 KB で 23 秒。トラック 200 本 × 500 個・700 KB では 70 秒）
        //  - 音の始まりと終わりの対を作る所（updateMatchedPairs）は、終わりの無い音が続くと、足りない終わりを、並びの途中に
        //    差し込む（同じ音の始まり 20 万個・800 KB で 6 秒、40 万個・1.6 MB で 36 秒）
        // 解析が書く hits.mid は、テンポが 1 つで、10 分の曲でも 200 KB に届かない。
        // 大きさの上限は 2 MB。JUCE の読み手は、イベント 1 つごとに 200 バイトほどを使う（測った値: イベント 270 万個・8.1 MB の
        // ファイルで、3 秒、メモリの山 550 MB）。JUCE の配列は、伸ばすときに、確保できたかを確かめない（メモリが足りないと、落ちる）
        constexpr juce::int64 maxHitsMidiBytes = 2 * 1024 * 1024;
        constexpr double maxTempoWork = 1.0e8; // イベントの数 × テンポと拍子の変わり目の数。1e8 で、0.4 秒ほど
    }

    void sortHits (HitList& hits)
    {
        std::stable_sort (hits.begin(), hits.end(), hitBefore);
    }

    int hitVelocity (const Hit& hit) noexcept
    {
        return hit.velocity > 0 ? juce::jmin (hit.velocity, 127) : 100;
    }

    bool readHitsMidi (const juce::File& file, HitList& hits, juce::String& error)
    {
        hits.clear();
        try
        {
            if (file.getSize() > maxHitsMidiBytes)
            {
                error = utf8 ("MIDI ファイルが大きすぎる（") + juce::String (maxHitsMidiBytes / (1024 * 1024)) + utf8 (" MB まで）: ") + file.getFullPathName();
                return false;
            }
            juce::FileInputStream in (file);
            if (! in.openedOk())
            {
                error = utf8 ("MIDI ファイルを開けない: ") + file.getFullPathName();
                return false;
            }
            juce::MidiFile midi;
            // 音の始まりと終わりの対は、作らせない（打点にするのは、音の始まりだけ。対を作る処理は、終わりの無い音が多いと、固まる）
            if (! midi.readFrom (in, false))
            {
                error = utf8 ("MIDI ファイルとして読めない: ") + file.getFullPathName();
                return false;
            }
            // テンポの換算の手間を、先に数える（換算は、イベント 1 つごとに、テンポと拍子の変わり目を、頭から順に見る）
            juce::int64 events = 0, tempoChanges = 0;
            for (int t = 0; t < midi.getNumTracks(); ++t)
            {
                const auto* track = midi.getTrack (t);
                events += track->getNumEvents();
                for (int i = 0; i < track->getNumEvents(); ++i)
                {
                    const auto& message = track->getEventPointer (i)->message;
                    if (message.isTempoMetaEvent() || message.isTimeSignatureMetaEvent())
                        ++tempoChanges;
                }
            }
            if ((double) events * (double) tempoChanges > maxTempoWork)
            {
                error = utf8 ("MIDI ファイルの、テンポと拍子の変わり目が多すぎる（") + juce::String (tempoChanges) + utf8 (" 個）: ") + file.getFullPathName();
                return false;
            }
            midi.convertTimestampTicksToSeconds();
            for (int t = 0; t < midi.getNumTracks(); ++t)
            {
                const auto* track = midi.getTrack (t);
                for (int i = 0; i < track->getNumEvents(); ++i)
                {
                    const auto& message = track->getEventPointer (i)->message;
                    if (! message.isNoteOn())
                        continue;
                    const char* const name = kit::KitModel::classForNote (message.getNoteNumber());
                    const int cls = name != nullptr ? analysis::classIndex (name) : -1;
                    if (cls < 0)
                        continue;
                    hits.push_back ({ cleanTime (message.getTimeStamp()), cls, juce::jlimit (1, 127, (int) message.getVelocity()) });
                }
            }
            sortHits (hits);
            return true;
        }
        catch (const std::bad_alloc&)
        {
            hits.clear();
            error = utf8 ("メモリが足りなくて、MIDI ファイルを読めない: ") + file.getFullPathName();
            return false;
        }
    }

    juce::String encodeHits (const HitList& hits)
    {
        juce::MemoryOutputStream bytes;
        for (const auto& h : hits)
        {
            bytes.writeDouble (h.time); // リトルエンディアン
            bytes.writeByte ((char) cleanClass (h.cls));
            bytes.writeByte ((char) (h.velocity > 0 ? juce::jmin (h.velocity, 127) : 0)); // 0 は「強さなし」
        }
        return juce::Base64::toBase64 (bytes.getData(), bytes.getDataSize());
    }

    bool decodeHits (const juce::String& text, HitList& hits)
    {
        hits.clear();
        juce::MemoryOutputStream bytes;
        if (! juce::Base64::convertFromBase64 (bytes, text) || bytes.getDataSize() % bytesPerHit != 0)
            return false;
        juce::MemoryInputStream in (bytes.getData(), bytes.getDataSize(), false);
        const size_t count = bytes.getDataSize() / bytesPerHit;
        hits.reserve (count);
        for (size_t i = 0; i < count; ++i)
        {
            Hit h;
            h.time = in.readDouble();
            h.cls = (int) (unsigned char) in.readByte();
            const int velocity = (int) (unsigned char) in.readByte();
            if (! std::isfinite (h.time) || h.time < 0.0 || h.time > Transcription::maxSeconds || h.cls >= analysis::numCoarseClasses || velocity > 127)
            {
                hits.clear();
                return false;
            }
            h.velocity = velocity > 0 ? velocity : -1;
            hits.push_back (h);
        }
        sortHits (hits); // 書いたときに並んでいるはずだが、並びを当てにする処理（プレビュー）のために確かめておく
        return true;
    }

    Transcription::Transcription()
        : current (std::make_shared<const HitList>()), base (current)
    {
    }

    void Transcription::reset (HitList fromAnalysis)
    {
        sortHits (fromAnalysis);
        current = std::make_shared<const HitList> (std::move (fromAnalysis));
        base = current;
        undoStack.clear();
        redoStack.clear();
        gestureCommitted = false; // 下の restore と同じ
        ++revisionCounter;
    }

    void Transcription::restore (HitList currentHits, HitList analysisHits)
    {
        sortHits (currentHits);
        sortHits (analysisHits);
        base = std::make_shared<const HitList> (std::move (analysisHits));
        current = sameHits (currentHits, *base) ? base : std::make_shared<const HitList> (std::move (currentHits));
        undoStack.clear();
        redoStack.clear();
        // まとめている操作（Gesture。なぞっている途中）の間に、入れ替わったとき: 履歴は、いま消えた ＝ 「この操作の分は、もう履歴に積んだ」
        // を下ろす。下ろさないと、この後の、同じ操作の中の変更が、履歴に積まれず、元に戻せない
        gestureCommitted = false;
        ++revisionCounter;
    }

    bool Transcription::isEdited() const
    {
        return current != base && ! sameHits (*current, *base);
    }

    void Transcription::commit (HitList next)
    {
        // Gesture の間は、最初の変更だけを履歴に積む（その後の変更は、いまの打点を置き換えるだけ）
        if (! (gestureActive && gestureCommitted))
        {
            undoStack.push_back (current);
            if ((int) undoStack.size() > maxHistory)
                undoStack.erase (undoStack.begin());
            gestureCommitted = true;
        }
        redoStack.clear();
        current = std::make_shared<const HitList> (std::move (next));
        ++revisionCounter;
    }

    int Transcription::add (double time, int cls, int velocity)
    {
        HitList next (*current);
        const int index = insertSorted (next, { cleanTime (time), cleanClass (cls), juce::jlimit (1, 127, velocity) });
        commit (std::move (next));
        return index;
    }

    void Transcription::remove (int index)
    {
        if (! juce::isPositiveAndBelow (index, size()))
            return;
        HitList next (*current);
        next.erase (next.begin() + index);
        commit (std::move (next));
    }

    int Transcription::move (int index, double time, int cls)
    {
        if (! juce::isPositiveAndBelow (index, size()))
            return -1;
        HitList next (*current);
        Hit hit = next[(size_t) index];
        hit.time = cleanTime (time);
        hit.cls = cleanClass (cls);
        if (juce::exactlyEqual (hit.time, next[(size_t) index].time) && hit.cls == next[(size_t) index].cls)
            return index; // 変わらない（履歴に積まない）
        next.erase (next.begin() + index);
        const int moved = insertSorted (next, hit);
        commit (std::move (next));
        return moved;
    }

    void Transcription::setVelocity (int index, int velocity)
    {
        if (! juce::isPositiveAndBelow (index, size()))
            return;
        velocity = juce::jlimit (1, 127, velocity);
        if ((*current)[(size_t) index].velocity == velocity)
            return;
        HitList next (*current);
        next[(size_t) index].velocity = velocity;
        commit (std::move (next));
    }

    void Transcription::revertToAnalysis()
    {
        if (! isEdited())
            return;
        commit (HitList (*base));
    }

    void Transcription::undo()
    {
        if (undoStack.empty())
            return;
        redoStack.push_back (current);
        current = undoStack.back();
        undoStack.pop_back();
        ++revisionCounter;
    }

    void Transcription::redo()
    {
        if (redoStack.empty())
            return;
        undoStack.push_back (current);
        current = redoStack.back();
        redoStack.pop_back();
        ++revisionCounter;
    }
}
