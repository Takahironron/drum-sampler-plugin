// 採譜の結果（打点の一覧）と、その手直し（計画書 5 章の ① 解析「採譜の修正」）。
//
// 打点は、キットのフォルダの hits.mid（解析が書いたもの）から読む。画面で直した結果は、ここが持つ（プロジェクトの状態に保存する。
// キットのフォルダの hits.mid は、解析の結果のまま残す ＝ 「解析の結果に戻す」で戻れる）。
// どの手直しも履歴に積み、元に戻せる（「自動の結果は提案として出し、元に戻せる」）。
//
// メッセージスレッドで使う。音を鳴らすスレッドへは、`hits()` の参照（作った後は変えない一覧）を Preview に渡す。
#pragma once

#include <juce_audio_basics/juce_audio_basics.h>

#include "Analysis/Types.h"

#include <memory>
#include <vector>

namespace drum
{
    using Hit = analysis::Hit;
    using HitList = std::vector<Hit>;

    /** 時刻の順（同じ時刻なら種類の順）に並べる。 */
    void sortHits (HitList& hits);

    /** 打の強さ（無い打は 100。1〜127 に収める）。MIDI に書くとき、鳴らすときの値。 */
    int hitVelocity (const Hit& hit) noexcept;

    /** 標準 MIDI ファイルを、打点の一覧として読む（ノートオンだけ。ノート番号 → 種類は GM ドラムマップ（KitModel::classForNote）。
        どの種類にも当たらないノートは捨てる。時刻は、ファイルのテンポで秒に直す）。
        解析が書いた hits.mid（120 BPM、1 拍 960）を読むと、書いたときの刻み（1/1920 秒）の時刻が戻る。
        2 MB を超えるファイルと、テンポと拍子の変わり目が多すぎるファイル（読むのに、何十秒も掛かる）は、理由を付けて断る。 */
    bool readHitsMidi (const juce::File& file, HitList& hits, juce::String& error);

    /** 打点の一覧を、プロジェクトの状態に入れる文字列にする（1 打 10 バイト: 時刻（倍精度、リトルエンディアン）、種類、強さ。base64）。
        読み直すと、同じ値が戻る。 */
    juce::String encodeHits (const HitList& hits);
    bool decodeHits (const juce::String& text, HitList& hits);

    class Transcription
    {
    public:
        using Ptr = std::shared_ptr<const HitList>;

        static constexpr int maxHistory = 200;       // 元に戻せる回数
        static constexpr double maxSeconds = 3600.0; // 時刻の上限（入れ間違いの歯止め）

        Transcription();

        /** 新しい採譜の結果に差し替える（キットを読んだとき、解析が終わったとき）。履歴は消える。 */
        void reset (HitList fromAnalysis);
        /** 保存してあった状態に戻す: いまの打点と、解析の結果（「解析の結果に戻す」の行き先）。履歴は消える。
            reset も restore も、Gesture の途中で呼ばれてよい（その後の、同じ Gesture の中の変更は、あらためて履歴に 1 つ積む）。 */
        void restore (HitList currentHits, HitList analysisHits);

        /** いまの打点（時刻の順。作った後は変えない一覧）。空のこともある。 */
        Ptr hits() const noexcept { return current; }
        /** 解析の結果（手直しの前）。 */
        Ptr analysisHits() const noexcept { return base; }
        int size() const noexcept { return (int) current->size(); }
        /** 解析の結果から変えてあるか。 */
        bool isEdited() const;
        /** 打点が変わるたびに増える（画面とプロセッサーが、作り直すかどうかを決めるのに使う）。 */
        int revision() const noexcept { return revisionCounter; }

        // ---- 手直し。どれも履歴に 1 つ積む（ドラッグのように続く操作は、Gesture でまとめる） ----

        /** 打を足す。足した打の番号を返す。 */
        int add (double time, int cls, int velocity);
        /** 打を消す。 */
        void remove (int index);
        /** 打の時刻と種類を変える。変えた後の番号を返す（並びの中の位置が変わる）。 */
        int move (int index, double time, int cls);
        /** 打の強さ（1〜127）を変える。 */
        void setVelocity (int index, int velocity);
        /** 解析の結果に戻す（これも、元に戻せる）。 */
        void revertToAnalysis();

        bool canUndo() const noexcept { return ! undoStack.empty(); }
        bool canRedo() const noexcept { return ! redoStack.empty(); }
        void undo();
        void redo();

        /** ドラッグの間のように、細かい変更が続く操作を、履歴の 1 つにまとめる（生きている間の変更が、1 回の「元に戻す」で戻る）。 */
        class Gesture
        {
        public:
            explicit Gesture (Transcription& t) : owner (t) { owner.gestureActive = true; owner.gestureCommitted = false; }
            ~Gesture() { owner.gestureActive = false; }

        private:
            Transcription& owner;
            JUCE_DECLARE_NON_COPYABLE (Gesture)
        };

    private:
        void commit (HitList next);

        Ptr current, base;
        std::vector<Ptr> undoStack, redoStack;
        bool gestureActive = false, gestureCommitted = false;
        int revisionCounter = 0;
    };
}
