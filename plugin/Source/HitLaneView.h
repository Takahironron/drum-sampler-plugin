#pragma once

#include "PluginProcessor.h"

#include <functional>

namespace drum
{
    /** 解析の画面のタイムライン（計画書 5 章 ① 解析「採譜の修正」）。

        上から: 時刻の目盛り、元のステムの波形、種類ごとのレーン（キック、スネア、ハイハット、タム、シンバル）、横のスクロールバー。
        レーンには、打点を縦の棒で出す（高さは強さ）。縦の白い線は、プレビューの再生の位置。

        操作:
          - 目盛りか波形を押す（か、なぞる）: 再生の位置を、そこへ動かす
          - 打を押す: 選ぶ（その音が鳴る）。そのままなぞる: 時刻を動かす。別のレーンへ動かすと、種類が変わる
          - レーンの空いた所をダブルクリック: そこに打を足す
          - 選んだ打の強さ・種類・時刻を数字で直す、消す、は、右の詳細欄で（AnalysisPage）。Delete キーでも消せる
          - ホイール: 横に動かす。Ctrl（macOS は Cmd）＋ホイール: マウスの位置を中心に、拡大・縮小

        どの手直しも、プロセッサーの打点（Transcription）を変える（履歴に積まれて、元に戻せる）。なぞっている間の変更は、
        1 つの履歴にまとまる。 */
    class HitLaneView final : public juce::Component,
                              private juce::ScrollBar::Listener
    {
    public:
        explicit HitLaneView (DrumSamplerAudioProcessor&);
        ~HitLaneView() override;

        void paint (juce::Graphics&) override;
        void resized() override;
        void mouseDown (const juce::MouseEvent&) override;
        void mouseDrag (const juce::MouseEvent&) override;
        void mouseUp (const juce::MouseEvent&) override;
        void mouseDoubleClick (const juce::MouseEvent&) override;
        void mouseWheelMove (const juce::MouseEvent&, const juce::MouseWheelDetails&) override;
        bool keyPressed (const juce::KeyPress&) override;

        /** 打点、ステム、キットが変わっていたら、表示を直す（画面のタイマーから。変わっていなければ何もしない）。 */
        void refresh();
        /** 再生の位置（縦の線）。再生の途中で、線が見えている範囲の外に出たら、範囲を送る。 */
        void setPlayhead (double seconds, bool playing);

        // ---- 選んでいる打 ----

        /** 選んでいる打の番号（プロセッサーの打点の一覧の中の位置）。選んでいなければ −1。 */
        int selectedHit() const noexcept { return selected; }
        void selectHit (int index);
        /** 選んでいる打が変わった（か、その中身が変わった）ときに呼ばれる。 */
        std::function<void()> onSelectionChanged;

        // 選んでいる打の手直し（詳細欄から）。どれも、選んでいなければ何もしない
        void setSelectedVelocity (int velocity);
        void setSelectedClass (int cls);
        void setSelectedTime (double seconds);
        void deleteSelected();
        /** 打を足して、選ぶ。 */
        void addHit (double seconds, int cls, int velocity = 100);

        // ---- 見えている範囲 ----

        double viewStart() const noexcept { return viewStartSeconds; }
        double viewLength() const noexcept { return viewLengthSeconds; }
        /** 全体の長さ（プレビューの長さ: ステムの長さ。ステムが無ければ、最後の打の 2 秒後で、短くても 4 秒）。 */
        double totalLength() const noexcept { return totalSeconds; }
        void setView (double startSeconds, double lengthSeconds);
        /** 見えている範囲の中心を保って、拡大（factor < 1）・縮小（factor > 1）する。 */
        void zoom (double factor);
        void showAll();

        // ---- 座標（確認用のプログラムからも使う） ----

        float xForTime (double seconds) const noexcept;
        double timeForX (float x) const noexcept;
        juce::Rectangle<int> rulerBounds() const noexcept { return rulerArea; }
        juce::Rectangle<int> waveformBounds() const noexcept { return waveArea; }
        juce::Rectangle<int> laneBounds (int cls) const noexcept;
        /** その打の棒の、真ん中の位置。 */
        juce::Point<float> hitPosition (int index) const;

    private:
        enum class DragMode { none, seek, hit };

        void scrollBarMoved (juce::ScrollBar*, double newRangeStart) override;
        int laneAt (int y) const noexcept;
        int hitNear (juce::Point<float> position) const;
        float barHeight (const Hit& hit, int laneHeight) const noexcept;
        void updateTotalLength();
        void updateScrollBar();
        void selectionChanged();
        void rememberView();
        /** 打点を変える（edit は、変えた後に選ぶ打の番号を返す。選ばないなら −1）。変えた結果を、すぐ表示に写す。
            表示している一覧の後で、打点が外から入れ替わっていたら（状態の読み込み、キットの読み込み）、変えずに、表示を合わせ直す。 */
        void applyEdit (const std::function<int (Transcription&)>& edit);
        void paintRuler (juce::Graphics&, juce::Rectangle<int> clip);
        void paintWaveform (juce::Graphics&, juce::Rectangle<int> clip);
        void paintLanes (juce::Graphics&, juce::Rectangle<int> clip);

        DrumSamplerAudioProcessor& processor;
        juce::ScrollBar scrollBar { false };
        juce::Rectangle<int> gutterArea, rulerArea, waveArea, lanesArea;

        Transcription::Ptr hits;      // いま描いている打点の一覧
        int seenHitsRevision = -1;
        int seenRevision = -1;
        juce::File seenKit, seenStem;
        bool everLaidOut = false;

        int selected = -1;
        Hit selectedCopy;             // 選んでいる打の中身（一覧が外から変わったとき、同じ打を探し直す）

        double totalSeconds = 4.0;
        double viewStartSeconds = 0.0, viewLengthSeconds = 4.0;
        double playhead = 0.0;

        DragMode dragMode = DragMode::none;
        bool dragMoved = false;       // なぞり始めた（手直しのまとまりを開いた）
        double dragTimeOffset = 0.0;  // 押した位置と、打の時刻の差
        int dragStartClass = 0;

        JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (HitLaneView)
    };
}
