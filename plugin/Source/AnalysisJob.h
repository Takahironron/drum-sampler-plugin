// 解析（ステム → キットのフォルダ。StemAnalysis の `analyzeStem`）を、裏のスレッドで動かす。プロセッサーが 1 つ持つ。
//
//   - `start`・`cancel`・`onFinished` は、メッセージスレッドで使う。
//   - 進み具合（`status`）は、どのスレッドからでも読める（画面はタイマーで読む）。
//   - 終わる（成功、失敗、中止）と、メッセージスレッドで `onFinished` が呼ばれる。
//   - 壊すとき（プラグインを閉じるとき）は、止める合図を出して、止まるまで待つ。スレッドを強制終了しない
//     （推論の途中で殺すと、ONNX Runtime のスレッドやメモリが壊れる）。パート分けの間は 1 回の更新ごと（3 分の曲で
//     0.4 秒ほど）に合図を見る。採譜の間（3 分の曲で 1〜2 秒）は見ないので、その分は待つ。
//
// 音を鳴らすスレッドには関わらない（解析も、結果のキットの読み込みも、別のスレッド）。
#pragma once

#include <juce_events/juce_events.h>

#include "StemAnalysis.h"

#include <atomic>
#include <functional>

namespace drum
{
    class AnalysisJob final : private juce::Thread,
                              private juce::AsyncUpdater
    {
    public:
        struct Status
        {
            bool running = false;    // 解析の途中（終わって `onFinished` が呼ばれるまで）
            bool cancelling = false; // 止める合図を出した後
            AnalysisStage stage = AnalysisStage::reading;
            double progress = 0.0;       // 全体の進み具合（0〜1）
            double elapsedSeconds = 0.0; // 始めてからの時間
        };

        AnalysisJob();
        ~AnalysisJob() override;

        /** 解析を始める。前の解析の途中なら何もせず false。 */
        bool start (const StemAnalysisRequest& request);

        /** 止める合図を出す（すぐ戻る）。止まると、`onFinished` が `cancelled` の結果で呼ばれる。 */
        void cancel();

        bool isRunning() const noexcept { return running.load(); }
        Status status() const noexcept;

        /** いまの（または直近の）解析の頼み。メッセージスレッドから。 */
        const StemAnalysisRequest& request() const noexcept { return currentRequest; }

        /** 解析が終わったとき、メッセージスレッドで呼ばれる。 */
        std::function<void (const StemAnalysisResult&)> onFinished;

    private:
        void run() override;
        void handleAsyncUpdate() override;

        StemAnalysisRequest currentRequest; // `start` で置く。スレッドは読むだけ
        StemAnalysisResult result;          // スレッドが書き、スレッドが終わってからメッセージスレッドが読む
        std::atomic<bool> running { false };
        std::atomic<bool> cancelRequested { false };
        std::atomic<int> stage { 0 };
        std::atomic<double> progress { 0.0 };
        std::atomic<double> startMilliseconds { 0.0 };

        JUCE_DECLARE_NON_COPYABLE_WITH_LEAK_DETECTOR (AnalysisJob)
    };
}
