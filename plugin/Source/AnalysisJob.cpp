#include "AnalysisJob.h"

namespace drum
{
    AnalysisJob::AnalysisJob() : juce::Thread ("DrumSampler analysis") {}

    AnalysisJob::~AnalysisJob()
    {
        stopThread (-1); // 止める合図を出して、止まるまで待つ（強制終了はしない）
        cancelPendingUpdate();
    }

    bool AnalysisJob::start (const StemAnalysisRequest& request)
    {
        if (running.exchange (true))
            return false;
        stopThread (-1); // 前のスレッドは終わっている（`handleAsyncUpdate` で待った）。念のため
        currentRequest = request;
        cancelRequested.store (false);
        stage.store (static_cast<int> (AnalysisStage::reading));
        progress.store (0.0);
        startMilliseconds.store (juce::Time::getMillisecondCounterHiRes());
        // 優先度は低め（重い所は、解析の中で作るスレッドと ONNX Runtime のスレッドが行う。どれも、音を鳴らすスレッドより低い）
        if (! startThread (juce::Thread::Priority::low))
        {
            running.store (false);
            return false;
        }
        return true;
    }

    void AnalysisJob::cancel()
    {
        if (running.load())
        {
            cancelRequested.store (true);
            signalThreadShouldExit();
        }
    }

    AnalysisJob::Status AnalysisJob::status() const noexcept
    {
        Status s;
        s.running = running.load();
        s.cancelling = s.running && cancelRequested.load();
        s.stage = static_cast<AnalysisStage> (stage.load());
        s.progress = progress.load();
        s.elapsedSeconds = s.running ? (juce::Time::getMillisecondCounterHiRes() - startMilliseconds.load()) / 1000.0 : 0.0;
        return s;
    }

    void AnalysisJob::run()
    {
        result = analyzeStem (currentRequest, [this] (AnalysisStage currentStage, double fraction)
        {
            stage.store (static_cast<int> (currentStage));
            progress.store (fraction);
            return ! threadShouldExit();
        });
        triggerAsyncUpdate(); // 続きはメッセージスレッドで（`handleAsyncUpdate`）
    }

    void AnalysisJob::handleAsyncUpdate()
    {
        stopThread (-1); // `run` は終わっている（か、終わる所）。スレッドが消えるのを待つ
        running.store (false);
        cancelRequested.store (false);
        if (onFinished)
            onFinished (result);
    }
}
