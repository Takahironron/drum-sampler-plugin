// 採譜: ドラムのステム（モノラル）→ 打点（時刻・種類）。ONNX のモデルを ONNX Runtime（MIT）で動かす。
// Python の `drumeval.infer.transcribe_onnx` と同じ結果を出す（analysis/transcribe_parity.py で突き合わせる）。
//
// 推論は重いので、裏のスレッドで呼ぶ。オーディオスレッドからは呼ばない。
#pragma once

#include "Features.h"

#include <memory>
#include <string>
#include <vector>

namespace drum::analysis
{
    /** モデルの json（.onnx と同じ名前）の中身。 */
    struct ModelInfo
    {
        FeatureConfig features;
        std::vector<std::string> classes; // 出力の列の順（例: kick, snare, hihat, tom, cymbal）
        std::vector<float> thresholds;    // 種類ごとのしきい値（classes と同じ順）
        // 入力の音量（json の "input_level": {"stat": "peak", "dbfs": -15.0}）。あれば、間引いた後の音の最大値を
        // inputLevelDbfs にそろえてから対数メルを作る（モデルは、音量をそろえずに対数メルを見るので、学習した音量から外れると答えが変わる）
        bool levelInput = false;
        double inputLevelDbfs = 0.0;
    };

    struct Transcription
    {
        std::vector<Onset> hits;
        int numFrames = 0;
        std::vector<float> probabilities; // 行優先の [numFrames × classes]
        bool cancelled = false;           // `keepGoing` が false を返して、途中で止めた（ほかの中身は、空）
    };

    class Transcriber
    {
    public:
        /** `modelBytes` は .onnx の中身。読めなければ std::runtime_error を投げる。
            先に `loadOnnxRuntime`（OnnxRuntimeLoader.h）で ONNX Runtime を読み込んでおく（まだなら std::runtime_error）。 */
        Transcriber (const void* modelBytes, size_t modelSize, ModelInfo info, int numThreads = 0);
        ~Transcriber();

        Transcriber (const Transcriber&) = delete;
        Transcriber& operator= (const Transcriber&) = delete;

        const ModelInfo& info() const noexcept { return info_; }

        /** 対数メル（[frames × mels]）→ 確率（[frames × classes]）。 */
        std::vector<float> run (const LogMel& features, int& numFramesOut) const;

        /** `sampleRate` のモノラルの音 → 打点。間引き、入力の音量をそろえる（`info().levelInput` のとき）、対数メル、推論、打点を拾う、を順に行う。 */
        Transcription transcribe (const std::vector<double>& mono, int sampleRate, const KeepGoing& keepGoing = {}) const;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
        ModelInfo info_;
    };
}
