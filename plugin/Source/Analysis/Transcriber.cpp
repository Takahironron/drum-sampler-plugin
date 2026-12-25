#include "Transcriber.h"

#include "OnnxRuntimeLoader.h"

// ORT_API_MANUAL_INIT はビルドの設定で定義する（ONNX Runtime をリンクせず、OnnxRuntimeLoader が実行時に読み込む）
#include <onnxruntime_cxx_api.h>

#include <stdexcept>

namespace drum::analysis
{
    struct Transcriber::Impl
    {
        Ort::Env env { ORT_LOGGING_LEVEL_WARNING, "drum-transcriber" };
        Ort::SessionOptions options;
        std::unique_ptr<Ort::Session> session;
        std::string inputName, outputName;
    };

    Transcriber::Transcriber (const void* modelBytes, size_t modelSize, ModelInfo info, int numThreads)
        : info_ (std::move (info))
    {
        // ONNX Runtime を読み込む前に API を呼ぶと落ちる。利用状況の送信を切る環境変数も、loadOnnxRuntime が読み込みの前に置く
        if (! isOnnxRuntimeLoaded())
            throw std::runtime_error ("ONNX Runtime を読み込んでいない（先に loadOnnxRuntime を呼ぶ）");
        try
        {
            impl_ = std::make_unique<Impl>();
            // 利用状況の送信を、API でも切る（Windows の配布物は ETW に書く方式で、環境変数を見ない。docs/phase0/ライセンス一覧.md の 6）
            impl_->env.DisableTelemetryEvents();
            if (numThreads > 0)
                impl_->options.SetIntraOpNumThreads (numThreads);
            impl_->options.SetGraphOptimizationLevel (GraphOptimizationLevel::ORT_ENABLE_ALL);
            impl_->session = std::make_unique<Ort::Session> (impl_->env, modelBytes, modelSize, impl_->options);
            Ort::AllocatorWithDefaultOptions allocator;
            impl_->inputName = impl_->session->GetInputNameAllocated (0, allocator).get();
            impl_->outputName = impl_->session->GetOutputNameAllocated (0, allocator).get();
        }
        catch (const Ort::Exception& e)
        {
            throw std::runtime_error (std::string ("ONNX Runtime: ") + e.what());
        }
    }

    Transcriber::~Transcriber() = default;

    std::vector<float> Transcriber::run (const LogMel& features, int& numFramesOut) const
    {
        numFramesOut = 0;
        if (features.numFrames <= 0)
            return {};
        try
        {
            const auto memory = Ort::MemoryInfo::CreateCpu (OrtArenaAllocator, OrtMemTypeDefault);
            const int64_t shape[3] = { 1, features.numFrames, features.numMels };
            // ONNX Runtime は入力を書き換えないが、API が const を取らない
            auto input = Ort::Value::CreateTensor<float> (memory, const_cast<float*> (features.data.data()), features.data.size(), shape, 3);
            const char* inputNames[] = { impl_->inputName.c_str() };
            const char* outputNames[] = { impl_->outputName.c_str() };
            auto outputs = impl_->session->Run (Ort::RunOptions { nullptr }, inputNames, &input, 1, outputNames, 1);
            const auto outInfo = outputs[0].GetTensorTypeAndShapeInfo();
            const auto outShape = outInfo.GetShape(); // [1, frames, classes]
            if (outShape.size() != 3 || outShape[0] != 1 || outShape[2] != static_cast<int64_t> (info_.classes.size()))
                throw std::runtime_error ("ONNX Runtime: モデルの出力の形が [1, frames, classes] ではない");
            // 出力は、単精度の数として読む。型が違うモデル（8 bit の出力など）を、そのまま読むと、確保の外を読む
            if (outInfo.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT)
                throw std::runtime_error ("ONNX Runtime: モデルの出力が、単精度の浮動小数点ではない");
            numFramesOut = static_cast<int> (outShape[1]);
            const float* data = outputs[0].GetTensorData<float>();
            return std::vector<float> (data, data + static_cast<size_t> (outShape[1] * outShape[2]));
        }
        catch (const Ort::Exception& e)
        {
            throw std::runtime_error (std::string ("ONNX Runtime: ") + e.what());
        }
    }

    Transcription Transcriber::transcribe (const std::vector<double>& mono, int sampleRate, const KeepGoing& keepGoing) const
    {
        Transcription out;
        // 間引きと対数メルの間も、止められる（モデルの json の数字が極端だと、ここが何分も掛かる）。推論（run）の間は、止められない。
        // 一度 false が返ったら、もう呼ばない
        bool stopped = false;
        const KeepGoing check = keepGoing ? KeepGoing ([&keepGoing, &stopped]
                                                       {
                                                           if (! stopped && ! keepGoing())
                                                               stopped = true;
                                                           return ! stopped;
                                                       })
                                          : KeepGoing();
        auto x = resampleTo (mono, sampleRate, info_.features.sampleRate, check);
        if (! stopped && info_.levelInput)
        {
            const double gain = inputGain (x, info_.inputLevelDbfs);
            for (auto& v : x)
                v *= gain;
        }
        const auto features = stopped ? LogMel() : logMel (x, info_.features, check);
        if (stopped)
        {
            out.cancelled = true;
            return out;
        }
        out.probabilities = run (features, out.numFrames);
        out.hits = pickHits (out.probabilities.data(), out.numFrames, static_cast<int> (info_.classes.size()), info_.features, info_.thresholds);
        return out;
    }
}
