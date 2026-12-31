// 解析の全体（Source/StemAnalysis の analyzeStem）を、共有ライブラリ（Windows は DLL）にしたもの。確認用。製品には入れない。
//
// プラグイン（VST3）は、ホスト（DAW）の実行ファイルとは別のフォルダにある DLL で、ONNX Runtime を読み込むコードも、その DLL の
// 中にある。ほかの確認用のプログラムは、どれも実行ファイルで、ONNX Runtime が、その隣にある ＝ 「DLL の中から、自分の隣の
// ONNX Runtime を探して読み込む」形を、通していない（pluginval は、プラグインを読み込むが、解析は動かさない）。
// このモジュールを、別のフォルダの実行ファイル（Tools/ModuleHostTest.cpp）が、絶対パスで読み込んで、解析を呼ぶ:
//   - ONNX Runtime を、このモジュールの隣から読み込むこと（ホストの実行ファイルの隣ではない）
//   - 結果が、実行ファイル（AnalyzeStem）での解析と、同じになること
//   - モジュールを外して、読み込み直しても、動くこと（ONNX Runtime は、プロセスに読み込まれたまま残る。DAW が、プラグインを
//     外して、入れ直す場面）
// Windows では、このモジュールは、製品と同じく、C++ の実行時ライブラリを中に入れてビルドする（/MT）。ホストの側は、/MD
// （多くの DAW と同じく、実行時 DLL を、PC から読み込む）＝ ONNX Runtime は、ホストが先に読み込んだ実行時 DLL につながる。
// 検査は analysis/pipeline_parity.py module（CI: transcribe-parity.yml の Windows）。
//
// ホストとの受け渡しは、C の型だけ（文字列は UTF-8。結果の文は、ホストが用意した入れ物に書く）: 実行時ライブラリが別々なので、
// C++ の物（std::string など）や、確保したメモリを、境目を越えて渡さない。
#include <juce_core/juce_core.h>

#include "../Source/Analysis/OnnxRuntimeLoader.h"
#include "../Source/StemAnalysis.h"

#include <algorithm>
#include <cstring>
#include <exception>
#include <string>

#if defined (_WIN32)
 #define DRUM_MODULE_EXPORT __declspec (dllexport)
#else
 #define DRUM_MODULE_EXPORT __attribute__ ((visibility ("default")))
#endif

namespace
{
    juce::File fileFromUtf8 (const char* text)
    {
        return juce::File (juce::String (juce::CharPointer_UTF8 (text)));
    }

    void copyText (const std::string& from, char* to, int size)
    {
        if (to == nullptr || size <= 0)
            return;
        const auto count = std::min (from.size(), static_cast<size_t> (size - 1));
        std::memcpy (to, from.data(), count);
        to[count] = '\0';
    }
}

extern "C"
{
    /** ステム 1 本を解析して、結果のフォルダを作る（AnalyzeStem と同じ処理）。場所は、どれも絶対パス（UTF-8）。
        戻り値は、成功 0、失敗 1。`text`（大きさ `textSize`）に、UTF-8 の文を書く:
          成功: 「項目=値」の行（onnxruntime_version、onnxruntime_location、vc_runtime、seconds、hits）
          失敗: 理由の文 */
    DRUM_MODULE_EXPORT int drumAnalyzeStemInModule (const char* stemUtf8, const char* modelUtf8, const char* outputDirUtf8, char* text, int textSize)
    {
        std::string report;
        int code = 1;
        try // 例外を、C の境目の外に出さない
        {
            if (stemUtf8 == nullptr || modelUtf8 == nullptr || outputDirUtf8 == nullptr)
            {
                report = "引数が無い";
            }
            else
            {
                drum::StemAnalysisRequest request;
                request.stem = fileFromUtf8 (stemUtf8);
                request.model = fileFromUtf8 (modelUtf8);
                request.outputDir = fileFromUtf8 (outputDirUtf8);
                const auto result = drum::analyzeStem (request, [] (drum::AnalysisStage, double) { return true; });
                if (result.ok)
                {
                    int hits = 0;
                    for (const int n : result.hits)
                        hits += n;
                    report = "onnxruntime_version=" + drum::analysis::onnxRuntimeVersion() + "\n"
                           + "onnxruntime_location=" + drum::analysis::pathToUtf8 (drum::analysis::onnxRuntimeLocation()) + "\n"
                           + "vc_runtime=" + drum::analysis::onnxRuntimeVcRuntimeNote() + "\n"
                           + "seconds=" + std::to_string (result.seconds) + "\n"
                           + "hits=" + std::to_string (hits) + "\n";
                    code = 0;
                }
                else
                {
                    report = result.error.toStdString();
                }
            }
        }
        catch (const std::exception& e)
        {
            report = std::string ("例外: ") + e.what();
        }
        catch (...)
        {
            report = "例外";
        }
        copyText (report, text, textSize);
        return code;
    }
}
