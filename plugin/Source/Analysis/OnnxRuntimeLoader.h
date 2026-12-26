// ONNX Runtime（MIT）の共有ライブラリを、場所を指定して実行時に読み込む。
//
// リンクしない理由: プラグインは DAW のプロセスの中で動く。Windows は、プラグインが頼る DLL を「DAW の実行ファイルのフォルダ →
// System32 → …」の順に探すので、リンクしておくと、プラグインの隣に置いた DLL ではなく、Windows に元から入っている古い
// onnxruntime.dll（System32）や、他のプラグインが読み込んだ別の版を掴む。絶対パスで読み込めば、同じ名前の別の DLL が既に
// 読み込まれていても、指定したファイルが別に読み込まれる。ライブラリが見つからないときも、プラグインそのものは読み込める
// （解析だけが使えない）。
//
// JUCE に依らない。ファイルを読むので、オーディオスレッドからは呼ばない。
#pragma once

#include <filesystem>
#include <string>

namespace drum::analysis
{
    /** OS ごとのライブラリのファイル名（onnxruntime.dll／libonnxruntime.so／libonnxruntime.dylib）。 */
    const char* onnxRuntimeFileName() noexcept;

    /** このコードが入っている実行ファイル（プラグインなら、プラグインの本体）のあるフォルダ。分からなければ空。 */
    std::filesystem::path thisBinaryDirectory();

    /** ライブラリを読み込み、ONNX Runtime の API を使えるようにする。プロセスで 1 回だけ行い、済んでいれば何もせず true。
        `library` が空なら `thisBinaryDirectory() / onnxRuntimeFileName()`（ビルドがそこに写す）。
        読み込む前に、利用状況の送信（テレメトリ）を切る環境変数を置く。失敗したら false と理由（後でもう一度試せる）。
        どのスレッドから呼んでもよい。読み込んだライブラリは、プロセスが終わるまで外さない。 */
    bool loadOnnxRuntime (const std::filesystem::path& library, std::string& error);

    bool isOnnxRuntimeLoaded() noexcept;

    /** 読み込んだライブラリの版（例: "1.31.0"）。読み込んでいなければ空。 */
    std::string onnxRuntimeVersion();

    /** 読み込んだライブラリの場所。読み込んでいなければ空。 */
    std::filesystem::path onnxRuntimeLocation();

    /** Windows: loadOnnxRuntime が調べた、Visual C++ の実行時 DLL（MSVCP140.dll。ONNX Runtime の配布物は、プロセスが先に読み込んで
        いるものか、PC に入っているものを使う）の場所と版を、1 行にしたもの（確認用）。調べていない・見つからなかった・ほかの OS では、空。
        古くて、ONNX Runtime を使うと落ちる版（14.38 より前）のとき、loadOnnxRuntime は、false と、理由の文を返す。 */
    std::string onnxRuntimeVcRuntimeNote();

    /** テスト用（確認用のプログラムだけが呼ぶ。プラグインからは呼ばない）: この後の loadOnnxRuntime で、読み込む前の、Visual C++ の
        実行時 DLL の確かめを飛ばす。読み込んだ後の確かめ（古ければ、ONNX Runtime の関数を呼ばずに断る）は、飛ばせない。
        読み込んだ後の確かめで断る枝は、ふつうの PC では通らない（Windows が DLL を探す順の後ろの方 ＝ PATH などから、古い版が
        読み込まれたときだけ）。CI で、その枝を通すために使う（TranscribeTest --skip-vc-runtime-check-before-load）。 */
    void skipVcRuntimeCheckBeforeLoadForTests();

    /** パスを UTF-8 の文字列にする（エラーの文に入れる用）。 */
    std::string pathToUtf8 (const std::filesystem::path& path);
}
