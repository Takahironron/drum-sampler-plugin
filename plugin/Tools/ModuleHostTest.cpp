// 解析のモジュール（Tools/AnalyzeStemModule.cpp の共有ライブラリ）を、別のフォルダから読み込んで、解析を呼ぶ小さいホスト。確認用。
// プラグインが DAW の中で動く形（ホストの実行ファイルとは別のフォルダの DLL の中で、解析する）を、DAW 無しで通す。
//
// 使い方:
//   ModuleHostTest <モジュール> <ステム> <model.onnx> <出力フォルダ>
//
// すること（2 回くり返す。結果は、出力フォルダの round1 と round2）:
//   1. モジュールを、絶対パスで読み込む（DAW が、プラグインを読み込むのと同じ）
//   2. 解析を呼ぶ。ONNX Runtime が、モジュールの隣から読み込まれたこと（このホストの隣ではない）を確かめる
//   3. モジュールを外す（Windows では、プロセスに残っていないことも確かめる。ONNX Runtime は、残る）
// 2 回目は、ONNX Runtime が読み込まれたままのプロセスに、モジュールを読み込み直す場面（DAW が、プラグインを外して、入れ直す）。
// 終了コードは、合格 0、不合格 1、使い方の誤り 2。結果のフォルダを、実行ファイルでの解析と比べるのは analysis/pipeline_parity.py module。
//
// JUCE は使わない（モジュールとは、C の関数 1 つだけでつながる）。Windows では、このホストだけ、C++ の実行時ライブラリを DLL から
// 使う形（/MD）でビルドする ＝ 多くの DAW と同じく、MSVCP140.dll を、PC から読み込んでいる。ONNX Runtime は、それにつながる。
#include <cstring>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#if defined (_WIN32)
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #include <windows.h>
#else
 #include <dlfcn.h>
#endif

namespace
{
    using AnalyzeFn = int (*) (const char*, const char*, const char*, char*, int);
    constexpr const char* functionName = "drumAnalyzeStemInModule";

   #if defined (_WIN32)
    using Module = HMODULE;

    std::string toUtf8 (const std::wstring& text)
    {
        if (text.empty())
            return {};
        const int size = WideCharToMultiByte (CP_UTF8, 0, text.data(), static_cast<int> (text.size()), nullptr, 0, nullptr, nullptr);
        std::string out (static_cast<size_t> (size > 0 ? size : 0), '\0');
        if (size > 0)
            WideCharToMultiByte (CP_UTF8, 0, text.data(), static_cast<int> (text.size()), out.data(), size, nullptr, nullptr);
        return out;
    }

    std::filesystem::path fromUtf8 (const std::string& text)
    {
        if (text.empty())
            return {};
        const int size = MultiByteToWideChar (CP_UTF8, 0, text.data(), static_cast<int> (text.size()), nullptr, 0);
        std::wstring out (static_cast<size_t> (size > 0 ? size : 0), L'\0');
        if (size > 0)
            MultiByteToWideChar (CP_UTF8, 0, text.data(), static_cast<int> (text.size()), out.data(), size);
        return std::filesystem::path (out);
    }

    std::string pathText (const std::filesystem::path& path) { return toUtf8 (path.wstring()); }

    std::filesystem::path modulePath (HMODULE module)
    {
        std::wstring buffer (32768, L'\0');
        const DWORD length = GetModuleFileNameW (module, buffer.data(), static_cast<DWORD> (buffer.size()));
        buffer.resize (length);
        return std::filesystem::path (buffer);
    }

    std::filesystem::path hostFolder (const std::filesystem::path&) { return modulePath (nullptr).parent_path(); }

    Module openModule (const std::filesystem::path& file, std::string& error)
    {
        const HMODULE module = LoadLibraryW (file.wstring().c_str());
        if (module == nullptr)
            error = "Windows のエラー " + std::to_string (GetLastError());
        return module;
    }

    AnalyzeFn findFunction (Module module) { return reinterpret_cast<AnalyzeFn> (reinterpret_cast<void*> (GetProcAddress (module, functionName))); }

    bool closeModule (Module module) { return FreeLibrary (module) != 0; }

    /** 外した後、プロセスに残っているか（残っていれば、次の読み込みは、読み込み直しにならない）。 */
    bool stillLoaded (const std::filesystem::path& file) { return GetModuleHandleW (file.filename().wstring().c_str()) != nullptr; }

    /** このホストが読み込んでいる MSVCP140.dll の場所（読み込んでいなければ、空）。 */
    std::string hostVcRuntime()
    {
        const HMODULE module = GetModuleHandleW (L"msvcp140.dll");
        return module != nullptr ? pathText (modulePath (module)) : std::string();
    }
   #else
    using Module = void*;

    std::filesystem::path fromUtf8 (const std::string& text) { return std::filesystem::path (text); }
    std::string pathText (const std::filesystem::path& path) { return path.string(); }

    std::filesystem::path hostFolder (const std::filesystem::path& argv0)
    {
        std::error_code ec;
        auto self = std::filesystem::read_symlink ("/proc/self/exe", ec); // Linux
        if (ec || self.empty())
            self = std::filesystem::absolute (argv0, ec);
        return self.parent_path();
    }

    Module openModule (const std::filesystem::path& file, std::string& error)
    {
        void* const module = dlopen (file.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (module == nullptr)
        {
            const char* const text = dlerror();
            error = text != nullptr ? text : "dlopen の失敗";
        }
        return module;
    }

    AnalyzeFn findFunction (Module module) { return reinterpret_cast<AnalyzeFn> (dlsym (module, functionName)); }

    bool closeModule (Module module) { return dlclose (module) == 0; }

    bool stillLoaded (const std::filesystem::path& file)
    {
        void* const module = dlopen (file.c_str(), RTLD_NOW | RTLD_NOLOAD);
        if (module == nullptr)
            return false;
        dlclose (module); // 調べるために足した参照を返す
        return true;
    }
   #endif

    /** 「項目=値」の行から、値を取る（無ければ空）。 */
    std::string valueOf (const std::string& report, const std::string& key)
    {
        std::istringstream lines (report);
        std::string line;
        while (std::getline (lines, line))
            if (line.compare (0, key.size() + 1, key + "=") == 0)
                return line.substr (key.size() + 1);
        return {};
    }

    bool sameFolder (const std::filesystem::path& a, const std::filesystem::path& b)
    {
        std::error_code ec;
        return ! a.empty() && ! b.empty() && std::filesystem::equivalent (a, b, ec) && ! ec;
    }

    /** モジュールを読み込んで、解析を 1 回呼んで、外す。確かめたことを書いて、合格なら true。 */
    bool runRound (int round, const std::filesystem::path& module, const std::filesystem::path& host, const std::string& stem,
                   const std::string& model, const std::filesystem::path& outputDir)
    {
        std::cout << "--- " << round << " 回目" << std::endl;
        std::string error;
        const Module handle = openModule (module, error);
        if (handle == nullptr)
        {
            std::cout << "  × モジュールを読み込めない: " << error << std::endl;
            return false;
        }
        bool ok = true;
        std::filesystem::path onnxRuntime; // 解析が知らせた、ONNX Runtime の場所
        const AnalyzeFn analyze = findFunction (handle);
        if (analyze == nullptr)
        {
            std::cout << "  × モジュールに、関数 " << functionName << " が無い" << std::endl;
            ok = false;
        }
        else
        {
            std::vector<char> text (16384, '\0');
            const std::string out = pathText (outputDir);
            const int code = analyze (stem.c_str(), model.c_str(), out.c_str(), text.data(), static_cast<int> (text.size()));
            const std::string report (text.data());
            if (code != 0)
            {
                std::cout << "  × 解析に失敗（戻り値 " << code << "）: " << report << std::endl;
                ok = false;
            }
            else
            {
                std::istringstream lines (report);
                std::string line;
                while (std::getline (lines, line))
                    std::cout << "    " << line << std::endl;
                std::cout << "  ○ 解析が終わる（" << out << "）" << std::endl;

                const auto location = fromUtf8 (valueOf (report, "onnxruntime_location"));
                onnxRuntime = location;
                const bool besideModule = sameFolder (location.parent_path(), module.parent_path());
                const bool besideHost = sameFolder (location.parent_path(), host);
                std::cout << (besideModule && ! besideHost ? "  ○ " : "  × ") << "ONNX Runtime は、モジュールの隣から読み込まれた（ホストの隣ではない）" << std::endl;
                ok = ok && besideModule && ! besideHost;
               #if defined (_WIN32)
                // ホストは /MD ＝ MSVCP140.dll を先に読み込んでいる。ONNX Runtime は、それにつながる（DAW の中と同じ形）
                const bool usedHostRuntime = valueOf (report, "vc_runtime").find ("先に読み込んでいた") != std::string::npos;
                std::cout << (usedHostRuntime ? "  ○ " : "  × ") << "ONNX Runtime が使う実行時 DLL は、このプロセスが先に読み込んでいたもの" << std::endl;
                ok = ok && usedHostRuntime;
               #endif
            }
        }
        if (! closeModule (handle))
        {
            std::cout << "  × モジュールを外せない" << std::endl;
            return false;
        }
        const bool remains = stillLoaded (module);
       #if defined (_WIN32)
        std::cout << (remains ? "  × モジュールが、外した後も、プロセスに残っている" : "  ○ モジュールを外した（プロセスに残っていない）") << std::endl;
        ok = ok && ! remains;
       #else
        // Windows 以外では、合否に入れない（共有ライブラリを、外さずに置くことがある ＝ OS の作り。製品は Windows）
        std::cout << "    モジュールを外した（" << (remains ? "プロセスには残っている" : "プロセスに残っていない") << "）" << std::endl;
       #endif
        // ONNX Runtime は、読み込みに成功した後は、外さない作り（loadOnnxRuntime）。モジュールを外した後の様子を、書いておく（合否には入れない）
        if (! onnxRuntime.empty())
            std::cout << "    ONNX Runtime は、モジュールを外した後、" << (stillLoaded (onnxRuntime) ? "プロセスに残っている" : "プロセスに残っていない") << std::endl;
        return ok;
    }

    int run (const std::vector<std::filesystem::path>& args, const std::filesystem::path& argv0)
    {
        if (args.size() != 4)
        {
            std::cerr << "使い方: ModuleHostTest <モジュール> <ステム> <model.onnx> <出力フォルダ>" << std::endl;
            return 2;
        }
        std::error_code ec;
        const auto module = std::filesystem::absolute (args[0], ec);
        const auto stem = pathText (std::filesystem::absolute (args[1], ec));
        const auto model = pathText (std::filesystem::absolute (args[2], ec));
        const auto outputDir = std::filesystem::absolute (args[3], ec);
        const auto host = hostFolder (argv0);
        std::cout << "ホストの実行ファイルのフォルダ: " << pathText (host) << std::endl;
        std::cout << "モジュール: " << pathText (module) << std::endl;

        bool ok = true;
        if (sameFolder (host, module.parent_path()))
        {
            std::cout << "  × ホストとモジュールが、同じフォルダにある（別のフォルダに置いて確かめる）" << std::endl;
            ok = false;
        }
       #if defined (_WIN32)
        const auto runtime = hostVcRuntime();
        std::cout << (runtime.empty() ? "  × このホストは、MSVCP140.dll を読み込んでいない（/MD でビルドする）"
                                      : "  ○ このホストが読み込んでいる実行時 DLL: " + runtime) << std::endl;
        ok = ok && ! runtime.empty();
       #endif
        for (int round = 1; round <= 2; ++round)
            ok = runRound (round, module, host, stem, model, outputDir / ("round" + std::to_string (round))) && ok;

        std::cout << (ok ? "合格" : "不合格") << std::endl;
        return ok ? 0 : 1;
    }
}

// Windows は、引数を UTF-16 で受け取る（日本語のファイル名を、コンソールの文字コードに依らず正しく受け取る）
#if defined (_WIN32)
int wmain (int argc, wchar_t** argv)
{
    SetConsoleOutputCP (CP_UTF8);
    std::vector<std::filesystem::path> args;
    for (int i = 1; i < argc; ++i)
        args.emplace_back (argv[i]);
    return run (args, argc > 0 ? std::filesystem::path (argv[0]) : std::filesystem::path());
}
#else
int main (int argc, char** argv)
{
    std::vector<std::filesystem::path> args;
    for (int i = 1; i < argc; ++i)
        args.emplace_back (argv[i]);
    return run (args, argc > 0 ? std::filesystem::path (argv[0]) : std::filesystem::path());
}
#endif
