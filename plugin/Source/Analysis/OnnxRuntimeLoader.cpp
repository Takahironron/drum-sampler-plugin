#include "OnnxRuntimeLoader.h"

// ORT_API_MANUAL_INIT はビルドの設定で定義する（ONNX Runtime のヘッダーを読む全部の .cpp で同じでなければならない）
#include <onnxruntime_cxx_api.h>

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <system_error>
#include <vector>

#if defined (_WIN32)
 #ifndef NOMINMAX
  #define NOMINMAX
 #endif
 #ifndef WIN32_LEAN_AND_MEAN
  #define WIN32_LEAN_AND_MEAN
 #endif
 #include <windows.h>
#else
 #include <dlfcn.h>
 #if defined (__APPLE__)
  #include <mach-o/dyld.h>
 #endif
#endif

#ifndef ORT_API_MANUAL_INIT
 #error "ORT_API_MANUAL_INIT を定義してビルドする（ONNX Runtime をリンクせず、実行時に読み込むため）"
#endif

namespace drum::analysis
{
    namespace
    {
        struct State
        {
            std::mutex mutex;
            std::atomic<bool> loaded { false };
            std::string version;
            std::filesystem::path location;
        };

        State& state()
        {
            static State s;
            return s;
        }

        /** ONNX Runtime の公式の配布物は、利用状況を Microsoft に送る機能（テレメトリ）が既定で有効（配布物の Privacy.md。1.31.0 で確認）。
            Linux と macOS の配布物（1DS で HTTPS 送信）は、初期化の前に環境変数 ORT_DISABLE_TELEMETRY=1 があると、そのプロセスでは
            送信の仕組みも端末の識別子も作られない。利用者の同意なしに外へ送らないよう、読み込む前に必ず置く。
            Windows の配布物（NuGet 1.31.0）は ETW に書く方式で、この環境変数を見ない（Transcriber が API でも切る）。それでも置いておく
            （版が上がって方式が変わったときのため）。詳しくは docs/phase0/ライセンス一覧.md の 6。 */
        void disableTelemetryBeforeLoad()
        {
           #if defined (_WIN32)
            _putenv_s ("ORT_DISABLE_TELEMETRY", "1");                  // C ランタイムの持つ写しと、OS の環境変数
            SetEnvironmentVariableW (L"ORT_DISABLE_TELEMETRY", L"1"); // C ランタイムを静的にリンクしたときも、OS の側に確実に置く
           #else
            // setenv は、他のスレッドの getenv と同時に呼ぶと危ない。既に置いてあれば触らない
            const char* current = std::getenv ("ORT_DISABLE_TELEMETRY");
            if (current == nullptr || std::strcmp (current, "1") != 0)
                setenv ("ORT_DISABLE_TELEMETRY", "1", 1);
           #endif
        }

        using GetApiBase = const OrtApiBase* (ORT_API_CALL*) (void);

       #if defined (_WIN32)
        using Library = HMODULE;

        Library openLibrary (const std::filesystem::path& file, std::string& reason)
        {
            // LOAD_WITH_ALTERED_SEARCH_PATH: このライブラリが頼る DLL を、DAW のフォルダではなく、このライブラリのフォルダから探す
            const Library library = LoadLibraryExW (file.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (library == nullptr)
            {
                const DWORD code = GetLastError();
                reason = "Windows のエラー " + std::to_string (code);
                // 126（ERROR_MOD_NOT_FOUND）: ファイルはあるのに（呼ぶ側が、先に確かめている）、このライブラリが頼る DLL が見つからない。
                // ONNX Runtime の配布物は、Visual C++ の実行時 DLL（MSVCP140.dll、MSVCP140_1.dll、VCRUNTIME140.dll、
                // VCRUNTIME140_1.dll）に頼る。プラグインの本体は、実行時ライブラリを中に入れてある（plugin/CMakeLists.txt）ので、
                // その DLL の無い PC でも立ち上がり、ここで初めて、無いことが分かる
                if (code == ERROR_MOD_NOT_FOUND)
                    reason += "。このライブラリが頼る DLL が見つからない。Microsoft Visual C++ 再頒布可能パッケージ（x64）の最新版を入れると、直る見込み";
            }
            return library;
        }

        GetApiBase findEntry (Library library)
        {
            return reinterpret_cast<GetApiBase> (reinterpret_cast<void*> (GetProcAddress (library, "OrtGetApiBase")));
        }

        void closeLibrary (Library library) { FreeLibrary (library); }
       #else
        using Library = void*;

        Library openLibrary (const std::filesystem::path& file, std::string& reason)
        {
            const Library library = dlopen (file.c_str(), RTLD_NOW | RTLD_LOCAL);
            if (library == nullptr)
            {
                const char* message = dlerror();
                reason = message != nullptr ? message : "dlopen が失敗";
            }
            return library;
        }

        GetApiBase findEntry (Library library)
        {
            return reinterpret_cast<GetApiBase> (dlsym (library, "OrtGetApiBase"));
        }

        void closeLibrary (Library library) { dlclose (library); }
       #endif
    }

    const char* onnxRuntimeFileName() noexcept
    {
       #if defined (_WIN32)
        return "onnxruntime.dll";
       #elif defined (__APPLE__)
        return "libonnxruntime.dylib";
       #else
        return "libonnxruntime.so";
       #endif
    }

    std::string pathToUtf8 (const std::filesystem::path& path)
    {
        const auto text = path.u8string(); // C++17 では std::string、C++20 では std::u8string
        return std::string (text.begin(), text.end());
    }

    std::filesystem::path thisBinaryDirectory()
    {
       #if defined (_WIN32)
        HMODULE module = nullptr;
        if (! GetModuleHandleExW (GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                  reinterpret_cast<LPCWSTR> (&onnxRuntimeFileName), &module))
            return {};
        std::vector<wchar_t> buffer (512);
        for (;;)
        {
            const DWORD length = GetModuleFileNameW (module, buffer.data(), static_cast<DWORD> (buffer.size()));
            if (length == 0)
                return {};
            if (length < buffer.size())
                return std::filesystem::path (std::wstring (buffer.data(), length)).parent_path();
            if (buffer.size() > 65536)
                return {};
            buffer.resize (buffer.size() * 2); // 入りきらなかった
        }
       #else
        std::error_code ec;
        Dl_info info {};
        if (dladdr (reinterpret_cast<const void*> (&onnxRuntimeFileName), &info) != 0 && info.dli_fname != nullptr
            && std::strchr (info.dli_fname, '/') != nullptr)
        {
            const auto file = std::filesystem::absolute (std::filesystem::path (info.dli_fname), ec);
            if (! ec)
                return file.parent_path();
        }
        // 実行ファイルそのもので、起動のときの名前にフォルダが付いていなかった（PATH から探された）とき
       #if defined (__APPLE__)
        std::vector<char> buffer (1024);
        auto size = static_cast<uint32_t> (buffer.size());
        if (_NSGetExecutablePath (buffer.data(), &size) != 0)
        {
            buffer.resize (size);
            if (_NSGetExecutablePath (buffer.data(), &size) != 0)
                return {};
        }
        const auto file = std::filesystem::canonical (std::filesystem::path (buffer.data()), ec);
       #else
        const auto file = std::filesystem::read_symlink ("/proc/self/exe", ec);
       #endif
        return ec ? std::filesystem::path() : file.parent_path();
       #endif
    }

    bool loadOnnxRuntime (const std::filesystem::path& library, std::string& error)
    {
        auto& s = state();
        const std::lock_guard<std::mutex> lock (s.mutex);
        if (s.loaded.load())
            return true;

        std::error_code ec;
        // 絶対パスにする（相対パスや名前だけだと、どのファイルを読むかが OS の探し方に任される）
        const auto file = std::filesystem::absolute (library.empty() ? thisBinaryDirectory() / onnxRuntimeFileName() : library, ec);
        if (ec || ! std::filesystem::is_regular_file (file, ec))
        {
            error = "ONNX Runtime のライブラリが無い: " + pathToUtf8 (file);
            return false;
        }

        disableTelemetryBeforeLoad();
        std::string reason;
        const Library handle = openLibrary (file, reason);
        if (handle == nullptr)
        {
            error = "ONNX Runtime のライブラリを読み込めない（" + reason + "）: " + pathToUtf8 (file);
            return false;
        }
        const GetApiBase getApiBase = findEntry (handle);
        const OrtApiBase* base = getApiBase != nullptr ? getApiBase() : nullptr;
        if (base == nullptr)
        {
            closeLibrary (handle);
            error = "ONNX Runtime のライブラリではない（OrtGetApiBase が無い）: " + pathToUtf8 (file);
            return false;
        }
        const char* version = base->GetVersionString();
        const OrtApi* api = base->GetApi (ORT_API_VERSION); // ライブラリの方が古いと nullptr
        if (api == nullptr)
        {
            const std::string found = version != nullptr ? version : "不明";
            closeLibrary (handle);
            error = "ONNX Runtime の版が古い（ライブラリは " + found + "、要るのは API の版 " + std::to_string (ORT_API_VERSION) + " 以上）: " + pathToUtf8 (file);
            return false;
        }
        Ort::InitApi (api);
        s.version = version != nullptr ? version : "";
        s.location = file;
        s.loaded.store (true);
        return true; // handle は持ち続ける（外さない）
    }

    bool isOnnxRuntimeLoaded() noexcept { return state().loaded.load(); }

    std::string onnxRuntimeVersion()
    {
        auto& s = state();
        const std::lock_guard<std::mutex> lock (s.mutex);
        return s.version;
    }

    std::filesystem::path onnxRuntimeLocation()
    {
        auto& s = state();
        const std::lock_guard<std::mutex> lock (s.mutex);
        return s.location;
    }
}
