#include "OnnxRuntimeLoader.h"

// ORT_API_MANUAL_INIT はビルドの設定で定義する（ONNX Runtime のヘッダーを読む全部の .cpp で同じでなければならない）
#include <onnxruntime_cxx_api.h>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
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
            std::string vcRuntimeNote;    // Windows: 調べた MSVCP140.dll の場所と版（確認用）
            std::string vcRuntimeRefusal; // Windows: ONNX Runtime を読み込んだ後で、古い MSVCP140.dll が分かったときの、断りの文
            bool skipCheckBeforeLoad = false; // テスト用（skipVcRuntimeCheckBeforeLoadForTests）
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
                // 127（ERROR_PROC_NOT_FOUND）: 頼る DLL はあるが、要る関数が、その中に無い ＝ その DLL が古い
                if (code == ERROR_PROC_NOT_FOUND)
                    reason += "。このライブラリが頼る DLL が古い見込み。Microsoft Visual C++ 再頒布可能パッケージ（x64）の最新版を入れて、"
                              "アプリケーションを立ち上げ直すと、直る見込み";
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

        /** 読み込んであるモジュール（DLL か実行ファイル）の、ファイルの場所。分からなければ空。 */
        std::filesystem::path modulePath (HMODULE module)
        {
            std::vector<wchar_t> buffer (512);
            for (;;)
            {
                const DWORD length = GetModuleFileNameW (module, buffer.data(), static_cast<DWORD> (buffer.size()));
                if (length == 0)
                    return {};
                if (length < buffer.size())
                    return std::filesystem::path (std::wstring (buffer.data(), length));
                if (buffer.size() > 65536)
                    return {};
                buffer.resize (buffer.size() * 2); // 入りきらなかった
            }
        }

        // ---- Visual C++ の実行時 DLL（MSVCP140.dll）の版の確かめ ----
        // ONNX Runtime の配布物（onnxruntime.dll）は、C++ の実行時ライブラリを、自分では持たない: プロセスが先に読み込んでいる
        // MSVCP140.dll（DAW が、自分のフォルダに持っている版のこともある）か、無ければ、PC に入っているもの（「Visual C++ 再頒布可能
        // パッケージ」）を使う。配布物（1.31.0）は、Visual Studio 2022 17.10 以降のコンパイラ（14.44）で作られていて、鍵（std::mutex）と
        // 条件変数を、DLL の初期化の関数を呼ばずに作る（取り込みの表に、_Mtx_lock はあり、_Mtx_init_in_situ は無い）。14.36 までの
        // MSVCP140.dll は、鍵を掛ける所で、鍵の中のポインター（初期化の関数が置くもの）の先を読むので、0 番地を読んで落ちる
        // （プラグインは DAW のプロセスの中で動くので、DAW ごと落ちる）。14.38（Visual Studio 2022 17.8）からは、読まない。
        // 8 つの版の DLL の中身と、CI（その版の DLL を先に読み込ませて、採譜を動かす: 14.29・14.34・14.36 は、読み込みの後、
        // 採譜を始めた所で落ち、14.38・14.40・14.42・14.44 は動く）で確かめた。
        // 記録: docs/phase0/結果/2026-12-26_Windowsの実行時ライブラリ.md。CI: transcribe-parity.yml の Windows のジョブ。
        // **ONNX Runtime の版を上げるときは、境目を確かめ直す**（analysis/fetch_vc_runtime.py --versions all）。

        using RuntimeVersion = std::array<unsigned, 3>; // ファイルの版の、上の 3 つ（例: 14, 38, 33130）

        /** ONNX Runtime の配布物が、落ちずに動く、いちばん古い MSVCP140.dll。 */
        constexpr RuntimeVersion oldestUsableVcRuntime { 14, 38, 0 };

        /** バイト列（DLL の版の資源か、DLL のファイルの全体）の中の VS_FIXEDFILEINFO から、ファイルの版を読む。
            形は、4 バイトの境目に、印 0xFEEF04BD、構造の版 0x00010000、ファイルの版の上位、下位、… と並ぶ。無ければ false。 */
        bool scanFixedFileInfo (const unsigned char* bytes, std::size_t size, RuntimeVersion& version)
        {
            for (std::size_t at = 0; bytes != nullptr && at + 16 <= size; at += 4)
            {
                std::uint32_t words[4];
                std::memcpy (words, bytes + at, sizeof (words));
                if (words[0] == 0xFEEF04BDu && words[1] == 0x00010000u)
                {
                    version = { static_cast<unsigned> (words[2] >> 16), static_cast<unsigned> (words[2] & 0xFFFFu),
                                static_cast<unsigned> (words[3] >> 16) };
                    return true;
                }
            }
            return false;
        }

        /** 読み込んである DLL の版を、メモリの上の、版の資源から読む（ディスクのファイルは、読み込んだ後に、新しい版に
            入れ替わっていることがある ＝ 再頒布可能パッケージを入れて、アプリケーションを立ち上げ直していないとき）。 */
        bool loadedModuleVersion (HMODULE module, RuntimeVersion& version)
        {
            // 資源の名前 1 ＝ VS_VERSION_INFO、種類 16 ＝ RT_VERSION
            const HRSRC resource = FindResourceW (module, reinterpret_cast<LPCWSTR> (static_cast<ULONG_PTR> (1)),
                                                  reinterpret_cast<LPCWSTR> (static_cast<ULONG_PTR> (16)));
            if (resource == nullptr)
                return false;
            const DWORD size = SizeofResource (module, resource);
            const HGLOBAL handle = LoadResource (module, resource);
            const auto* bytes = handle != nullptr ? static_cast<const unsigned char*> (LockResource (handle)) : nullptr;
            return scanFixedFileInfo (bytes, size, version);
        }

        /** まだ読み込んでいない DLL の版を、ファイルの中身から読む（コードとしても、資源としても、読み込まない）。 */
        bool fileVersionOnDisk (const std::filesystem::path& file, RuntimeVersion& version)
        {
            try
            {
                std::error_code ec;
                const auto size = std::filesystem::file_size (file, ec);
                if (ec || size == 0 || size > 16u * 1024u * 1024u) // MSVCP140.dll は 0.6 MB ほど
                    return false;
                std::vector<unsigned char> bytes (static_cast<std::size_t> (size));
                std::ifstream in (file, std::ios::binary);
                in.read (reinterpret_cast<char*> (bytes.data()), static_cast<std::streamsize> (bytes.size()));
                return in.gcount() == static_cast<std::streamsize> (bytes.size()) && scanFixedFileInfo (bytes.data(), bytes.size(), version);
            }
            catch (const std::exception&)
            {
                return false; // メモリが足りない、など: 版は分からない
            }
        }

        std::filesystem::path systemDirectory()
        {
            wchar_t buffer[MAX_PATH + 1] = {};
            const UINT length = GetSystemDirectoryW (buffer, MAX_PATH + 1);
            if (length == 0 || length > MAX_PATH)
                return {};
            return std::filesystem::path (std::wstring (buffer, length));
        }

        struct VcRuntime
        {
            bool found = false;
            std::filesystem::path file;
            bool versionKnown = false;
            RuntimeVersion version {};

            bool tooOld() const { return versionKnown && version < oldestUsableVcRuntime; }
        };

        /** いま、このプロセスが読み込んでいる MSVCP140.dll（ONNX Runtime は、読み込まれるとき、これを使う。どのフォルダのものでも）。 */
        VcRuntime loadedVcRuntime()
        {
            VcRuntime runtime;
            HMODULE module = nullptr;
            // フラグ 0: 参照を 1 つ足す（調べている間に、ほかのスレッドが外さないように）。FreeLibrary で返す
            if (GetModuleHandleExW (0, L"msvcp140.dll", &module) != 0 && module != nullptr)
            {
                runtime.found = true;
                runtime.file = modulePath (module);
                runtime.versionKnown = loadedModuleVersion (module, runtime.version);
                FreeLibrary (module);
            }
            return runtime;
        }

        /** まだ読み込まれていないとき、ONNX Runtime を読み込むと、Windows が選ぶ MSVCP140.dll（探す順の、頭の 2 か所:
            ONNX Runtime のフォルダ → System32。その先 ＝ Windows のフォルダ、いまのフォルダ、PATH は、読み込んだ後の確かめが拾う）。 */
        VcRuntime vcRuntimeOnDisk (const std::filesystem::path& onnxRuntimeFile)
        {
            VcRuntime runtime;
            std::error_code ec;
            for (const auto& folder : { onnxRuntimeFile.parent_path(), systemDirectory() })
            {
                if (folder.empty() || ! std::filesystem::is_regular_file (folder / L"msvcp140.dll", ec))
                    continue;
                runtime.found = true;
                runtime.file = folder / L"msvcp140.dll";
                runtime.versionKnown = fileVersionOnDisk (runtime.file, runtime.version);
                break;
            }
            return runtime;
        }

        std::string versionText (const RuntimeVersion& v)
        {
            return std::to_string (v[0]) + "." + std::to_string (v[1]) + "." + std::to_string (v[2]);
        }

        std::string describe (const VcRuntime& runtime)
        {
            return pathToUtf8 (runtime.file) + "（版 " + (runtime.versionKnown ? versionText (runtime.version) : std::string ("不明")) + "）";
        }

        bool sameFolder (const std::filesystem::path& a, const std::filesystem::path& b)
        {
            std::error_code ec;
            return ! a.empty() && ! b.empty() && std::filesystem::equivalent (a, b, ec) && ! ec;
        }

        /** 古い版のときの、断りの文。`loadedByHost`: ONNX Runtime を読み込む前から、このプロセスが読み込んでいた。 */
        std::string refusal (const VcRuntime& runtime, bool loadedByHost, const std::filesystem::path& onnxRuntimeFile)
        {
            const auto folder = runtime.file.parent_path();
            std::string text = "Visual C++ の実行時 DLL が古くて、ONNX Runtime を使えない（このまま使うと、アプリケーションごと落ちる）: MSVCP140.dll の版 "
                             + versionText (runtime.version) + "。" + std::to_string (oldestUsableVcRuntime[0]) + "."
                             + std::to_string (oldestUsableVcRuntime[1]) + " 以上が要る。";
            if (sameFolder (folder, systemDirectory()))
                text += "Microsoft Visual C++ 再頒布可能パッケージ（x64）の最新版を入れて、アプリケーションを立ち上げ直すと、直る見込み。";
            else if (loadedByHost)
                text += "この DLL は、このアプリケーション（DAW か、ほかのプラグイン）が、先に読み込んだもの。その持ち主を新しい版にするか、"
                        "Standalone 版で解析して、できたキットのフォルダを読み込む。";
            else if (sameFolder (folder, onnxRuntimeFile.parent_path()))
                text += "この DLL は、ONNX Runtime と同じフォルダに置かれている（プラグインが置いたものではない）。どけて、"
                        "Microsoft Visual C++ 再頒布可能パッケージ（x64）の最新版を入れると、直る見込み。";
            else
                text += "Microsoft Visual C++ 再頒布可能パッケージ（x64）の最新版を入れて、アプリケーションを立ち上げ直すと、直る見込み。";
            return text + "古い DLL の場所: " + pathToUtf8 (runtime.file);
        }

        /** ONNX Runtime を読み込む前の確かめ。使うと落ちる版だと分かったら、false と、断りの文（ONNX Runtime のコードを、何も動かさない）。 */
        bool vcRuntimeUsableBeforeLoad (const std::filesystem::path& onnxRuntimeFile, State& s, std::string& error)
        {
            if (! s.vcRuntimeRefusal.empty())
            {
                error = s.vcRuntimeRefusal; // 前の回に、読み込んだ後で分かった。アプリケーションを立ち上げ直すまで、変わらない
                return false;
            }
            if (s.skipCheckBeforeLoad)
                return true; // テスト用: 読み込んだ後の確かめだけにする
            auto runtime = loadedVcRuntime();
            const bool loadedByHost = runtime.found;
            if (! loadedByHost)
                runtime = vcRuntimeOnDisk (onnxRuntimeFile);
            s.vcRuntimeNote = runtime.found ? describe (runtime) + (loadedByHost ? "。このプロセスが、先に読み込んでいた" : "") : std::string();
            if (! runtime.tooOld())
                return true; // 見つからない（読み込みが、エラー 126 で断るか、その先の場所で見つかる）・版を読めない・足りている
            error = refusal (runtime, loadedByHost, onnxRuntimeFile);
            return false;
        }

        /** ONNX Runtime を読み込んだ後、その関数を呼ぶ前の確かめ（ONNX Runtime が、実際につながった MSVCP140.dll を見る。前の確かめが
            見ていない場所 ＝ PATH などから、古い版が読み込まれたときを拾う）。古ければ、false と、断りの文。
            ONNX Runtime は、外さずに置く（使わない。古い版では、読み込みまでは落ちないことを、CI で確かめてある。外すときの片付けは、
            確かめていない ＝ どうせ、プロセスの終わりに動くので、そこまで延ばす）。 */
        bool vcRuntimeUsableAfterLoad (const std::filesystem::path& onnxRuntimeFile, State& s, std::string& error)
        {
            const auto runtime = loadedVcRuntime();
            if (runtime.found && s.vcRuntimeNote.rfind (describe (runtime), 0) != 0) // 前の確かめと同じファイル・同じ版なら、その行のまま
                s.vcRuntimeNote = describe (runtime);
            if (! runtime.tooOld())
                return true;
            s.vcRuntimeRefusal = refusal (runtime, false, onnxRuntimeFile);
            error = s.vcRuntimeRefusal;
            return false;
        }
       #else
        // Windows 以外: ONNX Runtime の配布物は、C++ の実行時ライブラリを、OS のもの（libstdc++、libc++）から使う。確かめることは、無い
        bool vcRuntimeUsableBeforeLoad (const std::filesystem::path&, State&, std::string&) { return true; }
        bool vcRuntimeUsableAfterLoad (const std::filesystem::path&, State&, std::string&) { return true; }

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
        return modulePath (module).parent_path();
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

        // Windows: ONNX Runtime が使うことになる Visual C++ の実行時 DLL が、古くて落ちる版なら、読み込まずに断る
        if (! vcRuntimeUsableBeforeLoad (file, s, error))
            return false;

        disableTelemetryBeforeLoad();
        std::string reason;
        const Library handle = openLibrary (file, reason);
        if (handle == nullptr)
        {
            error = "ONNX Runtime のライブラリを読み込めない（" + reason + "）: " + pathToUtf8 (file);
            return false;
        }
        // Windows: 読み込んだ後、ONNX Runtime の関数を呼ぶ前に、実際につながった実行時 DLL を、もう一度確かめる
        if (! vcRuntimeUsableAfterLoad (file, s, error))
            return false;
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

    std::string onnxRuntimeVcRuntimeNote()
    {
        auto& s = state();
        const std::lock_guard<std::mutex> lock (s.mutex);
        return s.vcRuntimeNote;
    }

    void skipVcRuntimeCheckBeforeLoadForTests()
    {
        auto& s = state();
        const std::lock_guard<std::mutex> lock (s.mutex);
        s.skipCheckBeforeLoad = true;
    }
}
