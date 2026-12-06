# ONNX Runtime（MIT）を、取り込み済みのライブラリ `onnxruntime` として用意する（plugin/CMakeLists.txt から include する）。
#
#   ONNXRUNTIME_ROOT が空（既定）:
#       NuGet の公式パッケージ Microsoft.ML.OnnxRuntime（中身は zip。ヘッダーと、Windows／Linux／macOS のライブラリが 1 つに入っている。
#       160 MB）を取ってくる。既定の版は SHA-512 を確かめる（NuGet のカタログの値と同じ。2026-12-06 確認）。
#   -DONNXRUNTIME_ROOT=<フォルダ>:
#       手元のもの（`include` と `lib` のあるフォルダ。GitHub のリリースの配布物を展開したものや、`--no_telemetry` を付けて
#       自分でビルドしたもの）を使う。
#
# 2026-12-06 までは GitHub のリリースの配布物（onnxruntime-<OS>-<CPU>-<版>.tgz／.zip）を取っていたが、その URL が 404 を返すように
# なった（CI の実行機で 2 回。原因は確かめられていない）。NuGet のパッケージは、公開した版の中身が後から変わらない。
# どちらも公式のビルドで、利用状況の送信（テレメトリ）が既定で有効（同梱の Privacy.md）。切り方は docs/phase0/ライセンス一覧.md の 6。
#
# 置く変数: ONNXRUNTIME_LIBRARY_DIR（共有ライブラリのあるフォルダ。Windows で DLL を実行ファイルの隣に写すのに使う）
include_guard(GLOBAL)

set(ONNXRUNTIME_VERSION "1.31.0" CACHE STRING "取ってくる ONNX Runtime の版（Python 側の onnxruntime と同じにする）")
set(ONNXRUNTIME_ROOT "" CACHE PATH "手元の ONNX Runtime（include と lib のあるフォルダ）。空なら NuGet のパッケージを取ってくる")

# 版 → パッケージ（.nupkg）の SHA-512。版を上げたら足す（無い版は確かめずに取る）
set(_ort_sha512_1.31.0 "27b6ab4e7fbb9eb59d67e3c5d9297d68d5b5fc16b90c2b75cb0677af99772caab38f7c3ca02ec297fb9a806dd7a758afb98258400312b9ec3479fffbe1fed70b")

if(ONNXRUNTIME_ROOT)
    set(_ort_include "${ONNXRUNTIME_ROOT}/include")
    set(ONNXRUNTIME_LIBRARY_DIR "${ONNXRUNTIME_ROOT}/lib")
else()
    if(WIN32)
        if(CMAKE_SYSTEM_PROCESSOR MATCHES "ARM64|arm64|aarch64")
            set(_ort_runtime "win-arm64")
        else()
            set(_ort_runtime "win-x64")
        endif()
    elseif(APPLE)
        set(_ort_runtime "osx-arm64") # 1.31.0 のパッケージは arm64 だけ
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64")
        set(_ort_runtime "linux-arm64")
    else()
        set(_ort_runtime "linux-x64")
    endif()
    set(_ort_hash)
    if(DEFINED _ort_sha512_${ONNXRUNTIME_VERSION})
        set(_ort_hash URL_HASH "SHA512=${_ort_sha512_${ONNXRUNTIME_VERSION}}")
    else()
        message(WARNING "ONNX Runtime ${ONNXRUNTIME_VERSION} のハッシュを知らないので、確かめずに取ってくる（plugin/cmake/OnnxRuntime.cmake に足す）")
    endif()
    include(FetchContent)
    FetchContent_Declare(
        onnxruntime_prebuilt
        URL "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${ONNXRUNTIME_VERSION}/microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.nupkg"
        DOWNLOAD_NAME "microsoft.ml.onnxruntime.${ONNXRUNTIME_VERSION}.zip" # 拡張子が .nupkg だと、zip として展開されない
        ${_ort_hash}
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(onnxruntime_prebuilt)
    set(_ort_include "${onnxruntime_prebuilt_SOURCE_DIR}/build/native/include")
    set(ONNXRUNTIME_LIBRARY_DIR "${onnxruntime_prebuilt_SOURCE_DIR}/runtimes/${_ort_runtime}/native")
    # 使わない Android と iOS の分（110 MB）は消す（CI のキャッシュを小さくする）
    file(REMOVE_RECURSE "${onnxruntime_prebuilt_SOURCE_DIR}/runtimes/android" "${onnxruntime_prebuilt_SOURCE_DIR}/runtimes/ios")
    # パッケージには版の付かない名前のファイルしか無い。実行時に探される名前（ライブラリに書いてある名前）でも置く
    if(APPLE)
        set(_ort_runtime_name "libonnxruntime.1.dylib")
        set(_ort_file_name "libonnxruntime.dylib")
    elseif(UNIX)
        set(_ort_runtime_name "libonnxruntime.so.1")
        set(_ort_file_name "libonnxruntime.so")
    endif()
    if(UNIX AND NOT EXISTS "${ONNXRUNTIME_LIBRARY_DIR}/${_ort_runtime_name}")
        file(CREATE_LINK "${_ort_file_name}" "${ONNXRUNTIME_LIBRARY_DIR}/${_ort_runtime_name}" SYMBOLIC)
    endif()
endif()
message(STATUS "ONNX Runtime: ${ONNXRUNTIME_LIBRARY_DIR}")

add_library(onnxruntime SHARED IMPORTED GLOBAL)
set_target_properties(onnxruntime PROPERTIES INTERFACE_INCLUDE_DIRECTORIES "${_ort_include}")
if(WIN32)
    set_target_properties(onnxruntime PROPERTIES
        IMPORTED_IMPLIB   "${ONNXRUNTIME_LIBRARY_DIR}/onnxruntime.lib"
        IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY_DIR}/onnxruntime.dll")
elseif(APPLE)
    set_target_properties(onnxruntime PROPERTIES IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY_DIR}/libonnxruntime.dylib")
else()
    set_target_properties(onnxruntime PROPERTIES IMPORTED_LOCATION "${ONNXRUNTIME_LIBRARY_DIR}/libonnxruntime.so")
endif()
