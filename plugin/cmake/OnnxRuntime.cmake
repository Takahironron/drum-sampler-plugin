# ONNX Runtime（MIT）を用意する（plugin/CMakeLists.txt から include する）。
#
# リンクはしない。ヘッダーだけを使ってビルドし、共有ライブラリは実行ファイル（プラグインなら本体）の隣に写して、実行時に絶対パスで
# 読み込む（Source/Analysis/OnnxRuntimeLoader.*。理由はそのヘッダーの頭）。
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
# できるもの:
#   onnxruntime_headers            ヘッダーの場所だけを持つライブラリ（INTERFACE）
#   ONNXRUNTIME_SHARED_LIBRARY     共有ライブラリのファイル（onnxruntime.dll／libonnxruntime.so／libonnxruntime.dylib）
#   drum_copy_onnxruntime(<target>) 共有ライブラリを、<target> の実行ファイルの隣に写す（ビルドの後）
include_guard(GLOBAL)

set(ONNXRUNTIME_VERSION "1.31.0" CACHE STRING "取ってくる ONNX Runtime の版（Python 側の onnxruntime と同じにする）")
set(ONNXRUNTIME_ROOT "" CACHE PATH "手元の ONNX Runtime（include と lib のあるフォルダ）。空なら NuGet のパッケージを取ってくる")

# 版 → パッケージ（.nupkg）の SHA-512。版を上げたら足す（無い版は確かめずに取る）
set(_ort_sha512_1.31.0 "27b6ab4e7fbb9eb59d67e3c5d9297d68d5b5fc16b90c2b75cb0677af99772caab38f7c3ca02ec297fb9a806dd7a758afb98258400312b9ec3479fffbe1fed70b")

if(ONNXRUNTIME_ROOT)
    set(_ort_include "${ONNXRUNTIME_ROOT}/include")
    set(_ort_library_dir "${ONNXRUNTIME_ROOT}/lib")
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
    set(_ort_library_dir "${onnxruntime_prebuilt_SOURCE_DIR}/runtimes/${_ort_runtime}/native")
    # 使わない Android と iOS の分（110 MB）は消す（CI のキャッシュを小さくする）
    file(REMOVE_RECURSE "${onnxruntime_prebuilt_SOURCE_DIR}/runtimes/android" "${onnxruntime_prebuilt_SOURCE_DIR}/runtimes/ios")
endif()

# 実行時に探すファイル名（Source/Analysis/OnnxRuntimeLoader.cpp の onnxRuntimeFileName と同じにする）
if(WIN32)
    set(ONNXRUNTIME_FILE_NAME "onnxruntime.dll")
elseif(APPLE)
    set(ONNXRUNTIME_FILE_NAME "libonnxruntime.dylib")
else()
    set(ONNXRUNTIME_FILE_NAME "libonnxruntime.so")
endif()
set(ONNXRUNTIME_SHARED_LIBRARY "${_ort_library_dir}/${ONNXRUNTIME_FILE_NAME}")
if(NOT EXISTS "${_ort_include}/onnxruntime_cxx_api.h")
    message(FATAL_ERROR "ONNX Runtime のヘッダーが無い: ${_ort_include}")
endif()
if(NOT EXISTS "${ONNXRUNTIME_SHARED_LIBRARY}")
    message(FATAL_ERROR "ONNX Runtime の共有ライブラリが無い: ${ONNXRUNTIME_SHARED_LIBRARY}")
endif()
message(STATUS "ONNX Runtime: ${ONNXRUNTIME_SHARED_LIBRARY}")

add_library(onnxruntime_headers INTERFACE)
target_include_directories(onnxruntime_headers SYSTEM INTERFACE "${_ort_include}")
# ONNX Runtime をリンクせず、実行時に読み込む（ヘッダーを読む全部の .cpp で同じ定義にする）
target_compile_definitions(onnxruntime_headers INTERFACE ORT_API_MANUAL_INIT)

function(drum_copy_onnxruntime target)
    add_custom_command(TARGET ${target} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_SHARED_LIBRARY}" "$<TARGET_FILE_DIR:${target}>/${ONNXRUNTIME_FILE_NAME}"
        VERBATIM)
endfunction()
