# 解析（ステム → キットと MIDI）の C++ 版。JUCE に依らない。
#
#   drum_analysis     パート分け → 打点の合わせ直し → 切り出し → キット → 強さ、キットと MIDI の書き出し。標準ライブラリだけ
#   drum_transcriber  採譜（間引き、対数メル、ONNX Runtime での推論、打点を拾う）。ONNX Runtime のヘッダーが要るので、
#                     プラグインのビルド（plugin/CMakeLists.txt。cmake/OnnxRuntime.cmake を先に読む）から入ったときだけ作る
#
# このフォルダだけでもビルドできる（JUCE も ONNX Runtime も取らないので速い。drum_analysis と AnalyzeTest だけ）:
#   cmake -S plugin/Source/Analysis -B build-analysis -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-analysis --config Release
#   → AnalyzeTest（Python の参照実装と突き合わせる確認用のプログラム。analysis/analyze_parity.py）
cmake_minimum_required(VERSION 3.22)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(DrumAnalysis LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release)
    endif()
    # Windows（MSVC）: プラグインのビルド（plugin/CMakeLists.txt。理由は、そこの注釈）と同じに、C++ の実行時ライブラリを中に入れる
    # （数学関数も、同じものを使うことになる ＝ AnalyzeTest が、プラグインと同じ計算を確かめる）
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
endif()

find_package(Threads REQUIRED)

add_library(drum_analysis STATIC
    Types.cpp
    Types.h
    Fft.cpp
    Fft.h
    NumpyRandom.cpp
    NumpyRandom.h
    Parallel.h
    Nmfd.cpp
    Nmfd.h
    Extract.cpp
    Extract.h
    Analyzer.cpp
    Analyzer.h
    KitFile.cpp
    KitFile.h
    MidiFile.cpp
    MidiFile.h
    AnalysisFile.cpp
    AnalysisFile.h
    JsonText.h
)
target_include_directories(drum_analysis PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(drum_analysis PUBLIC cxx_std_17)
target_link_libraries(drum_analysis PUBLIC Threads::Threads)
set_target_properties(drum_analysis PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(AnalyzeTest "${CMAKE_CURRENT_SOURCE_DIR}/../../Tools/AnalyzeTest.cpp")
target_link_libraries(AnalyzeTest PRIVATE drum_analysis)

set(_drum_analysis_targets drum_analysis AnalyzeTest)
if(TARGET onnxruntime_headers)
    add_library(drum_transcriber STATIC
        Features.cpp
        Features.h
        OnnxRuntimeLoader.cpp
        OnnxRuntimeLoader.h
        Transcriber.cpp
        Transcriber.h
    )
    target_include_directories(drum_transcriber PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_features(drum_transcriber PUBLIC cxx_std_17)
    # ONNX Runtime はヘッダーだけ（リンクしない）。共有ライブラリは実行時に読み込む（Linux と macOS は dlopen）
    target_link_libraries(drum_transcriber PRIVATE onnxruntime_headers ${CMAKE_DL_LIBS})
    set_target_properties(drum_transcriber PROPERTIES POSITION_INDEPENDENT_CODE ON)
    list(APPEND _drum_analysis_targets drum_transcriber)
endif()

foreach(target ${_drum_analysis_targets})
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endforeach()
