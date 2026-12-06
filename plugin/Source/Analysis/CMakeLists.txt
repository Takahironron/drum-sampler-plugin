# 解析（ステム → キットと MIDI）の C++ 版のうち、JUCE にも ONNX Runtime にも依らない部分（標準ライブラリだけ）。
# プラグインのビルド（plugin/CMakeLists.txt）から add_subdirectory で入る。このフォルダだけでもビルドできる（JUCE を取らないので速い）:
#   cmake -S plugin/Source/Analysis -B build-analysis -DCMAKE_BUILD_TYPE=Release
#   cmake --build build-analysis --config Release
#   → AnalyzeTest（Python の参照実装と突き合わせる確認用のプログラム。analysis/analyze_parity.py）
#
# 採譜の入口（Features.*、Transcriber.*）は、まだ plugin/CMakeLists.txt の TranscribeTest が直接ビルドしている。
cmake_minimum_required(VERSION 3.22)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
    project(DrumAnalysis LANGUAGES CXX)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
        set(CMAKE_BUILD_TYPE Release)
    endif()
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
)
target_include_directories(drum_analysis PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}")
target_compile_features(drum_analysis PUBLIC cxx_std_17)
target_link_libraries(drum_analysis PUBLIC Threads::Threads)
set_target_properties(drum_analysis PROPERTIES POSITION_INDEPENDENT_CODE ON)

add_executable(AnalyzeTest "${CMAKE_CURRENT_SOURCE_DIR}/../../Tools/AnalyzeTest.cpp")
target_link_libraries(AnalyzeTest PRIVATE drum_analysis)

foreach(target drum_analysis AnalyzeTest)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /utf-8)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endforeach()
