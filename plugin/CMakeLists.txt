# Phase 1 の最小版: Python が作った kit.json を読んで MIDI で鳴らす（VST3 と Standalone）。Phase 0 では空のプラグインだった。
#
# 使い方（Windows、Visual Studio 2022）:
#   cmake -S plugin -B build -G "Visual Studio 17 2022" -A x64
#   cmake --build build --config Release
#   → build/DrumSamplerPlugin_artefacts/Release/VST3/DrumSamplerPlugin.vst3
#
# JUCE は FetchContent で取る。手元の JUCE を使うなら -DJUCE_SOURCE_DIR=<JUCE のフォルダ>。

cmake_minimum_required(VERSION 3.22)

project(DrumSamplerPlugin VERSION 0.0.1 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set_property(GLOBAL PROPERTY USE_FOLDERS ON)

set(JUCE_GIT_TAG "8.0.15" CACHE STRING "取ってくる JUCE のタグ")
set(JUCE_SOURCE_DIR "" CACHE PATH "手元の JUCE を使うときのフォルダ（空なら FetchContent）")

if(JUCE_SOURCE_DIR)
    add_subdirectory("${JUCE_SOURCE_DIR}" JUCE)
else()
    include(FetchContent)
    FetchContent_Declare(
        JUCE
        GIT_REPOSITORY https://github.com/juce-framework/JUCE.git
        GIT_TAG        ${JUCE_GIT_TAG}
        GIT_SHALLOW    TRUE
        GIT_PROGRESS   TRUE
    )
    FetchContent_MakeAvailable(JUCE)
endif()

juce_add_plugin(DrumSamplerPlugin
    PRODUCT_NAME                "DrumSamplerPlugin"
    COMPANY_NAME                "Takahironron"
    BUNDLE_ID                   "com.takahironron.drumsamplerplugin"
    PLUGIN_MANUFACTURER_CODE    Tkhr
    PLUGIN_CODE                 Dsp0
    FORMATS                     VST3 Standalone
    IS_SYNTH                    TRUE
    NEEDS_MIDI_INPUT            TRUE
    NEEDS_MIDI_OUTPUT           FALSE
    IS_MIDI_EFFECT              FALSE
    EDITOR_WANTS_KEYBOARD_FOCUS FALSE
    COPY_PLUGIN_AFTER_BUILD     FALSE
    VST3_CATEGORIES             Instrument Drum Sampler
)

target_sources(DrumSamplerPlugin PRIVATE
    Source/PluginProcessor.cpp
    Source/PluginProcessor.h
    Source/PluginEditor.cpp
    Source/PluginEditor.h
    Source/BuiltInSounds.cpp
    Source/BuiltInSounds.h
    Source/KitModel.cpp
    Source/KitModel.h
    Source/SampleEngine.cpp
    Source/SampleEngine.h
)

target_compile_definitions(DrumSamplerPlugin PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
)

target_link_libraries(DrumSamplerPlugin PRIVATE
    juce::juce_audio_utils
  PUBLIC
    juce::juce_recommended_config_flags
    juce::juce_recommended_lto_flags
    juce::juce_recommended_warning_flags
)

# 解析の C++ 版のうち、JUCE にも ONNX Runtime にも依らない部分（パート分け → 打点の合わせ直し → 切り出し → キット → 強さ）と、
# その確認用のプログラム AnalyzeTest。
# このフォルダだけでもビルドできる（Source/Analysis/CMakeLists.txt の頭の説明）
add_subdirectory(Source/Analysis)

# DAW 無しでエンジンを通す確認用のコンソールプログラム（kit.json → WAV）
juce_add_console_app(KitRenderTest PRODUCT_NAME "KitRenderTest")
target_sources(KitRenderTest PRIVATE
    Tools/KitRenderTest.cpp
    Source/KitModel.cpp
    Source/SampleEngine.cpp
    Source/BuiltInSounds.cpp
)
target_compile_definitions(KitRenderTest PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_MODAL_LOOPS_PERMITTED=0)
target_link_libraries(KitRenderTest PRIVATE juce::juce_audio_utils PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)

# 採譜（ONNX Runtime）を通す確認用のコンソールプログラム（WAV → 対数メル → 推論 → 打点）。Python の参照実装と突き合わせる
# （analysis/transcribe_parity.py）。ONNX Runtime（MIT）は NuGet の公式パッケージを取ってくる（cmake/OnnxRuntime.cmake）。
# 手元のものを使うなら -DONNXRUNTIME_ROOT=<include と lib のあるフォルダ>。
#   cmake -S plugin -B build -DDRUM_WITH_ONNXRUNTIME=ON ...
#   cmake --build build --target TranscribeTest
option(DRUM_WITH_ONNXRUNTIME "採譜（ONNX Runtime）を使うプログラムをビルドする" OFF)

if(DRUM_WITH_ONNXRUNTIME)
    include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/OnnxRuntime.cmake")

    juce_add_console_app(TranscribeTest PRODUCT_NAME "TranscribeTest")
    target_sources(TranscribeTest PRIVATE
        Tools/TranscribeTest.cpp
        Source/Analysis/Features.cpp
        Source/Analysis/Features.h
        Source/Analysis/Transcriber.cpp
        Source/Analysis/Transcriber.h
    )
    target_compile_definitions(TranscribeTest PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_MODAL_LOOPS_PERMITTED=0)
    target_link_libraries(TranscribeTest PRIVATE juce::juce_audio_utils onnxruntime PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
    if(WIN32) # 実行ファイルの隣に DLL を置く
        add_custom_command(TARGET TranscribeTest POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different "${ONNXRUNTIME_LIBRARY_DIR}/onnxruntime.dll" "$<TARGET_FILE_DIR:TranscribeTest>"
            VERBATIM)
    endif()
endif()
