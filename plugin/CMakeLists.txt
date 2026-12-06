# Phase 1: ドラムのステムを解析してキットを作り（Source/Analysis/、Source/StemAnalysis）、MIDI で鳴らす（VST3 と Standalone）。
# Python が作った kit.json も読める。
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

# メモリ検査（AddressSanitizer と UndefinedBehaviorSanitizer）を付けてビルドする。確認用のプログラムを通して、解放した後のメモリを
# 読む、配列の外を読み書きする、といった誤りを、その場で止めて見つける（GCC と Clang。CI の Linux で PluginMixTest を通す）。
#   cmake -S plugin -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DDRUM_SANITIZE=ON
#   cmake --build build-asan --target PluginMixTest
option(DRUM_SANITIZE "メモリ検査（ASan と UBSan）を付けてビルドする（確認用）" OFF)
if(DRUM_SANITIZE)
    if(MSVC)
        message(FATAL_ERROR "DRUM_SANITIZE は GCC と Clang で使う")
    endif()
    add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
    add_link_options(-fsanitize=address,undefined)
endif()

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

# ソースの日本語の文字列（UTF-8）を、MSVC にそのまま読ませる（付けないと、Windows の文字コード（日本語なら CP932）として読まれる）
function(drum_use_utf8 target)
    if(MSVC)
        target_compile_options(${target} PRIVATE /utf-8)
    endif()
endfunction()

# ONNX Runtime（MIT。採譜の推論に使う）。NuGet の公式パッケージを取ってくる（cmake/OnnxRuntime.cmake）。リンクはせず、
# 共有ライブラリを実行ファイルやプラグインの本体の隣に写して、実行時に読み込む。
# 手元のものを使うなら -DONNXRUNTIME_ROOT=<include と lib のあるフォルダ>。
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/OnnxRuntime.cmake")

# 解析の C++ 版（JUCE に依らない）: drum_analysis（パート分け → 打点の合わせ直し → 切り出し → キット → 強さ、書き出し）、
# drum_transcriber（採譜）、確認用のプログラム AnalyzeTest。
# drum_analysis と AnalyzeTest は、このフォルダだけでもビルドできる（Source/Analysis/CMakeLists.txt の頭の説明）
add_subdirectory(Source/Analysis)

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

# プラグインのソース（確認用のプログラム PluginJobTest も同じものを使う）
set(DRUM_PLUGIN_SOURCES
    Source/PluginProcessor.cpp
    Source/PluginProcessor.h
    Source/PluginEditor.cpp
    Source/PluginEditor.h
    Source/AnalysisJob.cpp
    Source/AnalysisJob.h
    Source/BuiltInSounds.cpp
    Source/BuiltInSounds.h
    Source/KitModel.cpp
    Source/KitModel.h
    Source/MixFile.cpp
    Source/MixFile.h
    Source/MixParameters.cpp
    Source/MixParameters.h
    Source/Mixer.cpp
    Source/Mixer.h
    Source/MixerPanel.cpp
    Source/MixerPanel.h
    Source/SampleEngine.cpp
    Source/SampleEngine.h
    Source/StemAnalysis.cpp
    Source/StemAnalysis.h
    Source/Text.h
)
target_sources(DrumSamplerPlugin PRIVATE ${DRUM_PLUGIN_SOURCES})
drum_use_utf8(DrumSamplerPlugin)

target_compile_definitions(DrumSamplerPlugin PUBLIC
    JUCE_WEB_BROWSER=0
    JUCE_USE_CURL=0
    JUCE_VST3_CAN_REPLACE_VST2=0
)

target_link_libraries(DrumSamplerPlugin PRIVATE
    juce::juce_audio_utils
    drum_analysis
    drum_transcriber
  PUBLIC
    juce::juce_recommended_config_flags
    juce::juce_recommended_lto_flags
    juce::juce_recommended_warning_flags
)
# ONNX Runtime の共有ライブラリを、プラグインの本体の隣（VST3 は .vst3 のフォルダの中の、本体と同じフォルダ）に写す
drum_copy_onnxruntime(DrumSamplerPlugin_VST3)
drum_copy_onnxruntime(DrumSamplerPlugin_Standalone)

# DAW 無しでエンジンとミキサーを通す確認用のコンソールプログラム（kit.json → WAV）
juce_add_console_app(KitRenderTest PRODUCT_NAME "KitRenderTest")
target_sources(KitRenderTest PRIVATE
    Tools/KitRenderTest.cpp
    Source/KitModel.cpp
    Source/MixFile.cpp
    Source/Mixer.cpp
    Source/SampleEngine.cpp
    Source/BuiltInSounds.cpp
)
target_compile_definitions(KitRenderTest PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_MODAL_LOOPS_PERMITTED=0)
target_link_libraries(KitRenderTest PRIVATE juce::juce_audio_utils PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
drum_use_utf8(KitRenderTest)

# 採譜（ONNX Runtime）を通す確認用のコンソールプログラム（WAV → 対数メル → 推論 → 打点）。Python の参照実装と突き合わせる
# （analysis/transcribe_parity.py）。
#   cmake --build build --target TranscribeTest
juce_add_console_app(TranscribeTest PRODUCT_NAME "TranscribeTest")
target_sources(TranscribeTest PRIVATE Tools/TranscribeTest.cpp Source/StemAnalysis.cpp)
target_compile_definitions(TranscribeTest PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_MODAL_LOOPS_PERMITTED=0)
target_link_libraries(TranscribeTest PRIVATE juce::juce_audio_utils drum_analysis drum_transcriber PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
drum_use_utf8(TranscribeTest)
drum_copy_onnxruntime(TranscribeTest)

# 解析の全体（ステム 1 本 → キットと MIDI のフォルダ）を通すコンソールプログラム。プラグインの「ステムを解析」と同じ処理
# （Source/StemAnalysis）。Python の参照実装と突き合わせる（analysis/pipeline_parity.py）。所要時間を測るのにも使う。
#   cmake --build build --target AnalyzeStem
juce_add_console_app(AnalyzeStem PRODUCT_NAME "AnalyzeStem")
target_sources(AnalyzeStem PRIVATE Tools/AnalyzeStem.cpp Source/StemAnalysis.cpp)
target_compile_definitions(AnalyzeStem PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_MODAL_LOOPS_PERMITTED=0)
target_link_libraries(AnalyzeStem PRIVATE juce::juce_audio_utils drum_analysis drum_transcriber PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
drum_use_utf8(AnalyzeStem)
drum_copy_onnxruntime(AnalyzeStem)

# プラグインのプロセッサーを画面なしで動かして、裏の解析（AnalysisJob）を通す確認用のコンソールプログラム:
# 解析 → キットの差し替え、途中で中止、解析の途中でプラグインを閉じる、失敗の知らせ。
#   cmake --build build --target PluginJobTest
juce_add_console_app(PluginJobTest PRODUCT_NAME "PluginJobTest")
target_sources(PluginJobTest PRIVATE Tools/PluginJobTest.cpp ${DRUM_PLUGIN_SOURCES})
target_compile_definitions(PluginJobTest PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_MODAL_LOOPS_PERMITTED=1 JucePlugin_Name="DrumSamplerPlugin")
target_link_libraries(PluginJobTest PRIVATE juce::juce_audio_utils drum_analysis drum_transcriber PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
drum_use_utf8(PluginJobTest)
drum_copy_onnxruntime(PluginJobTest)

# プラグインのプロセッサーを画面なしで動かして、ミキサーと出力まわりを通す確認用のコンソールプログラム:
# 個別出力、音量・定位・ミュート・ソロ、EQ・コンプ、鳴っている途中の変更、状態の保存、mix.json、processBlock の中のメモリ確保。
#   cmake --build build --target PluginMixTest
juce_add_console_app(PluginMixTest PRODUCT_NAME "PluginMixTest")
target_sources(PluginMixTest PRIVATE Tools/PluginMixTest.cpp ${DRUM_PLUGIN_SOURCES})
target_compile_definitions(PluginMixTest PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_MODAL_LOOPS_PERMITTED=1 JucePlugin_Name="DrumSamplerPlugin")
target_link_libraries(PluginMixTest PRIVATE juce::juce_audio_utils drum_analysis drum_transcriber PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
drum_use_utf8(PluginMixTest)
drum_copy_onnxruntime(PluginMixTest)
