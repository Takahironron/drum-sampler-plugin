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

# Windows（MSVC）: C++ の実行時ライブラリを、実行ファイルと VST3 の中に入れる（/MT。2026-12-26）。
# 入れない形（/MD。CMake の既定）だと、PC に入っている Visual C++ の実行時 DLL（MSVCP140.dll、VCRUNTIME140.dll、
# VCRUNTIME140_1.dll ＝ 「Visual C++ 再頒布可能パッケージ」）に頼る:
#   - 無い PC では、Standalone が起動せず、VST3 が DAW に読み込まれない
#   - プラグインは DAW のプロセスの中で動くので、DAW が先に読み込んだ版を使うことになる。Visual Studio 2022 17.10 からの
#     コンパイラで作ったものは、14.38 より前の MSVCP140.dll では、鍵（std::mutex）を最初に使う所で落ちる
#     （2026-12-26 の CI の成果物は、この形だった: MSVC 19.44。_Mtx_lock を取り込み、_Mtx_init_in_situ を取り込まない。
#     境目の版は、同じ形の onnxruntime.dll で確かめた: docs/phase0/結果/2026-12-26_Windowsの実行時ライブラリ.md）
# ここより後で作るターゲットの全部に効く（/MT と /MD を混ぜると、リンクできない）。CI の Windows のジョブが、
# 実行ファイルと VST3 が、この DLL を取り込んでいないことを確かめる。
# onnxruntime.dll は別（配布物のまま ＝ プロセスが先に読み込んだ実行時 DLL か、PC のものに頼る。無ければ、解析だけが、読み込みの
# 所で失敗する。古ければ（14.38 より前）、落ちるので、読み込む前に断る ＝ Source/Analysis/OnnxRuntimeLoader.cpp）
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

# 検査を付けてビルドする（確認用。GCC と Clang）。確認用のプログラムを通して、誤りをその場で止めて見つける。
#   -DDRUM_SANITIZE=ON      メモリ検査（AddressSanitizer と UndefinedBehaviorSanitizer）: 解放した後のメモリを読む、配列の外を
#                           読み書きする、解放し忘れる、など。CI の Linux で PluginMixTest と PluginJobTest を通す
#   -DDRUM_SANITIZE=thread  スレッドの検査（ThreadSanitizer）: 2 つのスレッドが、同期なしで同じ場所を読み書きする。
#                           走らせるときは TSAN_OPTIONS=suppressions=plugin/Tools/tsan_suppressions.txt（ONNX Runtime の内側の警告を除く）
#   cmake -S plugin -B build-asan -G Ninja -DCMAKE_BUILD_TYPE=Debug -DDRUM_SANITIZE=ON
#   cmake --build build-asan --target PluginMixTest PluginJobTest
set(DRUM_SANITIZE "OFF" CACHE STRING "検査を付けてビルドする（確認用）: OFF、ON（ASan と UBSan）、thread（TSan）")
set_property(CACHE DRUM_SANITIZE PROPERTY STRINGS OFF ON thread)
if(DRUM_SANITIZE)
    if(MSVC)
        message(FATAL_ERROR "DRUM_SANITIZE は GCC と Clang で使う")
    endif()
    string(TOUPPER "${DRUM_SANITIZE}" DRUM_SANITIZE_KIND)
    if(DRUM_SANITIZE_KIND STREQUAL "THREAD")
        # -O1 が効くのは、解析のライブラリ（drum_analysis、drum_transcriber。スレッドの検査を付けると遅いので、少し最適化する）。
        # JUCE を使う側（プラグインの本体、確認用のプログラム）は、JUCE の Debug の設定（-O0）が後ろに付くので、最適化なしのまま
        add_compile_options(-fsanitize=thread -O1 -fno-omit-frame-pointer)
        add_link_options(-fsanitize=thread)
    elseif(DRUM_SANITIZE_KIND MATCHES "^(ON|TRUE|YES|Y|1)$")
        add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    else()
        # 知らない値を、黙ってメモリ検査として扱わない（「スレッドの検査を通した」つもりで、別の検査を通していた、にならないように）
        message(FATAL_ERROR "DRUM_SANITIZE は OFF、ON、thread のどれか（渡された値: ${DRUM_SANITIZE}）")
    endif()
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
    Source/AnalysisPage.cpp
    Source/AnalysisPage.h
    Source/AudioFileChecks.h
    Source/BuiltInSounds.cpp
    Source/BuiltInSounds.h
    Source/Handoff.h
    Source/HitLaneView.cpp
    Source/HitLaneView.h
    Source/JsonFile.h
    Source/KitModel.cpp
    Source/KitModel.h
    Source/KitPage.cpp
    Source/KitPage.h
    Source/MixFile.cpp
    Source/MixFile.h
    Source/MixParameters.cpp
    Source/MixParameters.h
    Source/Mixer.cpp
    Source/Mixer.h
    Source/MixerPanel.cpp
    Source/MixerPanel.h
    Source/Preview.cpp
    Source/Preview.h
    Source/SampleEngine.cpp
    Source/SampleEngine.h
    Source/StateXml.h
    Source/StemAnalysis.cpp
    Source/StemAnalysis.h
    Source/StemAudio.cpp
    Source/StemAudio.h
    Source/Text.h
    Source/Transcription.cpp
    Source/Transcription.h
    Source/UiCommon.h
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

# プラグインが DAW の中で動く形（ホストの実行ファイルとは別のフォルダの DLL の中で、解析する）を、DAW 無しで通す確認用の 2 つ:
#   AnalyzeStemModule  解析の全体（AnalyzeStem と同じ処理）を、共有ライブラリにしたもの。ONNX Runtime を、隣に写す
#   ModuleHostTest     それを、別のフォルダから、絶対パスで読み込んで、解析を呼ぶ小さいホスト（解析 → 外す → 読み込み直す → 解析）
# ほかの確認用のプログラムは、どれも実行ファイルで、ONNX Runtime が隣にある ＝ 「DLL の中から、自分の隣の ONNX Runtime を探して
# 読み込む」形を通すのは、この 2 つだけ（pluginval は、プラグインを読み込むが、解析は動かさない）。検査は
# analysis/pipeline_parity.py module（CI: transcribe-parity.yml の Windows）。製品には入れない。
#   cmake --build build --target AnalyzeStemModule ModuleHostTest
# 出力の場所は、設定（Release など）に依らず、build/ModuleHostTest/module と build/ModuleHostTest/host（別々のフォルダ）。
add_library(AnalyzeStemModule SHARED Tools/AnalyzeStemModule.cpp Source/StemAnalysis.cpp)
target_compile_definitions(AnalyzeStemModule PRIVATE JUCE_STANDALONE_APPLICATION=1 JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_MODAL_LOOPS_PERMITTED=0)
target_link_libraries(AnalyzeStemModule PRIVATE juce::juce_audio_formats drum_analysis drum_transcriber juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
set_target_properties(AnalyzeStemModule PROPERTIES
    PREFIX ""
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/ModuleHostTest/module>"
    LIBRARY_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/ModuleHostTest/module>")
drum_use_utf8(AnalyzeStemModule)
drum_copy_onnxruntime(AnalyzeStemModule)

add_executable(ModuleHostTest Tools/ModuleHostTest.cpp)
target_link_libraries(ModuleHostTest PRIVATE ${CMAKE_DL_LIBS})
set_target_properties(ModuleHostTest PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "$<1:${CMAKE_BINARY_DIR}/ModuleHostTest/host>"
    # このホストだけ、C++ の実行時ライブラリを DLL から使う（/MD）: 多くの DAW と同じく、MSVCP140.dll を PC から読み込んでいる形にする
    # （ONNX Runtime は、それにつながる）。ほかのターゲットは、上の CMAKE_MSVC_RUNTIME_LIBRARY の通り、中に入れる（/MT）。
    # ホストとモジュールは、C の関数 1 つだけでつながるので、実行時ライブラリが別々でも、リンクの上の問題は無い
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
if(MSVC)
    target_compile_options(ModuleHostTest PRIVATE /W4)
else()
    target_compile_options(ModuleHostTest PRIVATE -Wall -Wextra -Wpedantic)
endif()
drum_use_utf8(ModuleHostTest)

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

# プラグインのプロセッサーを画面なしで動かして、段階 4 の土台を通す確認用のコンソールプログラム:
# プレビュー（元のステム／再現の A/B、位置、終わり）、打点の読み込み・手直し・履歴、状態の保存、MIDI の書き出し、試し打ち、
# processBlock の中のメモリ確保。
#   cmake --build build --target PluginPreviewTest
juce_add_console_app(PluginPreviewTest PRODUCT_NAME "PluginPreviewTest")
target_sources(PluginPreviewTest PRIVATE Tools/PluginPreviewTest.cpp ${DRUM_PLUGIN_SOURCES})
target_compile_definitions(PluginPreviewTest PRIVATE JUCE_WEB_BROWSER=0 JUCE_USE_CURL=0 JUCE_MODAL_LOOPS_PERMITTED=1 JucePlugin_Name="DrumSamplerPlugin")
target_link_libraries(PluginPreviewTest PRIVATE juce::juce_audio_utils drum_analysis drum_transcriber PUBLIC juce::juce_recommended_config_flags juce::juce_recommended_warning_flags)
drum_use_utf8(PluginPreviewTest)
drum_copy_onnxruntime(PluginPreviewTest)
