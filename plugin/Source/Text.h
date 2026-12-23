// ソースに書いた文字列（UTF-8）を juce::String にする。
//
// `juce::String (const char*)` は、渡されたバイト列を ASCII として読む（日本語は文字化けし、デバッグのビルドでは assert に掛かる）。
// 画面に出す文やエラーの文に日本語を書くときは、必ずこれを通す（`"..." + juce::String` や、`juce::TextButton { "..." }` のような
// 暗黙の変換も同じ。`juce::String << "..."` と `+= "..."` だけは UTF-8 として読む）。
// ソースは UTF-8 で保存し、MSVC には /utf-8 を渡す（plugin/CMakeLists.txt）。
#pragma once

#include <juce_core/juce_core.h>

#include <string>

namespace drum
{
    inline juce::String utf8 (const char* text) { return juce::String::fromUTF8 (text); }

    inline juce::String utf8 (const std::string& text) { return juce::String::fromUTF8 (text.data(), static_cast<int> (text.size())); }
}
