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

    /** 外から来た文（ほかのライブラリの例外の文など。ファイルの中のバイト列が、そのまま入っていることがある）を juce::String にする。
        UTF-8 として正しくないバイトは、`?` に置き換える（`utf8()` は、正しい UTF-8 にだけ使う。正しくないバイト列を渡すと、
        デバッグのビルドでは assert に掛かり、ふつうのビルドでは、でたらめな字になる）。 */
    inline juce::String utf8Lossy (const std::string& text)
    {
        if (juce::CharPointer_UTF8::isValidString (text.data(), static_cast<int> (text.size())) && text.find ('\0') == std::string::npos)
            return utf8 (text);
        std::string clean;
        clean.reserve (text.size());
        for (size_t i = 0; i < text.size();)
        {
            const auto c = static_cast<unsigned char> (text[i]);
            const size_t length = c < 0x80 ? 1 : (c >= 0xc2 && c <= 0xdf) ? 2 : (c >= 0xe0 && c <= 0xef) ? 3 : (c >= 0xf0 && c <= 0xf4) ? 4 : 0;
            const bool valid = c != 0 && length > 0 && i + length <= text.size()
                               && juce::CharPointer_UTF8::isValidString (text.data() + i, static_cast<int> (length))
                               && text.find ('\0', i) >= i + length; // 途中の 0 は、JUCE の検査を、そこで終わらせる
            if (valid)
            {
                clean.append (text, i, length);
                i += length;
            }
            else
            {
                clean += '?';
                ++i;
            }
        }
        return utf8 (clean);
    }
}
