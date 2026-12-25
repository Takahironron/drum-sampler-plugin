// JSON のファイルを読む所の、共通の守り（大きさ、入れ子の深さ、項目の数）。
//
// JUCE の JSON の読み手は、入れ子を、関数の呼び出しの入れ子で読む（深さに上限が無い）。`[` が 10 万個並んだファイルを読むと、
// スタックがあふれて、DAW ごと落ちる（2026-12-25 に確かめた。Linux の 8 MB のスタックで、10 万段。1,000 段は読める）。
// 大きさにも上限が無い（終わりの無いファイルは、メモリが尽きるまで読む）。プラグインが読む JSON（kit.json、mix.json、
// source.json、採譜モデルの json）は、深さが 6 段までで、大きくても数百 KB なので、読む前に、大きさと、入れ子の深さを確かめて、
// 外れていれば断る。JSON のファイルを読む所を足すときは、`juce::JSON::parse` を直接呼ばずに、これを使う。
//
// 大きさの上限は 8 MB（本物の kit.json は 30 KB ほど）。JUCE の読み手は、読んだ値 1 つごとに 16 バイト以上を使うので、
// 中身が `[0,0,0,…]` や `[{},{},…]` のファイルは、大きさの 15〜25 倍のメモリを使う（測った値: 63 MB のファイルで 0.9〜1.5 GB、
// 8 MB で 140〜210 MB）。JUCE の配列は、伸ばすときに、確保できたかを確かめないので、メモリが足りないと、落ちる（例外では
// ないので、受け止められない。63 MB のファイルを、メモリの上限 1 GB で読ませて、確かめた）。
//
// 項目（名前と値の組）の数にも、上限を置く。JUCE の読み手は、項目を 1 つ足すたびに、その表の、それまでの名前を、順に全部見る
// （`NamedValueSet::set`。名前の置き場 ＝ 文字列のプールにも、並びの途中に差し込む）ので、名前の違う項目が多いと、読む時間が、
// 数の 2 乗で伸びる（2026-12-25 に測った。クラウドの Linux、ふつうのビルドで、5 万個 0.5 秒、10 万個 3 秒、20 万個 21 秒、
// 40 万個・6 MB で 85 秒 ＝ 大きさの上限だけでは、防げない）。プラグインが読む JSON の項目は、全部で
// 100 個ほど（数が増えるのは、配列の中身で、項目ではない）。上限いっぱいの 5 万個では、名前の並び方によって、0.4〜0.9 秒。
//
// 保存した状態（XML）の読み手も、同じ形で、深い入れ子で落ちる。そちらの守りは StateXml.h（記録は
// docs/phase0/結果/2026-12-25_壊れたファイルでの読み込み.md）。
#pragma once

#include "Text.h"

namespace drum
{
    /** 読む JSON の、大きさ・入れ子の深さ・項目（名前と値の組）の数の上限。壊れたファイルを見分けるための、広い値
        （ふつうのファイルは、届かない）。 */
    constexpr juce::int64 maxJsonBytes = 8 * 1024 * 1024;
    constexpr int maxJsonDepth = 64;
    constexpr juce::int64 maxJsonMembers = 50000;

    /** JSON の文字列の形: 入れ子の深さ（`{` と `[` の重なりの、最も深い所）と、項目の数（文字列の外の `:` の数。JSON では、
        項目 1 つに、ちょうど 1 つ）。 */
    struct JsonShape
    {
        int deepest = 0;
        juce::int64 members = 0;
    };

    /** JSON の文字列の形を数える。文字列の中のかっこと `:` は、数えない。
        文字列の見分け方は、JUCE の読み手と同じ（" か ' で始まり、同じ字で終わる。\ の次の 1 字は、読み飛ばす）＝ 読み手が
        読み進める範囲では、読み手の入れ子の深さ・読み手が足す項目の数より、少なく数えることが、無い。 */
    inline JsonShape jsonShape (const juce::String& text) noexcept
    {
        JsonShape shape;
        int depth = 0;
        juce::juce_wchar quote = 0; // 文字列の中なら、その文字列を始めた字
        for (auto p = text.getCharPointer(); ! p.isEmpty();)
        {
            const auto c = p.getAndAdvance();
            if (quote != 0)
            {
                if (c == '\\')
                {
                    if (! p.isEmpty())
                        ++p;
                }
                else if (c == quote)
                {
                    quote = 0;
                }
            }
            else if (c == '"' || c == '\'')
            {
                quote = c;
            }
            else if (c == '{' || c == '[')
            {
                shape.deepest = juce::jmax (shape.deepest, ++depth);
            }
            else if (c == '}' || c == ']')
            {
                depth = juce::jmax (0, depth - 1);
            }
            else if (c == ':')
            {
                ++shape.members;
            }
        }
        return shape;
    }

    /** JSON の文字列の、入れ子の深さ。 */
    inline int jsonDepth (const juce::String& text) noexcept { return jsonShape (text).deepest; }

    /** JSON のファイルを読む。読めなければ、失敗と、短い理由（ファイルの場所は、入っていない。呼ぶ側が、文に足す）。
        ファイルが無い・空・大きすぎる・入れ子が深すぎる・項目が多すぎる・JSON として読めない、のどれも、失敗（`out` は、空の値）。
        JSON の中身の形（項目の表か、配列か）は、見ない。 */
    inline juce::Result readJsonFile (const juce::File& file, juce::var& out)
    {
        out = juce::var();
        if (! file.existsAsFile())
            return juce::Result::fail (utf8 ("ファイルが無い"));
        const auto bytes = file.getSize(); // 装置のファイル（終わりが無いものも）は、0 と答える
        if (bytes <= 0)
            return juce::Result::fail (utf8 ("空のファイル"));
        if (bytes > maxJsonBytes)
            return juce::Result::fail (utf8 ("大きすぎる。") + juce::String (maxJsonBytes / (1024 * 1024)) + utf8 (" MB まで"));
        const auto text = file.loadFileAsString();
        const auto shape = jsonShape (text);
        if (shape.deepest > maxJsonDepth)
            return juce::Result::fail (utf8 ("入れ子が深すぎる。") + juce::String (maxJsonDepth) + utf8 (" 段まで"));
        if (shape.members > maxJsonMembers)
            return juce::Result::fail (utf8 ("項目が多すぎる。") + juce::String (maxJsonMembers) + utf8 (" 個まで"));
        const auto parsed = juce::JSON::parse (text, out);
        if (parsed.failed())
            out = juce::var();
        return parsed;
    }
}
