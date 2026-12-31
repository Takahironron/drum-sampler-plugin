// 保存した状態（XML）を読む所の守り（2026-12-25）。
//
// 状態は、ホストが渡すバイト列（プロジェクトやプリセットに入っていたもの）で、JUCE の XML の読み手（juce::XmlDocument）が読む。
// この読み手は、わざと作った入力で、落ちる・固まる（クラウドの Linux、ふつうのビルドで確かめた）:
//  - 入れ子を、関数の呼び出しの入れ子で読む（深さに上限が無い）。スタックが 256 KB なら 1,000 段、1 MB なら 4,000 段、8 MB なら
//    3.2 万段の入れ子で、スタックがあふれる（その半分の段は、読めた）。読んだ後の木を写す所・書く所・解放する所も、同じ形
//  - 実体（&名前;）の名前が「<」で始まると、名前を、XML として読む（&<a><a>…; で、同じ入れ子になる）
//  - 要素の中に、処理命令（<?…?>）と、その後に字があると、同じ所を読み続けて、終わらない（7 バイト足すだけで、固まる）
//  - DTD（<!DOCTYPE …>）の実体は、実体の中の実体を、関数の呼び出しの入れ子でほどく
//  - UTF-8 として正しいかは、検査用のビルドでしか見ない（ふつうのビルドは、バイト列を、そのまま読み進める）
//  - 要素と属性の名前を、1 つの並び（JUCE の文字列の置き場 ＝ StringPool）に、順を保って差し込むので、名前の違う要素や属性が
//    多いと、時間が、数の 2 乗で伸びる（名前を、後ろから前の順に並べた要素 10 万個で 1.0 秒、20 万個・2.2 MB で 3.7 秒）
// 保存のとき（getStateInformation）も、1 つの要素に、名前の違う属性が多いと、時間が、数の 2 乗で伸びる（JUCE の XmlElement::
// setAttribute が、属性 1 つごとに、それまでの属性を、順に全部見る。1.25 万個で 0.4 秒、2.5 万個で 3.7 秒、20 万個は、9 分
// たっても終わらない）。読んだ状態の、知らない属性は、そのまま持っておいて、保存のたびに書くので、1 度読むと、保存のたびに固まる。
//
// プラグインが書く状態（AudioProcessor::copyXmlToBinary ＝ JUCE の XML の書き手）は、形が決まっている:
//  - 字は、ASCII だけ（日本語や記号は、&#26085; や &quot; の形で書く。属性の値の中に、生の < > " は無い）
//  - 「<!」（コメント、CDATA、DTD）は、無い。「<?」は、頭の <?xml …?> だけ
//  - 子を持つ要素は、根（STATE）だけ ＝ 「/」の後でない「>」は、3 つ（頭の ?>、<STATE …>、</STATE>）
//  - 属性は、根に 3 つ（kitPath、stemPath、hits）、子（PARAM）に 2 つずつ。要素は、パラメータの数 + 1（いまは、102）
// なので、読む前に、この形から大きく外れていないかを確かめて、外れていれば、読まない（状態は、変えない）。
// 読む前に確かめるのは、字を数えるだけの条件で、読み手の作り（引用符やコメントの見分け方）に、よらない:
//  - 読み手の入れ子が 1 段深くなるには、開く印の終わり ＝ 「/」の後でない「>」を、1 つ読む（実体の名前の中のものも、元の文の
//    字）。その数が N なら、入れ子は N + 1 段まで
//  - コメント・CDATA・DTD は「<!」、処理命令は「<?」で始まる
//  - 要素 1 つに「<」が 1 つ、属性 1 つに「=」が 1 つ要る ＝ 名前の数は、「<」と「=」の数まで
//  - 字が ASCII だけなら、1 バイトが 1 字で、読み手と、同じ字を見ている
// **状態に、子を持つ要素を足すときは、maxStateOpenTags を見直す**（子を持つ要素 1 つで、2 つ数える。いまは、3）。
// **数の増えるもの（打点、キットの音ごとの設定など）を、要素や属性 1 つずつにして、状態に足さない**（要素と属性の数の上限
// ＝ maxStateNames に当たると、その状態は、丸ごと読めなくなる）。いまの打点（hits）のように、属性 1 つの値に詰める
// （値の長さには、上限を置いていない。10 万打で 1.3 MB の状態を、読んで、保存し直せることは、PluginPreviewTest が見る）。
#pragma once

#include "Text.h"

#include <memory>
#include <vector>

namespace drum
{
    /** 状態の XML の、「/」の後でない「>」の数、「<」と「=」の数（要素と属性の数の上限）、1 つの要素の属性の数の上限。
        わざと作った状態を見分けるための、広い値（プラグインが書く状態は、3 つ、パラメータの数の 3 倍 + 10 ほど ＝ いまは 310 あまり、3 個）。 */
    constexpr int maxStateOpenTags = 64;
    constexpr int maxStateNames = 20000;
    constexpr int maxStateAttributes = 4096;

    /** 保存した状態のバイト列（AudioProcessor::copyXmlToBinary の形: 0x21324356、文の長さ、文、0）を、XML として読む。
        取り出し方は、JUCE の getXmlFromBinary と同じ。読めないときと、プラグインが書く形から外れていて、JUCE の読み手に
        渡すと落ちる・固まるおそれがあるときは、nullptr（problem を渡せば、短い理由）。 */
    inline std::unique_ptr<juce::XmlElement> readStateXml (const void* data, int sizeInBytes, juce::String* problem = nullptr)
    {
        const auto fail = [problem] (const char* reason) -> std::unique_ptr<juce::XmlElement>
        {
            if (problem != nullptr)
                *problem = utf8 (reason);
            return nullptr;
        };
        constexpr juce::uint32 magicXmlNumber = 0x21324356; // JUCE の copyXmlToBinary が、頭に書く数
        if (data == nullptr || sizeInBytes <= 8 || juce::ByteOrder::littleEndianInt (data) != magicXmlNumber)
            return fail ("状態の形でない");
        const auto statedLength = (int) juce::ByteOrder::littleEndianInt (juce::addBytesToPointer (data, 4));
        if (statedLength <= 0)
            return fail ("状態の形でない");

        // 文は、書いてある長さか、最初の 0 のバイトまで（読み手は、そこで止まる）
        const auto* text = static_cast<const char*> (data) + 8;
        const int limit = juce::jmin (sizeInBytes - 8, statedLength);
        int length = 0, openTagEnds = 0, names = 0;
        for (; length < limit && text[length] != 0; ++length)
        {
            const auto c = static_cast<unsigned char> (text[length]);
            if (c >= 0x80)
                return fail ("ASCII でない字がある");
            if (c == '<' && length + 1 < limit)
            {
                if (text[length + 1] == '!')
                    return fail ("コメント・CDATA・DTD がある");
                if (text[length + 1] == '?' && length != 0)
                    return fail ("処理命令がある");
            }
            if (c == '>' && (length == 0 || text[length - 1] != '/') && ++openTagEnds > maxStateOpenTags)
                return fail ("子を持つ要素が多すぎる（入れ子が深すぎる）");
            if ((c == '<' || c == '=') && ++names > maxStateNames)
                return fail ("要素と属性が多すぎる");
        }

        auto xml = juce::parseXML (juce::String::fromUTF8 (text, length));
        if (xml == nullptr)
            return fail ("XML として読めない");

        // 属性の数（入れ子は、上で 65 段までに限ってあるが、ここも、関数の呼び出しを入れ子にしないで見る）。
        // 要素の中の字（<a>字</a> の「字」）は、外す: プラグインが書く状態には無く、JUCE の ValueTree::fromXml は、字の要素を、
        // 空の木として返す（呼ぶ側が、足さずに捨てる）。デバッグのビルドでは、そこで assert に掛かるので、先に外して、同じ結果にする
        std::vector<juce::XmlElement*> pending { xml.get() };
        while (! pending.empty())
        {
            auto* element = pending.back();
            pending.pop_back();
            if (element->getNumAttributes() > maxStateAttributes)
                return fail ("属性が多すぎる");
            element->deleteAllTextElements();
            for (auto* child : element->getChildIterator())
                pending.push_back (child);
        }
        return xml;
    }
}
