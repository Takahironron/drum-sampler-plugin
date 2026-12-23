// JSON の文字列を組み立てる小さな道具（KitFile.cpp と AnalysisFile.cpp が使う）。
#pragma once

#include <cmath>
#include <iomanip>
#include <locale>
#include <optional>
#include <sstream>
#include <string>

namespace drum::analysis
{
    /** JSON の文字列を組み立てる。数は、読み戻すと同じ値になる桁数で書く（ホストがロケールを変えていても小数点は "."）。 */
    class JsonText
    {
    public:
        JsonText()
        {
            text.imbue (std::locale::classic());
            text << std::setprecision (17);
        }

        JsonText& operator<< (const char* s)
        {
            text << s;
            return *this;
        }

        JsonText& operator<< (const std::string& s)
        {
            text << s;
            return *this;
        }

        JsonText& operator<< (int v)
        {
            text << v;
            return *this;
        }

        JsonText& operator<< (double v)
        {
            if (std::isfinite (v))
                text << v;
            else
                text << "null"; // JSON には無限大と非数が無い
            return *this;
        }

        JsonText& operator<< (const std::optional<double>& v)
        {
            return v ? (*this << *v) : (*this << "null");
        }

        template <typename Container, typename Write>
        JsonText& list (const Container& items, Write&& write)
        {
            text << '[';
            bool first = true;
            for (const auto& item : items)
            {
                if (! first)
                    text << ", ";
                first = false;
                write (item);
            }
            text << ']';
            return *this;
        }

        std::string str() const { return text.str(); }

    private:
        std::ostringstream text;
    };
}
