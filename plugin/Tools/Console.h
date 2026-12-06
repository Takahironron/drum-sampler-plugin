// 確認用のコンソールプログラムの出力（UTF-8）を、Windows のコンソールで文字化けさせない。
#pragma once

#if defined (_WIN32)
extern "C" __declspec (dllimport) int __stdcall SetConsoleOutputCP (unsigned int codePage); // <windows.h> を読まずに済ませる
#endif

namespace drum::tools
{
    /** コンソールの出力の文字コードを UTF-8 にする（Windows。プログラムは UTF-8 のバイト列をそのまま書く）。ほかの OS では何もしない。 */
    inline void useUtf8Console()
    {
       #if defined (_WIN32)
        SetConsoleOutputCP (65001); // CP_UTF8
       #endif
    }
}
