// 長さが 2 のべきの複素 FFT（倍精度）と、任意の長さの実数 FFT。JUCE に依らない。
#pragma once

#include <complex>
#include <vector>

namespace drum::analysis
{
    /** 長さが 2 のべきの複素 FFT。表（ビット反転と回転因子）を先に作る。`forward`／`inverse` は表を書き換えないので、
        作業用の配列をスレッドごとに持てば、1 つの `Fft` を複数のスレッドから使える。 */
    class Fft
    {
    public:
        explicit Fft (int size);

        int size() const noexcept { return n; }

        /** その場で変換する（e^{−2πi·kn/N}）。 */
        void forward (std::complex<double>* data) const noexcept { transform (data, false); }

        /** その場で逆変換する（e^{+2πi·kn/N}）。1/N は掛けない。 */
        void inverse (std::complex<double>* data) const noexcept { transform (data, true); }

    private:
        void transform (std::complex<double>* data, bool inverse) const noexcept;

        int n;
        std::vector<int> rev;
        std::vector<double> cosTable, sinTable;
    };

    /** `numpy.fft.rfft (x)`（任意の長さ。返り値は n/2 + 1 個）。2 のべきでない長さは混合基数の DFT（素因数ごとに分ける）で、
        大きい素因数を持つ長さだけ Bluestein の方法で計算する。 */
    std::vector<std::complex<double>> realFft (const std::vector<double>& x);
}
