#include "Fft.h"

#include <algorithm>
#include <cmath>
#include <utility>

namespace drum::analysis
{
    namespace
    {
        constexpr double pi = 3.14159265358979323846;
    }

    Fft::Fft (int size) : n (size)
    {
        int bits = 0;
        while ((1 << bits) < n)
            ++bits;
        rev.resize (static_cast<size_t> (n));
        for (int i = 0; i < n; ++i)
        {
            int r = 0;
            for (int b = 0; b < bits; ++b)
                if (i & (1 << b))
                    r |= 1 << (bits - 1 - b);
            rev[static_cast<size_t> (i)] = r;
        }
        cosTable.resize (static_cast<size_t> (n / 2));
        sinTable.resize (static_cast<size_t> (n / 2));
        for (int k = 0; k < n / 2; ++k)
        {
            cosTable[static_cast<size_t> (k)] = std::cos (2.0 * pi * k / n);
            sinTable[static_cast<size_t> (k)] = std::sin (2.0 * pi * k / n);
        }
    }

    void Fft::transform (std::complex<double>* data, bool inverse) const noexcept
    {
        double* a = reinterpret_cast<double*> (data); // std::complex<double> の配列は [実部, 虚部] の並び（規格の保証）
        for (int i = 0; i < n; ++i)
        {
            const int j = rev[static_cast<size_t> (i)];
            if (i < j)
            {
                std::swap (a[2 * i], a[2 * j]);
                std::swap (a[2 * i + 1], a[2 * j + 1]);
            }
        }
        const double* ct = cosTable.data();
        const double* st = sinTable.data();
        for (int len = 2; len <= n; len <<= 1)
        {
            const int half = len / 2, step = n / len;
            for (int i = 0; i < n; i += len)
            {
                double* p = a + 2 * i;
                double* q = p + 2 * half;
                for (int k = 0; k < half; ++k)
                {
                    const double wr = ct[k * step], wi = inverse ? st[k * step] : -st[k * step];
                    const double vr = q[2 * k] * wr - q[2 * k + 1] * wi;
                    const double vi = q[2 * k] * wi + q[2 * k + 1] * wr;
                    q[2 * k] = p[2 * k] - vr;
                    q[2 * k + 1] = p[2 * k + 1] - vi;
                    p[2 * k] += vr;
                    p[2 * k + 1] += vi;
                }
            }
        }
    }

    namespace
    {
        /** n の素因数（小さい順）。 */
        std::vector<int> primeFactors (int n)
        {
            std::vector<int> factors;
            for (int p = 2; p * p <= n; ++p)
                while (n % p == 0)
                {
                    factors.push_back (p);
                    n /= p;
                }
            if (n > 1)
                factors.push_back (n);
            return factors;
        }

        /** 混合基数の DFT（再帰）。n = p·m のとき、p 本の部分列（m 点ずつ）の DFT を回転させて足す。
            `roots[k]` = e^{−2πi·k/total}。計算量は n × (素因数の和)。 */
        void mixedRadix (const std::complex<double>* in, std::complex<double>* out, int n, int stride, const std::vector<int>& factors,
                         size_t level, const std::vector<std::complex<double>>& roots, int total)
        {
            if (n == 1)
            {
                out[0] = in[0];
                return;
            }
            const int p = factors[level], m = n / p;
            for (int r = 0; r < p; ++r)
                mixedRadix (in + r * stride, out + r * m, m, stride * p, factors, level + 1, roots, total);
            const int rootStep = total / n;
            std::vector<std::complex<double>> t (static_cast<size_t> (p)), res (static_cast<size_t> (p));
            for (int k = 0; k < m; ++k)
            {
                for (int r = 0; r < p; ++r)
                    t[static_cast<size_t> (r)] = out[r * m + k];
                for (int q = 0; q < p; ++q)
                {
                    const long long index = k + static_cast<long long> (q) * m;
                    double re = t[0].real(), im = t[0].imag();
                    for (int r = 1; r < p; ++r)
                    {
                        const auto& w = roots[static_cast<size_t> ((r * index) % n) * static_cast<size_t> (rootStep)];
                        const auto& v = t[static_cast<size_t> (r)];
                        re += v.real() * w.real() - v.imag() * w.imag();
                        im += v.real() * w.imag() + v.imag() * w.real();
                    }
                    res[static_cast<size_t> (q)] = { re, im };
                }
                for (int q = 0; q < p; ++q)
                    out[q * m + k] = res[static_cast<size_t> (q)];
            }
        }

        /** Bluestein の方法（大きい素因数を持つ長さ用。精度は混合基数より 2〜3 桁落ちる）。 */
        std::vector<std::complex<double>> bluestein (const std::vector<double>& x)
        {
            const int n = static_cast<int> (x.size());
            int m = 1;
            while (m < 2 * n - 1)
                m <<= 1;
            std::vector<std::complex<double>> chirp (static_cast<size_t> (n)); // w[i] = e^{iπ·i²/n}
            for (int i = 0; i < n; ++i)
            {
                const long long sq = (static_cast<long long> (i) * i) % (2LL * n); // 位相は 2n を法として同じ
                chirp[static_cast<size_t> (i)] = std::polar (1.0, pi * static_cast<double> (sq) / n);
            }
            std::vector<std::complex<double>> a (static_cast<size_t> (m)), b (static_cast<size_t> (m));
            for (int i = 0; i < n; ++i)
                a[static_cast<size_t> (i)] = x[static_cast<size_t> (i)] * std::conj (chirp[static_cast<size_t> (i)]);
            b[0] = chirp[0];
            for (int i = 1; i < n; ++i)
                b[static_cast<size_t> (i)] = b[static_cast<size_t> (m - i)] = chirp[static_cast<size_t> (i)];
            const Fft fft (m);
            fft.forward (a.data());
            fft.forward (b.data());
            for (int i = 0; i < m; ++i)
                a[static_cast<size_t> (i)] *= b[static_cast<size_t> (i)];
            fft.inverse (a.data());
            std::vector<std::complex<double>> out (static_cast<size_t> (n / 2 + 1));
            for (int k = 0; k <= n / 2; ++k)
                out[static_cast<size_t> (k)] = a[static_cast<size_t> (k)] * std::conj (chirp[static_cast<size_t> (k)]) / static_cast<double> (m);
            return out;
        }
    }

    std::vector<std::complex<double>> realFft (const std::vector<double>& x)
    {
        const int n = static_cast<int> (x.size());
        std::vector<std::complex<double>> out (static_cast<size_t> (n / 2 + 1));
        if (n == 0)
            return out;
        std::vector<std::complex<double>> a (x.begin(), x.end());
        if ((n & (n - 1)) == 0)
        {
            Fft (n).forward (a.data());
            std::copy (a.begin(), a.begin() + n / 2 + 1, out.begin());
            return out;
        }
        const auto factors = primeFactors (n);
        long long cost = 0;
        for (int p : factors)
            cost += static_cast<long long> (n) * p;
        if (cost > 4000000)
            return bluestein (x);
        std::vector<std::complex<double>> roots (static_cast<size_t> (n));
        for (int k = 0; k < n; ++k)
            roots[static_cast<size_t> (k)] = std::polar (1.0, -2.0 * pi * k / n);
        std::vector<std::complex<double>> full (static_cast<size_t> (n));
        mixedRadix (a.data(), full.data(), n, 1, factors, 0, roots, n);
        std::copy (full.begin(), full.begin() + n / 2 + 1, out.begin());
        return out;
    }
}
