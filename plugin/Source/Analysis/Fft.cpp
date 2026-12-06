#include "Fft.h"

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

    std::vector<std::complex<double>> realFft (const std::vector<double>& x)
    {
        const int n = static_cast<int> (x.size());
        std::vector<std::complex<double>> out (static_cast<size_t> (n / 2 + 1));
        if (n == 0)
            return out;
        if ((n & (n - 1)) == 0)
        {
            std::vector<std::complex<double>> a (x.begin(), x.end());
            Fft (n).forward (a.data());
            std::copy (a.begin(), a.begin() + n / 2 + 1, out.begin());
            return out;
        }
        // Bluestein: X[k] = conj(w[k])·Σ_m (x[m]·conj(w[m]))·w[k − m]、w[m] = e^{iπm²/n}。畳み込みを 2 のべきの FFT で計算する
        int m = 1;
        while (m < 2 * n - 1)
            m <<= 1;
        std::vector<std::complex<double>> chirp (static_cast<size_t> (n));
        for (int i = 0; i < n; ++i)
        {
            const long long sq = (static_cast<long long> (i) * i) % (2LL * n); // 位相は 2n を法として同じ（大きい i での桁落ちを避ける）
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
        for (int k = 0; k <= n / 2; ++k)
            out[static_cast<size_t> (k)] = a[static_cast<size_t> (k)] * std::conj (chirp[static_cast<size_t> (k)]) / static_cast<double> (m);
        return out;
    }
}
