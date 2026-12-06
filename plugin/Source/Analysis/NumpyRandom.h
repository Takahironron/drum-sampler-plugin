// `numpy.random.default_rng (seed)` と同じ乱数の列（SeedSequence ＋ PCG64）。
// Python の参照実装（`drumeval/nmfd.py` の残差の活性の初期値）と同じ値を使うためのもの。JUCE に依らない。
#pragma once

#include <cstdint>

namespace drum::analysis
{
    class NumpyRandom
    {
    public:
        /** `numpy.random.default_rng (seed)`（seed は 0 以上 2^32 未満）。 */
        explicit NumpyRandom (std::uint32_t seed);

        std::uint64_t next64() noexcept;

        /** `Generator.random()`: [0, 1) の一様乱数。 */
        double nextDouble() noexcept { return static_cast<double> (next64() >> 11) * (1.0 / 9007199254740992.0); }

        /** `Generator.uniform (low, high)`。 */
        double uniform (double low, double high) noexcept { return low + (high - low) * nextDouble(); }

    private:
        struct U128
        {
            std::uint64_t hi, lo;
        };
        static U128 multiply (U128 a, U128 b) noexcept;
        static U128 add (U128 a, U128 b) noexcept;
        void step() noexcept;

        U128 state { 0, 0 }, increment { 0, 0 };
    };
}
