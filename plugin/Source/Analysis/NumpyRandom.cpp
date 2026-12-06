#include "NumpyRandom.h"

namespace drum::analysis
{
    namespace
    {
        // numpy/random/bit_generator.pyx（SeedSequence）の定数
        constexpr std::uint32_t initA = 0x43b0d7e5u, multA = 0x931e8875u, initB = 0x8b51f9ddu, multB = 0x58f38dedu;
        constexpr std::uint32_t mixMultL = 0xca01f9ddu, mixMultR = 0x4973f715u;

        std::uint32_t hashMix (std::uint32_t value, std::uint32_t& hashConst) noexcept
        {
            value ^= hashConst;
            hashConst *= multA;
            value *= hashConst;
            value ^= value >> 16;
            return value;
        }

        std::uint32_t mix (std::uint32_t x, std::uint32_t y) noexcept
        {
            std::uint32_t result = mixMultL * x - mixMultR * y;
            result ^= result >> 16;
            return result;
        }
    }

    NumpyRandom::U128 NumpyRandom::multiply (U128 a, U128 b) noexcept
    {
        const std::uint64_t a0 = a.lo & 0xffffffffu, a1 = a.lo >> 32, b0 = b.lo & 0xffffffffu, b1 = b.lo >> 32;
        const std::uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
        const std::uint64_t mid = (p00 >> 32) + (p01 & 0xffffffffu) + (p10 & 0xffffffffu);
        U128 r;
        r.lo = (p00 & 0xffffffffu) | (mid << 32);
        r.hi = p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32) + a.hi * b.lo + a.lo * b.hi;
        return r;
    }

    NumpyRandom::U128 NumpyRandom::add (U128 a, U128 b) noexcept
    {
        U128 r;
        r.lo = a.lo + b.lo;
        r.hi = a.hi + b.hi + (r.lo < a.lo ? 1u : 0u);
        return r;
    }

    void NumpyRandom::step() noexcept
    {
        const U128 multiplier { 2549297995355413924ULL, 4865540595714422341ULL };
        state = add (multiply (state, multiplier), increment);
    }

    NumpyRandom::NumpyRandom (std::uint32_t seed)
    {
        // SeedSequence (seed): 32 bit の語 4 つのプールに混ぜ込む
        std::uint32_t pool[4];
        std::uint32_t hashConst = initA;
        for (int i = 0; i < 4; ++i)
            pool[i] = hashMix (i == 0 ? seed : 0u, hashConst);
        for (int src = 0; src < 4; ++src)
            for (int dst = 0; dst < 4; ++dst)
                if (src != dst)
                    pool[dst] = mix (pool[dst], hashMix (pool[src], hashConst));

        // generate_state (4, uint64): 32 bit の語 8 つを作り、下位から 2 つずつ 64 bit にまとめる
        std::uint32_t words[8];
        hashConst = initB;
        for (int i = 0; i < 8; ++i)
        {
            std::uint32_t v = pool[i % 4];
            v ^= hashConst;
            hashConst *= multB;
            v *= hashConst;
            v ^= v >> 16;
            words[i] = v;
        }
        std::uint64_t s[4];
        for (int i = 0; i < 4; ++i)
            s[i] = static_cast<std::uint64_t> (words[2 * i]) | (static_cast<std::uint64_t> (words[2 * i + 1]) << 32);

        // pcg64_set_seed: 状態 = (s[0], s[1])、列の番号 = (s[2], s[3])
        const U128 initState { s[0], s[1] }, initSeq { s[2], s[3] };
        increment.hi = (initSeq.hi << 1) | (initSeq.lo >> 63);
        increment.lo = (initSeq.lo << 1) | 1u;
        state = { 0, 0 };
        step();
        state = add (state, initState);
        step();
    }

    std::uint64_t NumpyRandom::next64() noexcept
    {
        step();
        const std::uint64_t x = state.hi ^ state.lo;
        const unsigned rot = static_cast<unsigned> (state.hi >> 58);
        return (x >> rot) | (x << ((64u - rot) & 63u));
    }
}
