#include "Extract.h"

#include "Fft.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <map>
#include <numeric>

namespace drum::analysis
{
    namespace
    {
        constexpr double pi = 3.14159265358979323846;
        constexpr double infinity = std::numeric_limits<double>::infinity();
        constexpr double onsetEnvStepSec = 0.00025; // 立ち上がりを合わせるときの包絡の刻み（`extract.ONSET_ENV_STEP_SEC`）
        constexpr double tailCutDb = -35.0; // 区間の終わりがピークからこれより大きければ、余韻の途中で切れている（`extract.TAIL_CUT_DB`）
        constexpr double kitTieTolerance = 1e-6; // 代表音を選ぶとき、中央からの距離の差がこの比より小さければ同じとみなす（`extract.KIT_TIE_TOLERANCE`）

        // 同じ種類の次の打で、前の音を止める種類（`extract.CHOKE_CLASSES`。シンバルは重ねる。鳴らす側は `KitModel` の `choke`）
        constexpr bool chokesAtNextHit (int cls) noexcept { return cls == kick || cls == snare || cls == hihat || cls == tom; }

        using Index = std::ptrdiff_t;

        /** Python の `round`／`numpy.round`（ちょうど半分は偶数へ）。 */
        double roundHalfEven (double v) noexcept { return std::nearbyint (v); }

        /** `numpy.median`（偶数個なら中央の 2 つの平均）。`v` は並べ替える。空なら 0。 */
        double medianOf (std::vector<double>& v)
        {
            if (v.empty())
                return 0.0;
            const auto mid = v.begin() + static_cast<Index> (v.size() / 2);
            std::nth_element (v.begin(), mid, v.end());
            if (v.size() % 2 == 1)
                return *mid;
            return (*std::max_element (v.begin(), mid) + *mid) / 2.0;
        }

        /** numpy の合計と同じ足し方（8 つの部分和に分けて足し、128 個より多ければ半分に分ける）。 */
        double pairwiseSum (const double* a, Index n) noexcept
        {
            if (n < 8)
            {
                double res = 0.0;
                for (Index i = 0; i < n; ++i)
                    res += a[i];
                return res;
            }
            if (n <= 128)
            {
                double r[8] = { a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7] };
                Index i = 8;
                for (; i < n - (n % 8); i += 8)
                    for (int j = 0; j < 8; ++j)
                        r[j] += a[i + j];
                double res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
                for (; i < n; ++i)
                    res += a[i];
                return res;
            }
            Index half = n / 2;
            half -= half % 8;
            return pairwiseSum (a, half) + pairwiseSum (a + half, n - half);
        }

        /** `numpy.linspace (start, stop, count)`。 */
        std::vector<double> linspace (double start, double stop, int count)
        {
            std::vector<double> out (static_cast<size_t> (std::max (count, 0)));
            if (count == 1)
                out[0] = start;
            if (count < 2)
                return out;
            const double step = (stop - start) / (count - 1);
            for (int i = 0; i < count; ++i)
                out[static_cast<size_t> (i)] = i * step + start;
            out.back() = stop;
            return out;
        }

        /** `numpy.percentile (values, q)`（既定の線形補間）。 */
        double percentile (std::vector<double> values, double q)
        {
            std::sort (values.begin(), values.end());
            const double virtualIndex = static_cast<double> (values.size() - 1) * (q / 100.0);
            const auto lower = static_cast<size_t> (std::floor (virtualIndex));
            const auto upper = std::min (lower + 1, values.size() - 1);
            const double t = virtualIndex - static_cast<double> (lower);
            const double a = values[lower], b = values[upper], diff = b - a;
            return t >= 0.5 ? b - diff * (1.0 - t) : a + diff * t;
        }

        double peakOf (const double* a, Index n) noexcept
        {
            double peak = 0.0;
            for (Index i = 0; i < n; ++i)
                peak = std::max (peak, std::abs (a[i]));
            return peak;
        }

        const std::vector<double>* audioFor (const std::vector<PartAudio>& parts, int cls) noexcept
        {
            for (const auto& p : parts)
                if (p.cls == cls)
                    return p.audio;
            return nullptr;
        }

        /** 種類ごとの、打の添字（`hits` の順）。 */
        std::array<std::vector<int>, numCoarseClasses> indicesByClass (const std::vector<Hit>& hits)
        {
            std::array<std::vector<int>, numCoarseClasses> out;
            for (size_t i = 0; i < hits.size(); ++i)
                if (hits[i].cls >= 0 && hits[i].cls < numCoarseClasses)
                    out[static_cast<size_t> (hits[i].cls)].push_back (static_cast<int> (i));
            return out;
        }

        /** `extract._refine_onset_single`: 1 打だけで立ち上がりを探す。はっきりした立ち上がりが無ければ値なし。 */
        std::optional<double> refineOnsetSingle (const std::vector<double>& x, int sr, double time, double searchSec)
        {
            const Index nAfter = std::max (static_cast<int> (0.003 * sr), 1), nBefore = std::max (static_cast<int> (0.006 * sr), 1);
            const Index c = static_cast<Index> (roundHalfEven (time * sr));
            const Index search = static_cast<Index> (searchSec * sr);
            const Index lo = std::max (c - search, nBefore), hi = std::min (c + search, static_cast<Index> (x.size()) - nAfter);
            if (hi <= lo)
                return {};
            const Index base = lo - nBefore, count = (hi + nAfter) - base;
            std::vector<double> cum (static_cast<size_t> (count) + 1, 0.0);
            for (Index i = 0; i < count; ++i)
                cum[static_cast<size_t> (i) + 1] = cum[static_cast<size_t> (i)] + x[static_cast<size_t> (base + i)] * x[static_cast<size_t> (base + i)];
            const Index num = hi - lo;
            std::vector<double> after (static_cast<size_t> (num)), before (static_cast<size_t> (num));
            double afterMax = 0.0;
            for (Index k = 0; k < num; ++k)
            {
                const Index i = nBefore + k;
                after[static_cast<size_t> (k)] = (cum[static_cast<size_t> (i + nAfter)] - cum[static_cast<size_t> (i)]) / static_cast<double> (nAfter);
                before[static_cast<size_t> (k)] = (cum[static_cast<size_t> (i)] - cum[static_cast<size_t> (i - nBefore)]) / static_cast<double> (nBefore);
                afterMax = k == 0 ? after[0] : std::max (afterMax, after[static_cast<size_t> (k)]);
            }
            const double noiseFloor = 1e-4 * afterMax + 1e-12; // 無音どうしの比で動かないように、その打の大きさに対する小さな床を足す
            Index best = 0;
            double bestRatio = -infinity;
            for (Index k = 0; k < num; ++k)
            {
                const double ratio = (after[static_cast<size_t> (k)] + noiseFloor) / (before[static_cast<size_t> (k)] + noiseFloor);
                if (ratio > bestRatio)
                {
                    bestRatio = ratio;
                    best = k;
                }
            }
            if (bestRatio < 1.5 * 1.5)
                return {};
            return static_cast<double> (lo + best) / sr;
        }

        /** `extract._onset_envelope`: 1 ms の二乗平均の包絡を 0.25 ms 刻みで。`rate` は 1 秒あたりの点の数。 */
        std::vector<double> onsetEnvelope (const std::vector<double>& x, int sr, double& rate)
        {
            const Index size = static_cast<Index> (x.size());
            const Index q = std::max (static_cast<Index> (roundHalfEven (onsetEnvStepSec * sr)), Index (1));
            const Index w = std::max (static_cast<int> (0.001 * sr), 1);
            std::vector<double> cum (x.size() + 1, 0.0);
            for (size_t i = 0; i < x.size(); ++i)
                cum[i + 1] = cum[i] + x[i] * x[i];
            std::vector<double> env;
            env.reserve (static_cast<size_t> (size / q + 1));
            for (Index c = 0; c < size; c += q)
                env.push_back (std::sqrt ((cum[static_cast<size_t> (std::min (c + w / 2 + 1, size))] - cum[static_cast<size_t> (std::max (c - w / 2, Index (0)))]) / static_cast<double> (w)));
            rate = static_cast<double> (sr) / static_cast<double> (q);
            return env;
        }

        /** `extract._rise_strength`: 包絡が 2 ms 前より増えた分（減った所は 0）。 */
        std::vector<double> riseStrength (const std::vector<double>& env, double rate)
        {
            const size_t lag = static_cast<size_t> (std::max (static_cast<int> (0.002 * rate), 1));
            std::vector<double> out (env.size());
            for (size_t i = 0; i < env.size(); ++i)
                out[i] = std::max (env[i] - (i >= lag ? env[i - lag] : 0.0), 0.0);
            return out;
        }

        /** 立ち上がりのひな形: 各位置の前 `pre`〜後 `post` を、その中の最大で割り、打をまたいで中央値を取って、最小を引く。4 つ未満なら空。
            使うのは、窓が音の中（`realBegin`〜`realEnd`。包絡の前後に足した無音を除いた範囲）に収まる位置だけ。 */
        std::vector<double> onsetTemplate (const std::vector<double>& env, const std::vector<Index>& positions, Index pre, Index post,
                                           Index realBegin, Index realEnd)
        {
            std::vector<const double*> starts;
            std::vector<double> maxima;
            for (Index c : positions)
            {
                if (c - pre < realBegin || c + post > realEnd)
                    continue;
                const double* seg = env.data() + (c - pre);
                const double m = *std::max_element (seg, seg + (pre + post));
                if (m > 1e-9)
                {
                    starts.push_back (seg);
                    maxima.push_back (m);
                }
            }
            if (starts.size() < 4)
                return {};
            std::vector<double> tmpl (static_cast<size_t> (pre + post)), column (starts.size());
            for (Index i = 0; i < pre + post; ++i)
            {
                for (size_t r = 0; r < starts.size(); ++r)
                    column[r] = starts[r][i] / maxima[r];
                tmpl[static_cast<size_t> (i)] = medianOf (column);
            }
            const double lowest = *std::min_element (tmpl.begin(), tmpl.end());
            for (auto& v : tmpl)
                v -= lowest;
            return tmpl;
        }

        /** 1 種類の打を、立ち上がりの形のひな形に合わせる（`extract.refine_onsets` の本体）。`times` を書き換える。
            音の外は無音として比べるので、音の頭と終わりの間際の打も合わせる。
            返り値は、合わせた打の印（`times` と同じ順。Python の `stats["corr"]` が None でない打）。ひな形を作れずに
            途中で終わったときは、どの打も合わせていない（空）。 */
        std::vector<char> refineClass (const std::vector<double>& x, int sr, std::vector<double>& times)
        {
            constexpr double searchSec = 0.02, postSec = 0.02, rise = 0.1, stay = 0.2;
            constexpr int iterations = 3;
            const size_t count = times.size();
            double rate = 0.0;
            const auto envReal = onsetEnvelope (x, sr, rate);
            const Index pre = static_cast<Index> (0.03 * rate), post = static_cast<Index> (postSec * rate), span = static_cast<Index> (searchSec * rate);
            // 音の外は無音として扱う: 包絡の前後に 0 を足して、頭と終わりの間際の打も、ひな形と比べられるようにする。
            // ここから先の位置は、足した `pad` 点だけ後ろへずれている
            const Index pad = pre + span, realSize = static_cast<Index> (envReal.size());
            std::vector<double> envMark (static_cast<size_t> (realSize + 2 * pad), 0.0); // 立ち上がりの位置は、いつも包絡そのもので決める
            std::copy (envReal.begin(), envReal.end(), envMark.begin() + pad);
            const auto env = riseStrength (envMark, rate); // 比べるのは、立ち上がりの強さ
            const Index envSize = static_cast<Index> (env.size());
            std::vector<double> cum2 (env.size() + 1, 0.0);
            for (size_t i = 0; i < env.size(); ++i)
                cum2[i + 1] = cum2[i] + env[i] * env[i];

            // 隣の同じ種類の打との間隔
            std::vector<size_t> order (count);
            std::iota (order.begin(), order.end(), size_t (0));
            std::stable_sort (order.begin(), order.end(), [&] (size_t a, size_t b) { return times[a] < times[b]; });
            std::vector<double> gapPrev (count, infinity), gapNext (count, infinity);
            for (size_t s = 0; s + 1 < count; ++s)
            {
                const double d = times[order[s + 1]] - times[order[s]];
                gapPrev[order[s + 1]] = d;
                gapNext[order[s]] = d;
            }
            const Index margin = static_cast<Index> (0.002 * rate);
            std::vector<Index> maxLag (count), nPre (count), nPost (count), orig (count), cur (count);
            std::vector<double> frac (count, 0.0), peaks (count, 0.0);
            std::vector<char> aligned (count, 0);
            for (size_t j = 0; j < count; ++j)
            {
                maxLag[j] = static_cast<Index> (std::min (static_cast<double> (span), std::floor (0.45 * std::min (gapPrev[j], gapNext[j]) * rate)));
                nPre[j] = static_cast<Index> (std::min (std::max (std::floor (gapPrev[j] * rate) - static_cast<double> (margin), 0.0), static_cast<double> (pre)));
                nPost[j] = static_cast<Index> (std::min (std::max (std::floor (gapNext[j] * rate) - static_cast<double> (margin), 0.0), static_cast<double> (post)));
                orig[j] = cur[j] = static_cast<Index> (roundHalfEven (times[j] * rate)) + pad;
                const Index lo = std::max (orig[j] - pre, Index (0)), hi = std::min (std::max (orig[j] + post, Index (1)), envSize);
                peaks[j] = lo < hi ? *std::max_element (env.begin() + lo, env.begin() + hi) : 0.0;
            }
            auto sortedPeaks = peaks;
            const double refLevel = medianOf (sortedPeaks);

            auto tmpl = onsetTemplate (env, orig, pre, post, pad, pad + realSize);
            std::vector<double> v, raw;
            for (int it = 0; it < iterations && ! tmpl.empty(); ++it)
            {
                for (size_t j = 0; j < count; ++j)
                {
                    const Index ml = maxLag[j];
                    const Index loT = pre - nPre[j], hiT = pre + nPost[j];
                    const Index a = orig[j] - ml - nPre[j], b = orig[j] + ml + nPost[j];
                    if (ml <= 0 || hiT - loT < static_cast<Index> (0.008 * rate) || a < 0 || b > envSize || peaks[j] < 0.01 * refLevel)
                        continue; // 隣が近すぎる打、音の無い打は動かさない（時刻が音の外にある打も）
                    const double* t = tmpl.data() + loT;
                    const Index len = hiT - loT;
                    double normSq = 0.0;
                    bool anyPositive = false;
                    for (Index m = 0; m < len; ++m)
                    {
                        normSq += t[m] * t[m];
                        anyPositive = anyPositive || t[m] > 0.0;
                    }
                    if (! anyPositive)
                        continue;
                    const double tNorm = std::sqrt (normSq) + 1e-12;
                    const Index numLags = 2 * ml + 1; // k 番目は元の時刻からのずれ k − ml
                    v.assign (static_cast<size_t> (numLags), 0.0);
                    raw.assign (static_cast<size_t> (numLags), 0.0);
                    for (Index k = 0; k < numLags; ++k)
                    {
                        const double* e = env.data() + a + k;
                        double num = 0.0;
                        for (Index m = 0; m < len; ++m)
                            num += e[m] * t[m];
                        const double value = num / ((std::sqrt (cum2[static_cast<size_t> (a + k + len)] - cum2[static_cast<size_t> (a + k)]) + 1e-12) * tNorm);
                        raw[static_cast<size_t> (k)] = value;
                        // 元の時刻から離れるほど少し不利にする（立ち上がりのはっきりしない打を、遠くへ動かさない）
                        v[static_cast<size_t> (k)] = value * (1.0 - stay * static_cast<double> (std::abs (k - ml)) / static_cast<double> (std::max (span, Index (1))));
                    }
                    const Index k = std::max_element (v.begin(), v.end()) - v.begin();
                    double f = 0.0;
                    if (k > 0 && k < numLags - 1) // 0.25 ms より細かい分は放物線で補う
                    {
                        const double left = v[static_cast<size_t> (k - 1)], mid = v[static_cast<size_t> (k)], right = v[static_cast<size_t> (k + 1)];
                        const double den = left - 2 * mid + right;
                        if (den < 0)
                            f = std::min (std::max (0.5 * (left - right) / den, -0.5), 0.5);
                    }
                    cur[j] = orig[j] + k - ml;
                    frac[j] = f;
                    aligned[j] = 1;
                }
                std::vector<Index> positions;
                for (size_t j = 0; j < count; ++j)
                    if (aligned[j])
                        positions.push_back (cur[j]);
                if (positions.size() < 4)
                    return {};
                tmpl = onsetTemplate (env, positions, pre, post, pad, pad + realSize);
            }
            if (tmpl.empty())
                return {};

            // 包絡のひな形の立ち上がりの位置を打点にする: 打点の近くの山の手前で、谷から山までの rise の高さを上向きに超える位置。
            // 低い音は包絡が周期ごとに落ち込むので、「3 ms 以上続けて下回った後」の超え方だけを立ち上がりとみなす
            std::vector<Index> positions;
            for (size_t j = 0; j < count; ++j)
                if (aligned[j])
                    positions.push_back (cur[j]);
            tmpl = onsetTemplate (envMark, positions, pre, post, pad, pad + realSize);
            if (tmpl.empty())
                return {};
            const Index tmplSize = static_cast<Index> (tmpl.size());
            const Index loP = std::max (pre - span, Index (1)), hiP = std::min (pre + span + static_cast<Index> (0.015 * rate), tmplSize);
            const Index kPeak = std::max_element (tmpl.begin() + loP, tmpl.begin() + hiP) - tmpl.begin();
            const Index kLo = std::max (kPeak - static_cast<Index> (0.03 * rate), Index (0));
            const double valley = *std::min_element (tmpl.begin() + kLo, tmpl.begin() + kPeak + 1);
            const double level = valley + rise * (tmpl[static_cast<size_t> (kPeak)] - valley);
            const Index hold = std::max (static_cast<Index> (0.003 * rate), Index (1));
            Index k = -1, first = -1, run = 0;
            for (Index m = 0; m <= kPeak - kLo; ++m)
            {
                if (tmpl[static_cast<size_t> (kLo + m)] < level)
                {
                    ++run;
                    continue;
                }
                if (m > 0 && tmpl[static_cast<size_t> (kLo + m - 1)] < level) // 上向きに超えた
                {
                    if (first < 0)
                        first = m;
                    if (run >= hold || m - run == 0) // 十分長く下回っていたか、窓の頭から下回っていた
                        k = m;
                }
                run = 0;
            }
            if (k < 0)
                k = first >= 0 ? first : 0;
            k += kLo;
            double f = 0.0;
            if (k > 0 && tmpl[static_cast<size_t> (k)] > tmpl[static_cast<size_t> (k - 1)]) // しきい値を超える位置を、前の点との間で直線で補う
                f = std::min (std::max ((level - tmpl[static_cast<size_t> (k - 1)]) / (tmpl[static_cast<size_t> (k)] - tmpl[static_cast<size_t> (k - 1)]), 0.0), 1.0) - 1.0;
            const double shift = static_cast<double> (k) + f - static_cast<double> (pre);
            for (size_t j = 0; j < count; ++j)
            {
                if (! aligned[j]) // 合わせなかった打は元の時刻のまま
                    continue;
                const double t = (static_cast<double> (cur[j] - pad) + frac[j] + shift) / rate;
                if (t >= 0.0)
                    times[j] = t;
                else
                    aligned[j] = 0; // 立ち上がりが音の頭より前に来る打（頭で切れている）も、合わせなかったものとする
            }
            return aligned;
        }

        /** `extract.tail_level_db`: 切り出した音の終わり（フェードの前の 20 ms）の大きさ ÷ ピーク（dB）。 */
        double tailLevelDb (const std::vector<double>& a, int sr)
        {
            const Index n1 = static_cast<Index> (0.03 * sr), n0 = static_cast<Index> (0.01 * sr), size = static_cast<Index> (a.size());
            if (size < n1 + 8)
                return 0.0;
            std::vector<double> squares (static_cast<size_t> (n1 - n0));
            for (Index i = 0; i < n1 - n0; ++i)
                squares[static_cast<size_t> (i)] = a[static_cast<size_t> (size - n1 + i)] * a[static_cast<size_t> (size - n1 + i)];
            const double mean = pairwiseSum (squares.data(), n1 - n0) / static_cast<double> (n1 - n0);
            return 20.0 * std::log10 (std::sqrt (mean) / (peakOf (a.data(), size) + 1e-12) + 1e-12);
        }

        /** 頭の `length` 個に Hann 窓（`numpy.hanning`）を掛けて、振幅スペクトルを返す。 */
        std::vector<double> windowedMagnitude (const std::vector<double>& a, Index length)
        {
            std::vector<double> frame (static_cast<size_t> (length));
            for (Index i = 0; i < length; ++i)
            {
                const double w = length > 1 ? 0.5 + 0.5 * std::cos (pi * static_cast<double> (1 - length + 2 * i) / static_cast<double> (length - 1)) : 1.0;
                frame[static_cast<size_t> (i)] = a[static_cast<size_t> (i)] * w;
            }
            const auto spectrum = realFft (frame);
            std::vector<double> mag (spectrum.size());
            for (size_t k = 0; k < spectrum.size(); ++k)
                mag[k] = std::hypot (spectrum[k].real(), spectrum[k].imag());
            return mag;
        }
    }

    double maxSegmentSeconds (int cls) noexcept
    {
        switch (cls)
        {
            case tom: return 2.0;
            case cymbal: return 4.0; // シンバルは余韻が長い
            default: return 1.5;
        }
    }

    std::vector<Hit> refineOnsets (const std::vector<PartAudio>& parts, int sampleRate, const std::vector<Hit>& hits, std::vector<bool>* aligned)
    {
        auto out = hits;
        if (aligned != nullptr)
            aligned->assign (hits.size(), false);
        const auto byClass = indicesByClass (hits);
        for (int cls = 0; cls < numCoarseClasses; ++cls)
        {
            const auto& idx = byClass[static_cast<size_t> (cls)];
            const auto* x = audioFor (parts, cls);
            if (x == nullptr || idx.empty())
                continue;
            if (idx.size() < 4) // ひな形を作れないので、1 打ごとに立ち上がりを探す
            {
                for (int i : idx)
                    if (const auto t = refineOnsetSingle (*x, sampleRate, hits[static_cast<size_t> (i)].time, 0.02))
                        out[static_cast<size_t> (i)].time = *t;
                continue;
            }
            std::vector<double> times;
            for (int i : idx)
                times.push_back (hits[static_cast<size_t> (i)].time);
            const auto alignedInClass = refineClass (*x, sampleRate, times);
            for (size_t j = 0; j < idx.size(); ++j)
            {
                out[static_cast<size_t> (idx[j])].time = times[j];
                if (aligned != nullptr && j < alignedInClass.size())
                    (*aligned)[static_cast<size_t> (idx[j])] = alignedInClass[j] != 0;
            }
        }
        return out;
    }

    std::vector<std::optional<double>> ownLevels (const std::vector<PartAudio>& parts, int sampleRate, const std::vector<Hit>& hits)
    {
        std::vector<std::optional<double>> out (hits.size());
        auto byClass = indicesByClass (hits);
        for (int cls = 0; cls < numCoarseClasses; ++cls)
        {
            auto& idx = byClass[static_cast<size_t> (cls)];
            const auto* x = audioFor (parts, cls);
            if (x == nullptr)
                continue;
            std::stable_sort (idx.begin(), idx.end(), [&] (int a, int b) { return hits[static_cast<size_t> (a)].time < hits[static_cast<size_t> (b)].time; });
            const double limit = maxSegmentSeconds (cls);
            for (size_t k = 0; k < idx.size(); ++k)
            {
                const double t = hits[static_cast<size_t> (idx[k])].time;
                const double nextT = k + 1 < idx.size() ? hits[static_cast<size_t> (idx[k + 1])].time : t + limit;
                const Index start = static_cast<Index> (roundHalfEven (t * sampleRate));
                const Index end = std::min (start + static_cast<Index> (std::min (nextT - t, limit) * sampleRate), static_cast<Index> (x->size()));
                if (start >= 0 && end - start >= static_cast<Index> (0.005 * sampleRate))
                    out[static_cast<size_t> (idx[k])] = 20.0 * std::log10 (peakOf (x->data() + start, end - start) + 1e-9);
            }
        }
        return out;
    }

    std::vector<bool> silentHits (const std::vector<Hit>& hits, const std::vector<std::optional<double>>& levelsDb, double floorDb)
    {
        std::vector<bool> out (hits.size(), false);
        const auto byClass = indicesByClass (hits);
        for (const auto& idx : byClass)
        {
            std::vector<double> values;
            for (int i : idx)
                if (levelsDb[static_cast<size_t> (i)])
                    values.push_back (*levelsDb[static_cast<size_t> (i)]);
            if (values.empty())
            {
                for (int i : idx)
                    out[static_cast<size_t> (i)] = true;
                continue;
            }
            const double ref = percentile (values, 95.0); // その種類の大きい打
            for (int i : idx)
                out[static_cast<size_t> (i)] = ! levelsDb[static_cast<size_t> (i)] || *levelsDb[static_cast<size_t> (i)] < ref + floorDb;
        }
        return out;
    }

    std::vector<Segment> cutSegments (const std::vector<PartAudio>& parts, int sampleRate, const std::vector<Hit>& hits,
                                      const std::vector<std::optional<double>>& confidence)
    {
        constexpr double preSec = 0.1, postSec = 0.15, fadeOutSec = 0.01;
        std::map<std::pair<int, double>, std::optional<double>> confidenceByHit; // 同じ種類・同じ時刻の打は、後のものが残る（Python の辞書と同じ）
        for (size_t i = 0; i < hits.size() && i < confidence.size(); ++i)
            confidenceByHit[{ hits[i].cls, hits[i].time }] = confidence[i];

        std::vector<Segment> segments;
        const Index sr = sampleRate;
        for (const auto& part : parts)
        {
            const auto& x = *part.audio;
            std::vector<double> own; // この種類の打の時刻（時刻の順）
            for (const auto& h : hits)
                if (h.cls == part.cls)
                    own.push_back (h.time);
            std::stable_sort (own.begin(), own.end());
            const double maxLen = maxSegmentSeconds (part.cls);
            const double duration = static_cast<double> (x.size()) / sampleRate;
            // 前 0.1 秒以内と後 0.15 秒以内に同じ種類の打が無いものだけ（`select_isolated_hits`）。音の終わりも「次の打」と同じに扱い、
            // 終わりまで 0.15 秒未満の打は選ばない（途中で終わった音を、キットの音にしない）。それで 1 つも残らないときだけ、その打も使う
            const auto isolated = [&] (size_t i, bool untilEnd)
            {
                const double prevT = i > 0 ? own[i - 1] : -infinity, nextT = i + 1 < own.size() ? own[i + 1] : infinity;
                if (own[i] - prevT < preSec || nextT - own[i] < postSec)
                    return false;
                return ! (untilEnd && duration - own[i] < postSec);
            };
            bool untilEnd = false;
            for (size_t i = 0; i < own.size() && ! untilEnd; ++i)
                untilEnd = isolated (i, true);
            for (size_t i = 0; i < own.size(); ++i)
            {
                if (! isolated (i, untilEnd))
                    continue;
                const double nextT = i + 1 < own.size() ? own[i + 1] : infinity;
                const double available = nextT - own[i];
                const Index start = static_cast<Index> (roundHalfEven ((own[i] - sampleLeadSec) * sampleRate)); // 負なら、音の頭より前から（その分は無音）
                const Index length = static_cast<Index> (std::min (available - sampleLeadSec, maxLen) * sampleRate);
                const Index end = std::min (start + length, static_cast<Index> (x.size()));
                if (end - start < static_cast<Index> (0.01 * sampleRate))
                    continue;
                Segment seg;
                seg.cls = part.cls;
                seg.time = own[i];
                // 打点が頭から `sampleLeadSec` 以内でも、立ち上がりが他の音と同じ位置に来るように、足りない分を無音で埋める
                seg.audio.assign (static_cast<size_t> (std::max (-start, Index (0))), 0.0);
                seg.audio.insert (seg.audio.end(), x.begin() + std::max (start, Index (0)), x.begin() + end);
                const int nIn = std::max (static_cast<int> (0.001 * static_cast<double> (sr)), 1);
                const auto fadeIn = linspace (0.0, 1.0, nIn);
                for (int n = 0; n < nIn; ++n)
                    seg.audio[static_cast<size_t> (n)] *= fadeIn[static_cast<size_t> (n)];
                const int nOut = static_cast<int> (std::min (static_cast<Index> (fadeOutSec * static_cast<double> (sr)), end - start));
                const auto fadeOut = linspace (1.0, 0.0, nOut);
                for (int n = 0; n < nOut; ++n)
                    seg.audio[seg.audio.size() - static_cast<size_t> (nOut) + static_cast<size_t> (n)] *= fadeOut[static_cast<size_t> (n)];
                seg.peakDb = 20.0 * std::log10 (peakOf (seg.audio.data(), end - start) + 1e-9);
                const auto found = confidenceByHit.find ({ seg.cls, seg.time });
                if (found != confidenceByHit.end())
                    seg.confidence = found->second;
                segments.push_back (std::move (seg));
            }
        }
        return segments;
    }

    std::vector<Segment> alignedSegments (std::vector<Segment> segments, const std::vector<Hit>& hits, const std::vector<bool>& aligned)
    {
        std::map<std::pair<int, double>, bool> alignedByHit; // 同じ種類・同じ時刻の打は、後のものが残る（Python の辞書と同じ）
        for (size_t i = 0; i < hits.size() && i < aligned.size(); ++i)
            alignedByHit[{ hits[i].cls, hits[i].time }] = aligned[i];
        const auto isAligned = [&] (const Segment& seg)
        {
            const auto found = alignedByHit.find ({ seg.cls, seg.time });
            return found == alignedByHit.end() || found->second;
        };
        std::array<bool, numCoarseClasses> anyAligned {};
        for (const auto& seg : segments)
            if (isAligned (seg))
                anyAligned[static_cast<size_t> (seg.cls)] = true;
        // 合わせた打の区間が 1 つも無い種類（打が 4 つ未満など）は、外さない
        segments.erase (std::remove_if (segments.begin(), segments.end(),
                                        [&] (const Segment& seg) { return anyAligned[static_cast<size_t> (seg.cls)] && ! isAligned (seg); }),
                        segments.end());
        return segments;
    }

    Features segmentFeatures (const std::vector<double>& a, int sampleRate)
    {
        const Index size = static_cast<Index> (a.size());
        const double sr = sampleRate;
        const double peak = peakOf (a.data(), size) + 1e-9;

        // 減衰時間: 5 ms 窓の RMS が最大から 20 dB 下がるまで
        const Index win = std::max (static_cast<int> (0.005 * sr), 1);
        const Index numWindows = size / win;
        double decay = static_cast<double> (size) / sr;
        if (numWindows >= 1)
        {
            std::vector<double> envDb (static_cast<size_t> (numWindows)), squares (static_cast<size_t> (win));
            for (Index r = 0; r < numWindows; ++r)
            {
                for (Index i = 0; i < win; ++i)
                    squares[static_cast<size_t> (i)] = a[static_cast<size_t> (r * win + i)] * a[static_cast<size_t> (r * win + i)];
                envDb[static_cast<size_t> (r)] = 20.0 * std::log10 (std::sqrt (pairwiseSum (squares.data(), win) / static_cast<double> (win) + 1e-12));
            }
            const Index iMax = std::max_element (envDb.begin(), envDb.end()) - envDb.begin();
            for (Index r = iMax; r < numWindows; ++r)
                if (envDb[static_cast<size_t> (r)] < envDb[static_cast<size_t> (iMax)] - 20.0)
                {
                    decay = static_cast<double> (r * win) / sr;
                    break;
                }
        }

        // スペクトル重心: 最初の 30 ms
        const Index headLength = std::min (static_cast<Index> (std::max (static_cast<int> (0.03 * sr), 64)), size);
        auto spec = windowedMagnitude (a, headLength);
        const double headStep = 1.0 / (static_cast<double> (headLength) * (1.0 / sr)); // numpy.fft.rfftfreq (n, 1/sr) の刻み
        std::vector<double> weighted (spec.size());
        for (size_t k = 0; k < spec.size(); ++k)
            weighted[k] = (static_cast<double> (k) * headStep) * spec[k];
        const double centroid = pairwiseSum (weighted.data(), static_cast<Index> (weighted.size())) / (pairwiseSum (spec.data(), static_cast<Index> (spec.size())) + 1e-12) + 1.0;

        // 帯域のエネルギー: 最初の 60 ms（低 <150 Hz、中 150〜2 kHz、高 >5 kHz）
        const Index bodyLength = std::min (static_cast<Index> (std::max (static_cast<int> (0.06 * sr), 128)), size);
        auto power = windowedMagnitude (a, bodyLength);
        for (auto& v : power)
            v = v * v;
        const double bodyStep = 1.0 / (static_cast<double> (bodyLength) * (1.0 / sr));
        const double bandEdges[3][2] = { { 20.0, 150.0 }, { 150.0, 2000.0 }, { 5000.0, sr / 2 } };
        Features out {};
        out[0] = 20.0 * std::log10 (peak);
        out[1] = std::log10 (decay + 1e-3);
        out[2] = std::log (centroid);
        for (int b = 0; b < 3; ++b)
        {
            Index first = -1, last = -1;
            for (size_t k = 0; k < power.size(); ++k)
            {
                const double f = static_cast<double> (k) * bodyStep;
                if (f >= bandEdges[b][0] && f < bandEdges[b][1])
                {
                    if (first < 0)
                        first = static_cast<Index> (k);
                    last = static_cast<Index> (k);
                }
            }
            out[static_cast<size_t> (3 + b)] = first >= 0 ? 10.0 * std::log10 (pairwiseSum (power.data() + first, last - first + 1) / static_cast<double> (last - first + 1) + 1e-12) : -120.0;
        }
        return out;
    }

    Kit buildKitByLevel (const std::vector<Segment>& segments, int sampleRate, int samplesPerClass, double minConfidence)
    {
        Kit kit;
        kit.sampleRate = sampleRate;
        for (int cls = 0; cls < numCoarseClasses; ++cls)
        {
            // 分離の確からしさの低い打は、候補から外す（`confident_segments`。下限は minConfidence と、その種類の中央値の小さい方）
            std::vector<const Segment*> segs;
            std::vector<double> known;
            for (const auto& s : segments)
                if (s.cls == cls)
                {
                    segs.push_back (&s);
                    if (s.confidence)
                        known.push_back (*s.confidence);
                }
            if (! known.empty() && minConfidence > 0)
            {
                const double threshold = std::min (minConfidence, medianOf (known));
                segs.erase (std::remove_if (segs.begin(), segs.end(), [&] (const Segment* s) { return s->confidence && *s->confidence < threshold; }), segs.end());
            }
            if (segs.empty())
                continue;

            const size_t n = segs.size();
            std::vector<Features> feats (n);
            for (size_t i = 0; i < n; ++i)
                feats[i] = segmentFeatures (segs[i]->audio, sampleRate);

            std::vector<size_t> chosen;
            if (samplesPerClass > 0 && static_cast<size_t> (samplesPerClass) < n)
            {
                // 音量によらない特徴（減衰、明るさ、帯域の配分）を、中央値と標準偏差でそろえる
                constexpr int numTimbre = 5;
                std::vector<std::array<double, numTimbre>> z (n);
                for (size_t i = 0; i < n; ++i)
                    z[i] = { feats[i][1], feats[i][2], feats[i][3] - feats[i][0], feats[i][4] - feats[i][0], feats[i][5] - feats[i][0] };
                std::vector<double> column (n);
                for (int c = 0; c < numTimbre; ++c)
                {
                    double sum = 0.0;
                    for (size_t i = 0; i < n; ++i)
                        sum += z[i][static_cast<size_t> (c)];
                    const double mean = sum / static_cast<double> (n);
                    double sumSq = 0.0;
                    for (size_t i = 0; i < n; ++i)
                    {
                        const double d = z[i][static_cast<size_t> (c)] - mean;
                        sumSq += d * d;
                        column[i] = z[i][static_cast<size_t> (c)];
                    }
                    const double spread = std::sqrt (sumSq / static_cast<double> (n));
                    const double median = medianOf (column);
                    for (size_t i = 0; i < n; ++i)
                        z[i][static_cast<size_t> (c)] = (z[i][static_cast<size_t> (c)] - median) / (spread + 1e-3);
                }
                std::vector<char> whole (n);
                for (size_t i = 0; i < n; ++i)
                    whole[i] = tailLevelDb (segs[i]->audio, sampleRate) < tailCutDb; // 余韻の途中で切れていない音

                // 音量の順に同じ数ずつの区分に分け（`numpy.array_split`）、各区分で、音色がその区分の中央に最も近い音を選ぶ
                std::vector<size_t> order (n);
                std::iota (order.begin(), order.end(), size_t (0));
                std::stable_sort (order.begin(), order.end(), [&] (size_t a, size_t b) { return feats[a][0] < feats[b][0]; });
                const size_t numGroups = static_cast<size_t> (samplesPerClass), each = n / numGroups, extras = n % numGroups;
                size_t begin = 0;
                for (size_t g = 0; g < numGroups; ++g)
                {
                    const size_t groupSize = each + (g < extras ? 1 : 0);
                    const auto first = order.begin() + static_cast<Index> (begin), last = first + static_cast<Index> (groupSize);
                    begin += groupSize;
                    const bool anyWhole = std::any_of (first, last, [&] (size_t i) { return whole[i] != 0; });
                    // 切れた音しか無い区分では、最も長い音の中から選ぶ（切れた音の長さは、次の同じ種類の打までの間隔。短い音を選ぶと、
                    // 間隔の長い打で、余韻が途中で消える）。次の打で止めない種類（シンバル）は、区分の全部から（長い音は、次の打の音と
                    // 重なって、余韻が積み重なる）
                    const bool onlyLongest = ! anyWhole && chokesAtNextHit (cls);
                    size_t longest = 0;
                    if (onlyLongest)
                        for (auto it = first; it != last; ++it)
                            longest = std::max (longest, segs[*it]->audio.size());
                    std::array<double, numTimbre> center {};
                    std::vector<double> values (groupSize);
                    for (int c = 0; c < numTimbre; ++c)
                    {
                        std::transform (first, last, values.begin(), [&] (size_t i) { return z[i][static_cast<size_t> (c)]; });
                        center[static_cast<size_t> (c)] = medianOf (values);
                    }
                    std::vector<size_t> candidates;
                    std::vector<double> distances;
                    for (auto it = first; it != last; ++it)
                    {
                        if (anyWhole ? ! whole[*it] : (onlyLongest && segs[*it]->audio.size() != longest))
                            continue;
                        double d = 0.0;
                        for (int c = 0; c < numTimbre; ++c)
                        {
                            const double diff = z[*it][static_cast<size_t> (c)] - center[static_cast<size_t> (c)];
                            d += diff * diff;
                        }
                        candidates.push_back (*it);
                        distances.push_back (d);
                    }
                    // 距離がほぼ同じ音は、先の方（音量の小さい方）を選ぶ（2 個の区分では、どちらも中央から同じ距離になる。丸めの誤差で選びを変えない）
                    const double limit = *std::min_element (distances.begin(), distances.end()) * (1.0 + kitTieTolerance) + 1e-12;
                    for (size_t k = 0; k < candidates.size(); ++k)
                        if (distances[k] <= limit)
                        {
                            chosen.push_back (candidates[k]);
                            break;
                        }
                }
            }
            else // 打が少なければ全部
            {
                chosen.resize (n);
                std::iota (chosen.begin(), chosen.end(), size_t (0));
            }
            std::stable_sort (chosen.begin(), chosen.end(), [&] (size_t a, size_t b) { return feats[a][0] < feats[b][0]; });

            KitPart part;
            part.cls = cls;
            for (size_t i : chosen)
                part.samples.push_back ({ segs[i]->audio, segs[i]->time, feats[i][0], feats[i], segs[i]->confidence });
            for (int c = 0; c < numSegmentFeatures; ++c)
            {
                double sum = 0.0;
                for (size_t i = 0; i < n; ++i)
                    sum += feats[i][static_cast<size_t> (c)];
                const double mean = sum / static_cast<double> (n);
                double sumSq = 0.0;
                for (size_t i = 0; i < n; ++i)
                {
                    const double d = feats[i][static_cast<size_t> (c)] - mean;
                    sumSq += d * d;
                }
                part.featureMean[static_cast<size_t> (c)] = mean;
                part.featureStd[static_cast<size_t> (c)] = std::sqrt (sumSq / static_cast<double> (n)) + 1e-3;
            }
            kit.parts.push_back (std::move (part));
        }
        return kit;
    }

    std::pair<double, double> levelRangeFor (const std::vector<double>& levelsDb)
    {
        if (levelsDb.empty())
            return { -velocityRangeDb, 0.0 };
        const auto [lo, hi] = std::minmax_element (levelsDb.begin(), levelsDb.end());
        return { std::min (*lo, *hi - velocityRangeDb), *hi };
    }

    int velocityForLevel (double levelDb, std::pair<double, double> levelRange) noexcept
    {
        const double position = std::min (std::max ((levelDb - levelRange.first) / std::max (levelRange.second - levelRange.first, 1e-6), 0.0), 1.0);
        return static_cast<int> (roundHalfEven (1 + 126 * position));
    }
}
