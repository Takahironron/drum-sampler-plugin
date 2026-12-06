#include "Nmfd.h"

#include "Fft.h"
#include "NumpyRandom.h"
#include "Parallel.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstddef>

#if defined(_MSC_VER)
 #define DRUM_RESTRICT __restrict
#else
 #define DRUM_RESTRICT __restrict__
#endif

namespace drum::analysis
{
    namespace
    {
        constexpr double pi = 3.14159265358979323846;
        constexpr double eps = 1e-10;
        constexpr int ratioBlock = 256; // 近似と比（R = V ÷ 近似）を計算するときの、フレームのまとまり
        constexpr int gramBlock = 32; // 活性とひな形の更新の分子を計算するときの、フレームのまとまり（4 の倍数）
        constexpr int synthChunk = 16; // 逆変換を並べて計算するフレームの数

        using Clock = std::chrono::steady_clock;

        double elapsedMs (Clock::time_point since)
        {
            return std::chrono::duration<double, std::milli> (Clock::now() - since).count();
        }

        /** Python の `int (round (v))`（ちょうど半分は偶数へ）。 */
        int roundToInt (double v) noexcept { return static_cast<int> (std::nearbyint (v)); }

        /** `numpy.median`（偶数個なら中央の 2 つの平均）。`v` は並べ替える。 */
        double medianOf (std::vector<double>& v)
        {
            const auto mid = v.begin() + static_cast<std::ptrdiff_t> (v.size() / 2);
            std::nth_element (v.begin(), mid, v.end());
            if (v.size() % 2 == 1)
                return *mid;
            return (*std::max_element (v.begin(), mid) + *mid) / 2.0;
        }

        /** `nmfd.spectral_prior`: 種類ごとの帯域の重み（0.05〜1）。 */
        double spectralPrior (int cls, double f) noexcept
        {
            const auto sq = [] (double v) { return v * v; };
            double w = 1.0;
            switch (cls)
            {
                case kick:   w = 1.0 / (1.0 + sq (f / 250.0)); break;
                case snare:  w = 1.0 / (1.0 + sq (f / 6000.0)) * (1.0 - 1.0 / (1.0 + sq (f / 120.0))); break;
                case tom:    w = 1.0 / (1.0 + sq (f / 1500.0)) * (1.0 - 1.0 / (1.0 + sq (f / 60.0))); break;
                case hihat:  w = 1.0 - 1.0 / (1.0 + sq (f / 3000.0)); break;
                case cymbal: w = 1.0 - 1.0 / (1.0 + sq (f / 1500.0)); break;
                default: break;
            }
            return std::min (std::max (w, 0.05), 1.0);
        }

        /** `scipy.signal.stft (x, nperseg=n, noverlap=n − hop, window="hann", padded=True, boundary="zeros")` の 1 フレーム分。 */
        struct Stft
        {
            Stft (int fftSize, int hopSize, long long samples)
                : n (fftSize), hop (hopSize), bins (fftSize / 2 + 1), numSamples (samples), fft (fftSize), window (static_cast<size_t> (fftSize))
            {
                const long long extended = samples + 2LL * (n / 2);
                long long pad = (-(extended - n)) % hop;
                if (pad < 0)
                    pad += hop;
                pad %= n;
                numFrames = static_cast<int> ((extended + pad - (n - hop)) / hop);
                // scipy の周期的な Hann 窓: 0.5 + 0.5·cos (linspace (−π, π, n + 1)) の頭の n 個
                const double step = (pi - (-pi)) / n;
                windowSum = 0.0;
                for (int i = 0; i < n; ++i)
                {
                    window[static_cast<size_t> (i)] = 0.5 + 0.5 * std::cos (i * step + (-pi));
                    windowSum += window[static_cast<size_t> (i)];
                }
                scale = std::sqrt (1.0 / (windowSum * windowSum));
            }

            /** フレーム `t` の複素スペクトルを `work[0 … bins)` に入れる（`work` の長さは n）。 */
            void forward (const double* x, int t, std::complex<double>* work) const noexcept
            {
                const long long start = static_cast<long long> (t) * hop - n / 2;
                for (int i = 0; i < n; ++i)
                {
                    const long long j = start + i;
                    work[i] = { (j >= 0 && j < numSamples) ? window[static_cast<size_t> (i)] * x[j] : 0.0, 0.0 };
                }
                fft.forward (work);
                for (int k = 0; k < bins; ++k)
                    work[k] *= scale;
            }

            int n, hop, bins;
            long long numSamples;
            int numFrames = 0;
            Fft fft;
            std::vector<double> window;
            double windowSum = 0.0, scale = 1.0;
        };

        struct Window
        {
            int lo, onset, hi;
        };

        class Factorizer
        {
        public:
            Factorizer (const std::vector<double>& xIn, int sr, const std::vector<Hit>& hitsIn, const NmfdConfig& c,
                        const std::vector<int>& partsIn, int numThreads)
                : x (xIn), sampleRate (sr), hits (hitsIn), cfg (c), parts (partsIn), threads (numThreads),
                  stft (c.fftSize, c.hop, static_cast<long long> (xIn.size())),
                  F (c.fftSize / 2 + 1), T (stft.numFrames), L (c.templateFrames), numDrums (static_cast<int> (partsIn.size())),
                  K (numDrums + (c.residual ? 1 : 0)), J (K * L)
            {
            }

            int numFrames() const noexcept { return T; }

            /** V = |STFT|^power + 1e-8（[F][T]）。 */
            void computeSpectrogram()
            {
                V.assign (static_cast<size_t> (F) * static_cast<size_t> (T), 0.0);
                const int chunk = 64, numChunks = (T + chunk - 1) / chunk;
                parallelFor (numChunks, threads, [&] (int c)
                {
                    std::vector<std::complex<double>> work (static_cast<size_t> (stft.n));
                    std::vector<double> mag (static_cast<size_t> (chunk) * static_cast<size_t> (F));
                    const int t0 = c * chunk, t1 = std::min (t0 + chunk, T);
                    for (int t = t0; t < t1; ++t)
                    {
                        stft.forward (x.data(), t, work.data());
                        double* m = mag.data() + static_cast<size_t> (t - t0) * static_cast<size_t> (F);
                        for (int f = 0; f < F; ++f)
                        {
                            double a = std::hypot (work[static_cast<size_t> (f)].real(), work[static_cast<size_t> (f)].imag());
                            if (cfg.power != 1.0)
                                a = std::pow (a, cfg.power);
                            m[f] = a + 1e-8;
                        }
                    }
                    for (int f = 0; f < F; ++f)
                    {
                        double* row = rowV (f);
                        for (int t = t0; t < t1; ++t)
                            row[t] = mag[static_cast<size_t> (t - t0) * static_cast<size_t> (F) + static_cast<size_t> (f)];
                    }
                });
            }

            /** `nmfd.initialize` と、`_factorize` のマスクの用意。 */
            void initialize()
            {
                const double frameRate = static_cast<double> (sampleRate) / cfg.hop;
                std::vector<double> meanV (static_cast<size_t> (F));
                double sumV = 0.0;
                for (int f = 0; f < F; ++f)
                {
                    const double* row = rowV (f);
                    double s = 0.0;
                    for (int t = 0; t < T; ++t)
                        s += row[t];
                    meanV[static_cast<size_t> (f)] = s / T;
                    sumV += s;
                }

                W.assign (static_cast<size_t> (F) * static_cast<size_t> (J), 1e-3);
                H.assign (static_cast<size_t> (K) * static_cast<size_t> (L + T), 0.0);
                for (int k = 0; k < K; ++k)
                    std::fill (rowH (k), rowH (k) + T, cfg.offOnset);

                // 種類ごとの窓 (始まり, 打点, 終わり)。活性は窓の中だけ許す（`nmfd.onset_windows` の "to_next"）
                windows.clear();
                for (int cls : parts)
                {
                    std::vector<int> frames;
                    for (const auto& h : hits)
                        if (h.cls == cls && h.time * frameRate >= 0.0 && h.time * frameRate < T)
                            frames.push_back (roundToInt (h.time * frameRate));
                    std::sort (frames.begin(), frames.end());
                    frames.erase (std::unique (frames.begin(), frames.end()), frames.end());
                    std::vector<Window> wins;
                    for (size_t i = 0; i < frames.size(); ++i)
                    {
                        const int fr = frames[i];
                        const int lo = std::max (fr - cfg.onsetHalfwidth, 0);
                        int hi = std::min (fr + std::max (static_cast<int> (cfg.maxWindowSec[static_cast<size_t> (cls)] * frameRate), cfg.onsetHalfwidth) + 1, T);
                        if (i + 1 < frames.size())
                            hi = std::min (hi, std::max (frames[i + 1] - cfg.onsetHalfwidth, fr + 1));
                        wins.push_back ({ lo, fr, hi });
                    }
                    windows.push_back (std::move (wins));
                }

                const std::vector<double> ramp = [this]
                {
                    std::vector<double> v (static_cast<size_t> (L)); // numpy.linspace (1.0, 0.2, L)
                    const double step = L > 1 ? (0.2 - 1.0) / (L - 1) : 0.0;
                    for (int i = 0; i < L; ++i)
                        v[static_cast<size_t> (i)] = i * step + 1.0;
                    if (L > 1)
                        v.back() = 0.2;
                    return v;
                }();

                for (int k = 0; k < numDrums; ++k)
                {
                    const int cls = parts[static_cast<size_t> (k)];
                    double* h = rowH (k);
                    for (const auto& w : windows[static_cast<size_t> (k)])
                    {
                        // 窓の頭から立ち上がり（3 フレーム）まで 1、その後は指数で下げる（形は初期値。後は更新が決める）
                        const int n = w.hi - w.lo;
                        for (int i = 0; i < n; ++i)
                        {
                            const int m = std::max (i - (w.onset - w.lo) - 3, 0);
                            const double shape = std::exp ((-3.0 * m) / std::max (n, 1));
                            h[w.lo + i] = std::max (h[w.lo + i], shape);
                        }
                    }

                    // ひな形: 他の種類と同時（±30 ms）でない打があればそれだけから、打点直後のパッチの中央値で作る
                    std::vector<double> own;
                    for (const auto& hit : hits)
                        if (hit.cls == cls && hit.time * frameRate >= 0.0 && hit.time * frameRate < T)
                            own.push_back (hit.time);
                    std::sort (own.begin(), own.end());
                    own.erase (std::unique (own.begin(), own.end()), own.end());
                    std::vector<double> isolated;
                    for (double t : own)
                    {
                        bool alone = true;
                        for (const auto& other : hits)
                            if (other.cls != cls && std::abs (other.time - t) <= 0.03)
                            {
                                alone = false;
                                break;
                            }
                        if (alone)
                            isolated.push_back (t);
                    }
                    const auto& use = isolated.size() >= 3 ? isolated : own;
                    std::vector<int> patchFrames;
                    for (double t : use)
                    {
                        const int fr = roundToInt (t * frameRate);
                        if (fr + L <= T)
                            patchFrames.push_back (fr);
                    }

                    if (! patchFrames.empty())
                    {
                        const int rowsPerTask = 16, numTasks = (F + rowsPerTask - 1) / rowsPerTask;
                        parallelFor (numTasks, threads, [&] (int task)
                        {
                            std::vector<double> values (patchFrames.size());
                            for (int f = task * rowsPerTask; f < std::min ((task + 1) * rowsPerTask, F); ++f)
                            {
                                const double* row = rowV (f);
                                double* w = rowW (f) + k * L;
                                for (int tau = 0; tau < L; ++tau)
                                {
                                    for (size_t p = 0; p < patchFrames.size(); ++p)
                                        values[p] = row[patchFrames[p] + tau];
                                    w[tau] = medianOf (values) + 1e-6;
                                }
                            }
                        });
                    }
                    else // その種類の打が無ければ、平均的な形で薄く初期化
                    {
                        for (int f = 0; f < F; ++f)
                            for (int tau = 0; tau < L; ++tau)
                                rowW (f)[k * L + tau] = meanV[static_cast<size_t> (f)] * ramp[static_cast<size_t> (tau)] * 0.1 + 1e-6;
                    }
                    for (int f = 0; f < F; ++f)
                    {
                        const double prior = spectralPrior (cls, frequency (f));
                        for (int tau = 0; tau < L; ++tau)
                            rowW (f)[k * L + tau] *= prior;
                    }
                }

                if (cfg.residual)
                {
                    NumpyRandom rng (0);
                    double* h = rowH (K - 1);
                    for (int t = 0; t < T; ++t)
                        h[t] = 0.1 * rng.uniform (0.5, 1.5);
                    for (int f = 0; f < F; ++f)
                        for (int tau = 0; tau < L; ++tau)
                            rowW (f)[(K - 1) * L + tau] = meanV[static_cast<size_t> (f)] * 1.0 / L + 1e-6;
                }

                normalizeTemplates(); // 各ひな形の和を 1 に。大きさは活性に持たせる
                const double hScale = sumV / (static_cast<double> (K) * std::max (T, 1));
                for (int k = 0; k < K; ++k)
                    for (int t = 0; t < T; ++t)
                        rowH (k)[t] *= hScale;

                // 活性のマスク: 窓の中は 1（自由）、外は offOnset。残差は縛らない
                hMask.assign (static_cast<size_t> (K) * static_cast<size_t> (T), 1.0);
                for (int k = 0; k < numDrums; ++k)
                {
                    double* m = hMask.data() + static_cast<size_t> (k) * static_cast<size_t> (T);
                    std::fill (m, m + T, cfg.offOnset);
                    for (const auto& w : windows[static_cast<size_t> (k)])
                        std::fill (m + w.lo, m + w.hi, 1.0);
                }

                // ひな形に持たせない低域（ハイハットとシンバル）
                wMask.clear();
                bool anyLowCut = false;
                for (int cls : parts)
                    anyLowCut = anyLowCut || cfg.templateLowCutHz[static_cast<size_t> (cls)] > 0.0;
                if (anyLowCut)
                {
                    wMask.assign (static_cast<size_t> (K) * static_cast<size_t> (F), 1.0);
                    for (int k = 0; k < numDrums; ++k)
                    {
                        const double cut = cfg.templateLowCutHz[static_cast<size_t> (parts[static_cast<size_t> (k)])];
                        if (cut > 0.0)
                            for (int f = 0; f < F; ++f)
                                if (frequency (f) < cut)
                                    wMask[static_cast<size_t> (k) * static_cast<size_t> (F) + static_cast<size_t> (f)] = 0.0;
                    }
                    applyTemplateMask();
                    normalizeTemplates();
                }
            }

            /** KL ダイバージェンスの乗法更新（`nmfd.update`）を `cfg.iterations` 回。止められたら false。 */
            bool iterate (const Progress& progress, double progressFrom, double progressTo)
            {
                R.assign (static_cast<size_t> (F) * static_cast<size_t> (T), 0.0);
                std::vector<double> G (static_cast<size_t> (T) * static_cast<size_t> (J));
                std::vector<double> numW (static_cast<size_t> (F) * static_cast<size_t> (J));
                std::vector<double> colsum (static_cast<size_t> (J)), denH (static_cast<size_t> (L) + 1), denW (static_cast<size_t> (J));
                const bool penalize = cfg.residual && cfg.residualPenalty > 0.0;

                for (int it = 0; it < cfg.iterations; ++it)
                {
                    if (progress && ! progress (progressFrom + (progressTo - progressFrom) * it / cfg.iterations))
                        return false;

                    // 活性の更新: numH[k][t] = Σ_τ Σ_f W[k][f][τ]·R[f][t + τ]、denH[k][t] = Σ_τ Σ_f W[k][f][τ]
                    computeRatio();
                    computeGram (G);
                    std::fill (colsum.begin(), colsum.end(), 0.0);
                    for (int f = 0; f < F; ++f)
                    {
                        const double* w = rowW (f);
                        for (int j = 0; j < J; ++j)
                            colsum[static_cast<size_t> (j)] += w[j];
                    }
                    for (int k = 0; k < K; ++k)
                    {
                        denH[0] = 0.0;
                        for (int tau = 0; tau < L; ++tau)
                            denH[static_cast<size_t> (tau) + 1] = denH[static_cast<size_t> (tau)] + colsum[static_cast<size_t> (k * L + tau)];
                        double* h = rowH (k);
                        const double* mask = hMask.data() + static_cast<size_t> (k) * static_cast<size_t> (T);
                        for (int t = 0; t < T; ++t)
                        {
                            const int count = std::min (L, T - t);
                            double num = 0.0;
                            for (int tau = 0; tau < count; ++tau)
                                num += G[static_cast<size_t> (t + tau) * static_cast<size_t> (J) + static_cast<size_t> (k * L + tau)];
                            double den = denH[static_cast<size_t> (count)];
                            if (penalize && k >= numDrums)
                                den *= 1.0 + cfg.residualPenalty;
                            h[t] = h[t] * (num / (den + eps));
                            h[t] = h[t] * mask[t];
                        }
                    }

                    // ひな形の更新: numW[k][f][τ] = Σ_t R[f][t + τ]·H[k][t]、denW[k][τ] = Σ_t H[k][t]（t + τ < T）
                    computeRatio();
                    accumulateTemplateNumerator (numW);
                    for (int k = 0; k < K; ++k)
                    {
                        const double* h = rowH (k);
                        std::vector<double> prefix (static_cast<size_t> (T) + 1, 0.0);
                        for (int t = 0; t < T; ++t)
                            prefix[static_cast<size_t> (t) + 1] = prefix[static_cast<size_t> (t)] + h[t];
                        for (int tau = 0; tau < L; ++tau)
                            denW[static_cast<size_t> (k * L + tau)] = prefix[static_cast<size_t> (std::max (T - tau, 0))] + eps;
                    }
                    for (int f = 0; f < F; ++f)
                    {
                        double* w = rowW (f);
                        const double* nw = numW.data() + static_cast<size_t> (f) * static_cast<size_t> (J);
                        for (int j = 0; j < J; ++j)
                            w[j] = std::max (w[j] * (nw[j] / denW[static_cast<size_t> (j)]), 1e-12);
                    }
                    applyTemplateMask();
                    normalizeTemplates();
                }
                return true;
            }

            /** Wiener マスクで STFT をパートに分けて逆変換する（`nmfd.separate` の後半と `scipy.signal.istft`）。止められたら false。 */
            bool synthesize (Separation& out, const Progress& progress, double progressFrom, double progressTo)
            {
                std::vector<double>().swap (V); // もう使わない（メモリを空ける）
                std::vector<double>().swap (R);
                const int n = stft.n, hop = stft.hop;
                std::vector<double> templates (static_cast<size_t> (J) * static_cast<size_t> (F)); // [k·L + τ][f]
                for (int f = 0; f < F; ++f)
                    for (int j = 0; j < J; ++j)
                        templates[static_cast<size_t> (j) * static_cast<size_t> (F) + static_cast<size_t> (f)] = rowW (f)[j];

                const size_t outLength = static_cast<size_t> (n) + static_cast<size_t> (T - 1) * static_cast<size_t> (hop);
                std::vector<std::vector<double>> acc (static_cast<size_t> (K), std::vector<double> (outLength, 0.0));
                out.stats.hop = hop;
                out.stats.parts = parts;
                out.stats.kept.assign (static_cast<size_t> (numDrums), std::vector<double> (static_cast<size_t> (T), 0.0));
                out.stats.claimed = out.stats.kept;

                const int numChunks = (T + synthChunk - 1) / synthChunk;
                const size_t frameSize = static_cast<size_t> (K) * static_cast<size_t> (n);
                std::vector<std::vector<double>> buffers (static_cast<size_t> (std::max (threads, 1)), std::vector<double> (static_cast<size_t> (synthChunk) * frameSize));
                for (int first = 0; first < numChunks; first += std::max (threads, 1))
                {
                    if (progress && ! progress (progressFrom + (progressTo - progressFrom) * first / numChunks))
                        return false;
                    const int count = std::min (std::max (threads, 1), numChunks - first);
                    parallelFor (count, threads, [&] (int c) { synthesizeChunk (first + c, templates, buffers[static_cast<size_t> (c)], out.stats); });
                    // 重ね合わせは、フレームの順に 1 本のスレッドで足す（足す順がスレッドの数に依らないように）
                    for (int c = 0; c < count; ++c)
                    {
                        const int t0 = (first + c) * synthChunk, t1 = std::min (t0 + synthChunk, T);
                        for (int t = t0; t < t1; ++t)
                            for (int k = 0; k < K; ++k)
                            {
                                const double* seg = buffers[static_cast<size_t> (c)].data() + static_cast<size_t> (t - t0) * frameSize + static_cast<size_t> (k) * static_cast<size_t> (n);
                                double* dst = acc[static_cast<size_t> (k)].data() + static_cast<size_t> (t) * static_cast<size_t> (hop);
                                for (int i = 0; i < n; ++i)
                                    dst[i] += seg[i];
                            }
                    }
                }

                std::vector<double> norm (outLength, 0.0);
                for (int t = 0; t < T; ++t)
                    for (int i = 0; i < n; ++i)
                        norm[static_cast<size_t> (t) * static_cast<size_t> (hop) + static_cast<size_t> (i)] += stft.window[static_cast<size_t> (i)] * stft.window[static_cast<size_t> (i)];

                const size_t numSamples = x.size(), offset = static_cast<size_t> (n / 2);
                for (int k = 0; k < K; ++k)
                {
                    auto& a = acc[static_cast<size_t> (k)];
                    std::vector<double> y (numSamples, 0.0);
                    for (size_t i = 0; i < numSamples && i + offset < outLength - offset; ++i)
                        y[i] = a[i + offset] / (norm[i + offset] > 1e-10 ? norm[i + offset] : 1.0);
                    std::vector<double>().swap (a);
                    if (k < numDrums)
                        out.audio.push_back (std::move (y));
                    else
                        out.residual = std::move (y);
                }
                return true;
            }

        private:
            double* rowV (int f) noexcept { return V.data() + static_cast<size_t> (f) * static_cast<size_t> (T); }
            double* rowR (int f) noexcept { return R.data() + static_cast<size_t> (f) * static_cast<size_t> (T); }
            double* rowW (int f) noexcept { return W.data() + static_cast<size_t> (f) * static_cast<size_t> (J); }
            /** 活性 H[k] の頭（t = 0）。その前に L 個の 0 がある（t − τ < 0 を 0 として読める）。 */
            double* rowH (int k) noexcept { return H.data() + static_cast<size_t> (k) * static_cast<size_t> (L + T) + static_cast<size_t> (L); }
            const double* rowH (int k) const noexcept { return H.data() + static_cast<size_t> (k) * static_cast<size_t> (L + T) + static_cast<size_t> (L); }
            double frequency (int f) const noexcept { return (f * (1.0 / stft.n)) * sampleRate; }

            void normalizeTemplates()
            {
                for (int k = 0; k < K; ++k)
                {
                    double sum = 0.0;
                    for (int f = 0; f < F; ++f)
                    {
                        const double* w = rowW (f) + k * L;
                        for (int tau = 0; tau < L; ++tau)
                            sum += w[tau];
                    }
                    for (int f = 0; f < F; ++f)
                    {
                        double* w = rowW (f) + k * L;
                        for (int tau = 0; tau < L; ++tau)
                            w[tau] /= sum + 1e-12;
                    }
                }
            }

            void applyTemplateMask()
            {
                if (wMask.empty())
                    return;
                for (int f = 0; f < F; ++f)
                    for (int k = 0; k < K; ++k)
                    {
                        const double m = wMask[static_cast<size_t> (k) * static_cast<size_t> (F) + static_cast<size_t> (f)];
                        double* w = rowW (f) + k * L;
                        for (int tau = 0; tau < L; ++tau)
                            w[tau] *= m;
                    }
            }

            /** y[i] += Σ_τ w[τ]·h[i − τ]（τ = 0 … count − 1。4 つずつまとめて足す）。 */
            static void addConvolved (double* DRUM_RESTRICT y, int n, const double* w, const double* h, int count) noexcept
            {
                int tau = 0;
                for (; tau + 4 <= count; tau += 4)
                {
                    const double w0 = w[tau], w1 = w[tau + 1], w2 = w[tau + 2], w3 = w[tau + 3];
                    const double* h0 = h - tau;
                    const double* h1 = h0 - 1;
                    const double* h2 = h0 - 2;
                    const double* h3 = h0 - 3;
                    for (int i = 0; i < n; ++i)
                        y[i] += w0 * h0[i] + w1 * h1[i] + w2 * h2[i] + w3 * h3[i];
                }
                for (; tau < count; ++tau)
                {
                    const double w0 = w[tau];
                    const double* h0 = h - tau;
                    for (int i = 0; i < n; ++i)
                        y[i] += w0 * h0[i];
                }
            }

            /** y[j] += Σ_m a[m]·rows[m][j]（m = 0 … count − 1。4 つずつまとめて足す。`rows[m]` は `stride` ずつ離れた行）。 */
            static void addScaledRows (double* DRUM_RESTRICT y, int n, const double* a, const double* rows, std::ptrdiff_t stride, int count) noexcept
            {
                int m = 0;
                for (; m + 4 <= count; m += 4)
                {
                    const double a0 = a[m], a1 = a[m + 1], a2 = a[m + 2], a3 = a[m + 3];
                    const double* r0 = rows + m * stride;
                    const double* r1 = r0 + stride;
                    const double* r2 = r1 + stride;
                    const double* r3 = r2 + stride;
                    for (int j = 0; j < n; ++j)
                        y[j] += a0 * r0[j] + a1 * r1[j] + a2 * r2[j] + a3 * r3[j];
                }
                for (; m < count; ++m)
                {
                    const double a0 = a[m];
                    const double* r0 = rows + m * stride;
                    for (int j = 0; j < n; ++j)
                        y[j] += a0 * r0[j];
                }
            }

            /** R[f][t] = V[f][t] ÷ (Σ_k Σ_τ W[k][f][τ]·H[k][t − τ] + eps)。 */
            void computeRatio()
            {
                const int numBlocks = (T + ratioBlock - 1) / ratioBlock;
                parallelFor (numBlocks, threads, [&] (int b)
                {
                    const int t0 = b * ratioBlock, n = std::min (ratioBlock, T - t0);
                    double y[ratioBlock];
                    for (int f = 0; f < F; ++f)
                    {
                        std::fill (y, y + n, 0.0);
                        const double* w = rowW (f);
                        for (int k = 0; k < K; ++k)
                            addConvolved (y, n, w + k * L, rowH (k) + t0, L);
                        const double* v = rowV (f) + t0;
                        double* r = rowR (f) + t0;
                        for (int i = 0; i < n; ++i)
                            r[i] = v[i] / (y[i] + eps);
                    }
                });
            }

            /** G[t][k·L + τ] = Σ_f W[k][f][τ]·R[f][t]。 */
            void computeGram (std::vector<double>& G)
            {
                const int numBlocks = (T + gramBlock - 1) / gramBlock;
                parallelFor (numBlocks, threads, [&] (int b)
                {
                    const int t0 = b * gramBlock, t1 = std::min (t0 + gramBlock, T);
                    std::fill (G.begin() + static_cast<std::ptrdiff_t> (t0) * J, G.begin() + static_cast<std::ptrdiff_t> (t1) * J, 0.0);
                    for (int f = 0; f < F; f += 4)
                    {
                        const int count = std::min (4, F - f);
                        for (int t = t0; t < t1; ++t)
                        {
                            double a[4] = { 0.0, 0.0, 0.0, 0.0 };
                            for (int m = 0; m < count; ++m)
                                a[m] = rowR (f + m)[t];
                            addScaledRows (G.data() + static_cast<size_t> (t) * static_cast<size_t> (J), J, a, rowW (f), J, count);
                        }
                    }
                });
            }

            /** numW[f][k·L + τ] = Σ_t R[f][t]·H[k][t − τ]。 */
            void accumulateTemplateNumerator (std::vector<double>& numW)
            {
                const int rowsPerTask = 32, numTasks = (F + rowsPerTask - 1) / rowsPerTask;
                parallelFor (numTasks, threads, [&] (int task)
                {
                    const int f0 = task * rowsPerTask, f1 = std::min (f0 + rowsPerTask, F);
                    std::fill (numW.begin() + static_cast<std::ptrdiff_t> (f0) * J, numW.begin() + static_cast<std::ptrdiff_t> (f1) * J, 0.0);
                    std::vector<double> shifted (static_cast<size_t> (gramBlock) * static_cast<size_t> (J)); // [i][k·L + τ] = H[k][t0 + i − τ]
                    for (int t0 = 0; t0 < T; t0 += gramBlock)
                    {
                        const int n = std::min (gramBlock, T - t0);
                        for (int i = 0; i < n; ++i)
                            for (int k = 0; k < K; ++k)
                            {
                                const double* h = rowH (k) + t0 + i;
                                double* dst = shifted.data() + static_cast<size_t> (i) * static_cast<size_t> (J) + static_cast<size_t> (k * L);
                                for (int tau = 0; tau < L; ++tau)
                                    dst[tau] = h[-tau];
                            }
                        for (int f = f0; f < f1; ++f)
                            addScaledRows (numW.data() + static_cast<size_t> (f) * static_cast<size_t> (J), J, rowR (f) + t0, shifted.data(), J, n);
                    }
                });
            }

            /** フレーム [chunk·synthChunk, …) の、各パートの窓を掛けた波形を `buffer` に入れる（[フレーム][成分][n]）。 */
            void synthesizeChunk (int chunk, const std::vector<double>& templates, std::vector<double>& buffer, SeparationStats& stats)
            {
                const int n = stft.n;
                const int t0 = chunk * synthChunk, t1 = std::min (t0 + synthChunk, T);
                std::vector<std::complex<double>> spectrum (static_cast<size_t> (n)), work (static_cast<size_t> (n));
                std::vector<double> comp (static_cast<size_t> (K) * static_cast<size_t> (F)), total (static_cast<size_t> (F)), power (static_cast<size_t> (F));
                std::vector<double> coeff (static_cast<size_t> (L));
                const bool square = cfg.maskExponent == 2.0;
                for (int t = t0; t < t1; ++t)
                {
                    stft.forward (x.data(), t, spectrum.data());
                    for (int f = 0; f < F; ++f)
                    {
                        const double a = std::hypot (spectrum[static_cast<size_t> (f)].real(), spectrum[static_cast<size_t> (f)].imag());
                        power[static_cast<size_t> (f)] = a * a;
                    }
                    // 成分ごとの近似（Wiener マスクの分子）: (Σ_τ W[k][f][τ]·H[k][t − τ])^指数
                    std::fill (total.begin(), total.end(), 0.0);
                    for (int k = 0; k < K; ++k)
                    {
                        double* c = comp.data() + static_cast<size_t> (k) * static_cast<size_t> (F);
                        std::fill (c, c + F, 0.0);
                        const double* h = rowH (k) + t;
                        for (int tau = 0; tau < L; ++tau)
                            coeff[static_cast<size_t> (tau)] = h[-tau];
                        addScaledRows (c, F, coeff.data(), templates.data() + static_cast<size_t> (k * L) * static_cast<size_t> (F), F, L);
                        for (int f = 0; f < F; ++f)
                        {
                            c[f] = square ? c[f] * c[f] : std::pow (c[f], cfg.maskExponent);
                            total[static_cast<size_t> (f)] += c[f];
                        }
                    }
                    for (int k = 0; k < K; ++k)
                    {
                        const double* c = comp.data() + static_cast<size_t> (k) * static_cast<size_t> (F);
                        double claimed = 0.0, kept = 0.0;
                        for (int f = 0; f < F; ++f)
                        {
                            // どの成分も無いところは等分（マスクの和を常に 1 にし、パートと残差の和を元に等しくする）
                            const double tot = total[static_cast<size_t> (f)];
                            const double mask = tot < 1e-20 ? 1.0 / K : c[f] / tot;
                            const auto z = spectrum[static_cast<size_t> (f)] * mask;
                            work[static_cast<size_t> (f)] = z;
                            if (f > 0 && f < n / 2)
                                work[static_cast<size_t> (n - f)] = std::conj (z);
                            const double mine = mask * power[static_cast<size_t> (f)]; // マスクを掛けた元の音のパワー（このパートの取り分）
                            claimed += mine;
                            kept += mine * mask; // 取り出した音のパワー
                        }
                        if (k < numDrums)
                        {
                            stats.claimed[static_cast<size_t> (k)][static_cast<size_t> (t)] = claimed;
                            stats.kept[static_cast<size_t> (k)][static_cast<size_t> (t)] = kept;
                        }
                        stft.fft.inverse (work.data());
                        double* seg = buffer.data() + (static_cast<size_t> (t - t0) * static_cast<size_t> (K) + static_cast<size_t> (k)) * static_cast<size_t> (n);
                        for (int i = 0; i < n; ++i)
                            seg[i] = ((work[static_cast<size_t> (i)].real() / n) * stft.windowSum) * stft.window[static_cast<size_t> (i)];
                    }
                }
            }

            const std::vector<double>& x;
            const int sampleRate;
            const std::vector<Hit>& hits;
            const NmfdConfig cfg;
            const std::vector<int> parts;
            const int threads;
            const Stft stft;
            const int F, T, L, numDrums, K, J;
            std::vector<double> V, R; // [F][T]
            std::vector<double> W; // [F][K·L]（Python の W[k][f][τ] を [f][k·L + τ] に並べたもの）
            std::vector<double> H; // [K][L + T]（各行の頭に L 個の 0）
            std::vector<double> hMask; // [K][T]
            std::vector<double> wMask; // [K][F]（低域を切るときだけ）
            std::vector<std::vector<Window>> windows;
        };
    }

    NmfdConfig NmfdConfig::forSampleRate (int sampleRate) noexcept
    {
        NmfdConfig c;
        if (sampleRate >= 40000)
        {
            c.fftSize = 2048;
            c.hop = 512;
        }
        return c;
    }

    std::vector<int> partsForHits (const std::vector<Hit>& hits, int minTomHits)
    {
        const auto numTom = std::count_if (hits.begin(), hits.end(), [] (const Hit& h) { return h.cls == tom; });
        if (numTom >= minTomHits)
            return { kick, snare, hihat, tom, cymbal };
        return { kick, snare, hihat, cymbal };
    }

    Separation separate (const std::vector<double>& x, int sampleRate, const std::vector<Hit>& hits, const NmfdConfig& config,
                         const std::vector<int>& parts, int numThreads, const Progress& progress)
    {
        Separation out;
        out.parts = parts;
        const int threads = resolveThreadCount (numThreads);
        Factorizer factorizer (x, sampleRate, hits, config, parts, threads);
        if (x.empty() || parts.empty() || factorizer.numFrames() <= 0)
        {
            out.audio.assign (parts.size(), std::vector<double> (x.size(), 0.0));
            return out;
        }
        auto since = Clock::now();
        if (progress && ! progress (0.0))
        {
            out.cancelled = true;
            return out;
        }
        factorizer.computeSpectrogram();
        factorizer.initialize();
        out.milliseconds[0] = elapsedMs (since);

        since = Clock::now();
        if (! factorizer.iterate (progress, 0.05, 0.85))
        {
            out.cancelled = true;
            return out;
        }
        out.milliseconds[1] = elapsedMs (since);

        since = Clock::now();
        if (! factorizer.synthesize (out, progress, 0.85, 1.0))
        {
            out.cancelled = true;
            out.audio.clear();
            out.residual.clear();
            return out;
        }
        out.milliseconds[2] = elapsedMs (since);
        if (progress)
            progress (1.0);
        return out;
    }

    std::vector<std::optional<double>> hitConfidence (const SeparationStats& stats, const std::vector<Hit>& hits, int sampleRate, double windowSec)
    {
        std::vector<std::optional<double>> out;
        out.reserve (hits.size());
        for (const auto& h : hits)
        {
            const auto it = std::find (stats.parts.begin(), stats.parts.end(), h.cls);
            if (it == stats.parts.end() || stats.hop <= 0)
            {
                out.emplace_back();
                continue;
            }
            const auto k = static_cast<size_t> (it - stats.parts.begin());
            const auto& kept = stats.kept[k];
            const auto& claimed = stats.claimed[k];
            const int size = static_cast<int> (kept.size());
            const int a = std::min (std::max (roundToInt (h.time * sampleRate / stats.hop), 0), size - 1);
            const int b = std::min (a + std::max (static_cast<int> (std::ceil (windowSec * sampleRate / stats.hop)), 1), size);
            double den = 0.0, num = 0.0;
            for (int i = a; i < b; ++i)
            {
                den += claimed[static_cast<size_t> (i)];
                num += kept[static_cast<size_t> (i)];
            }
            if (den > 0.0)
                out.emplace_back (num / den);
            else
                out.emplace_back();
        }
        return out;
    }
}
