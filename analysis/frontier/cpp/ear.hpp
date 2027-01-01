// 耳の物差しの前半（analysis/frontier/percept.py）と、キットの音の型（earrender.py の EarRenderer）を C++ で書いた下書き。製品のコードではない。
// FFT は製品のもの（plugin/Source/Analysis/Fft.*。JUCE に依らない）を使う。Python は、キットの音だけを単精度で測るので、値は 1e-6 ほどの割合で違う。
#pragma once

#include "Fft.h"
#include "refit.hpp"

#include <complex>
#include <map>
#include <memory>

namespace refit {

struct EarConfig {  // percept.EarConfig
    double fMin = 40, fMax = 16000, step = 1, hopSec = 0.005, levelDb = 80, tauFast = 0.008, tauSlow = 0.040, slow = 0.02, expo = 0.23,
           smoothSec = 0.030, lagSec = 0.010, tolSec = 0.015, windowSec = 1.0, maxSec = 2.0;
};

class Ear {
public:
    explicit Ear(int sampleRate, EarConfig config = {}) : c(config), sr(sampleRate), hop((int) std::lrint(c.hopSec * sr)) {
        const double pi = std::acos(-1.0), top = std::min(c.fMax, sr / 2.0 * 0.95), e0 = erbNumber(c.fMin), e1 = erbNumber(top) + 1e-9;
        for (int i = 0; e0 + i * c.step < e1; ++i) fc.push_back((std::pow(10.0, (e0 + i * c.step) / 21.4) - 1) / 0.00437);
        std::map<int, std::vector<int>, std::greater<int>> sizes;  // 窓の長さ → 帯域（低い帯域は長い窓、高い帯域は短い窓）
        for (int b = 0; b < bands(); ++b) {
            const double base = fc[(size_t) b] < 500 ? 2048 : fc[(size_t) b] < 2500 ? 1024 : 512;
            sizes[1 << (int) std::lrint(std::log2(base * sr / 44100.0))].push_back(b);
        }
        for (const auto& [n, which] : sizes) {
            Group g; g.n = n; g.fft = std::make_unique<drum::analysis::Fft>(n); g.first = which.front(); g.count = (int) which.size();
            double sum = 0;
            for (int i = 0; i < n; ++i) { const double w = 0.5 - 0.5 * std::cos(2 * pi * i / n); g.win.push_back(w); sum += w * w; }
            const double scale = 2.0 / (n * sum);
            for (int b : which) {
                const double f0 = fc[(size_t) b], p = 4 * f0 / (24.7 * (0.00437 * f0 + 1));
                Weights w;
                for (int k = 1; k <= n / 2; ++k) {  // k ＝ 0（直流）の重みは 0。10^-12 より小さい裾は捨てる
                    const double x = p * std::abs((double) k * sr / n - f0) / f0, v = (1 + x) * std::exp(-x);
                    if (v < 1e-12) { if (w.v.empty()) continue; break; }
                    if (w.v.empty()) w.from = k;
                    w.v.push_back(v * scale);
                }
                g.weights.push_back(std::move(w));
            }
            groups.push_back(std::move(g));
        }
        for (double f : fc) { const double k = f / 1000; quiet.push_back(std::pow(10.0, (3.64 * std::pow(k, -0.8) - 6.5 * std::exp(-0.6 * (k - 3.3) * (k - 3.3)) + 1e-3 * k * k * k * k) / 10)); }
    }

    int bands() const { return (int) fc.size(); }
    double frameSec() const { return (double) hop / sr; }
    const EarConfig& config() const { return c; }
    int hopSize() const { return hop; }

    // 帯域ごとのパワー [コマ][帯域]。before は、頭に足す無音のサンプルの数、after は、終わりに足す無音の数
    std::vector<double> excitation(const double* x, size_t size, int& frames, int before = 0, int after = 0) const {
        const long total = (long) size + before + after;
        frames = (int) (total / hop) + 1;
        const int B = bands();
        std::vector<double> out((size_t) frames * (size_t) B);
        std::vector<std::complex<double>> z;
        std::vector<double> p1, p2;
        for (const Group& g : groups) {
            const int n = g.n;
            z.resize((size_t) n); p1.resize((size_t) n / 2 + 1); p2.resize((size_t) n / 2 + 1);
            for (int t = 0; t < frames; t += 2) {  // 実数の 2 コマを、1 回の複素 FFT で
                const long s1 = (long) t * hop - n / 2 - before, s2 = s1 + hop;
                for (int i = 0; i < n; ++i) {
                    const long a = s1 + i, b = s2 + i;
                    const double u = a >= 0 && a < (long) size ? x[a] : 0.0, v = t + 1 < frames && b >= 0 && b < (long) size ? x[b] : 0.0;
                    z[(size_t) i] = {u * g.win[(size_t) i], v * g.win[(size_t) i]};
                }
                g.fft->forward(z.data());
                for (int k = 1; k <= n / 2; ++k) {
                    const auto a = z[(size_t) k], b = std::conj(z[(size_t) (n - k)]);
                    p1[(size_t) k] = 0.25 * std::norm(a + b); p2[(size_t) k] = 0.25 * std::norm(a - b);
                }
                for (int j = 0; j < g.count; ++j) {
                    const Weights& w = g.weights[(size_t) j]; double a = 0, b = 0;
                    for (size_t k = 0; k < w.v.size(); ++k) { a += w.v[k] * p1[(size_t) w.from + k]; b += w.v[k] * p2[(size_t) w.from + k]; }
                    out[(size_t) t * (size_t) B + (size_t) (g.first + j)] = a;
                    if (t + 1 < frames) out[(size_t) (t + 1) * (size_t) B + (size_t) (g.first + j)] = b;
                }
            }
        }
        return out;
    }

    // 時間の窓（速い成分と遅い成分の指数の和）を掛け、倍率も掛ける
    void temporalWindow(std::vector<double>& e, double gain) const {
        const size_t B = (size_t) bands();
        const double af = std::exp(-c.hopSec / c.tauFast), as = std::exp(-c.hopSec / c.tauSlow);
        std::vector<double> f(B, 0.0), s(B, 0.0);
        for (size_t t = 0; t < e.size(); t += B)
            for (size_t b = 0; b < B; ++b) {
                f[b] = (1 - af) * e[t + b] + af * f[b]; s[b] = (1 - as) * e[t + b] + as * s[b];
                e[t + b] = ((1 - c.slow) * f[b] + c.slow * s[b]) * gain;
            }
    }

    // 元の音の大きい所（10 ms の二乗平均の、上位 5%）が levelDb になる、パワーの倍率
    double referenceGain(const std::vector<double>& x) const {
        const size_t h = (size_t) std::max((int) (0.01 * sr), 1), n = x.size() / h;
        std::vector<double> r;
        for (size_t i = 0; i < n; ++i) { double s = 0; for (size_t k = 0; k < h; ++k) s += x[i * h + k] * x[i * h + k]; r.push_back(s / (double) h); }
        if (r.empty()) { double s = 0; for (double v : x) s += v * v; r.push_back(x.empty() ? 0 : s / (double) x.size()); }
        std::sort(r.begin(), r.end());
        const double at = 0.95 * (double) (r.size() - 1); const size_t lo = (size_t) at, hi = std::min(lo + 1, r.size() - 1);
        return std::pow(10.0, c.levelDb / 10) / (r[lo] + (r[hi] - r[lo]) * (at - (double) lo) + 1e-20);
    }

    const std::vector<double>& quietPower() const { return quiet; }

private:
    struct Weights { int from = 0; std::vector<double> v; };
    struct Group { int n = 0, first = 0, count = 0; std::unique_ptr<drum::analysis::Fft> fft; std::vector<double> win; std::vector<Weights> weights; };
    static double erbNumber(double f) { return 21.4 * std::log10(1 + 0.00437 * f); }
    EarConfig c; int sr, hop;
    std::vector<double> fc, quiet;
    std::vector<Group> groups;
};

struct Sample { double peakDb = 0; std::vector<double> audio; };

// 元の音とキットから、直しの計算器を作る（EarRenderer.__init__ と同じ）。cls の choked・lo・hi は、呼ぶ側が決める
inline void prepare(Renderer& R, const Ear& ear, const std::vector<double>& x, const std::vector<std::vector<Sample>>& kit, double lead, int threads = 1) {
    const EarConfig& c = ear.config();
    const size_t B = (size_t) ear.bands();
    const double ref = ear.referenceGain(x), pi = std::acos(-1.0);
    R.B = (int) B; R.dt = ear.frameSec(); R.lead = lead; R.expo = (float) c.expo;
    R.lag = std::max((int) std::lrint(c.lagSec / c.hopSec), 1); R.tol = 2 * (int) std::lrint(c.tolSec / c.hopSec) + 1; R.window = (int) (c.windowSec / R.dt);
    const int k = std::max((int) std::lrint(c.smoothSec / c.hopSec), 1);
    double sum = 0;
    for (int i = 1; i <= k; ++i) sum += 0.5 - 0.5 * std::cos(2 * pi * i / (k + 1));
    for (int i = 1; i <= k; ++i) R.smooth.push_back((float) ((0.5 - 0.5 * std::cos(2 * pi * i / (k + 1))) / sum));
    R.pad = (k - 1) / 2;
    R.reach = std::max(R.pad + 1, R.lag + R.tol / 2 + 1);
    for (double q : ear.quietPower()) { R.c0.push_back((float) (0.08 * std::pow(q, c.expo))); R.c1.push_back((float) (0.5 / q)); }
    for (int i = 0; i < (int) (4.0 / R.dt); ++i) R.release.push_back(std::exp(-i * R.dt / c.tauFast));
    auto e = ear.excitation(x.data(), x.size(), R.T);
    ear.temporalWindow(e, ref);
    const size_t N = e.size(), T = (size_t) R.T;
    std::vector<float> n(N);
    for (size_t i = 0; i < N; ++i) { const double q = ear.quietPower()[i % B]; n[i] = (float) std::max(0.08 * std::pow(q, c.expo) * (std::pow(0.5 + 0.5 * std::max(e[i], 0.0) / q, c.expo) - 1), 0.0); }
    R.target.assign(N, 0.0f); R.rise.assign(N, 0.0f); R.riseNear.assign(N, 0.0f); R.E.assign(N, 0.0);
    double total = 0, rises = 0;
    const long h = R.tol / 2;
    for (long t = 0; t < (long) T; ++t)
        for (size_t b = 0; b < B; ++b) {
            double s = 0;
            for (int i = 0; i < k; ++i) { const long q = t - R.pad + i; if (q >= 0 && q < (long) T) s += (double) R.smooth[(size_t) i] * n[(size_t) q * B + b]; }
            total += R.target[(size_t) t * B + b] = (float) s;
            if (t >= R.lag) rises += R.rise[(size_t) t * B + b] = std::max(n[(size_t) t * B + b] - n[(size_t) (t - R.lag) * B + b], 0.0f);
        }
    for (long t = 0; t < (long) T; ++t)
        for (long q = std::max(t - h, 0L); q <= std::min(t + h, (long) T - 1); ++q)
            for (size_t b = 0; b < B; ++b) R.riseNear[(size_t) t * B + b] = std::max(R.riseNear[(size_t) t * B + b], R.rise[(size_t) q * B + b]);
    R.unit = total + 1e-12; R.riseUnit = rises + 1e-12;
    R.cls.resize(kit.size()); R.byClass.resize(kit.size());
    std::vector<std::pair<const Sample*, Pattern*>> todo;  // 音 1 つにつき、コマの中の位置 kSub 通り
    for (size_t j = 0; j < kit.size(); ++j) {
        R.cls[j].pat.resize(kit[j].size() * kSub);
        for (size_t i = 0; i < kit[j].size(); ++i) { R.cls[j].pool.push_back(kit[j][i].peakDb); for (size_t o = 0; o < kSub; ++o) todo.emplace_back(&kit[j][i], &R.cls[j].pat[i * kSub + o]); }
    }
    parallel((int) todo.size(), threads, [&](int i, int) {
        const auto& [s, p] = todo[(size_t) i];
        const size_t size = std::min(s->audio.size(), (size_t) (c.maxSec / ear.frameSec() * ear.hopSize() + 0.5));
        p->p = ear.excitation(s->audio.data(), size, p->frames, (i % kSub) * ear.hopSize() / kSub, ear.hopSize() * 8);
        ear.temporalWindow(p->p, ref);
    });
}

}  // namespace refit
