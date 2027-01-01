// キットの音を、曲の打をひととおり代表するように選ぶ（analysis/frontier/cover.py）を C++ で書いた下書き。製品のコードではない。
// どの打にも「置き換えても差の小さい音」がキットの中にあるように、1 つずつ足し、入れ替えで仕上げる。
#pragma once

#include "ear.hpp"

namespace refit {

struct Take { double time = 0, peakDb = 0; bool candidate = false; std::vector<double> audio; };  // 1 打の音（分けたパートから切り出したもの）

// 音 1 つの、帯域ごとのパワー（10 ms のコマ × 帯域。短い音の後ろは 0）
inline std::vector<float> coarsePower(const Ear& ear, const double* x, size_t size, int sr, double ref, int frames) {
    const size_t B = (size_t) ear.bands();
    std::vector<double> sum((size_t) frames * B, 0.0);
    int T = 0;
    auto e = ear.excitation(x, std::min(size, (size_t) ((2 * frames + 4) * ear.config().hopSec * sr)), T);
    ear.temporalWindow(e, ref);
    for (int t = 0; t < std::min(T, 2 * frames); ++t)
        for (size_t b = 0; b < B; ++b) sum[(size_t) (t / 2) * B + b] += e[(size_t) t * B + b];
    std::vector<float> out(sum.size());
    for (size_t i = 0; i < sum.size(); ++i) out[i] = (float) (0.5 * sum[i]);
    return out;
}

// [打][候補] ＝ 打の音を、候補の音（動かせる範囲で大きさをそろえる）に置き換えたときの、混ざった音の聞こえ方の変わり方
inline std::vector<double> swapCosts(const Ear& ear, const std::vector<Take>& every, const std::vector<int>& cand, const std::vector<double>& x, int sr, double lead, int threads = 1) {
    constexpr double lookSec = 0.4, reachDb = 4.5;
    const EarConfig& c = ear.config();
    const size_t B = (size_t) ear.bands(), J = cand.size();
    const int frames = (int) (lookSec / c.hopSec / 2);
    const double ref = ear.referenceGain(x);
    std::vector<float> c0, c1;
    for (double q : ear.quietPower()) { c0.push_back((float) (0.08 * std::pow(q, c.expo))); c1.push_back((float) (0.5 / q)); }
    const auto loud = [&](float e, size_t b) { return std::max(c0[b] * (powf23(0.5f + e * c1[b], (float) c.expo) - 1.0f), 0.0f); };
    std::vector<std::vector<float>> P(every.size());
    parallel((int) every.size(), threads, [&](int i, int) { const Take& s = every[(size_t) i]; P[(size_t) i] = coarsePower(ear, s.audio.data(), s.audio.size(), sr, ref, frames); });
    std::vector<double> D(every.size() * J);
    parallel((int) every.size(), threads, [&](int row, int) {
        const size_t i = (size_t) row;
        const Take& s = every[i];
        std::vector<float> rest((size_t) frames * B), aim((size_t) frames * B), gap(B);
        const size_t a = (size_t) std::max(std::lrint((s.time - lead) * sr), 0L), n = a < x.size() ? std::min(s.audio.size(), x.size() - a) : 0;
        const int f = std::min((int) ((double) s.audio.size() / sr / c.hopSec / 2) + 1, frames);
        const auto mix = coarsePower(ear, x.data() + std::min(a, x.size()), n, sr, ref, frames);
        for (int t = 0; t < f; ++t)
            for (size_t b = 0; b < B; ++b) {
                const size_t k = (size_t) t * B + b;
                rest[k] = std::max(mix[k] - P[i][k], 0.0f); aim[k] = loud(mix[k], b);
            }
        for (size_t j = 0; j < J; ++j) {
            const Take& q = every[(size_t) cand[j]];
            const float g = (float) std::pow(10.0, std::clamp(s.peakDb - q.peakDb, -reachDb, reachDb) / 10.0);
            const float* p = P[(size_t) cand[j]].data();
            double sum = 0;
            for (int t = 0; t < f; ++t) {
                const size_t at = (size_t) t * B;
                for (size_t b = 0; b < B; ++b) gap[b] = std::abs(loud(rest[at + b] + g * p[at + b], b) - aim[at + b]);
                sum += sum4(gap.data(), (int) B);
            }
            D[i * J + j] = sum;
        }
    });
    return D;
}

// どの行（打）にも近い列（音）があるように、n 個の列を選ぶ
inline std::vector<int> choose(const std::vector<double>& D, size_t rows, size_t cols, int n, int sweeps = 2) {
    constexpr double inf = std::numeric_limits<double>::infinity();
    std::vector<double> best(rows, inf), total(cols);
    std::vector<int> S;
    std::vector<char> in(cols, 0);
    const auto pick = [&] {  // best と合わせたときの合計がいちばん小さい列（同じなら、前の方）
        std::fill(total.begin(), total.end(), 0.0);
        for (size_t i = 0; i < rows; ++i) for (size_t j = 0; j < cols; ++j) total[j] += std::min(best[i], D[i * cols + j]);
        int k = -1;
        for (size_t j = 0; j < cols; ++j) if (!in[j] && (k < 0 || total[j] < total[(size_t) k])) k = (int) j;
        return k;
    };
    for (int q = 0; q < std::min(n, (int) cols); ++q) {
        const int k = pick();
        S.push_back(k); in[(size_t) k] = 1;
        for (size_t i = 0; i < rows; ++i) best[i] = std::min(best[i], D[i * cols + (size_t) k]);
    }
    for (int sweep = 0; sweep < (S.size() > 1 && S.size() < cols ? sweeps : 0); ++sweep) {
        int moved = 0;
        for (int& s : S) {
            in[(size_t) s] = 0;
            for (size_t i = 0; i < rows; ++i) { double m = inf; for (size_t j = 0; j < cols; ++j) if (in[j]) m = std::min(m, D[i * cols + j]); best[i] = m; }
            const int k = pick();
            if (total[(size_t) k] < total[(size_t) s] - 1e-6 * std::abs(total[(size_t) s])) { s = k; ++moved; }
            in[(size_t) s] = 1;
        }
        if (moved == 0) break;
    }
    return S;
}

// 種類 1 つ分の打から、キットに入れる n 音を選ぶ（打の番号。大きさの順）。候補が n 以下なら、全部
inline std::vector<int> coverSounds(const Ear& ear, const std::vector<Take>& every, const std::vector<double>& x, int sr, double lead, int n, int threads = 1) {
    std::vector<int> cand;
    for (size_t i = 0; i < every.size(); ++i) if (every[i].candidate) cand.push_back((int) i);
    if ((int) cand.size() > n) {
        std::vector<int> out;
        for (int j : choose(swapCosts(ear, every, cand, x, sr, lead, threads), every.size(), cand.size(), n)) out.push_back(cand[(size_t) j]);
        cand = std::move(out);
    }
    std::stable_sort(cand.begin(), cand.end(), [&](int a, int b) { return every[(size_t) a].peakDb < every[(size_t) b].peakDb; });
    return cand;
}

}  // namespace refit
