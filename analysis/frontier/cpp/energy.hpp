// 重なった所の音を、元の大きさで切り出す（analysis/frontier/energy.py の louder）を C++ で書いた下書き。製品のコードではない。
// 分け方（NMFD）は変えない。キットに選んだ音を切り出すときに、そのパートの音と元の音だけから倍率を出して、音の中身だけを替える。
#pragma once

#include "Fft.h"

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <vector>

namespace refit {

// パートの音の lo〜hi サンプル目を、取り分 m（|パート| ÷ |元の音|。1 まで）の m / √max(m, floor) 倍で。nFft と hop は NMFD と同じ。
// 持ち上げるのは高い帯域だけ（low Hz から下は、そのまま。high Hz から上は全部。間は、対数の目盛りで少しずつ）
// side に左右の差の半分を渡すと、左右を平均して消えた分の大きさも戻す（全部の帯域で √(1 ＋ |差|²／|平均|²) 倍、4 倍まで。energy.py の widen）
inline std::vector<double> louder(const std::vector<double>& part, const std::vector<double>& x, double sr, int nFft, int hop, int64_t lo, int64_t hi,
                                  double floor = 0.25, double low = 400.0, double high = 2000.0, const std::vector<double>* side = nullptr) {
    const int64_t first = lo - nFft, size = (hi - lo + nFft) / hop * hop + 2 * (int64_t) nFft;  // 前後に窓 1 つ分ずつ、余分に読む
    const drum::analysis::Fft fft(nFft);
    std::vector<double> w((size_t) nFft), y((size_t) size, 0.0), norm((size_t) size, 0.0);
    for (int k = 0; k < nFft; ++k) w[(size_t) k] = 0.5 - 0.5 * std::cos(2.0 * 3.14159265358979323846 * k / nFft);
    std::vector<double> power((size_t) (nFft / 2 + 1));
    for (size_t k = 0; k < power.size(); ++k) power[k] = 0.5 * std::clamp(std::log(std::max((double) k * sr / nFft, 1.0) / low) / std::log(high / low), 0.0, 1.0);
    const auto at = [](const std::vector<double>& v, int64_t i) { return i >= 0 && i < (int64_t) v.size() ? v[(size_t) i] : 0.0; };
    std::vector<std::complex<double>> z((size_t) nFft), d(side != nullptr ? (size_t) nFft : 0);
    for (int64_t s = 0; s + nFft <= size; s += hop) {
        for (int k = 0; k < nFft; ++k) z[(size_t) k] = {at(part, first + s + k) * w[(size_t) k], at(x, first + s + k) * w[(size_t) k]};  // 実数 2 本を、1 回の変換で
        fft.forward(z.data());
        if (side != nullptr) {
            for (int k = 0; k < nFft; ++k) d[(size_t) k] = at(*side, first + s + k) * w[(size_t) k];
            fft.forward(d.data());
        }
        for (int k = 0; k <= nFft / 2; ++k) {
            const auto a = z[(size_t) k], b = std::conj(z[(size_t) ((nFft - k) % nFft)]);
            const auto P = 0.5 * (a + b), X = std::complex<double>(0.0, -0.5) * (a - b);
            const double m = std::min(std::abs(P) / std::max(std::abs(X), 1e-12), 1.0);
            auto q = P * std::pow(std::max(m, floor), -power[(size_t) k]);
            if (side != nullptr) q *= std::min(std::hypot(1.0, std::abs(d[(size_t) k]) / std::max(std::abs(X), 1e-12)), 4.0);
            z[(size_t) k] = q;
            if (k > 0 && k < nFft / 2) z[(size_t) (nFft - k)] = std::conj(q);
        }
        fft.inverse(z.data());
        for (int k = 0; k < nFft; ++k) { y[(size_t) (s + k)] += z[(size_t) k].real() / nFft * w[(size_t) k]; norm[(size_t) (s + k)] += w[(size_t) k] * w[(size_t) k]; }
    }
    std::vector<double> out((size_t) (hi - lo));
    for (size_t i = 0; i < out.size(); ++i) out[i] = y[(size_t) nFft + i] / std::max(norm[(size_t) nFft + i], 1e-6);
    return out;
}

}  // namespace refit
