// 「2 つ目の音」と「短く鳴る音」の守り（analysis/frontier/guard.py と、extract.second_onset_sec・timbre.own_segments）を C++ で書いた下書き。製品のコードではない。
// 中に 2 つ目の音の立ち上がりがあるキットの音を、その打の自分の音と位置が合わないときは、その打では使わない（スネアとハイハットだけ）。
#pragma once

#include "ear.hpp"

namespace refit {

constexpr double kLeadSec = 0.002;  // 切り出した音は、打点のこの秒数だけ前から始まる

constexpr double kNoSecond = 1e9;  // 2 つ目の音が無い、の印（NaN は、計算の順を入れ替えるコンパイラの設定 -ffast-math で、比べが壊れる）

// 音の中の、2 つ目の音の立ち上がりの位置（打点からの秒）。無ければ kNoSecond
inline double secondOnset(const double* x, long size, int sr) {
    constexpr double minSec = 0.06, endSec = 0.02, riseDb = 9.0, floorDb = 20.0, afterSec = 0.005, beforeSec = 0.015, winSec = 0.02;
    const long lo = (long) ((kLeadSec + minSec) * sr), hi = size - (long) (endSec * sr), win = (long) (winSec * sr);
    if (hi - lo < (long) (0.005 * sr)) return kNoSecond;
    std::vector<double> cum((size_t) size + 1, 0.0);
    double peak = 0;
    for (long i = 0; i < size; ++i) { cum[(size_t) i + 1] = cum[(size_t) i] + x[i] * x[i]; peak = std::max(peak, std::abs(x[i])); }
    peak += 1e-12;
    const double floor = std::pow(10.0, (20.0 * std::log10(peak) - 60.0) / 10.0), level = peak * std::pow(10.0, -floorDb / 20.0);
    const long nAfter = std::max((long) (afterSec * sr), 1L), nBefore = std::max((long) (beforeSec * sr), 1L);
    const auto rise = [&](long n) {  // その後 5 ms の平均パワー ÷ その前 15 ms の平均パワー（dB）
        const double after = (cum[(size_t) std::min(n + nAfter, size)] - cum[(size_t) n]) / (double) nAfter, before = (cum[(size_t) n] - cum[(size_t) std::max(n - nBefore, 0L)]) / (double) nBefore;
        return 10.0 * std::log10((after + floor) / (before + floor));
    };
    for (long k = lo; k < hi; ++k) {
        if (rise(k) < riseDb) continue;
        double top = 0;
        for (long i = k; i < std::min(k + win, size); ++i) top = std::max(top, std::abs(x[i]));
        if (top < level) continue;
        long at = k; double most = rise(k);
        for (long i = k + 1; i < std::min(k + win, hi); ++i) if (const double r = rise(i); r > most) { most = r; at = i; }  // その近くで、立ち上がりが最も大きい所
        return (double) at / sr - kLeadSec;
    }
    return kNoSecond;
}

// 音の終わり（フェードの前の 20 ms）の大きさ ÷ ピーク（dB）。extract.tail_level_db。製品の Extract.cpp の tailLevelDb と同じ
inline double tailLevelDb(const std::vector<double>& a, int sr) {
    const size_t n1 = (size_t) (0.03 * sr), n0 = (size_t) (0.01 * sr);
    if (a.size() < n1 + 8) return 0.0;
    double sum = 0, peak = 0;
    for (size_t i = a.size() - n1; i < a.size() - n0; ++i) sum += a[i] * a[i];
    for (double v : a) peak = std::max(peak, std::abs(v));
    return 20.0 * std::log10(std::sqrt(sum / (double) (n1 - n0)) / (peak + 1e-12) + 1e-12);
}

struct Part { double maxLen = 0; std::vector<double> audio; };  // 1 打の長さの上限（秒）と、分けたパートの音（空なら、「2 つ目の音」は守らない種類）

// 打ごとに「使わない音」を決めて R.bar に入れる。kit の並びは R.cls の pool と同じ（ピークの小さい順）。duration は、音の全体の長さ（秒）
// - 2 つ目の音: 中に、後から鳴ったほかの打が入っている音
// - 短く鳴る音: 余韻の途中で切れていて、その打が鳴っていられる長さより短い音（次の打で止める種類だけ）
inline void setBars(Renderer& R, const std::vector<std::vector<Sample>>& kit, const std::vector<Part>& parts, int sr, double duration) {
    constexpr double nearSec = 0.015, roomSec = 0.02, shortSec = 0.02, tailCutDb = -35.0, whole = 1e9;
    R.bar.assign(R.items.size(), {});
    const long lead = std::lrint(kLeadSec * sr);
    for (size_t c = 0; c < kit.size(); ++c) {
        const Part& part = parts[c];
        std::vector<double> second, ends;
        bool anySecond = false, anyShort = false;
        for (const Sample& s : kit[c]) {
            second.push_back(part.audio.empty() ? kNoSecond : secondOnset(s.audio.data(), (long) s.audio.size(), sr));
            ends.push_back(R.cls[c].choked && tailLevelDb(s.audio, sr) >= tailCutDb ? (double) s.audio.size() / sr - kLeadSec : whole);
            anySecond |= second.back() < kNoSecond; anyShort |= ends.back() < whole;
        }
        if (!anySecond && !anyShort) continue;
        const auto& list = R.byClass[c];
        const long size = (long) part.audio.size();
        for (size_t k = 0; k < list.size(); ++k) {
            const double t = R.items[(size_t) list[k]].time, next = k + 1 < list.size() ? R.items[(size_t) list[k + 1]].time : duration;
            double own = kNoSecond;
            if (anySecond) {
                const long p = std::lrint(t * sr), from = std::max(p - lead, 0L);
                long to = p - lead + (long) (part.maxLen * sr);
                if (k + 1 < list.size()) to = std::min(to, std::lrint(next * sr) - 2 * lead);
                to = std::max(std::min(to, size), 0L);
                if (to > from) own = secondOnset(part.audio.data() + from, to - from, sr);
            }
            std::vector<char> bar(second.size(), 0);
            bool some = false;
            for (size_t j = 0; j < second.size(); ++j) {
                const bool heard = second[j] < next - t - roomSec, fits = own < kNoSecond && std::abs(second[j] - own) <= nearSec;
                bar[j] = (heard && !fits) || std::min(next - t, part.maxLen) > ends[j] + shortSec; some |= bar[j] != 0;
            }
            if (some) R.bar[(size_t) list[k]] = std::move(bar);
        }
    }
}

}  // namespace refit
