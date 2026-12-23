// 打の強さの直し（analysis/frontier/exp6_refit.py の refit_levels と earrender.py の EarRenderer）を C++ で書いた下書き。製品のコードではない。
// 外のライブラリは使わない。入力は、元の音の大きさの表と、キットの音の型（帯域ごとのパワー）。型まで作る部分は ear.hpp。
#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace refit {

constexpr int kSub = 5;           // 1 コマの中の位置の数（earrender.SUB）
constexpr double kMaxBoost = 12;  // extract.MAX_BOOST_DB

// v の p 乗（v は 0.5 以上、p は 0.23）。対数と指数を、ビットと多項式で計算する（誤差は 3e-7 ほどの割合）。std::exp・std::log を使わないのは、
// 速いコンパイラの設定に頼らずに 4 つずつまとめて計算させるためと、数学ライブラリの違いで最後の桁が変わらないようにするため。
inline float powf23(float v, float p) {
    const uint32_t u = std::bit_cast<uint32_t>(v), high = (u & 0x7fffffu) > 0x3504f3u ? 1u : 0u;  // 仮数が √2 より大きければ半分にして、1 のまわりに寄せる
    const float m = std::bit_cast<float>((u & 0x7fffffu) | (high ? 0x3f000000u : 0x3f800000u)), e = (float) ((int32_t) (u >> 23) - 127 + (int32_t) high);
    const float s = (m - 1.0f) / (m + 1.0f), q = s * s;
    const float y = p * (e + s * (2.88539008f + q * (0.961796694f + q * (0.577078016f + q * 0.412198583f))));  // p × log2 (v)
    const float i = (float) (int32_t) (y + 1024.5f) - 1024.0f, f = (y - i) * 0.693147181f;
    const float r = 1.0f + f * (1.0f + f * (0.5f + f * (0.166666667f + f * (0.0416666667f + f * (0.00833333333f + f * 0.00138888889f)))));
    return r * std::bit_cast<float>((uint32_t) ((int32_t) i + 127) << 23);
}

// 足し算を 4 つの組に分けて行う（足す順がどのコンパイラでも同じで、まとめて計算もできる）
inline float sum4(const float* v, int n) {
    float a = 0, b = 0, c = 0, d = 0; int i = 0;
    for (; i + 3 < n; i += 4) { a += v[i]; b += v[i + 1]; c += v[i + 2]; d += v[i + 3]; }
    for (; i < n; ++i) a += v[i];
    return (a + b) + (c + d);
}

// Python が書いたバイト列を読む（試しの道具だけが使う）
struct Reader {
    std::ifstream f;
    explicit Reader(const char* p) : f(p, std::ios::binary) { if (!f) throw std::runtime_error("開けない"); }
    template <class T> T one() { T v; f.read(reinterpret_cast<char*>(&v), sizeof v); if (!f) throw std::runtime_error("途中で終わった"); return v; }
    template <class T> std::vector<T> many(size_t n) { std::vector<T> v(n); f.read(reinterpret_cast<char*>(v.data()), (std::streamsize)(n * sizeof(T))); if (!f) throw std::runtime_error("途中で終わった"); return v; }
};

// 行 ＝ コマ、列 ＝ 帯域（1 コマの全部の帯域が続いて並ぶ。帯域ごとの計算を、まとめて行うため）
struct Pattern { int frames = 0; std::vector<double> p; };
struct Class { bool choked = false; double lo = 0, hi = 0; std::vector<double> pool; std::vector<Pattern> pat; };
struct Item { int cls = 0; double time = 0, level = 0, start = 0; };

struct Renderer {
    int B = 0, T = 0, pad = 0, tol = 0, lag = 0, window = 0, reach = 0;
    double dt = 0, lead = 0, unit = 0, riseUnit = 0, onset = 0;
    float expo = 0;
    std::vector<float> c0, c1, smooth, target, rise, riseNear;
    std::vector<double> release, E;
    std::vector<Class> cls;
    std::vector<Item> items;                // 時刻の順
    std::vector<std::vector<int>> byClass;  // 種類 → 打の番号（時刻の順）
    std::vector<int> pos;                   // 打の番号 → byClass の中の位置
    bool grid = false;
    // 作業場所（呼ぶたびに確保しない）
    std::vector<double> base, trial;
    std::vector<float> n, s, flux, wide;
    long evals = 0;

    int seat(const Class& c, double level) const {  // 強さに一番近いピークの音。同じ近さなら、小さい方（pool は小さい順）
        int best = 0; double d = std::abs(c.pool[0] - level);
        for (int j = 1; j < (int) c.pool.size(); ++j) { const double e = std::abs(c.pool[(size_t) j] - level); if (e < d) { d = e; best = j; } }
        return best;
    }

    // 打の音が終わるコマ。止める打があれば、そこから 0.22 秒（パワーが 10^-12 になる）まで
    int endOf(const Item& it, int seatIndex, bool hasStop, double stop) const {
        const Class& c = cls[(size_t) it.cls];
        const long u = std::lrint((it.time - lead) / dt * kSub);
        const int o = (int) (((u % kSub) + kSub) % kSub), f0 = (int) ((u - o) / kSub), full = c.pat[(size_t) (seatIndex * kSub + o)].frames;
        if (hasStop && c.choked) { const int k = std::max((int) std::lrint(stop / dt) - f0, 1); if (k < full) return f0 + std::min(full, k + (int) (0.22 / dt)); }
        return f0 + full;
    }

    // to の区間（コマ off から frames コマ）に、打 1 つ分のパワーを足す（sign ＝ ±1）
    void add(double* to, int off, int frames, const Item& it, bool hasStop, double stop, double sign) const {
        const Class& c = cls[(size_t) it.cls];
        const int j = seat(c, it.level);
        const double g = sign * std::pow(10.0, std::min(it.level - c.pool[(size_t) j], kMaxBoost) / 10.0);
        const long u = std::lrint((it.time - lead) / dt * kSub);  // 四捨五入は、Python の round と同じ偶数への丸め
        const int o = (int) (((u % kSub) + kSub) % kSub), f0 = (int) ((u - o) / kSub);
        const Pattern& P = c.pat[(size_t) (j * kSub + o)];
        int keep = P.frames;
        if (hasStop && c.choked) { const int k = (int) std::lrint(stop / dt) - f0; if (k < P.frames) keep = std::max(k, 1); }
        const int a = std::max(f0, off), b = std::min(f0 + P.frames, off + frames);
        for (int t = a; t < b; ++t) {
            const int q = t - f0;
            double* out = to + (size_t) (t - off) * (size_t) B;
            if (q < keep) { const double* in = P.p.data() + (size_t) q * (size_t) B; for (int i = 0; i < B; ++i) out[i] += g * in[i]; }
            else {
                if (q - keep >= (int) release.size()) break;
                const double* in = P.p.data() + (size_t) (keep - 1) * (size_t) B; const double r = g * release[(size_t) (q - keep)];
                for (int i = 0; i < B; ++i) out[i] += r * in[i];
            }
        }
    }

    // コマ a〜b の聞こえの差。e は、コマ lo から frames コマぶんのパワー
    double distance(int a, int b, const double* e, int lo, int frames) {
        ++evals;
        const size_t N = (size_t) frames * (size_t) B;
        n.resize(N);
        const float *k0 = c0.data(), *k1 = c1.data();
        for (int t = 0; t < frames; ++t) {
            const double* in = e + (size_t) t * (size_t) B; float* out = n.data() + (size_t) t * (size_t) B;
            for (int i = 0; i < B; ++i) {
                const float v = (float) std::max(in[i], 0.0) * k1[i] + 0.5f, l = (powf23(v, expo) - 1.0f) * k0[i];
                out[i] = l > 0.0f ? l : 0.0f;
            }
        }
        const int K = (int) smooth.size();
        double sum = 0;
        s.resize((size_t) B);
        for (int t = a; t < b; ++t) {  // 前後のコマで均して、元との差を取る
            std::fill(s.begin(), s.end(), 0.0f);
            for (int k = 0; k < K; ++k) {
                const int q = t - lo - pad + k;  // 均す位置は、Python の側（EarRenderer._smooth）と同じ。1 コマずれると、差が 2 割大きく出る
                if (q < 0 || q >= frames) continue;
                const float w = smooth[(size_t) k]; const float* in = n.data() + (size_t) q * (size_t) B;
                for (int i = 0; i < B; ++i) s[(size_t) i] += w * in[i];
            }
            const float* g = target.data() + (size_t) t * (size_t) B; float* q = s.data();
            for (int i = 0; i < B; ++i) q[i] = std::abs(q[i] - g[i]);
            sum += sum4(q, B);
        }
        double v = sum / unit;
        if (onset > 0) {
            flux.assign(N, 0.0f); wide.resize((size_t) B);
            for (int t = lag; t < frames; ++t) { const float* p = n.data() + (size_t) t * (size_t) B; const float* q = n.data() + (size_t) (t - lag) * (size_t) B; float* f = flux.data() + (size_t) t * (size_t) B; for (int i = 0; i < B; ++i) f[i] = std::max(p[i] - q[i], 0.0f); }
            double miss = 0, extra = 0; const int h = tol / 2;
            for (int t = a; t < b; ++t) {
                std::fill(wide.begin(), wide.end(), 0.0f);
                for (int q = std::max(t - lo - h, 0); q <= std::min(t - lo + h, frames - 1); ++q) { const float* f = flux.data() + (size_t) q * (size_t) B; for (int i = 0; i < B; ++i) wide[(size_t) i] = std::max(wide[(size_t) i], f[i]); }
                const float *r = rise.data() + (size_t) t * (size_t) B, *rn = riseNear.data() + (size_t) t * (size_t) B, *f = flux.data() + (size_t) (t - lo) * (size_t) B; float *w = wide.data(), *q = s.data();
                for (int i = 0; i < B; ++i) { w[i] = std::max(r[i] - w[i], 0.0f); q[i] = std::max(f[i] - rn[i], 0.0f); }
                miss += sum4(w, B); extra += sum4(q, B);
            }
            v += onset * (miss + extra) / riseUnit;
        }
        return v;
    }

    void rebuild() {
        std::fill(E.begin(), E.end(), 0.0);
        for (size_t i = 0; i < items.size(); ++i) { const Item* nx = next((int) i); add(E.data(), 0, T, items[i], nx != nullptr, nx ? nx->time : 0, 1.0); }
    }
    const Item* next(int i) const { const auto& l = byClass[(size_t) items[(size_t) i].cls]; const size_t k = (size_t) pos[(size_t) i] + 1; return k < l.size() ? &items[(size_t) l[k]] : nullptr; }
    static int velocity(double level, const Class& c) { return (int) std::lrint(1 + 126 * std::clamp((level - c.lo) / std::max(c.hi - c.lo, 1e-6), 0.0, 1.0)); }
    double onGrid(int k, double level) const { if (!grid) return level; const Class& c = cls[(size_t) k]; return c.lo + (c.hi - c.lo) * (std::clamp(velocity(level, c), 1, 127) - 1) / 126.0; }
    void snap() {
        for (size_t k = 0; k < cls.size(); ++k) {
            if (byClass[k].empty()) continue;
            double lo = 1e9, hi = -1e9; for (int i : byClass[k]) { lo = std::min(lo, items[(size_t) i].level); hi = std::max(hi, items[(size_t) i].level); }
            cls[k].lo = std::min(lo, hi - 30.0); cls[k].hi = hi;
        }
        grid = true;
        for (auto& it : items) it.level = onGrid(it.cls, it.level);
        rebuild();
    }

    // 打 1 つの強さを、いちばん差の小さいものにする。動いたら true
    bool tryOptions(int index, const double* steps, int count, double stay) {
        Item& it = items[(size_t) index];
        const Item* nx = next(index);
        const int f0 = (int) std::lrint((it.time - lead) / dt), a = std::max(f0 - 1, 0);
        int b = std::min(f0 + window, T);
        if (b - a < 4) return false;
        // どの強さを試しても変わらない所（その打の音が、もう鳴っていない所）は、比べる値に同じだけ足されるので、見なくてよい
        double levels[32]; int nLevels = 0; levels[nLevels++] = it.level;
        for (int k = 0; k < count; ++k) if (steps[k] != 0.0) levels[nLevels++] = onGrid(it.cls, std::clamp(it.level + steps[k], it.start - 9.0, it.start + 9.0));
        int end = 0;
        for (int k = 0; k < nLevels; ++k) end = std::max(end, endOf(it, seat(cls[(size_t) it.cls], levels[k]), nx != nullptr, nx ? nx->time : 0));
        b = std::clamp(end + reach, a + 4, b);
        const int lo = std::max(a - reach, 0), hi = std::min(b + reach, T), frames = hi - lo;
        const size_t N = (size_t) frames * (size_t) B;
        base.assign(E.begin() + (std::ptrdiff_t) ((size_t) lo * (size_t) B), E.begin() + (std::ptrdiff_t) ((size_t) hi * (size_t) B));
        const double stop = nx ? nx->time : 0;
        add(base.data(), lo, frames, it, nx != nullptr, stop, -1.0);
        double best = 0, bestLevel = it.level; double tried[32]; int nTried = 0;
        for (int k = 0; k < nLevels; ++k) {
            const double level = levels[k];
            bool seen = false; for (int q = 0; q < nTried; ++q) seen |= tried[q] == level;
            if (seen) continue;
            tried[nTried++] = level;
            trial.assign(base.begin(), base.begin() + (std::ptrdiff_t) N);
            Item q = it; q.level = level;
            add(trial.data(), lo, frames, q, nx != nullptr, stop, 1.0);
            const double r = (level - it.start) / 6.0, v = distance(a, b, trial.data(), lo, frames) + stay * r * r;
            if (k == 0 || v < best - 1e-12) { best = v; bestLevel = level; }
        }
        if (bestLevel == it.level) return false;
        add(E.data(), 0, T, it, nx != nullptr, stop, -1.0);
        it.level = bestLevel;
        add(E.data(), 0, T, it, nx != nullptr, stop, 1.0);
        return true;
    }

    int sweep(const double* steps, int count, double stay) { int m = 0; for (size_t i = 0; i < items.size(); ++i) m += tryOptions((int) i, steps, count, stay); return m; }

    void refit(double stay) {
        static const double S[] = {-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6}, F[] = {-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, -0.5, -0.25, 0.25, 0.5};
        int passes = 3;
        if (!grid) {
            for (int p = 0; p < passes; ++p) if (sweep(S, 11, stay) < 0.02 * (double) items.size()) break;
            snap(); passes = 1;
        }
        for (int p = 0; p < passes; ++p) if (sweep(F, 15, stay) < 0.02 * (double) items.size()) break;
    }
};

}  // namespace refit
