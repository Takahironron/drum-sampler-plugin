// 打の強さの直し（analysis/frontier/exp6_refit.py の refit_levels）を C++ で書いた、時間と一致の試し。製品のコードではない。
// 使い方と結果は ../exp17_cpp.py。外のライブラリは使わない。入力は exp17_cpp.py が書くバイト列（帯域のパワーの型まで済んだもの）。
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

constexpr int kSub = 5;           // 1 コマの中の位置の数（earrender.SUB）
constexpr double kMaxBoost = 12;  // extract.MAX_BOOST_DB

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
        for (int t = 0; t < frames; ++t) {
            const double* in = e + (size_t) t * (size_t) B; float* out = n.data() + (size_t) t * (size_t) B;
            #pragma GCC ivdep
            for (int i = 0; i < B; ++i) {
                const float v = (float) std::max(in[i], 0.0) * c1[(size_t) i] + 0.5f;
                out[i] = std::max((std::exp(expo * std::log(v)) - 1.0f) * c0[(size_t) i], 0.0f);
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
            const float* g = target.data() + (size_t) t * (size_t) B; float d = 0;
            for (int i = 0; i < B; ++i) d += std::abs(s[(size_t) i] - g[i]);
            sum += d;
        }
        double v = sum / unit;
        if (onset > 0) {
            flux.assign(N, 0.0f); wide.resize((size_t) B);
            for (int t = lag; t < frames; ++t) { const float* p = n.data() + (size_t) t * (size_t) B; const float* q = n.data() + (size_t) (t - lag) * (size_t) B; float* f = flux.data() + (size_t) t * (size_t) B; for (int i = 0; i < B; ++i) f[i] = std::max(p[i] - q[i], 0.0f); }
            double miss = 0, extra = 0; const int h = tol / 2;
            for (int t = a; t < b; ++t) {
                std::fill(wide.begin(), wide.end(), 0.0f);
                for (int q = std::max(t - lo - h, 0); q <= std::min(t - lo + h, frames - 1); ++q) { const float* f = flux.data() + (size_t) q * (size_t) B; for (int i = 0; i < B; ++i) wide[(size_t) i] = std::max(wide[(size_t) i], f[i]); }
                const float *r = rise.data() + (size_t) t * (size_t) B, *rn = riseNear.data() + (size_t) t * (size_t) B, *f = flux.data() + (size_t) (t - lo) * (size_t) B; float m = 0, x = 0;
                for (int i = 0; i < B; ++i) { m += std::max(r[i] - wide[(size_t) i], 0.0f); x += std::max(f[i] - rn[i], 0.0f); }
                miss += m; extra += x;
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
        const int f0 = (int) std::lrint((it.time - lead) / dt), a = std::max(f0 - 1, 0), b = std::min(f0 + window, T);
        if (b - a < 4) return false;
        const int lo = std::max(a - reach, 0), hi = std::min(b + reach, T), frames = hi - lo;
        const size_t N = (size_t) frames * (size_t) B;
        base.assign(E.begin() + (std::ptrdiff_t) ((size_t) lo * (size_t) B), E.begin() + (std::ptrdiff_t) ((size_t) hi * (size_t) B));
        const double stop = nx ? nx->time : 0;
        add(base.data(), lo, frames, it, nx != nullptr, stop, -1.0);
        double best = 0, bestLevel = it.level; double tried[32]; int nTried = 0;
        for (int k = -1; k < count; ++k) {
            double level = it.level;
            if (k >= 0) {
                if (steps[k] == 0.0) continue;
                level = onGrid(it.cls, std::clamp(it.level + steps[k], it.start - 9.0, it.start + 9.0));
            }
            bool seen = false; for (int q = 0; q < nTried; ++q) seen |= tried[q] == level;
            if (seen) continue;
            tried[nTried++] = level;
            trial.assign(base.begin(), base.begin() + (std::ptrdiff_t) N);
            Item q = it; q.level = level;
            add(trial.data(), lo, frames, q, nx != nullptr, stop, 1.0);
            const double r = (level - it.start) / 6.0, v = distance(a, b, trial.data(), lo, frames) + stay * r * r;
            if (k < 0 || v < best - 1e-12) { best = v; bestLevel = level; }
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

}  // namespace

int main(int argc, char** argv) try {
    if (argc < 3) { std::cerr << "refit_bench 入力 出力\n"; return 2; }
    Reader r(argv[1]);
    Renderer R;
    R.B = r.one<int32_t>(); R.T = r.one<int32_t>(); R.pad = r.one<int32_t>(); R.tol = r.one<int32_t>(); R.lag = r.one<int32_t>(); R.window = r.one<int32_t>();
    R.dt = r.one<double>(); R.lead = r.one<double>(); R.unit = r.one<double>(); R.riseUnit = r.one<double>(); R.expo = (float) r.one<double>();
    const size_t N = (size_t) R.B * (size_t) R.T;
    R.c0 = r.many<float>((size_t) R.B); R.c1 = r.many<float>((size_t) R.B); R.smooth = r.many<float>((size_t) r.one<int32_t>());
    R.target = r.many<float>(N); R.rise = r.many<float>(N); R.riseNear = r.many<float>(N);
    R.release = r.many<double>((size_t) r.one<int32_t>());
    R.cls.resize((size_t) r.one<int32_t>()); R.byClass.resize(R.cls.size());
    for (auto& c : R.cls) {
        c.choked = r.one<int32_t>() != 0; c.pool = r.many<double>((size_t) r.one<int32_t>()); c.pat.resize(c.pool.size() * kSub);
        for (auto& p : c.pat) { p.frames = r.one<int32_t>(); p.p = r.many<double>((size_t) p.frames * (size_t) R.B); }
    }
    R.items.resize((size_t) r.one<int32_t>()); R.pos.resize(R.items.size());
    for (size_t i = 0; i < R.items.size(); ++i) { auto& it = R.items[i]; it.cls = r.one<int32_t>(); it.time = r.one<double>(); it.level = it.start = r.one<double>(); R.pos[i] = (int) R.byClass[(size_t) it.cls].size(); R.byClass[(size_t) it.cls].push_back((int) i); }
    R.E.assign(N, 0.0);
    const auto t0 = std::chrono::steady_clock::now(); const auto c0 = std::clock();
    R.rebuild();
    R.reach = std::max(R.pad + 1, R.lag + R.tol / 2 + 1);
    const double first = R.distance(0, R.T, R.E.data(), 0, R.T);
    R.onset = 0; R.refit(1e-4);  // まず大きさだけ
    R.onset = 1; R.refit(1e-4);  // 次に立ち上がりも
    const double last = R.distance(0, R.T, R.E.data(), 0, R.T);
    const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), cpu = double(std::clock() - c0) / CLOCKS_PER_SEC;
    std::ofstream o(argv[2], std::ios::binary);
    for (const auto& it : R.items) o.write(reinterpret_cast<const char*>(&it.level), sizeof it.level);
    std::printf("%zu %ld %.3f %.3f %.6f %.6f\n", R.items.size(), R.evals, wall, cpu, first, last);  // 打の数、試した回数、時間（壁時計、CPU）、最初の聞こえの差、最後の「耳」の差
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
