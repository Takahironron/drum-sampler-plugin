// 打の強さの直し（analysis/frontier/exp6_refit.py の refit_levels と earrender.py の EarRenderer）と、強さの段ごとの「鳴らす音の表」
// （spread.py の Spread）を C++ で書いた下書き。製品のコードではない。
// 外のライブラリは使わない。入力は、元の音の大きさの表と、キットの音の型（帯域ごとのパワー）。型まで作る部分は ear.hpp。
#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>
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

// 0〜count−1 を、threads 本のスレッドで分け合う。f(番号, 何本目か)。どの番号をどのスレッドが受け持っても、答えが同じになる仕事にだけ使う
template <class F> void parallel(int count, int threads, F f) {
    std::atomic<int> next{0};
    const auto run = [&](int w) { for (int i; (i = next.fetch_add(1)) < count;) f(i, w); };
    std::vector<std::thread> more;
    for (int w = 1; w < std::min(threads, count); ++w) more.emplace_back(run, w);
    run(0);
    for (auto& t : more) t.join();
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
struct Class { bool choked = false; double lo = 0, hi = 0; std::vector<double> pool; std::vector<Pattern> pat; std::vector<int> table; };  // table: 強さ 1〜127 → 音の番号（空なら、一番近い音）
struct Item { int cls = 0; double time = 0, level = 0, start = 0; };

struct Scratch { std::vector<double> base, trial; std::vector<float> n, s, flux, wide; long evals = 0; };  // 作業場所（呼ぶたびに確保しない。スレッドごとに 1 つ）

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
    std::vector<std::vector<char>> bar;     // 打の番号 → 音ごとの「使わない」印（guard.hpp。空なら、どの音も使える）
    double barCost = 0.02;                  // 使わない音に当たるときの罰（guard.BAR）
    bool barred(int index, int seatIndex) const { return !bar.empty() && !bar[(size_t) index].empty() && bar[(size_t) index][(size_t) seatIndex] != 0; }
    std::vector<Scratch> work = std::vector<Scratch>(1);
    int threads = 1;      // 2 以上にするときは、chunkSec も決める
    double chunkSec = 0;  // 0 なら、打を時刻の順に直す。そうでなければ、曲をこの秒数ごとに区切った順に（eachItem）
    void useThreads(int count, double chunk) { threads = std::max(count, 1); chunkSec = chunk; work.resize((size_t) threads); }
    long evals() const { long v = 0; for (const auto& k : work) v += k.evals; return v; }

    // 全部の打に、1 つずつ f を行い、true の数を返す。区切るときは、偶数番目の区間を全部済ませてから、奇数番目。同じ番どうしの区間は、間が 1 区間あいている。1 つの打が
    // 読み書きするのは、音の長さ（2 秒まで）と、見る長さ（1 秒）の中だけなので、区間が 3 秒より長ければ、互いに関わらない ＝ 何本のスレッドで分けても、同じ答えになる
    template <class F> int eachItem(F f) {
        if (chunkSec <= 0) { int m = 0; for (size_t i = 0; i < items.size(); ++i) m += f((int) i, work[0]); return m; }
        std::atomic<int> m{0};
        for (int odd = 0; odd < 2; ++odd) {
            std::vector<std::vector<int>> part;
            for (size_t i = 0; i < items.size(); ++i) {
                const int q = (int) std::floor(items[i].time / chunkSec);
                if (q % 2 != odd) continue;
                if ((int) part.size() <= q / 2) part.resize((size_t) (q / 2) + 1);
                part[(size_t) (q / 2)].push_back((int) i);
            }
            parallel((int) part.size(), threads, [&](int p, int w) { int k = 0; for (int i : part[(size_t) p]) k += f(i, work[(size_t) w]); m += k; });
        }
        return m;
    }

    int seat(const Class& c, double level) const {
        return c.table.empty() ? nearest(c, level) : c.table[(size_t) (std::clamp(velocity(level, c), 1, 127) - 1)];
    }
    static int nearest(const Class& c, double level) {  // 強さに一番近いピークの音。同じ近さなら、小さい方（pool は小さい順）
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

    // to の区間（コマ off から frames コマ）に、打 1 つ分のパワーを足す（sign ＝ ±1）。which を渡すと、表ではなく、その番号の音で
    void add(double* to, int off, int frames, const Item& it, bool hasStop, double stop, double sign, int which = -1) const {
        const Class& c = cls[(size_t) it.cls];
        const int j = which >= 0 ? which : seat(c, it.level);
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
    double distance(int a, int b, const double* e, int lo, int frames) { return distance(a, b, e, lo, frames, work[0]); }
    double distance(int a, int b, const double* e, int lo, int frames, Scratch& room) const {
        auto &n = room.n, &s = room.s, &flux = room.flux, &wide = room.wide;
        ++room.evals;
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
    bool tryOptions(int index, const double* steps, int count, double stay, Scratch& room) {
        auto &base = room.base, &trial = room.trial;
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
            const double r = (level - it.start) / 6.0, v = distance(a, b, trial.data(), lo, frames, room) + stay * r * r + (barred(index, seat(cls[(size_t) it.cls], level)) ? barCost : 0.0);
            if (k == 0 || v < best - 1e-12) { best = v; bestLevel = level; }
        }
        if (bestLevel == it.level) return false;
        add(E.data(), 0, T, it, nx != nullptr, stop, -1.0);
        it.level = bestLevel;
        add(E.data(), 0, T, it, nx != nullptr, stop, 1.0);
        return true;
    }

    int sweep(const double* steps, int count, double stay) { return eachItem([&](int i, Scratch& k) { return tryOptions(i, steps, count, stay, k); }); }

    void refit(double stay) {
        static const double S[] = {-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6}, F[] = {-6, -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, -0.5, -0.25, 0.25, 0.5};
        int passes = 3;
        if (!grid) {
            for (int p = 0; p < passes; ++p) if (sweep(S, 11, stay) < 0.02 * (double) items.size()) break;
            snap(); passes = 1;
        }
        for (int p = 0; p < passes; ++p) if (sweep(F, 15, stay) < 0.02 * (double) items.size()) break;
    }

    // ---- 強さの段ごとの表（spread.py） ----

    static double slot(const Class& c, int k) { return c.lo + (c.hi - c.lo) * k / 126.0; }  // k 段目（0〜126）の大きさ（dB）

    // 1 打ずつ、近くの段（±8 段の全部と、もう少し離れた所）を試す
    int sweepNear(double stay) {
        return eachItem([&](int i, Scratch& room) {
            const Class& c = cls[(size_t) items[(size_t) i].cls];
            double steps[22]; int n = 0;
            for (int k = -8; k <= 8; ++k) if (k != 0) steps[n++] = k * ((c.hi - c.lo) / 126.0);
            for (double d : {-6.0, -4.0, -3.0, 3.0, 4.0, 6.0}) steps[n++] = d;
            return tryOptions(i, steps, n, stay, room);
        });
    }

    // その打を (音, 大きさ) のそれぞれで鳴らしたときの、近くの差（どれでも変わらない所の分は、数えない）。短すぎるときは空
    std::vector<double> costs(int index, const std::vector<std::pair<int, double>>& options, Scratch& room) const {
        auto &base = room.base, &trial = room.trial;
        const Item& it = items[(size_t) index];
        const Item* nx = next(index);
        const double stop = nx ? nx->time : 0;
        const int f0 = (int) std::lrint((it.time - lead) / dt), a = std::max(f0 - 1, 0);
        int b = std::min(f0 + window, T), end = 0;
        if (b - a < 4) return {};
        for (const auto& [j, level] : options) end = std::max(end, endOf(it, j, nx != nullptr, stop));
        b = std::clamp(std::max(end, endOf(it, seat(cls[(size_t) it.cls], it.level), nx != nullptr, stop)) + reach, a + 4, b);
        const int lo = std::max(a - reach, 0), hi = std::min(b + reach, T), frames = hi - lo;
        base.assign(E.begin() + (std::ptrdiff_t) ((size_t) lo * (size_t) B), E.begin() + (std::ptrdiff_t) ((size_t) hi * (size_t) B));
        add(base.data(), lo, frames, it, nx != nullptr, stop, -1.0);
        std::vector<double> out;
        for (const auto& [j, level] : options) {
            trial = base;
            Item q = it; q.level = level;
            add(trial.data(), lo, frames, q, nx != nullptr, stop, 1.0, j);
            out.push_back(distance(a, b, trial.data(), lo, frames, room) + (barred(index, j) ? barCost : 0.0));
        }
        return out;
    }

    // 種類 k の表を、打の求めに合わせて置き直す。返り値は、替えた段の数
    int fitTable(int k, double reachDb = 3.0, double width = 1.5, int sweeps = 3) {
        Class& c = cls[(size_t) k];
        const size_t J = c.pool.size();
        if (byClass[(size_t) k].size() < 2 || J < 2) return 0;
        constexpr double inf = std::numeric_limits<double>::infinity();
        std::vector<double> C, level, bend;  // C[打][音] ＝ いまの大きさのまま、その音で鳴らしたときの差
        const auto& list = byClass[(size_t) k];
        std::vector<std::vector<std::pair<int, double>>> tries(list.size());
        std::vector<std::vector<double>> found(list.size());
        parallel((int) list.size(), threads, [&](int q, int w) {  // ここは読むだけなので、どう分けてもよい
            const Item& it = items[(size_t) list[(size_t) q]];
            const int now = seat(c, it.level);
            auto& opts = tries[(size_t) q];
            for (int j = 0; j < (int) J; ++j) if (j == now || std::abs(c.pool[(size_t) j] - it.level) <= reachDb + width) opts.emplace_back(j, it.level);
            opts.emplace_back(now, it.level - 1.0); opts.emplace_back(now, it.level + 1.0);
            found[(size_t) q] = costs(list[(size_t) q], opts, work[(size_t) w]);
        });
        for (size_t at = 0; at < list.size(); ++at) {
            const Item& it = items[(size_t) list[at]];
            const auto& opts = tries[at];
            const std::vector<double>& v = found[at];
            if (v.empty()) continue;
            const int now = seat(c, it.level);
            const size_t n = opts.size() - 2;
            const size_t row = C.size();
            C.resize(row + J, inf);
            for (size_t q = 0; q < n; ++q) C[row + (size_t) opts[q].first] = v[q];
            level.push_back(it.level);
            bend.push_back((v[n] + v[n + 1]) / 2 - C[row + (size_t) now]);  // 1 dB ずらすと、どれだけ悪くなるか
        }
        const size_t N = level.size();
        if (N < 2) return 0;
        std::sort(bend.begin(), bend.end());
        const double w = std::max(N % 2 ? bend[N / 2] : 0.5 * (bend[N / 2 - 1] + bend[N / 2]), 1e-7);
        std::vector<double> pen(N * 127, inf), cost(N * 127), others(N);
        std::vector<int> table = c.table;
        for (size_t i = 0; i < N; ++i) for (int q = 0; q < 127; ++q) {
            const double d = slot(c, q) - level[i];
            if (std::abs(d) <= width) pen[i * 127 + (size_t) q] = w * d * d;
            cost[i * 127 + (size_t) q] = C[i * J + (size_t) table[(size_t) q]] + pen[i * 127 + (size_t) q];
        }
        int moved = 0;
        for (int s = 0; s < sweeps; ++s) {
            int m = 0;
            for (size_t q = 0; q < 127; ++q) {
                double near = inf, cur = 0;
                for (double p : c.pool) near = std::min(near, std::abs(p - slot(c, (int) q)));
                for (size_t i = 0; i < N; ++i) {
                    double o = 1e3;
                    for (size_t r = 0; r < 127; ++r) if (r != q) o = std::min(o, cost[i * 127 + r]);
                    others[i] = o; cur += std::min(o, cost[i * 127 + q]);
                }
                double best = inf; int bestSound = -1;
                for (size_t j = 0; j < J; ++j) {
                    if (std::abs(c.pool[j] - slot(c, (int) q)) > std::max(reachDb, near + 1e-9)) continue;
                    double tot = 0; for (size_t i = 0; i < N; ++i) tot += std::min(others[i], C[i * J + j] + pen[i * 127 + q]);
                    if (tot < best) { best = tot; bestSound = (int) j; }
                }
                if (bestSound >= 0 && best < cur - 1e-9) { table[q] = bestSound; ++m; }
                for (size_t i = 0; i < N; ++i) cost[i * 127 + q] = C[i * J + (size_t) table[q]] + pen[i * 127 + q];
            }
            moved += m;
            if (m == 0) break;
        }
        c.table = table;
        rebuild();
        return moved;
    }

    // 強さと、段の表を、交互に直す。強さの範囲（lo・hi）は、はじめのまま動かさない
    void refitWithTable(double stay, int rounds = 2) {
        for (auto& c : cls) { c.table.resize(127); for (int q = 0; q < 127; ++q) c.table[(size_t) q] = nearest(c, slot(c, q)); }
        grid = true;
        for (auto& it : items) it.level = onGrid(it.cls, it.level);
        rebuild();
        const double few = 0.02 * std::max((double) items.size(), 1.0);
        for (double w : {0.0, 1.0}) { onset = w; for (int p = 0; p < 2; ++p) if (sweepNear(stay) < few) break; }  // まず大きさだけ、次に立ち上がりも
        for (int r = 0; r < rounds; ++r) {
            int n = 0; for (size_t k = 0; k < cls.size(); ++k) n += fitTable((int) k);
            sweepNear(stay);
            if (n == 0) break;
        }
    }
};

}  // namespace refit
