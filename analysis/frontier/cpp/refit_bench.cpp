// 打の強さの直しの、時間と一致の試し。使い方と結果は ../exp17_cpp.py。入力は exp17_cpp.py が書くバイト列（帯域のパワーの型まで済んだもの）。
#include "refit.hpp"

#include <chrono>
#include <cstdio>
#include <iostream>

using namespace refit;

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
    std::printf("%zu %ld %.3f %.3f %.6f %.6f\n", R.items.size(), R.evals(), wall, cpu, first, last);  // 打の数、試した回数、時間（壁時計、CPU）、最初の聞こえの差、最後の「耳」の差
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
