// energy.hpp の確かめ: パートの音・元の音・（あれば）左右の差の半分・切り出す場所（1 つ目のファイル）→ 倍率を掛けた音（2 つ目のファイル）。使い方は ../exp36_energy.py の cpp
#include "energy.hpp"

#include <cstdio>
#include <ctime>
#include <fstream>

int main(int argc, char** argv) {
    if (argc < 3) return 2;
    std::ifstream f(argv[1], std::ios::binary);
    std::ofstream o(argv[2], std::ios::binary);
    int64_t head[6] = {};  // 窓、ホップ、音の長さ、場所の数、サンプリング周波数、左右の差があるか
    f.read(reinterpret_cast<char*>(head), sizeof head);
    std::vector<double> part((size_t) head[2]), x((size_t) head[2]), side(head[5] != 0 ? (size_t) head[2] : 0);
    f.read(reinterpret_cast<char*>(part.data()), (std::streamsize) (part.size() * sizeof(double)));
    f.read(reinterpret_cast<char*>(x.data()), (std::streamsize) (x.size() * sizeof(double)));
    f.read(reinterpret_cast<char*>(side.data()), (std::streamsize) (side.size() * sizeof(double)));
    std::vector<int64_t> at((size_t) (2 * head[3]));
    f.read(reinterpret_cast<char*>(at.data()), (std::streamsize) (at.size() * sizeof(int64_t)));
    if (! f) return 1;
    const auto t = std::clock();
    for (size_t i = 0; i < at.size(); i += 2) {
        const auto y = refit::louder(part, x, (double) head[4], (int) head[0], (int) head[1], at[i], at[i + 1], 0.25, 400.0, 2000.0, side.empty() ? nullptr : &side);
        o.write(reinterpret_cast<const char*>(y.data()), (std::streamsize) (y.size() * sizeof(double)));
    }
    std::printf("%.3f\n", (double) (std::clock() - t) / CLOCKS_PER_SEC);
    return 0;
}
