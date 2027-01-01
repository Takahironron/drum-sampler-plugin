// 「強さの直し」の全部（元の音とキットと打 → 直した MIDI の強さと、強さの範囲）を C++ だけで。使い方は ../exp17_cpp.py の --whole。
// 3 つ目の引数を table にすると、強さの段ごとの「鳴らす音の表」も作る（強さの範囲は動かさない）。4 つ目は、強さが、測った大きさから離れる罰（無ければ 0.0001）。
#include "cover.hpp"
#include "guard.hpp"

#include <chrono>
#include <ctime>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>

using namespace refit;

int main(int argc, char** argv) try {
    if (argc < 3) { std::cerr << "refit_whole 入力 出力 [levels か table] [罰] [スレッドの数] [区間の秒数]\n"; return 2; }
    const bool withTable = argc > 3 && std::string(argv[3]) == "table";
    const double stay = argc > 4 ? std::stod(argv[4]) : 1e-4;
    const int threads = argc > 5 ? std::stoi(argv[5]) : 1;
    const double chunk = argc > 6 ? std::stod(argv[6]) : 0.0;
    if (threads > 1 && chunk < 3.5) throw std::runtime_error("スレッドを分けるなら、区間は 3.5 秒より長く");
    const auto wall = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    Reader r(argv[1]);
    const int sr = r.one<int32_t>();
    const double lead = r.one<double>();
    const int cover = r.one<int32_t>();  // 0 ＝ 渡されたキットのまま。n ＝ 渡された打の音から、種類ごとに n 音を選ぶ（cover.hpp）
    const auto x = r.many<double>((size_t) r.one<int64_t>());
    std::vector<std::vector<Sample>> kit((size_t) r.one<int32_t>());
    std::vector<Class> cls(kit.size());
    std::vector<std::vector<Take>> takes(kit.size());
    for (size_t j = 0; j < kit.size(); ++j) {
        cls[j].choked = r.one<int32_t>() != 0; cls[j].lo = r.one<double>(); cls[j].hi = r.one<double>();
        const size_t count = (size_t) r.one<int32_t>();
        if (cover > 0) {
            takes[j].resize(count);
            for (auto& q : takes[j]) { q.time = r.one<double>(); q.candidate = r.one<int32_t>() != 0; q.peakDb = r.one<double>(); q.audio = r.many<double>((size_t) r.one<int64_t>()); }
            continue;
        }
        kit[j].resize(count);
        for (auto& s : kit[j]) { s.peakDb = r.one<double>(); s.audio = r.many<double>((size_t) r.one<int64_t>()); }
    }
    const double w0 = wall();
    const auto t0 = std::clock();
    const Ear ear(sr);
    std::vector<std::vector<int>> chosen(kit.size());
    for (size_t j = 0; j < kit.size() && cover > 0; ++j) {
        chosen[j] = coverSounds(ear, takes[j], x, sr, lead, cover, threads);
        for (int k : chosen[j]) kit[j].push_back({takes[j][(size_t) k].peakDb, takes[j][(size_t) k].audio});
    }
    const double wc = wall();
    const auto tc = std::clock();
    Renderer R;
    prepare(R, ear, x, kit, lead, threads);
    R.useThreads(threads, chunk);
    for (size_t j = 0; j < kit.size(); ++j) { R.cls[j].choked = cls[j].choked; R.cls[j].lo = cls[j].lo; R.cls[j].hi = cls[j].hi; }
    const double w1 = wall();
    const auto t1 = std::clock();
    R.items.resize((size_t) r.one<int32_t>()); R.pos.resize(R.items.size());
    for (size_t i = 0; i < R.items.size(); ++i) {
        auto& it = R.items[i]; it.cls = r.one<int32_t>(); it.time = r.one<double>();
        const Class& c = R.cls[(size_t) it.cls];
        it.level = it.start = c.lo + (c.hi - c.lo) * (r.one<int32_t>() - 1) / 126.0;
        R.pos[i] = (int) R.byClass[(size_t) it.cls].size(); R.byClass[(size_t) it.cls].push_back((int) i);
    }
    if (r.one<int32_t>() != 0) {  // 「2 つ目の音」の守り: 種類ごとに、1 打の長さの上限と、分けたパートの音（守らない種類は空）
        std::vector<Part> parts(kit.size());
        for (auto& p : parts) { p.maxLen = r.one<double>(); p.audio = r.many<double>((size_t) r.one<int64_t>()); }
        setBars(R, kit, parts, sr, (double) x.size() / sr);
        if (const char* to = std::getenv("REFIT_DUMP_BARS")) {  // 確かめ用: 打ごとの「使わない」印
            std::ofstream f(to);
            for (const auto& b : R.bar) { for (char v : b) f << (v ? '1' : '0'); f << '\n'; }
        }
    }
    R.rebuild();
    R.onset = 1; const double first = R.distance(0, R.T, R.E.data(), 0, R.T);
    if (withTable) R.refitWithTable(stay);
    else {
        R.onset = 0; R.refit(stay);  // まず大きさだけ
        R.onset = 1; R.refit(stay);  // 次に立ち上がりも
    }
    const double last = R.distance(0, R.T, R.E.data(), 0, R.T);
    const double w2 = wall();
    const auto t2 = std::clock();
    std::ofstream o(argv[2], std::ios::binary);
    for (const auto& it : R.items) { const int32_t v = Renderer::velocity(it.level, R.cls[(size_t) it.cls]); o.write(reinterpret_cast<const char*>(&v), sizeof v); }
    for (const auto& c : R.cls) { o.write(reinterpret_cast<const char*>(&c.lo), sizeof c.lo); o.write(reinterpret_cast<const char*>(&c.hi), sizeof c.hi); }
    for (const auto& c : R.cls) for (int j : c.table) { const int32_t v = j; o.write(reinterpret_cast<const char*>(&v), sizeof v); }
    for (const auto& c : chosen) for (int j : c) { const int32_t v = j; o.write(reinterpret_cast<const char*>(&v), sizeof v); }  // 選んだ打の番号（種類の順、大きさの順）
    const auto sec = [](std::clock_t d) { return (double) d / CLOCKS_PER_SEC; };
    std::printf("%zu %ld %.3f %.3f %.6f %.6f %.3f %.3f %.3f %.3f\n", R.items.size(), R.evals(), sec(t1 - tc), sec(t2 - t1), first, last, sec(tc - t0), wc - w0, w1 - wc, w2 - w1);  // 打の数、試した回数、型を作る時間、直す時間（CPU の秒）、はじめと終わりの聞こえの差、音を選ぶ時間（CPU）、選ぶ・型・直すの時間（壁時計）
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
