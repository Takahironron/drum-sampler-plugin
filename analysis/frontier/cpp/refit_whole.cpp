// 「強さの直し」の全部（元の音とキットと打 → 直した MIDI の強さと、強さの範囲）を C++ だけで。使い方は ../exp17_cpp.py の --whole。
// 3 つ目の引数を table にすると、強さの段ごとの「鳴らす音の表」も作る（強さの範囲は動かさない）。4 つ目は、強さが、測った大きさから離れる罰（無ければ 0.0001）。
#include "guard.hpp"

#include <ctime>
#include <cstdio>
#include <iostream>
#include <string>

using namespace refit;

int main(int argc, char** argv) try {
    if (argc < 3) { std::cerr << "refit_whole 入力 出力 [levels か table] [罰]\n"; return 2; }
    const bool withTable = argc > 3 && std::string(argv[3]) == "table";
    const double stay = argc > 4 ? std::stod(argv[4]) : 1e-4;
    Reader r(argv[1]);
    const int sr = r.one<int32_t>();
    const double lead = r.one<double>();
    const auto x = r.many<double>((size_t) r.one<int64_t>());
    std::vector<std::vector<Sample>> kit((size_t) r.one<int32_t>());
    std::vector<Class> cls(kit.size());
    for (size_t j = 0; j < kit.size(); ++j) {
        cls[j].choked = r.one<int32_t>() != 0; cls[j].lo = r.one<double>(); cls[j].hi = r.one<double>();
        kit[j].resize((size_t) r.one<int32_t>());
        for (auto& s : kit[j]) { s.peakDb = r.one<double>(); s.audio = r.many<double>((size_t) r.one<int64_t>()); }
    }
    const auto t0 = std::clock();
    Renderer R;
    prepare(R, Ear(sr), x, kit, lead);
    for (size_t j = 0; j < kit.size(); ++j) { R.cls[j].choked = cls[j].choked; R.cls[j].lo = cls[j].lo; R.cls[j].hi = cls[j].hi; }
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
    }
    R.rebuild();
    R.onset = 1; const double first = R.distance(0, R.T, R.E.data(), 0, R.T);
    if (withTable) R.refitWithTable(stay);
    else {
        R.onset = 0; R.refit(stay);  // まず大きさだけ
        R.onset = 1; R.refit(stay);  // 次に立ち上がりも
    }
    const double last = R.distance(0, R.T, R.E.data(), 0, R.T);
    const auto t2 = std::clock();
    std::ofstream o(argv[2], std::ios::binary);
    for (const auto& it : R.items) { const int32_t v = Renderer::velocity(it.level, R.cls[(size_t) it.cls]); o.write(reinterpret_cast<const char*>(&v), sizeof v); }
    for (const auto& c : R.cls) { o.write(reinterpret_cast<const char*>(&c.lo), sizeof c.lo); o.write(reinterpret_cast<const char*>(&c.hi), sizeof c.hi); }
    for (const auto& c : R.cls) for (int j : c.table) { const int32_t v = j; o.write(reinterpret_cast<const char*>(&v), sizeof v); }
    const auto sec = [](std::clock_t d) { return (double) d / CLOCKS_PER_SEC; };
    std::printf("%zu %ld %.3f %.3f %.6f %.6f\n", R.items.size(), R.evals, sec(t1 - t0), sec(t2 - t1), first, last);  // 打の数、試した回数、型を作る時間、直す時間（CPU の秒）、はじめと終わりの「耳」
    return 0;
} catch (const std::exception& e) { std::cerr << e.what() << "\n"; return 1; }
