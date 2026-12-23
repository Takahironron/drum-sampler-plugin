// NMFD（非負値行列因子分解の畳み込み版）によるドラムのパート分け。Python の参照実装 `analysis/drumeval/nmfd.py` の C++ 版。
//
//   ドラムのステムの振幅スペクトログラム V [F, T] を、パートごとのひな形 W[k] [F, L] と活性 H[k] [T] の畳み込みの和で近似する。
//   採譜の打点で活性を縛り（各打の窓の中だけ許す）、KL ダイバージェンスの乗法更新を回し、Wiener マスクで STFT をパートに分ける。
//   パートと残差の和は元の音に等しい。設定の意味と根拠は Python 側の説明を見る。
//
// Python と同じ結果を出す（倍精度。差は丸めの分だけ）。突き合わせる検査は analysis/analyze_parity.py。変えるときは両方を変える。
// 計算の順はスレッドの数に依らないので、何本で動かしても同じ結果になる。
// 比較用の古い設定（`nmfd.LEGACY`: 窓 "fixed"、縛り方 "ramp"）は移していない。
// JUCE に依らない（標準ライブラリだけ）。裏のスレッドで動かす。オーディオスレッドからは呼ばない。
#pragma once

#include "Types.h"

#include <array>
#include <functional>
#include <optional>
#include <vector>

namespace drum::analysis
{
    /** Python の `NMFDConfig`（製品の経路で使う項目）。 */
    struct NmfdConfig
    {
        int fftSize = 1024; // 2 のべき
        int hop = 256;
        int templateFrames = 20; // ひな形の長さ（フレーム。約 0.23 秒）
        int iterations = 40;
        int onsetHalfwidth = 2; // 窓を打点の何フレーム前から開けるか
        double offOnset = 1e-3; // 窓の外の活性に掛ける係数
        std::array<double, numCoarseClasses> maxWindowSec { { 1.0, 1.5, 1.0, 1.5, 4.0 } }; // 窓の長さの上限（kick, snare, hihat, tom, cymbal）
        bool residual = true; // 打点に縛られない残差の成分を 1 つ足す
        double residualPenalty = 0.5; // 残差の活性への罰
        std::array<double, numCoarseClasses> templateLowCutHz { { 0.0, 0.0, 300.0, 0.0, 200.0 } }; // ひな形に持たせない低域（0 なら切らない）
        double power = 1.0; // V = |X|^power
        double maskExponent = 2.0; // Wiener マスクの指数

        /** `nmfd.config_for (sr)`: 44.1 kHz 以上は窓 2048・ホップ 512、それ未満は 1024・256。 */
        static NmfdConfig forSampleRate (int sampleRate) noexcept;
    };

    /** 分離の確からしさ（`hitConfidence`）を出すための、フレームごとの値（Python の `separate (..., stats=...)`）。 */
    struct SeparationStats
    {
        int hop = 0;
        std::vector<int> parts; // `kept`／`claimed` の並び（残差は含まない）
        std::vector<std::vector<double>> kept, claimed; // [パート][フレーム]
    };

    struct Separation
    {
        std::vector<int> parts; // パートの並び（種類の番号）
        std::vector<std::vector<double>> audio; // `parts` と同じ順の波形（元と同じ長さ）
        std::vector<double> residual; // 残差（`config.residual` が false なら空）
        SeparationStats stats;
        std::array<double, 3> milliseconds { { 0.0, 0.0, 0.0 } }; // 所要時間: STFT と初期化、乗法更新、マスクと逆変換
        bool cancelled = false; // `progress` が false を返して途中で止めた（`audio` は空）
    };

    /** 進み具合（0〜1）を受け取る。false を返すと、解析を途中で止める。 */
    using Progress = std::function<bool (double)>;

    /** `nmfd.parts_for_hits`: タムの打が `minTomHits` 以上あればタムのパートも作る。 */
    std::vector<int> partsForHits (const std::vector<Hit>& hits, int minTomHits = 4);

    /** `nmfd.separate`: ドラムのステム（モノラル）をパートに分ける。`numThreads` が 0 以下ならコアの数（上限 8）。 */
    Separation separate (const std::vector<double>& x, int sampleRate, const std::vector<Hit>& hits, const NmfdConfig& config,
                         const std::vector<int>& parts, int numThreads = 0, const Progress& progress = {});

    /** `nmfd.hit_confidence`: 各打の分離の確からしさ（0〜1。`hits` と同じ順。パートの無い種類は値なし）。 */
    std::vector<std::optional<double>> hitConfidence (const SeparationStats& stats, const std::vector<Hit>& hits, int sampleRate,
                                                      double windowSec = 0.06);
}
