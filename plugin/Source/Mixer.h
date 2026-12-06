#pragma once

#include "KitModel.h"

#include <array>

// パートごとのチャンネル（EQ → コンプ → 音量 → 定位）と、その行き先（メインの出力か、パートごとの個別の出力）。
// 計画書のモジュール `Engine` の「FX チェーン、バス、個別出力」の最小版（Phase 1 の段階 3）。
//
// 実時間の決まり: `applySettings` と `render` の中ではメモリ確保・ロック・ファイル入出力をしない。
//
// 既定の設定（EQ とコンプは切、音量 0 dB、定位は中央）では、入った音がそのまま左右に出る。
// このとき、メインの出力は Python の参照実装（analysis/drumeval/extract.py の `render_midi`）と同じ音になる（analysis/engine_parity.py）。
// 設定を変えたときの音は、Python の `analysis/drumeval/mixer.py` と同じ式で、同じ結果になる（engine_parity.py の「ミキサー」）。
// 式や既定値を変えるときは、両方を変える。
//
// Python と比べるのは、設定が止まっているときの音。鳴っている途中で設定を変えたときは、20 ms かけて新しい値に動かす
// （音量・定位・EQ の値は直線で、EQ とコンプの入・切は、通した音と通さない音を混ぜる割合で）。行き先の切り替えは、
// いったん音量を 0 まで下げてから行う。
namespace kit
{
    class SampleEngine;

    /** 1 つのチャンネルの設定。名前と既定値は Python の `mixer.StripSettings` と同じ。 */
    struct StripSettings
    {
        double gainDb = 0.0;  // 音量
        double pan = 0.0;     // 定位（−1 = 左、0 = 中央、+1 = 右）
        bool mute = false;
        bool solo = false;

        bool eqOn = false;
        double lowCutHz = 20.0;    // ローカット（12 dB/oct）。lowCutOffHz 以下なら通さない
        double lowGainDb = 0.0;    // 低域（シェルフ）
        double lowFreq = 100.0;
        double midGainDb = 0.0;    // 中域（ピーク）
        double midFreq = 1000.0;
        double midQ = 0.9;
        double highGainDb = 0.0;   // 高域（シェルフ）
        double highFreq = 8000.0;

        bool compOn = false;
        double thresholdDb = -18.0;
        double ratio = 4.0;
        double attackMs = 10.0;
        double releaseMs = 120.0;
        double makeupDb = 0.0;

        /** その種類の既定値（EQ の周波数が種類ごとに違う。ほかは同じ）。 */
        static StripSettings defaultsFor (int strip) noexcept;
    };

    constexpr double lowCutOffHz = 20.0;   // ローカットの周波数がこれ以下なら、ローカットを通さない
    constexpr double compKneeDb = 6.0;     // コンプの折れ目の幅（固定）
    constexpr double compFloor = 1.0e-6;   // コンプが見る大きさの下限（−120 dB）

    /** 2 次のフィルターの係数（a0 = 1 に正規化）。式は Audio EQ Cookbook（Robert Bristow-Johnson）のもの。 */
    struct BiquadCoefficients
    {
        double b0 = 1.0, b1 = 0.0, b2 = 0.0, a1 = 0.0, a2 = 0.0;
    };

    BiquadCoefficients lowCutCoefficients (double hz, double sampleRate) noexcept;                     // 12 dB/oct のハイパス（Q = 1/√2）
    BiquadCoefficients lowShelfCoefficients (double hz, double gainDb, double sampleRate) noexcept;    // Q = 1/√2
    BiquadCoefficients peakCoefficients (double hz, double gainDb, double q, double sampleRate) noexcept;
    BiquadCoefficients highShelfCoefficients (double hz, double gainDb, double sampleRate) noexcept;   // Q = 1/√2

    /** 定位 → 左右の倍率。中央で両方 1、端で片方が √2（足した強さが一定）。 */
    void panGains (double pan, double& left, double& right) noexcept;

    /** 2 次のフィルター（転置直接型 II。scipy.signal.lfilter と同じ計算の順）。 */
    class Biquad
    {
    public:
        void set (const BiquadCoefficients& c) noexcept { coeff = c; }
        void reset() noexcept { z1 = z2 = 0.0; }
        double process (double x) noexcept
        {
            const double y = coeff.b0 * x + z1;
            z1 = coeff.b1 * x + z2 - coeff.a1 * y;
            z2 = coeff.b2 * x - coeff.a2 * y;
            return y;
        }

    private:
        BiquadCoefficients coeff;
        double z1 = 0.0, z2 = 0.0;
    };

    /** 値を、決まったサンプル数で直線的に目標へ動かす（つまみを動かしたときに、音が段にならないように）。 */
    class Ramp
    {
    public:
        void reset (double v) noexcept { value = target = v; remaining = 0; }
        void setTarget (double t, int rampSamples) noexcept
        {
            if (juce::exactlyEqual (t, target))
                return;
            target = t;
            remaining = juce::jmax (1, rampSamples);
            step = (target - value) / (double) remaining;
        }
        double next() noexcept
        {
            if (remaining > 0)
            {
                value += step;
                if (--remaining == 0)
                    value = target;
            }
            return value;
        }
        void skip (int n) noexcept
        {
            if (remaining <= 0)
                return;
            if (n >= remaining)
            {
                value = target;
                remaining = 0;
            }
            else
            {
                value += step * (double) n;
                remaining -= n;
            }
        }
        bool isMoving() const noexcept { return remaining > 0; }
        double current() const noexcept { return value; }
        double targetValue() const noexcept { return target; }

    private:
        double value = 0.0, target = 0.0, step = 0.0;
        int remaining = 0;
    };

    /** 1 つのパートのチャンネル: モノラルの音 → EQ → コンプ → 音量 → 定位 → 左右。 */
    class ChannelStrip
    {
    public:
        void prepare (double sampleRate) noexcept;
        /** 状態（フィルター、コンプ）を消し、設定をすぐに目標の値にする。 */
        void reset (const StripSettings& s, bool audible) noexcept;
        /** 次の `process` からの目標の設定。`audible` はミュートとソロを合わせた結果（鳴らすなら true）。 */
        void setTarget (const StripSettings& s, bool audible) noexcept;
        /** 音量が 0 まで下がりきっているか（ミュート、ソロの外、行き先の切り替えの途中）。 */
        bool isSilent() const noexcept { return gain.current() <= 0.0 && ! gain.isMoving(); }
        /** `in`（モノラル、n サンプル）を通して、`left` と `right` に足す。`right` が nullptr なら、左右の平均を `left` に足す。
            `left` も nullptr なら、どこにも足さない（フィルターとコンプの状態と、動いている途中の値は進める）。 */
        void process (const float* in, float* left, float* right, int n) noexcept;

    private:
        void updateEqCoefficients() noexcept;
        void updatePanGains() noexcept;

        static constexpr int controlBlock = 32; // EQ の係数を作り直す間隔（つまみが動いている間だけ）

        double sampleRate = 44100.0;
        int rampSamples = 882; // 20 ms

        StripSettings settings;
        Ramp gain, pan, eqMix, compMix, makeupDb;
        Ramp lowCutHz, lowGainDb, lowFreq, midGainDb, midFreq, midQ, highGainDb, highFreq;
        bool lowCutActive = false;
        Biquad lowCut, lowShelf, mid, highShelf;
        double panLeft = 1.0, panRight = 1.0;

        // コンプ
        double thresholdDb = -18.0, slope = 0.75; // slope = 1 − 1/比
        double attackCoeff = 0.0, releaseCoeff = 0.0;
        double envelopeDb = 0.0; // いま下げている量（dB、0 以上）
    };

    /** 5 つのチャンネルと、ボイスを鳴らすための作業用のバッファ。 */
    class Mixer
    {
    public:
        /** 出力の数: メイン（0）と、種類ごとの個別の出力（1 + 種類の番号）。 */
        static constexpr int numOutputs = 1 + numStrips;

        struct Destination
        {
            float* left = nullptr;  // nullptr なら、その出力は無い（そこへ行く音は出さない）
            float* right = nullptr; // nullptr なら、モノラルの出力
        };

        /** メモリを確保する（音を鳴らす前に、メッセージスレッドか準備の呼び出しで）。 */
        void prepare (double sampleRate, int maxBlockSize);
        /** 状態を消し、いまの設定と行き先をすぐに反映する。 */
        void reset() noexcept;

        /** チャンネルの設定（ブロックの頭で、音を鳴らすスレッドから）。5 つとも設定してから `applySettings` を呼ぶ。 */
        void setSettings (int strip, const StripSettings& s) noexcept { pending[(size_t) strip] = s; }
        const StripSettings& settingsFor (int strip) const noexcept { return pending[(size_t) strip]; }
        /** その種類を、個別の出力に出すか（false ならメイン）。これも `applySettings` で反映する。 */
        void setSeparate (int strip, bool on) noexcept { wantSeparate[(size_t) strip] = on; }
        /** いま、その種類が個別の出力に出ているか（切り替えの途中は、前の行き先のまま）。 */
        bool isSeparate (int strip) const noexcept { return nowSeparate[(size_t) strip]; }
        /** 設定を各チャンネルに渡す（ソロがあれば、ソロのチャンネルだけを鳴らす）。行き先が変わるチャンネルは、
            音量を 0 まで下げてから切り替え、また上げる。 */
        void applySettings() noexcept;

        /** そのブロックの出力の先頭（0 = メイン、1 + 種類の番号 = その種類の個別の出力）。`render` の startSample は、ここからの位置。 */
        void setOutput (int output, Destination d) noexcept { outputs[(size_t) output] = d; }

        /** エンジンのボイスを numSamples の分だけ鳴らし、各チャンネルを通して、行き先の [startSample, startSample + numSamples) に足す。 */
        void render (SampleEngine& engine, int startSample, int numSamples) noexcept;

    private:
        bool anySolo() const noexcept;

        std::array<ChannelStrip, numStrips> strips;
        std::array<StripSettings, numStrips> pending;
        std::array<bool, numStrips> wantSeparate {};
        std::array<bool, numStrips> nowSeparate {}; // いまの行き先（切り替えの途中は、前のまま）
        std::array<Destination, numOutputs> outputs;
        juce::AudioBuffer<float> scratch; // チャンネルごとのモノラルの音（作業用）
        bool prepared = false;
    };
}
