#pragma once

#include "KitModel.h"

#include <array>
#include <atomic>
#include <memory>
#include <vector>

// 音を鳴らすエンジン（計画書のモジュール `Engine` の最小版: SampleVoice、強さに合う音の選択、チョーク）。
// 鳴った音は、種類（kick、snare、hihat、tom、cymbal）ごとのモノラルの音として出す。その後の音量・定位・EQ・コンプと、
// 出力への振り分けは Mixer（Mixer.h）がする。
// 実時間の決まり: processBlock の中ではメモリ確保・ロック待ち・ファイル入出力をしない。
//
// 鳴らし方は Python の参照実装（analysis/drumeval/extract.py の `render_midi`）と同じで、1 サンプル単位で同じ結果になる
// （analysis/engine_parity.py と CI で確かめる）。鳴らし方を変えるときは両方を変える。
//   1. MIDI の強さ 1〜127 → 目標のピーク dB（その種類の levelLoDb 〜 levelHiDb に dB で線形）。
//   2. その種類の音のうち、ピークが目標に最も近い音を選ぶ（同じ近さなら、ピークの小さい方）。
//   3. 音量を目標に合わせる。持ち上げるのは maxBoostDb まで、下げる側は制限しない。
//   4. 音は頭から鳴らす。立ち上がりは leadSeconds 後に来る（プラグインはこの長さを遅れとしてホストに伝える）。
//   5. チョーク: 同じ種類の次の打の立ち上がり（ノートオンから leadSeconds 後）から、前の音を chokeFadeSeconds で止める（シンバル以外）。
//
// キットの寿命: キットを差し替えても、鳴っている音は、前のキットの音を最後まで（差し替えのときは 5 ms のフェードが終わるまで）読む。
// だから、キットは「使っているものが参照を持つ」形で生かしておく:
//   - 鳴っている音（SampleVoice）は、自分の音を持つキットへの参照を持つ。
//   - エンジンは、渡されたキットを全部、保管（kept）にも入れておく。音を鳴らすスレッドが参照を手放しても、保管の参照が残るので、
//     音を鳴らすスレッドの中でキットが解放されることは無い。
//   - だれも使わなくなったキット（参照が保管の 1 つだけ）は、`releaseUnusedKits` が解放する（音を鳴らすスレッド以外から呼ぶ）。
// 2026-12-06 までは、プロセッサーが「1 つ前のキット」だけを持っていて、差し替えが 2 回続くと、フェードの途中の音が、解放した後の
// キットを読んでいた（CI の Windows の pluginval が、16 回のうち 2 回、ここで落ちた。docs/phase0/結果/2026-12-06_段階3_ミキサーと個別出力.md）。
namespace kit
{
    class SampleVoice
    {
    public:
        // owner は、s を持つキット（鳴っている間、参照を持つ）
        void start (const std::shared_ptr<const KitModel>& owner, const Sample* s, double hostRate, float gain, int ownerPart, int strip) noexcept;
        // すぐに止めて、キットへの参照を手放す
        void stop() noexcept;
        // delaySamples 後から、fadeSamples かけて止める。すでに止めている途中なら何もしない
        void choke (int delaySamples, int fadeSamples) noexcept;
        // dest（モノラル）の頭から numSamples の分だけ、この音を足す
        void render (float* dest, int numSamples) noexcept;
        bool isActive() const noexcept { return sample != nullptr; }
        int owner() const noexcept { return ownerPart; }
        int strip() const noexcept { return stripIndex; } // 種類の番号（KitModel.h の stripForClass）
        juce::int64 startedAt() const noexcept { return startOrder; }

        static std::atomic<juce::int64> counter;

    private:
        std::shared_ptr<const KitModel> kitRef; // sample を持つキット（鳴っている間だけ）
        const Sample* sample = nullptr;
        double position = 0.0;
        double increment = 1.0;
        float gain = 1.0f;
        int chokeCountdown = -1; // 0 以上なら、このサンプル数の後にフェードを始める（-1 は止めていない）
        int fadePos = 0;
        int fadeLength = 1;
        int ownerPart = -1;
        int stripIndex = 0;
        juce::int64 startOrder = 0;
    };

    class SampleEngine
    {
    public:
        static constexpr int maxVoices = 32;
        static constexpr double maxBoostDb = 12.0;        // Python の MAX_BOOST_DB
        static constexpr double chokeFadeSeconds = 0.005; // Python の CHOKE_FADE_SEC

        // ---- 音を鳴らすスレッド以外から（メッセージスレッド、ホストの準備の呼び出し） ----

        // サンプリング周波数。音を鳴らすスレッドは、次のブロックの頭で取り込む。変わったときは、鳴っている音を止める
        // （音の進む速さを、前の周波数で決めてあるので）
        void prepare (double hostRate) noexcept;

        // 鳴らすキットを差し替える。音を鳴らすスレッドは、次のブロックの頭で新しいキットに切り替え、鳴っている音を 5 ms で止める
        void setKit (std::shared_ptr<const KitModel> kit);

        // だれも使わなくなったキットを解放する。まだ解放できない古いキット（鳴っている音が読んでいる、まだ切り替えていない、
        // ほかのだれかが参照を持っている）の数を返す。いまのキットは数えない
        int releaseUnusedKits();

        // ---- 音を鳴らすスレッドから ----

        void beginBlock() noexcept; // ブロックの頭で呼ぶ: サンプリング周波数と、保留中のキットを取り込む
        // velocity は MIDI の強さ（1〜127）
        void noteOn (int midiNote, int velocity) noexcept;
        // 鳴っている音を全部、5 ms で止める（プレビューで、再生の位置を飛ばしたとき）
        void chokeAll() noexcept;
        // 鳴っている音を numSamples の分だけ進めて、種類ごとの音に足す（parts のチャンネル = 種類の番号、位置は頭から）。
        // parts は numStrips 以上のチャンネルと、numSamples 以上の長さが要る
        void renderParts (juce::AudioBuffer<float>& parts, int numSamples) noexcept;

    private:
        void updateTimings() noexcept;

        std::array<SampleVoice, maxVoices> voices;
        std::shared_ptr<const KitModel> kit;          // 音を鳴らすスレッドが持つ
        std::shared_ptr<const KitModel> pendingKit;   // ロックで守る受け渡し
        juce::SpinLock pendingLock;
        std::vector<std::shared_ptr<const KitModel>> kept; // 渡されたキット（だれも使わなくなるまで）。keptLock で守る
        juce::CriticalSection keptLock;                    // 音を鳴らすスレッドは取らない
        std::atomic<double> requestedRate { 44100.0 };     // prepare が置き、音を鳴らすスレッドが取り込む
        double sampleRate = 44100.0;
        int leadSamples = 0;   // ノートオンから立ち上がりまで（キットの leadSeconds）
        int fadeSamples = 220; // チョークのフェード
    };
}
