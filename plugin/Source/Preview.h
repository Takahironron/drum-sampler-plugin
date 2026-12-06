// プラグインの中の再生（プレビュー）: 「元のステム／再現」を、同じ位置で聞き比べる（計画書 5 章の原則 4。A/B ボタン）。
//
//   A = 元のステム: 読み込んだステムの音を、そのまま出す（ミキサーも、全体の音量も通さない。メインの出力にだけ）。
//   B = 再現:       打点（採譜の結果を、画面で直したもの）で、キットを鳴らす（DAW が同じ MIDI を送ったときと同じ音。ミキサーを通る）。
//
// ホストの再生とは別に動く（ホストが止まっていても鳴る）。再生している間は、A でも B でも、打点でキットを鳴らし続けて、
// 出す方だけを切り替える（10 ms で入れ替える）: 切り替えた瞬間から、もう片方が同じ位置で鳴っている（シンバルの余韻も途中から鳴る）。
// A を聞いている間は、キットの音（ホストの MIDI や、画面の試し打ちで鳴らした分も）は、どの出力にも出ない。止めている間は、
// キットの音はいつもどおり出る。
//
// キットの音量と、ステムの音量は、別々に持つ（どちらも 10 ms の坂で動かす）:
//   - A の途中で位置を飛ばす: ステムを消してから飛び、また出す。その間も、キットは出さない（裏で鳴らしていた音が漏れない）。
//   - A の途中で止める（か、終わりまで来る）: ステムを消す。裏で鳴らしていたキットの音は止めて（プロセッサーが、エンジンに
//     頼む。shouldChokeKit）、止まり切ってから、キットの音量を戻す。
//   - B の途中で止める: 新しい打を鳴らさないだけ（鳴っていた音は、最後まで鳴る。DAW を止めたときと同じ）。
//   - ステムの差し替え（と、ステムを遅らせる長さの変更）は、ステムが鳴っていれば、先に消してから取り込む。
//
// 時刻のそろえ方: キットの音は、ノートオンから leadSeconds 後に立ち上がる（プラグインは、この長さを遅れとしてホストに伝えている）。
// ステムも同じ長さだけ遅らせて出すので、A と B の立ち上がりは重なる。ステムとホストのサンプリング周波数が同じなら、A は、
// ステムのサンプルをそのまま（1 倍で）写したものになる。違うときは、4 点の補間で読む（確認用。高い方の周波数からの折り返しは取らない）。
//
// 実時間の決まり: 音を鳴らすスレッドの側（beginBlock 〜 endBlock）では、メモリの確保・解放・ロック待ちをしない。
// ステムと打点は Handoff で受け取る。再生・停止・A/B・位置の指定は、アトミックな変数で受け取る。
#pragma once

#include "Handoff.h"
#include "StemAudio.h"
#include "Transcription.h"

#include <atomic>

namespace drum
{
    enum class PreviewSource
    {
        stem = 0, // A: 元のステム
        kit = 1,  // B: 再現（キットを打点で鳴らす）
    };

    class Preview
    {
    public:
        static constexpr double fadeSeconds = 0.010;       // A/B の入れ替え、止めたときの消え方
        static constexpr double tailSeconds = 2.0;         // ステムが無いときの長さ: 最後の打から、この長さまで

        struct BlockHit
        {
            int sample = 0;   // ブロックの頭からの位置
            int note = 36;    // MIDI のノート番号
            int velocity = 100;
        };

        // ---- 音を鳴らすスレッド以外から（メッセージスレッド、ホストの準備の呼び出し） ----

        void setStem (std::shared_ptr<const StemAudio> stem) { stemHandoff.set (std::move (stem)); }
        void setHits (std::shared_ptr<const HitList> hits) { hitsHandoff.set (std::move (hits)); }
        /** キットの音の、ノートオンから立ち上がりまでの長さ（秒）。ステムを同じだけ遅らせる。 */
        void setLeadSeconds (double seconds) noexcept { leadSeconds.store (seconds); }
        /** ホストのサンプリング周波数（音を鳴らすスレッドは、次のブロックの頭で取り込む）。 */
        void prepare (double rate) noexcept { requestedRate.store (rate); }

        void setPlaying (bool shouldPlay) noexcept { playRequested.store (shouldPlay); }
        bool isPlaying() const noexcept { return playRequested.load(); }
        void setSource (PreviewSource s) noexcept { stemSelected.store (s == PreviewSource::stem); }
        PreviewSource source() const noexcept { return stemSelected.load() ? PreviewSource::stem : PreviewSource::kit; }
        /** 再生の位置を変える（秒）。 */
        void seek (double seconds) noexcept { seekRequest.store (juce::jmax (0.0, seconds)); }
        /** 再生の位置（秒）。位置を変える頼みが、まだ取り込まれていなければ、頼んだ位置。 */
        double position() const noexcept;

        /** 使い終わったステムと打点の一覧を解放する（プロセッサーのタイマーから）。 */
        void releaseUnused()
        {
            stemHandoff.releaseUnused();
            hitsHandoff.releaseUnused();
        }

        // ---- 音を鳴らすスレッドから。1 ブロックにつき、beginBlock → （打を鳴らす）→ applyKitGain → addStem → endBlock の順 ----

        /** ブロックの頭で呼ぶ: ステムと打点の差し替え、再生・停止、位置の指定を取り込み、このブロックで鳴らす打を決める。 */
        void beginBlock (int numSamples) noexcept;
        /** このブロックの頭で、鳴っているキットの音を止めるか（再生の途中で位置を飛ばした。A を聞いている途中で止めた）。 */
        bool shouldChokeKit() const noexcept { return chokeNow; }
        /** このブロックの中で鳴らす打の数と、その i 番目（位置の順）。 */
        int numBlockHits() const noexcept { return blockHitCount; }
        BlockHit blockHit (int i) const noexcept;
        /** キットの音（ミキサーの出力だけが入ったバッファ。全部の出力）に、キットの音量を掛ける（A を聞いている間は 0）。 */
        void applyKitGain (juce::AudioBuffer<float>& buffer, int numSamples) const noexcept;
        /** 元のステムを足す（right が nullptr なら、モノラルの出力: 左右の平均を left に足す）。 */
        void addStem (float* left, float* right, int numSamples) const noexcept;
        /** ブロックの終わりで呼ぶ: 位置を進める。 */
        void endBlock() noexcept;

    private:
        /** 0〜1 の音量を、ブロックをまたいで、まっすぐな坂で動かす。 */
        struct Ramp
        {
            Ramp() = default;
            explicit Ramp (float start) noexcept : value (start), target (start) {}

            float value = 0.0f; // ブロックの頭の値
            float target = 0.0f, step = 0.0f;
            int length = 0;     // 目標に着くまでのサンプル数（0 なら、動いていない）

            void begin (float newTarget, int fadeLength) noexcept;
            float at (int i) const noexcept { return i < length ? juce::jlimit (0.0f, 1.0f, value + step * (float) i) : target; }
            void end (int numSamples) noexcept;
            bool moving() const noexcept { return length > 0; }
        };

        juce::int64 hitSample (const Hit& h) const noexcept;
        juce::int64 lengthSamples() const noexcept;

        Handoff<StemAudio> stemHandoff;
        Handoff<HitList> hitsHandoff;
        std::atomic<double> requestedRate { 44100.0 };
        std::atomic<double> leadSeconds { 0.0 };
        std::atomic<bool> playRequested { false };
        std::atomic<bool> stemSelected { false };
        std::atomic<double> seekRequest { -1.0 };     // 負なら、頼みなし
        std::atomic<double> positionSeconds { 0.0 };  // 画面に見せる位置

        // ここから下は、音を鳴らすスレッドだけが触る
        double hostRate = 44100.0;
        juce::int64 playPosition = 0; // 再生の位置（ホストのサンプリング周波数でのサンプル数）
        juce::int64 pendingJump = -1; // 飛ぶ先（ステムの音を消してから飛ぶ）。負なら、なし
        int leadSamples = 0;
        int fadeSamples = 441;
        bool playing = false;         // このブロックで、打を鳴らすか
        bool rolling = false;         // このブロックで、位置が進むか（止めた後、ステムが消えるまでは進む）
        bool chokeNow = false;
        Ramp stemGain;                // ステムの音量（A を聞いている間は 1）
        Ramp kitGain { 1.0f };        // キットの音量（A を聞いている間は 0）
        int kitHold = 0;              // キットの音量を 0 のままにしておく、残りのサンプル数（止めた音が、止まり切るまで）
        int blockSamples = 0;
        size_t hitCursor = 0;         // 次に鳴らす打
        bool cursorValid = false;
        size_t blockFirstHit = 0;
        int blockHitCount = 0;
    };
}
