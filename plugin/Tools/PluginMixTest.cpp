// プラグインのプロセッサーを画面なしで動かして、ミキサーと出力まわり（Phase 1 の段階 3）を確かめる確認用のプログラム（DAW の代わり）。
//
// 使い方:
//   PluginMixTest <作業フォルダ> [--snapshots <フォルダ>]
//
// `--snapshots` を付けると、最後に画面（PluginEditor）も作り、ミキサーの各場面の見た目を PNG に書く（DAW 無しで画面を確かめる。
// 画面を作れる環境で。Linux は xvfb-run でよい）。このとき、画面の操作も確かめる: 「キットに保存」「キットから読む」のボタン、
// kit.json を画面に落としたときにキットのミックスも読むこと、キットが見つからないときの知らせ。
//
// 確かめること（1 つでも外れたら終了コード 1）:
//   1. パラメータ: 全体の音量 + 種類ごとに 20 個。ID に重なりが無い。個別出力の切り替えだけ、オートメーションの対象外
//   2. 出力の組み合わせ: メインはモノラルかステレオ、個別の出力は無効・モノラル・ステレオ。それ以外は断る
//   3. 既定の設定: メインの左右に全部の種類が出る。個別の出力を有効にしただけでは、メインの音は変わらない
//   4. 個別出力: 入にした種類だけが、その出力に出て、メインから抜ける。出力が無効ならメインに出る。モノラルの出力には左右の平均
//   5. 音量、定位、ミュート、ソロ、全体の音量（メインにだけ掛かる）
//   6. EQ とコンプ: パラメータの値が、ミキサー（Source/Mixer。Python の参照実装と突き合わせてある）に届く
//   7. 鳴っている途中の変更で、音が段にならない: 音量、全体の音量、EQ・コンプの入切、個別出力の切り替え
//   8. 状態の保存と復元: 全部のパラメータとキットの場所。キットが見つからないときは、仮の音で鳴らし、場所を覚えておく
//   9. ミックスの設定を、キットのフォルダ（mix.json）に書く・読む
//  10. 準備したより大きいブロック、ノートオン以外の MIDI（SysEx など）、別のサンプリング周波数
//  11. キットの差し替えと、鳴っている音: pluginval の「Automation」と同じ手順（準備し直して 1 ブロックだけ、を繰り返す）。
//      続けて差し替えても、鳴っている音のキットは、音が消えるまで残り、消えた後に解放される
//  12. 音を鳴らす処理（processBlock）の中で、メモリを確保も解放もしない（glibc の Linux だけ。malloc と free の呼び出しを数える）
//  13. 処理の重さ: 全部の種類の EQ とコンプを入れて、個別の出力も全部使ったときの、実時間に対する割合（目安を出す。25% を超えたら不合格。
//      検査を付けたビルドは、速さを見るビルドではないので、100% を超えたら不合格）
//
// メモリ検査（AddressSanitizer と UndefinedBehaviorSanitizer。cmake -DDRUM_SANITIZE=ON）を付けたビルドと、スレッドの検査
// （ThreadSanitizer。-DDRUM_SANITIZE=thread）を付けたビルドでも通す（CI の Linux）。読んではいけないメモリ（解放した後のキットなど）を
// 読むと、その場で止まる。2 つのスレッドが、鍵を掛けずに同じメモリを読み書きすると、警告が出て、終了コードが 0 でなくなる。
//
// 音は、このプログラムが作業フォルダに書くキット（種類ごとに、高さの違う減衰するサイン波）を使う。
#include <juce_audio_utils/juce_audio_utils.h>

#include "../Source/MixFile.h"
#include "../Source/MixParameters.h"
#include "../Source/Mixer.h"
#include "../Source/MixerPanel.h"
#include "../Source/PluginProcessor.h"
#include "../Source/SampleEngine.h"
#include "../Source/Text.h"
#include "Console.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

// ---- メモリの確保と解放の見張り（glibc だけ）: malloc の仲間と free を自分の関数に置き換えて、見張っている間の呼び出しを数える ----
// operator new と delete も、JUCE の HeapBlock（AudioBuffer、Array、String）も、最後は malloc の仲間と free を呼ぶ。
// メモリ検査（ASan）やスレッドの検査（TSan）を付けたビルドでは、検査の側が malloc を置き換えるので、数えない
// （置き換えが重なると、TSan のビルドは起動した所で落ちる）。検査を付けたことは、GCC はマクロで、Clang は __has_feature で知らせる。
#if defined (__SANITIZE_ADDRESS__) || defined (__SANITIZE_THREAD__)
 #define DRUM_BUILT_WITH_SANITIZER 1
#elif defined (__has_feature)
 #if __has_feature (address_sanitizer) || __has_feature (thread_sanitizer)
  #define DRUM_BUILT_WITH_SANITIZER 1
 #endif
#endif
#if defined (__GLIBC__) && ! defined (DRUM_BUILT_WITH_SANITIZER)
 #define DRUM_WATCH_ALLOCATIONS 1
 #include <cerrno>
extern "C"
{
    void* __libc_malloc (size_t);
    void* __libc_calloc (size_t, size_t);
    void* __libc_realloc (void*, size_t);
    void* __libc_memalign (size_t, size_t);
    void __libc_free (void*);
}
namespace
{
    thread_local int allocationWatchDepth = 0; // 0 より大きい間、このスレッドの確保と解放を数える
    std::atomic<int> watchedAllocations { 0 };
    std::atomic<int> watchedFrees { 0 };
    void countAllocation() noexcept
    {
        if (allocationWatchDepth > 0)
            watchedAllocations.fetch_add (1, std::memory_order_relaxed);
    }
    void countFree (void* p) noexcept
    {
        if (p != nullptr && allocationWatchDepth > 0)
            watchedFrees.fetch_add (1, std::memory_order_relaxed);
    }
}
extern "C"
{
    void* malloc (size_t size) { countAllocation(); return __libc_malloc (size); }
    void* calloc (size_t count, size_t size) { countAllocation(); return __libc_calloc (count, size); }
    void* realloc (void* p, size_t size) { countAllocation(); return __libc_realloc (p, size); }
    void* memalign (size_t alignment, size_t size) { countAllocation(); return __libc_memalign (alignment, size); }
    void* aligned_alloc (size_t alignment, size_t size) { countAllocation(); return __libc_memalign (alignment, size); }
    int posix_memalign (void** out, size_t alignment, size_t size)
    {
        countAllocation();
        void* p = __libc_memalign (alignment, size);
        if (p == nullptr)
            return ENOMEM;
        *out = p;
        return 0;
    }
    void free (void* p) { countFree (p); __libc_free (p); }
}
#else
 #define DRUM_WATCH_ALLOCATIONS 0
namespace
{
    int allocationWatchDepth = 0;
    std::atomic<int> watchedAllocations { 0 };
    std::atomic<int> watchedFrees { 0 };
}
#endif

namespace
{
    using drum::mix::Item;

    constexpr double sampleRate = 44100.0;
    constexpr int numStrips = kit::numStrips;
    constexpr int noteFor[numStrips] = { 36, 38, 42, 45, 49 }; // kick、snare、hihat、tom、cymbal
    constexpr int cymbal = 4;

    int failures = 0;

    // 文は UTF-8 の std::string で組み立てる（juce::String (const char*) は ASCII として読むので、日本語をそのまま渡さない）
    void check (bool ok, const std::string& what)
    {
        std::cout << (ok ? "  ○ " : "  × ") << what << std::endl;
        if (! ok)
            ++failures;
    }

    std::string text (const juce::String& s) { return s.toStdString(); }
    std::string sci (double value) { return juce::String (value, 2, true).toStdString(); }
    std::string fixed (double value, int decimals) { return juce::String (value, decimals).toStdString(); }

    struct AllocationWatch
    {
        AllocationWatch() noexcept { ++allocationWatchDepth; }
        ~AllocationWatch() noexcept { --allocationWatchDepth; }
    };

    // ---- 確認用のキット ----

    struct Tone
    {
        const char* cls;
        double hz, seconds, decaySeconds;
    };
    // シンバルは、長く続く 1 kHz（鳴っている途中で設定を変えたときの、音量の動き方を見るのに使う）
    constexpr Tone tones[numStrips] = { { "kick", 60.0, 0.5, 0.12 }, { "snare", 330.0, 0.4, 0.08 }, { "hihat", 6000.0, 0.2, 0.03 },
                                        { "tom", 110.0, 0.5, 0.15 }, { "cymbal", 1000.0, 1.2, 2.0 } };

    bool writeWav (const juce::File& file, const juce::AudioBuffer<float>& buffer, int bits)
    {
        juce::WavAudioFormat wav;
        file.deleteFile();
        std::unique_ptr<juce::OutputStream> stream = std::make_unique<juce::FileOutputStream> (file);
        auto writer = wav.createWriterFor (stream, juce::AudioFormatWriterOptions().withSampleRate (sampleRate)
                                                       .withNumChannels (buffer.getNumChannels()).withBitsPerSample (bits));
        return writer != nullptr && writer->writeFromAudioSampleBuffer (buffer, 0, buffer.getNumSamples());
    }

    /** 種類ごとに 1 音のキットを書いて、kit.json の場所を返す。 */
    juce::File writeTestKit (const juce::File& folder)
    {
        folder.createDirectory();
        auto* parts = new juce::DynamicObject();
        for (const auto& tone : tones)
        {
            const int n = (int) (tone.seconds * sampleRate);
            juce::AudioBuffer<float> buffer (1, n);
            const int fade = (int) (0.005 * sampleRate);
            for (int i = 0; i < n; ++i)
            {
                const double t = i / sampleRate;
                const double end = juce::jmin (1.0, (double) (n - 1 - i) / fade); // 終わりの 5 ms で 0 まで下げる
                buffer.setSample (0, i, (float) (0.5 * std::sin (juce::MathConstants<double>::twoPi * tone.hz * t) * std::exp (-t / tone.decaySeconds) * end));
            }
            const auto name = juce::String (tone.cls) + ".wav";
            if (! writeWav (folder.getChildFile (name), buffer, 24))
                return {};
            auto* layer = new juce::DynamicObject();
            layer->setProperty ("vel_lo", 1);
            layer->setProperty ("vel_hi", 127);
            layer->setProperty ("files", juce::Array<juce::var> { juce::var (name) });
            parts->setProperty (tone.cls, juce::Array<juce::var> { juce::var (layer) });
        }
        auto* root = new juce::DynamicObject();
        root->setProperty ("sr", (int) sampleRate);
        root->setProperty ("parts", juce::var (parts));
        root->setProperty ("lead_sec", 0.002);
        const auto kitJson = folder.getChildFile ("kit.json");
        return kitJson.replaceWithText (juce::JSON::toString (juce::var (root))) ? kitJson : juce::File();
    }

    // ---- DAW の代わり ----

    struct Event
    {
        int sample = 0;
        int note = 0;
        int velocity = 127;
    };

    using Signal = std::vector<float>;
    using Hook = std::function<void (int blockStart)>;
    using Processor = DrumSamplerAudioProcessor;

    const auto mono = juce::AudioChannelSet::mono();
    const auto stereo = juce::AudioChannelSet::stereo();
    const auto disabled = juce::AudioChannelSet::disabled();

    std::unique_ptr<Processor> makeProcessor (const juce::File& kitJson)
    {
        auto p = std::make_unique<Processor>();
        juce::String error;
        if (kitJson != juce::File() && ! p->loadKit (kitJson, error))
            check (false, "確認用のキットを読める " + text (error));
        return p;
    }

    /** 出力の組み合わせを決めて、鳴らす準備をする。aux は、種類ごとの個別の出力（5 つ）。 */
    bool prepare (Processor& p, const juce::AudioChannelSet& main, const std::array<juce::AudioChannelSet, numStrips>& aux,
                  double rate = sampleRate, int blockSize = 256)
    {
        auto layout = p.getBusesLayout();
        layout.outputBuses.getReference (0) = main;
        for (int i = 0; i < numStrips; ++i)
            layout.outputBuses.getReference (1 + i) = aux[(size_t) i];
        if (! p.setBusesLayout (layout))
            return false;
        p.setRateAndBufferSizeDetails (rate, blockSize);
        p.prepareToPlay (rate, blockSize);
        return true;
    }

    const std::array<juce::AudioChannelSet, numStrips> noAux { disabled, disabled, disabled, disabled, disabled };
    const std::array<juce::AudioChannelSet, numStrips> allAux { stereo, stereo, stereo, stereo, stereo };

    void setParam (Processor& p, const juce::String& id, float value)
    {
        if (auto* parameter = p.getState().getParameter (id))
            parameter->setValueNotifyingHost (parameter->convertTo0to1 (value));
        else
            check (false, "パラメータがある: " + text (id));
    }

    void setStrip (Processor& p, int strip, Item item, float value) { setParam (p, drum::mix::parameterId (strip, item), value); }

    float getStrip (Processor& p, int strip, Item item) { return p.getState().getRawParameterValue (drum::mix::parameterId (strip, item))->load(); }

    /** ミキサーが使う値（パラメータの値を、刻みの 10 進数に丸めたもの）。値を比べるときは、こちらを使う:
        ホストが持つ float の値（getStrip）は、コンパイラーや CPU（掛け算と足し算を 1 つの命令にまとめるか）で、最後の桁が変わる
        （-9 dB が -8.99999905 になる）。 */
    kit::StripSettings readStrip (Processor& p, int strip) { return drum::mix::attach (p.getState(), strip).read(); }

    bool sameSettings (const kit::StripSettings& a, const kit::StripSettings& b)
    {
        const auto eq = [] (double x, double y) { return juce::exactlyEqual (x, y); };
        return eq (a.gainDb, b.gainDb) && eq (a.pan, b.pan) && a.mute == b.mute && a.solo == b.solo && a.eqOn == b.eqOn
               && eq (a.lowCutHz, b.lowCutHz) && eq (a.lowGainDb, b.lowGainDb) && eq (a.lowFreq, b.lowFreq) && eq (a.midGainDb, b.midGainDb)
               && eq (a.midFreq, b.midFreq) && eq (a.midQ, b.midQ) && eq (a.highGainDb, b.highGainDb) && eq (a.highFreq, b.highFreq)
               && a.compOn == b.compOn && eq (a.thresholdDb, b.thresholdDb) && eq (a.ratio, b.ratio) && eq (a.attackMs, b.attackMs)
               && eq (a.releaseMs, b.releaseMs) && eq (a.makeupDb, b.makeupDb);
    }

    /** processBlock を blockSize ずつ回して、全部の出力のチャンネルを返す。extraMidi は、毎ブロックの頭に入れる（ノートオン以外）。 */
    juce::AudioBuffer<float> render (Processor& p, const std::vector<Event>& events, int numSamples, int blockSize = 256, const Hook& beforeBlock = {},
                                     const std::vector<juce::MidiMessage>& extraMidi = {})
    {
        const int channels = p.getTotalNumOutputChannels();
        juce::AudioBuffer<float> out (channels, numSamples);
        out.clear();
        juce::AudioBuffer<float> block (channels, blockSize);
        juce::MidiBuffer midi;
        for (int pos = 0; pos < numSamples; pos += blockSize)
        {
            const int n = juce::jmin (blockSize, numSamples - pos);
            juce::AudioBuffer<float> view (block.getArrayOfWritePointers(), channels, n);
            for (int ch = 0; ch < channels; ++ch) // ホストは、前の中身が残ったバッファを渡すことがある
                juce::FloatVectorOperations::fill (view.getWritePointer (ch), 0.25f, n);
            midi.clear();
            for (const auto& message : extraMidi)
                midi.addEvent (message, 0);
            for (const auto& e : events)
                if (e.sample >= pos && e.sample < pos + n)
                    midi.addEvent (juce::MidiMessage::noteOn (10, e.note, (juce::uint8) e.velocity), e.sample - pos);
            if (beforeBlock)
                beforeBlock (pos);
            {
                const AllocationWatch watch;
                p.processBlock (view, midi);
            }
            for (int ch = 0; ch < channels; ++ch)
                out.copyFrom (ch, pos, view, ch, 0, n);
        }
        return out;
    }

    /** その出力の ch 番目のチャンネル（出力が無効なら空）。 */
    Signal busChannel (const Processor& p, const juce::AudioBuffer<float>& out, int bus, int ch)
    {
        if (ch >= p.getChannelCountOfBus (false, bus))
            return {};
        const auto* data = out.getReadPointer (p.getChannelIndexInProcessBlockBuffer (false, bus, ch));
        return Signal (data, data + out.getNumSamples());
    }

    Signal scaled (const Signal& a, double gain)
    {
        Signal out (a.size());
        for (size_t i = 0; i < a.size(); ++i)
            out[i] = (float) (a[i] * gain);
        return out;
    }

    Signal add (const Signal& a, const Signal& b, double gainB = 1.0)
    {
        Signal out (a);
        for (size_t i = 0; i < out.size() && i < b.size(); ++i)
            out[i] = (float) (out[i] + gainB * b[i]);
        return out;
    }

    double peak (const Signal& a)
    {
        double m = 0.0;
        for (float v : a)
            m = std::max (m, (double) std::abs (v));
        return m;
    }

    double maxDiff (const Signal& a, const Signal& b)
    {
        if (a.size() != b.size())
            return 1.0e9;
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i)
            m = std::max (m, (double) std::abs (a[i] - b[i]));
        return m;
    }

    bool same (const Signal& a, const Signal& b, double tolerance = 2.0e-6) { return maxDiff (a, b) <= tolerance; }

    /** 完全な無音（どのサンプルも 0）。出力が無効で、チャンネルが無いときは false。 */
    bool silent (const Signal& a) { return ! a.empty() && peak (a) <= 0.0; }

    /** Mixer と SampleEngine を直に使って鳴らす（プロセッサーを通さない。メインの出力の左右）。 */
    std::array<Signal, 2> renderDirect (const std::shared_ptr<const kit::KitModel>& model, const kit::MixSettings& mix, const std::vector<Event>& events,
                                        int numSamples, int blockSize = 256)
    {
        const juce::ScopedNoDenormals noDenormals;
        kit::SampleEngine engine;
        engine.prepare (sampleRate);
        engine.setKit (model);
        kit::Mixer mixer;
        for (int s = 0; s < numStrips; ++s)
            mixer.setSettings (s, mix[(size_t) s]);
        mixer.prepare (sampleRate, blockSize);
        juce::AudioBuffer<float> out (2, numSamples);
        out.clear();
        mixer.setOutput (0, { out.getWritePointer (0), out.getWritePointer (1) });
        for (int pos = 0; pos < numSamples; pos += blockSize)
        {
            const int n = juce::jmin (blockSize, numSamples - pos);
            engine.beginBlock();
            mixer.applySettings();
            int cursor = pos;
            for (const auto& e : events)
            {
                if (e.sample < pos || e.sample >= pos + n)
                    continue;
                if (e.sample > cursor)
                {
                    mixer.render (engine, cursor, e.sample - cursor);
                    cursor = e.sample;
                }
                engine.noteOn (e.note, e.velocity);
            }
            if (pos + n > cursor)
                mixer.render (engine, cursor, pos + n - cursor);
        }
        return { Signal (out.getReadPointer (0), out.getReadPointer (0) + numSamples), Signal (out.getReadPointer (1), out.getReadPointer (1) + numSamples) };
    }

    // ---- 鳴っている途中の変更の見方 ----

    /** 変えた音と、変えていない音の比（変えていない音が小さすぎる所は −1）。 */
    std::vector<double> ratioTo (const Signal& changed, const Signal& reference, double floor = 0.02)
    {
        std::vector<double> ratio (reference.size(), -1.0);
        for (size_t i = 0; i < reference.size() && i < changed.size(); ++i)
            if (std::abs (reference[i]) > floor)
                ratio[i] = (double) changed[i] / (double) reference[i];
        return ratio;
    }

    struct RampShape
    {
        double first = 0.0, middle = 0.0, last = 0.0; // 始まり、ramp の半分の位置、ramp の後の比
        double largestStep = 0.0;                     // 隣の（比の取れた）サンプルとの差の最大
        bool monotonic = true;
    };

    /** [from, from + length + 余裕) の比の動き方。rising なら増える向き。 */
    RampShape rampShape (const std::vector<double>& ratio, int from, int length, bool rising)
    {
        RampShape shape;
        auto valueNear = [&] (int index)
        {
            for (int k = 0; k < 64; ++k)
                for (int i : { index + k, index - k })
                    if (i >= 0 && i < (int) ratio.size() && ratio[(size_t) i] >= 0.0)
                        return ratio[(size_t) i];
            return -1.0;
        };
        shape.first = valueNear (from);
        shape.middle = valueNear (from + length / 2);
        shape.last = valueNear (from + length + 64);
        double previous = -1.0;
        for (int i = from - 64; i < from + length + 128 && i < (int) ratio.size(); ++i)
        {
            const double r = i >= 0 ? ratio[(size_t) i] : -1.0;
            if (r < 0.0)
                continue;
            if (previous >= 0.0)
            {
                shape.largestStep = std::max (shape.largestStep, std::abs (r - previous));
                if (rising ? r < previous - 2.0e-3 : r > previous + 2.0e-3)
                    shape.monotonic = false;
            }
            previous = r;
        }
        return shape;
    }

    /** 1 周期ぶん（45 サンプル）ごとの大きさの比（changed / reference）。 */
    std::vector<double> envelopeRatio (const Signal& changed, const Signal& reference, int from, int to)
    {
        std::vector<double> out;
        const int window = 45;
        for (int start = from; start + window <= to && start + window <= (int) reference.size(); start += window)
        {
            double a = 0.0, b = 0.0;
            for (int i = start; i < start + window; ++i)
            {
                a = std::max (a, (double) std::abs (reference[(size_t) i]));
                b = std::max (b, (double) std::abs (changed[(size_t) i]));
            }
            out.push_back (a > 1.0e-4 ? b / a : -1.0);
        }
        return out;
    }

    int countBetween (const std::vector<double>& values, double lo, double hi)
    {
        int n = 0;
        for (double v : values)
            if (v > lo && v < hi)
                ++n;
        return n;
    }

    // ---- 画面の PNG（`--snapshots` のとき） ----

    void saveSnapshot (juce::Component& component, const juce::File& folder, const char* name)
    {
        juce::MessageManager::getInstance()->runDispatchLoopUntil (200); // 画面がタイマーで状態を読むのを待つ
        // 2 倍の大きさで、ソフトウェアで描く（画面や GPU の無い計算機でも、同じように描ける）
        const float scale = 2.0f;
        juce::Image image (juce::Image::ARGB, juce::roundToInt (scale * (float) component.getWidth()),
                           juce::roundToInt (scale * (float) component.getHeight()), true, juce::SoftwareImageType());
        {
            juce::Graphics g (image);
            g.addTransform (juce::AffineTransform::scale (scale));
            component.paintEntireComponent (g, true);
        }
        const auto file = folder.getChildFile (name);
        file.deleteFile();
        juce::FileOutputStream out (file);
        if (out.openedOk())
            juce::PNGImageFormat().writeImageToStream (image, out);
    }

    drum::MixerPanel* findMixerPanel (juce::Component& parent)
    {
        for (auto* child : parent.getChildren())
            if (auto* panel = dynamic_cast<drum::MixerPanel*> (child))
                return panel;
        return nullptr;
    }

    // その文字のボタンを押す（押せる状態のときだけ。押したときの処理を、その場で呼ぶ）
    bool pressButton (juce::Component& parent, const juce::String& buttonText)
    {
        for (auto* child : parent.getChildren())
            if (auto* button = dynamic_cast<juce::TextButton*> (child))
                if (button->getButtonText() == buttonText && button->isEnabled() && button->onClick != nullptr)
                {
                    button->onClick();
                    return true;
                }
        return false;
    }

    // 画面のどこかに、その文字を含む知らせが出ているか
    bool showsText (juce::Component& parent, const juce::String& part)
    {
        for (auto* child : parent.getChildren())
            if (auto* label = dynamic_cast<juce::Label*> (child))
                if (label->isVisible() && label->getText().contains (part))
                    return true;
        return false;
    }

    // ---- 検査 ----

    int run (juce::StringArray args)
    {
        drum::tools::useUtf8Console();
        juce::String snapshotText;
        if (const int flag = args.indexOf ("--snapshots"); flag >= 0 && flag + 1 < args.size())
        {
            snapshotText = args[flag + 1];
            args.removeRange (flag, 2);
        }
        if (args.size() != 1)
        {
            std::cerr << "使い方: PluginMixTest <作業フォルダ> [--snapshots <フォルダ>]" << std::endl;
            return 2;
        }
        const juce::ScopedJuceInitialiser_GUI juceInitialiser; // メッセージの仕組みを用意する（画面は、--snapshots のときだけ作る）
        const auto work = juce::File::getCurrentWorkingDirectory().getChildFile (args[0]);
        work.deleteRecursively();
        work.createDirectory();
        const auto kitJson = writeTestKit (work.getChildFile (drum::utf8 ("キット")));
        if (kitJson == juce::File())
        {
            std::cerr << "確認用のキットを書けない: " << work.getFullPathName().toRawUTF8() << std::endl;
            return 1;
        }

        // 打点: 1 秒の中に、全部の種類。鳴らす長さは、最後の音が鳴り終わるまで
        std::vector<Event> events;
        auto at = [] (double seconds) { return (int) (seconds * sampleRate); };
        events.push_back ({ at (0.0), noteFor[cymbal] });
        for (int k = 0; k < 8; ++k)
            events.push_back ({ at (0.125 * k) + 7, noteFor[2], k % 2 == 0 ? 127 : 90 });
        for (double t : { 0.0, 0.5 })
            events.push_back ({ at (t) + 3, noteFor[0] });
        for (double t : { 0.25, 0.75 })
            events.push_back ({ at (t), noteFor[1] });
        events.push_back ({ at (0.6), noteFor[3] });
        std::stable_sort (events.begin(), events.end(), [] (const Event& a, const Event& b) { return a.sample < b.sample; });
        const int length = at (2.5);
        auto eventsOf = [&] (int strip)
        {
            std::vector<Event> out;
            for (const auto& e : events)
                if (e.note == noteFor[strip])
                    out.push_back (e);
            return out;
        };

        // もとになる音: 既定の設定での、全部の種類（full）と、種類ごと（solo）
        Signal full;
        std::array<Signal, numStrips> solo;
        std::cout << "1. パラメータ" << std::endl;
        {
            auto p = makeProcessor (kitJson);
            std::set<juce::String> ids;
            int automatable = 0, notAutomatable = 0;
            for (auto* parameter : p->getParameters())
            {
                if (auto* withId = dynamic_cast<juce::AudioProcessorParameterWithID*> (parameter))
                    ids.insert (withId->paramID);
                (parameter->isAutomatable() ? automatable : notAutomatable)++;
            }
            const int expected = 1 + numStrips * drum::mix::numItems;
            check (p->getParameters().size() == expected && (int) ids.size() == expected,
                   "パラメータは " + std::to_string (expected) + " 個で、ID に重なりが無い（" + std::to_string (p->getParameters().size()) + " 個）");
            check (notAutomatable == numStrips && ! p->getState().getParameter ("kick_out")->isAutomatable(),
                   "個別出力の切り替え（5 個）だけ、オートメーションの対象外");
            check (ids.count ("gain") == 1 && ids.count ("kick_gain") == 1 && ids.count ("snare_eq_mid_freq") == 1 && ids.count ("cymbal_comp_makeup") == 1,
                   "ID は「種類_項目」（kick_gain、snare_eq_mid_freq、cymbal_comp_makeup）");
            // どの項目がずれたかを出す（ずれは、float と範囲の計算の分のことが多いので、桁を多めに）
            std::string defaultsOff;
            for (int s = 0; s < numStrips; ++s)
            {
                const auto want = kit::StripSettings::defaultsFor (s);
                const auto params = drum::mix::attach (p->getState(), s);
                const auto got = params.read();
                const auto number = [&] (const char* name, double a, double b)
                {
                    if (juce::exactlyEqual (a, b) && std::signbit (a) == std::signbit (b))
                        return;
                    std::ostringstream line;
                    line.precision (17);
                    line << " " << kit::stripName (s) << "." << name << "=" << a << "（" << b << " のはず）";
                    defaultsOff += line.str();
                };
                const auto flag = [&] (const char* name, bool a, bool b)
                {
                    if (a != b)
                        defaultsOff += std::string (" ") + kit::stripName (s) + "." + name;
                };
                number ("gainDb", got.gainDb, want.gainDb);
                number ("pan", got.pan, want.pan);
                number ("lowCutHz", got.lowCutHz, want.lowCutHz);
                number ("lowGainDb", got.lowGainDb, want.lowGainDb);
                number ("lowFreq", got.lowFreq, want.lowFreq);
                number ("midGainDb", got.midGainDb, want.midGainDb);
                number ("midFreq", got.midFreq, want.midFreq);
                number ("midQ", got.midQ, want.midQ);
                number ("highGainDb", got.highGainDb, want.highGainDb);
                number ("highFreq", got.highFreq, want.highFreq);
                number ("thresholdDb", got.thresholdDb, want.thresholdDb);
                number ("ratio", got.ratio, want.ratio);
                number ("attackMs", got.attackMs, want.attackMs);
                number ("releaseMs", got.releaseMs, want.releaseMs);
                number ("makeupDb", got.makeupDb, want.makeupDb);
                flag ("mute", got.mute, want.mute);
                flag ("solo", got.solo, want.solo);
                flag ("eqOn", got.eqOn, want.eqOn);
                flag ("compOn", got.compOn, want.compOn);
                flag ("separateOut", params.isOn (Item::separateOut), false);
            }
            check (defaultsOff.empty(), "パラメータの既定値は、ミキサーの既定値（StripSettings::defaultsFor）とちょうど同じ（0 dB は 0、0.9 は 0.9）" + defaultsOff);
            check (p->getState().getParameter ("kick_eq_lowcut")->getCurrentValueAsText() == "Off", "ローカットのいちばん下は「Off」と表示する");

            // ホストは、つまみの位置（0〜1）で値を送ってくる。どの位置でも、読んだ値は、刻みの上のきりのよい 10 進数（-1.5、4000）で、
            // ホストが持つ値（float。-1.4999962 のように少しずれている）のすぐ隣
            juce::Random random (20261206);
            int tested = 0, offGrid = 0, farFromHost = 0;
            double worst = 0.0;
            for (int round = 0; round < 200; ++round)
            {
                for (auto* parameter : p->getParameters())
                    parameter->setValueNotifyingHost (random.nextFloat());
                for (int s = 0; s < numStrips; ++s)
                {
                    const auto params = drum::mix::attach (p->getState(), s);
                    const auto got = params.read();
                    const std::pair<Item, double> numbers[] = {
                        { Item::gain, got.gainDb }, { Item::pan, got.pan }, { Item::lowCut, got.lowCutHz }, { Item::lowGain, got.lowGainDb },
                        { Item::lowFreq, got.lowFreq }, { Item::midGain, got.midGainDb }, { Item::midFreq, got.midFreq }, { Item::midQ, got.midQ },
                        { Item::highGain, got.highGainDb }, { Item::highFreq, got.highFreq }, { Item::threshold, got.thresholdDb }, { Item::ratio, got.ratio },
                        { Item::attack, got.attackMs }, { Item::release, got.releaseMs }, { Item::makeup, got.makeupDb }
                    };
                    for (const auto& [item, value] : numbers)
                    {
                        const auto interval = (double) p->getState().getParameter (drum::mix::parameterId (s, item))->getNormalisableRange().interval;
                        const double scale = std::round (1.0 / interval); // 刻み 1 → 1、0.1 → 10、0.01 → 100
                        const double off = std::abs (value - (double) params.get (item)) / interval;
                        ++tested;
                        offGrid += juce::exactlyEqual (value, std::round (value * scale) / scale) ? 0 : 1;
                        farFromHost += off < 0.01 ? 0 : 1;
                        worst = std::max (worst, off);
                    }
                }
            }
            check (tested == 200 * numStrips * 15 && offGrid == 0 && farFromHost == 0,
                   "つまみをどの位置にしても、読んだ値は刻みの上の 10 進数で、ホストが持つ値とのずれは刻みの 1/100 未満（" + std::to_string (tested)
                       + " 個。いちばん大きいずれは刻みの " + sci (worst) + " 倍）");
        }

        std::cout << "2. 出力の組み合わせ" << std::endl;
        {
            auto p = makeProcessor (kitJson);
            check (p->getBusCount (false) == 1 + numStrips && p->getBusCount (true) == 0, "出力は 6 系統（メインと、種類ごと）。入力は無い");
            check (p->getBus (false, 0)->isEnabled() && ! p->getBus (false, 1)->isEnabled() && p->getTotalNumOutputChannels() == 2,
                   "既定では、メイン（ステレオ）だけが有効");
            auto layout = p->getBusesLayout();
            auto supported = [&] (const juce::AudioChannelSet& main, const juce::AudioChannelSet& aux)
            {
                auto l = layout;
                l.outputBuses.getReference (0) = main;
                l.outputBuses.getReference (2) = aux;
                return p->checkBusesLayoutSupported (l);
            };
            check (supported (stereo, stereo) && supported (stereo, mono) && supported (mono, disabled) && supported (mono, stereo),
                   "メインはモノラルかステレオ、個別の出力は無効・モノラル・ステレオ");
            check (! supported (disabled, stereo) && ! supported (juce::AudioChannelSet::create5point1(), disabled) && ! supported (stereo, juce::AudioChannelSet::quadraphonic()),
                   "メインの無効と、3 チャンネル以上の出力は断る");
            check (prepare (*p, stereo, allAux) && p->getTotalNumOutputChannels() == 12 && p->separateOutputEnabled (0) && p->separateOutputEnabled (4),
                   "全部の出力を有効にできる（12 チャンネル）");
        }

        std::cout << "3. 既定の設定" << std::endl;
        {
            auto p = makeProcessor (kitJson);
            check (prepare (*p, stereo, noAux), "メインだけで準備できる");
            check (p->getLatencySamples() == 88, "キットの音の頭から立ち上がりまで（2 ms = 88 サンプル）を、遅れとして伝える");
            const auto out = render (*p, events, length);
            full = busChannel (*p, out, 0, 0);
            check (peak (full) > 0.3 && same (full, busChannel (*p, out, 0, 1), 0.0), "メインの左右に、同じ音が出る（ピーク " + fixed (peak (full), 3) + "）");
            check (peak (Signal (full.end() - 2000, full.end())) < 1.0e-6, "最後は鳴り終わっている");
            Signal sum (full.size(), 0.0f);
            for (int s = 0; s < numStrips; ++s)
            {
                auto q = makeProcessor (kitJson);
                prepare (*q, stereo, noAux);
                solo[(size_t) s] = busChannel (*q, render (*q, eventsOf (s), length), 0, 0);
                sum = add (sum, solo[(size_t) s]);
            }
            check (peak (solo[0]) > 0.3 && peak (solo[4]) > 0.3 && same (sum, full), "種類ごとに鳴らした音を足すと、全部を鳴らした音になる（差 " + sci (maxDiff (sum, full)) + "）");

            auto all = makeProcessor (kitJson);
            prepare (*all, stereo, allAux);
            const auto wide = render (*all, events, length);
            bool auxSilent = true;
            for (int s = 0; s < numStrips; ++s)
                auxSilent = auxSilent && silent (busChannel (*all, wide, 1 + s, 0)) && silent (busChannel (*all, wide, 1 + s, 1));
            check (same (busChannel (*all, wide, 0, 0), full, 0.0) && auxSilent, "個別の出力を有効にしただけでは、メインの音は変わらない（個別の出力は無音）");
        }

        std::cout << "4. 個別出力" << std::endl;
        {
            auto p = makeProcessor (kitJson);
            prepare (*p, stereo, allAux);
            setStrip (*p, 0, Item::separateOut, 1.0f);
            p->prepareToPlay (sampleRate, 256);
            auto out = render (*p, events, length);
            bool othersSilent = true;
            for (int s = 1; s < numStrips; ++s)
                othersSilent = othersSilent && silent (busChannel (*p, out, 1 + s, 0));
            check (same (busChannel (*p, out, 1, 0), solo[0]) && same (busChannel (*p, out, 1, 1), solo[0]) && othersSilent,
                   "入にした種類（kick）が、その出力に出る");
            check (same (busChannel (*p, out, 0, 0), add (full, solo[0], -1.0)), "メインからは、その種類が抜ける");

            for (int s = 1; s < numStrips; ++s)
                setStrip (*p, s, Item::separateOut, 1.0f);
            p->prepareToPlay (sampleRate, 256);
            out = render (*p, events, length);
            bool each = silent (busChannel (*p, out, 0, 0)) && silent (busChannel (*p, out, 0, 1));
            for (int s = 0; s < numStrips; ++s)
                each = each && same (busChannel (*p, out, 1 + s, 0), solo[(size_t) s]) && same (busChannel (*p, out, 1 + s, 1), solo[(size_t) s]);
            check (each, "5 つとも入にすると、メインは無音で、それぞれの出力にその種類だけが出る");

            auto q = makeProcessor (kitJson);
            setStrip (*q, 0, Item::separateOut, 1.0f);
            prepare (*q, stereo, noAux);
            check (! q->separateOutputEnabled (0) && same (busChannel (*q, render (*q, events, length), 0, 0), full, 0.0),
                   "出力が無効なら、入にしてもメインに出る（音は消えない）");

            auto m = makeProcessor (kitJson);
            setStrip (*m, 1, Item::separateOut, 1.0f);
            setStrip (*m, 1, Item::pan, -1.0f);
            check (prepare (*m, stereo, { disabled, mono, disabled, disabled, disabled }) && m->getTotalNumOutputChannels() == 3, "個別の出力をモノラルにできる");
            out = render (*m, events, length);
            check (same (busChannel (*m, out, 2, 0), scaled (solo[1], std::sqrt (0.5))) && same (busChannel (*m, out, 0, 0), add (full, solo[1], -1.0)),
                   "モノラルの出力には、左右の平均が出る（左いっぱいに振った音は −3 dB）");
        }

        std::cout << "5. 音量、定位、ミュート、ソロ、全体の音量" << std::endl;
        {
            const double minus6 = std::pow (10.0, -6.0 / 20.0);
            auto p = makeProcessor (kitJson);
            setStrip (*p, 3, Item::gain, -6.0f);
            setStrip (*p, 0, Item::pan, -1.0f);
            prepare (*p, stereo, noAux);
            auto out = render (*p, events, length);
            const auto base = add (add (full, solo[3], minus6 - 1.0), solo[0], -1.0); // tom を −6 dB に、kick を抜いたもの
            check (same (busChannel (*p, out, 0, 0), add (base, solo[0], std::sqrt (2.0))) && same (busChannel (*p, out, 0, 1), base),
                   "音量（tom −6 dB）と定位（kick を左いっぱい: 左が +3 dB、右は無音）");

            auto monoMain = makeProcessor (kitJson);
            setStrip (*monoMain, 0, Item::pan, -1.0f);
            check (prepare (*monoMain, mono, noAux) && monoMain->getTotalNumOutputChannels() == 1, "メインをモノラルにできる");
            check (same (busChannel (*monoMain, render (*monoMain, events, length), 0, 0), add (add (full, solo[0], -1.0), solo[0], std::sqrt (0.5))),
                   "モノラルのメインには、左右の平均が出る");

            auto muted = makeProcessor (kitJson);
            setStrip (*muted, 1, Item::mute, 1.0f);
            prepare (*muted, stereo, noAux);
            check (same (busChannel (*muted, render (*muted, events, length), 0, 0), add (full, solo[1], -1.0)), "ミュート（snare が抜ける）");

            auto soloed = makeProcessor (kitJson);
            setStrip (*soloed, 2, Item::solo, 1.0f);
            setStrip (*soloed, 0, Item::solo, 1.0f);
            setStrip (*soloed, 3, Item::solo, 1.0f);
            setStrip (*soloed, 3, Item::mute, 1.0f);
            prepare (*soloed, stereo, noAux);
            check (same (busChannel (*soloed, render (*soloed, events, length), 0, 0), add (solo[2], solo[0])),
                   "ソロ（hihat と kick だけが鳴る。ソロでもミュートなら鳴らない）");

            auto master = makeProcessor (kitJson);
            setParam (*master, "gain", -6.0f);
            setStrip (*master, 0, Item::separateOut, 1.0f);
            prepare (*master, stereo, allAux);
            out = render (*master, events, length);
            check (same (busChannel (*master, out, 0, 0), scaled (add (full, solo[0], -1.0), minus6)) && same (busChannel (*master, out, 1, 0), solo[0]),
                   "全体の音量（−6 dB）は、メインにだけ掛かる（個別の出力はそのまま）");
        }

        std::cout << "6. EQ とコンプ" << std::endl;
        {
            auto p = makeProcessor (kitJson);
            const std::pair<Item, float> kick[] = { { Item::eqOn, 1.0f }, { Item::lowCut, 40.0f }, { Item::lowGain, 6.0f }, { Item::lowFreq, 80.0f },
                                                    { Item::midGain, -4.0f }, { Item::midFreq, 500.0f }, { Item::midQ, 2.0f }, { Item::highGain, 3.0f },
                                                    { Item::highFreq, 3000.0f }, { Item::compOn, 1.0f }, { Item::threshold, -20.0f }, { Item::ratio, 4.0f },
                                                    { Item::attack, 5.0f }, { Item::release, 80.0f }, { Item::makeup, 3.0f } };
            for (const auto& [item, value] : kick)
                setStrip (*p, 0, item, value);
            setStrip (*p, 1, Item::pan, 0.3f);
            setStrip (*p, 1, Item::gain, -2.0f);
            setStrip (*p, 4, Item::eqOn, 1.0f);
            setStrip (*p, 4, Item::midGain, 9.0f);
            setStrip (*p, 4, Item::midFreq, 1000.0f);
            prepare (*p, stereo, noAux);
            kit::MixSettings mix;
            for (int s = 0; s < numStrips; ++s)
                mix[(size_t) s] = drum::mix::attach (p->getState(), s).read();
            check (mix[0].eqOn && mix[0].compOn && juce::exactlyEqual (mix[0].lowCutHz, 40.0) && juce::exactlyEqual (mix[0].midFreq, 500.0)
                       && juce::exactlyEqual (mix[0].releaseMs, 80.0) && std::abs (mix[1].pan - 0.3) < 1.0e-6 && mix[4].eqOn,
                   "パラメータの値を、チャンネルの設定として読める");
            const auto out = render (*p, events, length);
            const auto direct = renderDirect (p->currentKit(), mix, events, length);
            const auto left = busChannel (*p, out, 0, 0), right = busChannel (*p, out, 0, 1);
            check (same (left, direct[0]) && same (right, direct[1]),
                   "プロセッサーの出力は、同じ設定のミキサーを直に通した音と同じ（差 " + sci (std::max (maxDiff (left, direct[0]), maxDiff (right, direct[1]))) + "）");
            check (maxDiff (left, full) > 0.05 && maxDiff (left, right) > 0.01, "EQ・コンプ・定位が、実際に音を変えている");
        }

        std::cout << "7. 鳴っている途中の変更" << std::endl;
        {
            const auto one = std::vector<Event> { { 0, noteFor[cymbal] } };
            const int changeAt = at (0.3);
            const int ramp = (int) (0.02 * sampleRate); // 20 ms = 882 サンプル
            const double quarter = std::pow (10.0, -12.0 / 20.0);
            const auto& reference = solo[cymbal]; // 打点は 0 の 1 つだけなので、solo[cymbal] と同じ音

            // その時刻を過ぎた最初のブロックの頭で、1 度だけ変える
            auto changeOnce = [changeAt] (int& changedAt, std::function<void()> change)
            {
                return [changeAt, &changedAt, change] (int blockStart)
                {
                    if (changedAt < 0 && blockStart >= changeAt)
                    {
                        changedAt = blockStart;
                        change();
                    }
                };
            };

            for (const bool masterGain : { false, true })
            {
                auto p = makeProcessor (kitJson);
                prepare (*p, stereo, noAux);
                int changedAt = -1;
                const auto out = render (*p, one, length, 256, changeOnce (changedAt, [&]
                {
                    if (masterGain)
                        setParam (*p, "gain", -12.0f);
                    else
                        setStrip (*p, cymbal, Item::gain, -12.0f);
                }));
                const auto changed = busChannel (*p, out, 0, 0);
                const auto ratio = ratioTo (changed, reference);
                const auto shape = rampShape (ratio, changedAt, ramp, false);
                const bool before = same (Signal (changed.begin(), changed.begin() + changedAt), Signal (reference.begin(), reference.begin() + changedAt));
                check (before && shape.monotonic && shape.largestStep < 2.5 / ramp && std::abs (shape.middle - (1.0 + quarter) / 2.0) < 0.03
                           && std::abs (shape.last - quarter) < 2.0e-3,
                       std::string (masterGain ? "全体の音量" : "種類の音量") + "を −12 dB に: 20 ms かけて動く（半分の位置で " + fixed (shape.middle, 3)
                           + "、後 " + fixed (shape.last, 4) + "、1 サンプルの動きの最大 " + fixed (shape.largestStep, 5) + "）");
            }

            {
                // 個別出力へ切り替える: メインを 0 まで下げてから、個別の出力で上げる（両方に同時には出ない）
                auto p = makeProcessor (kitJson);
                prepare (*p, stereo, allAux);
                int changedAt = -1;
                const auto out = render (*p, one, length, 256, changeOnce (changedAt, [&] { setStrip (*p, cymbal, Item::separateOut, 1.0f); }));
                const auto mainOut = busChannel (*p, out, 0, 0), own = busChannel (*p, out, 1 + cymbal, 0);
                int firstOwn = -1, lastMain = -1;
                for (int i = 0; i < (int) own.size(); ++i)
                {
                    if (firstOwn < 0 && std::abs (own[(size_t) i]) > 0.0f)
                        firstOwn = i;
                    if (std::abs (mainOut[(size_t) i]) > 0.0f)
                        lastMain = i;
                }
                const auto down = rampShape (ratioTo (mainOut, reference), changedAt, ramp, false);
                const auto up = rampShape (ratioTo (own, reference), firstOwn, ramp, true);
                const Signal tailOwn (own.begin() + firstOwn + ramp + 64, own.end()), tailReference (reference.begin() + firstOwn + ramp + 64, reference.end());
                check (firstOwn > lastMain && lastMain < changedAt + ramp + 2 && firstOwn <= changedAt + ramp + 2 * 256,
                       "個別出力へ切り替える: メインが 0 になってから、個別の出力に出る（メインの最後 " + std::to_string (lastMain - changedAt) + "、個別の最初 "
                           + std::to_string (firstOwn - changedAt) + " サンプル後）");
                check (down.monotonic && up.monotonic && down.largestStep < 2.5 / ramp && up.largestStep < 2.5 / ramp && same (tailOwn, tailReference),
                       "どちらの出力も、音量が段にならない（1 サンプルの動きの最大 " + fixed (std::max (down.largestStep, up.largestStep), 5) + "）。切り替えた後は、もとの音量");
            }

            // EQ とコンプの入切: 通した音（1 kHz が約 4 倍）と、通さない音が、20 ms かけて入れ替わる
            struct Toggle
            {
                const char* name;
                Item item;
                bool turnOn;
            };
            for (const auto& toggle : { Toggle { "EQ を切る", Item::eqOn, false }, Toggle { "EQ を入れる", Item::eqOn, true },
                                        Toggle { "コンプを切る", Item::compOn, false }, Toggle { "コンプを入れる", Item::compOn, true } })
            {
                auto p = makeProcessor (kitJson);
                setStrip (*p, cymbal, Item::midGain, 12.0f); // EQ: 1 kHz を +12 dB
                setStrip (*p, cymbal, Item::midFreq, 1000.0f);
                setStrip (*p, cymbal, Item::midQ, 1.0f);
                setStrip (*p, cymbal, Item::threshold, 0.0f); // コンプ: 下げずに、+12 dB だけ持ち上げる
                setStrip (*p, cymbal, Item::makeup, 12.0f);
                setStrip (*p, cymbal, toggle.item, toggle.turnOn ? 0.0f : 1.0f);
                prepare (*p, stereo, noAux);
                int changedAt = -1;
                const auto out = render (*p, one, length, 256, changeOnce (changedAt, [&] { setStrip (*p, cymbal, toggle.item, toggle.turnOn ? 1.0f : 0.0f); }));
                const auto changed = busChannel (*p, out, 0, 0);
                const auto before = envelopeRatio (changed, reference, changedAt - 45 * 20, changedAt);
                const auto during = envelopeRatio (changed, reference, changedAt, changedAt + ramp + 45);
                const auto after = envelopeRatio (changed, reference, changedAt + ramp + 45 * 4, changedAt + ramp + 45 * 24);
                const double on = std::pow (10.0, 12.0 / 20.0), from = toggle.turnOn ? 1.0 : on, to = toggle.turnOn ? on : 1.0;
                const bool settled = countBetween (before, from * 0.97, from * 1.03) == (int) before.size() && countBetween (after, to * 0.97, to * 1.03) == (int) after.size();
                const int gradual = countBetween (during, 1.3, 3.6);
                check (settled && gradual >= 8, std::string (toggle.name) + ": 大きさが " + fixed (from, 2) + " 倍から " + fixed (to, 2)
                                                    + " 倍へ、少しずつ変わる（途中の大きさの周期が " + std::to_string (gradual) + " 個）");
            }
        }

        std::cout << "8. 状態の保存と復元" << std::endl;
        {
            auto p = makeProcessor (kitJson);
            juce::Random random (1234);
            for (auto* parameter : p->getParameters())
                parameter->setValueNotifyingHost (random.nextFloat());
            for (int s = 0; s < numStrips; ++s) // 乱数のままだと、ソロとミュートの組み合わせで無音になることがある。音の出る組み合わせにする
            {
                setStrip (*p, s, Item::solo, 0.0f);
                setStrip (*p, s, Item::mute, s == 2 ? 1.0f : 0.0f);
                setStrip (*p, s, Item::gain, -6.0f + (float) s);
            }
            setParam (*p, "gain", -3.0f);
            juce::MemoryBlock saved;
            p->getStateInformation (saved);

            auto q = makeProcessor ({});
            q->setStateInformation (saved.getData(), (int) saved.getSize());
            bool sameValues = true;
            int changedFromDefault = 0;
            for (int i = 0; i < p->getParameters().size(); ++i)
            {
                // 比べるのは、実際の値（dB、Hz、入・切。刻みに丸めた後の値）
                const auto id = dynamic_cast<juce::AudioProcessorParameterWithID*> (p->getParameters()[i])->paramID;
                const float a = p->getState().getRawParameterValue (id)->load(), b = q->getState().getRawParameterValue (id)->load();
                sameValues = sameValues && juce::exactlyEqual (a, b);
                if (! juce::approximatelyEqual (p->getParameters()[i]->getValue(), p->getParameters()[i]->getDefaultValue()))
                    ++changedFromDefault;
            }
            check (changedFromDefault > 80, "（既定値から変えたパラメータ " + std::to_string (changedFromDefault) + " 個）");
            check (sameValues, "全部のパラメータが戻る（" + std::to_string (p->getParameters().size()) + " 個）");
            check (q->currentKitFile() == kitJson && q->missingKitPath().isEmpty(), "キットも読み込まれる");
            prepare (*p, stereo, allAux);
            prepare (*q, stereo, allAux);
            const auto a = render (*p, events, length), b = render (*q, events, length);
            bool sameSound = true;
            double loudest = 0.0;
            for (int ch = 0; ch < a.getNumChannels(); ++ch)
            {
                const Signal x (a.getReadPointer (ch), a.getReadPointer (ch) + length), y (b.getReadPointer (ch), b.getReadPointer (ch) + length);
                sameSound = sameSound && same (x, y, 0.0);
                loudest = std::max (loudest, peak (x));
            }
            check (sameSound && loudest > 0.01, "戻した後の音は、保存した時と同じ（全部の出力）");

            // キットのフォルダが無い（動かした、別の PC で開いた）
            const auto movable = work.getChildFile (drum::utf8 ("動かすキット"));
            const auto movedAway = work.getChildFile (drum::utf8 ("動かした先"));
            const auto movableJson = writeTestKit (movable);
            auto r = makeProcessor (movableJson);
            juce::MemoryBlock withKit;
            r->getStateInformation (withKit);
            check (movable.moveFileTo (movedAway), "キットのフォルダを動かす");
            auto lost = makeProcessor (kitJson);
            lost->setStateInformation (withKit.getData(), (int) withKit.getSize());
            check (lost->currentKitFile() == juce::File() && lost->currentKit() != nullptr && lost->currentKit()->name() == "Built-in"
                       && lost->missingKitPath() == movableJson.getFullPathName(),
                   "キットが見つからないときは、仮の音で鳴らし、見つからなかった場所を覚えている");
            // ホストは、状態を渡した後で prepareToPlay を呼ぶ（仮の音は、サンプリング周波数に合わせて作り直す）。その後も、場所を覚えている
            const bool preparedLost = prepare (*lost, stereo, noAux, 48000.0) && prepare (*lost, stereo, noAux);
            check (preparedLost && lost->missingKitPath() == movableJson.getFullPathName() && lost->currentKitFile() == juce::File(),
                   "再生の準備（prepareToPlay）をした後も、見つからなかった場所を覚えている");
            const auto lostOut = render (*lost, events, length);
            check (peak (busChannel (*lost, lostOut, 0, 0)) > 0.01, "仮の音が鳴る");
            juce::MemoryBlock resaved;
            lost->getStateInformation (resaved);
            check (movedAway.moveFileTo (movable), "キットのフォルダを戻す");
            auto found = makeProcessor ({});
            found->setStateInformation (resaved.getData(), (int) resaved.getSize());
            check (found->currentKitFile() == movableJson && found->missingKitPath().isEmpty(),
                   "見つからないまま保存し直しても、場所は失わない（フォルダが戻れば、次に開いたときに読める）");

            auto builtIn = makeProcessor ({});
            juce::MemoryBlock withoutKit;
            builtIn->getStateInformation (withoutKit);
            auto back = makeProcessor (kitJson);
            back->setStateInformation (withoutKit.getData(), (int) withoutKit.getSize());
            check (back->currentKitFile() == juce::File() && back->currentKit()->name() == "Built-in", "仮の音で保存した状態を読むと、仮の音に戻る");
            const char garbage[] = "this is not a saved state";
            back->setStateInformation (garbage, (int) sizeof (garbage));
            back->setStateInformation (nullptr, 0);
            check (back->currentKit() != nullptr, "読めない状態を渡しても、落ちない");
        }

        std::cout << "9. ミックスの設定を、キットのフォルダに書く・読む" << std::endl;
        {
            const auto ownKit = writeTestKit (work.getChildFile (drum::utf8 ("ミックス付きのキット")));
            auto p = makeProcessor (ownKit);
            const auto mixFile = ownKit.getSiblingFile ("mix.json");
            juce::String error;
            check (p->kitMixFile() == mixFile && ! mixFile.exists() && ! p->loadMixFromKit (error) && error.isEmpty(), "mix.json が無いキットでは、何も読まない");
            setStrip (*p, 0, Item::gain, -3.5f);
            setStrip (*p, 0, Item::separateOut, 1.0f);
            setStrip (*p, 1, Item::pan, 0.25f);
            setStrip (*p, 2, Item::eqOn, 1.0f);
            setStrip (*p, 2, Item::midQ, 1.4f);
            setStrip (*p, 2, Item::lowCut, 180.0f);
            setStrip (*p, 3, Item::compOn, 1.0f);
            setStrip (*p, 3, Item::ratio, 6.5f);
            setStrip (*p, 3, Item::attack, 0.3f);
            setStrip (*p, 4, Item::mute, 1.0f);
            const bool saved = p->saveMixToKit (error);
            check (saved && mixFile.existsAsFile(), "キットのフォルダに mix.json を書ける " + text (error));
            const auto written = juce::JSON::parse (mixFile);
            const auto kickVar = written.getProperty ("kick", {});
            check (juce::exactlyEqual ((double) kickVar.getProperty ("gain_db", 0), -3.5) && juce::exactlyEqual ((double) written.getProperty ("hihat", {}).getProperty ("mid_q", 0), 1.4)
                       && juce::exactlyEqual ((double) written.getProperty ("tom", {}).getProperty ("attack_ms", 0), 0.3) && (bool) written.getProperty ("cymbal", {}).getProperty ("mute", false)
                       && kickVar.getDynamicObject() != nullptr && kickVar.getDynamicObject()->getProperties().size() == 19,
                   "値は、きりのよい 10 進数で書く（-3.5、1.4、0.3）。項目は 19 個（個別出力の切り替えは書かない）");

            auto q = makeProcessor (ownKit);
            error.clear();
            const bool loaded = q->loadMixFromKit (error);
            bool sameMix = loaded;
            for (int s = 0; s < numStrips; ++s)
                sameMix = sameMix && sameSettings (readStrip (*p, s), readStrip (*q, s));
            check (sameMix && juce::exactlyEqual (readStrip (*q, 0).gainDb, -3.5) && juce::exactlyEqual (readStrip (*q, 2).midQ, 1.4) && readStrip (*q, 4).mute,
                   "別のプロセッサーで読むと、同じ設定になる " + text (error));
            check (getStrip (*q, 0, Item::separateOut) < 0.5f, "個別出力の切り替えは、キットではなくプロジェクトの設定（読んでも変わらない）");

            mixFile.replaceWithText ("{ \"kick\": { \"gain_db\": 99, \"pan\": -7, \"ratio\": 0.2 } }");
            auto clamped = makeProcessor (ownKit);
            setStrip (*clamped, 1, Item::gain, -9.0f);
            const bool loadedClamped = clamped->loadMixFromKit (error);
            check (loadedClamped && juce::exactlyEqual (readStrip (*clamped, 0).gainDb, 12.0) && juce::exactlyEqual (readStrip (*clamped, 0).pan, -1.0)
                       && juce::exactlyEqual (readStrip (*clamped, 0).ratio, 1.0) && juce::exactlyEqual (readStrip (*clamped, 1).gainDb, 0.0),
                   "範囲の外の値は端に寄せる。書いていない項目は既定値に戻る");
            mixFile.replaceWithText ("{ \"kick\": { \"gain_db\": \"loud\" } }");
            auto untouched = makeProcessor (ownKit);
            setStrip (*untouched, 0, Item::gain, -9.0f);
            const bool loadedBadValue = untouched->loadMixFromKit (error);
            check (! loadedBadValue && error.isNotEmpty() && juce::exactlyEqual (readStrip (*untouched, 0).gainDb, -9.0),
                   "読めない mix.json は、理由を返して、設定を変えない（" + text (error) + "）");
            mixFile.replaceWithText ("{ not json");
            const bool loadedNotJson = untouched->loadMixFromKit (error);
            check (! loadedNotJson && error.isNotEmpty(), "JSON でないとき: " + text (error));
            auto builtIn = makeProcessor ({});
            const bool savedToBuiltIn = builtIn->saveMixToKit (error);
            check (builtIn->kitMixFile() == juce::File() && ! savedToBuiltIn && error.isNotEmpty(), "仮の音のキットには書けない（" + text (error) + "）");
        }

        std::cout << "10. ブロックの大きさ、ノートオン以外の MIDI、サンプリング周波数" << std::endl;
        {
            auto big = makeProcessor (kitJson);
            prepare (*big, stereo, noAux, sampleRate, 64);
            check (same (busChannel (*big, render (*big, events, length, 4096), 0, 0), full), "準備（64）より大きいブロック（4096）でも、同じ音");
            auto tiny = makeProcessor (kitJson);
            prepare (*tiny, stereo, noAux, sampleRate, 512);
            check (same (busChannel (*tiny, render (*tiny, events, length, 1), 0, 0), full), "1 サンプルずつでも、同じ音");

            const juce::uint8 sysex[40] = { 0x7e, 0x7f, 0x06, 0x01 };
            const std::vector<juce::MidiMessage> others = { juce::MidiMessage::createSysExMessage (sysex, (int) sizeof (sysex)), juce::MidiMessage::noteOff (10, 36),
                                                            juce::MidiMessage::controllerEvent (10, 7, 100), juce::MidiMessage::pitchWheel (10, 9000),
                                                            juce::MidiMessage::noteOn (10, 36, (juce::uint8) 0), juce::MidiMessage::noteOn (10, 60, (juce::uint8) 100) };
            auto noisy = makeProcessor (kitJson);
            prepare (*noisy, stereo, noAux);
            check (same (busChannel (*noisy, render (*noisy, events, length, 256, {}, others), 0, 0), full, 0.0),
                   "ノートオン以外（SysEx、ノートオフ、CC、ピッチベンド、強さ 0、割り当ての無いノート）は、音を変えない");

            auto fast = makeProcessor (kitJson);
            prepare (*fast, stereo, noAux, 48000.0, 256);
            const auto out = render (*fast, events, (int) (2.5 * 48000.0));
            check (fast->getLatencySamples() == 96 && peak (busChannel (*fast, out, 0, 0)) > 0.3, "48 kHz でも鳴る（遅れは 96 サンプル）");
        }

        std::cout << "11. キットの差し替えと、鳴っている音" << std::endl;
        {
            // pluginval の「Automation」と同じ手順（2026-12-06、CI の Windows で pluginval が 16 回のうち 2 回、ここで黙って落ちていた。
            // 準備のたびに仮の音のキットを作り直していて、フェードの途中の音が、解放した後のキットを読んでいた）:
            // 設定（サンプリング周波数 × ブロックの大きさ）ごとに、準備し直して、1 ブロックだけを 32 サンプルずつに分けて処理する。
            // 頭でノートオン、分けたブロックごとに、オートメーションできるパラメータを 10 個、でたらめな値にする。
            // 後半の 2 巡は、準備のたびにキットも差し替える（1 回か、続けて 2 回）。フェード（5 ms）が終わらないうちに、次の差し替えが来る。
            // 読んではいけないメモリを読んでいないかは、メモリ検査を付けたビルド（-DDRUM_SANITIZE=ON。CI の Linux）で、この手順を通して確かめる
            auto p = makeProcessor ({});
            juce::Array<juce::AudioProcessorParameter*> automatable;
            for (auto* parameter : p->getParameters())
                if (parameter->isAutomatable())
                    automatable.add (parameter);
            juce::Random random (0xfced9d);
            const int notes[] = { 36, 38, 42 };
            int badValues = 0, config = 0;
            double loudest = 0.0;
            for (int round = 0; round < 4; ++round)
                for (double rate : { 44100.0, 48000.0, 96000.0 })
                    for (int blockSize : { 64, 128, 256, 512, 1024 })
                    {
                        p->releaseResources();
                        if (round >= 2)
                        {
                            juce::String error;
                            if (config % 2 == 0)
                                p->loadKit (kitJson, error);
                            if (config % 3 != 1)
                                p->useBuiltInKit();
                        }
                        prepare (*p, stereo, round % 2 == 0 ? noAux : allAux, rate, blockSize);
                        const int channels = p->getTotalNumOutputChannels();
                        juce::AudioBuffer<float> block (channels, blockSize);
                        juce::MidiBuffer midi;
                        midi.addEvent (juce::MidiMessage::noteOn (1 + random.nextInt (16), notes[config++ % 3], (juce::uint8) 64), 10);
                        for (int done = 0; done < blockSize; done += 32)
                        {
                            for (int k = 0; k < 10; ++k)
                                automatable[random.nextInt (automatable.size())]->setValueNotifyingHost (random.nextFloat());
                            const int n = juce::jmin (32, blockSize - done);
                            juce::AudioBuffer<float> view (block.getArrayOfWritePointers(), channels, done, n);
                            for (int ch = 0; ch < channels; ++ch)
                                for (int i = 0; i < n; ++i)
                                    view.setSample (ch, i, random.nextFloat() * 2.0f - 1.0f);
                            {
                                const AllocationWatch watch;
                                p->processBlock (view, midi);
                            }
                            midi.clear();
                        }
                        for (int ch = 0; ch < channels; ++ch)
                            for (int i = 0; i < blockSize; ++i)
                            {
                                const float v = block.getSample (ch, i);
                                if (! std::isfinite (v))
                                    ++badValues;
                                else
                                    loudest = std::max (loudest, (double) std::abs (v));
                            }
                    }
            check (badValues == 0 && loudest > 0.01 && loudest < 100.0,
                   "pluginval の「Automation」と同じ手順（" + std::to_string (config) + " 通りの準備。1 ブロックずつ、32 サンプルに分けて、パラメータを動かす）で、"
                       "数でない値が出ない（いちばん大きい値 " + fixed (loudest, 2) + "）");

            // キットを続けて差し替えても（間にブロックが無くても、フェードの途中でも）、鳴っている音は、自分のキットを読み続ける。
            // 前のキットは、音が消えるまで残り、消えた後に解放される
            const std::vector<Event> ring { { 0, noteFor[cymbal] } }; // 長く鳴る音（1.2 秒）
            auto plain = makeProcessor (kitJson);
            prepare (*plain, stereo, noAux);
            const auto reference = busChannel (*plain, render (*plain, ring, 2048, 64), 0, 0);

            auto swapped = makeProcessor (kitJson);
            prepare (*swapped, stereo, noAux);
            const std::weak_ptr<const kit::KitModel> first = swapped->currentKit();
            Signal heard = busChannel (*swapped, render (*swapped, ring, 1024, 64), 0, 0);
            const auto append = [&] (int numSamples)
            {
                const auto more = busChannel (*swapped, render (*swapped, {}, numSamples, 64), 0, 0);
                heard.insert (heard.end(), more.begin(), more.end());
            };
            juce::String error;
            swapped->loadKit (kitJson, error); // 続けて 2 回（間にブロックが無い）
            const std::weak_ptr<const kit::KitModel> second = swapped->currentKit();
            swapped->useBuiltInKit();
            const bool aliveBeforeBlock = ! first.expired();
            append (64); // 差し替えのブロック。前の音は、ここから 5 ms（220 サンプル）で消える
            swapped->loadKit (kitJson, error); // フェードの途中で、さらに 2 回
            swapped->useBuiltInKit();
            const int waiting = swapped->releaseUnusedKits(); // 使っている間は、解放しない
            const bool aliveWhileFading = ! first.expired();
            append (960);
            const int left = swapped->releaseUnusedKits();

            const int fade = (int) (kit::SampleEngine::chokeFadeSeconds * sampleRate);
            Signal expected (reference);
            for (int i = 1024; i < (int) expected.size(); ++i)
                expected[(size_t) i] = i < 1024 + fade ? expected[(size_t) i] * (1.0f - (float) (i - 1024) / (float) fade) : 0.0f;
            check (aliveBeforeBlock && aliveWhileFading && waiting >= 1,
                   "キットを続けて差し替えても、鳴っている音のキットは、音が消えるまで残る（解放を待っている古いキット " + std::to_string (waiting) + " 個）");
            check (peak (Signal (reference.begin() + 1024, reference.begin() + 1024 + fade)) > 0.1 && same (heard, expected),
                   "差し替えた後、前のキットの音が、5 ms かけて消える（差 " + sci (maxDiff (heard, expected)) + "）");
            check (first.expired() && second.expired() && left == 0, "音が消えた後は、前のキットを解放する（残り " + std::to_string (left) + " 個）");
        }

        std::cout << "12. 音を鳴らす処理の中の、メモリの確保と解放" << std::endl;
       #if DRUM_WATCH_ALLOCATIONS
        {
            // 見張りそのものが働いていることを確かめる: malloc と free、new と delete を 1 回ずつ。コンパイラーは、使わない確保を消してよいので
            // （GCC 15 は、中身を使わない std::vector の確保を消した）、ポインターを volatile の変数に置いて、消せなくする
            const int allocatedBefore = watchedAllocations.load(), freedBefore = watchedFrees.load();
            {
                const AllocationWatch watch;
                static void* volatile keep = nullptr;
                keep = std::malloc (1000);
                std::free (keep);
                keep = new int[1000];
                delete[] static_cast<int*> (keep);
                keep = nullptr;
            }
            const int probedAllocations = watchedAllocations.load() - allocatedBefore, probedFrees = watchedFrees.load() - freedBefore;
            // キットを差し替えた直後のブロックも含める（続けて 2 回差し替えると、2026-12-06 までは、音を鳴らす処理の中で前のキットを解放していた）
            auto p = makeProcessor (kitJson);
            prepare (*p, stereo, allAux);
            const int beforeSwap = watchedAllocations.load() + watchedFrees.load();
            render (*p, events, 4096);
            juce::String error;
            p->loadKit (kitJson, error);
            p->useBuiltInKit();
            render (*p, events, 4096);
            const int duringSwap = watchedAllocations.load() + watchedFrees.load() - beforeSwap;
            const int allocated = watchedAllocations.load() - probedAllocations, freed = watchedFrees.load() - probedFrees;
            check (probedAllocations == 2 && probedFrees == 2,
                   "見張りが働いている（わざと malloc と new で確保して、free と delete で解放すると、2 回ずつと数える。数えた回数 "
                       + std::to_string (probedAllocations) + " と " + std::to_string (probedFrees) + "）");
            check (allocated == 0 && freed == 0 && duringSwap == 0,
                   "ここまでの processBlock の中で、メモリを確保も解放もしていない（確保 " + std::to_string (allocated) + " 回、解放 " + std::to_string (freed) + " 回）");
        }
       #else
        std::cout << "  （この環境では数えない。glibc の Linux で、メモリ検査やスレッドの検査を付けていないビルドだけ）" << std::endl;
       #endif

        std::cout << "13. 処理の重さ" << std::endl;
        {
            // いちばん重い設定: 5 つの種類の EQ（ローカットも）とコンプを全部入れて、個別の出力も全部使う。16 分音符で全部の種類を鳴らす
            auto p = makeProcessor (kitJson);
            for (int s = 0; s < numStrips; ++s)
            {
                const std::pair<Item, float> heavy[] = { { Item::eqOn, 1.0f }, { Item::lowCut, 60.0f }, { Item::lowGain, 3.0f }, { Item::midGain, -3.0f },
                                                         { Item::highGain, 4.0f }, { Item::compOn, 1.0f }, { Item::threshold, -24.0f }, { Item::makeup, 3.0f },
                                                         { Item::separateOut, s % 2 == 0 ? 1.0f : 0.0f } };
                for (const auto& [item, value] : heavy)
                    setStrip (*p, s, item, value);
            }
            const int blockSize = 256;
            prepare (*p, stereo, allAux, sampleRate, blockSize);
            const double seconds = 20.0;
            const int numBlocks = (int) (seconds * sampleRate) / blockSize;
            const int step = at (0.125); // 120 BPM の 16 分音符
            juce::AudioBuffer<float> block (p->getTotalNumOutputChannels(), blockSize);
            juce::MidiBuffer midi;
            double loudest = 0.0;
            const auto run = [&]
            {
                const double started = juce::Time::getMillisecondCounterHiRes();
                for (int b = 0; b < numBlocks; ++b)
                {
                    midi.clear();
                    const int pos = b * blockSize;
                    for (int next = ((pos + step - 1) / step) * step; next < pos + blockSize; next += step)
                        for (int s = 0; s < numStrips; ++s)
                            midi.addEvent (juce::MidiMessage::noteOn (10, noteFor[s], (juce::uint8) (70 + 11 * ((next / step + s) % 5))), next - pos);
                    p->processBlock (block, midi);
                    loudest = std::max (loudest, (double) block.getMagnitude (0, blockSize));
                }
                return (juce::Time::getMillisecondCounterHiRes() - started) * 0.001;
            };
            run(); // 1 回目は、慣らし
            const double took = std::min (run(), run());
            const double share = took / (numBlocks * blockSize / sampleRate);
            // 検査を付けたビルドは、ふつうのビルドの 4〜13 倍の時間が掛かる（クラウドで、1.1% が、メモリ検査で 4.8%、スレッドの検査で 14.3%）。
            // 計算機が遅い回に、検査と関係の無い所で落ちないように、実時間に間に合わないときだけ不合格にする
           #if defined (DRUM_BUILT_WITH_SANITIZER)
            const int limitPercent = 100;
           #else
            const int limitPercent = 25;
           #endif
            check (loudest > 0.1 && 100.0 * share < limitPercent,
                   "全部の種類の EQ とコンプを入れた 20 秒を、" + juce::String (took, 3).toStdString() + " 秒で処理（実時間の "
                       + juce::String (100.0 * share, 2).toStdString() + "%。目安は " + std::to_string (limitPercent) + "% 未満）");
        }

        if (snapshotText.isNotEmpty())
        {
            std::cout << "画面の PNG" << std::endl;
            const auto folder = juce::File::getCurrentWorkingDirectory().getChildFile (snapshotText);
            folder.createDirectory();
            auto p = makeProcessor (kitJson);
            prepare (*p, stereo, noAux);
            {
                std::unique_ptr<juce::AudioProcessorEditor> editor (p->createEditor());
                auto* panel = editor != nullptr ? findMixerPanel (*editor) : nullptr;
                check (panel != nullptr, "画面に、ミキサーがある");
                if (panel != nullptr)
                {
                    saveSnapshot (*editor, folder, "mix_1_default.png");
                    // スネアを選んで、いくつか動かす。キックの個別出力は入だが、ホスト（ここ）は出力を有効にしていない
                    const std::pair<Item, float> snare[] = { { Item::gain, -3.5f }, { Item::pan, -0.3f }, { Item::eqOn, 1.0f }, { Item::lowCut, 90.0f },
                                                             { Item::lowGain, 2.5f }, { Item::midGain, -4.0f }, { Item::midQ, 2.0f }, { Item::highGain, 3.0f },
                                                             { Item::compOn, 1.0f }, { Item::threshold, -22.0f }, { Item::ratio, 3.0f }, { Item::makeup, 2.0f } };
                    for (const auto& [item, value] : snare)
                        setStrip (*p, 1, item, value);
                    setStrip (*p, 0, Item::separateOut, 1.0f);
                    setStrip (*p, 2, Item::pan, 0.4f);
                    setStrip (*p, 3, Item::mute, 1.0f);
                    setStrip (*p, 4, Item::solo, 1.0f);
                    panel->selectStrip (1);
                    saveSnapshot (*editor, folder, "mix_2_snare.png");
                    panel->setShowAll (true);
                    saveSnapshot (*editor, folder, "mix_3_all.png");
                    check (panel->selectedStrip() == 1 && panel->showsAll(), "種類を選ぶ、「詳しく」を開く");

                    // 「キットに保存」→ mix.json ができて、知らせが出る。「キットから読む」が押せるようになる
                    p->kitMixFile().deleteFile();
                    const bool pressedSave = pressButton (*panel, drum::utf8 ("キットに保存"));
                    saveSnapshot (*editor, folder, "mix_4_saved.png");
                    check (pressedSave && p->kitMixFile().existsAsFile() && showsText (*editor, drum::utf8 ("ミックスをキットに保存した")),
                           "「キットに保存」を押すと、mix.json ができて、知らせが出る");

                    // 設定を動かしてから「キットから読む」→ 保存したミックスに戻る
                    const auto savedSnare = readStrip (*p, 1);
                    setStrip (*p, 1, Item::gain, 6.0f);
                    setStrip (*p, 1, Item::eqOn, 0.0f);
                    const bool pressedLoad = pressButton (*panel, drum::utf8 ("キットから読む"));
                    check (pressedLoad && sameSettings (readStrip (*p, 1), savedSnare) && showsText (*editor, drum::utf8 ("キットのミックス（mix.json）を読んだ")),
                           "「キットから読む」を押すと、保存したミックスに戻って、知らせが出る");

                    // kit.json を画面に落とす → キットと一緒に、保存したミックスも読む
                    setStrip (*p, 1, Item::gain, 6.0f);
                    if (auto* target = dynamic_cast<juce::FileDragAndDropTarget*> (editor.get()))
                        target->filesDropped ({ kitJson.getFullPathName() }, 10, 10);
                    saveSnapshot (*editor, folder, "mix_5_kit_with_mix.png");
                    check (sameSettings (readStrip (*p, 1), savedSnare) && showsText (*editor, drum::utf8 ("キットと、キットに保存したミックス")),
                           "kit.json を画面に落とすと、キットに保存したミックスも読んで、知らせが出る");
                    p->kitMixFile().deleteFile();
                }
            }
            // プロジェクトのキットが見つからないときの画面
            const auto movable = work.getChildFile (drum::utf8 ("画面用のキット"));
            const auto movableJson = writeTestKit (movable);
            auto saved = makeProcessor (movableJson);
            juce::MemoryBlock block;
            saved->getStateInformation (block);
            movable.deleteRecursively();
            auto lost = makeProcessor ({});
            lost->setStateInformation (block.getData(), (int) block.getSize());
            prepare (*lost, stereo, noAux);
            std::unique_ptr<juce::AudioProcessorEditor> editor (lost->createEditor());
            if (editor != nullptr)
            {
                saveSnapshot (*editor, folder, "mix_6_missing_kit.png");
                check (showsText (*editor, drum::utf8 ("プロジェクトのキットが見つからない")), "プロジェクトのキットが見つからないときは、画面に知らせが出る");
            }
            std::cout << "  " << text (folder.getFullPathName()) << std::endl;
        }

        std::cout << (failures == 0 ? "合格" : "不合格") << std::endl;
        return failures == 0 ? 0 : 1;
    }
}

// Windows は、引数を UTF-16 で受け取る（日本語のファイル名を、コンソールの文字コードに依らず正しく受け取る）
#if defined (_WIN32)
int wmain (int argc, wchar_t** argv)
{
    juce::StringArray args;
    for (int i = 1; i < argc; ++i)
        args.add (juce::String (argv[i]));
    return run (args);
}
#else
int main (int argc, char** argv)
{
    juce::StringArray args;
    for (int i = 1; i < argc; ++i)
        args.add (juce::String (juce::CharPointer_UTF8 (argv[i])));
    return run (args);
}
#endif
