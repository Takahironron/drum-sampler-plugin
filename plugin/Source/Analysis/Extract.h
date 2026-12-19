// 打点の合わせ直し、一打の切り出し、キット作り、強さ。Python の参照実装 `analysis/drumeval/extract.py` のうち、
// 製品の経路（`analyzer.analyze`）が使う部分の C++ 版。
//
//   refineOnsets          各打の時刻を、そのパートの音の立ち上がりに合わせ直す（種類ごとの立ち上がりの形に、相互相関でそろえる）
//   ownLevels             各打の「自分の区間」（打点から同じ種類の次の打まで）のピーク（dB）
//   silentHits            その種類の大きい打より 40 dB 以上小さい打（そのパートに音が無い = 誤検出）の印
//   cutSegments           同じ種類の前後に打の無い打を、次の同じ種類の打の手前まで切り出す
//   buildKitByLevel       種類ごとに、音量の順に区分に分け、各区分から普通の音を 1 つずつ選ぶ（MIDI だけで鳴らすためのキット）
//   levelRangeFor／velocityForLevel   強さ 1〜127 ↔ 打のピーク（dB）の約束
//
// Python と同じ結果を出す（倍精度。差は丸めの分だけ）。突き合わせる検査は analysis/analyze_parity.py。変えるときは両方を変える。
// 説明と根拠は Python 側を見る。比較用の選択肢（`shape="env"`、特徴の k-means のキットなど）は移していない。
// JUCE に依らない（標準ライブラリだけ）。裏のスレッドで動かす。
#pragma once

#include "Types.h"

#include <array>
#include <optional>
#include <utility>
#include <vector>

namespace drum::analysis
{
    constexpr double sampleLeadSec = 0.002; // 切り出した音は、打点のこの秒数だけ前から始まる（`extract.SAMPLE_LEAD_SEC`）
    constexpr double velocityRangeDb = 30.0; // 強さ 1〜127 に対応させる音量の幅の下限（dB）
    constexpr int numSegmentFeatures = 6; // `extract.FEATURE_NAMES`: ピーク dB、log10(減衰)、log(重心)、低域・中域・高域 dB

    /** 種類ごとの区間の上限（秒）。`extract.MAX_LEN_SEC`。 */
    double maxSegmentSeconds (int cls) noexcept;

    /** パート別に分けた音（種類と波形）。波形は呼び出し側が持つ。 */
    struct PartAudio
    {
        int cls = kick;
        const std::vector<double>* audio = nullptr;
    };

    /** 切り出した一打（`extract.Segment`）。 */
    struct Segment
    {
        int cls = kick;
        double time = 0.0; // 元の打点（秒）
        std::vector<double> audio;
        double peakDb = 0.0;
        std::optional<double> confidence; // 分離の確からしさ
    };

    using Features = std::array<double, numSegmentFeatures>;

    /** キットの 1 音。 */
    struct KitSample
    {
        std::vector<double> audio;
        double sourceTime = 0.0;
        double peakDb = 0.0;
        Features features {};
        std::optional<double> confidence;
    };

    /** キットの 1 種類（層は 1 つ。ピークの小さい順）。 */
    struct KitPart
    {
        int cls = kick;
        std::vector<KitSample> samples;
        Features featureMean {}, featureStd {};
        std::pair<double, double> levelRange { -velocityRangeDb, 0.0 }; // 強さ 1〜127 に対応する (下限 dB, 上限 dB)
    };

    struct Kit
    {
        int sampleRate = 0;
        std::vector<KitPart> parts; // 音のある種類だけ。kick、snare、hihat、tom、cymbal の順
    };

    /** `extract.refine_onsets`（既定の設定）。返り値は `hits` と同じ順で、時刻だけを直したもの。
        音の頭と終わりの間際の打は、音の外を無音として、種類の立ち上がりの形に合わせる。
        `aligned` を渡すと、合わせられた打の印を入れる（`hits` と同じ順。Python の `stats["corr"]` が None でない打）。
        合わせなかった打（合わせると打点が音の頭より前に来る打、立ち上がりの無い打、打が 4 つ未満の種類の打）は false。 */
    std::vector<Hit> refineOnsets (const std::vector<PartAudio>& parts, int sampleRate, const std::vector<Hit>& hits,
                                   std::vector<bool>* aligned = nullptr);

    /** `analyzer.analyze` の `own_levels`: 各打の自分の区間のピーク（dB）。区間が短すぎる打、パートの無い種類は値なし。 */
    std::vector<std::optional<double>> ownLevels (const std::vector<PartAudio>& parts, int sampleRate, const std::vector<Hit>& hits);

    /** `extract.silent_hits`。 */
    std::vector<bool> silentHits (const std::vector<Hit>& hits, const std::vector<std::optional<double>>& levelsDb, double floorDb = -40.0);

    /** `extract.cut_segments_from_parts`。`confidence`（`hits` と同じ順）があれば、区間に付ける（`attach_confidence`）。
        音の終わりの間際の打（終わりまで 0.15 秒未満）は、その種類に他の区間があれば、切り出さない。
        打点が音の頭から 2 ms 以内の打は、足りない分を無音で埋める（立ち上がりが、他の音と同じ位置に来る）。 */
    std::vector<Segment> cutSegments (const std::vector<PartAudio>& parts, int sampleRate, const std::vector<Hit>& hits,
                                      const std::vector<std::optional<double>>& confidence);

    /** `extract.aligned_segments`: 位置を合わせられなかった打（`refineOnsets` の `aligned` が false）の区間を外す（キットの音の候補に
        しない）。その種類に、合わせた打の区間が 1 つも無いときは、外さない。`aligned` は `hits` と同じ順。 */
    std::vector<Segment> alignedSegments (std::vector<Segment> segments, const std::vector<Hit>& hits, const std::vector<bool>& aligned);

    /** `extract.segment_features`。 */
    Features segmentFeatures (const std::vector<double>& audio, int sampleRate);

    /** `extract.build_kit_by_level`。 */
    Kit buildKitByLevel (const std::vector<Segment>& segments, int sampleRate, int samplesPerClass = 24, double minConfidence = 0.8);

    /** `extract.level_range_for`。 */
    std::pair<double, double> levelRangeFor (const std::vector<double>& levelsDb);

    /** `extract.velocity_for_level`: 打のピーク（dB）→ MIDI の強さ（1〜127）。 */
    int velocityForLevel (double levelDb, std::pair<double, double> levelRange) noexcept;
}
