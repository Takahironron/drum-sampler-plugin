// 打点を標準 MIDI ファイル（形式 0）に書く。Python の `drumeval.labels.save_hits_midi`（mido 1.3.3）と同じバイト列になる
// （analysis/analyze_parity.py で突き合わせる）。JUCE に依らない（標準ライブラリだけ）。
#pragma once

#include "Types.h"

#include <cstdint>
#include <filesystem>
#include <vector>

namespace drum::analysis
{
    /** 書き出す MIDI の時刻の刻み（1 拍の 960 分の 1。120 BPM で約 0.5 ms）。Python の `labels.MIDI_TICKS_PER_BEAT`。 */
    constexpr int midiTicksPerBeat = 960;

    /** 種類 → GM ドラムマップのノート番号（kick 36、snare 38、hihat 42、tom 45、cymbal 49。それ以外は 39）。
        Python の `labels.COARSE_TO_NOTE`、プラグインの `KitModel::noteForClass` と同じ。 */
    int midiNoteForClass (int cls) noexcept;

    /** 打点 → MIDI ファイルの中身（チャンネル 10、テンポは `bpm` 固定、時刻は秒をそのまま拍に直す）。
        強さが無い打（0 以下）は 100。`offsetSec` を足すと、切り出した区間の時刻をファイルの先頭からの時刻に戻せる。 */
    std::vector<std::uint8_t> hitsToMidi (const std::vector<Hit>& hits, double bpm = 120.0, double offsetSec = 0.0);

    /** `hitsToMidi` の結果をファイルに書く。 */
    bool saveHitsMidi (const std::vector<Hit>& hits, const std::filesystem::path& file, double bpm = 120.0, double offsetSec = 0.0);
}
