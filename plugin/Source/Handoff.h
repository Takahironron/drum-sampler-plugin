// 音を鳴らすスレッドへ、作った後は変えないデータ（打点の一覧、元のステムの音）を渡す。
//
// 渡すもの（T）は、メッセージスレッドの側で作り、`std::shared_ptr<const T>` で渡す。音を鳴らすスレッドは、次のブロックの頭で
// 取り込む（`take`）。実時間の決まり（音を鳴らすスレッドでメモリの確保・解放・ロック待ちをしない）のために:
//   - 受け渡しは、待たないロック（SpinLock の tryLock）で守る。取れなければ、次のブロックで取り込む。
//   - 渡されたものは全部、保管（kept）にも入れておく。音を鳴らすスレッドが参照を手放しても、保管の参照が残るので、
//     音を鳴らすスレッドの中で解放されることは無い。
//   - だれも使わなくなったもの（参照が保管の 1 つだけ）は、`releaseUnused` が解放する（音を鳴らすスレッド以外から呼ぶ。
//     プロセッサーのタイマー）。
// キットの受け渡し（SampleEngine の「キットの寿命」）と同じ形。
#pragma once

#include <juce_core/juce_core.h>

#include <algorithm>
#include <iterator>
#include <memory>
#include <vector>

namespace drum
{
    template <typename T>
    class Handoff
    {
    public:
        using Ptr = std::shared_ptr<const T>;

        // ---- 音を鳴らすスレッド以外から ----

        /** 次のブロックから使うものを置く。nullptr を置くと「無し」になる。 */
        void set (Ptr next)
        {
            if (next != nullptr)
            {
                // 先に保管へ入れる（音を鳴らすスレッドが持つものは、いつも保管にも入っている）
                const juce::ScopedLock keep (keptLock);
                if (std::find (kept.begin(), kept.end(), next) == kept.end())
                    kept.push_back (next);
            }
            {
                const juce::SpinLock::ScopedLockType lock (pendingLock);
                pending.swap (next);
                hasPending = true;
            }
            next.reset(); // 取り込まれないまま差し替えられた、前の保留（あれば）
            releaseUnused();
        }

        /** だれも使わなくなったものを解放する。まだ解放できない古いもの（音を鳴らすスレッドが読んでいる、まだ取り込んでいない、
            ほかのだれかが参照を持っている）の数を返す。いま使っているものは数えない。 */
        int releaseUnused()
        {
            std::vector<Ptr> unused; // 解放は、ロックの外で
            const juce::ScopedLock keep (keptLock);
            const auto firstUnused = std::stable_partition (kept.begin(), kept.end(), [] (const Ptr& p) { return p.use_count() > 1; });
            unused.assign (std::make_move_iterator (firstUnused), std::make_move_iterator (kept.end()));
            kept.erase (firstUnused, kept.end());
            return juce::jmax (0, (int) kept.size() - 1);
        }

        // ---- 音を鳴らすスレッドから ----

        /** ブロックの頭で呼ぶ。差し替えがあれば取り込んで true を返す。 */
        bool take() noexcept
        {
            const juce::SpinLock::ScopedTryLockType lock (pendingLock);
            if (! lock.isLocked() || ! hasPending)
                return false;
            // 前のものは、ここでは解放されない（保管が参照を持っている）
            current = std::move (pending);
            pending = nullptr;
            hasPending = false;
            return true;
        }

        /** 差し替えが待っているか（取り込まずに調べる。ロックが取れなければ false: 次のブロックで、また調べる）。 */
        bool hasPendingChange() const noexcept
        {
            const juce::SpinLock::ScopedTryLockType lock (pendingLock);
            return lock.isLocked() && hasPending;
        }

        /** いま使っているもの（無ければ nullptr）。 */
        const T* get() const noexcept { return current.get(); }

    private:
        Ptr current;            // 音を鳴らすスレッドが持つ
        Ptr pending;            // pendingLock で守る
        bool hasPending = false;
        mutable juce::SpinLock pendingLock;
        std::vector<Ptr> kept;  // 渡されたもの（だれも使わなくなるまで）。keptLock で守る
        juce::CriticalSection keptLock; // 音を鳴らすスレッドは取らない
    };
}
