// 解析の重い部分を複数のスレッドに分ける小さな道具。解析は裏のスレッドで動く。オーディオスレッドからは呼ばない。
#pragma once

#include <algorithm>
#include <atomic>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace drum::analysis
{
    /** 使うスレッドの数。0 以下なら計算機のコアの数（上限 8）。 */
    inline int resolveThreadCount (int requested) noexcept
    {
        if (requested > 0)
            return requested;
        const unsigned hw = std::thread::hardware_concurrency();
        return static_cast<int> (std::min (std::max (hw, 1u), 8u));
    }

    /** `fn (i)` を i = 0 … count − 1 について、最大 `numThreads` 本のスレッドで実行する（順は決まっていない）。
        どの i も他の i の結果に触れないように使うこと（結果がスレッドの数や順に依らないようにする）。例外は呼び出し側に投げ直す。 */
    template <typename Fn>
    void parallelFor (int count, int numThreads, Fn&& fn)
    {
        numThreads = std::min (numThreads, count);
        if (numThreads <= 1)
        {
            for (int i = 0; i < count; ++i)
                fn (i);
            return;
        }
        std::atomic<int> next { 0 };
        std::exception_ptr error;
        std::mutex errorLock;
        auto worker = [&]
        {
            try
            {
                for (;;)
                {
                    const int i = next.fetch_add (1);
                    if (i >= count)
                        break;
                    fn (i);
                }
            }
            catch (...)
            {
                const std::lock_guard<std::mutex> guard (errorLock);
                if (! error)
                    error = std::current_exception();
                next.store (count);
            }
        };
        std::vector<std::thread> threads;
        threads.reserve (static_cast<size_t> (numThreads - 1));
        for (int i = 1; i < numThreads; ++i)
            threads.emplace_back (worker);
        worker();
        for (auto& t : threads)
            t.join();
        if (error)
            std::rethrow_exception (error);
    }
}
