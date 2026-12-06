// 確認用のプログラムで、音を鳴らす処理（processBlock）の中のメモリの確保と解放を数える。
// 1 つの実行ファイルにつき、1 つの .cpp からだけ読み込む（malloc の仲間と free を、ここで置き換える）。
//
//   { const AllocationWatch watch; processor.processBlock (buffer, midi); }   // この間の、このスレッドの確保と解放を数える
//   watchedAllocations.load()、watchedFrees.load()                           // 数えた回数
//
// DRUM_WATCH_ALLOCATIONS が 1 のとき（glibc の Linux で、検査を付けていないビルド）だけ数える。それ以外では、いつも 0 回。
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdlib>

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
    struct AllocationWatch
    {
        AllocationWatch() noexcept { ++allocationWatchDepth; }
        ~AllocationWatch() noexcept { --allocationWatchDepth; }
    };
}
