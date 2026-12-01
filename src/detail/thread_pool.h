#pragma once

/// \file thread_pool.h
/// \brief Cross-platform lightweight parallel loop using std::thread (MSVC/Linux/macOS safe).

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace neroued::vectorizer::detail {

inline size_t HardwareThreads() {
    const unsigned n = std::thread::hardware_concurrency();
    return n > 0 ? static_cast<size_t>(n) : 1;
}

/// Execute fn(index) for index in [0, count) across up to max_threads workers.
/// Propagates the first thrown exception deterministically.
template <typename Fn>
void ParallelFor(size_t count, Fn&& fn, size_t max_threads = 0) {
    if (count == 0) return;
    const size_t hw      = HardwareThreads();
    const size_t limit   = max_threads == 0 ? hw : std::min(max_threads, hw);
    const size_t workers = std::min(count, limit);
    if (workers <= 1) {
        for (size_t i = 0; i < count; ++i) fn(i);
        return;
    }

    std::atomic<size_t> next{0};
    std::exception_ptr first_exc;
    std::mutex exc_mutex;

    std::vector<std::thread> threads;
    threads.reserve(workers - 1);
    auto run_worker = [&] {
        try {
            for (;;) {
                const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                if (idx >= count) break;
                fn(idx);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(exc_mutex);
            if (!first_exc) first_exc = std::current_exception();
            next.store(count, std::memory_order_relaxed);
        }
    };

    for (size_t t = 1; t < workers; ++t) threads.emplace_back(run_worker);
    run_worker();
    for (auto& t : threads) {
        if (t.joinable()) t.join();
    }
    if (first_exc) std::rethrow_exception(first_exc);
}

/// Execute fn(begin, end) over contiguous row/item chunks across workers.
template <typename Fn>
void ParallelChunks(size_t total, size_t min_chunk, Fn&& fn, size_t max_threads = 0) {
    if (total == 0) return;
    const size_t chunk      = std::max<size_t>(1, min_chunk);
    const size_t num_chunks = (total + chunk - 1) / chunk;
    ParallelFor(
        num_chunks,
        [&](size_t c) {
            const size_t begin = c * chunk;
            const size_t end   = std::min(total, begin + chunk);
            fn(begin, end);
        },
        max_threads);
}

} // namespace neroued::vectorizer::detail
