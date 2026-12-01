#pragma once

/// \file thread_pool.h
/// \brief Persistent C++20 work-sharing thread pool with per-call thread limiting and zero
/// recursive/multi-client deadlock risk (MSVC/Linux/macOS safe).

#include <algorithm>
#include <atomic>
#include <condition_variable>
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

inline thread_local bool t_in_pool_worker       = false;
inline thread_local size_t t_scoped_max_threads = 0;

/// RAII thread-local limit on worker concurrency for the current pipeline invocation.
class ScopedMaxThreads {
public:
    explicit ScopedMaxThreads(int limit) : prev_(t_scoped_max_threads) {
        t_scoped_max_threads = limit > 0 ? static_cast<size_t>(limit) : 0;
    }

    ~ScopedMaxThreads() { t_scoped_max_threads = prev_; }

    ScopedMaxThreads(const ScopedMaxThreads&)            = delete;
    ScopedMaxThreads& operator=(const ScopedMaxThreads&) = delete;

private:
    size_t prev_;
};

class PersistentThreadPool {
public:
    struct Batch {
        size_t count                  = 0;
        size_t max_helpers            = 0;
        void (*invoke)(void*, size_t) = nullptr;
        void* ctx                     = nullptr;
        std::atomic<size_t> next{0};
        size_t active_helpers = 0;
        std::mutex exc_mtx;
        std::exception_ptr first_exc;
        std::condition_variable done_cv;

        void RunLoop() {
            try {
                for (;;) {
                    const size_t idx = next.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= count) break;
                    invoke(ctx, idx);
                }
            } catch (...) {
                std::lock_guard<std::mutex> lock(exc_mtx);
                if (!first_exc) first_exc = std::current_exception();
                next.store(count, std::memory_order_relaxed);
            }
        }
    };

    static PersistentThreadPool& Instance() {
        static PersistentThreadPool pool;
        return pool;
    }

    void Run(Batch& batch) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            batches_.push_back(&batch);
        }
        work_cv_.notify_all();

        batch.RunLoop();

        std::unique_lock<std::mutex> lk(mtx_);
        auto it = std::find(batches_.begin(), batches_.end(), &batch);
        if (it != batches_.end()) batches_.erase(it);
        batch.done_cv.wait(lk, [&] { return batch.active_helpers == 0; });
    }

private:
    PersistentThreadPool() {
        const size_t hw      = HardwareThreads();
        const size_t n_extra = hw > 1 ? (hw - 1) : 0;
        workers_.reserve(n_extra);
        for (size_t i = 0; i < n_extra; ++i) {
            workers_.emplace_back([this] { WorkerMain(); });
        }
    }

    ~PersistentThreadPool() {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            stop_ = true;
        }
        work_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    Batch* FindEligibleLocked() {
        for (Batch* b : batches_) {
            if (b->active_helpers < b->max_helpers &&
                b->next.load(std::memory_order_relaxed) < b->count) {
                return b;
            }
        }
        return nullptr;
    }

    void WorkerMain() {
        t_in_pool_worker = true;
        for (;;) {
            Batch* b = nullptr;
            {
                std::unique_lock<std::mutex> lk(mtx_);
                work_cv_.wait(lk, [&] {
                    if (stop_) return true;
                    b = FindEligibleLocked();
                    return b != nullptr;
                });
                if (stop_ && !b) return;
                if (!b) b = FindEligibleLocked();
                if (!b) continue;
                ++b->active_helpers;
            }

            b->RunLoop();

            {
                std::lock_guard<std::mutex> lk(mtx_);
                --b->active_helpers;
                if (b->active_helpers == 0) b->done_cv.notify_one();
            }
        }
    }

    std::mutex mtx_;
    std::condition_variable work_cv_;
    std::vector<Batch*> batches_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
};

/// Execute fn(index) for index in [0, count) across up to max_threads workers.
/// Propagates the first thrown exception deterministically.
template <typename Fn>
void ParallelFor(size_t count, Fn&& fn, size_t max_threads = 0) {
    if (count == 0) return;

    const size_t hw = HardwareThreads();
    size_t limit    = hw;
    if (t_scoped_max_threads > 0) limit = std::min(limit, t_scoped_max_threads);
    if (max_threads > 0) limit = std::min(limit, max_threads);

    const size_t workers = std::min(count, limit);
    if (workers <= 1 || t_in_pool_worker) {
        for (size_t i = 0; i < count; ++i) fn(i);
        return;
    }

    using FnType = std::remove_reference_t<Fn>;
    PersistentThreadPool::Batch batch;
    batch.count       = count;
    batch.max_helpers = workers - 1;
    batch.ctx         = &fn;
    batch.invoke      = [](void* ctx, size_t idx) { (*static_cast<FnType*>(ctx))(idx); };

    PersistentThreadPool::Instance().Run(batch);
    if (batch.first_exc) std::rethrow_exception(batch.first_exc);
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
