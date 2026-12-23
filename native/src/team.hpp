// Threads of one call, for work that is too short for threads that Python starts.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <mutex>
#include <system_error>
#include <thread>
#include <vector>

namespace sdim_native {

// Calls task(i) for i in [0, n) on up to `threads` threads, the caller's among them. They are joined before this
// returns, so none lives when the process forks. The first exception of a task is thrown here. Without the GIL.
template <typename Task>
void on_team(int64_t n, int64_t threads, const Task& task) {
    if (threads < 2 || n < 2) {
        for (int64_t i = 0; i < n; ++i) task(i);
        return;
    }
    std::atomic<int64_t> next{0};
    std::exception_ptr failure;
    std::mutex lock;
    const auto work = [&] {
        try {
            for (int64_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) task(i);
        } catch (...) {
            const std::lock_guard<std::mutex> guard(lock);
            if (!failure) failure = std::current_exception();
            next.store(n, std::memory_order_relaxed);
        }
    };
    std::vector<std::thread> team;
    const int64_t more = std::min(threads, n) - 1;
    if (more > 0) team.reserve(static_cast<size_t>(more));
    try {
        for (int64_t t = 0; t < more; ++t) team.emplace_back(work);
    } catch (const std::system_error&) {
        // The system gives no more threads, and those that started do the work.
    }
    work();
    for (auto& t : team) t.join();
    if (failure) std::rethrow_exception(failure);
}

}  // namespace sdim_native
