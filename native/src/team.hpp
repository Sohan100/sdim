// Threads of one call, for work that is too short for threads that Python starts.
#pragma once

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

namespace sdim_native {

// Threads that are joined on every way out of the scope that holds them.
struct Team {
    std::vector<std::thread> threads;
    ~Team() {
        for (auto& t : threads)
            if (t.joinable()) t.join();
    }
};

struct StartThread {
    template <typename Work>
    void operator()(std::vector<std::thread>& threads, const Work& work) const {
        threads.emplace_back(work);
    }
};

// Calls task(i) for i in [0, n) on up to `threads` threads, the caller's among them. They are joined before this
// returns, so none lives when the process forks. The first exception of a task is thrown here. When a thread
// does not start, for whatever reason, those that run and the caller do the work. `start` adds a thread that runs its
// argument to a vector. Without the GIL.
template <typename Task, typename Start = StartThread>
void on_team(int64_t n, int64_t threads, const Task& task, const Start& start = {}) {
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
    {
        Team team;
        try {
            const int64_t more = std::min(threads, n) - 1;
            team.threads.reserve(static_cast<size_t>(more));
            for (int64_t t = 0; t < more; ++t) start(team.threads, work);
        } catch (...) {
            // No memory or no more threads.
        }
        work();
    }
    if (failure) std::rethrow_exception(failure);
}

}  // namespace sdim_native
