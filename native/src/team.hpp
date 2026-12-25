// Threads of one call, for work that is too short for threads that Python starts.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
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
// returns, so none lives when the process forks. An exception of a task is thrown here, the one of the calling thread
// before any other: only that thread runs signal handlers, and a task that another thread ends because of them can
// throw first, before what the handler raised has been noted. When a thread
// does not start, for whatever reason, those that run and the caller do the work. `start` adds a thread that runs its
// argument to a vector. Without the GIL.
template <typename Task, typename Start = StartThread>
void on_team(int64_t n, int64_t threads, const Task& task, const Start& start = {}) {
    if (threads < 2 || n < 2) {
        for (int64_t i = 0; i < n; ++i) task(i);
        return;
    }
    std::atomic<int64_t> next{0};
    std::exception_ptr failure, own;    // of the other threads, and of the caller
    const auto caller = std::this_thread::get_id();
    std::mutex lock;
    const auto work = [&] {
        try {
            for (int64_t i; (i = next.fetch_add(1, std::memory_order_relaxed)) < n;) task(i);
        } catch (...) {
            const std::lock_guard<std::mutex> guard(lock);
            std::exception_ptr& kept = std::this_thread::get_id() == caller ? own : failure;
            if (!kept) kept = std::current_exception();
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
    if (own) std::rethrow_exception(own);
    if (failure) std::rethrow_exception(failure);
}

// How long the tasks of an object take, from the calls so far.  Threads may write it at once, since any value of it is
// right enough: it decides about threads, never about a result.
struct Pace {
    mutable std::atomic<double> ns{0};  // per unit of work, 0 before the first task
};

// What starting threads costs a call, in ns, with some to spare.
constexpr double kTeamPays = 180'000;

// `on_team` for `units` of work in n equal tasks, which may be too short for threads. The threads start when that saves
// more than they cost, at the pace of earlier calls. Without one the caller does task 0 alone and takes its pace.
template <typename Task>
void on_team_if_paid(int64_t n, int64_t threads, double units, const Pace& pace, const Task& task) {
    if (threads < 2 || n < 2) return on_team(n, 1, task);
    const double each = units / static_cast<double>(n);
    const auto timed = [&](int64_t i) {
        const auto begin = std::chrono::steady_clock::now();
        task(i);
        const std::chrono::nanoseconds took = std::chrono::steady_clock::now() - begin;
        const double now = static_cast<double>(took.count()) / each, old = pace.ns.load(std::memory_order_relaxed);
        // A task that waited for a core counts little.
        pace.ns.store(old == 0 ? now : now < old ? (now + old) / 2 : old + std::min(now - old, old) / 16,
                      std::memory_order_relaxed);
    };
    int64_t done = 0;
    if (pace.ns.load(std::memory_order_relaxed) == 0) timed(done++);
    const int64_t team = std::min(threads, n - done);
    const double left = pace.ns.load(std::memory_order_relaxed) * each * static_cast<double>(n - done);
    const bool pays = left * (1.0 - 1.0 / static_cast<double>(team)) > kTeamPays;
    on_team(n - done, pays ? team : 1, [&](int64_t i) { timed(i + done); });
}

}  // namespace sdim_native
