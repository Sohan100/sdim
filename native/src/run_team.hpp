// Threads that live for one run and meet many times in it (native/threads-in-one-run.md).
//
// The run has parts that threads can share, a few microseconds to milliseconds each, and work of one thread between
// them.  each() is one shared part.  A thread that waits for the next one looks for it actively for a short time and
// then sleeps.  A part doesn't wait for a thread that sleeps, only for those that have taken some of its work.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <mutex>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace sdim_native {

struct StartRunThread {
    template <class Work>
    void operator()(std::vector<std::thread>& threads, const Work& work) const {
        threads.emplace_back(work);
    }
};

// A run that shares work, from when it is made until it goes away.  Runs that several callers have at once divide
// their threads by the number of them.
//
// The count is kept with the id of the process.  A process made by os.fork() has none of the runs of other threads, so
// the first run that is counted there starts from 0.
class CountedRun {
public:
    CountedRun() : process_(id()) {
        std::uint64_t old = runs_.load(), now;
        do now = old >> 32 == process_ ? old + 1 : process_ << 32 | 1;
        while (!runs_.compare_exchange_weak(old, now));
    }
    CountedRun(const CountedRun&) = delete;
    CountedRun& operator=(const CountedRun&) = delete;
    ~CountedRun() {
        std::uint64_t old = runs_.load();
        while (old >> 32 == process_ && !runs_.compare_exchange_weak(old, old - 1)) {}
    }
    // Whether this is still the process that the run began in.
    bool at_home() const { return id() == process_; }
    static int count() {
        const std::uint64_t now = runs_.load();
        return now >> 32 == id() ? static_cast<int>(now & 0xFFFFFFFF) : 0;
    }

private:
    static std::uint64_t id() {
#ifdef _WIN32
        return 1;       // no fork there
#else
        return static_cast<std::uint32_t>(getpid());
#endif
    }
    inline static std::atomic<std::uint64_t> runs_{0};
    const std::uint64_t process_;
};

// Made and used by one thread, the caller, without the GIL.  All threads are joined when it goes away, so none lives
// after the run.  When a thread does not start, those that run and the caller do the work.
template <class Start = StartRunThread>
class RunTeam {
public:
    explicit RunTeam(int threads, const Start& start = {}) {
        try {
            threads_.reserve(static_cast<std::size_t>(std::max(threads - 1, 0)));
            for (int t = 1; t < threads; ++t) start(threads_, [this, t] { serve(t); });
        } catch (...) {
            // No memory or no more threads.
        }
    }
    RunTeam(const RunTeam&) = delete;
    RunTeam& operator=(const RunTeam&) = delete;
    ~RunTeam() {
        {
            const std::lock_guard<std::mutex> guard(lock_);
            state_.fetch_or(kStop);
        }
        wake_.notify_all();
        for (std::thread& thread : threads_) thread.join();
    }

    // How many threads there are, with the caller, who is number 0.
    int size() const { return static_cast<int>(threads_.size()) + 1; }

    // Calls work(thread, first, end) for parts of 0 .. count, `step` long, each on the next free thread.  The first
    // exception is thrown here, when no thread works any more.
    template <class Work>
    void each(std::int64_t count, std::int64_t step, const Work& work) {
        if (threads_.empty() || count <= step) {
            if (count > 0) work(0, std::int64_t{0}, count);
            return;
        }
        count_ = count;
        step_ = step;
        next_.store(0, std::memory_order_relaxed);
        work_ = &work;
        call_ = [](const void* w, int thread, std::int64_t first, std::int64_t end) {
            (*static_cast<const Work*>(w))(thread, first, end);
        };
        // From here on others may take work.
        state_.store((state_.load(std::memory_order_relaxed) | kOpen) + kPart);
        if (sleepers_.load() > 0) {
            { const std::lock_guard<std::mutex> guard(lock_); }
            wake_.notify_all();
        }
        take_parts(0);
        state_.fetch_and(~kOpen);
        for (int turn = 0; state_.load(std::memory_order_acquire) & kInside; ++turn) rest(turn);
        if (failure_) {
            const std::exception_ptr failure = failure_;
            failure_ = nullptr;
            std::rethrow_exception(failure);
        }
    }

private:
    // state_ has the number of the part in its upper bits, and below them how many threads are inside.
    static constexpr std::uint64_t kInside = 0xFFFF, kOpen = 1 << 16, kStop = 1 << 17, kPart = 1 << 18;

    static void rest(int turn) {
        if (turn > 2000) {
            std::this_thread::yield();
            return;
        }
#if defined(__x86_64__) || defined(_M_X64)
        _mm_pause();
#elif defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
        __asm__ __volatile__("yield");
#endif
    }

    void take_parts(int thread) {
        try {
            for (std::int64_t i; (i = next_.fetch_add(step_, std::memory_order_relaxed)) < count_;)
                call_(work_, thread, i, std::min(count_, i + step_));
        } catch (...) {
            const std::lock_guard<std::mutex> guard(lock_);
            if (!failure_) failure_ = std::current_exception();
            next_.store(count_, std::memory_order_relaxed);
        }
    }

    void serve(int thread) {
        std::uint64_t seen = 0;
        const auto is_new = [&](std::uint64_t s) { return (s & kStop) || ((s & kOpen) && s / kPart != seen); };
        for (;;) {
            std::uint64_t s = state_.load(std::memory_order_acquire);
            if (!is_new(s)) {
                using Clock = std::chrono::steady_clock;
                const Clock::time_point until = Clock::now() + std::chrono::microseconds(200);
                for (int turn = 0; !is_new(s) && (turn % 64 || Clock::now() < until); ++turn) {
                    rest(0);
                    s = state_.load(std::memory_order_acquire);
                }
            }
            if (!is_new(s)) {
                std::unique_lock<std::mutex> guard(lock_);
                sleepers_.fetch_add(1);
                wake_.wait(guard, [&] { return is_new(s = state_.load()); });
                sleepers_.fetch_sub(1);
            }
            if (s & kStop) return;
            // Goes inside, unless the part has ended in the meantime.
            if (!state_.compare_exchange_strong(s, s + 1, std::memory_order_acq_rel)) continue;
            seen = s / kPart;
            take_parts(thread);
            state_.fetch_sub(1, std::memory_order_release);
        }
    }

    std::atomic<std::uint64_t> state_{0};
    std::atomic<std::int64_t> next_{0};
    std::int64_t count_ = 0, step_ = 1;
    const void* work_ = nullptr;
    void (*call_)(const void*, int, std::int64_t, std::int64_t) = nullptr;
    std::exception_ptr failure_;
    std::mutex lock_;
    std::condition_variable wake_;
    std::atomic<int> sleepers_{0};
    std::vector<std::thread> threads_;      // the last member, so that all others are there for them
};

}  // namespace sdim_native
