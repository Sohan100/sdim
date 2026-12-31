// The lock of an object that lives longer than a call and that a thread can hold without the GIL.
#pragma once

#include <mutex>

#ifndef _WIN32
#include <pthread.h>
#endif

namespace sdim_native {

// A std::mutex that no child of a fork finds held. A thread without the GIL can hold it while another one forks, and
// the child does not have that thread, so its next call would wait forever. The fork therefore takes all of these locks
// first and gives them back on both sides. The child then also finds nothing half written under them.
//
// Every lock that a thread can hold without the GIL and that is not of one call alone has to be one of these, except the
// one of output_pool.cpp, which a child makes anew. While a thread holds one it must not wait for the GIL, which the
// thread that forks has, and must not make or free another one. It can take another one.
class ForkLock {
public:
#ifdef _WIN32
    ForkLock() = default;
    void lock() { at_.lock(); }
    void unlock() { at_.unlock(); }
    bool try_lock() { return at_.try_lock(); }
    ForkLock(const ForkLock&) = delete;
    ForkLock& operator=(const ForkLock&) = delete;

private:
    std::mutex at_;
#else
    ForkLock() {
        List& all = list();
        const std::lock_guard<std::mutex> guard(all.lock);
        after_ = all.first;
        if (after_ != nullptr) after_->before_ = this;
        all.first = this;
    }
    ~ForkLock() {
        List& all = list();
        const std::lock_guard<std::mutex> guard(all.lock);
        (before_ != nullptr ? before_->after_ : all.first) = after_;
        if (after_ != nullptr) after_->before_ = before_;
    }
    void lock() { at_.lock(); }
    void unlock() { at_.unlock(); }
    bool try_lock() { return at_.try_lock(); }
    ForkLock(const ForkLock&) = delete;
    ForkLock& operator=(const ForkLock&) = delete;

private:
    struct List {
        std::mutex lock;
        ForkLock* first = nullptr;
        List() { pthread_atfork(&take_all, &give_all, &give_all); }
    };
    static List& list() {
        static List* const all = new List;      // never freed, since a lock can go away after the statics
        return *all;
    }
    static void take_all() {
        List& all = list();
        all.lock.lock();
        // Not one after the other, since a thread that holds one can wait for another one.
        for (;;) {
            ForkLock* busy = all.first;
            while (busy != nullptr && busy->at_.try_lock()) busy = busy->after_;
            if (busy == nullptr) return;
            for (ForkLock* one = all.first; one != busy; one = one->after_) one->at_.unlock();
            busy->at_.lock();       // waits without holding any
            busy->at_.unlock();
        }
    }
    static void give_all() {
        List& all = list();
        for (ForkLock* one = all.first; one != nullptr; one = one->after_) one->at_.unlock();
        all.lock.unlock();
    }

    std::mutex at_;
    ForkLock *before_ = nullptr, *after_ = nullptr;
#endif
};

}  // namespace sdim_native
