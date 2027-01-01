// An allocator for vectors that are made and freed by the hundred, such as those of one compile of a circuit.  Private.
#pragma once
#include <cstddef>
#include <cstdint>
#include <new>
#include <type_traits>
#include <vector>

namespace sdim_native {

// The blocks up to 4096 bytes that this thread has freed, for its next vectors of the same size class. malloc keeps seven of
// each size where they are fast to take, and a compile frees more at once. A block may end in the lists of another thread.
class FreeBlocks {
public:
    static constexpr size_t kLeast = 64, kClasses = 7;
    static constexpr uint32_t kMost = 64;       // blocks of each class, .5 MB in all

    static void* take(size_t bytes) {
        const size_t c = class_of(bytes);
        if (c == kClasses) return ::operator new(bytes);
        FreeBlocks& mine = here();
        if (Block* const block = mine.first_[c]) {
            mine.first_[c] = block->next;
            --mine.count_[c];
            return block;
        }
        return ::operator new(kLeast << c);
    }
    static void give(void* block, size_t bytes) noexcept {
        const size_t c = class_of(bytes);
        if (c == kClasses) return ::operator delete(block);
        FreeBlocks& mine = here();
        if (mine.count_[c] >= mine.most_) return ::operator delete(block);
        mine.first_[c] = new (block) Block{mine.first_[c]};
        ++mine.count_[c];
    }

private:
    struct Block {
        Block* next;
    };
    FreeBlocks() = default;
    ~FreeBlocks() {
        most_ = 0;      // for a vector that is freed later, at the end of the thread
        for (Block*& first : first_)
            while (first) {
                Block* const next = first->next;
                ::operator delete(first);
                first = next;
            }
    }
    static FreeBlocks& here() {
        thread_local FreeBlocks blocks;
        return blocks;
    }
    static size_t class_of(size_t bytes) {
        size_t c = 0;
        while (c < kClasses && bytes > kLeast << c) ++c;
        return c;
    }

    Block* first_[kClasses] = {};
    uint32_t count_[kClasses] = {}, most_ = kMost;
};

template <typename T>
struct SmallBlocks {
    using value_type = T;
    using is_always_equal = std::true_type;
    static_assert(alignof(T) <= __STDCPP_DEFAULT_NEW_ALIGNMENT__);

    SmallBlocks() = default;
    template <typename U>
    SmallBlocks(const SmallBlocks<U>&) {}       // NOLINT: allocators convert

    T* allocate(size_t n) {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
        return static_cast<T*>(::operator new(n * sizeof(T)));      // so that the sanitizer sees each use of freed memory
#else
        if (n > SIZE_MAX / sizeof(T)) throw std::bad_array_new_length();
        return static_cast<T*>(FreeBlocks::take(n * sizeof(T)));
#endif
    }
    void deallocate(T* block, size_t n) noexcept {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
        static_cast<void>(n);
        ::operator delete(block);
#else
        FreeBlocks::give(block, n * sizeof(T));
#endif
    }
    template <typename U>
    bool operator==(const SmallBlocks<U>&) const { return true; }
    template <typename U>
    bool operator!=(const SmallBlocks<U>&) const { return false; }
};

using Ints = std::vector<int64_t, SmallBlocks<int64_t>>;

}  // namespace sdim_native
