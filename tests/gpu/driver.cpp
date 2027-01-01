// A stand-in for the CUDA driver, for tests on machines without a GPU. It runs the kernels it is linked with on the CPU.
//
// It is stricter than a GPU where that finds mistakes. New memory holds 0xA5, and work on a stream waits until somebody waits
// for the stream, so rows that are read too early are wrong. The environment sets the rest, read at each use:
//   SDIM_TEST_GPU_ORDER    0 runs the items in order, any other number shuffles them with this seed
//   SDIM_TEST_GPU_THREADS  the threads that share the items of a launch
//   SDIM_TEST_GPU_MEMORY   the bytes of the GPU
//   SDIM_TEST_GPU_COUNT    how many GPUs there are
//   SDIM_TEST_GPU_FAIL     the name of a function that fails
#include <dlfcn.h>

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace {

using u64 = unsigned long long;
using Kernel = void (*)(const void*, u64);
constexpr int kNoMemory = 2, kNotReady = 3, kNoDevice = 100, kInvalid = 1, kNotFound = 500, kNoContext = 201, kUnknown = 999;

std::mutex lock;
std::map<u64, size_t> device_memory;
std::map<void*, size_t> host_memory;
size_t used = 0;
struct Stream {
    std::vector<std::function<void()>> work;
};
std::map<void*, Stream*> streams;
std::map<void*, u64> argument_bytes;      // of the kernels
thread_local int pushed = 0;
std::atomic<bool> ready{false};
int context;

long setting(const char* name, long other) {
    const char* text = std::getenv(name);
    return text && *text ? std::atol(text) : other;
}
size_t memory() { return static_cast<size_t>(setting("SDIM_TEST_GPU_MEMORY", 1l << 30)); }
bool fails(const char* name) {
    const char* text = std::getenv("SDIM_TEST_GPU_FAIL");
    return text && !std::strcmp(text, name);
}

// Whether a range is inside one piece of the memory of the GPU.
bool on_gpu(u64 at, size_t size) {
    auto it = device_memory.upper_bound(at);
    return it != device_memory.begin() && (--it, at + size <= it->first + it->second);
}

void run(Kernel kernel, const std::vector<unsigned char>& args, u64 items) {
    const long order = setting("SDIM_TEST_GPU_ORDER", 0), threads = setting("SDIM_TEST_GPU_THREADS", 1);
    std::vector<u64> numbers;
    if (order) {
        numbers.resize(items);
        std::iota(numbers.begin(), numbers.end(), u64{0});
        std::shuffle(numbers.begin(), numbers.end(), std::mt19937_64(static_cast<u64>(order)));
    }
    std::atomic<u64> next{0};
    const auto some = [&] {
        for (u64 at; (at = next.fetch_add(64)) < items;) {
            for (u64 i = at; i < at + 64 && i < items; ++i) kernel(args.data(), order ? numbers[i] : i);
        }
    };
    std::vector<std::thread> team;
    for (long t = 1; t < threads; ++t) team.emplace_back(some);
    some();
    for (std::thread& t : team) t.join();
}

}  // namespace

#define NEEDS(name)                          \
    if (fails(name)) return kUnknown;        \
    if (!ready) return kNotReady;            \
    const std::lock_guard<std::mutex> hold(lock)
#define NEEDS_CONTEXT(name) \
    NEEDS(name);            \
    if (!pushed) return kNoContext

extern "C" {

// The size of the argument of each kernel, which a real driver finds in the PTX.

int cuGetErrorString(int error, const char** text) {
    *text = error == kNoMemory ? "out of memory" : error == kNoContext ? "invalid device context" : "test error";
    return 0;
}
int cuInit(unsigned) {
    if (fails("cuInit")) return kUnknown;
    if (setting("SDIM_TEST_GPU_COUNT", 1) < 0) return kNoDevice;
    ready = true;
    return 0;
}
int cuDriverGetVersion(int* v) { return *v = 12000, 0; }
int cuDeviceGetCount(int* n) { NEEDS("cuDeviceGetCount"); return *n = static_cast<int>(setting("SDIM_TEST_GPU_COUNT", 1)), 0; }
int cuDeviceGet(int* d, int i) { NEEDS("cuDeviceGet"); return *d = i, 0; }
int cuDeviceGetName(char* to, int n, int) { NEEDS("cuDeviceGetName"); return std::snprintf(to, static_cast<size_t>(n), "test"), 0; }
int cuDeviceTotalMem_v2(size_t* n, int) { NEEDS("cuDeviceTotalMem_v2"); return *n = memory(), 0; }
int cuDevicePrimaryCtxRetain(void** c, int) { NEEDS("cuDevicePrimaryCtxRetain"); return *c = &context, 0; }
int cuCtxPushCurrent_v2(void* c) { NEEDS("cuCtxPushCurrent_v2"); return c == &context ? (++pushed, 0) : kNoContext; }
int cuCtxPopCurrent_v2(void** c) { NEEDS_CONTEXT("cuCtxPopCurrent_v2"); return --pushed, *c = &context, 0; }
int cuModuleLoadDataEx(void** m, const char* text, unsigned n, const int* options, void** values) {
    if (fails("cuModuleLoadDataEx") && n == 2 && options[0] == 5 && options[1] == 6) {
        std::snprintf(static_cast<char*>(values[0]), reinterpret_cast<size_t>(values[1]), "line 7: a test error");
    }
    NEEDS_CONTEXT("cuModuleLoadDataEx");
    if (!std::strstr(text, ".version")) return 218;
    return *m = &context, 0;
}
int cuModuleGetFunction(void** f, void*, const char* name) {
    NEEDS_CONTEXT("cuModuleGetFunction");
    Dl_info here;
    dladdr(reinterpret_cast<void*>(&run), &here);
    void* self = dlopen(here.dli_fname, RTLD_NOW | RTLD_NOLOAD);
    *f = self ? dlsym(self, name) : nullptr;
    const void* bytes = self ? dlsym(self, (std::string(name) + "_bytes").c_str()) : nullptr;
    if (!*f || !bytes) return kNotFound;
    argument_bytes[*f] = *static_cast<const u64*>(bytes);
    return 0;
}
int cuMemGetInfo_v2(size_t* free, size_t* total) { NEEDS_CONTEXT("cuMemGetInfo_v2"); return *total = memory(), *free = memory() - used, 0; }
int cuMemAlloc_v2(u64* at, size_t n) {
    NEEDS_CONTEXT("cuMemAlloc_v2");
    if (!n) return kInvalid;
    if (used + n > memory()) return kNoMemory;
    void* made = std::malloc(n);
    std::memset(made, 0xA5, n);
    *at = reinterpret_cast<u64>(made);
    device_memory[*at] = n;
    used += n;
    return 0;
}
int cuMemFree_v2(u64 at) {
    NEEDS_CONTEXT("cuMemFree_v2");
    const auto it = device_memory.find(at);
    if (it == device_memory.end()) return kInvalid;
    used -= it->second;
    device_memory.erase(it);
    std::free(reinterpret_cast<void*>(at));
    return 0;
}
int cuMemAllocHost_v2(void** at, size_t n) {
    NEEDS_CONTEXT("cuMemAllocHost_v2");
    *at = std::malloc(n);
    std::memset(*at, 0xA5, n);
    host_memory[*at] = n;
    return 0;
}
int cuMemFreeHost(void* at) {
    NEEDS_CONTEXT("cuMemFreeHost");
    if (!host_memory.erase(at)) return kInvalid;
    std::free(at);
    return 0;
}
int cuMemcpyHtoD_v2(u64 to, const void* from, size_t n) {
    NEEDS_CONTEXT("cuMemcpyHtoD_v2");
    if (!on_gpu(to, n)) return kInvalid;
    std::memcpy(reinterpret_cast<void*>(to), from, n);
    return 0;
}
int cuStreamCreate(void** s, unsigned flags) {
    NEEDS_CONTEXT("cuStreamCreate");
    if (flags) return kInvalid;     // see Memory.stream in sdim/_gpu.py
    auto* made = new Stream;
    streams[made] = made;
    return *s = made, 0;
}
int cuStreamSynchronize(void* s) {
    NEEDS_CONTEXT("cuStreamSynchronize");
    if (!streams.count(s)) return kInvalid;
    auto work = std::move(streams[s]->work);
    streams[s]->work.clear();
    for (const auto& w : work) w();
    return 0;
}
int cuStreamDestroy_v2(void* s) {
    NEEDS_CONTEXT("cuStreamDestroy_v2");
    if (!streams.count(s)) return kInvalid;
    delete streams[s];
    streams.erase(s);
    return 0;
}
int cuMemcpyDtoH_v2(void* to, u64 from, size_t n) {
    NEEDS_CONTEXT("cuMemcpyDtoH_v2");
    if (!on_gpu(from, n)) return kInvalid;
    std::memcpy(to, reinterpret_cast<void*>(from), n);
    return 0;
}
int cuMemcpyDtoHAsync_v2(void* to, u64 from, size_t n, void* s) {
    NEEDS_CONTEXT("cuMemcpyDtoHAsync_v2");
    if (!on_gpu(from, n) || !streams.count(s)) return kInvalid;
    streams[s]->work.push_back([=] { std::memcpy(to, reinterpret_cast<void*>(from), n); });
    return 0;
}
int cuMemsetD8Async(u64 to, unsigned char value, size_t n, void* s) {
    NEEDS_CONTEXT("cuMemsetD8Async");
    if (!on_gpu(to, n) || !streams.count(s)) return kInvalid;
    streams[s]->work.push_back([=] { std::memset(reinterpret_cast<void*>(to), value, n); });
    return 0;
}
int cuLaunchKernel(void* f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned shared, void* s,
                   void** parameters, void** extra) {
    NEEDS_CONTEXT("cuLaunchKernel");
    if (!gx || gy != 1 || gz != 1 || !bx || by != 1 || bz != 1 || shared || extra || !streams.count(s)) return kInvalid;
    // The driver copies the arguments before it returns.
    const auto* from = static_cast<const unsigned char*>(parameters[0]);
    std::vector<unsigned char> args(from, from + argument_bytes.at(f));
    streams[s]->work.push_back([=] { run(reinterpret_cast<Kernel>(f), args, u64{gx} * bx); });
    return 0;
}

// The launches, copies and fills that no call has waited for yet.
int sdim_test_queued(void) {
    const std::lock_guard<std::mutex> hold(lock);
    size_t n = 0;
    for (const auto& [_, stream] : streams) n += stream->work.size();
    return static_cast<int>(n);
}

// What is not given back yet: memory of the GPU, pinned pieces and streams.
int sdim_test_held(void) {
    const std::lock_guard<std::mutex> hold(lock);
    return static_cast<int>(device_memory.size() + host_memory.size() + streams.size());
}
}
