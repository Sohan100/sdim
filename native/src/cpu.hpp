// Run-time choice of the instruction set of a kernel.
#pragma once

#include <cstdint>
#include <string_view>
#include <vector>

// For the functions of one short call. The linker puts them next to each other, so the first call in a process reads a few
// pages of the library from disk or cache and not one here and one there. Each of those costs about as much as a small shot.
#if defined(_MSC_VER) && !defined(__clang__)
#define SDIM_HOT
#else
#define SDIM_HOT __attribute__((hot))
#endif

namespace sdim_native {

// The instruction sets a kernel can be compiled for, from the least to the most capable on
// each architecture. Scalar is portable C++ and runs everywhere.
enum class Isa { scalar, sse2, avx2, avx512, neon };

// The name of an instruction set: "scalar", "sse2", "avx2", "avx512" or "neon".
std::string_view isa_name(Isa isa);

// The instruction set of a name, or false if the name is unknown.
bool isa_from_name(std::string_view name, Isa& out);

// The CPUID words and XCR0 that the x86-64 instruction sets are decided from: EAX of leaf 0, ECX and
// EDX of leaf 1, EBX of leaf 7, EAX of leaf 0x80000000 and ECX of leaf 0x80000001.  os_zmm: the
// operating system reports AVX-512 while XCR0 does not show its state yet (macOS).
struct X86Words {
    uint32_t max_leaf = 0, leaf1_ecx = 0, leaf1_edx = 0, leaf7_ebx = 0, max_ext_leaf = 0, ext1_ecx = 0;
    uint64_t xcr0 = 0;
    bool os_zmm = false;
    uint32_t leaf1_eax = 0;     // EAX of leaf 1: family, model and stepping
    bool amd = false;           // the vendor is AMD or Hygon
};

// The x86-64 instruction sets (sse2, avx2, avx512) of a CPU with these words, on any machine:
// what isa_supported answers on x86-64 from the words of the CPU it runs on.
std::vector<Isa> x86_isas(const X86Words& w);

// The words of the CPU this process runs on, read once; all zero on another architecture.
const X86Words& x86_words();

// The kernel of a set compiled for avx2 with BMI1, BMI2 and LZCNT and for avx512 to run for `isa` on a
// CPU with these words: avx512, avx2 or scalar. The avx2 level does not ask for the three features. A CPU
// without LZCNT runs the instruction as BSR and gives another number, with no error.
Isa x86_bmi_kernel(std::string_view isa, const X86Words& w);

// Whether a CPU with these words has BMI1, BMI2 and LZCNT and runs PEXT and PDEP in a few cycles. AMD's before
// family 19h (Zen 3) and Hygon's take up to hundreds of cycles for one, more than a loop over the bits.
bool x86_fast_pext(const X86Words& w);

// What x86_fast_pext answers for the CPU this runs on; false on other architectures.
bool has_fast_pext();

// Whether this build has kernels for `isa` and the CPU and the operating system support it.
bool isa_supported(Isa isa);

// Every supported instruction set, scalar first.
std::vector<Isa> supported_isas();

// The most capable supported instruction set, chosen once per process.
Isa best_isa();

}  // namespace sdim_native
