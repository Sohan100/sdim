// The strings of a stabilizer state of n qudits of dimension p^e, for one shot. Private.
//
// The frame holds the images of Z_a and X_a under the inverse of the circuit so far, as operators on n virtual qudits. Virtual
// qudit i is in the state that Z^(p^t) and X^(p^(e-t)) fix, where t is its type and 2 t <= e. At the start all types are 0. With
// strings w^-r W(z, x) in the conventions of sdim/tableau/tableau_composite.py everything below is linear in (r, z, x) but for r
// taking a constant from a Pauli.
//
// Costs in n: a gate O(n), a measurement whose outcome is known O(n), a collapse O(n) at once and O(n) more for each string that
// is read after it, so at most O(e n^2). q only changes the width of a number.
#pragma once

#include "cpu.hpp"

#include <cstdint>
#include <memory>

namespace sdim_native {

class PrimePowerFrame {
public:
    // s m = s kappa mod p^e for the outcomes m of a measurement of Z, with kappa in [0, p^e / s). s = 1 means that m is kappa.
    struct Values {
        std::uint64_t s, kappa;
    };

    // For p prime, e >= 1 and p^e < 2^31.
    static std::unique_ptr<PrimePowerFrame> make(std::int64_t n, std::uint32_t p, int e, Isa isa);
    virtual ~PrimePowerFrame() = default;

    virtual void hadamard(std::int64_t a, bool inverse) = 0;
    // tau^(k^2), the P of WeylTableau.
    virtual void phase(std::int64_t a, bool inverse) = 0;
    virtual void cnot(std::int64_t control, std::int64_t target, bool inverse) = 0;
    // w^(j k), and the exchange of two qudits.
    virtual void cz(std::int64_t a, std::int64_t b, bool inverse) = 0;
    virtual void swap(std::int64_t a, std::int64_t b) = 0;
    // X^x Z^z, for x and z in [0, p^e).
    virtual void pauli(std::int64_t a, std::uint64_t x, std::uint64_t z) = 0;
    // |j> to |k j>, for k mod 2 p^e at p = 2 and mod p^e else, with its inverse there.
    virtual void multiply(std::int64_t a, std::uint64_t k, std::uint64_t inverse) = 0;

    // The qudits of the measurements that come next, with nothing but Paulis between them. It only saves time.
    virtual void expect(const std::int64_t* qudits, std::int64_t count) = 0;
    virtual Values values(std::int64_t a) = 0;
    // After values(a) with s > 1: the state for the outcome m, one of the allowed ones.
    virtual void collapse(std::int64_t a, std::uint64_t m) = 0;
};

// The inverse of k mod m, for k prime to m.
std::uint64_t inverse_mod(std::uint64_t k, std::uint64_t m);

}  // namespace sdim_native
