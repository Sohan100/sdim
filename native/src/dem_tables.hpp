// The tables of the noise gates with rates of their own (sdim.dem.PauliTable) as flat arrays.
#pragma once

#include <nanobind/nanobind.h>

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sdim_native {

// The different tables among those read, numbered in the order in which they were read. Two tables are the same if they
// have the same rows in the same order, the probabilities bit for bit, as sdim.dem.PauliTable compares them.
class NoiseTables {
public:
    explicit NoiseTables(int64_t d) : d_(d) {}

    // The number of the table of a one-qudit (width 2) or two-qudit (width 4) gate whose `pauli_probs` is a dict in the stored
    // form of sdim.pauli_channel without "*", or -1 for any other object. This is _is_stored_form and the PauliTable made
    // after it. It runs no Python code but signal handlers.
    int64_t read(PyObject* probs, int64_t width);
    // The number of the table of a PauliTable, or -1 if its arrays are not those that its constructor makes.
    int64_t adopt(PyObject* table, int64_t width);

    // What `source` gave before as the `pauli_probs` of a gate on 1 or 2 qudits, or for 0 as a `prob_dist`, or -1. `keep` holds
    // on to the source, so no other object gets its address.
    int64_t known(PyObject* source, int64_t sites) const {
        if (sources_.empty()) return -1;
        const auto at = sources_.find(source);
        return at == sources_.end() || at->second.second % 3 != sites ? -1 : at->second.second / 3;
    }
    void keep(PyObject* source, int64_t sites, int64_t table) {
        sources_.try_emplace(source, nanobind::borrow(source), 3 * table + sites);
    }

    int64_t size() const { return static_cast<int64_t>(tables_.size()); }
    int64_t rows(int64_t t) const { return tables_[static_cast<std::size_t>(t)].rows; }
    // math.fsum of the probabilities.
    double total(int64_t t) const { return tables_[static_cast<std::size_t>(t)].total; }
    // Bit j is set if a row has a coefficient other than 0 at coordinate j.
    unsigned support(int64_t t) const { return tables_[static_cast<std::size_t>(t)].support; }

    // (width, first, coefficient, probability) of the tables `used`, in that order, as sdim._model_store.PauliTables has them.
    nanobind::object arrays(const std::vector<int64_t>& used);

private:
    struct Table {
        int64_t width, rows;
        std::size_t coefficient, probability;       // where its rows start
        double total;
        unsigned support;
    };
    int64_t add(int64_t width, std::size_t coefficient, std::size_t probability, double total);
    void drop(std::size_t coefficient, std::size_t probability);

    int64_t d_;
    std::vector<Table> tables_;
    std::vector<int64_t> coefficients_;
    std::vector<double> probabilities_;
    std::unordered_multimap<uint64_t, int64_t> numbers_;
    std::unordered_map<PyObject*, std::pair<nanobind::object, int64_t>> sources_;
};

// The tables of the rows that a model is made of: row i has table[i], or -1, and the tables have these supports.
struct RowTables {
    const int64_t* table = nullptr;
    const std::vector<uint8_t>* support = nullptr;
    // Filled with the mechanisms: the number of each one's table, or -1, and the tables that these numbers stand for. They are
    // numbered in the order of their first mechanism.
    std::vector<int64_t> of_mechanism, used;
};

// Whether reading `probs`, the pauli_probs or the prob_dist of a gate, runs no Python code of somebody else.
bool plain_table(PyObject* probs);
// Whether the first key of `probs` holds a str, so that NoiseTables::read does not take it.
bool starts_with_class_key(PyObject* probs);

}  // namespace sdim_native
