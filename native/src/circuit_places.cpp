#include "circuit_places.hpp"

#include <algorithm>
#include <cstddef>

namespace sdim_native {
namespace {

using I32 = std::int32_t;
using I64 = std::int64_t;

std::size_t at_(I64 i) { return static_cast<std::size_t>(i); }

bool is_noise(const CoreKind& kind) { return kind.gate == kCoreN1 || kind.gate == kCoreN2; }

bool acts(const CoreKind& kind) { return kind.shape == CoreShape::one || kind.shape == CoreShape::two; }

}  // namespace

CircuitPlaces::CircuitPlaces(const CircuitCore& core) : core_(core) {
    count(0, core.rows(), 1);
    next_.assign(core.rows() ? at_(core.end(core.rows() - 1)) : 0, 0);
    Pass pass;
    pass.next.assign(at_(core.qudits()), 0);
    pass.body.assign(at_(core.qudits()), -1);
    pass.asked.assign(at_(core.qudits()), 0);
    std::vector<I32> open;
    look_ahead(0, pass, open);
}

// Counts what is in front of each row. Returns the number of the body.
std::int32_t CircuitPlaces::count(I64 first, I64 end, I64 rounds) {
    const auto self = static_cast<I32>(bodies_.size());
    bodies_.emplace_back();
    Body body;
    body.rounds = rounds;
    for (I64 row = first; row < end; ++row) {
        const CoreKind& kind = core_.kind(row);
        body.rows.push_back(row);
        body.numbers.push_back(body.number);
        body.instructions.push_back(body.instruction);
        body.ticks.push_back(body.tick);
        body.records.push_back(body.record);
        if (kind.shape == CoreShape::loop) {
            const I64 size = core_.body(row), times = core_.rounds(row);
            const I32 inside = count(row + 1, row + 1 + size, times);
            const Body& inner = bodies_[at_(inside)];
            body.inner.push_back(inside);
            body.number += times * inner.number;
            body.instruction += times * inner.instruction;
            body.tick += times * inner.tick;
            body.record += times * inner.record;
            row += size;
            continue;
        }
        body.inner.push_back(-1);
        I64 n = 1;
        if (acts(kind)) n = (core_.end(row) - core_.start(row)) / core_step(kind.shape);
        if (kind.gate == kCoreM || kind.gate == kCoreMX || kind.gate == kMeasureReset) body.record += n;
        if (kind.gate == kMeasureReset) n *= 2;
        if (kind.gate == kCoreTick) ++body.tick;
        body.instruction += n;
        if (kind.gate != 0) body.number += n;
    }
    bodies_[at_(self)] = std::move(body);
    return self;
}

// Goes over a body from its end and notes for each noise gate what comes next on its qudits. `open` gets the qudits of noise
// gates after which the body does nothing.
void CircuitPlaces::look_ahead(I32 self, Pass& pass, std::vector<I32>& open) {
    std::vector<std::pair<I32, std::pair<Next, I32>>> before;       // what this body has written over
    const auto look = [&](I32 q) { return pass.body[at_(q)] == self ? pass.next[at_(q)] : Next{0}; };
    const auto put = [&](I32 q, Next next) {
        if (pass.body[at_(q)] != self) before.push_back({q, {pass.next[at_(q)], pass.body[at_(q)]}});
        pass.next[at_(q)] = next;
        pass.body[at_(q)] = self;
    };
    const auto need = [&](I32 q) {
        const Next next = look(q);
        if (next == 0) open.push_back(q);
        return next;
    };
    for (std::size_t i = bodies_[at_(self)].rows.size(); i-- > 0;) {
        const I64 row = bodies_[at_(self)].rows[i], records = bodies_[at_(self)].records[i];
        const I32 inside = bodies_[at_(self)].inner[i];
        if (inside >= 0) {
            if (bodies_[at_(inside)].rounds < 1) continue;
            std::vector<I32> wanted;
            look_ahead(inside, pass, wanted);
            Body& inner = bodies_[at_(inside)];
            for (const I32 q : wanted) inner.after.emplace_back(q, need(q));
            for (const auto& [q, next] : inner.first) put(q, next > 1 ? next + 4 * records : next);
            continue;
        }
        const CoreKind& kind = core_.kind(row);
        if (!acts(kind) || kind.gate == 0) continue;
        const I64 start = core_.start(row), size = core_.end(row) - start;
        const I32* w = core_.words() + start;
        if (is_noise(kind)) {
            for (I64 k = 0; k < size; ++k) next_[at_(start + k)] = need(w[k]);
            continue;
        }
        const Next code = kind.gate == kCoreM || kind.gate == kMeasureReset ? 2 : kind.gate == kCoreMX ? 3 : 0;
        for (I64 k = size; k-- > 0;) put(w[k], code ? 4 * (records + k) + code : 1);
    }
    NextOf& first = bodies_[at_(self)].first;
    for (const auto& [q, old] : before) {
        first.emplace_back(q, pass.next[at_(q)]);
        pass.next[at_(q)] = old.first;
        pass.body[at_(q)] = old.second;
    }
    std::sort(first.begin(), first.end());
    // Each qudit once.
    std::size_t kept = 0;
    for (const I32 q : open) {
        if (pass.asked[at_(q)]) continue;
        pass.asked[at_(q)] = 1;
        open[kept++] = q;
    }
    open.resize(kept);
    for (const I32 q : open) pass.asked[at_(q)] = 0;
    std::sort(open.begin(), open.end());
}

CircuitPlaces::Next CircuitPlaces::find(const NextOf& list, I32 qudit) {
    const auto found = std::lower_bound(list.begin(), list.end(), qudit, [](const auto& entry, I32 q) { return entry.first < q; });
    return found != list.end() && found->first == qudit ? found->second : 0;
}

CircuitPlaces::Place CircuitPlaces::at(I64 number) const {
    struct Inside {
        const Body* body;
        I64 round, record;      // the round, and the records before round 0
    };
    constexpr std::size_t kMostOpen = 8;
    Inside few[kMostOpen];
    std::vector<Inside> many;
    std::size_t depth = 0;
    const auto enter = [&](const Inside& inside) {
        if (depth < kMostOpen) {
            few[depth] = inside;
        } else {
            if (many.empty()) many.assign(few, few + kMostOpen);
            many.push_back(inside);
        }
        ++depth;
    };
    Place out;
    const Body* body = &bodies_[0];
    I64 record = 0;
    enter({body, 0, 0});
    while (true) {
        const auto found = std::upper_bound(body->numbers.begin(), body->numbers.end(), number);
        const auto i = static_cast<std::size_t>(found - body->numbers.begin()) - 1;
        number -= body->numbers[i];
        out.instruction += body->instructions[i];
        out.tick += body->ticks[i];
        record += body->records[i];
        if (body->inner[i] < 0) {
            out.row = body->rows[i];
            break;
        }
        body = &bodies_[at_(body->inner[i])];
        const I64 round = number / body->number;
        enter({body, round, record});
        number -= round * body->number;
        out.instruction += round * body->instruction;
        out.tick += round * body->tick;
        record += round * body->record;
    }
    const CoreKind& kind = core_.kind(out.row);
    out.instruction += number;
    const I64 step = acts(kind) ? core_step(kind.shape) : 0;
    out.word = core_.start(out.row) + step * number;
    if (!is_noise(kind)) return out;
    const Inside* open = depth <= kMostOpen ? few : many.data();
    for (I64 k = 0; k < step; ++k) {
        const I32 q = core_.words()[out.word + k];
        std::size_t level = depth - 1;
        Next next = next_[at_(out.word + k)];
        I64 before = open[level].record + open[level].round * open[level].body->record;
        while (next == 0 && level > 0) {
            const Inside& now = open[level];
            if (now.round + 1 < now.body->rounds && (next = find(now.body->first, q)) != 0) {
                before = now.record + (now.round + 1) * now.body->record;
                break;
            }
            next = find(now.body->after, q);
            --level;
            before = open[level].record + open[level].round * open[level].body->record;
        }
        if (next < 2) continue;
        out.basis[k] = (next & 3) == 2 ? 'Z' : 'X';
        out.record[k] = before + (next >> 2);
    }
    return out;
}

}  // namespace sdim_native
