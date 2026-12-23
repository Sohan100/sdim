"""
The analysis features against Stim at q = 2: rotated surface code and repetition code, rounds = d.

    python benchmarks/bench_analysis.py [name ...]

Prints the median of five calls of each, after one call that is not counted, and marks the cases
where sdim takes longer.  Needs stim.
"""

import statistics
import sys
import time

import numpy as np
import stim

from sdim._clifford_unitary import tableau_from_unitary, unitary_from_tableau
from sdim._determined import count_determined_measurements
from sdim._diagrams import circuit_svg, circuit_text
from sdim._explain import explain_errors
from sdim._flip_simulator import FlipSimulator
from sdim._sat import shortest_error_sat_problem
from sdim._time_reverse import time_reversed_for_flows
from sdim._flows import flow_generators, has_all_flows, has_flow
from sdim._regions import detecting_regions
from sdim.dem import DetectorErrorModel
from sdim.stim_io import from_stim


def timed(call) -> float:
    call()
    times = []
    for _ in range(5):
        start = time.perf_counter()
        call()
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def _explain_stim(circuit):
    one = stim.DetectorErrorModel()
    one.append(next(i for i in circuit.detector_error_model().flattened() if i.type == "error"))
    return lambda: circuit.explain_detector_error_model_errors(dem_filter=one)


def _explain_sdim(circuit):
    one = DetectorErrorModel.from_circuit(circuit)
    one = DetectorErrorModel(2, one.num_detectors, one.num_observables, one.mechanisms[:1])
    return lambda: explain_errors(circuit, one)


def cases():
    """(name, case, stim call, sdim call)."""
    for task, short in (("surface_code:rotated_memory_z", "surface"), ("repetition_code:memory", "repetition")):
        for d in (11, 21):
            theirs = stim.Circuit.generated(task, distance=d, rounds=d, after_clifford_depolarization=0.001)
            ours = from_stim(str(theirs))
            where = f"{short} d={d}"
            clean = theirs.without_noise()
            generators = clean.flow_generators()
            mine = flow_generators(ours)
            yield "has_all_flows", where, lambda s=clean, g=generators: s.has_all_flows(g, unsigned=True), \
                lambda c=ours, g=mine: has_all_flows(c, g, unsigned=True)
            middle = len(generators) // 2
            yield "has_flow_unsigned", where, lambda s=clean, f=generators[middle]: s.has_flow(f, unsigned=True), \
                lambda c=ours, f=mine[len(mine) // 2]: has_flow(c, f, unsigned=True)
            yield "region_paulis", where, lambda s=theirs: s.detecting_regions(), \
                lambda c=ours: dict(detecting_regions(c))
            yield "determined", where, theirs.count_determined_measurements, \
                lambda c=ours: count_determined_measurements(c)
            for shots in (1, 1024):
                def flip_stim(s=theirs, shots=shots):
                    stim.FlipSimulator(batch_size=shots, num_qubits=s.num_qubits, seed=1).do(s)

                def flip_sdim(c=ours, shots=shots):
                    FlipSimulator(batch_size=shots, num_qubits=c.num_qudits, seed=1).do(c)

                yield f"flip_simulator_{shots}", where, flip_stim, flip_sdim
            yield ("time_reverse", where, lambda s=theirs: s.time_reversed_for_flows([]),
                   lambda c=ours: time_reversed_for_flows(c))
            yield "shortest_sat", where, theirs.shortest_error_sat_problem, lambda c=ours: shortest_error_sat_problem(c)
            yield "explain_one_error", where, _explain_stim(theirs), _explain_sdim(ours)
            yield "diagram_text", where, lambda s=theirs: str(s.diagram("timeline-text")), \
                lambda c=ours: circuit_text(c)
            yield "diagram_svg", where, lambda s=theirs: str(s.diagram("timeline-svg")), \
                lambda c=ours: circuit_svg(c)
    for n in (1, 2, 4, 6):
        tableau = stim.Tableau.random(n)
        matrix = tableau.to_unitary_matrix(endian="big").astype(np.complex128)
        ours = tableau_from_unitary(matrix, 2)
        yield "tableau_from_unitary", f"n={n}", \
            lambda m=matrix: stim.Tableau.from_unitary_matrix(m, endian="big"), \
            lambda m=matrix: tableau_from_unitary(m, 2)
        yield "unitary_from_tableau", f"n={n}", lambda t=tableau: t.to_unitary_matrix(endian="big"), \
            lambda t=ours: unitary_from_tableau(t)


def main(names) -> int:
    lost = 0
    for name, case, theirs, ours in cases():
        if names and name not in names:
            continue
        a, b = timed(theirs), timed(ours)
        lost += b > a
        print(f"{name:22s} {case:18s} stim {a * 1000:10.3f} ms   sdim {b * 1000:10.3f} ms"
              f"{'   SLOWER' if b > a else ''}", flush=True)
    return 1 if lost else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
