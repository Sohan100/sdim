"""
The private `_weighting` option of "union_find": edge lengths from the chances and a second pass. The native
kernel, the numba kernel and `decode_correction` are held to the Python reference, which makes its
lengths and partners from the model itself.
"""

import pickle
import zlib
from pathlib import Path

import numpy as np
import pytest

from sdim.dem import DetectorErrorModel, ErrorMechanism

from shepherd.decoder import Decoder
from shepherd.decoders import union_find
from shepherd.decoders._union_find_weighted_reference import ReferenceWeightedUnionFind, edge_lengths, lg

OPTIONS = [{"_weighting": "lengths"}, {"_weighting": "second_pass"}, {"_weighting": "both"}]
NAMES = ["lengths", "second pass", "both"]
PRIMES = [2, 3, 5, 7, 65537, 2147483629]


def compile_(dem, **kw):
    return Decoder.create("union_find", **kw).compile_decoder_for_dem(dem)


def random_model(q, seed, *, nd=12, mechanisms=30, chances=None, boundary=True):
    """Mechanisms of rank 1 or 2 whose generators touch one or two detectors, some an observable."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(mechanisms):
        gens = []
        for _ in range(int(rng.integers(1, 3))):
            size = int(rng.integers(1 if boundary else 2, 3))
            g = {int(t): int(rng.integers(1, q)) for t in rng.choice(nd, size, replace=False)}
            if rng.random() < 0.3:
                g[nd] = int(rng.integers(1, q))
            gens.append(g)
        p = float(rng.random() * 0.1) if chances is None else float(chances[rng.integers(len(chances))])
        out.append(ErrorMechanism(p, gens, "m"))
    return DetectorErrorModel(q, nd, 1, out)


def split_model(q, seed, *, parts=2, nd=6, mechanisms=40):
    """
    A model with `parts` sets of `nd` detectors that no edge joins: a mechanism of rank 1 to 3,
    each generator on one or two detectors of one set.
    """
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(mechanisms):
        gens = []
        for part in rng.choice(parts, int(rng.integers(1, min(parts, 3) + 1)), replace=False):
            size = int(rng.integers(1, 3))
            g = {int(part) * nd + int(t): int(rng.integers(1, q)) for t in rng.choice(nd, size, replace=False)}
            if rng.random() < 0.3:
                g[parts * nd] = int(rng.integers(1, q))
            gens.append(g)
        out.append(ErrorMechanism(float(rng.random() * 0.1), gens, "m"))
    return DetectorErrorModel(q, parts * nd, 1, out)


def syndromes(dem, seed, shots=150, most=6):
    """Sums of a few generators of the model, so that most clusters can become valid."""
    rng = np.random.default_rng(seed)
    q, nd = dem.dimension, dem.num_detectors
    gens = [g for m in dem.mechanisms for g in m.generators]
    out = np.zeros((shots, nd), dtype=np.int64)
    for row in out:
        for _ in range(int(rng.integers(0, most + 1))):
            a = int(rng.integers(1, q))
            for t, v in gens[rng.integers(len(gens))].items():
                if t < nd:
                    row[t] = (row[t] + a * v) % q
    return out


def check_all_paths(dem, options, det, **kw):
    """Native, numba, `decode_correction` and the reference from the model give the same."""
    plain = compile_(dem)
    ref = ReferenceWeightedUnionFind(dem, plain, lengths=options["_weighting"] != "second_pass",
                                     second_pass=options["_weighting"] != "lengths")
    want = ref.decode_shots(det)
    decoder = compile_(dem, **options, **kw)
    length, ptr, partner = decoder._weighting
    assert length.tolist() == ref.lengths
    if options["_weighting"] != "lengths":
        assert [partner[ptr[e]:ptr[e + 1]].tolist() for e in range(len(length))] == ref.partners
    else:
        assert not partner.size
    np.testing.assert_array_equal(decoder.decode_shots(det), want)
    np.testing.assert_array_equal(decoder.decode_shots_reference(det), want)
    decoder._growth = None                               # the numba kernel alone
    np.testing.assert_array_equal(decoder.decode_shots(det), want)
    return decoder


@pytest.mark.parametrize("n, value", [(1, 0), (3, 6807362105), (10, 14267572527), (2 ** 62 - 1, 266287972351)])
def test_lg(n, value):
    assert lg(n) == value


@pytest.mark.parametrize("q, chances, want", [
    (3, [0.001, 0.01, 0.1, 0.75, 0.9, 0.0, 1.0], [22, 15, 8, 1, 1, 130, 1]),
    (2, [0.01, 0.01, 0.02, 0.03], [9, 9, 7, 7]),
    (5, [0.9, 0.8, 0.01], [2, 2, 2]),                  # the median weight is 0
    (3, [1e-300, 0.01, 0.02], [69, 8, 7]),
    (7, [0.6, 0.58, 0.57], [1, 8, 32]),
])
def test_lengths_of_one_mechanism_per_edge(q, chances, want):
    assert edge_lengths([int(p * 2.0 ** 62) for p in chances], q) == want
    mechanisms = [ErrorMechanism(p, [{t: 1}], "m") for t, p in enumerate(chances)]
    decoder = compile_(DetectorErrorModel(q, len(chances), 0, mechanisms), _weighting="lengths")
    assert decoder._weighting[0].tolist() == want


@pytest.mark.parametrize("options", OPTIONS, ids=NAMES)
@pytest.mark.parametrize("q", PRIMES)
def test_random_models_agree_with_the_reference(q, options):
    for seed in range(6):
        dem = random_model(q, seed)
        check_all_paths(dem, options, syndromes(dem, seed + 100))


@pytest.mark.parametrize("options", OPTIONS, ids=NAMES)
@pytest.mark.parametrize("chances", [[0.0], [0.6, 0.9, 1.0], [0.0, 1e-300, 0.01, 0.7], [1e-6, 0.4]],
                         ids=["zero", "above half", "mixed", "far apart"])
def test_extreme_chances(chances, options):
    for seed in range(3):
        dem = random_model(3, seed, chances=chances)
        check_all_paths(dem, options, syndromes(dem, seed))


@pytest.mark.parametrize("options", OPTIONS, ids=NAMES)
def test_large_clusters(options):
    """max_cluster_cells=1 sends every cluster to the sparse elimination of the numba kernel."""
    dem = random_model(5, 1, nd=30, mechanisms=60)
    det = syndromes(dem, 2, most=20)
    decoder = check_all_paths(dem, options, det, max_cluster_cells=1)
    assert decoder.last_sparse_rows.any()
    decoder.decode_shots(det)
    assert decoder.last_sparse_fill[0] > 0


@pytest.mark.parametrize("options", OPTIONS, ids=NAMES)
def test_without_a_boundary(options):
    dem = random_model(7, 3, boundary=False)
    check_all_paths(dem, options, syndromes(dem, 4))


@pytest.mark.parametrize("parts", [2, 4])
@pytest.mark.parametrize("options", OPTIONS, ids=NAMES)
@pytest.mark.parametrize("q", PRIMES)
def test_models_of_several_parts_agree_with_the_reference(q, options, parts):
    for seed in range(3):
        dem = split_model(q, seed, parts=parts)
        decoder = check_all_paths(dem, options, syndromes(dem, seed + 100))
        assert bool(decoder._weighting[2].size) == (options["_weighting"] != "lengths")


def partner_lists(decoder):
    _, ptr, partner = decoder._weighting
    return {decoder.edge_dets[e]: [decoder.edge_dets[b] for b in partner[ptr[e]:ptr[e + 1]]]
            for e in range(len(ptr) - 1)}


def test_a_connected_graph_has_no_partners_and_the_first_pass_is_the_answer():
    chain = [ErrorMechanism(0.01, [{t: 1, t + 1: 1}], "m") for t in range(5)]
    pairs = [ErrorMechanism(0.05, [{t: 1, t + 1: 1}, {t + 2: 1, t + 3: 1}], "m") for t in range(3)]
    dem = DetectorErrorModel(3, 6, 0, chain + pairs)
    det = syndromes(dem, 1)
    for on, off in (("second_pass", None), ("both", "lengths")):
        decoder = check_all_paths(dem, {"_weighting": on}, det)
        assert not decoder._weighting[2].size
        np.testing.assert_array_equal(decoder.decode_shots(det), compile_(dem, _weighting=off).decode_shots(det))


def test_one_detector_edges_do_not_join_parts():
    """The boundary is not a vertex: the edges on 0 and on 1 alone leave the two apart."""
    dem = DetectorErrorModel(3, 2, 0, [ErrorMechanism(0.01, [{0: 1}, {1: 1}], "m")])
    for options in OPTIONS[1:]:
        assert partner_lists(check_all_paths(dem, options, syndromes(dem, 2))) == {(0,): [(1,)], (1,): [(0,)]}


def test_a_mechanism_with_edges_in_three_parts():
    dem = DetectorErrorModel(3, 6, 0, [ErrorMechanism(0.01, [{0: 1, 1: 1}, {2: 1, 3: 1}, {4: 1, 5: 1}], "m")])
    edges = [(0, 1), (2, 3), (4, 5)]
    for options in OPTIONS[1:]:
        lists = partner_lists(check_all_paths(dem, options, syndromes(dem, 3)))
        assert lists == {e: [b for b in edges if b != e] for e in edges}


def test_an_edge_of_chance_0_still_joins_parts():
    link = ErrorMechanism(0.0, [{1: 1, 2: 1}], "m")
    both = ErrorMechanism(0.01, [{0: 1, 1: 1}, {2: 1, 3: 1}], "m")
    for options in OPTIONS[1:]:
        assert not compile_(DetectorErrorModel(3, 4, 0, [both, link]), **options)._weighting[2].size
        assert compile_(DetectorErrorModel(3, 4, 0, [both]), **options)._weighting[2].size == 2


def test_an_unknown_value_of_the_option_is_refused():
    for value in ("Both", "", True, False):
        with pytest.raises(ValueError, match="_weighting"):
            Decoder.create("union_find", _weighting=value)


def test_no_edge_has_a_partner():
    dem = DetectorErrorModel(3, 4, 0, [ErrorMechanism(0.01, [{t: 1, t + 1: 2}], "m") for t in range(3)])
    det = syndromes(dem, 1)
    decoder = check_all_paths(dem, {"_weighting": "second_pass"}, det)
    assert not decoder._weighting[2].size
    np.testing.assert_array_equal(decoder.decode_shots(det), compile_(dem).decode_shots(det))


@pytest.mark.parametrize("options", OPTIONS, ids=NAMES)
def test_a_model_without_edges(options):
    decoder = compile_(DetectorErrorModel(3, 2, 1, []), **options)
    assert decoder.decode_shots(np.array([[0, 0], [1, 0]])).tolist() == [[0], [0]]


@pytest.mark.parametrize("options", OPTIONS, ids=NAMES)
def test_lines_named_threads_sparse_form_and_pickle(options):
    dem = random_model(3, 8, nd=40, mechanisms=120)
    det = np.tile(syndromes(dem, 9, shots=200), (20, 1))
    decoder = compile_(dem, **options)
    want = decoder.decode_shots(det)
    np.testing.assert_array_equal(decoder._decode_shots_threads(det, 4), want)
    shot, detector = np.nonzero(det)
    ptr = np.concatenate([[0], np.cumsum(np.bincount(shot, minlength=len(det)))])
    np.testing.assert_array_equal(decoder.decode_shots_sparse(ptr, detector, det[shot, detector]), want)
    np.testing.assert_array_equal(decoder.decode_shots_with_lines(det)[0], want)
    np.testing.assert_array_equal(pickle.loads(pickle.dumps(decoder)).decode_shots(det), want)


def test_the_lines_of_a_second_pass_are_those_of_its_correction():
    dem = random_model(5, 11, nd=20, mechanisms=60)
    det = syndromes(dem, 12, most=10)
    decoder = compile_(dem, _weighting="both")
    record, count = np.zeros((20 * len(det), 3), dtype=np.int64), np.zeros(1, dtype=np.int64)
    decoder._decode_sparse(*decoder._fired(det), (record, count))
    record = record[:count[0]]
    for shot, row in enumerate(det):
        edges, powers, _ = decoder.decode_correction(row)
        assert record[record[:, 0] == shot, 1:].tolist() == [[e, x] for e, x in zip(edges, powers.tolist())]


@pytest.mark.parametrize("options", OPTIONS, ids=NAMES)
def test_settings_name_an_option_only_when_it_is_on(options):
    dem = random_model(3, 0)
    plain, on = Decoder.create("union_find"), Decoder.create("union_find", **options)
    assert plain.params == {"max_cluster_cells": union_find.DEFAULT_MAX_CLUSTER_CELLS, "edges": "auto"}
    assert plain.resolved_params(dem) == {**plain.params, "edges": "generators"}
    assert on.resolved_params(dem) == {**plain.resolved_params(dem), **options}
    assert on.version == plain.version and on.fingerprint() != plain.fingerprint()
    assert compile_(dem)._weighting is None


@pytest.mark.parametrize("options", OPTIONS, ids=NAMES)
def test_refusals(options):
    with pytest.raises(ValueError, match="edges"):
        Decoder.create("union_find", edges="lines", **options)
    hyper = DetectorErrorModel(3, 3, 0, [ErrorMechanism(0.01, [{0: 1, 1: 1, 2: 1}], "m")])
    with pytest.raises(ValueError, match="two detectors"):
        compile_(hyper, **options)
    table = DetectorErrorModel.from_circuit(_table_circuit())
    with pytest.raises(ValueError, match="table mechanisms"):
        compile_(table, **options)


@pytest.mark.parametrize("options", OPTIONS, ids=NAMES)
@pytest.mark.parametrize("probability", [float("nan"), -0.1, 1.5, float("inf")])
def test_a_probability_outside_0_to_1_is_refused(probability, options):
    dem = DetectorErrorModel(3, 2, 0, [ErrorMechanism(0.1, [{0: 1}], "fine"),
                                       ErrorMechanism(0.1, [{1: 1}], "the bad one")])
    dem.mechanisms[1].probability = probability
    with pytest.raises(ValueError, match="mechanism 1 .*the bad one"):
        compile_(dem, **options)
    compile_(dem)                                        # the plain decoder is as it was


@pytest.mark.parametrize("options", OPTIONS, ids=NAMES)
@pytest.mark.parametrize("q", [2, 3])
def test_every_non_zero_byte_of_a_boolean_array_is_true(q, options):
    dem = random_model(q, 5)
    clean = syndromes(dem, 6) != 0
    odd = (clean * np.random.default_rng(7).choice(np.array([1, 2, 4, 255], dtype=np.uint8), clean.shape)).view(bool)
    decoder = compile_(dem, **options)
    want = decoder.decode_shots(clean)
    np.testing.assert_array_equal(decoder.decode_shots(odd), want)
    np.testing.assert_array_equal(decoder.decode_shots_reference(odd), want)
    np.testing.assert_array_equal(decoder._decode_shots_threads(np.tile(odd, (60, 1)), 4), np.tile(want, (60, 1)))
    decoder._growth = None
    np.testing.assert_array_equal(decoder.decode_shots(odd), want)


# Checksums on the circuits of benchmarks/compare: q, distance, p, shots, then of the predictions
# with "lengths", "both" and "second_pass", and the number and checksum of the partner pairs.
CHECKS = [
    (2, 5, 0.008, 2000, "db5764ab", "89c62cdf", "07f2d74e", 315, "f053956d"),
    (3, 3, 0.008, 2000, "763983ea", "8ad92be4", "875c7176", 43, "b4653b04"),
    (3, 5, 0.008, 2000, "c0346767", "35b4d4a2", "4092bfbc", 366, "f19d535e"),
    (5, 5, 0.004, 2000, "461684db", "cb0706cb", "e8da2b2d", 450, "285bfc32"),
    (7, 5, 0.008, 1000, "8f2af05d", "dc2ad6f4", "2b10d3bd", 453, "85b42239"),
    (65537, 3, 0.008, 500, "8d4b6aa8", "2a291e07", "436956a6", 72, "f825bf0c"),
    (2147483629, 3, 0.008, 200, "b292ba69", "8d16d221", "230d0e48", 72, "f825bf0c"),
]
COMPARE = Path(__file__).resolve().parents[2] / "benchmarks" / "compare"


@pytest.mark.skipif(not (COMPARE / "circuits.py").exists(), reason="the circuits of benchmarks/compare are not here")
@pytest.mark.parametrize("q, distance, p, shots, lengths, both, second, pairs, pairs_sum", CHECKS)
def test_check_values(q, distance, p, shots, lengths, both, second, pairs, pairs_sum, monkeypatch):
    monkeypatch.setattr("sdim._streams.EVENTS", False)      # the shots of sdim 2.0, which the checksums are for
    for path in (COMPARE, COMPARE / "adapters"):
        monkeypatch.syspath_prepend(str(path))
    from circuits import Spec, build
    from sdim_adapter import to_sdim

    dem = DetectorErrorModel.from_circuit(to_sdim(build(Spec(family="surface", d=q, L=distance, noise="dep", p=p))))
    det = dem.compile_sampler(7).sample(shots)[0]
    for options, want in zip((OPTIONS[0], OPTIONS[2], OPTIONS[1]), (lengths, both, second)):
        predicted = compile_(dem, **options).decode_shots(det)
        assert _checksum(predicted) == want, options
    _, ptr, partner = compile_(dem, _weighting="second_pass")._weighting
    found = np.column_stack([np.repeat(np.arange(len(ptr) - 1), np.diff(ptr)), partner])
    assert (len(found), _checksum(found)) == (pairs, pairs_sum)


def _checksum(values):
    return f"{zlib.crc32(np.ascontiguousarray(values, dtype='<i8').tobytes()):08x}"


def _table_circuit():
    from sdim import Circuit
    c = Circuit(1, 3)
    c.add_gates("RESET", [0])
    c.add_gates("N1", [0], pauli_probs={(1, 0): 0.02, (2, 0): 0.01})
    c.add_gates("M", [0])
    c.add_gate("DETECTOR", expr="rec[-1]")
    return c


@pytest.mark.parametrize("options", OPTIONS, ids=NAMES)
def test_results_rows_name_the_option_and_are_not_summed_with_plain_ones(options, tmp_path):
    """The task id is that of the plain decoder, so only the settings tell the rows apart."""
    from test_collect import repetition_circuit

    from shepherd.collect import collect
    from shepherd.task import Task

    path = tmp_path / "rows.jsonl"
    made = Task(repetition_circuit(), "union_find")
    on = {"union_find": Decoder.create("union_find", **options)}
    (stats,) = collect(tasks=[made], num_workers=0, max_shots=500, custom_decoders=on, save_resume_filepath=path)
    assert stats.strong_id == made.strong_id()
    assert stats.decoder_settings == {"max_cluster_cells": union_find.DEFAULT_MAX_CLUSTER_CELLS,
                                      "edges": "generators", **options}
    with pytest.raises(ValueError, match="settings"):
        collect(tasks=[made], num_workers=0, max_shots=1000, save_resume_filepath=path)
