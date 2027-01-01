"""
The verbs of `python -m sdim` that work on shot files: sample, m2d, convert and sample_dem, with Stim's options.

Data and models are read from stdin where --in is not given, and written to stdout where --out is not given. At
q > 2 the shot files are those of docs/shot-files.md. Everything goes through in blocks.
"""
from __future__ import annotations

import contextlib
import random
import sys
from pathlib import Path

from ._shots import FORMATS, ShotFileError, ShotReader, ShotWriter, _default_chunk, _output, _same_file, np

_USAGE = 1
_PARSE = 2
_REJECT = 3


def add_verbs(sub, common, seed_type, dimension_help: str) -> dict:
    """Adds the four verbs to the subparsers of `python -m sdim` and returns {verb: function of the arguments}."""

    def formats(p, *options, default="01"):
        for option, help in options:
            p.add_argument(option, choices=FORMATS, default=default, help=help)

    def files(p, *options):
        for option, help in options:
            p.add_argument(option, default=None, metavar="FILE", help=help)

    p = sub.add_parser("sample", help="sample measurement records")
    common(p)
    p.add_argument("--shots", type=int, default=1)
    p.add_argument("--seed", type=seed_type, default=None, help="a non-negative integer (default: a random seed)")
    formats(p, ("--out_format", "default 01"))

    p = sub.add_parser("m2d", help="convert measurement records to detectors")
    p.add_argument("--circuit", required=True, metavar="FILE", help="the circuit, as --in of detect")
    p.add_argument("--stim", action="store_true", help="read the circuit as Stim text whatever its name")
    p.add_argument("--dimension", type=int, default=None, metavar="Q", help=dimension_help)
    files(p, ("--in", "the measurement records (default: stdin)"), ("--out", "the detectors (default: stdout)"),
          ("--sweep", "the sweep values of each shot (default: all 0)"), ("--obs_out", "the observables"))
    formats(p, ("--in_format", "default 01"), ("--out_format", "default 01"), ("--sweep_format", "default 01"),
            ("--obs_out_format", "default 01"))
    p.add_argument("--append_observables", action="store_true", help="write the observables after the detectors")
    p.add_argument("--skip_reference_sample", action="store_true", help="take every noiseless record to be 0")
    p.add_argument("--ran_without_feedback", action="store_true",
                   help="the records were taken without the Paulis that records control")

    p = sub.add_parser("convert", help="rewrite a shot file in another format")
    files(p, ("--in", "default: stdin"), ("--out", "default: stdout"), ("--obs_out", "take the observables out to here"),
          ("--circuit", "take the numbers of columns from this circuit, with --types"),
          ("--dem", "take the numbers of detectors and observables from this error model"))
    formats(p, ("--in_format", "default 01"), ("--out_format", "default 01"), ("--obs_out_format", "default 01"))
    p.add_argument("--stim", action="store_true", help="read the circuit as Stim text whatever its name")
    p.add_argument("--types", default=None, metavar="MDL", help="what a shot of --circuit holds: letters of M, D, L")
    for name in ("--num_measurements", "--num_detectors", "--num_observables", "--bits_per_shot"):
        p.add_argument(name, type=int, default=None, metavar="N")
    p.add_argument("--dimension", type=int, default=None, metavar="Q", help=dimension_help)

    p = sub.add_parser("sample_dem", help="sample an error model, or replay its errors")
    files(p, ("--in", "the model, Stim's .dem text or sdim's (default: stdin)"),
          ("--out", "the detectors (default: stdout)"), ("--obs_out", "the observables"),
          ("--err_out", "the errors of each shot"), ("--replay_err_in", "take the errors from here"))
    formats(p, ("--out_format", "default 01"), ("--obs_out_format", "default 01"), ("--err_out_format", "default 01"),
            ("--replay_err_in_format", "default 01"))
    p.add_argument("--shots", type=int, default=1)
    p.add_argument("--seed", type=seed_type, default=None, help="a non-negative integer (default: a random seed)")
    verbs = {"sample": _sample, "m2d": _m2d, "convert": _convert, "sample_dem": _sample_dem}
    return {name: _checked(verb) for name, verb in verbs.items()}


def _checked(verb):
    """The verb, with what a library call refuses as a message and no traceback."""
    def run(args):
        try:
            verb(args)
        except ShotFileError:
            raise                      # main prints it
        except ValueError as error:
            _fail(str(error))

    return run


def _fail(message: str, code: int = _USAGE):
    from .__main__ import _Exit

    raise _Exit(code, message)


def _circuit(path: str, args):
    from .__main__ import _read

    return _read(path, args.stim, args.dimension, needs_model=False)[0]


def _in(path):
    """A path to read, or stdin."""
    if path is None:
        return sys.stdin.buffer
    if not Path(path).exists():
        _fail(f"cannot open {path}")
    return path


def _out(path):
    return sys.stdout.buffer if path is None else path


def _text(path) -> str:
    try:
        return (sys.stdin.buffer.read() if path is None else Path(path).read_bytes()).decode("utf-8")
    except (OSError, UnicodeDecodeError) as error:
        _fail(f"cannot read {path or 'stdin'}: {error}")


def _model(path):
    from ._dem_files import read_model

    try:
        return read_model(_text(path))
    except ValueError as error:
        _fail(str(error), _PARSE)


@contextlib.contextmanager
def _seeded(seed):
    """The global generators of NumPy and random, which the frame sampler draws from, seeded and then put back."""
    if seed is None:
        yield
        return
    state, numpy_state = random.getstate(), np.random.get_state()
    random.seed(seed)
    np.random.seed([seed >> 32 * k & 0xFFFFFFFF for k in range(max(1, (seed.bit_length() + 31) // 32))])
    try:
        yield
    finally:
        random.setstate(state)
        np.random.set_state(numpy_state)


def _gate_ids(circuit):
    """The gate id of each operation, without making the instructions where the extension can read them."""
    from ._backend import instruction_fields

    operations = circuit.operations
    fields = instruction_fields(operations)
    return np.array([op.gate_id for op in operations], dtype=np.int64) if fields is None else fields[0]


# The bytes of the rows that a command samples before it writes them, which stay in the caches, and the fewest shots, a block of the
# frame samplers or more.
_PIECE_BYTES, _PIECE_SHOTS = 1 << 21, 1024
_DETECTOR = 19        # the id of DETECTOR


def piece_shots(columns: int, dimension: int) -> int:
    """How many shots a command samples at a time. The rows do not depend on it."""
    width = 1 if dimension <= 256 else 2 if dimension <= 1 << 16 else 4
    return max(1, _PIECE_BYTES // (max(columns, 1) * width * _PIECE_SHOTS)) * _PIECE_SHOTS


def _records_of(circuit):
    """
    (the columns of Program.sample_measurements, the places of the M and M_X records among them or None if that is all of them) for a
    circuit that the extension holds as an object and that has no sweep value or FEEDBACK, else None. It makes no instructions.
    """
    from ._backend import _native
    from ._circuit_core import held_core
    from ._magic_feedback import FEEDBACK_GATE_ID
    from .gatedata import SWEEP_ID

    held = None if _native() is None else held_core(circuit)
    if held is None or held[0].has_gate(bytes(gate in (SWEEP_ID, FEEDBACK_GATE_ID) for gate in range(256))):
        return None
    _, measured, records, _, _ = held[0].totals()
    if measured == records:
        return records, None
    places = held[0].measured_columns()
    return None if places is None else (records, places)


def detector_count(circuit) -> int:
    """The detectors of a circuit, without making its instructions if the extension holds it as an object."""
    from ._backend import _native
    from ._circuit_core import held_core

    held = None if _native() is None else held_core(circuit)
    return int((_gate_ids(circuit) == _DETECTOR).sum()) if held is None else held[0].totals()[3]


def _listed_records(circuit) -> tuple:
    """(the class for the program, the circuit without its sweep values, the two of _records_of) from the instructions."""
    from ._feedback_rewrite import FeedbackProgram
    from ._magic_feedback import FEEDBACK_GATE_ID
    from ._sweep import without_sweep
    from .gatedata import SWEEP_ID
    from .program import Program

    ids = _gate_ids(circuit)
    # As Stim's sample, every sweep value is 0.
    if (ids == SWEEP_ID).any():
        circuit = without_sweep(circuit)
        ids = _gate_ids(circuit)
    gates = ids[(ids >= 14) & (ids <= 16)]
    records = np.flatnonzero(gates != 16)                              # a RESET has a column and no record
    return (FeedbackProgram if (ids == FEEDBACK_GATE_ID).any() else Program, circuit, len(gates),
            None if len(records) == len(gates) else records)


def _sample(args) -> None:
    from .program import Program

    circuit = _circuit(args.in_file, args)
    if args.shots < 0:
        _fail("--shots must not be negative")
    if args.out_format == "ptb64" and args.shots % 64:
        _fail(f"ptb64 holds groups of 64 shots, and {args.shots} shots are not a multiple of 64")
    known = _records_of(circuit)
    if known is not None:
        made, (columns, records) = Program, known
    else:
        made, circuit, columns, records = _listed_records(circuit)
    q = int(circuit.dimension)
    try:
        program = made(circuit)
        with _seeded(args.seed):
            packed = q == 2 and args.out_format == "b8"
            width = columns if records is None else len(records)
            chunks = program.iter_measurements(args.shots, chunk_size=piece_shots((width + 7) // 8 if packed else width, q), dtype="auto",
                                               bit_packed=packed, _reset_columns=records is None)
            with _output(_out(args.out)) as target, \
                    ShotWriter(target, args.out_format, num_measurements=width, dimension=q) as writer:
                for values in chunks:
                    writer.write(values, bit_packed=packed)
    except ValueError as error:
        _fail(str(error), _REJECT)


def _m2d(args) -> None:
    from ._m2d import compile_m2d_converter

    circuit = _circuit(args.circuit, args)
    try:
        converter = compile_m2d_converter(circuit, skip_reference_sample=args.skip_reference_sample,
                                          ran_without_feedback=args.ran_without_feedback)
    except ValueError as error:
        _fail(str(error), _REJECT)
    converter.convert_file(
        measurements_filepath=_in(getattr(args, "in")), measurements_format=args.in_format,
        sweep_bits_filepath=None if args.sweep is None else _in(args.sweep), sweep_bits_format=args.sweep_format,
        detection_events_filepath=_out(args.out), detection_events_format=args.out_format,
        append_observables=args.append_observables, obs_out_filepath=args.obs_out,
        obs_out_format=args.obs_out_format)


def _columns(args) -> tuple:
    """(measurements, detectors, observables, q) of the file that convert reads."""
    given = [args.num_measurements, args.num_detectors, args.num_observables]
    q = args.dimension
    if args.circuit is not None:
        from ._m2d import compile_m2d_converter

        if args.types is None:
            _fail("--types is needed with --circuit: which of M, D and L a shot holds")
        circuit = _circuit(args.circuit, args)
        try:
            sizes = compile_m2d_converter(circuit, skip_reference_sample=True)
        except ValueError as error:
            _fail(str(error), _REJECT)
        q = int(circuit.dimension)
        counts = (sizes.num_measurements, sizes.num_detectors, sizes.num_observables)
    elif args.dem is not None:
        model = _model(args.dem).model
        if q is not None and q != model.dimension:
            _fail(f"--dimension {q} differs from the dimension {model.dimension} of {args.dem}")
        q = int(model.dimension)
        counts = (0, int(model.num_detectors), int(model.num_observables))
    elif any(n is not None for n in given):
        counts = tuple(n or 0 for n in given)
    elif args.bits_per_shot is not None:
        if args.out_format == "dets" or args.obs_out is not None:
            _fail("--bits_per_shot does not say which columns are what; give the --num_ options")
        counts = (args.bits_per_shot, 0, 0)
    else:
        _fail("give --circuit with --types, --dem, the --num_ options or --bits_per_shot")
    if args.types is not None:
        if not args.types or set(args.types) - set("MDL"):
            _fail(f"--types takes letters of M, D and L, not {args.types!r}")
        counts = tuple(n if letter in args.types else 0 for letter, n in zip("MDL", counts))
    if min(counts) < 0:
        _fail("the numbers of columns cannot be negative")
    return counts + (2 if q is None else q,)


def _convert(args) -> None:
    nm, nd, no, q = _columns(args)
    source = _in(getattr(args, "in"))
    split = args.obs_out is not None
    if split and _same_file(args.out, args.obs_out):
        _fail("--out and --obs_out need two files")
    if getattr(args, "in") is not None and any(_same_file(source, p) for p in (args.out, args.obs_out)):
        _fail("convert cannot write over its input")
    if "numpy" not in sys.modules:
        from ._convert import convert

        if convert(args, source, (nm, nd, no), q):
            return
    with ShotReader(source, args.in_format, num_measurements=nm, num_detectors=nd, num_observables=no,
                    dimension=q) as reader:
        size = _default_chunk(reader._layout)
        with _output(_out(args.out)) as target, \
                (_output(args.obs_out) if split else contextlib.nullcontext()) as obs_target:
            with (ShotWriter(obs_target, args.obs_out_format, num_observables=no, dimension=q) if split
                  else contextlib.nullcontext()) as observables, \
                    ShotWriter(target, args.out_format, num_measurements=nm, num_detectors=nd,
                               num_observables=0 if split else no, dimension=q) as writer:
                while True:
                    values = reader.read(size)
                    if not values.shape[0]:
                        break
                    if split:
                        observables.write(values[:, nm + nd:])
                        values = values[:, :nm + nd]
                    writer.write(values)


def _sample_dem(args) -> None:
    from ._dem_files import sample_write

    read = _model(getattr(args, "in"))
    if args.shots < 0:
        _fail("--shots must not be negative")
    try:
        sampler = read.model.compile_sampler(seed=args.seed, dtype="auto")
    except ValueError as error:
        _fail(str(error), _REJECT)
    replay = None if args.replay_err_in is None else _in(args.replay_err_in)
    sample_write(sampler, args.shots, det_out_file=_out(args.out), det_out_format=args.out_format,
                 obs_out_file=args.obs_out, obs_out_format=args.obs_out_format, err_out_file=args.err_out,
                 err_out_format=args.err_out_format, replay_err_in_file=replay,
                 replay_err_in_format=args.replay_err_in_format, invert=read.invert)
