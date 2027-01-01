"""
python -m sdim: sampling and detector error models from the command line.

    python -m sdim detect         --in C [--dimension Q] --shots N [--seed S]
                                  [--out F] [--out_format 01|b8|dets|r8|txt] [--obs_out F]
    python -m sdim analyze_errors --in C [--dimension Q] [--out F]
                                  [--clifford-cutoff T|inf] [--erasure] [--format dem|xdem|qxdem]

The verbs are those of xtim's and Stim's command lines. `--in` reads a Stim circuit (a file ending in
`.stim`, or any file with `--stim`) through `sdim.stim_io.from_stim` at the dimension `--dimension`
(2 by default), or an sdim `.chp` circuit through `sdim.circuit_io.read_circuit` (its dimension
is in the file, and `--dimension`, if given, must match it). At composite q, Clifford circuits can also
be sampled and analyzed. A circuit with non-Clifford gates goes to `sdim.magic` and requires a prime q.

`detect` samples the detectors to `--out` (default stdout) and, with `--obs_out`, the observables, from
one run, as shifts from their noiseless values. The rows are those of `Program.sample_detectors` after `random` and
NumPy's generator are seeded as for `sample`, or of `sdim.magic` for a circuit with non-Clifford gates. The output formats at q = 2 are
Stim's, byte for byte:

- `01`: one line per shot of `0` and `1` characters.
- `b8`: per shot ceil(n / 8) bytes, bit k of the row at byte k >> 3, bit k & 7.
- `dets`: one line per shot, `shot` followed by the set bits as `D<k>` (detectors) or `L<k>`
  (observables, in the `--obs_out` file).
- `r8`: per shot, the number of 0s before each set bit as a byte, then the 0s after the last set bit,
  each count of 255 or more written as 255 bytes followed by the rest.

At q > 2 the shifts are residues mod q, so only `txt` (one line per shot of residues separated by spaces,
the default there) and `dets` (`D<k>=<value>` for each non-zero value) apply.

`detect` also takes --out_format hits and ptb64, --obs_out_format (the format of --out by default) and
--append_observables, which writes the observables after the detectors.

The verbs `sample`, `m2d`, `convert` and `sample_dem` are Stim's, on shot files in every format of
docs/shot-files.md (see sdim._cli_shots).

`analyze_errors` writes the detector error model of `sdim.magic.detector_error_model_text`, as xtim's
`analyze_errors` does: at q = 2 Stim's DEM text, which Stim and PyMatching read, and at q > 2 sdim's DEM
syntax, which `sdim.dem.DetectorErrorModel.read_from_file` reads. A fault with a Clifford residue becomes
pattern lines that flip at most `--clifford-cutoff` detectors (2 by default, `inf` for every pattern),
and the dropped mass is reported in a comment. `--erasure` writes each such fault as one erasure line
instead, which no decoder reads. The detector coordinates of a Stim circuit are kept. `--format xdem`
writes xtim's extended xdem file (q = 2), and `--format qxdem` the exact extended model of
`sdim.magic.to_dem` (or the `.qdem` text of `sdim.dem` for a circuit without non-Clifford gates), at
every q. At composite q, `dem` and `qxdem` both write the compact Clifford model. Read it with
`DetectorErrorModel.read_from_file(path, check_dimension_prime=False)` or `sample_dem`. Converting to
generator lines still needs a prime dimension.

Exit codes, as xtim's: 0 success, 2 a circuit that cannot be read (the message gives the line), 3 a
circuit outside the class of `sdim.magic` (a `MagicCircuitError` other than
`NONDETERMINISTIC_DETECTOR`), 4 a circuit with no detector error model (a detector or observable that
is random without noise, or another `ValueError` of the model, such as a line budget), 1 anything
else (unreadable files, usage errors).
"""
from __future__ import annotations

import sys

if __name__ == "__main__":      # before the imports that a short command doesn't need
    from ._first_sample import leave, sample

    if (_code := sample(sys.argv[1:])) is not None:
        if not _code:
            leave()
        sys.exit(_code)

import argparse
import contextlib
import gc
import os
from pathlib import Path

from . import gatedata
from ._shots import ShotFileError, np

_USAGE = 1
_PARSE = 2
_REJECT = 3
_NO_DEM = 4


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(_USAGE, f"{self.prog}: error: {message}\n")


class _Exit(Exception):
    def __init__(self, code: int, message: str):
        super().__init__(message)
        self.code = code


def _read(path: str, stim_text: bool, dimension):
    """
    The circuit of `path`, and the `StimInfo` of a Stim circuit (None for a .chp file).

    `dimension` is the value of --dimension, None when it was not given: 2 for a Stim circuit, and
    for a .chp file it must equal the dimension the file declares.
    """
    from .circuit_io import read_circuit
    from .gatedata import _is_prime_dimension
    from .stim_io import from_stim

    # Keep the parse error from the circuit reader for primes beyond the supported range.
    if dimension is not None and not 2 <= dimension < 2 ** 31 and not _is_prime_dimension(dimension):
        raise _Exit(_USAGE, f"--dimension must be between 2 and 2147483647, got {dimension}")
    p = Path(path)
    if not p.is_file():
        raise _Exit(_USAGE, f"cannot open {path}")
    if stim_text or p.suffix.lower() == ".stim":
        try:
            text = p.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError) as error:
            raise _Exit(_USAGE, f"cannot read {path}: {error}") from None
        try:
            return from_stim(text, 2 if dimension is None else dimension, return_info=True)
        except ValueError as error:
            raise _Exit(_PARSE, str(error)) from None
    try:
        circuit = read_circuit(str(p))
    except (OSError, UnicodeDecodeError) as error:
        raise _Exit(_USAGE, f"cannot read {path}: {error}") from None
    except ValueError as error:
        raise _Exit(_PARSE, str(error)) from None
    if dimension is not None and dimension != circuit.dimension:
        raise _Exit(_USAGE, f"--dimension {dimension} differs from the dimension {circuit.dimension} that {path} "
                            "declares; a .chp file sets its own dimension")
    return circuit, None


def _has_magic(circuit) -> bool:
    from .circuit import _open_store
    from .gatedata import _MAGIC_ONLY_GATE_IDS

    # SPP and record-controlled Paulis are Clifford, but only sdim.magic samples them.
    store = _open_store(circuit)
    if store is not None:
        return store.runs_gate(_MAGIC_ONLY_GATE_IDS)
    return any(instr.gate_id in _MAGIC_ONLY_GATE_IDS for instr in circuit.operations)


def _refusal(error: Exception) -> _Exit:
    from .magic import MagicCircuitError

    if isinstance(error, MagicCircuitError) and error.code != "NONDETERMINISTIC_DETECTOR":
        return _Exit(_REJECT, str(error))
    return _Exit(_NO_DEM, str(error))


def _check_fixed(circuit) -> None:
    """Refuses a circuit without a detector error model, such as one with a detector that is random without noise."""
    from . import _backend

    native = _backend._native()
    if native is not None:
        from ._circuit_object import held_core

        held = held_core(circuit)
        if held is not None and gatedata._is_prime_dimension(held[0].dimension) and native.has_fixed_detectors(held[0]):
            return
    from .dem import DetectorErrorModel

    # A compact model tests determinism even when the dimension is composite. Only a conversion to
    # generator lines would require a field.
    DetectorErrorModel.from_circuit(circuit, check_dimension_prime=False)


def _batches(circuit, args):
    """
    The detectors and observables of `detect`, as pairs of arrays, at least one. The rows are those of `Program.sample_detectors`
    with both global generators seeded. A circuit that only sdim.magic runs gets the rows of its sampler, in one pair.
    """
    try:
        if _has_magic(circuit):
            from .magic import compile_sampler

            yield compile_sampler(circuit, seed=args.seed, dtype="auto").sample(args.shots)
            return
        _check_fixed(circuit)
        from ._cli_shots import _seeded, detector_count, piece_shots
        from .program import Program

        with _seeded(args.seed):
            if not args.shots:
                yield Program(circuit).sample_detectors(args.shots, dtype="auto")
            else:
                size = piece_shots(detector_count(circuit), int(circuit.dimension))
                yield from Program(circuit).iter_detectors(args.shots, chunk_size=size, dtype="auto")
    except ValueError as error:
        raise _refusal(error) from None


def _check_format(fmt: str, q: int) -> None:
    """Refuses an output format that cannot hold residues mod q, before anything is sampled or opened."""
    if fmt in ("01", "b8", "r8") and q != 2:
        raise _Exit(_USAGE, f"--out_format {fmt} writes bits and needs q = 2 (this circuit has q = {q}); "
                            "use txt or dets")


@contextlib.contextmanager
def _row_writer(out, fmt: str, label: str, q: int, columns: int):
    """A function that writes shot rows (shots x columns residues) in one of the formats of the module docstring, piece by piece."""
    if fmt == "txt":
        yield lambda rows: out.writelines((" ".join(map(str, row.tolist())) + "\n").encode() for row in rows)
    elif q > 2 and fmt == "dets":
        def write(rows):
            for row in rows:
                places = np.flatnonzero(row)
                parts = [f" {label}{k}={v}" for k, v in zip(places.tolist(), row[places].tolist())]
                out.write(("shot" + "".join(parts) + "\n").encode())
        yield write
    else:
        from ._shots import ShotWriter

        with ShotWriter(out, fmt, dimension=q, **{"num_detectors" if label == "D" else "num_observables": columns}) as writer:
            yield writer.write


def _opened(path, mode: str):
    try:
        return open(path, mode)
    except OSError as error:
        raise _Exit(_USAGE, f"cannot write {path}: {error}") from None


@contextlib.contextmanager
def _staged(path):
    """
    The file to write for path, which gets its bytes when the block ends without an error. That is a temporary file beside it,
    or path itself where it is a pipe or a device or where its folder takes no new file.
    """
    from ._shots import _replacement

    try:
        target, temporary, mode = _replacement(path)
    except OSError:
        target = temporary = mode = None
    if target is None or mode is not None or not os.path.basename(path):
        with _opened(path, "ab"):           # refuses what cannot be written before anything is
            pass
    if temporary:
        try:
            os.close(os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666 if mode is None else 0o600))
        except OSError:
            temporary = None
    if not temporary:
        yield path
        return
    try:
        yield temporary
        try:
            if mode is not None:
                old, new = os.stat(target), os.stat(temporary)
                if old.st_nlink > 1 or (old.st_uid, old.st_gid) != (new.st_uid, new.st_gid):
                    raise OSError("the other links and the owner stay")
                os.chmod(temporary, mode)
            os.replace(temporary, target)
        except OSError:
            # A mount point and the file of somebody else in a folder like /tmp can be written and not replaced.
            import shutil

            with open(temporary, "rb") as source, _opened(path, "wb") as sink:
                shutil.copyfileobj(source, sink)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(temporary)


@contextlib.contextmanager
def _binary_outputs(path, obs_path=None):
    """Stage both regular files, then close both streams before replacing either file."""
    with contextlib.ExitStack() as stack:
        target = None if path is None else stack.enter_context(_staged(path))
        other = None if obs_path is None else stack.enter_context(_staged(obs_path))
        out = sys.stdout.buffer if target is None else stack.enter_context(_opened(target, "wb"))
        obs = None if other is None else stack.enter_context(_opened(other, "wb"))
        yield out, obs


def _detect(args) -> None:
    circuit, _ = _read(args.in_file, args.stim, args.dimension)
    q = int(circuit.dimension)
    fmt = args.out_format or ("01" if q == 2 else "txt")
    if args.shots < 0:
        raise _Exit(_USAGE, "--shots must not be negative")
    obs_fmt = args.obs_out_format or fmt
    _check_format(fmt, q)
    if args.obs_out is not None:
        from ._shots import _same_file

        _check_format(obs_fmt, q)
        if _same_file(args.out, args.obs_out):
            raise _Exit(_USAGE, "--out and --obs_out need two files")
    if "ptb64" in (fmt, obs_fmt if args.obs_out is not None else fmt) and args.shots % 64:
        raise _Exit(_USAGE, f"ptb64 holds groups of 64 shots, and {args.shots} shots are not a multiple of 64")
    if args.append_observables or args.obs_out_format or "hits" in (fmt, obs_fmt) or "ptb64" in (fmt, obs_fmt):
        _detect_files(args, circuit, fmt, obs_fmt, q)
        return
    with contextlib.closing(_batches(circuit, args)) as batches, contextlib.ExitStack() as outputs:
        det, obs = next(batches)            # before a file is opened, for the errors
        out, obs_out = outputs.enter_context(_binary_outputs(args.out, args.obs_out))
        write = outputs.enter_context(_row_writer(out, fmt, "D", q, det.shape[1]))
        write_obs = None
        if obs_out is not None:
            write_obs = outputs.enter_context(_row_writer(obs_out, fmt, "L", q, obs.shape[1]))
        while True:
            if det is None:
                break
            write(np.asarray(det))
            if write_obs is not None:
                write_obs(np.asarray(obs))
            det, obs = next(batches, (None, None))


def _detect_files(args, circuit, fmt: str, obs_fmt: str, q: int) -> None:
    """
    detect with the options that came with sample_dem and m2d, through the shot writers and in blocks. Their
    files at q > 2 have the header and the end line of docs/shot-files.md.
    """
    from ._shots import ShotWriter, _output

    if "txt" in (fmt, obs_fmt):
        raise _Exit(_USAGE, "txt does not go with --append_observables, --obs_out_format, hits or ptb64")
    with contextlib.closing(_batches(circuit, args)) as batches, contextlib.ExitStack() as outputs:
        det, obs = next(batches)            # before a file is opened, for the errors
        nd, no = det.shape[1], obs.shape[1]
        target = outputs.enter_context(_output(sys.stdout.buffer if args.out is None else args.out))
        obs_target = None if args.obs_out is None else outputs.enter_context(_output(args.obs_out))
        writer = observables = None
        try:
            writer = ShotWriter(target, fmt, num_detectors=nd, num_observables=no if args.append_observables else 0, dimension=q)
            if obs_target is not None:
                observables = ShotWriter(obs_target, obs_fmt, num_observables=no, dimension=q)
            while True:
                if det is None:
                    break
                writer.write(np.concatenate((det, obs), axis=1) if args.append_observables else det)
                if observables is not None:
                    observables.write(obs)
                det, obs = next(batches, (None, None))
            writer.close()
            if observables is not None:
                observables.close()
        finally:
            if writer is not None:
                writer._release()
            if observables is not None:
                observables._release()


def _analyze(args) -> None:
    circuit, info = _read(args.in_file, args.stim, args.dimension)
    limit = 2 if args.clifford_cutoff is None else args.clifford_cutoff
    cutoff = None if limit == "inf" else limit
    if args.format != "dem" and (args.erasure or limit != 2):
        raise _Exit(_USAGE, f"--clifford-cutoff and --erasure are options of --format dem, not of --format "
                            f"{args.format}: " + ("the exact model cuts nothing" if args.format == "qxdem" else
                                                  "an xdem file keeps every Clifford fault as it is"))
    if args.format == "xdem" and int(circuit.dimension) != 2:
        raise _Exit(_USAGE, f"--format xdem writes xtim's files, which hold qubit circuits (q = 2); this circuit "
                            f"has q = {circuit.dimension}. Use --format dem or qxdem")
    if args.keep_tags and (args.format != "dem" or args.erasure or limit != 2 or _has_magic(circuit)):
        raise _Exit(_USAGE, "--keep_tags writes the plain error model of a circuit without T gates, with "
                            "--format dem and neither --erasure nor --clifford-cutoff")
    composite = not gatedata._is_prime_dimension(int(circuit.dimension))
    if composite and (args.erasure or args.clifford_cutoff is not None):
        raise _Exit(_USAGE, f"--erasure and --clifford-cutoff need a prime dimension. At q = {circuit.dimension} "
                            "omit both to write the compact detector error model")
    try:
        if args.format == "qxdem" or composite:
            from .circuit import has_gate

            if not args.no_expectations and has_gate(circuit, ("PAULI_EXPECTATION",)):
                kind = "a qxdem file" if args.format == "qxdem" else "a compact detector error model"
                raise ValueError(f"{kind} has no PAULI_EXPECTATION columns, and this circuit declares some. "
                                 "Pass --no-expectations to write it without them")
        if args.keep_tags:
            from ._tags import TaggedModel, stim_error_model_text

            if int(circuit.dimension) == 2:
                coords = info.detector_coords if info is not None and info.detector_coords else None
                text = stim_error_model_text(circuit, coords)
            else:
                text = str(TaggedModel.from_circuit(circuit))
        elif args.format == "qxdem" or composite:
            if _has_magic(circuit):
                from .magic import to_dem

                text = str(to_dem(circuit))
            else:
                from .dem import DetectorErrorModel

                text = str(DetectorErrorModel.from_circuit(circuit, check_dimension_prime=not composite))
        else:
            from .magic import detector_error_model_text

            coords = info.detector_coords if info is not None and info.detector_coords else None
            text = detector_error_model_text(circuit, clifford_cutoff=cutoff, erasure=args.erasure,
                                             detector_coordinates=coords, format="stim" if args.format == "dem"
                                             else "xdem", stim_info=info,
                                             include_expectations=not args.no_expectations)
    except ValueError as error:
        raise _refusal(error) from None
    with _binary_outputs(args.out) as (out, _):
        out.write(text.encode() if text.endswith("\n") else (text + "\n").encode())


def _seed(text: str) -> int:
    try:
        value = int(text)
    except ValueError:
        value = -1
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer, not {text!r}")
    return value


def _cutoff(text: str):
    if text == "inf":
        return "inf"
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected an integer or inf, not {text!r}") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"expected a non-negative integer or inf, not {value}")
    return value


@contextlib.contextmanager
def _switches(args):
    """
    Sweep values and tags are off in the library (`gatedata._SWEEP_VALUES`, `gatedata._TAGS`). The verbs that work
    on shot files, and analyze_errors --keep_tags, turn them on while they run.
    """
    if args.verb not in ("sample", "m2d", "convert") and not getattr(args, "keep_tags", False):
        yield
        return
    before = gatedata._SWEEP_VALUES, gatedata._TAGS
    gatedata._SWEEP_VALUES = gatedata._TAGS = True
    try:
        yield
    finally:
        gatedata._SWEEP_VALUES, gatedata._TAGS = before


def _let_go(error) -> None:
    """
    The traceback and any chained error keep the circuit and the shot buffers alive. An ExitStack keeps the traceback in its
    own frame, and the end of the process does not collect such a cycle.
    """
    traceback = error.__traceback__
    while traceback is not None:
        with contextlib.suppress(RuntimeError):         # main still runs
            traceback.tb_frame.clear()
        traceback = traceback.tb_next
    error.__traceback__ = error.__cause__ = error.__context__ = None


def main(argv=None) -> int:
    """Runs the command line on argv (sys.argv[1:] by default) and returns the exit code."""
    parser = _Parser(prog="python -m sdim", description="Sampling and detector error models of sdim circuits.")
    sub = parser.add_subparsers(dest="verb", required=True)

    def common(p):
        p.add_argument("--in", dest="in_file", required=True, metavar="FILE",
                       help="the circuit: Stim text (.stim, or any file with --stim) or an sdim .chp file")
        p.add_argument("--stim", action="store_true", help="read the input as Stim text whatever its name")
        p.add_argument("--dimension", type=int, default=None, metavar="Q",
                       help="the qudit dimension of a Stim circuit (default 2). A .chp file sets its own. "
                            "Clifford circuits also support composite dimensions")
        p.add_argument("--out", default=None, metavar="FILE", help="default: stdout")

    dp = sub.add_parser("detect", help="sample detectors (and observables)")
    common(dp)
    dp.add_argument("--shots", type=int, required=True, help="number of shots")
    dp.add_argument("--seed", type=_seed, default=None, help="a non-negative integer (default: a random seed)")
    dp.add_argument("--out_format", choices=("01", "b8", "dets", "r8", "txt", "hits", "ptb64"), default=None,
                    help="01 (default at q = 2), b8, dets, r8 or txt (default at q > 2)")
    dp.add_argument("--obs_out", default=None, metavar="FILE", help="also write the observables here")
    # The short forms of --obs_out, which --obs_out_format would make ambiguous.
    dp.add_argument("--ob", "--obs", "--obs_", "--obs_o", "--obs_ou", dest="obs_out", default=argparse.SUPPRESS,
                    help=argparse.SUPPRESS)
    dp.add_argument("--obs_out_format", choices=("01", "b8", "dets", "r8", "hits", "ptb64"), default=None,
                    help="default: --out_format")
    dp.add_argument("--append_observables", action="store_true", help="write the observables after the detectors")
    ap = sub.add_parser("analyze_errors", help="write the detector error model")
    common(ap)
    ap.add_argument("--clifford-cutoff", dest="clifford_cutoff", type=_cutoff, metavar="T|inf",
                    help="keep the patterns of a Clifford fault that flip at most T detectors (default 2)")
    ap.add_argument("--erasure", action="store_true",
                    help="write each Clifford fault as one erasure line (read by no decoder)")
    ap.add_argument("--no-expectations", dest="no_expectations", action="store_true",
                    help="leave out the columns of the PAULI_EXPECTATION declarations (detectors and observables only)")
    ap.add_argument("--format", choices=("dem", "xdem", "qxdem"), default="dem",
                    help="dem (default): xtim's DEM text; xdem: xtim's extended file (q = 2); "
                         "qxdem: sdim's exact extended model. At composite q, dem and qxdem write the compact model")
    ap.add_argument("--keep_tags", action="store_true",
                    help="keep the tags of the circuit, not merging errors of different tags: Stim's DEM text at "
                         "q = 2, sdim's at q > 2")
    from ._cli_shots import add_verbs

    verbs = add_verbs(sub, common, _seed, "the qudit dimension (defaults to the file's dimension or 2)")
    verbs.update(detect=_detect, analyze_errors=_analyze)
    args = parser.parse_args(argv)
    try:
        with _switches(args):
            verbs[args.verb](args)
    except _Exit as error:
        _let_go(error)
        print(str(error), file=sys.stderr)
        return error.code
    except ShotFileError as error:
        _let_go(error)
        print(str(error), file=sys.stderr)
        return _USAGE
    except OSError as error:
        _let_go(error)
        if isinstance(error, BrokenPipeError):
            return 0
        print(str(error), file=sys.stderr)
        return _USAGE
    except BrokenPipeError:
        return 0
    except MemoryError as error:
        # Before formatting the detail, which can itself run out of memory.
        _let_go(error)
        message = "not enough memory for this circuit and these options"
        try:
            detail = str(error)
            print(f"{message}: {detail}" if detail else message, file=sys.stderr)
        except MemoryError:
            print(message, file=sys.stderr)
        return _USAGE
    return 0


if __name__ == "__main__":
    # The verbs import sdim.__main__ for _Exit and _read. Without this they get a second copy of this module,
    # whose _Exit main() does not catch.
    sys.modules.setdefault("sdim.__main__", sys.modules["__main__"])
    code = main()
    # This process ends here, and main has closed what it wrote. Frozen objects are left out of Python's last
    # collections, which otherwise take longer than a short command's own work.
    gc.freeze()
    sys.exit(code)
