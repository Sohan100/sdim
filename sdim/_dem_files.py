"""
Files of an error model: reading Stim's .dem text, and `CompiledDemSampler.sample_write`, which writes the
sampled detectors, observables and errors to shot files and replays errors from one.

An error record has one column per generator of each mechanism, in the order of `dem.mechanisms`, and holds the
coefficient that the shot applied to it, a residue mod q. So the detectors of a shot are the sum of column j
times generator j, which is what a replay computes. A mechanism of Stim's text has one generator, and its column
is Stim's error bit.

`read_model` reads Stim's text (q = 2) and the text of `sdim.dem`.
"""
from __future__ import annotations

import operator
import os
import re
import tempfile
from typing import NamedTuple

import numpy as np

from ._shots import FORMATS, ShotFileError, ShotReader, ShotWriter, _output, _same_file
from ._tags import _unescaped

_CELLS = 1 << 22                   # values of one block
_MAX_INSTRUCTIONS = 1 << 24        # of a Stim model with its repeat blocks written out
# The spawn key of the stream for the errors that flip nothing.
_QUIET_STREAM = 0x517
# One instruction: name, tag and numbers, then the targets, then maybe a brace. Spaces may stand between a tag
# and the numbers.
_LINE = re.compile(r"([A-Za-z_]+)(\[[^\]]*\])?(?:(?<=\])\s+(?=\())?(\([^)]*\))?([^#{}]*)(\{)?")


class ModelText(NamedTuple):
    """
    What a model's text holds.

    Attributes:
        model (DetectorErrorModel): One mechanism per error line, those that flip nothing included.
        invert (np.ndarray): For each mechanism, whether the model has it apply its generators when the text's
            error did not happen: sdim's lines hold a flip probability up to 1/2 only, so a Stim error(p) with
            p > 1/2 is the flip itself with a line of probability 1 - p on top.
        tags (list): The tag of each mechanism's line, or None.
        detector_tags, observable_tags (dict): {index: tag} of the detector and logical_observable lines.
    """
    model: object
    invert: np.ndarray
    tags: list
    detector_tags: dict
    observable_tags: dict


def read_model(text: str) -> ModelText:
    """
    Reads a model in Stim's .dem text or in the text of sdim.dem, which starts with a DIMENSION line.

    Raises:
        ValueError: Naming the line.
    """
    read = _read_native(text)
    if read is not None:
        return read
    for line in text.split("\n"):
        line = line.strip()
        if line and not line.startswith("#"):
            if line.split()[0] == "DIMENSION":
                return _read_sdim(text)
            break
    return _read_stim(text)


def _read_native(text: str) -> ModelText | None:
    """
    What `_read_stim` returns, read by the extension, with the mechanisms as a ModelStore. None without the
    extension and for a text that its reader leaves to Python, such as every text that is refused.
    """
    from . import _backend

    native = _backend._native()
    if native is None or not hasattr(native, "read_stim_model"):
        return None
    found = native.read_stim_model(text, _MAX_INSTRUCTIONS)
    if found is None:
        return None
    from ._model_store import ModelStore
    from .dem import DetectorErrorModel

    nd, no, probability, first, offset, target, invert, tags, detector_tags, observable_tags = found
    count = len(probability)
    model = DetectorErrorModel(2, nd, no, [], [""] * nd, [""] * no)
    # One generator per mechanism, every coefficient 1 and every source empty.
    model.mechanisms = ModelStore.read(probability, first, offset, target, np.ones(len(target), dtype=np.int64),
                                       np.zeros(count + 1, dtype=np.int64), np.zeros(0, dtype=np.uint8))
    return ModelText(model, invert, [None] * count if tags is None else tags, detector_tags, observable_tags)


def _read_sdim(text: str) -> ModelText:
    from .dem import DetectorErrorModel

    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "model.dem")
        # A TAG "..." prefix (sdim._tags.TaggedModel) is dropped: a sampler has no use for it.
        with open(path, "w", encoding="utf-8", newline="\n") as file:
            file.write("\n".join(re.sub(r'^TAG "(?:[^"\\]|\\.)*" ', "", line) for line in text.split("\n")))
        # Reading and sampling the compact model use no field operations.
        model = DetectorErrorModel.read_from_file(path, check_dimension_prime=False)
    count = len(model.mechanisms)
    return ModelText(model, np.zeros(count, dtype=bool), [None] * count, {}, {})


def _read_stim(text: str) -> ModelText:
    from .dem import DetectorErrorModel, ErrorMechanism

    # The text as a tree: (line, name, tag, args, targets) or (line, "repeat", count, block).
    stack = [[]]
    opened = []
    largest_observable = -1                  # Stim counts those of blocks that are never run too
    for number, raw in enumerate(text.split("\n"), start=1):
        rest = raw.strip()
        # As Stim, what follows a brace on its line is read on.
        while rest and not rest.startswith("#"):
            if rest.startswith("}"):
                if not opened:
                    raise ValueError(f"line {number}: '}}' without a repeat block")
                where, count = opened.pop()
                _close(where, count, stack.pop(), stack[-1])
                rest = rest[1:].strip()
                continue
            line = rest
            match = _LINE.match(line)
            if not match:
                raise ValueError(f"line {number}: cannot read {line!r}")
            name, tag, args, targets, brace = match.groups()
            name = name.lower()
            rest = line[match.end():].strip()
            if rest and not rest.startswith("#") and not brace:
                raise ValueError(f"line {number}: cannot read {line!r}")
            if targets.strip() and not targets[:1].isspace():
                raise ValueError(f"line {number}: targets must be separated by spacing")
            if args is None and name == "error" or args is not None and name == "logical_observable":
                raise ValueError(f"line {number}: {name} takes {'one number' if name == 'error' else 'no numbers'}")
            targets = targets.split()
            for token in targets:
                if token[:1].upper() == "L" and _digits(token[1:]):
                    if int(token[1:]) >= _MAX_INSTRUCTIONS:
                        raise ValueError(f"line {number}: {token} is beyond the {_MAX_INSTRUCTIONS} observables that "
                                         "are read")
                    largest_observable = max(largest_observable, int(token[1:]))
            try:
                tag = _unescaped(tag[1:-1]) if tag else None
            except ValueError as error:
                raise ValueError(f"line {number}: {error}") from None
            try:
                inner = args[1:-1] if args else ""
                args = [float(a) for a in inner.split(",")] if inner.strip() else []
            except ValueError:
                raise ValueError(f"line {number}: cannot read the numbers {args}") from None
            if name == "repeat":
                if not brace or len(targets) != 1 or not _digits(targets[0]):
                    raise ValueError(f"line {number}: expected repeat N {{")
                opened.append((number, int(targets[0])))
                stack.append([])
                continue
            if brace or name not in ("error", "detector", "logical_observable", "shift_detectors"):
                raise ValueError(f"line {number}: cannot read {line!r}")
            _check(number, name, args, targets)
            stack[-1].append((number, name, tag or None, args, targets))
    if opened:
        raise ValueError(f"line {opened[-1][0]}: the repeat block has no '}}'")

    errors, invert, tags, detector_tags, observable_tags = [], [], [], {}, {}
    counts = [0, largest_observable + 1]           # detectors, observables
    shift, budget = 0, _MAX_INSTRUCTIONS

    def target(token, number):
        kind, index = token[:1].upper(), token[1:]
        if kind not in ("D", "L") or not _digits(index):
            raise ValueError(f"line {number}: bad target {token!r}")
        index = int(index) + (shift if kind == "D" else 0)
        which = kind == "L"
        if index >= _MAX_INSTRUCTIONS:
            raise ValueError(f"line {number}: {token} is beyond the {_MAX_INSTRUCTIONS} detectors or observables "
                             "that are read")
        counts[which] = max(counts[which], index + 1)
        return which, index

    def run(block):
        nonlocal shift, budget
        for item in block:
            if item[1] == "repeat":
                _, _, count, inner, _ = item
                for _ in range(count):
                    run(inner)
                continue
            number, name, tag, args, targets = item
            budget -= 1
            if budget < 0:
                raise ValueError(f"line {number}: more than {_MAX_INSTRUCTIONS} instructions with the repeat blocks "
                                 "written out")
            if name == "shift_detectors":
                shift += int(targets[0])
            elif name == "error":
                flipped = set()
                for token in targets:
                    if token != "^":
                        flipped ^= {target(token, number)}
                errors.append((args[0] if args else 0.0, sorted(flipped)))
                tags.append(tag)
            else:
                for token in targets:
                    which, index = target(token, number)
                    if which != (name == "logical_observable"):
                        raise ValueError(f"line {number}: {name} takes no {token}")
                    if tag:
                        (observable_tags if which else detector_tags)[index] = tag

    if sum(item[4] if item[1] == "repeat" else 1 for item in stack[0]) > _MAX_INSTRUCTIONS:
        raise ValueError(f"line {stack[0][-1][0]}: more than {_MAX_INSTRUCTIONS} instructions with the repeat blocks "
                         "written out")
    run(stack[0])
    nd, no = counts
    mechanisms = []
    for p, flipped in errors:
        invert.append(p > 0.5)
        generator = {index + nd * which: 1 for which, index in flipped}
        mechanisms.append(ErrorMechanism(2.0 * min(p, 1.0 - p), [generator]))
    model = DetectorErrorModel(2, nd, no, mechanisms, [""] * nd, [""] * no)
    return ModelText(model, np.array(invert, dtype=bool), tags, detector_tags, observable_tags)


def _check(number: int, name: str, args: list, targets: list):
    """What Stim refuses in one instruction, apart from the targets' own spelling."""
    if name == "error":
        if len(args) > 1 or args and not 0 <= args[0] <= 1:
            raise ValueError(f"line {number}: error takes one probability from 0 to 1")
        if targets and (targets[0] == "^" or targets[-1] == "^"
                        or any(a == b == "^" for a, b in zip(targets, targets[1:]))):
            raise ValueError(f"line {number}: ^ stands between two targets")
    elif len(targets) != 1:
        raise ValueError(f"line {number}: {name} takes one target")
    elif name == "shift_detectors" and not _digits(targets[0]):
        raise ValueError(f"line {number}: shift_detectors takes one number")


def _close(number: int, count: int, block: list, parent: list):
    """
    Adds the repeat block to parent, so that writing it out costs what its instructions cost: blocks that write
    nothing are dropped and blocks written once are put in place.

    Raises:
        ValueError: If it writes out more than _MAX_INSTRUCTIONS instructions.
    """
    size = sum(item[4] if item[1] == "repeat" else 1 for item in block)
    if not count or not size:
        return
    total = count * size
    if total > _MAX_INSTRUCTIONS:
        raise ValueError(f"line {number}: more than {_MAX_INSTRUCTIONS} instructions with the repeat blocks "
                         "written out")
    if count == 1:
        parent.extend(block)
        return
    if len(block) == 1 and block[0][1] == "repeat":
        count, block = count * block[0][2], block[0][3]
    parent.append((number, "repeat", count, block, total))


def _digits(token: str) -> bool:
    return token.isascii() and token.isdigit()


class _Quiet:
    """
    The errors that flip nothing. The sampler never draws them, so their columns are drawn by a sampler of a model
    that gives each of their generators a detector of its own. Its stream is apart from the sampler's, so the
    detectors and observables of a seed do not depend on whether the errors are written.
    """

    def __init__(self, sampler, errors, model, chosen: list):
        from .dem import DetectorErrorModel, ErrorMechanism

        mechanisms, columns = [], []
        for m in chosen:
            mechanism = model.mechanisms[m]
            first = len(columns)
            generators = [{first + j: 1} for j in range(len(mechanism.generators))]
            columns.extend(range(int(errors.first[m]), int(errors.first[m]) + len(generators)))
            mechanisms.append(ErrorMechanism(mechanism.probability, generators, mechanism.source,
                                             table=mechanism.table))
        self.columns = np.array(columns, dtype=np.int64)
        shadow = DetectorErrorModel(errors.q, len(columns), 0, mechanisms, [""] * len(columns), [])
        seed = sampler._given_seed()
        if isinstance(seed, np.random.SeedSequence):
            seed = np.random.SeedSequence(seed.entropy, spawn_key=(*seed.spawn_key, _QUIET_STREAM))
        else:
            seed = np.random.SeedSequence(seed, spawn_key=(_QUIET_STREAM,))
        self.sampler = shadow.compile_sampler(seed=seed, dtype="auto")

    def draw(self, record: np.ndarray):
        record[:, self.columns] = self.sampler.sample(record.shape[0])[0]


def _quiet(sampler, errors):
    """The sampler's _Quiet, made on first use and kept so that its stream goes on, or None."""
    made = getattr(sampler, "_quiet_errors", None)
    if made is None and errors.silent.size:
        model = sampler._model_ref()
        if model is None:
            raise ValueError(f"The sampler holds nothing for mechanism {errors.silent[0]}, which it never draws. "
                             "Keep the model alive while you write its errors.")
        chosen = [m for m in errors.silent.tolist()
                  if m < len(model.mechanisms) and model.mechanisms[m].generators
                  and not any(model.mechanisms[m].generators)]
        made = sampler._quiet_errors = _Quiet(sampler, errors, model, chosen) if chosen else False
    return made or None


class _Errors:
    """
    The generators of a sampler's copy of its model as columns, and what its fired lists say in those columns.

    The copy has no entries for a mechanism that never fires (probability 0). A replay reads those from the
    model, while it is alive.
    """

    def __init__(self, sampler):
        from .dem import _PACKED_STAR, _sampler_replay_arrays

        d = self.q = int(sampler._dimension)
        self.nd, self.no = sampler.num_detectors, sampler.num_observables
        self.tables, self.never, self._model = [], np.zeros(0, dtype=np.int64), sampler._model_ref
        if sampler._arrays is None:                  # a model without mechanisms
            gen_ptr, ent_ptr = np.zeros(1, np.int64), np.zeros(1, np.int64)
            targets = values = table_of = np.zeros(0, np.int64)
        else:
            _, gen_ptr, ent_ptr, targets, values, table_of, tab_info, tab_coef, kept = _sampler_replay_arrays(
                sampler._arrays, sampler._fired_arrays, sampler._loose)
            for _, rows, first, width, _ in np.asarray(tab_info).tolist():
                table = np.asarray(tab_coef[first:first + rows * width])
                star = table == _PACKED_STAR
                self.tables.append(np.where(star, -1, table.astype(np.int64)).reshape(rows, width))
            if kept is not None:
                self.never = np.flatnonzero(~np.asarray(kept))
        self.ranks = np.diff(gen_ptr)
        # The mechanisms of which the sampler holds no entry.
        self.silent = np.flatnonzero((self.ranks > 0) & (ent_ptr[gen_ptr[1:]] == ent_ptr[gen_ptr[:-1]]))
        self.first = np.asarray(gen_ptr[:-1], dtype=np.int64)
        self.table_of = np.asarray(table_of, dtype=np.int64)
        self.count = int(gen_ptr[-1])
        columns = np.repeat(np.arange(self.count), np.diff(ent_ptr))
        self._sort(columns, np.asarray(targets, dtype=np.int64), np.asarray(values, dtype=np.int64) % d)

    def _sort(self, columns, targets, values):
        """The entries of the generators sorted by target, for one sum per target."""
        order = np.argsort(targets, kind="stable")
        self.columns, self.values = columns[order], values[order]
        self.targets, self.starts = np.unique(targets[order], return_index=True)
        self._entries = columns, targets, values

    def add_never(self, record: np.ndarray):
        """Reads from the model the generators of the mechanisms that never fire, where a record sets one."""
        used = [m for m in self.never.tolist()
                if self.ranks[m] and record[:, self.first[m]:self.first[m] + self.ranks[m]].any()]
        if not used:
            return
        model = self._model()
        if model is None:
            raise ValueError(f"The errors set mechanism {used[0]}, which has probability 0, and the sampler holds no "
                             "generators for it. Keep the model alive while you replay them.")
        columns, targets, values = [], [], []
        for m in self.never.tolist():
            generators = model.mechanisms[m].generators if m < len(model.mechanisms) else []
            if len(generators) != self.ranks[m]:
                raise ValueError("The model's mechanisms changed since compile_sampler.")
            for j, generator in enumerate(generators):
                for t, v in generator.items():
                    columns.append(self.first[m] + j)
                    targets.append(int(t))
                    values.append(int(v) % self.q)
        self.never = self.never[:0]
        old = self._entries
        self._sort(*(np.concatenate((a, np.array(b, dtype=np.int64))) for a, b in zip(old, (columns, targets, values))))

    def of_fired(self, fired, shots: int, dtype) -> np.ndarray:
        """(shots, columns) of the coefficients that the fired mechanisms applied."""
        out = np.zeros((shots, self.count), dtype=dtype)
        offsets, mechanism, coefficient_offsets, coefficients = (np.asarray(a) for a in fired)
        if not mechanism.size:
            return out
        shot = np.repeat(np.arange(shots), np.diff(offsets))
        start, listed = coefficient_offsets[:-1], np.diff(coefficient_offsets)
        table = self.table_of[mechanism]
        plain = table < 0
        length = listed[plain]
        within = np.arange(int(length.sum())) - np.repeat(np.cumsum(length) - length, length)
        out[np.repeat(shot[plain], length), np.repeat(self.first[mechanism[plain]], length) + within] = \
            coefficients[np.repeat(start[plain], length) + within]
        for index, rows in enumerate(self.tables):
            chosen = np.flatnonzero(table == index)
            if not chosen.size:
                continue
            value = rows[coefficients[start[chosen]]]
            if (value < 0).any():          # `*`: the sampler lists what the coordinate drew
                drawn = coefficients[start[chosen][:, None] + 1 + np.arange(rows.shape[1])]
                value = np.where(value < 0, drawn, value)
            out[shot[chosen][:, None], self.first[mechanism[chosen]][:, None] + np.arange(rows.shape[1])] = value
        return out

    def outputs(self, errors: np.ndarray, dtype) -> np.ndarray:
        """(shots, detectors + observables) of the errors: the sum of each column times its generator, mod q."""
        out = np.zeros((errors.shape[0], self.nd + self.no), dtype=dtype)
        if not self.columns.size:
            return out
        piece = max(1, _CELLS // self.columns.size)
        for start in range(0, errors.shape[0], piece):
            terms = errors[start:start + piece, self.columns].astype(np.int64) * self.values % self.q
            out[start:start + piece, self.targets] = np.add.reduceat(terms, self.starts, axis=1) % self.q
        return out


def sample_write(sampler, shots: int, *, det_out_file=None, det_out_format: str = "01", obs_out_file=None,
                 obs_out_format: str = "01", err_out_file=None, err_out_format: str = "01", replay_err_in_file=None,
                 replay_err_in_format: str = "01", append_observables: bool = False, invert=None) -> None:
    """
    `CompiledDemSampler.sample_write`, plus what the command line needs: append_observables writes the
    observables after the detectors, and invert is `ModelText.invert`.
    """
    shots = operator.index(shots)
    if shots < 0:
        raise ValueError(f"cannot draw {shots} shots")
    outputs = [(path, name) for path, name in ((det_out_file, det_out_format), (obs_out_file, obs_out_format),
                                                (err_out_file, err_out_format)) if path is not None]
    for name in [name for _, name in outputs] + ([replay_err_in_format] if replay_err_in_file is not None else []):
        if name not in FORMATS:
            raise ValueError(f"format must be one of {', '.join(FORMATS)}, not {name!r}.")
    if shots % 64 and any(name == "ptb64" for _, name in outputs):
        raise ValueError(f"ptb64 holds groups of 64 shots, and {shots} shots are not a multiple of 64.")
    paths = [path for path, _ in outputs]
    if any(_same_file(a, b) for i, a in enumerate(paths) for b in paths[i + 1:]):
        raise ValueError("Each output needs a file of its own.")
    if any(_same_file(replay_err_in_file, path) for path in paths):
        raise ValueError("sample_write cannot write over the errors it replays.")
    q, nd, no = sampler._dimension, sampler.num_detectors, sampler.num_observables
    needs_errors = err_out_file is not None or replay_err_in_file is not None
    flip = invert is not None and bool(np.any(invert))
    if needs_errors or flip:
        sampler._refuse_fast("error records")
    errors = _Errors(sampler) if needs_errors or flip else None
    quiet = _quiet(sampler, errors) if err_out_file is not None and replay_err_in_file is None else None
    flipped = shift = None
    if flip and replay_err_in_file is None:
        flipped = np.repeat(np.asarray(invert), errors.ranks)
        errors.add_never(flipped[None])          # probability 1 in Stim text is a line that never fires, inverted
        shift = errors.outputs(flipped[None].astype(np.int64), np.int64)[0]
    dtype = np.dtype(np.uint8 if q <= 256 else np.uint16 if q <= 65536 else np.uint32)
    width = nd + no + (errors.count if errors is not None else 0)
    # Whole blocks of the sampler's stream and of ptb64.
    block = max(256, _CELLS // max(1, width) // 256 * 256)

    replay = None if replay_err_in_file is None else ShotReader(
        replay_err_in_file, replay_err_in_format, num_measurements=errors.count, dimension=q)
    try:
        with _Outputs() as writers:
            det = writers.add(det_out_file, det_out_format, q, num_detectors=nd,
                              num_observables=no if append_observables else 0)
            obs = writers.add(obs_out_file, obs_out_format, q, num_observables=no)
            err = writers.add(err_out_file, err_out_format, q,
                              num_measurements=errors.count if errors is not None else 0)
            for done in range(0, shots, block):
                n = min(block, shots - done)
                record = None
                if replay is not None:
                    record = replay.read(n)
                    if record.shape[0] != n:
                        raise ShotFileError(f"{replay.path}: the errors end after {done + record.shape[0]} shots, and "
                                            f"{shots} were asked for.")
                    errors.add_never(record)
                    out = errors.outputs(record, dtype)
                    detectors, observables = out[:, :nd], out[:, nd:]
                else:
                    if err is not None:
                        detectors, observables, fired = sampler.sample(n, return_fired=True)
                        record = errors.of_fired(fired, n, dtype)
                        if quiet is not None:
                            quiet.draw(record)
                        if flipped is not None:
                            record ^= flipped.astype(dtype)
                    else:
                        detectors, observables = sampler.sample(n)
                    if shift is not None:
                        detectors = (detectors + shift[:nd]) % q
                        observables = (observables + shift[nd:]) % q
                if obs is not None:
                    obs.write(observables)
                if det is not None:
                    det.write(np.concatenate((detectors, observables), axis=1) if append_observables else detectors)
                if err is None:
                    continue
                err.write(record)
    finally:
        if replay is not None:
            replay.close()


class _Outputs:
    """Several shot files that take their places only when all of them were written whole."""

    def __enter__(self):
        self._targets, self._writers = [], []
        return self

    def add(self, path, format: str, q: int, **counts):
        if path is None:
            return None
        target = _output(path)
        self._targets.append(target)
        writer = ShotWriter(target.__enter__(), format, dimension=q, **counts)
        self._writers.append(writer)
        return writer

    def __exit__(self, kind, value, traceback):
        failed = (kind, value, traceback)
        try:
            for writer in self._writers:
                writer.__exit__(*failed)
        except BaseException as error:
            failed = (type(error), error, error.__traceback__)
            raise
        finally:
            for target in reversed(self._targets):
                if failed[0] is None:
                    target.__exit__(None, None, None)
                else:
                    try:
                        target.__exit__(*failed)
                    except failed[0]:
                        pass
