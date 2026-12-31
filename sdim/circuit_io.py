from . import _backend, _streams, gatedata
from . import circuit as circuit_module
from .circuit import Circuit, _OperationStore, _block_instructions, _instructions_of, _open_store
from ._gc import collect_what_is_due as _collect_what_is_due, while_paused as _while_paused
from ._locks import under_lock as _under_lock
from .pauli_channel import canonical_pauli_probs as _canonical_pauli_probs
from .pauli_channel import _LazyPattern
from .pauli_channel import format_pauli_key as _format_pauli_key
from .gatedata import GateData, IDENTITY_ERRORS, OBSERVABLE_PART, _check_t_dimension, PAULI_PRODUCT_GATES, FEEDBACK_GATE_OF_PAULI
import numpy as np
from . import _tls  # noqa: F401  (right after NumPy loads; see sdim/_tls.py)
from ._observable_sums import one_added_up
import ast
import copy
from functools import partial
import io
import os
import re
import shlex
from itertools import chain
from operator import attrgetter, is_


# How write_circuit writes a gate parameter, and how read_circuit reads it back:
#   - text:                          key="text", with backslashes and double quotes escaped;
#   - None, booleans and numbers:    key=value, unquoted, the repr of the plain Python value (also for
#                                    NumPy scalars and subclasses of int and float);
#   - an N2 prob_dist (any sequence): key="[p0, p1, ...]", read back as a float64 array;
#   - an N1 or N2 pauli_probs:       key="X:0.001 X2Z:0.0005" on N1 and key="I,Z3:0.0001 Z,Z:0.002" on
#                                    N2, one entry per Pauli, read back as a dict that add_gate checks
#                                    and stores (see below);
#   - anything else:                 key="str(value)", read back as text.
# Older versions wrote every value as key="str(value)".  For those files (and quoted values in
# general), prob, a and scalar are read as numbers and prob_dist as an array; the rest stays text.
#
# A pauli_probs value holds one entry word:probability per Pauli, separated by single spaces, in the
# order of the stored dict, which is sorted by exponents.  word is the shortest string key of
# sdim.pauli_channel (format_pauli_key: X2Z for (2, 1), I,Z3 for (0, 0, 0, 3)) and probability is
# the repr of the float.  A channel without entries is written pauli_probs="".  read_circuit turns
# the entries into a dict from word to float and checks it with canonical_pauli_probs, as add_gate
# does, so the reader accepts every key that add_gate accepts, and writing what it read gives the
# same text again.  Each distinct text is parsed once, and all its gates of one kind (N1 or N2)
# share one stored dict, so the cost is the number of gates plus the entries of distinct texts.
_NUMBER_PARAMS = {"prob", "a", "scalar"}
_FLOAT_LIST_PARAMS = {"prob_dist"}
_PAULI_PROBS_PARAMS = {"pauli_probs"}
# One probability of a pauli_probs entry: a plain decimal or exponent float literal, as repr writes
# it (float() would also take underscores, "inf" and "nan").
_PROBABILITY = _LazyPattern(globals(), "_PROBABILITY", r"[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", re.ASCII)
_LITERALS = {"None": None, "True": True, "False": False}

# The expr of a DETECTOR or LOGICAL_OBSERVABLE is a Python expression that sdim evaluates (see
# sdim.program._compile_detector).  add_gate takes it from the caller's own program, but a file may
# come from anywhere, so read_circuit takes only expressions that can do nothing but arithmetic on
# the records: numbers, rec[k], lists that are indexed, arithmetic, comparisons and conditions.  No
# other name, call or attribute gets in, so reading and running a file never runs code from it.
# Sums of rec[k], integer * rec[k] and integers, the common case, are not parsed here.
_NUMBER = r"(?:0|[1-9][0-9]*)"
_TERM = rf"(?:(?:{_NUMBER}\s*\*\s*)?rec\[\s*[+-]?{_NUMBER}\s*\]|{_NUMBER})"
_SAFE_EXPRESSION = re.compile(rf"\s*[+-]?\s*{_TERM}(?:\s*[+-]\s*{_TERM})*\s*", re.ASCII)
_EXPRESSION_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp, ast.Constant,
                     ast.Subscript, ast.Name, ast.List, ast.Load, ast.operator, ast.unaryop, ast.boolop, ast.cmpop)
_MAX_EXPONENT = 64
# Characters that write_circuit encodes at once.
_PIECE = 1 << 20


def _check_expression(text: str) -> None:
    """
    Raises ValueError unless the expression of a circuit file is arithmetic on the records (see above).

    An exponent or a shift must be a number up to 64, since 9**9**9**9 would never finish.
    """
    if _SAFE_EXPRESSION.fullmatch(text):
        return
    try:
        # As the expression is evaluated: inside parentheses.
        tree = ast.parse("(" + text + ")", mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError) as error:
        raise ValueError(f"the expression {text!r} is not valid: {error}") from None
    indexed = {id(node.value) for node in ast.walk(tree) if isinstance(node, ast.Subscript)}
    records = set(indexed)
    indexed.update(id(e) for node in ast.walk(tree) if isinstance(node, ast.List) for e in node.elts)
    for node in ast.walk(tree):
        refused = not isinstance(node, _EXPRESSION_NODES)
        if isinstance(node, ast.Name):
            refused = node.id != "rec" or id(node) not in records
        elif isinstance(node, ast.Constant):
            refused = type(node.value) not in (int, float, bool)
        elif isinstance(node, ast.List):
            refused = id(node) not in indexed
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Pow, ast.LShift)):
            power = node.right
            nested = any(isinstance(n, ast.BinOp) and isinstance(n.op, (ast.Pow, ast.LShift))
                         for n in ast.walk(node.left))
            if nested or not (isinstance(power, ast.Constant) and type(power.value) is int
                              and power.value <= _MAX_EXPONENT):
                raise ValueError(f"the expression {text!r} has an exponent or a shift that is not a number up to "
                                 f"{_MAX_EXPONENT}, or one inside another")
        if refused:
            what = getattr(node, "id", None) or type(node).__name__
            raise ValueError(f"the expression {text!r} of a circuit file may hold numbers, rec[k], arithmetic and "
                             f"comparisons only, not {what}. Add the gate in Python (Circuit.add_gate) to use any "
                             "other expression")


# One whitespace-separated token of a gate line as write_circuit writes it: a word (gate name or
# qudit index), key="text" (only \\ and \" escaped, as shlex reads them) or key=text.  The quoted text
# is matched as runs of plain characters between escapes, which takes one step per run instead of
# one per character, so long values such as a pauli_probs table or a prob_dist read fast.
_TOKEN = re.compile(r'([^\s"\'\\=]+)(?:=(?:"([^"\\]*(?:\\.[^"\\]*)*)"|([^\s"\'\\]*)))?(?=\s|$)')


def _format_param(key, value, pauli_texts: dict = None) -> str:
    """
    Formats one gate parameter for a .chp line (see the table above).

    Floats are written with repr, which reads back as the same float.  A prob_dist is written as
    a bracketed, comma-separated list on one line, like str() of a list of floats.  Subclasses of
    int and float (an IntEnum, ...) are written as the plain int or float, since their own repr
    need not read back as a number.  A pauli_probs dict is written as its word:probability
    entries, with each exponent tuple as its shortest word.  pauli_texts, when given, keeps the
    text of each pauli_probs dict by id, so a table that many gates share is formatted once.
    """
    if isinstance(value, np.generic):
        value = value.item()
    if key in _FLOAT_LIST_PARAMS and value is not None and not isinstance(value, str):
        text = "[" + ", ".join(repr(float(v)) for v in np.asarray(value, dtype=float).reshape(-1)) + "]"
    elif value is None or isinstance(value, bool):  # bool cannot be subclassed
        return f"{key}={value!r}"
    elif isinstance(value, int):
        return f"{key}={int(value)!r}"
    elif isinstance(value, float):
        return f"{key}={float(value)!r}"
    elif key in _PAULI_PROBS_PARAMS and isinstance(value, dict):
        # Tested after the numbers, so other parameters do not pay for it.  The cache holds the dict
        # too, so its id is not reused while the cache lives.
        known = pauli_texts.get(id(value)) if pauli_texts is not None else None
        if known is not None and known[0] is value:
            text = known[1]
        else:
            text = " ".join(f"{_format_pauli_key(pauli) if isinstance(pauli, tuple) else pauli}:{float(probability)!r}"
                            for pauli, probability in value.items())
            if pauli_texts is not None:
                pauli_texts[id(value)] = (value, text)
    else:
        text = str(value)
    if "\n" in text or "\r" in text:
        raise ValueError(f"Cannot write gate parameter {key}={text!r}: a .chp line cannot hold a line break.")
    return key + '="' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _before_comment(line: str) -> str:
    """The line up to the first '#' that starts a word, with quotes and backslashes read as shlex.split does."""
    quote, position, word_start = "", 0, True
    while position < len(line):
        character = line[position]
        if quote:
            if character == quote:
                quote = ""
            elif character == "\\" and quote == '"':
                position += 1
        elif character == "#" and word_start:
            return line[:position]
        elif character == "\\":
            position += 1
        elif character in "'\"":
            quote = character
        word_start = not quote and character in " \t\r\n"
        position += 1
    return line


def _split_gate_line(line: str, comments: bool = False) -> list:
    """
    Splits a gate line into its tokens, like shlex.split, and tells which values were quoted.

    Returns a list of (word, value, quoted): value is None for a token without '=', otherwise
    word is the key.  A line that write_circuit would not write (single quotes, a backslash or
    a quote outside a value, ...) is split by shlex.split, with every value taken as quoted text,
    which is how older versions read every line.  With comments, a word that starts with '#' ends
    the line.
    """
    tokens = []
    position = 0
    while True:
        while position < len(line) and line[position].isspace():
            position += 1
        if position == len(line) or comments and line[position] == "#":
            return tokens
        match = _TOKEN.match(line, position)
        if match is None:
            break
        word, quoted_text, bare_text = match.groups()
        if quoted_text is not None:
            tokens.append((word, re.sub(r'\\(["\\])', r"\1", quoted_text), True))
        else:
            tokens.append((word, bare_text, False))
        position = match.end()
    tokens = []
    for part in shlex.split(_before_comment(line) if comments else line):
        if "=" in part:
            key, value = part.split("=", 1)
            tokens.append((key, value, True))
        else:
            tokens.append((part, None, True))
    return tokens


def _tokens(line: str, filename) -> list:
    """The tokens of a line without its comment, and an error that names the line."""
    try:
        return _split_gate_line(line, comments=True)
    except ValueError as error:
        raise ValueError(f"{filename}: gate line {line.strip()!r}: {error}") from error


def _parse_number(text: str):
    """text as an int, or else as a float; None if it is neither."""
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return None


def _parse_float_list(text: str):
    """Reads a prob_dist written by _format_param, or by older versions (str() of a list or a short array)."""
    body = text.strip()
    if body.startswith("[") and body.endswith("]"):
        body = body[1:-1]
    items = [item for item in re.split(r"[\s,]+", body) if item]
    return np.array([float(item) for item in items], dtype=np.float64)


def _parse_pauli_probs(text: str) -> dict:
    """
    Reads a pauli_probs value written by _format_param: entries word:probability separated by
    whitespace, into a dict from word to float.  add_gate then checks the words and the sum.

    Raises:
        ValueError: If an entry is not word:probability, a probability is not a decimal number, or
            a word appears twice.
    """
    probabilities = {}
    for entry in text.split():
        word, colon, number = entry.partition(":")
        if not colon or not word or _PROBABILITY.fullmatch(number) is None:
            raise ValueError(f"pauli_probs entry {entry!r} is not word:probability, such as X2Z:0.001.")
        if word in probabilities:
            raise ValueError(f"pauli_probs lists {word} twice.")
        probabilities[word] = float(number)
    return probabilities


def _parse_param(key: str, text: str, quoted: bool, cache: dict):
    """
    Converts the text of a gate parameter back to its value (see the table above).

    An unquoted value is None, True, False, an int or a float when it reads as one, and text
    otherwise.  A quoted value is text, except that prob, a and scalar become numbers and
    prob_dist a float array (None for "None").  Text that does not convert is returned as it
    is, so the gate reports it the same way it did before.  Equal prob_dist texts share one array.
    pauli_probs, quoted or not, becomes a dict from word to float (None for "None"), and equal
    pauli_probs texts share one dict, which is parsed once.

    Raises:
        ValueError: If a pauli_probs value is not a list of word:probability entries.
    """
    if key in _PAULI_PROBS_PARAMS:
        if text == "None":
            return None
        # Keyed apart from the prob_dist texts, which are plain strings.
        cache_key = (key, text)
        if cache_key not in cache:
            cache[cache_key] = _parse_pauli_probs(text)
        return cache[cache_key]
    if key in _FLOAT_LIST_PARAMS:
        if text == "None":
            return None
        if text not in cache:
            try:
                cache[text] = _parse_float_list(text)
            except ValueError:
                return text
        return cache[text]
    if not quoted:
        if text in _LITERALS:
            return _LITERALS[text]
        number = _parse_number(text)
        return text if number is None else number
    if key in _NUMBER_PARAMS:
        number = _parse_number(text)
        return text if number is None else number
    return text


def _share_pauli_probs(circuit: Circuit, gate_name: str, params: dict, stored_tables: dict) -> None:
    """
    Replaces the pauli_probs read for an N1 or N2 gate by its stored form, made once for each
    parsed dict and gate kind and kept in stored_tables, so the gates share it.  The parsed dicts
    stay alive in read_circuit's cache, so their ids are not reused while it runs.
    """
    table = params["pauli_probs"]
    gate = circuit.gate_data.gateMap.get(circuit.gate_data.aliasMap.get(gate_name, gate_name))
    if type(table) is not dict or gate is None or gate.name not in ("N1", "N2"):
        return
    stored = stored_tables.get((id(table), gate.name))
    if stored is None:
        stored = _canonical_pauli_probs(table, circuit.dimension, gate.arg_count, f"{gate.name} pauli_probs")
        stored_tables[(id(table), gate.name)] = stored
    params["pauli_probs"] = stored


# The names of the gates that take a Pauli product (with their aliases), and a measurement record word.
_PAULI_PRODUCT_NAMES = frozenset(PAULI_PRODUCT_GATES) | {"TPP_DAG", "SPP_DAG"}
_NAMES_WITH_PAULI = frozenset((*_PAULI_PRODUCT_NAMES, "PAULI_EXPECTATION"))
_RECORD_WORD = _LazyPattern(globals(), "_RECORD_WORD", r"rec\[[+-]?[0-9]+\]")
# A qudit index. No index has more than 18 digits, and int() refuses text of thousands of digits.
_INDEX = re.compile(r"-?[0-9]{1,18}")


class _PauliText(str):
    """The text of a Pauli product read from a gate line (a str, told apart from a qudit index)."""


def _pauli_qudits(text: str) -> list:
    """The qudits that a Pauli product names, read leniently: add_gate checks the product itself."""
    return [int(qudit) for qudit in re.findall(r"[XYZxyz]\s*([0-9]{1,18})", text)]


def _line_params(tokens: list, filename, line: str, cache: dict):
    """The key=value parameters of a gate line as a dict, or None when there are none."""
    params_dict = None
    for key, value, quoted in tokens[1:]:
        if value is None:
            continue
        if not key:
            raise ValueError(f"{filename}: gate line {line.strip()!r}: Extra parameter doesn't have the correct "
                             "format: write key=value.")
        if params_dict is None:
            params_dict = dict()
        if key in params_dict:
            # A second value would silently replace the first (SPP pauli=X0 pauli=Z1 read as SPP Z1).
            raise ValueError(f"{filename}: gate line {line.strip()!r}: the parameter {key} is given twice")
        try:
            params_dict[key] = _parse_param(key, value, quoted, cache)
            if key == "expr" and isinstance(params_dict[key], str):
                _check_expression(params_dict[key])
        except ValueError as error:
            raise ValueError(f"{filename}: gate line {line.strip()!r}: {error}") from error
    return params_dict


def _dimension_line(tokens: list, filename, line: str) -> tuple:
    """The dimension and the declared number of qudits (0 if none) of the line `d <dimension> qudits=<n>`."""
    words = [word for word, value, _ in tokens[1:] if value is None]
    params = {key.lower(): value for key, value, _ in tokens[1:] if value is not None}
    if len(words) == 1 and set(params) <= {"qudits"} and len(words) + len(params) == len(tokens) - 1:
        try:
            dimension, num_qudits = int(words[0]), int(params.get("qudits", 0))
        except ValueError:
            dimension = 0
        if dimension > 1 and num_qudits >= 0:
            return dimension, num_qudits
    raise ValueError(f"{filename}: dimension line {line.strip()!r}: expected d <dimension>, or "
                     "d <dimension> qudits=<number of qudits>")


def read_circuit(filename):
    """
    Reads a circuit from a file and creates a Circuit object.

    The file holds an optional comment, a line with only '#', an optional dimension line
    "d <dimension>" (with "qudits=<n>" in files written by write_circuit), then one gate per line:
    the gate name, its qudit indices (negative ones count back from the end), and its parameters
    as key="text" or key=value (see write_circuit for which values come back with which type).  A word
    that starts with '#' starts a comment, up to the end of the line.  Any other word is refused.
    Files written by older versions hold only key="text": prob, a / scalar and prob_dist are read
    from them as numbers, and the other parameters as text.  A pauli_probs value lists one
    word:probability entry per Pauli, such as pauli_probs="X:0.001 X2Z:0.0005" on N1 or
    pauli_probs="I,Z3:0.0001 Z,Z:0.002" on N2, and add_gate reads the words as Pauli keys (see
    sdim.pauli_channel.parse_pauli_key).  The file is read as UTF-8.

    The expr of a DETECTOR or LOGICAL_OBSERVABLE in a file may hold numbers, rec[k], arithmetic,
    comparisons and conditions only, so a file can't run code.  Circuit.add_gate takes any Python
    expression.

    Args:
        filename (str): Path to the file, absolute or relative to the current working directory.
            A relative path that does not exist there is looked up relative to the folder above
            the sdim package (the repository root in a source checkout), as older versions did.

    Returns:
        Circuit: A Circuit object representing the circuit described in the file.

    Raises:
        FileNotFoundError: If the file exists in neither place.
        ValueError: If the file has no line with only '#', the dimension line is not valid, a gate
            has more than two qudit indices, a word of a gate line is neither a qudit index nor a
            parameter, a pauli_probs value is not a list of word:probability entries, an expr is
            not arithmetic on the records, or a gate line is not a valid gate (Circuit.add_gate
            rejects it).
    """
    circuit = _while_paused(_read_circuit, filename)    # many small objects and no reference cycles
    _collect_what_is_due()
    return circuit


_ADD_GATE = Circuit.add_gate


def _read_circuit(filename) -> Circuit:
    """read_circuit, with the collector paused."""
    path = filename
    if not os.path.exists(path):
        # Older versions resolved every name against the folder above the package.
        script_dir = os.path.dirname(os.path.realpath(__file__))
        fallback = os.path.join(script_dir, '..', filename)
        if os.path.exists(fallback):
            path = fallback

    native = _backend._native()
    if native is not None and hasattr(native, "ChpScan"):
        with open(path, "rb") as file:
            data = file.read()
        if not data.isascii() or b"\r" in data:
            # What reading the file as text gives: every kind of line break as \n.
            data = io.TextIOWrapper(io.BytesIO(data), encoding="utf-8").read().encode("utf-8")
        return _read_native(native, data, filename)
    with open(path, 'r', encoding='utf-8') as file:
        lines = file.readlines()

    # Find the line with only '#'
    start_index = next((i for i, line in enumerate(lines) if line.strip() == '#'), None)
    if start_index is None:
        raise _no_hash_line(filename)

    # Extract the lines after '#' that are neither blank nor a comment
    gate_lines = [line for line in lines[start_index + 1:] if _is_gate_line(line)]

    # Default dimension and qudit count (the qudit count is otherwise the largest index + 1)
    dimension = 2
    declared_qudits = 0

    # Check the line immediately after '#'
    if gate_lines and _is_dimension_line(gate_lines[0]):
        dimension, declared_qudits = _dimension_line(_tokens(gate_lines[0], filename), filename, gate_lines[0])
        gate_lines = gate_lines[1:]

    prob_dist_cache = {}
    gates = [_read_gate_line(line, filename, prob_dist_cache) for line in gate_lines]
    circuit = Circuit(_num_qudits(gates, declared_qudits), dimension)
    adder = _GateAdder(circuit, filename)
    records = 0
    for gate in gates:
        records += adder.add(gate, records)
    return circuit


# A shorter text goes into the arrays of the store at once, unless the frames that run on an object are switched on. The default
# sampler reads the arrays for its first shot, and up to here two readings and one more module take longer than they save.
_SMALL_TEXT = 12_000

# read_circuit keeps text that repeats as a loop in files of at least so many bytes, if it saves so many bytes.
_LOOPS_FROM = (1 << 20, 1 << 16)

# Gates that no loop is made around: their place in the circuit counts, or each of them has a name of its own.
_ONCE = frozenset({"LOGICAL_OBSERVABLE", OBSERVABLE_PART, "OUTPUT_QUBITS", "DECISION", "PAULI_EXPECTATION"})


def _read_native(native, data: bytes, filename) -> Circuit:
    """
    read_circuit's work on the text of a file as UTF-8, with sdim._native holding the plain lines as runs of equal
    lines and appending them without a Python object for each gate, and long text that repeats as a loop.  The other
    lines go through the code of the loop over the lines.
    """
    dimension = 2
    declared_qudits = 0
    skip = None                 # the lines of the header
    number = end = 0
    hashed = False
    while end < len(data):
        start, end = end, data.find(b"\n", end) + 1 or len(data)
        line = data[start:end].decode("utf-8")
        number += 1
        if not hashed:
            hashed = line.strip() == '#'
            if hashed:
                skip = number
        elif _is_gate_line(line):
            if _is_dimension_line(line):
                dimension, declared_qudits = _dimension_line(_tokens(line, filename), filename, line)
                skip = number
            break
    if skip is None:
        raise _no_hash_line(filename)

    prob_dist_cache = {}

    def params_of(tokens, line):
        return _line_params(tokens, filename, line, prob_dist_cache)

    def other(line):
        return _read_gate_line(line, filename, prob_dist_cache) if _is_gate_line(line) else None

    def in_full(gate_data=None) -> Circuit:
        gate_data = Circuit(1, dimension).gate_data if gate_data is None else gate_data
        measurements = {gate_data.get_gate_id("M"), gate_data.get_gate_id("M_X")}

        def kind_of(gate_name):
            gate_id = gate_data.get_gate_id(gate_name)
            if gate_id is None:
                return 0        # add_gate refuses it
            return 1 if gate_id in measurements else 2 if gate_data.get_gate_name(gate_id) in _ONCE else 0

        scan = native.ChpScan(data, skip, declared_qudits > 0, params_of, other, kind_of, _LOOPS_FROM)
        circuit = Circuit(max(scan.qudits, _num_qudits(scan.others, declared_qudits)), dimension, None, gate_data)
        if circuit_module._append_known is circuit_module._first_append_known:
            # The first append sets up the store's C++ side.
            circuit_module._first_append_known(Circuit(1), "H", 0, None, {})
        adder = _GateAdder(circuit, filename)
        scan.append(circuit, circuit.__dict__["operations"], adder.add)
        return circuit

    def store_in_full(gate_data) -> _OperationStore:
        """The store of the circuit whose gate table is `gate_data`, which its instructions have too."""
        fresh = GateData(dimension)
        if gate_data == fresh:
            return in_full(gate_data).__dict__["operations"]
        # Somebody has changed the table since. The text is read as it was read then.
        store = in_full(fresh).__dict__["operations"]
        return store._with_table(fresh, gate_data)

    if ((len(data) >= _SMALL_TEXT or _streams.EVENTS) and Circuit.add_gate is _ADD_GATE
            and circuit_module._make_instructions is circuit_module._new_instructions):
        from ._circuit_core import core_of_chp

        found = core_of_chp(data.decode(), skip, declared_qudits, dimension, lambda line: _read_gate_line(line, filename, prob_dist_cache))
        if found is not None:
            # The engines run the object. The arrays for all other code are read when it asks for them.
            circuit = Circuit(found[0].num_qudits, dimension)
            circuit.__dict__["operations"] = _OperationStore.of_text(partial(_while_paused, store_in_full, circuit.gate_data), (*found, {}))
            return circuit
    return in_full()


def _no_hash_line(filename) -> ValueError:
    return ValueError(f"{filename} has no line with only '#' before the gates.")


def _is_gate_line(line: str) -> bool:
    return line.strip()[:1] not in ("", "#")


def _is_dimension_line(line: str) -> bool:
    return line.split()[0].upper() == 'D'


def _read_gate_line(line: str, filename, prob_dist_cache: dict) -> tuple:
    """
    (gate name, qudits, parameters or None, the stripped line) of a gate line: qudit indices are the integer
    arguments (negative ones count from the end), parameters are key=value.  A Pauli product (TPP, SPP) and a
    measurement record rec[k] (CNOT rec[-1] 3) are words too.
    """
    if line.split(None, 1)[0].upper() == "OUTPUT_QUBITS":
        # The name may hold any character but a space, so the line is not split like a gate line.
        text, tagged = line, {}
        # With tags on, tag="..." may follow the name and the qudits.  A word that starts with # begins a comment.
        found = re.match(r'(\s*\S+\s+\S+(?:\s+[^\s#]\S*)*?)\s+(tag=".*)', line.rstrip("\n")) if gatedata._TAGS else None
        if found:
            text = found[1]
            tagged = _line_params(_tokens("OUTPUT_QUBITS " + found[2], filename), filename, line, prob_dist_cache)
            if set(tagged) != {"tag"}:
                raise ValueError(f"{filename}: gate line {line.strip()!r}: only tag= may follow the qudits")
        words = text.split()[1:]
        end = next((i for i, word in enumerate(words) if i and word[0] == "#"), len(words))
        if not words or not all(_INDEX.fullmatch(word) for word in words[1:end]):
            raise ValueError(f"{filename}: gate line {line.strip()!r}: expected OUTPUT_QUBITS <name> <qudit> ...")
        return ("OUTPUT_QUBITS", [], {"name": words[0], "qudits": [int(w) for w in words[1:end]], **tagged},
                line.strip())
    tokens = _tokens(line, filename)
    gate_name = tokens[0][0].upper()
    tagged = {}
    if gatedata._TAGS and (gate_name in IDENTITY_ERRORS or gate_name in ("DECISION", "PAULI_EXPECTATION")):
        # These take their words as parameters, so tag= is set apart first.
        apart = [token for token in tokens[1:] if token[0] == "tag" and token[1] is not None]
        if apart:
            tagged = _line_params([tokens[0], *apart], filename, line, prob_dist_cache)
            tokens = [token for token in tokens if token not in apart]
    if gate_name in IDENTITY_ERRORS and gatedata._IDENTITY_ERRORS:
        # I_ERROR 0 1 args="0.1 0.2": any number of qudits, which are parameters.
        words = [word for word, value, _ in tokens[1:] if value is None]
        named = {word: value for word, value, _ in tokens[1:] if value is not None}
        if not all(_INDEX.fullmatch(word) for word in words) or set(named) - {"args"}:
            raise ValueError(f"{filename}: gate line {line.strip()!r}: expected {gate_name} <qudit> ... args=\"p ...\"")
        return (gate_name, [], {"qudits": [int(word) for word in words],
                                "args": [float(p) for p in named.get("args", "").split()], **tagged}, line.strip())
    if gate_name == "DECISION":
        # DECISION <index> rec[k]: an annotation whose words are parameters.
        words = [word for word, value, _ in tokens[1:] if value is None]
        if len(words) == 2 and len(tokens) == 3 and _INDEX.fullmatch(words[0]):
            params = {"index": int(words[0]), "rec": words[1], **tagged}
        else:
            raise ValueError(f"{filename}: gate line {line.strip()!r}: expected DECISION <index> rec[k]")
        return (gate_name, [], params, line.strip())
    if gate_name == "PAULI_EXPECTATION":
        # PAULI_EXPECTATION <index> <Pauli product> expr="rec[k] ...", the expression left out when there is none.
        words = [word for word, value, _ in tokens[1:] if value is None]
        values = _line_params(tokens, filename, line, prob_dist_cache) or {}
        if len(words) != 2 or not _INDEX.fullmatch(words[0]) or set(values) - {"expr"}:
            raise ValueError(f"{filename}: gate line {line.strip()!r}: expected PAULI_EXPECTATION <index> "
                             '<Pauli product> expr="rec[k]"')
        return (gate_name, [], {"index": int(words[0]), "pauli": words[1], **values, **tagged}, line.strip())
    if gate_name in _PAULI_PRODUCT_NAMES:
        # The words before the parameters: one or more Pauli products, with spaces allowed around '*'.
        words = " ".join(word for word, value, _ in tokens[1:] if value is None)
        return (gate_name, [_PauliText(text) for text in re.sub(r"\s*\*\s*", "*", words).split()],
                _line_params(tokens, filename, line, prob_dist_cache), line.strip())
    gate_qubits = []
    for word, value, _ in tokens[1:]:
        if value is not None:
            continue
        if _INDEX.fullmatch(word):
            gate_qubits.append(int(word))
        elif _RECORD_WORD.fullmatch(word):
            gate_qubits.append(word)
        else:
            # A word that was left out would give another circuit: N1 0 0.2 is not N1 0 prob=0.2.
            raise ValueError(f"{filename}: gate line {line.strip()!r}: {word!r} is neither a qudit index nor a "
                             "parameter key=value (a comment starts with #)")
    if gate_name == "D" and gate_qubits and all(key != "expr" for key, _, _ in tokens):
        raise ValueError(f"{filename}: gate line {line.strip()!r}: the dimension line must be the first line after "
                         "the line with only '#'")
    if len(gate_qubits) > 2 and not (gate_name == "CCZ" and len(gate_qubits) % 3 == 0
                                     and all(type(q) is int for q in gate_qubits)):
        raise ValueError(f"{filename}: gate line {line.strip()!r}: Unexpected number of arguments for gate "
                         f"{gate_name}")
    params_dict = _line_params(tokens, filename, line, prob_dist_cache)
    return (gate_name, gate_qubits, params_dict, line.strip())


def _num_qudits(gates: list, declared_qudits: int) -> int:
    """
    The number of qudits of the circuit of these gate lines.  Negative indices count back from the end, so
    they leave a declared count as it is; without one, -k needs k qudits.  The qudits of a Pauli product count
    too.
    """
    return max([declared_qudits, 1] + [q + 1 if q >= 0 else 0 if declared_qudits else -q
                                       for _, qubits, _, _ in gates for q in qubits if type(q) is int]
               + [qudit + 1 for _, qubits, _, line in gates for q in qubits if type(q) is _PauliText
                  for qudit in _pauli_qudits(q)]
               + [qudit + 1 for name, _, params, _ in gates
                  if name in _NAMES_WITH_PAULI and params and isinstance(params.get("pauli"), str)
                  for qudit in _pauli_qudits(params["pauli"])]
               + [qudit + 1 for name, _, params, _ in gates
                  if name in IDENTITY_ERRORS and gatedata._IDENTITY_ERRORS for qudit in params["qudits"]])


class _GateAdder:
    """Appends the gates of read gate lines to a circuit."""

    def __init__(self, circuit: Circuit, filename):
        self.circuit = circuit
        self.filename = filename
        # The gates whose pauli_probs have the same text share one parsed dict (see _parse_param), which
        # becomes one stored table here, checked once per gate kind.  add_gate then keeps that table as it
        # is, so all these gates share it.
        self.stored_tables = {}
        self.measurements = {circuit.gate_data.get_gate_id("M"), circuit.gate_data.get_gate_id("M_X")}

    def is_measurement(self, gate_name: str) -> bool:
        return self.circuit.gate_data.get_gate_id(gate_name.upper()) in self.measurements

    def add(self, gate: tuple, records: int) -> bool:
        """Appends one gate, after `records` measurements, and says whether it is a measurement."""
        circuit = self.circuit
        gate_name, gate_qubits, params_dict, line = gate
        try:
            words = [q for q in gate_qubits if type(q) is str]
            if words and gate_name not in _PAULI_PRODUCT_NAMES:
                # A record rec[k] controls a Pauli (CNOT rec[-1] 3); no other gate takes one, and a
                # detector reads records as DETECTOR expr="rec[-1]".
                if not circuit._takes_text(gate_name):
                    raise ValueError(f"{gate_name} takes no measurement record {words[0]}; a record controls "
                                     "CNOT, CNOT_INV, CZ, CZ_INV and CY only, and a detector or observable reads "
                                     'records as expr="rec[-1]"')
                for word in words:
                    k = int(word[4:-1])
                    if not -records <= k < records:
                        raise ValueError(f"{word} refers to a record that does not exist: "
                                         f"{records} measurement{'' if records == 1 else 's'} (M or M_X) "
                                         f"come{'s' if records == 1 else ''} before it")
            if gate_name in _PAULI_PRODUCT_NAMES:
                params = dict(params_dict or {})
                if gate_qubits and "pauli" in params:
                    raise ValueError("give the Pauli product once, as a target (TPP X0*Z1) or as pauli=")
                if not gate_qubits:
                    if "pauli" not in params:
                        raise ValueError(f"{gate_name} needs a Pauli product, such as {gate_name} X0*Z1")
                    circuit.add_gate(gate_name, **params)
                for product in gate_qubits:
                    circuit.add_gate(gate_name, pauli=str(product), **params)
            elif gate_name == "CCZ" and len(gate_qubits) > 2:
                circuit.add_gate(gate_name, gate_qubits, **(params_dict or {}))
            elif params_dict is not None:
                if "pauli_probs" in params_dict:
                    _share_pauli_probs(circuit, gate_name, params_dict, self.stored_tables)
                circuit.add_gate(gate_name, *gate_qubits, **params_dict)
            else:
                circuit.add_gate(gate_name, *gate_qubits)
        except (ValueError, TypeError) as error:
            raise ValueError(f"{self.filename}: gate line {line!r}: {error}") from error
        return self.is_measurement(gate_name)


def _magic_gate_words(gate):
    """
    The line of a CCZ, TPP, TPP_INV, SPP, SPP_INV, FEEDBACK, OUTPUT_QUBITS, DECISION or PAULI_EXPECTATION instruction,
    whose qudits are in its parameters: CCZ a b c, TPP X0*Y1*Z2, CNOT rec[-1] 3 for a FEEDBACK of
    X (CNOT_INV, CZ, CZ_INV or CY for the other Paulis), OUTPUT_QUBITS out 0 1, DECISION 0 rec[-1] and
    PAULI_EXPECTATION 0 X0*Z1 expr="rec[-1]".
    None for every other gate.
    """
    params = gate.params
    if type(params) is not dict:
        return None
    name = gate.name
    if name == "CCZ" and "qudits" in params:
        return f"{gate.gate_name} " + " ".join(str(q) for q in params["qudits"])
    if name in PAULI_PRODUCT_GATES and "pauli" in params:
        return f"{gate.gate_name} {params['pauli']}"
    if name == "FEEDBACK" and "rec" in params and params.get("pauli") in FEEDBACK_GATE_OF_PAULI:
        return f"{FEEDBACK_GATE_OF_PAULI[params['pauli']]} rec[{params['rec']}] {gate.qudit_index}"
    if name == OBSERVABLE_PART:
        return " ".join(["LOGICAL_OBSERVABLE", *(_format_param(key, value, {}) for key, value in params.items())])
    if name == "OUTPUT_QUBITS" and "name" in params and "qudits" in params:
        return f"{gate.gate_name} {params['name']} " + " ".join(str(q) for q in params["qudits"])
    if name in IDENTITY_ERRORS and "qudits" in params:
        words = [name, *(str(q) for q in params["qudits"])]
        return " ".join(words + (['args="' + " ".join(map(repr, params["args"])) + '"'] if params["args"] else []))
    if name == "DECISION" and "index" in params and "rec" in params:
        return f"{gate.gate_name} {params['index']} rec[{params['rec']}]"
    if name == "PAULI_EXPECTATION" and "index" in params and "pauli" in params:
        frame = f' expr="{params["expr"]}"' if params.get("expr") else ""
        return f"{gate.gate_name} {params['index']} {params['pauli']}{frame}"
    return None


# The gates whose lines _magic_gate_words makes, by their names in the gate table.
_WORD_GATES = frozenset({"CCZ", "FEEDBACK", "OUTPUT_QUBITS", "DECISION", "PAULI_EXPECTATION", OBSERVABLE_PART, *PAULI_PRODUCT_GATES,
                         *IDENTITY_ERRORS})


def _gate_line(gate, pauli_texts: dict) -> str:
    """The line of an instruction, without its line break."""
    special = _magic_gate_words(gate)
    if special is not None:
        # A LOGICAL_OBSERVABLE part writes all its parameters, the others none but those in their words.
        if gatedata._TAGS and gate.name != OBSERVABLE_PART and "tag" in gate.params:
            special += " " + _format_param("tag", gate.params["tag"], pauli_texts)
        return special
    line = gate.gate_name
    if gate.target_index is not None:
        line += f" {gate.qudit_index} {gate.target_index}"
    elif gate.qudit_index is not None:
        line += f" {gate.qudit_index}"
    if gate.params is not None:
        for key, value in gate.params.items():
            line += " " + _format_param(key, value, pauli_texts)
    return line


def _write_native(circuit: Circuit, pauli_texts: dict):
    """
    The gate lines of a circuit whose operations are still in its store, made by sdim._native from the rows and
    their loops, or None for the loop over the instructions.  The method `to` of the result gives them to a
    function that writes bytes.
    """
    native = _backend._native()
    if native is None or not hasattr(native, "write_chp"):
        return None
    store = _open_store(circuit)
    if store is None or store.exposed():
        return None
    store = store.folded_store()
    if store.open_loops:
        return None
    names = [None if head[2] in _WORD_GATES else head[3].upper() for head in store.heads]
    if store.odd or None in names:
        # The dicts that store_tuples keeps in it are of no use to the circuit.
        store.params = store.params[:]

    def lines(row):
        return "".join(_gate_line(gate, pauli_texts) + "\n"
                       for gate in _block_instructions(native.store_tuples(store, row, row + 1)))

    return native.write_chp(store, names, lines, lambda key, value: _format_param(key, value, pauli_texts))


def _chp_text(circuit: Circuit) -> tuple:
    """
    The dimension line of a circuit in the .chp format, with the gate lines, and None. Or without them, and what
    _write_native made of them.
    """
    # Older readers take the dimension from the second token and ignore the rest of the line.
    head = f"d {circuit.dimension} qudits={circuit.num_qudits}\n"
    pauli_texts: dict = {}
    written = _write_native(circuit, pauli_texts)
    if written is None:
        head += "".join([_gate_line(gate, pauli_texts) + "\n" for gate in _instructions_of(circuit)])
    return head, written


def _circuit_text(circuit: Circuit) -> str:
    """The dimension line and the gate lines of a circuit in the .chp format."""
    head, written = _chp_text(one_added_up(circuit, places=False))
    if written is None:
        return head
    parts: list = []
    written.to(lambda part: parts.append(bytes(part)))
    return head + b"".join(parts).decode("utf-8")


_FIELDS = tuple(attrgetter(name) for name in ("gate_name", "name", "gate_id", "qudit_index", "target_index"))
_PARAMS = attrgetter("params")
_PLAIN_TYPES = frozenset((int, float, str, bool, type(None)))
_DICT_TYPE = frozenset((dict,))


def _own_value(value, made: dict):
    """
    A parameter value that later changes to `value` do not reach: a copy of each dict, list and array in it, at
    any depth. `made` holds {id: (object, copy)}, so what several instructions share is copied once.
    """
    if type(value) in _PLAIN_TYPES:
        return value
    if type(value) is tuple:
        items = [_own_value(item, made) for item in value]
        return value if all(map(is_, items, value)) else tuple(items)
    found = made.get(id(value))
    if found is None:
        if type(value) is dict:
            if _PLAIN_TYPES.issuperset(map(type, value.values())):
                own = value.copy()
            else:
                own = {key: _own_value(item, made) for key, item in value.items()}
        elif type(value) is list:
            own = [_own_value(item, made) for item in value]
        else:
            own = copy.deepcopy(value)
        found = made[id(value)] = (value, own)
    return found[1]


def _copied_dicts(held: list):
    """{id: copy} of the dicts of `held`, and a second dict like the one of `_own_value` if they hold more than plain values."""
    copies = dict(zip(map(id, held), map(dict.copy, held)))
    inner = []
    for value in chain.from_iterable(map(dict.values, copies.values())):
        if type(value) in _PLAIN_TYPES:
            continue
        inner.append(value)
    if not inner:
        return copies
    made: dict = {}
    if (_DICT_TYPE.issuperset(map(type, inner))
            and _PLAIN_TYPES.issuperset(map(type, chain.from_iterable(map(dict.values, inner))))):
        made = dict(zip(map(id, inner), zip(inner, map(dict.copy, inner))))
    else:
        for value in inner:
            _own_value(value, made)
    return copies, made


class Snapshot:
    """
    A circuit as it is when this is made, whatever happens later to the circuit, its instructions or their
    parameters. For the objects that read their circuit again after the compile.

    Making one only copies fields, a few percent of a compile. `circuit()` builds the circuit when it is first
    asked for. `names` is the set of the gate table's names in it, or None where that takes a loop.
    """
    __slots__ = ("num_qudits", "dimension", "names", "_gate_data", "_parts", "_circuit")

    def __init__(self, circuit: Circuit):
        self.num_qudits, self.dimension, self._gate_data = circuit.num_qudits, circuit.dimension, circuit.gate_data
        self._circuit = None
        made: dict = {}
        store = _open_store(circuit)
        kept = None if store is None else store.folded_store()
        if kept is not None and not kept.open_loops:
            # The slice has its loops, and no instruction that it shares with the circuit.
            kept = kept._slice(0, len(kept.rows) >> 5)
            kept.params = [_own_value(value, made) for value in kept.params]
            kept.heads = [(*head[:5], _own_value(head[5], made)) for head in kept.heads]
            kept.odd = {row: (*block[:4], _own_value(block[4], made), *block[5:]) for row, block in kept.odd.items()}
            self.names = {head[2] for head in kept.heads} | {block[7] for block in kept.odd.values()}
            self._parts = kept
            return
        operations = circuit.operations
        # The arrays are those that the compile passes read too (see with_shared_fields). The other
        # fields are flat lists: a tuple per instruction would set off more passes of the garbage collector.
        arrays = _backend.instruction_fields(operations)
        operations = list(operations)
        fields = [list(map(field, operations)) for field in (_FIELDS if arrays is None else _FIELDS[:1])]
        ids = None if arrays is None else arrays[0]
        if ids is not None and ids.size and ids.min() >= 0 and ids.max() < 4096:
            self.names = {self._gate_data.get_gate_name(g) for g in np.flatnonzero(np.bincount(ids)).tolist()}
        else:
            self.names = None
        params = list(map(_PARAMS, operations))
        # A dict that is empty now has no copy, and is read as empty.
        held = list(filter(None, params))
        self._parts = operations, fields, arrays, params, held, self._own_params(held)

    @staticmethod
    def _own_params(held: list):
        """What `held`, the params that are not empty, hold now: sdim._native's flat list, or {id: copy}."""
        native = _backend._native()
        if native is not None:
            listed = native.store_frame_params(held, len(held))
            if listed is not None:
                return listed
        if not _DICT_TYPE.issuperset(map(type, held)):
            made: dict = {}
            return {id(value): _own_value(value, made) for value in held}
        return _while_paused(_copied_dicts, held)

    def circuit(self) -> Circuit:
        """
        The circuit. Callers only read it.

        The first call makes it and later calls return the same object. Threads that make the first call at
        the same time can get different objects with equal contents.
        """
        parts = self._parts             # before the test: another thread sets it to None after `_circuit`
        if self._circuit is None:
            made = Circuit(self.num_qudits, self.dimension, [], self._gate_data)
            if type(parts) is _OperationStore:
                # The store gives its list of instructions to one circuit, so its lock lets one thread make that.
                _under_lock(parts.lock, self._give_once, made, parts)
            else:
                made.operations = self._instructions(*parts)
                self._circuit = made
            self._parts = None
        return self._circuit

    def _give_once(self, made, parts):
        if self._circuit is None:
            made.__dict__["operations"] = parts
            self._circuit = made

    @staticmethod
    def _instructions(operations, fields, arrays, params, held, copies) -> list:
        if type(copies) is list:
            from .program import _listed_params
            copies = dict(zip(map(id, held), _listed_params(copies)))
        elif type(copies) is tuple:
            copies, inner = copies
            for values in copies.values():
                for key, value in values.items():
                    if type(value) not in _PLAIN_TYPES:
                        values[key] = _own_value(value, inner)
        if arrays is not None:
            gid, qudit, target, no_qudit, no_target = (array.tolist() for array in arrays)
            names = {g: operations[0].gate_data.get_gate_name(g) for g in set(gid)}
            fields = [*fields, [names[g] for g in gid], gid,
                      [None if none else v for v, none in zip(qudit, no_qudit)],
                      [None if none else v for v, none in zip(target, no_target)]]
        made = []
        for op, values, gate_name, name, gate_id, a, b in zip(operations, params, *fields):
            op = copy.copy(op)
            op.gate_name, op.name, op.gate_id, op.qudit_index, op.target_index = gate_name, name, gate_id, a, b
            op.params = copies[id(values)] if id(values) in copies else {} if type(values) is dict else values
            made.append(op)
        return made

    def __getstate__(self):
        return self.num_qudits, self.dimension, self.names, self.circuit()

    def __setstate__(self, state):
        self.num_qudits, self.dimension, self.names, self._circuit = state
        self._gate_data, self._parts = self._circuit.gate_data, None


def write_circuit(circuit: Circuit, output_file: str = "random_circuit.chp", comment: str = "", directory: str = None):
    """
    Writes a Circuit object to a file in the .chp format.

    Every gate parameter is written, and read_circuit reads the circuit back with the same
    gates and qudit count.  Parameters that are numbers, booleans or None come back with the
    same value and type (a NumPy scalar, or a subclass of int or float such as an IntEnum, as
    the matching Python int, float or bool), an N2 prob_dist as a float64 array with the same
    entries, and a pauli_probs channel as the same dict, with the same keys and the same floats in
    the same order, written again as the same text.  Text comes back as the same text, except
    under the keys prob, a and scalar, where text that reads as a number comes back as that
    number (prob="0.1" as the float 0.1, a="2"
    as the int 2), the way files of older versions are read; the simulators convert these
    parameters to numbers anyway.  A value of any other type is written as its str() and comes
    back as that text (under prob, a and scalar, as a number when the text reads as one).
    The file is written as UTF-8 with LF line endings.

    Args:
        circuit (Circuit): The Circuit object to write.
        output_file (str): The name of the output file. Defaults to "random_circuit.chp".
        comment (str): An optional comment to include at the beginning of the file.
        directory (str): Optional directory to save the file in, created if needed. If None, uses
            circuits/ in the current working directory, which is the repository's circuits/ folder
            when run from the root of a source checkout. (Older versions wrote to the circuits/
            folder next to the sdim package, which for an installed package is in site-packages.)

    Returns:
        str: The path to the written file.
    """
    circuit = one_added_up(circuit, places=False)
    chp_content = ""
    if comment:
        chp_content += f"{comment}\n#\n"
    else:
        chp_content += "Randomly-generated Clifford group quantum circuit\n#\n"
    # All of it is made before the file is opened, so an error leaves an older file as it is.
    head, written = _chp_text(circuit)
    chp_content += head

    if directory is None:
        # Not next to the package, which for an installed sdim is inside site-packages.
        directory = 'circuits'

    # Create the directory if it doesn't exist
    os.makedirs(directory, exist_ok=True)

    # Join the directory with the output file name
    output_path = os.path.join(directory, output_file)

    # Write the content to the .chp file
    with open(output_path, "wb") as file:
        for start in range(0, len(chp_content), _PIECE):
            file.write(chp_content[start:start + _PIECE].encode("utf-8"))
        if written is not None:
            written.to(file.write)

    return output_path


def circuit_to_cirq_circuit(circuit, measurement=False, print_circuit=False, ignore_noise=True):
    """
    Converts a Circuit object to a Cirq Circuit object.

    With measurement=True, every measurement record of sdim becomes a Cirq measurement with key
    f"m_{qudit}": M, M_X (H_INV, measure, H, which leaves the qudit in the matching X
    eigenstate) and RESET (the pre-reset outcome, then cirq.ResetChannel).  The k-th instance of
    key f"m_{q}" in Cirq's records is then measurement round k of qudit q in sdim's results.
    With measurement=False, M and M_X are left out and RESET is only the reset channel.
    TICK, DETECTOR and LOGICAL_OBSERVABLE do not act on the state and are skipped.  T and T_INV
    become GeneralizedTGate and GeneralizedTGateInverse (see sdim.gatedata.t_phase_exponent), so
    Cirq can simulate circuits that sdim's stabilizer simulators refuse.
    The noise gates N1 and N2 are left out as well, so the result is the noiseless circuit,
    unless ignore_noise=False.

    Args:
        circuit (Circuit): The Circuit object to convert.
        measurement (bool): Whether to include measurement gates. Defaults to False.
        print_circuit (bool): Whether to print the Cirq circuit. Defaults to False.
        ignore_noise (bool): Leave out the noise gates N1 and N2. Defaults to True; with False,
            a noise gate raises NotImplementedError.

    Returns:
        cirq.Circuit: The equivalent Cirq Circuit object.

    Raises:
        NotImplementedError: For a noise gate (N1, N2) when ignore_noise=False.
        ValueError: For T or T_INV when the dimension is not an odd prime (add_gate refuses those already).
    """
    import cirq
    from .unitary import (GeneralizedCNOTGate, GeneralizedCNOTGateInverse, GeneralizedCZGate,
                          GeneralizedCZGateInverse, GeneralizedHadamardGate, GeneralizedHadamardGateInverse,
                          GeneralizedMultiplicationGate, GeneralizedPhaseShiftGate,
                          GeneralizedPhaseShiftGateInverse, GeneralizedXPauliGate, GeneralizedXPauliGateInverse,
                          GeneralizedZPauliGate, GeneralizedZPauliGateInverse, IdentityGate)
    from ._circuit_io_cirq import GeneralizedSwapGate, GeneralizedTGate, GeneralizedTGateInverse
    d = circuit.dimension
    # Create a list of qudits.
    qudits = [cirq.LineQid(i, dimension=d) for i in range(circuit.num_qudits)]

    # Create the generalized gates.
    gate_map = {
        "I": IdentityGate(d),
        "H": GeneralizedHadamardGate(d),
        "P": GeneralizedPhaseShiftGate(d),
        "CNOT": GeneralizedCNOTGate(d),
        "X": GeneralizedXPauliGate(d),
        "Z": GeneralizedZPauliGate(d),
        "H_INV": GeneralizedHadamardGateInverse(d),
        "P_INV": GeneralizedPhaseShiftGateInverse(d),
        "CNOT_INV": GeneralizedCNOTGateInverse(d),
        "X_INV": GeneralizedXPauliGateInverse(d),
        "Z_INV": GeneralizedZPauliGateInverse(d),
        "CZ": GeneralizedCZGate(d),
        "CZ_INV": GeneralizedCZGateInverse(d),
        "SWAP": GeneralizedSwapGate(d),
    }

    # Create a Cirq circuit.
    cirq_circuit = cirq.Circuit()

    # Apply each gate in the circuit.
    for op in circuit.operations:
        if op.name in ("TICK", "DETECTOR", "LOGICAL_OBSERVABLE", "OUTPUT_QUBITS", "DECISION", "PAULI_EXPECTATION",
                       OBSERVABLE_PART, *IDENTITY_ERRORS):
            continue
        if op.name in ("N1", "N2"):
            if ignore_noise:
                continue
            raise NotImplementedError(
                f"Noise gate {op.name} has no Cirq equivalent here; with ignore_noise=True (the default) "
                "it is left out and the circuit is converted without noise."
            )
        if op.name in ("M", "M_X", "RESET"):
            qudit = qudits[op.qudit_index]
            if measurement:
                if op.name == "M_X":
                    cirq_circuit.append(gate_map["H_INV"].on(qudit))
                cirq_circuit.append(cirq.measure(qudit, key=f'm_{op.qudit_index}'))
                if op.name == "M_X":
                    cirq_circuit.append(gate_map["H"].on(qudit))
            if op.name == "RESET":
                cirq_circuit.append(cirq.ResetChannel(dimension=d).on(qudit))
            continue

        # Choose the appropriate gate.
        if op.name in gate_map:
            gate = gate_map[op.name]
        elif op.name in ("T", "T_INV"):
            # Built on first use: the T gates exist only for prime q (the constructors check).
            gate = gate_map[op.name] = (GeneralizedTGate if op.name == "T" else GeneralizedTGateInverse)(d)
        elif op.name in _CIRQ_MAGIC_GATES:
            cirq_circuit.append(_magic_cirq_operation(op, d, qudits))
            continue
        elif op.name == "FEEDBACK":
            raise NotImplementedError(
                "A Pauli controlled by a measurement record (FEEDBACK, such as CNOT rec[-1] q) has no unitary, and "
                "circuit_to_cirq_circuit does not export it."
            )
        elif op.name == "MUL":
            if op.params is None:
                raise ValueError("Multiplication gate requires an 'a' parameter.")
            scalar = op.params.get("a", op.params.get("scalar"))
            if scalar is None:
                raise ValueError("Multiplication gate requires an 'a' parameter.")
            # Only a mod q matters (the simulators reduce it too).
            gate = GeneralizedMultiplicationGate(d, int(scalar) % d)
        else:
            raise NotImplementedError(f"Gate {op.name} not implemented")

        # Add the gate to the Cirq circuit.
        if op.target_index is None:
            # Single-qudit gate.
            cirq_circuit.append(gate.on(qudits[op.qudit_index]))
        else:
            # Two-qudit gate.
            cirq_circuit.append(gate.on(qudits[op.qudit_index], qudits[op.target_index]))
    for qudit in qudits:
        if not any(op.qubits[0] == qudit for op in cirq_circuit.all_operations()):
            # Append identity to qudits with no gates
            cirq_circuit.append(IdentityGate(d).on(qudit))
    if print_circuit:
        print(cirq_circuit)
    return cirq_circuit

# The gates that circuit_to_cirq_circuit exports as GeneralizedMagicGate, by canonical name.
_CIRQ_MAGIC_GATES = frozenset({"CS", "CS_INV", "CCZ", "CH", "TPP", "TPP_INV", "SPP", "SPP_INV"})


def _magic_cirq_operation(op, d, qudits):
    """The Cirq operation of a CS, CS_INV, CCZ, CH, TPP, TPP_INV, SPP or SPP_INV instruction."""
    from ._circuit_io_cirq import GeneralizedMagicGate
    from .gatedata import _pauli_product, parse_pauli_product
    from .unitary import generate_ccz_matrix, generate_ch_matrix, generate_cs_matrix, generate_pauli_rotation_matrix
    name = op.name
    if name in ("CS", "CS_INV", "CH"):
        matrix = generate_ch_matrix(d) if name == "CH" else generate_cs_matrix(d, inverse=name == "CS_INV")
        targets = [qudits[op.qudit_index], qudits[op.target_index]]
    elif name == "CCZ":
        matrix = generate_ccz_matrix(d)
        targets = [qudits[q] for q in op.params["qudits"]]
    else:
        product = parse_pauli_product(op.params["pauli"], d)
        # The matrix on the qudits of the product only, numbered in their order there.
        local = _pauli_product(tuple((position, x, z) for position, (_, x, z) in enumerate(product.factors)),
                               product.negated, d)
        matrix = generate_pauli_rotation_matrix(d, local, len(local.factors), name)
        targets = [qudits[qudit] for qudit, _, _ in product.factors]
    return GeneralizedMagicGate(d, name, len(targets), matrix).on(*targets)


def cirq_statevector_from_circuit(circuit, print_circuit=False, ignore_noise=True):
    """
    Simulates a Circuit object using Cirq and returns the final state vector.

    Measurements and noise are left out (see circuit_to_cirq_circuit), and RESET is applied as a
    reset channel.

    Args:
        circuit (Circuit): The Circuit object to simulate.
        print_circuit (bool): Whether to print the Cirq circuit. Defaults to False.
        ignore_noise (bool): Leave out the noise gates N1 and N2. Defaults to True; with False,
            a noise gate raises NotImplementedError.

    Returns:
        np.ndarray: The final state vector given by the Cirq simulator, as complex64 (the dtype of
        Cirq's default simulator). Cirq simulates in complex128; the result is rounded once.
    """
    import cirq
    # Start with an initial state. For a quantum computer, this is usually the state |0...0>.
    cirq_circuit = circuit_to_cirq_circuit(circuit, print_circuit=print_circuit, ignore_noise=ignore_noise)
    # Simulate the Cirq circuit in double precision: Cirq 1.8 stopped renormalizing the final state, and
    # in complex64 the total probability then drifts by about 1e-5 over a thousand qutrit gates.  The
    # state is returned in complex64, the dtype of Cirq's default simulator that this returned before.
    simulator = cirq.Simulator(dtype=np.complex128)
    result = simulator.simulate(cirq_circuit)
    return result.final_state_vector.astype(np.complex64)


# Cirq takes about a second to import, so this module imports it, sdim.unitary (whose gates are
# Cirq gates) and its own Cirq gates only when they are used.  The names that
# `from .unitary import *` used to bring in still resolve here, through __getattr__.
_CIRQ_GATES = frozenset({"GeneralizedSwapGate", "GeneralizedTGate", "GeneralizedTGateInverse", "GeneralizedMagicGate"})
_UNITARY_NAMES = frozenset({
    "GeneralizedCNOTGate", "GeneralizedCNOTGateInverse", "GeneralizedCZGate", "GeneralizedCZGateInverse",
    "GeneralizedHadamardGate", "GeneralizedHadamardGateInverse", "GeneralizedMultiplicationGate",
    "GeneralizedPhaseShiftGate", "GeneralizedPhaseShiftGateInverse", "GeneralizedXPauliGate",
    "GeneralizedXPauliGateInverse", "GeneralizedZPauliGate", "GeneralizedZPauliGateInverse", "IdentityGate",
    "cirq", "generate_cnot_matrix", "generate_h_matrix", "generate_identity_matrix", "generate_m_matrix",
    "generate_p_matrix", "generate_t_inv_matrix", "generate_t_matrix", "generate_tau", "generate_x_matrix",
    "generate_z_matrix", "isprime", "operator", "product", "t_phase_exponent", "t_phase_order",
})


def __getattr__(name):
    if name == "__all__":
        # What `from sdim.circuit_io import *` gives: the public names of this module and the lazy ones.
        return sorted({n for n in globals() if not n.startswith("_")} | _UNITARY_NAMES | _CIRQ_GATES)
    if name in _CIRQ_GATES:
        from . import _circuit_io_cirq as source
    elif name in _UNITARY_NAMES:
        from . import unitary as source
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(source, name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | _UNITARY_NAMES | _CIRQ_GATES)
