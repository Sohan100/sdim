"""`python -m xtim` and `python -m sdim`: the two commands, their options, and the file formats."""

from . import DIFF, MISSING, SAME, entry
from .xtim_common import LAW, SD, XT

PROBES = []

# Noise with probability 1 (q = 2) makes the detection events certain, so the two tools write the same
# bytes. At odd q no noise above full mixing can be written, so the probability is 1/2 there.
CIRCUIT = "X_ERROR({p}) 0 2\nM 0 1 2\nDETECTOR rec[-3]\nDETECTOR rec[-2]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]\n"

RUN = '''
import subprocess, sys
from pathlib import Path

def cli(*args):
    done = subprocess.run([sys.executable, "-m", TOOL, *args], capture_output=True)
    if done.returncode:
        raise RuntimeError(f"exit {done.returncode}: {done.stderr.decode()[-300:]}")
    return done.stdout.decode("latin-1")
'''


def snippets(body, circuit=CIRCUIT):
    ref = (f"TOOL = 'xtim'\n" + RUN + f"Path('c.stim').write_text({circuit!r}.replace('{{p}}', '1'))\nD = []\n" + body)
    code = (f"TOOL = 'sdim'\n" + RUN + f"Path('c.stim').write_text({circuit!r}.replace('{{p}}', '1' if q == 2 else '0.5'))\n"
            "D = [] if q == 2 else ['--dimension', str(q)]\n" + body)
    return ref, code


def command(ident, status, body, sdim, circuit=CIRCUIT, note="", test="", grid="one_shot"):
    ref, code = snippets(body, circuit)
    PROBES.append(entry(ident, status, sdim=sdim, ref=ref, code=code, note=note,
                        test=test or "tests/test_cli.py::test_detect_rows_are_the_samplers_rows", grid=grid))


DETECT = "python -m sdim detect"
command("xtim-command.detect", SAME, "out = cli('detect', '--in', 'c.stim', '--shots', '4', *D)\n", DETECT)
command("xtim-command.detect.--in", SAME,
        "Path('other.stim').write_text(Path('c.stim').read_text().replace('0 2', '1'))\n"
        "out = [cli('detect', '--in', f, '--shots', '2', *D) for f in ('c.stim', 'other.stim')]\n",
        DETECT + " --in (Stim text, or an sdim .chp file)")
command("xtim-command.detect.--shots", SAME,
        "out = [len(cli('detect', '--in', 'c.stim', '--shots', str(n), *D).splitlines()) for n in (0, 1, 7)]\n",
        DETECT + " --shots")
command("xtim-command.detect.--out", SAME,
        "cli('detect', '--in', 'c.stim', '--shots', '3', '--out', 'd.01', *D)\nout = Path('d.01').read_text()\n",
        DETECT + " --out")
command("xtim-command.detect.--obs_out", SAME,
        "cli('detect', '--in', 'c.stim', '--shots', '3', '--out', 'd.01', '--obs_out', 'o.01', *D)\n"
        "out = [Path('d.01').read_text(), Path('o.01').read_text()]\n",
        DETECT + " --obs_out")
command("xtim-command.detect.--out_format", SAME,
        "def get(f):\n    cli('detect', '--in', 'c.stim', '--shots', '3', '--out_format', f, '--out', 'd', *D)\n"
        "    return list(Path('d').read_bytes())\n"
        "out = {f: get(f) for f in (['01', 'b8', 'dets', 'r8'] if not D else ['dets'])}\n",
        DETECT + " --out_format (and txt for residues mod q)", test="tests/test_cli.py::test_bit_formats_match_stims_writer")
command("xtim-command.detect.--seed", SAME,
        "def get(s):\n    return cli('detect', '--in', 'c.stim', '--shots', '64', '--seed', s, *D)\n"
        "out = [get('5') == get('5'), get('5') != get('6')]\n",
        DETECT + " --seed", circuit=CIRCUIT.replace("X_ERROR({p}) 0 2", "X_ERROR(0.25) 0 1 2"))

for fmt in ("01", "b8", "dets", "r8"):
    rows = "X_ERROR({p}) 0 9\nM 0 1 2 3 4 5 6 7 8 9\n" + "".join(f"DETECTOR rec[-{10 - i}]\n" for i in range(10))
    command(f"xtim-format.{fmt}", SAME,
            f"cli('detect', '--in', 'c.stim', '--shots', '3', '--out_format', '{fmt}', '--out', 'd', *D)\n"
            "out = list(Path('d').read_bytes())\n",
            f"python -m sdim detect --out_format {fmt}", circuit=rows,
            note="", test="tests/test_cli.py::test_bit_formats_match_stims_writer")

# analyze_errors. A fault before a CCZ leaves a CZ on two qubits, which has a set of detector patterns.
CLIFFORD = ("R 0\nRX 1 2\nX_ERROR(0.125) 0\nCCZ 0 1 2\nMX 1 2\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"
            "Z_ERROR({p}) 0\n")
LINES = '''
def lines(text):
    out = []
    for line in text.splitlines():
        if line.lower().startswith(("error", "erasure")):
            head, rest = line.split("(", 1)
            p, targets = rest.split(")", 1)
            out.append([head.split("[")[0], round(float(p), 9), targets.split()])
    return sorted(out, key=repr)
'''
AE = "python -m sdim analyze_errors"
AE_TEST = "tests/test_cli.py::test_analyze_errors_options"
SIMPLE = CIRCUIT.replace("{p}", "0.125")
command("xtim-command.analyze_errors", SAME,
        LINES + "out = lines(cli('analyze_errors', '--in', 'c.stim', *D))\n", AE, circuit=SIMPLE,
        test="tests/test_cli.py::test_analyze_errors_writes_xtims_dem_text", grid="dem")
command("xtim-command.analyze_errors.--in", SAME,
        LINES + "Path('other.stim').write_text(Path('c.stim').read_text().replace('0 2', '1'))\n"
        "out = [lines(cli('analyze_errors', '--in', f, *D)) for f in ('c.stim', 'other.stim')]\n",
        AE + " --in", circuit=SIMPLE, test="tests/test_cli.py::test_analyze_errors_writes_xtims_dem_text", grid="dem")
command("xtim-command.analyze_errors.--out", SAME,
        LINES + "cli('analyze_errors', '--in', 'c.stim', '--out', 'm.dem', *D)\n"
        "out = lines(Path('m.dem').read_text())\n", AE + " --out", circuit=SIMPLE,
        test="tests/test_cli.py::test_analyze_errors_writes_xtims_dem_text", grid="dem")
command("xtim-command.analyze_errors.--clifford-cutoff", SAME,
        LINES + "out = [lines(cli('analyze_errors', '--in', 'c.stim', '--clifford-cutoff', c, *D)) "
        "for c in ('1', 'inf')]\nassert len(out[0]) < len(out[1])\n",
        AE + " --clifford-cutoff", circuit=CLIFFORD.replace("Z_ERROR({p}) 0\n", ""), test=AE_TEST, grid="dem")
command("xtim-command.analyze_errors.--erasure", SAME,
        LINES + "out = lines(cli('analyze_errors', '--in', 'c.stim', '--erasure', *D))\n"
        "assert any(l[0].lower() == 'erasure' for l in out)\n",
        AE + " --erasure", circuit=CLIFFORD.replace("Z_ERROR({p}) 0\n", ""), test=AE_TEST, grid="dem")

EXPECT = "R 0\nX_ERROR(0.125) 0\nPAULI_EXPECTATION(0) Z0\nM 0\nDETECTOR rec[-1]\n"
ref, code = snippets(LINES + "out = lines(cli('analyze_errors', '--in', 'c.stim', '--no-expectations', *D))\n", EXPECT)
PROBES.append(entry(
    "xtim-command.analyze_errors.--no-expectations", MISSING, ref=ref, code=code, use=1, work="S",
    note="python -m sdim has no --no-expectations, and it cannot read a circuit with PAULI_EXPECTATION at all "
         "(from_stim refuses the instruction, exit 2), which is the only circuit the option changes."))

# The extended circuit language.
TEXT = ("# a comment\nQUBIT_COORDS(0, 0) 0\nRX 0 1\nREPEAT 2 {\n  TICK\n  T 0\n}\nCS 0 1\nTPP X0*X1\n"
        "TPP_DAG X0*X1\nCS_DAG 0 1\nS_DAG 0\nR 2\nX_ERROR(0.125) 2\nM 2\nDETECTOR(1) rec[-1]\n")
PROBES.append(entry(
    "xtim-format.circuit-text(extended Stim)", DIFF, sdim="sdim.stim_io.from_stim, read_stim, to_stim",
    ref=XT + LAW + f"c = xtim.Circuit({TEXT!r})\nout = law(c.detector_error_model_text())\n",
    code=SD + LAW + f"c = from_stim({TEXT!r}, q) if q == 2 else from_stim('T 0\\nCS 0 1\\nCCZ 0 1 2\\nCH 0 1', q)\n"
                    f"out = law(M.detector_error_model_text(from_stim({TEXT!r}, q))) if q == 2 else None\n"
                    "refused = []\nfor line in ['IF b[0] {\\nX 0\\n}', 'INPUT_QUBITS a 0', 'INPUT_BITS b 1', "
                    "'PAULI_EXPECTATION(0) Z0']:\n    try:\n        from_stim(line, q)\n"
                    "    except ValueError:\n        refused.append(line.split()[0])\nif q == 2:\n    out = [out, refused]\n",
    note="sdim reads xtim's text at q = 2 except IF, INPUT_BITS, INPUT_QUBITS and PAULI_EXPECTATION (those are "
         "Python calls in sdim.magic), a record control on XCZ/YCZ, and ELSE_CORRELATED_ERROR chains on three or "
         "more qubits. At odd q only the instructions with a qudit meaning are read.",
    test="tests/test_stim_io.py::test_xtim_gates_and_feedback_round_trip", grid="read"))

XDEM = "R 0\nRX 1 2\nX_ERROR(0.125) 0\nCCZ 0 1 2\nMX 1 2\nDETECTOR rec[-2]\nDETECTOR rec[-1]\n"
PROBES.append(entry(
    "xtim-format.xdem", SAME, sdim="sdim.magic.detector_error_model_text(format='xdem'), read_xdem",
    ref=XT + f"text = xtim.Circuit({XDEM!r}).detector_error_model_text(format='xdem')\n"
             "s = xtim.XdemSampler(text)\nlaws = [s.law([k]) for k in range(s.num_lines)]\n"
             "out = [text.splitlines()[0], s.num_lines, s.num_detectors, s.num_observables, "
             "[[l.offset.astype(int).tolist(), sorted(l.coins.astype(int).tolist())] for l in laws]]\n",
    code=SD + f"c = from_stim({XDEM!r}, q)\n"
              "if q == 2:\n    text = M.detector_error_model_text(c, format='xdem')\n    m = M.read_xdem(text)\n"
              "    laws = [m.law([k]) for k in range(m.num_lines)]\n"
              "    out = [text.splitlines()[0], m.num_lines, m.num_detectors, m.num_observables, "
              "[[l.offset.astype(int).tolist(), sorted(l.coins.astype(int).tolist())] for l in laws]]\n"
              "else:\n    text = str(M.to_dem(c))\n    M.MagicDetectorErrorModel.from_text(text)\n",
    note="The same files and laws at q = 2. xtim's xdem holds qubit circuits only, so at odd q sdim refuses "
         "format='xdem' and has its own extended model text (.qxdem) instead.",
    test="tests/test_magic_xdem_q2.py::test_written_file_has_the_law_of_xtims_file", grid="dem"))
