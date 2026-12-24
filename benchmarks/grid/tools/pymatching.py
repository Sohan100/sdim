"""PyMatching, on the decomposed detector error model and samples that Stim makes, at q = 2."""

from __future__ import annotations

from api import Case, NotSupported

NAME = "pymatching"
PYTHON_ENV = ("GRID_PYTHON_PYMATCHING", "GRID_PYTHON_STIM")
REFERENCE = False


def versions(args) -> dict:
    import numpy
    import pymatching
    import stim
    return {"pymatching": pymatching.__version__, "stim": stim.__version__,
            "isa": "not reported by the package", "numpy": numpy.__version__}


class Runner:
    def __init__(self, ir, spec, args):
        if ir.d != 2:
            raise NotSupported(f"PyMatching decodes qubits only; this circuit has q = {ir.d}")
        self.ir, self.args = ir, args
        self._circuit_cache = self._dem_cache = None

    def _circuit(self):
        import stim

        from circuits import to_stim_text
        if self._circuit_cache is None:
            self._circuit_cache = stim.Circuit(to_stim_text(self.ir))
        return self._circuit_cache

    def _dem(self):
        if self._dem_cache is None:
            self._dem_cache = self._circuit().detector_error_model(decompose_errors=True)
        return self._dem_cache

    def decoder_setup(self, batch, output):
        import pymatching
        import stim
        text = str(self._dem())
        # A model parsed anew for every call, outside the clock, as sdim's cell gets one.
        return Case(pymatching.Matching.from_detector_error_model, lambda: stim.DetectorErrorModel(text))

    def script(self, batch, output):
        from shots import script_case
        return script_case(self.ir, self.args.seed, """
import sys
import numpy as np
import pymatching
import stim
dem = stim.Circuit(sys.stdin.read()).detector_error_model(decompose_errors=True)
pymatching.Matching.from_detector_error_model(dem).decode_batch(np.array([ROW], dtype=np.uint8))
""")

    def decode(self, batch, output):
        import numpy as np
        import pymatching

        from shots import each_in_turn, info, stim_rows
        matching = pymatching.Matching.from_detector_error_model(self._dem())
        rows = stim_rows(self.ir, batch, self.args.seed + 1)

        def decode(packed):
            return matching.decode_batch(packed, bit_packed_shots=True, bit_packed_predictions=True)

        packed = np.packbits(rows, axis=1, bitorder="little")
        if batch == 1:
            return Case(each_in_turn(decode, [packed[i:i + 1] for i in range(len(packed))]), info=info(rows, batch))
        return Case(lambda: decode(packed), info=info(rows, batch))
