"""
sdim with method="phase_space", at odd q, where sample_measurements takes it. The other sdim options are sdim's own tool, and this
one is held apart from it: `wins.py --reference sdim_method_phase` makes its table.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from api import Case, NotSupported

spec = importlib.util.spec_from_file_location("grid_sdim_base", Path(__file__).with_name("sdim.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

NAME = "sdim_method_phase"
PYTHON_ENV = base.PYTHON_ENV
REFERENCE = False
versions = base.versions
OPTIONS = {"method": "phase_space"}


class Runner:
    def __init__(self, ir, spec, args):
        if ir.d == 2:
            raise NotSupported("the phase-space options are for odd q")
        self.base = base.Runner(ir, spec, args)

    def measure_first(self, batch, output):
        return self.base.measure_first(batch, output, method="phase_space")

    def measure_sample(self, batch, output):
        packed, dtype = self.base._packed(output), self.base._dtype(output)
        program = self.base._program()
        return Case(lambda: program.sample_measurements(batch, dtype=dtype, bit_packed=packed, **OPTIONS))

    def one_shot(self, batch, output):
        from sdim import Program
        return Case(lambda c: Program(c).sample_measurements(1, **OPTIONS), self.base._noiseless)

    def one_shot_again(self, batch, output):
        from sdim import Program
        program = Program(self.base._noiseless())
        return Case(lambda: program.sample_measurements(1, **OPTIONS))
