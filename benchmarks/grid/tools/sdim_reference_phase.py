"""
sdim with reference="phase_space", at odd q: the frame sampler's reference shot comes from the
phase-space point. Held apart like sdim_method_phase. The tableau shot steps take no reference.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

from api import Case

spec = importlib.util.spec_from_file_location("grid_method_phase", Path(__file__).with_name("sdim_method_phase.py"))
method = importlib.util.module_from_spec(spec)
spec.loader.exec_module(method)

NAME = "sdim_reference_phase"
PYTHON_ENV = method.PYTHON_ENV
REFERENCE = False
versions = method.versions


class Runner(method.Runner):
    one_shot = None
    one_shot_again = None

    def frame_setup(self, batch, output):
        from sdim import Program
        return Case(lambda c: Program(c).sample_detectors(1, dtype="auto", reference="phase_space"),
                    lambda: self.base.to_sdim(self.base.ir))

    def frame_sample(self, batch, output):
        packed, dtype = self.base._packed(output), self.base._dtype(output)
        program = self.base._program()
        return Case(lambda: program.sample_detectors(batch, dtype=dtype, bit_packed=packed, reference="phase_space"))

    def measure_first(self, batch, output):
        return self.base.measure_first(batch, output, reference="phase_space")

    def measure_sample(self, batch, output):
        method.OPTIONS.clear()
        method.OPTIONS["reference"] = "phase_space"
        return method.Runner.measure_sample(self, batch, output)
