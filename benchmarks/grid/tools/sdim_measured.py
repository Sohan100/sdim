"""
sdim without the columns of the RESETs, so that measure_sample and the one_shot steps hand back one
column per M, as Stim and QuickQudits do. sdim's own tool keeps every column, and this one is held
apart from it: `wins.py --reference sdim_measured` makes its table. A commit of sdim without the
option has no rows here.
"""

from __future__ import annotations

import importlib.util
import inspect
from pathlib import Path

from api import Case, NotSupported

spec = importlib.util.spec_from_file_location("grid_sdim_base", Path(__file__).with_name("sdim.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

NAME = "sdim_measured"
PYTHON_ENV = base.PYTHON_ENV
REFERENCE = False
versions = base.versions
# The option is private on the branch that adds it and public once merged.
NAMES = ("reset_columns", "_reset_columns")


class Runner:
    def __init__(self, ir, spec, args):
        self.base = base.Runner(ir, spec, args)
        from sdim import Program
        taken = inspect.signature(Program.sample_measurements).parameters
        name = next((n for n in NAMES if n in taken), None)
        if name is None:
            raise NotSupported("this commit of sdim cannot leave out the columns of the RESETs")
        self.options = {name: False}

    def measure_first(self, batch, output):
        return self.base.measure_first(batch, output, **self.options)

    def measure_sample(self, batch, output):
        packed, dtype = self.base._packed(output), self.base._dtype(output)
        program, options = self.base._program(), self.options
        return Case(lambda: program.sample_measurements(batch, dtype=dtype, bit_packed=packed, **options))

    def one_shot(self, batch, output):
        from sdim import Program
        options = self.options
        return Case(lambda c: Program(c).sample_measurements(1, method="tableau", **options), self.base._noiseless)

    def one_shot_again(self, batch, output):
        from sdim import Program
        program, options = Program(self.base._noiseless()), self.options
        return Case(lambda: program.sample_measurements(1, method="tableau", **options))
