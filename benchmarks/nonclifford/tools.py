"""
One adapter per tool, over Stim circuit text. Each runs in the tool's own Python.

An adapter has
    parse(text)                       the tool's circuit object
    compile(text, postselect)         a sampler, from the text (parse included)
    sample(sampler, shots, threads)   (detectors, observables), one byte per value
    postsample(sampler, shots, threads)   the same for the shots in which no detector fired

Every adapter gives detector values the way Stim does, against a noiseless reference shot. Clifft
and Tsim also give raw parities with `raw` set, which the law check uses.
`postsample` needs a sampler compiled with `postselect=True`. xtim has no post-selection in its
detector sampler, so its adapter samples every shot and filters.
"""

from __future__ import annotations

import numpy as np


class Sdim:
    name = "sdim"
    records_only = False

    def __init__(self, seed=1):
        from sdim import magic
        from sdim.stim_io import from_stim
        self.magic, self.from_stim, self.seed = magic, from_stim, seed

    def versions(self):
        import os
        import subprocess

        import sdim
        import sdim._backend as backend
        root = os.path.dirname(os.path.dirname(sdim.__file__))
        commit = subprocess.run(["git", "-C", root, "rev-parse", "--short=12", "HEAD"],
                                capture_output=True, text=True).stdout.strip()
        if backend.backend() != "native":
            raise RuntimeError("the compiled part of sdim is not built")
        return {"commit": commit, "isa": backend.native_isa()}

    def parse(self, text):
        return self.from_stim(text)

    def compile(self, text, postselect=False):
        sampler = self.magic.compile_sampler(self.from_stim(text), seed=self.seed, dtype="auto")
        if postselect:
            sampler._grid_mask = np.ones(sampler.sample(0)[0].shape[1], dtype=bool)
        return sampler

    def sample(self, sampler, shots, threads):
        det, obs = sampler.sample(shots)
        return det, obs

    def postsample(self, sampler, shots, threads):
        det, obs = sampler.sample(shots, postselect=sampler._grid_mask)[:2]
        return det, obs


class SdimState(Sdim):
    """compile_sampler with the private `_state` flag: circuits whose T gates do not commute go to the
    state engine. compile_sampler refuses a circuit of that engine whose detectors are random without noise.
    For those the engine is built without that check, and `strict` is False."""

    name = "sdim_state"

    def __init__(self, seed=1):
        super().__init__(seed)
        # Texts that compile_sampler refused. The untimed first call fills this, so that a timed call
        # builds the engine only and doesn't pay for the refusal as well.
        self._refused = set()

    def compile(self, text, postselect=False):
        circuit, strict = self.from_stim(text), text not in self._refused
        if strict:
            try:
                sampler = self.magic.compile_sampler(circuit, seed=self.seed, dtype="auto", _state=True)
            except self.magic.MagicCircuitError as error:
                if error.code != "NONDETERMINISTIC_DETECTOR":
                    raise
                if not self.magic._native_model(circuit, True, True)[2]:    # its T gates commute
                    raise
                self._refused.add(text)
                circuit, strict = self.from_stim(text), False
        if not strict:
            from sdim import _magic_engine
            sampler = _magic_engine.StateSampler(circuit, self.seed, "auto")
        sampler._grid_strict = strict
        if postselect:
            sampler._grid_mask = np.ones(sampler.sample(0)[0].shape[1], dtype=bool)
        return sampler


class SdimForced(Sdim):
    """The state engine for any circuit, without the check on random detectors."""

    name = "sdim_forced"

    def compile(self, text, postselect=False):
        from sdim import _magic_engine
        return _magic_engine.StateSampler(self.from_stim(text), self.seed, "auto")


class Clifft:
    name = "clifft"
    records_only = False
    raw = False
    compile_options: dict = {}
    sample_options: dict = {}

    def __init__(self, seed=1):
        import clifft
        self.clifft, self.seed = clifft, seed

    def versions(self):
        return {"clifft": self.clifft.version(), "isa": self.clifft.runtime_isa()}

    def _next_seed(self):
        self.seed += 1
        return self.seed

    def parse(self, text):
        return self.clifft.parse(text)

    def compile(self, text, postselect=False):
        mask = None
        if postselect:
            mask = [1] * sum(line.lstrip().startswith("DETECTOR") for line in text.splitlines())
        return self.clifft.compile(text, postselection_mask=mask, normalize_syndromes=not self.raw,
                                   **self.compile_options)

    def sample(self, program, shots, threads):
        r = self.clifft.sample(program, shots, seed=self._next_seed(), threads=threads,
                               keep_records="syndromes", **self.sample_options)
        return r.detectors, r.observables

    def postsample(self, program, shots, threads):
        r = self.clifft.sample_survivors(program, shots, seed=self._next_seed(), threads=threads,
                                         keep_records="syndromes", **self.sample_options)
        return r.detectors, r.observables


class ClifftShare(Clifft):
    """Clifft with shots sharing one state, which is off unless asked for in sample()."""
    name = "clifft_share"
    sample_options = {"sharing": True}


class ClifftRecon(ClifftShare):
    """The same with the full search for a narrower plan."""
    name = "clifft_recon"
    compile_options = {"reconstruction": True}


class Tsim:
    name = "tsim"
    records_only = False
    raw = False

    def __init__(self, seed=1):
        import tsim
        self.tsim, self.seed = tsim, seed

    def versions(self):
        from importlib.metadata import version
        return {"bloqade-tsim": version("bloqade-tsim"), "jax": version("jax"), "numba": version("numba"),
                "isa": "host CPU through numba and XLA"}

    def parse(self, text):
        return self.tsim.Circuit(text)

    def compile(self, text, postselect=False):
        circuit = self.tsim.Circuit(text)
        sampler = circuit.compile_detector_sampler(seed=self.seed, device="cpu")
        if postselect:
            sampler._grid_mask = np.ones(circuit.num_detectors, dtype=bool)
        return sampler

    def sample(self, sampler, shots, threads, **kw):
        return sampler.sample(shots, separate_observables=True, use_detector_reference_sample=not self.raw,
                              use_observable_reference_sample=not self.raw, **kw)

    def postsample(self, sampler, shots, threads):
        return self.sample(sampler, shots, threads, postselection_mask=sampler._grid_mask)


class Xtim:
    name = "xtim"
    records_only = False

    def __init__(self, seed=1):
        import xtim
        self.xtim, self.seed = xtim, seed

    def versions(self):
        return {"xtim": self.xtim.__version__, "engine": self.xtim.ENGINE_VERSION,
                "isa": "avx2 (the wheel has no AVX-512 code)"}

    def parse(self, text):
        return self.xtim.Circuit(text)

    def compile(self, text, postselect=False):
        return self.xtim.Circuit(text).compile_detector_sampler(seed=self.seed)

    def sample(self, sampler, shots, threads):
        return sampler.sample(shots, separate_observables=True, threads=threads)

    def postsample(self, sampler, shots, threads):
        det, obs = self.sample(sampler, shots, threads)
        keep = ~det.any(axis=1)
        return det[keep], obs[keep]


ADAPTERS = {a.name: a for a in (Sdim, SdimState, SdimForced, Clifft, ClifftShare, ClifftRecon, Tsim, Xtim)}
