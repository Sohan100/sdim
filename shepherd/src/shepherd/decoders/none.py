"""
none.py -- the "none" decoder: no correction at all.

It ignores the syndrome and always predicts that no logical observable changed, so a shot counts
as a logical error exactly when the noise changed one. Its logical error rate is the baseline a
real decoder has to beat.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from shepherd.decoder import CompiledDecoder, Decoder

if TYPE_CHECKING:
    from sdim.dem import DetectorErrorModel


class CompiledZeroDecoder(CompiledDecoder):
    """The compiled "none" decoder, which predicts 0 for every observable."""
    # Every syndrome gets the same prediction, so finding the distinct ones would be wasted work.
    deduplicate_syndromes = False
    # Only the number of shots is read, so the sampler's narrow arrays need no int64 copy.
    takes_narrow_detections = True

    def __init__(self, num_observables: int):
        self.num_observables = num_observables

    def _loop_tables(self, shots: int) -> tuple:
        """For the loop that samples and decodes (_sample_decode.py): no tables, which stands for predictions of 0."""
        return None, 0, 0, 0

    def decode_shots(self, detections: np.ndarray) -> np.ndarray:
        """Zeros of shape (shots, num_observables)."""
        return np.zeros((detections.shape[0], self.num_observables), dtype=np.int64)


class ZeroDecoder(Decoder, name="none"):
    """Always predicts no logical error. Takes no settings."""

    # Only dem.num_observables is read.
    reads_mechanisms = False

    def compile_decoder_for_dem(self, dem: DetectorErrorModel) -> CompiledZeroDecoder:
        return CompiledZeroDecoder(dem.num_observables)
