"""
Importance weights of shots, from the lists of mechanisms that fired.

A rare event of a model is seen more often in a model with other probabilities. A shot drawn there counts with the weight
P(shot) / P'(shot), and the mean of the weights over the shots with the event is its probability in the first model. The
mechanisms are independent, so the weight is a product. One that fired gives pi / pi', a table its row p_k / p'_k, and one
that didn't gives (1 - pi) / (1 - pi'). What a fired mechanism without a table drew is uniform in both models.
Internal: no public function uses it.
"""

from __future__ import annotations

import math

import numpy as np

from ._arrays import same_array
from .dem import DetectorErrorModel, ErrorMechanism, PauliTable


def with_probabilities(dem, probabilities) -> DetectorErrorModel:
    """
    The model with other probabilities, one for each mechanism. The rows of a table keep their shares.

    Raises:
        ValueError: If there isn't one probability for each mechanism, or one isn't in [0, 1], or a table
            without any probability should get some.
    """
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.shape != (len(dem.mechanisms),) or not ((probabilities >= 0) & (probabilities <= 1)).all():
        raise ValueError("with_probabilities needs a probability in [0, 1] for each mechanism")
    out = []
    for m, p in zip(dem.mechanisms, probabilities.tolist()):
        if m.table is None:
            out.append(ErrorMechanism(p, m.generators, m.source))
            continue
        old = m.table
        if p > 0 and old.probability <= 0:
            raise ValueError("a table whose rows all have probability 0 has no shares to keep")
        rows = [x / old.probability * p if p > 0 else 0.0 for x in old.probabilities.tolist()]
        table = PauliTable(old.num_coords, old.coefficients, rows)
        out.append(ErrorMechanism(table.probability, m.generators, m.source, table))
    return DetectorErrorModel(dem.dimension, dem.num_detectors, dem.num_observables, out)


class ShotWeights:
    """
    The weights of shots that were drawn from the model `drawn`, for the model `dem`.

    Args:
        dem (sdim.dem.DetectorErrorModel): The model whose probabilities are wanted.
        drawn (sdim.dem.DetectorErrorModel): The model of the shots, with the same mechanisms and other probabilities.

    Raises:
        ValueError: If the models have different mechanisms, or if some shot of `dem` can't come from `drawn`, so that
            no weights make up for it.
    """

    def __init__(self, dem, drawn):
        shape = [(m.dimension, m.num_detectors, m.num_observables, len(m.mechanisms)) for m in (dem, drawn)]
        if shape[0] != shape[1]:
            raise ValueError("the two models have different sizes")
        # The logarithm of the weight of a shot without any mechanism, and what each fired row changes in it.
        quiet, change, first = [], [], [0]
        for i, (a, b) in enumerate(zip(dem.mechanisms, drawn.mechanisms)):
            same = a.generators == b.generators and (a.table is None) == (b.table is None)
            if same and a.table is not None:
                same = same_array(a.table.coefficients, b.table.coefficients)
            if not same:
                raise ValueError(f"mechanism {i} is not the same in the two models")
            wanted, had = ([m.probability] if m.table is None else m.table.probabilities.tolist() for m in (a, b))
            if not any(map(len, a.generators)):
                # It is in no list and changes no row.
                change += [0.0] * len(wanted)
                first.append(len(change))
                continue
            total, sure = min(a.probability, 1.0), b.probability >= 1.0
            if any(p > 0 and r <= 0 for p, r in zip(wanted, had)) or sure and total < 1.0:
                raise ValueError(f"mechanism {i} has outcomes that the drawn model never gives")
            if not sure:
                rest = (math.log1p(-total) if total < 1.0 else -math.inf) - math.log1p(-b.probability)
                if rest == -math.inf:
                    raise ValueError(f"mechanism {i} fires in every shot of one model only")
                quiet.append(rest)
            else:
                rest = 0.0
            change += [(math.log(p) - math.log(r) if p > 0 else -math.inf) - rest if r > 0 else math.nan
                       for p, r in zip(wanted, had)]
            first.append(len(change))
        self._quiet = math.fsum(quiet)
        self._change = np.array(change, dtype=np.float64)
        self._first = np.array(first[:-1], dtype=np.int64)
        self._tabled = np.array([m.table is not None for m in dem.mechanisms], dtype=np.bool_)

    def log_weights(self, fired) -> np.ndarray:
        """The natural logarithm of the weight of each shot of a `FiredMechanisms`, -inf for weight 0."""
        at = self._first[fired.mechanism_index]
        if self._tabled.any():
            tabled = self._tabled[fired.mechanism_index]
            at[tabled] += fired.coefficients[fired.coefficient_offsets[:-1][tabled]]
        shots = np.repeat(np.arange(fired.num_shots), np.diff(fired.offsets))
        return self._quiet + np.bincount(shots, weights=self._change[at], minlength=fired.num_shots)


def weighted_mean(log_weights, seen) -> tuple:
    """
    The probability of an event from weighted shots, and its standard error.

    Args:
        log_weights (np.ndarray): As `ShotWeights.log_weights` gives them.
        seen (np.ndarray): Whether each shot has the event.
    """
    shots = len(log_weights)
    if shots < 2:
        raise ValueError("weighted_mean needs at least two shots")
    values = np.where(seen, np.exp(log_weights), 0.0)
    return float(values.mean()), float(values.std(ddof=1)) / math.sqrt(shots)
