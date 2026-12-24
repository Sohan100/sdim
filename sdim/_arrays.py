"""
Comparing arrays.
"""
import numpy as np


def same_array(a, b) -> bool:
    """
    Whether a and b have the same shape and elements, as numpy.array_equal. That one returns False
    for any Exception raised inside it, so one from a signal handler (see sdim._signals) is lost.
    """
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and bool(np.asarray(a == b).all())
