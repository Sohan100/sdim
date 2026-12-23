"""Holds ShotList against the list that simulate returns today, operation by operation."""

from __future__ import annotations

import copy
import json
import pickle
import random

import numpy as np

from sdim import MeasurementResult
from shotlist import ShotList

VALUES = [1, 0, 1, 1]


def real():
    return [MeasurementResult(3, False, v) for v in VALUES]


def lazy():
    return ShotList(MeasurementResult, 3, False, np.array(VALUES, dtype=np.uint16))


def changed(x):
    x[1].measurement_value = 9
    return x[1].measurement_value


OPERATIONS = {
    "len": len,
    "index": lambda x: str(x[-1]),
    "slice": lambda x: str(x[1:3]),
    "out of range": lambda x: x[4],
    "iterate": lambda x: [r.measurement_value for r in x],
    "reversed": lambda x: str(list(reversed(x))),
    "str": str,
    "== list": lambda x: x == real(),
    "list ==": lambda x: real() == x,
    "contains": lambda x: real()[0] in x,
    "index of": lambda x: x.index(real()[1]),
    "count": lambda x: x.count(real()[0]),
    "same object twice": lambda x: x[2] is x[2],
    "a changed result stays": changed,
    "append": lambda x: (x.append(real()[0]), len(x))[1],
    "extend": lambda x: (x.extend(real()), len(x))[1],
    "del": lambda x: (x.__delitem__(0), str(x))[1],
    "sort": lambda x: (x.sort(key=lambda r: r.measurement_value), str(x))[1],
    "+ list": lambda x: str(x + real()),
    "list +": lambda x: str(real() + x),
    "* 2": lambda x: str(x * 2),
    "pickle": lambda x: str(pickle.loads(pickle.dumps(x))),
    "pickle bytes": lambda x: len(pickle.dumps(x)),
    "deepcopy": lambda x: type(copy.deepcopy(x)).__name__,
    "isinstance list": lambda x: isinstance(x, list),
    "type name": lambda x: type(x).__name__,
    "random.sample": lambda x: (random.seed(1), str(random.sample(x, 2)))[1],
    "numpy object array": lambda x: np.array(x, dtype=object).shape,
    "json default": lambda x: json.dumps(x, default=vars)[:40],
}


def outcome(operation, make):
    try:
        return "ok", repr(operation(make()))
    except Exception as error:
        return "raises", type(error).__name__


if __name__ == "__main__":
    for name, operation in OPERATIONS.items():
        today, new = outcome(operation, real), outcome(operation, lazy)
        print(f"{'same ' if today == new else 'DIFF '} {name}" + ("" if today == new else f": {today} -> {new}"))
