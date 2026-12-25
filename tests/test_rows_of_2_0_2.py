"""The samplers of 2.0 still give the rows of the published 2.0.2, and leave both global generators as it did."""

import json
from pathlib import Path

import pytest

from ._rows_of_2_0_2 import PRIMES, calls, hashes

STORED = json.loads((Path(__file__).parent / "testdata" / "rows_2_0_2.json").read_text(encoding="ascii"))
CASES = [(q, name) for q in PRIMES for name in calls(q)]


@pytest.mark.usefixtures("streams_of_2_0")
@pytest.mark.parametrize("q, name", CASES)
def test_the_rows_and_the_generators_are_those_of_2_0_2(q, name):
    assert hashes(calls(q)[name]) == STORED[f"q={q} {name}"]


def test_every_stored_row_is_compared():
    assert sorted(STORED) == sorted(f"q={q} {name}" for q, name in CASES)
