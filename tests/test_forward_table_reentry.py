"""Verify publication of one frame table when the building thread reenters the plan."""
import pytest
from sdim._frame_forward import ForwardPlan


@pytest.mark.parametrize("when", ("gate_count", "make_table"))
@pytest.mark.parametrize("works", (True, False))
def test_reentering_a_forward_plan_uses_the_gates(when, works):
    class Native:
        calls = 0
        nested = None

        def reenter(self, point):
            if self.nested is None and point == when:
                self.nested = "running"
                self.nested = plan.make_table()

        def gate_count(self):
            self.reenter("gate_count")
            return 1

        def make_table(self, *limits):
            assert plan._lock._is_owned()
            self.calls += 1
            self.reenter("make_table")
            return works

    native = Native()
    plan = ForwardPlan.of_prepared(1, 2, native, 0.0)
    assert plan.make_table() is works
    assert plan.make_table() is works
    assert native.calls == 1
    assert native.nested is False
    assert not plan._lock._is_owned()
    # A later explicit request for a different kind of set still works.
    assert plan.make_table("bits") is works
    assert native.calls == 2


def test_reentering_during_a_failed_forward_build_leaves_a_retry():
    class Native:
        def gate_count(self):
            return 1

        def make_table(self, *limits):
            if first:
                assert not plan.make_table()
                raise KeyboardInterrupt
            return True

    first = True
    plan = ForwardPlan.of_prepared(1, 2, Native(), 0.0)
    with pytest.raises(KeyboardInterrupt):
        plan.make_table()
    assert plan._table is None
    assert not plan._lock._is_owned()
    first = False
    assert plan.make_table()


@pytest.mark.parametrize("q,packed", [(2, False), (2, True), (3, False)])
def test_drawing_while_a_forward_table_is_built_uses_the_gates(q, packed):
    import numpy as np

    from sdim import Circuit
    from sdim._frame_forward import ForwardShots, plan_of

    c = Circuit(2, q)
    c.add_gate("N1", 0, noise_channel="f", prob=0.1)
    c.add_gate("N1", 1, noise_channel="f", prob=0.1)
    c.add_gates("M", [0, 1])
    c.add_gate("DETECTOR", expr="rec[-2]")
    c.add_gate("LOGICAL_OBSERVABLE", expr="rec[-1]")
    plan = plan_of([c], c.num_qudits, c.dimension)
    native = plan.native
    rows = 1025

    def draw():
        stream = ForwardShots(plan, 17, rows)
        out = tuple(np.full((rows, 1), 255, np.uint8) for _ in range(2))
        stream.fill(stream.next(rows), out, packed, threads=1)
        return stream.from_table, out

    saved = []

    class Wrapper:
        def __getattr__(self, name):
            return getattr(native, name)

        def gate_count(self):
            saved.append(draw())
            return native.gate_count()

    if native is not None:
        plan.native = Wrapper()
    else:
        arrays = plan.kernel_arrays()
        make = arrays.make_table

        class Kernel:
            def __getattr__(self, name):
                return getattr(arrays, name)

            def make_table(self, *args):
                saved.append(draw())
                return make(*args)

        plan._arrays = Kernel()

    built, after = draw()
    assert built and len(saved) == 1
    used, inside = saved[0]
    assert not used
    for early, later in zip(inside, after, strict=True):
        np.testing.assert_array_equal(early, later)
        assert early.any()
