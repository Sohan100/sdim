"""
Real signals while circuits are added and read.  test_many_joins.py runs each case for a moment, and

    python tests/signals_in_joins.py [seconds per case] [seed]

runs them for longer.  Without sdim._native with SDIM_NO_NATIVE=1.  The cases are:

    read     a signal handler reads a circuit while another one is added to it
    stop     the handler raises KeyboardInterrupt during the sum
    sum      the handler adds to the circuit that is being added to
    loop     the handler reads a circuit while its loops are written out or it is copied
"""
import random
import signal
import sys
import time

import sdim.circuit
from sdim import Circuit

CASES = ("read", "stop", "sum", "loop")


def piece(k):
    circuit = Circuit(5, 3)
    for j in range(8):
        if (k + j) % 4 == 3:
            circuit.add_gate("N1", j % 5, prob=0.001 * (10 * k + j + 1), noise_channel="d")
        else:
            circuit.add_gate("HPM"[(k + j) % 3], (k + j) % 5)
    return circuit


def store_of(circuit):
    return circuit.__dict__["operations"]


def run(case, seconds, seed=0):
    """(rounds, rounds in which the handler ran, rounds in which a circuit had other calls than it should)"""
    rng, pieces = random.Random(seed), [piece(k) for k in range(12)]
    texts = [str(store_of(p)) for p in pieces]
    action, ran = [None], [0]

    def handler(number, frame):
        act, action[0] = action[0], None
        if act is not None:
            ran[0] += 1
            act()

    def signalled(work, act, span):
        action[0] = act
        if not periodic:
            signal.setitimer(signal.ITIMER_REAL, rng.random() * span + 1e-6)
        try:
            return work()
        finally:
            action[0] = None
            if not periodic:
                signal.setitimer(signal.ITIMER_REAL, 0)

    def stop():
        raise KeyboardInterrupt

    def reads(circuit, numbers):
        return str(store_of(circuit)) == "\n".join([texts[k] for k in numbers])

    def some(count):
        return [rng.randrange(12) for _ in range(count)]

    def added(circuit, numbers):
        for k in numbers:
            circuit = circuit + pieces[k]
        return circuit

    old, rounds, wrong, end = signal.signal(signal.SIGALRM, handler), 0, 0, time.monotonic() + seconds
    periodic = False
    try:
        while True:
            if time.monotonic() >= end:
                if periodic or ran[0] or wrong or not rounds:
                    break
                # A short join can cancel every timer before the first tick.
                # Leave one timer running across rounds. The handler still
                # acts only inside signalled, and each round is checked.
                periodic = True
                end = time.monotonic() + 3.0
                signal.setitimer(signal.ITIMER_REAL, 1e-4, 1e-4)
            numbers = some(rng.choice((13, 40, 70)))
            circuit = added(Circuit(5, 3), numbers)
            if case in ("read", "stop"):
                store, made = store_of(circuit), []
                try:
                    signalled(lambda: made.append(circuit + pieces[1]), stop if case == "stop" else lambda: str(store), 1e-4)
                except KeyboardInterrupt:
                    pass
                good = all([reads(some, numbers + [1]) for some in made])
                good = good and reads(circuit.copy(), numbers) and reads(circuit + pieces[3], numbers + [3])
            elif case == "sum":
                others = []
                total = signalled(lambda: circuit + pieces[7], lambda: others.append(circuit + pieces[5]), 3e-5)
                good = reads(total, numbers + [7]) and all([reads(other, numbers + [5]) for other in others])
            else:
                circuit, numbers = circuit * 3 + pieces[2], numbers * 3 + [2]
                store = store_of(circuit)
                which = rng.randrange(3)
                made = signalled((lambda: circuit.copy(), lambda: circuit + pieces[1], lambda: store.count())[which],
                                 lambda: str(store), 1.5e-4)
                good = which == 2 or reads(made, numbers + [[], [1]][which])
                circuit += pieces[2]
                numbers = numbers + [2]
                good = good and reads(circuit * 2, numbers * 2)
            rounds += 1
            wrong += not (good and reads(circuit, numbers))
            if periodic and (ran[0] or wrong):
                break
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)
    return rounds, ran[0], wrong


if __name__ == "__main__":
    sdim.circuit._SMALL_CALLS = -1          # arrays for small circuits too, also without the extension
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 60.0
    results = {case: run(case, seconds, int(sys.argv[2]) if len(sys.argv) > 2 else 0) for case in CASES}
    for case, (rounds, ran, wrong) in results.items():
        print(f"{case:5} {rounds} rounds, a signal in {ran}, wrong {wrong}")
    sys.exit(any(not rounds or not ran or wrong for rounds, ran, wrong in results.values()))
