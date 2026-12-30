# SDIM sampling controls

The [first-call study](first-nine/README.md) follows nine slow warm samples from a previous adaptive sweep. It measures the first two 16-shot calls and the sustained rate separately. The two runs use the same simulator builds and differ in how Python bytecode was prepared.

## Verification

Run `python3 -IB verify.py` from this directory with Python 3.11 or later. The script checks the trial order, batch choices and timings, regenerates the summary tables in memory, compares them to the supplied CSV files and checks every listed file digest. It uses the standard library and performs no simulation.

The tables retain elapsed times and the settings needed to interpret them. The checksums cover only these tables, notes and verification code. The export omits system identifiers, simulated outputs and output fingerprints. It supports timing analysis. Independent validation of sampled values requires the original research logs.

These measurements cover SDIM against its own prior revision. They cannot establish a speed ranking against another simulator.
