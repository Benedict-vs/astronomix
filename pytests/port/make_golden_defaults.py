"""
Write the golden final states of the default-configuration runs (``_golden_cases.CASES``).

Run once on the untouched upstream library of the port's base (now ``f5639bd4``), on the CPU, in a separate
process with a clean checkout of that commit first on the path (the states are written next to this script, so run
a copy of it and of ``_golden_cases.py`` from a scratch directory and copy the file over):

    git worktree add --detach <ref> f5639bd4
    cp pytests/port/make_golden_defaults.py pytests/port/_golden_cases.py <scratch>/
    cd <scratch> && JAX_PLATFORMS=cpu PYTHONPATH=<ref> python make_golden_defaults.py
    cp <scratch>/golden/default_runs.npz pytests/port/golden/

The states go to ``golden/default_runs.npz`` next to the script; ``test_golden_defaults.py`` compares with them.
The file in the repository was written from upstream ``f5639bd4`` (port task UP1). Against the former references
from ``4e18d3a`` only the 2D MHD case changed (upstream's masked periodic ghost fills, ``0c434c18``: 1.8e-12 of the
largest value in float64); the other three are bit-identical between the two upstream commits.
"""

# general
import os
import sys

# jax
import jax

# numerics
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _golden_cases import CASES  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "default_runs.npz")


def main():
    """Run every case in 64-bit floats and store the final states."""
    states = {}
    with jax.enable_x64(True):
        for name, run in CASES.items():
            states[name] = run()
            print(f"{name}: shape {states[name].shape}, finite {np.all(np.isfinite(states[name]))}")
    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    np.savez_compressed(GOLDEN_PATH, **states)
    print(f"wrote {GOLDEN_PATH} ({os.path.getsize(GOLDEN_PATH) / 1024:.1f} kB)")


if __name__ == "__main__":
    main()
