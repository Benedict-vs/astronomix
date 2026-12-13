"""
Write the golden final states of the default-configuration runs (``_golden_cases.CASES``).

Run once on the untouched upstream library (``4e18d3a``), on the CPU:

    JAX_PLATFORMS=cpu python pytests/port/make_golden_defaults.py

The states go to ``pytests/port/golden/default_runs.npz``; ``test_golden_defaults.py`` compares with them.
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
