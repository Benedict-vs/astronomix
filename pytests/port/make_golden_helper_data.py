"""
Write the golden final states of the stellar-wind runs of ``_helper_data_wind_cases.CASES``.

Run once on the code before the sharded helper-data build (port task C4c), on the CPU with four devices:

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
        python pytests/port/make_golden_helper_data.py

The states go to ``pytests/port/golden/helper_data_wind.npz``; ``test_helper_data.py`` compares with them.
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

from _helper_data_wind_cases import CASES, run_case  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "helper_data_wind.npz")


def main():
    """Run every case in 64-bit floats and store the final states."""
    assert jax.device_count() >= 4, "needs four devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)"
    states = {}
    with jax.enable_x64(True):
        for name in CASES:
            states[name] = run_case(name)
            print(f"{name}: shape {states[name].shape}, finite {np.all(np.isfinite(states[name]))}")
    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    np.savez_compressed(GOLDEN_PATH, **states)
    print(f"wrote {GOLDEN_PATH} ({os.path.getsize(GOLDEN_PATH) / 1024:.1f} kB)")


if __name__ == "__main__":
    main()
