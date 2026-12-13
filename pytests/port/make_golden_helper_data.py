"""
Write the golden final states of the stellar-wind runs of ``_helper_data_wind_cases.CASES``.

The references come from the helper data before the sharded build (port task C4c), i.e. the file
``astronomix/data_classes/simulation_helper_data.py`` of commit ``8632f4e3``. Extract it and pass it in; the time
integrator then calls its ``get_helper_data`` (everything else is the code of this checkout, which C4c does not
change). On the CPU with four devices:

    git show 8632f4e3:astronomix/data_classes/simulation_helper_data.py > /some/dir/base_helper_data.py
    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4 \
        python pytests/port/make_golden_helper_data.py /some/dir/base_helper_data.py

Every case is stored as a plain call (key ``name``) and, for the cases on a mesh, with ``time_integration`` inside
an outer ``jax.jit`` (key ``name/outer_jit``). The states go to ``pytests/port/golden/helper_data_wind.npz``;
``test_helper_data.py`` compares with them.
"""

# general
import importlib.util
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


def use_helper_data_module(path):
    """Let the time integrator build its helper data with the ``get_helper_data`` of the file ``path``."""
    spec = importlib.util.spec_from_file_location("base_simulation_helper_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    import astronomix.time_stepping.time_integration  # noqa: F401

    sys.modules["astronomix.time_stepping.time_integration"].get_helper_data = module.get_helper_data


def main(base_module_path):
    """Run every case in 64-bit floats and store the final states."""
    assert jax.device_count() >= 4, "needs four devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)"
    use_helper_data_module(base_module_path)
    states = {}
    with jax.enable_x64(True):
        for name, (_, layout) in CASES.items():
            states[name] = run_case(name)
            print(f"{name}: shape {states[name].shape}, finite {np.all(np.isfinite(states[name]))}")
            if layout is not None:
                states[f"{name}/outer_jit"] = run_case(name, outer_jit=True)
                print(f"{name}/outer_jit: finite {np.all(np.isfinite(states[f'{name}/outer_jit']))}")
    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    np.savez_compressed(GOLDEN_PATH, **states)
    print(f"wrote {GOLDEN_PATH} ({os.path.getsize(GOLDEN_PATH) / 1024:.1f} kB)")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} BASE_SIMULATION_HELPER_DATA.py")
    main(sys.argv[1])
