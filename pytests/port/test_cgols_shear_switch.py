"""
The driver switch ``CGOLS_PP_SHEAR`` of ``pytests/self_gravity/cgols/cgols.py`` (port task PP1): ``own`` reaches the
finalized configuration as ``FDSolverConfig.weno_positivity_shear_own_speed`` and the log, the default and ``common``
keep upstream's rule, and combinations without that flux (no positivity-preserving WENO, the finite-volume solver,
MHD, an unknown value) stop at the import of the driver.

Each case imports the driver in a process of its own (it reads its switches at import) through a symlink in a scratch
folder, as ``port_smoke.sh`` does, so that nothing is written into the checkout. No run starts.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_cgols_shear_switch.py
"""

# general
import os
import subprocess
import sys

# testing
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CGOLS = os.path.join(_REPO, "pytests", "self_gravity", "cgols")

#: Imports the driver, finalizes its configuration and prints the setting of the shear waves and the ghost layer.
_CHILD = """
import sys
sys.path.insert(0, sys.argv[1])
import cgols
config, registered_variables = cgols.build_config()
cells = (config.num_cells.x, config.num_cells.y, config.num_cells.z)
config = cgols.finalize_cgols_config(config, (registered_variables.num_vars,) + cells)
print("RESULT", getattr(config.solver_config, "weno_positivity_shear_own_speed", None), config.num_ghost_cells)
"""


def _import_driver(folder, **switches):
    """The finished process that imported the driver with the given ``CGOLS_*`` switches at 32 x 32 x 64 cells."""
    os.symlink(os.path.join(_CGOLS, "cgols.py"), folder / "cgols.py")
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith(("CGOLS_", "SLURM_", "ASTRONOMIX_"))
    }
    environment.update(
        JAX_PLATFORMS="cpu",
        CUDA_VISIBLE_DEVICES="",
        XLA_FLAGS="",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join([_REPO, os.path.join(_CGOLS, "gpuq", "autocvd_shim")]),
        CGOLS_PALLAS_INTERPRET="1",
        CGOLS_DISTRIBUTED="0",
        CGOLS_DIM="32",
        CGOLS_RUN_TAG="_portshearswitch",
        **switches,
    )
    return subprocess.run(
        [sys.executable, "-c", _CHILD, str(folder)],
        env=environment,
        cwd=folder,
        capture_output=True,
        text=True,
        timeout=900,
    )


@pytest.mark.parametrize(
    "switches, own_speed, logged",
    [
        ({}, False, "CGOLS_PP_SHEAR=common: shear waves split with the common speed"),
        ({"CGOLS_PP_SHEAR": "common"}, False, "CGOLS_PP_SHEAR=common: shear waves split with the common speed"),
        ({"CGOLS_PP_SHEAR": "own"}, True, "CGOLS_PP_SHEAR=own: shear waves split with their own speed"),
    ],
    ids=["default", "common", "own"],
)
def test_switch_reaches_the_configuration_and_the_log(switches, own_speed, logged, tmp_path):
    """The finalized configuration holds the rule, with the ghost layer of the fork, and the log names it."""
    process = _import_driver(tmp_path, **switches)
    assert process.returncode == 0, process.stderr[-2000:]
    assert f"RESULT {own_speed} 4" in process.stdout
    assert logged in process.stdout


@pytest.mark.parametrize(
    "switches, message",
    [
        ({"CGOLS_PP_WENO": "0"}, "requires CGOLS_PP_WENO=1"),
        ({"CGOLS_SOLVER": "fv"}, "requires CGOLS_SOLVER=fd and CGOLS_MHD=0"),
        ({"CGOLS_MHD": "1"}, "requires CGOLS_SOLVER=fd and CGOLS_MHD=0"),
        ({"CGOLS_PP_SHEAR": "1"}, "CGOLS_PP_SHEAR must be 'common' or 'own'"),
    ],
    ids=["without_pp_weno", "fv", "mhd", "unknown_value"],
)
def test_invalid_combinations_stop_the_driver(switches, message, tmp_path):
    """The driver refuses the switch where the rule does not exist."""
    process = _import_driver(tmp_path, **{"CGOLS_PP_SHEAR": "own", **switches})
    assert process.returncode != 0 and "RESULT" not in process.stdout
    assert message in process.stderr
