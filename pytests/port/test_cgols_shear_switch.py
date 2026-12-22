"""
The driver switch ``CGOLS_PP_SHEAR`` of ``pytests/self_gravity/cgols/cgols.py`` (port task PP1): ``own`` reaches the
finalized configuration as ``FDSolverConfig.weno_positivity_shear_own_speed`` and the log, the default and ``common``
keep upstream's rule, and combinations without that flux (no positivity-preserving WENO, the finite-volume solver,
MHD, an unknown value) or without its net (no dual energy) stop at the import of the driver. The rule and the other
numerics of a run are recorded beside its checkpoints and compared at a restart.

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


#: Records three legs in one checkpoint directory (a cold start, a second leg from step 3, a cold start again) and
#: restarts from their steps, with the numerics of this process and with other ones.
_CHILD_RECORD = """
import os, sys
sys.path.insert(0, sys.argv[1])
import cgols

def restart(step):
    try:
        cgols._check_restart_numerics(directory, step)
        print("continued", step)
    except SystemExit as stop:
        print("stopped", step, stop)

directory = os.path.join(sys.argv[1], "checkpoints", "")
os.makedirs(directory)
print("LEGS none")
restart(1)
cgols._record_numerics(directory)
print("LEGS one")
restart(2)
os.makedirs(directory + "2")
numerics = dict(cgols.NUMERICS)
cgols.NUMERICS.update(CGOLS_PP_SHEAR="common", CGOLS_CFL=0.3)
restart(2)
os.environ["CGOLS_RESTART_CHANGE_NUMERICS"] = "1"
restart(2)
del os.environ["CGOLS_RESTART_CHANGE_NUMERICS"]
cgols._record_numerics(directory)
print("LEGS two")
restart(3)
restart(2)
cgols.NUMERICS.update(numerics)
restart(3)
os.rmdir(directory + "2")
cgols._record_numerics(directory)
print("LEGS new", list(cgols._recorded_numerics(directory)[1]), os.listdir(directory))
restart(3)
"""


def _import_driver(folder, child=_CHILD, **switches):
    """The finished process that ran ``child`` with the given ``CGOLS_*`` switches at 32 x 32 x 64 cells."""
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
        [sys.executable, "-c", child, str(folder)],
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
        ({"CGOLS_DUAL_ENERGY": "0"}, "requires CGOLS_DUAL_ENERGY=1"),
        ({"CGOLS_SOLVER": "fv"}, "requires CGOLS_SOLVER=fd and CGOLS_MHD=0"),
        ({"CGOLS_MHD": "1"}, "requires CGOLS_SOLVER=fd and CGOLS_MHD=0"),
        ({"CGOLS_PP_SHEAR": "1"}, "CGOLS_PP_SHEAR must be 'common' or 'own'"),
    ],
    ids=["without_pp_weno", "without_dual_energy", "fv", "mhd", "unknown_value"],
)
def test_invalid_combinations_stop_the_driver(switches, message, tmp_path):
    """The driver refuses the switch where the rule does not exist or nothing catches its failures."""
    process = _import_driver(tmp_path, **{"CGOLS_PP_SHEAR": "own", **switches})
    assert process.returncode != 0 and "RESULT" not in process.stdout
    assert message in process.stderr


def test_restart_compares_the_recorded_numerics(tmp_path):
    """
    A restart stops when the leg that wrote its checkpoint ran with other numerics, unless told to change them; a
    checkpoint without a record is continued with a warning; the record keeps the legs of a tag apart, a cold start
    begins a new one, and nothing is added to the checkpoint directory.
    """
    process = _import_driver(tmp_path, _CHILD_RECORD, CGOLS_PP_SHEAR="own")
    assert process.returncode == 0, process.stderr[-2000:]
    none, one, two, new = process.stdout.split("LEGS ")[1:]
    assert "WARNING: no record of the numerics of checkpoint 1" in none and "continued 1" in none
    lines = one.splitlines()
    assert lines[1] == "continued 2"
    assert lines[2].startswith("stopped 2") and "CGOLS_RESTART_CHANGE_NUMERICS=1" in lines[2]
    assert "CGOLS_CFL 0.9 -> 0.3, CGOLS_PP_SHEAR 'own' -> 'common'" in lines[2]
    assert lines[3].startswith("WARNING: continuing checkpoint 2 with other numerics") and lines[4] == "continued 2"
    lines = two.splitlines()
    assert lines[1] == "continued 3" and lines[2].startswith("stopped 2") and lines[3].startswith("stopped 3")
    assert new.splitlines() == ["new [1] []", "continued 3"]
