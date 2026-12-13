"""
Pin test of the disk checkpoints (``snapshot_storage_mode=TO_DISK``, Orbax) on a state split along x.

A 3D finite-difference hydro run in 4 checkpointed segments, restarted from the checkpoint of segment 2 into a copy
of the directory and into the directory itself, ends bit for bit where the uninterrupted run ends; the restored
checkpoints equal the saved ones and keep their per-device shards (see ``_orbax_round_trip.py``). Here on the four
CPU devices of one process (float32, periodic, 16^3 in the default suite; float64, open, 32^3 marked ``slow``); the
second test, also ``slow``, runs the same checks on two processes with one CPU device each
(``run_orbax_round_trip_2proc.sh``, gloo collectives).
"""

# general
import os
import subprocess
import sys
from pathlib import Path

# testing
import pytest

# jax
import jax

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _orbax_round_trip  # noqa: E402

def failed_checks(checks):
    return [f"{name}: {detail}" for name, passed, detail in checks if passed is False]


@pytest.mark.devices(4)
@pytest.mark.parametrize(
    "double_precision, open_boundaries, cells",
    [
        (False, False, 16),
        pytest.param(True, True, 32, marks=pytest.mark.slow),
    ],
    ids=["float32-periodic-16", "float64-open-32"],
)
def test_restart_from_the_middle_checkpoint_is_bit_identical(tmp_path, double_precision, open_boundaries, cells):
    with jax.enable_x64(double_precision):
        checks = _orbax_round_trip.round_trip(
            tmp_path / "round_trip",
            cells=cells,
            open_boundaries=open_boundaries,
            sharding=_orbax_round_trip.state_sharding(jax.devices()[:4]),
        )
    assert len(checks) > 20
    assert not failed_checks(checks)


@pytest.mark.slow
def test_two_processes(tmp_path):
    environment = dict(os.environ)
    # the processes import the astronomix of this checkout, like this process
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(HERE.parents[1])] + [p for p in environment.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    environment["PYTHON"] = sys.executable
    environment.setdefault("TIMEOUT", "300")
    result = subprocess.run(
        ["bash", str(HERE / "run_orbax_round_trip_2proc.sh"), str(tmp_path / "round_trip"), "--dp", "--open"],
        env=environment,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "PASS: all checks" in result.stdout
