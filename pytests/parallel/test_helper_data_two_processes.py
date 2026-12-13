"""
The sharded helper-data build on two processes (port task C4c, ``port/PORT_SPEC.md`` D8 item F8).

The reference is built here, in one process on two of the four CPU devices, with the same mesh layouts and written
to an npz file; ``run_helper_data_2proc.sh`` then builds the same helper data on two processes with one CPU device
each (gloo collectives), and ``_helper_data_two_processes.py`` checks on process 0 that the fields gathered with
``process_allgather`` equal the reference bit for bit and the eager build (to 8 ulp for ``r``), and that every process
holds only its own shards.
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

# numerics
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _helper_data_two_processes  # noqa: E402


@pytest.mark.slow
@pytest.mark.devices(2)
def test_two_processes_build_the_single_process_helper_data(tmp_path):
    with jax.enable_x64(False):
        reference = _helper_data_two_processes.build_all(jax.devices()[:2])
    reference_path = tmp_path / "reference.npz"
    np.savez(reference_path, **reference)

    environment = dict(os.environ)
    # the processes import the astronomix of this checkout, like this process
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(HERE.parents[1])] + [p for p in environment.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    environment["PYTHON"] = sys.executable
    result = subprocess.run(
        ["bash", str(HERE / "run_helper_data_2proc.sh"), str(tmp_path / "helper_data"), str(reference_path)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert result.returncode == 0, result.stdout[-4000:] + result.stderr[-4000:]
    assert "PASS: all checks" in result.stdout
