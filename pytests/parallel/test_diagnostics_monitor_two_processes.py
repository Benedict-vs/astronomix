"""
The diagnostics monitor on two JAX processes (``_diagnostics_monitor_2proc.py``, gloo collectives; marked ``slow``):
the ``[diag]`` lines appear on process 0 only, one per step of a run split over the two processes, and the shared
``$ASTRONOMIX_DIAG_LOG`` file holds each line once.

    JAX_PLATFORMS=cpu python -m pytest -m slow pytests/parallel/test_diagnostics_monitor_two_processes.py
"""

# general
import sys
from pathlib import Path

# testing
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import _diagnostics_monitor_2proc as two_processes  # noqa: E402


@pytest.mark.slow
def test_two_processes(tmp_path):
    workdir = tmp_path / "work"
    codes, logs, timed_out = two_processes.launch(workdir, timeout=300)
    details = "\n".join(f"--- process {i} (exit {c}) ---\n{log[-4000:]}" for i, (c, log) in enumerate(zip(codes, logs)))
    assert not timed_out, details
    assert codes == [0, 0], details
    assert all(two_processes.results(log)["final_finite"] for log in logs), details

    # the printer called directly: process 0 prints both lines and logs them once, process 1 nothing
    direct = [two_processes.between(log, "direct") for log in logs]
    assert direct[0].count("[diag]") == 2 and "<-- NaN/inf!" in direct[0], details
    assert direct[1].strip() == "", details
    assert len((workdir / "shared" / "direct.log").read_text().splitlines()) == 2

    # the run: one line per step on process 0, none on process 1, each line once in the shared log
    run = [two_processes.between(log, "run") for log in logs]
    lines = [line for line in run[0].splitlines() if line.startswith("[diag]")]
    assert len(lines) == two_processes.NUM_STEPS, details
    assert "[diag]" not in run[1], details
    logged = (workdir / "shared" / "run.log").read_text().splitlines()
    assert logged == lines
    assert all("mass=" in line and "@(" in line for line in logged)
