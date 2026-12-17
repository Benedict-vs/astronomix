"""
The per-step diagnostics monitor (``SimulationConfig.monitor_diagnostics``) and its interval
(``monitor_diagnostics_interval``) on the 1D Sod shock tube (fork feature, ``port/PORT_SPEC.md`` decision D10).

The monitor only reads the state: the final states with the monitor off, on every step and on every 4th step are
bit-identical. The ``$ASTRONOMIX_DIAG_LOG`` file holds one ``[diag]`` line per step, a quarter of them (rounded
down) with the interval 4, and none with the monitor off. Each run starts a new mass change (its first line reads
``dM=n/a``).

    JAX_PLATFORMS=cpu python -m pytest pytests/hydrodynamics/test_diagnostics_interval.py
"""

# numerics
import numpy as np

# astronomix containers
from astronomix import (
    SimulationConfig,
    SimulationParams,
)

# astronomix functions
from astronomix import (
    get_helper_data,
    get_registered_variables,
    time_integration,
)
from astronomix.test_setups.hydrodynamics.shock_tube1D import setup_sod_shock_tube

INTERVAL = 4


def _sod_run(log_path, monitor, interval=1):
    """The Sod shock tube on 200 cells; returns the final state and the lines of the diagnostics log."""
    config = SimulationConfig(
        num_cells=200,
        monitor_diagnostics=monitor,
        monitor_diagnostics_interval=interval,
    )
    registered_variables = get_registered_variables(config)
    state, config, params = setup_sod_shock_tube(
        config, registered_variables, SimulationParams(), get_helper_data(config)
    )
    final_state = np.asarray(time_integration(state, config, params, registered_variables))
    lines = log_path.read_text().splitlines() if log_path.exists() else []
    return final_state, lines


def test_diagnostics_interval(tmp_path, monkeypatch):
    results = {}
    for name, monitor, interval in (("off", False, 1), ("every", True, 1), ("interval", True, INTERVAL)):
        log_path = tmp_path / f"diag_{name}.log"
        monkeypatch.setenv("ASTRONOMIX_DIAG_LOG", str(log_path))
        results[name] = _sod_run(log_path, monitor, interval)

    for name in ("every", "interval"):
        np.testing.assert_array_equal(results[name][0], results["off"][0])

    assert results["off"][1] == []
    every, interval = results["every"][1], results["interval"][1]
    assert len(every) > 100  # one line per step
    assert all(line.startswith("[diag] t=") for line in every + interval)
    # each run starts a new mass change: its first line reads dM=n/a (not the change since the previous run)
    assert every[0].endswith("dM=n/a") and interval[0].endswith("dM=n/a")
    assert len(interval) == len(every) // INTERVAL
    # the interval run reports steps 4, 8, ...: the same times as those lines of the every-step run
    times = [line.split()[1] for line in every]
    assert [line.split()[1] for line in interval] == times[INTERVAL - 1::INTERVAL][: len(interval)]
