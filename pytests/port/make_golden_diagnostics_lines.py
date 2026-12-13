"""
Write the ``[diag]`` lines of the fork (the source of the port) for ``test_diagnostics_monitor.py``.

Run once with the FORK's library on the path (its main checkout, where the host printer still lives in
``time_stepping/_progress_bar.py``), on the CPU:

    JAX_PLATFORMS=cpu PYTHONPATH=<fork checkout> python pytests/port/make_golden_diagnostics_lines.py

Written to ``pytests/port/golden/diagnostics_lines.txt``: the lines of the host printer for
``_diagnostics_line_cases.PRINTER_CASES`` and, for each Sod run of ``SOD_RUNS``, its number of lines and its first
and last lines (each with its line number). Generated 2026-12-13 from fork main 7e6f28aa.
"""

# general
import os
import sys
import tempfile

# numerics
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from _diagnostics_line_cases import PRINTER_CASES, SOD_HEAD, SOD_RUNS, SOD_TAIL  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "diagnostics_lines.txt")


def _lines_of(function):
    """The lines ``function`` appends to a fresh ``ASTRONOMIX_DIAG_LOG``."""
    log_path = os.path.join(tempfile.mkdtemp(), "diag.log")
    os.environ["ASTRONOMIX_DIAG_LOG"] = log_path
    function()
    with open(log_path) as log_file:
        return log_file.read().splitlines()


def main():
    from astronomix.time_stepping import _progress_bar

    if not hasattr(_progress_bar, "_show_diagnostics"):
        raise SystemExit("run this with the fork's library (the printer is in _progress_bar there)")
    from astronomix import SimulationConfig, SimulationParams, get_helper_data, get_registered_variables
    from astronomix import time_integration
    from astronomix.test_setups.hydrodynamics.shock_tube1D import setup_sod_shock_tube

    def printer_lines():
        _progress_bar._last_mass.clear()
        for args, kwargs in PRINTER_CASES:
            _progress_bar._show_diagnostics(*args, **kwargs)

    output = ["## printer"] + _lines_of(printer_lines)

    for name, options in SOD_RUNS.items():
        def sod_run():
            # the fork keeps the previous run's mass: start each run fresh, as the port does
            _progress_bar._last_mass.clear()
            config = SimulationConfig(num_cells=200, monitor_diagnostics=True, **options)
            registered_variables = get_registered_variables(config)
            state, config, params = setup_sod_shock_tube(
                config, registered_variables, SimulationParams(), get_helper_data(config)
            )
            np.asarray(time_integration(state, config, params, registered_variables))

        lines = _lines_of(sod_run)
        kept = sorted(set(range(SOD_HEAD)) | set(range(len(lines) - SOD_TAIL, len(lines))))
        output.append(f"## {name} {len(lines)}")
        output += [f"{index} {lines[index]}" for index in kept]

    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    with open(GOLDEN_PATH, "w") as golden:
        golden.write("\n".join(output) + "\n")
    print(f"wrote {GOLDEN_PATH}")


if __name__ == "__main__":
    main()
