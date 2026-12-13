"""
The inputs of the ``[diag]`` line golden (``make_golden_diagnostics_lines.py``, ``test_diagnostics_monitor.py``).

``PRINTER_CASES``: fixed arguments of the host printer ``_show_diagnostics``, called in this order in one process
(the mass change ``dM`` of a line is relative to the previous line with a mass). They cover a 1D and a 3D line, the
percentage, a ghost-cell location, the MHD fields, a NaN line, a line without mass and a line without pressure.

``SOD_RUNS``: the Sod shock tube on 200 cells with the monitor on, without and with the progress bar (which puts
the percentage on the line).
"""

# numerics
import numpy as np

_f = np.float32


def _location(*index):
    return np.array(index, np.int32)


PRINTER_CASES = (
    ((_f(1.5e-3), _f(0.125), _f(0.1), _f(0.547), _f(1.004), False, _f(1.0), _location(95)),
     dict(total_mass=_f(0.56249994))),
    ((_f(2.5e-1), _f(1e-4), _f(1.032e-5), _f(19.27), _f(71.72), False, _f(984.4), _location(491, 633, 1020),
      _f(0.4567)),
     dict(total_mass=_f(1709.9733))),
    ((_f(2.6e-1), _f(1e-4), _f(1.0e-5), _f(19.3), _f(71.8), False, _f(990.0), _location(-2, 0, 1027), _f(0.4612)),
     dict(total_mass=_f(1709.9))),
    ((_f(3e-1), _f(2e-3), _f(4e-4), _f(3.3), _f(12.0), False, _f(50.0), _location(1, 2, 3), _f(0.5)),
     dict(total_mass=_f(1700.0), max_magnetic_field=_f(0.0123), min_plasma_beta=_f(15.7),
          relative_divergence=_f(3.2e-7))),
    ((_f(np.nan), _f(np.nan), _f(np.nan), _f(np.inf), _f(np.nan), True, _f(np.nan), _location(0, 0, 0),
      _f(np.nan)),
     dict(total_mass=_f(np.nan), max_magnetic_field=_f(np.nan), min_plasma_beta=_f(np.nan),
          relative_divergence=_f(np.nan))),
    ((_f(1.0), _f(0.5), _f(0.25), _f(1.0), _f(0.5), False, _f(2.0), _location(7), _f(1.3)),
     dict()),
    ((_f(0.1), _f(0.5), _f(np.nan), _f(1.0), _f(np.nan), False, _f(2.0), _location(3, 4)),
     dict(total_mass=_f(1.0))),
)

#: name -> keyword arguments of ``SimulationConfig`` besides ``num_cells=200, monitor_diagnostics=True``
SOD_RUNS = {
    "sod_monitor": dict(progress_bar=False),
    "sod_monitor_progress": dict(progress_bar=True),
}

#: Lines of each Sod run kept in the golden file: the first ``SOD_HEAD`` and the last ``SOD_TAIL``.
SOD_HEAD = 12
SOD_TAIL = 3
