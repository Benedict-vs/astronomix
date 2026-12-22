"""
The fixed states and runs of the PPM corrector of the VL2 scheme (fork feature F12, ``port/PORT_SPEC.md`` task FV3).

``make_golden_vl2_ppm.py`` evaluates them with the fork's library (its old configuration API, ``limiter=PPM``) and
stores the results; ``test_vl2_ppm.py`` evaluates them with the port (``reconstruction=PIECEWISE_PARABOLIC``) and
compares. This module holds only what both APIs share, as plain NumPy arrays and numbers (it imports no
``astronomix``, so that it serves both libraries).

The face-value states are five rows on a 12 x 10 x 14 grid (a different extent per axis, so that a transposed axis
shows), each row a different kind of profile along all three axes: smooth waves, jumps with plateaus next to them
(the limiter's extremum test is the exact sign of a product there), local extrema (on a cell, between two cells,
single-cell spikes, a sawtooth), linear and constant profiles whose parabola curvature is at the round-off level (the
``1e-12`` thresholds) and smooth extrema of amplitude ``1e-11`` (where those thresholds decide), and near-vacuum
values down to ``1e-14`` next to order-one values.

The runs are the problem of ``_vl2_gravity_cases.py`` (a static external potential with the cell-centred
``SIMPLE_SOURCE`` coupling, open boundaries) in the settings of the CGOLS finite-volume runs, with PPM, and the same
with the outflow-only diode boundaries.
"""

# numerics
import numpy as np

#: The grid of the face-value states (cells per axis).
FACE_GRID = (12, 10, 14)


def _coordinates():
    """The cell indices along every axis (3D arrays) and the normalised positions ``(i + 1/2) / n``."""
    indices = np.meshgrid(*[np.arange(n) for n in FACE_GRID], indexing="ij")
    positions = [(index + 0.5) / n for index, n in zip(indices, FACE_GRID)]
    return indices, positions


def face_value_states():
    """
    The fixed primitive-like states of the face-value comparison (float64, five rows each).

    Returns:
        A dict ``name -> (5, *FACE_GRID)`` array.
    """
    (i, j, k), (x, y, z) = _coordinates()
    rng = np.random.default_rng(1234)
    states = {}

    states["smooth"] = np.stack(
        [
            1.0 + 0.3 * np.sin(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y) + 0.2 * np.sin(4.0 * np.pi * z),
            0.5 * np.cos(2.0 * np.pi * (x + y + z)),
            np.exp(-((x - 0.4) ** 2 + (y - 0.55) ** 2 + (z - 0.45) ** 2) / 0.05),
            2.0 + x * y - 0.7 * z**2,
            1.0
            + 0.1 * np.sin(6.0 * np.pi * x + 1.0)
            + 0.1 * np.sin(6.0 * np.pi * y + 2.0)
            + 0.1 * np.sin(6.0 * np.pi * z),
        ]
    )

    # Jumps along each axis with plateaus of equal cells next to them, a jump of 1e3, and two jumps one cell apart.
    step_x = np.where(i < 5, 1.0, 0.125)
    step_y = np.where(j < 4, 1e3, 1.0)
    step_z = np.where(k < 7, 0.1, 1.0)
    states["discontinuous"] = np.stack(
        [
            step_x * step_z,
            step_y + step_x,
            np.where((i == 6) | (j == 3) | (k == 9), 5.0, 1.0),
            np.where(i < 6, 2.0, 1.0) + np.where(i < 7, 0.0, 3.0) + 0.0 * j,
            step_x * (1.0 + 0.2 * np.sin(2.0 * np.pi * y)) + np.where(k % 7 < 3, 0.5, 0.0),
        ]
    )

    # Extrema on a cell (symmetric neighbours), between cells, single-cell spikes and dips, a sawtooth, a kink.
    states["extrema"] = np.stack(
        [
            1.0 + np.cos(2.0 * np.pi * (i - 5) / FACE_GRID[0]) * np.cos(2.0 * np.pi * (k - 6) / FACE_GRID[2]),
            1.0 + np.cos(2.0 * np.pi * (j - 4.5) / FACE_GRID[1]) + 0.0 * i,
            np.where((i + j + k) % 5 == 0, 2.0, 1.0) - np.where((i * j + k) % 7 == 3, 0.5, 0.0),
            np.where((i + k) % 2 == 0, 1.0, -1.0) * (1.0 + 0.1 * j),
            np.abs(i - 5.5) + np.abs(j - 4.0) + np.abs(k - 7.0),
        ]
    )

    # Round-off level curvatures and near-vacuum values.
    states["near_vacuum"] = np.stack(
        [
            np.where(i < 6, 1.0, 1e-12) * np.where(k < 4, 1.0, 1e-2),
            1e-14 + 1e-14 * rng.uniform(size=FACE_GRID),
            1.0 + 1e-3 * i + 2e-3 * j - 1e-3 * k,
            1.0 + 1e-14 * rng.uniform(-1.0, 1.0, size=FACE_GRID),
            np.where((j > 2) & (j < 7), 1e-10 * (1.0 + x), 1.0 + y) + 1e-13 * k,
        ]
    )

    # Smooth extrema whose parabola curvature lies between 1e-12 and 1e-10 of the stencil's largest value, where the
    # round-off threshold of the limiter decides (amplitudes of 1e-11 on order-one and on 1e-3 values).
    states["roundoff_extrema"] = np.stack(
        [
            1.0 + 2e-11 * np.cos(2.0 * np.pi * (i - 5) / FACE_GRID[0]) + 0.0 * j,
            1.0 + 3e-11 * np.cos(2.0 * np.pi * (j - 4) / FACE_GRID[1]) + 0.0 * k,
            1.0 - 2e-11 * np.cos(2.0 * np.pi * (k - 6) / FACE_GRID[2]) + 0.0 * i,
            1e-3 * (1.0 + 4e-11 * np.cos(2.0 * np.pi * (i + j + k) / 12.0)),
            1.0 + 1e-11 * (np.sin(2.0 * np.pi * x) + np.sin(2.0 * np.pi * y) + np.sin(2.0 * np.pi * z)),
        ]
    )

    # Noise: every branch of the limiter in arbitrary combinations.
    states["noise"] = np.stack([rng.uniform(0.1, 2.0, size=FACE_GRID) for _ in range(5)])
    return states


#: The runs: (fixed time step, boundary) with boundary ``"open"`` or ``"diode"``. A fixed-step run is one step of
#: ``FIXED_STEP`` of ``_vl2_gravity_cases``; the others run CFL steps to its ``ADAPTIVE_END_TIME``.
RUNS = {
    "fixed_step": (True, "open"),
    "adaptive": (False, "open"),
    "adaptive_diode": (False, "diode"),
}


def run_settings(name, cases):
    """``(fixed_timestep, end_time, boundary)`` of a run, with the times of ``cases`` (``_vl2_gravity_cases``)."""
    fixed_timestep, boundary = RUNS[name]
    end_time = cases.FIXED_STEP if fixed_timestep else cases.ADAPTIVE_END_TIME
    return fixed_timestep, end_time, boundary


#: The adiabatic index and the floors of the strong states.
STRONG_GAMMA = 5.0 / 3.0
STRONG_DENSITY_FLOOR = 1e-9
STRONG_PRESSURE_FLOOR = 1e-12


def strong_states(num_cells):
    """
    States on which the parabolic face values overshoot to negative pressures, so that the first-order flux
    correction replaces faces whose high-order flux is not a number: cold noise (Mach numbers of 1e4, density
    contrasts of e^3), jumps of 1e3 in density and 1e5 in pressure with supersonic shear, a dense ball in a near
    vacuum of 1e-8 that streams outwards, and eight streams that leave the box centre at Mach 500.

    Args:
        num_cells: The cells per axis (3D).

    Returns:
        A dict ``name -> (density, velocity (3 components), pressure)`` and a time step of a fifth of a cell per
        crossing time of the fastest signal per name (cell size 1/16), as a dict ``name -> float``.
    """
    rng = np.random.default_rng(3)
    x, y, z = np.meshgrid(*[(np.arange(n) + 0.5) / n for n in num_cells], indexing="ij")
    radius_squared = (x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2
    ones = np.ones(num_cells)
    ball = np.where(radius_squared < 0.06, 1.0, 1e-8)
    states = {
        "cold": (
            np.exp(3.0 * rng.normal(size=num_cells)),
            [10.0 * rng.normal(size=num_cells) for _ in range(3)],
            1e-7 * np.exp(rng.normal(size=num_cells)),
        ),
        "jumps": (
            np.where(x < 0.5, 1.0, 1e-3),
            [
                np.where(y < 0.5, 2.0, -2.0),
                np.where(z < 0.4, 1.0, -1.0),
                np.where((x - 0.5) ** 2 + (z - 0.5) ** 2 < 0.05, 8.0, 0.0),
            ],
            np.where(radius_squared < 0.04, 1e3, 1e-2),
        ),
        "vacuum": (
            ball,
            [100.0 * (x - 0.5), 100.0 * (y - 0.5), 100.0 * (z - 0.5)],
            np.where(ball > 0.5, 1.0, 1e-10),
        ),
        "rarefaction": (
            ones,
            [np.where(position < 0.5, -20.0, 20.0) for position in (x, y, z)],
            1e-3 * ones,
        ),
    }
    time_steps = {}
    for name, (density, velocity, pressure) in states.items():
        signal_speed = np.max(np.abs(velocity)) + np.sqrt(STRONG_GAMMA * np.max(pressure / density))
        time_steps[name] = float(0.2 / 16.0 / signal_speed)
    return states, time_steps
