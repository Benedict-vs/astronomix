"""
The test problem of the VL2 scheme with a static external potential and the cell-centred ``SIMPLE_SOURCE``
coupling (``port/PORT_SPEC.md`` D6, task FV1).

The fork's CGOLS finite-volume runs couple a static external potential to the VL2 stages through the cell-centred
source ``rho a`` / ``rho v . a``, added after each stage at the stage's initial state. The port keeps that coupling
as an explicit choice. ``make_golden_vl2_simple_gravity.py`` runs this problem with the fork's library (its old
configuration API) and stores the final states; ``test_vl2_simple_gravity.py`` runs it with the port and compares.

This module holds only what both APIs share: the grid, the initial fields and the run parameters, as plain NumPy
arrays and numbers (it imports no ``astronomix``, so that it serves both libraries).

The box is 16 x 16 x 32 cells of size 1/32 with open boundaries; the potential is a softened point mass off the box
centre plus a weak linear term; the gas carries a density bump, an overpressured blob (shocks, the first-order flux
correction may act) and a shear flow in all three directions.
"""

# numerics
import numpy as np

#: Cells per axis and the box extent (cubic cells of size 1/32).
NUM_CELLS = (16, 16, 32)
BOX_SIZE = (0.5, 0.5, 1.0)

#: Adiabatic index, CFL number and the hard floors (the hard floor is the per-step positivity mode of CGOLS FV).
GAMMA = 5.0 / 3.0
C_CFL = 0.4
MINIMUM_DENSITY = 1e-4
MINIMUM_PRESSURE = 1e-5

#: The one fixed step of the ``fixed_step`` case.
FIXED_STEP = 2e-3

#: The end time of the ``adaptive`` case (a few CFL steps).
ADAPTIVE_END_TIME = 1.5e-2

#: The point mass and softening length of the potential, and the slope of its linear term.
POINT_MASS = 0.5
SOFTENING = 0.2
LINEAR_SLOPE = 0.3


def cell_centres():
    """The cell centres ``x, y, z`` (3D arrays) with the origin at the box centre."""
    axes = [
        (np.arange(num_cells) + 0.5) * extent / num_cells - 0.5 * extent
        for num_cells, extent in zip(NUM_CELLS, BOX_SIZE)
    ]
    return np.meshgrid(*axes, indexing="ij")


def initial_fields():
    """
    The initial primitive fields and the external potential, float64 on the bare grid.

    Returns:
        A dict with ``density``, ``velocity_x``, ``velocity_y``, ``velocity_z``, ``gas_pressure`` and
        ``potential``.
    """
    x, y, z = cell_centres()
    # The point mass sits off the box centre, so no symmetry hides an index error.
    radius = np.sqrt((x - 0.03) ** 2 + (y + 0.02) ** 2 + (z - 0.05) ** 2)
    potential = -POINT_MASS / np.sqrt(radius**2 + SOFTENING**2) + LINEAR_SLOPE * z

    density = 1.0 + 0.5 * np.exp(-((radius / 0.12) ** 2)) + 0.1 * np.sin(2.0 * np.pi * z) * np.cos(4.0 * np.pi * x)
    blob = np.sqrt((x + 0.08) ** 2 + (y - 0.06) ** 2 + (z + 0.2) ** 2)
    gas_pressure = 1.0 + 0.2 * np.cos(2.0 * np.pi * y / BOX_SIZE[1]) + 4.0 * np.exp(-((blob / 0.06) ** 2))
    velocity_x = 0.3 * np.sin(2.0 * np.pi * y / BOX_SIZE[1])
    velocity_y = 0.2 * np.cos(2.0 * np.pi * z)
    velocity_z = 0.4 * np.tanh(x / 0.05) - 0.1
    return {
        "density": density,
        "velocity_x": velocity_x,
        "velocity_y": velocity_y,
        "velocity_z": velocity_z,
        "gas_pressure": gas_pressure,
        "potential": potential,
    }


#: The stored cases: (fixed time step, end time). ``fixed_step`` is one step of ``FIXED_STEP``; ``adaptive`` runs
#: CFL steps to ``ADAPTIVE_END_TIME``.
CASES = {
    "fixed_step": (True, FIXED_STEP),
    "adaptive": (False, ADAPTIVE_END_TIME),
}
