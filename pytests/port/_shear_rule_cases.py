"""
The fixed states and runs of the splitting speed of the shear waves in the positivity-preserving WENO flux
(``FDSolverConfig.weno_positivity_shear_own_speed``, port task PP1).

``make_golden_shear_rule.py`` evaluates them with the fork's main (whose only rule is the own speed) and with clean
upstream (whose only rule is the common speed); ``test_positivity_shear_rule.py`` evaluates them with the port, the
flag on and off, and compares. This module holds only what the three libraries share, as plain NumPy arrays and
numbers (it imports no ``astronomix``).
"""

# numerics
import numpy as np

GAMMA = 5.0 / 3.0

#: The cell size of every state (box extent = cells x cell size) and the grid of the 3D states: a different extent
#: per axis, so that a transposed axis shows.
CELL_SIZE = 1.0 / 16.0
NUM_CELLS = (8, 12, 16)

#: Courant number of the runs and the floors (far below every value here, so they never act).
C_CFL = 0.4
MINIMUM_DENSITY = 1e-10
MINIMUM_PRESSURE = 1e-12

#: The seed of ``adversarial``: a state for which the fork's old limiter fails in several cells.
ADVERSARIAL_SEED = 3


def _positions():
    """The cell centres from the box centre (3D arrays)."""
    axes = [(np.arange(n) + 0.5 - 0.5 * n) * CELL_SIZE for n in NUM_CELLS]
    return np.meshgrid(*axes, indexing="ij")


def smooth_fields():
    """A smooth subsonic flow with shear along every axis: the limiter does not act (theta = 1 everywhere)."""
    x, y, z = [position / (n * CELL_SIZE) for position, n in zip(_positions(), NUM_CELLS)]  # in box lengths
    two_pi = 2.0 * np.pi
    return {
        "density": 1.0 + 0.2 * np.sin(two_pi * x) * np.cos(two_pi * y) + 0.1 * np.sin(two_pi * z),
        "velocity_x": 0.3 * np.sin(two_pi * y) + 0.05,
        "velocity_y": 0.2 * np.cos(two_pi * z) - 0.1 * np.sin(two_pi * x),
        "velocity_z": 0.2 * np.sin(two_pi * x) - 0.05,
        "gas_pressure": 0.6 + 0.05 * np.cos(two_pi * y) * np.cos(two_pi * z),
    }


def strong_fields():
    """
    A flow in which the limiter acts: a cold dense cloud (density contrast 1e3) in a hot Mach-8 wind with a tangential
    velocity jump across the box, a strong blast (pressure ratio 1e4) and a near-vacuum cavity.
    """
    x, y, z = _positions()
    cloud = x**2 + (y + 0.1) ** 2 + (z + 0.2) ** 2 < 0.15**2
    blast = x**2 + (y - 0.2) ** 2 + (z - 0.3) ** 2 < 0.1**2
    cavity = (np.abs(z) < 0.1) & (y > 0.1)
    density = np.where(cloud, 1.0, np.where(cavity, 1e-5, 1e-3))
    return {
        "density": density,
        "velocity_x": np.where(cloud, 0.0, 1.0),
        "velocity_y": np.where(z > 0.0, 0.7, -0.7) * ~cloud,
        "velocity_z": np.where(cavity, np.sign(z) * 0.5, 0.0),
        "gas_pressure": np.where(blast, 0.1, 1e-5),
    }


def adversarial_fields(seed=ADVERSARIAL_SEED, dimensionality=3):
    """
    Independent random cells: densities over five decades, pressures over nine, velocities over four (Mach numbers up
    to 1e4), in blocks of up to four cells, with the pressure at least 1e-9 of the kinetic energy (float64 round-off).
    """
    rng = np.random.default_rng(seed)
    num_cells = NUM_CELLS[:dimensionality]
    block = np.ix_(*[np.arange(n) // int(rng.integers(1, 5)) for n in num_cells])
    density = 10.0 ** rng.uniform(rng.uniform(-5.0, 0.0), 0.0, num_cells)[block]
    pressure = 10.0 ** rng.uniform(-8.0, 1.0, num_cells)[block]
    if rng.random() < 0.5:
        pressure = pressure * density
    speed = 10.0 ** rng.uniform(-2.0, rng.uniform(-1.0, 2.0), num_cells)[block]
    velocities = [rng.normal(size=num_cells)[block] * speed * 10.0 ** rng.uniform(-2.0, 0.5) for _ in num_cells]
    kinetic_energy = 0.5 * density * sum(component**2 for component in velocities)
    fields = {"density": density, "gas_pressure": np.maximum(pressure, 1e-9 * kinetic_energy)}
    fields.update({f"velocity_{name}": component for name, component in zip("xyz", velocities)})
    return fields


FLUX_STATES = {"smooth": smooth_fields, "strong": strong_fields, "adversarial": adversarial_fields}

#: The runs on the 3D states: ``name -> (fields, boundary, dual energy, fixed step, end time)``. The fixed-step runs do
#: one step, the others CFL steps (five to ten) to the end time.
RUNS = {
    f"{state}_{boundary}_{'dual' if dual else 'plain'}_{'step' if fixed else 'run'}": (
        state,
        boundary,
        dual,
        fixed,
        step if fixed else end,
    )
    for state, step, end in (("smooth", 4e-3, 6e-2), ("strong", 2e-4, 5e-3))
    for boundary in ("open", "periodic")
    for dual in (False, True)
    for fixed in (True, False)
}


def conserved(fields):
    """The conserved variables (density, momenta, total energy) of primitive fields, density first, energy last."""
    velocities = [fields[f"velocity_{name}"] for name in "xyz" if f"velocity_{name}" in fields]
    density = fields["density"]
    energy = fields["gas_pressure"] / (GAMMA - 1.0) + 0.5 * density * sum(v**2 for v in velocities)
    return np.stack([density, *(density * v for v in velocities), energy])


def pressure(state):
    """The gas pressure of a conserved state in the layout of ``conserved``."""
    return (GAMMA - 1.0) * (state[-1] - 0.5 * np.sum(state[1:-1] ** 2, axis=0) / state[0])


def splitting_speeds(state):
    """The common splitting speed of the interface at i + 1/2 along every axis: the largest |v_n| + c of the stencil."""
    sound_speed = np.sqrt(GAMMA * pressure(state) / state[0])
    speeds = []
    for axis in range(state.ndim - 1):
        radius = np.abs(state[1 + axis] / state[0]) + sound_speed
        speeds.append(np.max([np.roll(radius, -offset, axis) for offset in range(-2, 4)], axis=0))
    return speeds


def forward_euler(state, fluxes):
    """
    The forward-Euler update of a periodic state from its interface fluxes, every cell with its own time step at the
    limit of the scheme's CFL condition, ``dt / dx sum_axes (alpha_left + alpha_right) = 1``: the largest step for
    which the update is still the convex combination of the positivity proof.
    """
    speed_sum = sum(alpha + np.roll(alpha, 1, axis) for axis, alpha in enumerate(splitting_speeds(state)))
    divergence = sum(flux - np.roll(flux, 1, axis + 1) for axis, flux in enumerate(fluxes))
    return state - divergence / speed_sum
