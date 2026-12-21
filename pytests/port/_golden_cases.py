"""
Small default-configuration runs whose final states are stored as golden references.

The port adds hook points to the time step (``params.step_start_time``, the post-step updates, the source time-step
limits, the prepared step params). With none of the fork's options set these hooks must not change the traced
program, so the final states of these runs must stay bit-identical to the ones of upstream ``f5639bd4`` (the port's
base since task UP1; before that ``4e18d3a``).
``make_golden_defaults.py`` writes the references from the untouched upstream code, ``test_golden_defaults.py``
reruns the cases and compares them.

Every case runs in 64-bit floats, on the native JAX backend, for a handful of adaptive steps.
"""

# jax
import jax.numpy as jnp

# numerics
import numpy as np

# astronomix constants
from astronomix import (
    FINITE_VOLUME,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PERIODIC_BOUNDARY,
)
from astronomix.option_classes.simulation_config import VL2

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    FVSolverConfig,
    PositivityConfig,
    SimulationConfig,
    SimulationParams,
)

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)

_NATIVE = BackendConfig(backend=NATIVE_JAX)


def _cell_centres(num_cells: int, box_size: float = 1.0):
    """The cell centres of a uniform grid on ``[0, box_size]``."""
    return (jnp.arange(num_cells) + 0.5) * box_size / num_cells


def fd_hydro_shock_tube_1d() -> np.ndarray:
    """Sod shock tube, finite differences (default scheme), 64 cells, open boundaries, to t = 0.02."""
    num_cells = 64
    config = SimulationConfig(
        dimensionality=1,
        num_cells=num_cells,
        backend_config=_NATIVE,
        boundary_settings=BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY),
    )
    params = SimulationParams(t_end=0.02, gamma=1.4, C_cfl=0.4)
    registered_variables = get_registered_variables(config)
    x = _cell_centres(num_cells)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.where(x < 0.5, 1.0, 0.125),
        velocity_x=jnp.zeros_like(x),
        gas_pressure=jnp.where(x < 0.5, 1.0, 0.1),
    )
    config = finalize_config(config, state.shape)
    return np.asarray(time_integration(state, config, params, registered_variables))


def fd_hydro_step_retry_1d() -> np.ndarray:
    """Double rarefaction at C_cfl 2.5 with the step retry and the hard floor (the retry halves several steps),
    finite differences with the positivity-preserving WENO, 128 cells, to t = 0.02."""
    num_cells = 128
    config = SimulationConfig(
        dimensionality=1,
        num_cells=num_cells,
        backend_config=_NATIVE,
        boundary_settings=BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY),
        solver_config=FDSolverConfig(weno_positivity_preserving=True),
        positivity_config=PositivityConfig(step_retry=True),
    )
    params = SimulationParams(t_end=0.02, gamma=1.4, C_cfl=2.5)
    registered_variables = get_registered_variables(config)
    x = _cell_centres(num_cells)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.ones_like(x),
        velocity_x=jnp.where(x < 0.5, -3.7, 3.7),
        gas_pressure=jnp.full_like(x, 0.4),
    )
    config = finalize_config(config, state.shape)
    return np.asarray(time_integration(state, config, params, registered_variables))


def fd_mhd_orszag_tang_2d() -> np.ndarray:
    """Orszag-Tang vortex, finite-difference MHD (default scheme, constrained transport), 32 x 32 periodic cells,
    to t = 0.01."""
    num_cells = 32
    periodic = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    config = SimulationConfig(
        dimensionality=2,
        num_cells=num_cells,
        mhd=True,
        backend_config=_NATIVE,
        boundary_settings=BoundarySettings(periodic, periodic, periodic),
    )
    params = SimulationParams(t_end=0.01, gamma=5.0 / 3.0, C_cfl=0.4)
    registered_variables = get_registered_variables(config)
    centres = _cell_centres(num_cells)
    x, y = jnp.meshgrid(centres, centres, indexing="ij")
    b_0 = 1.0 / jnp.sqrt(4.0 * jnp.pi)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.full_like(x, 25.0 / (36.0 * jnp.pi)),
        velocity_x=-jnp.sin(2.0 * jnp.pi * y),
        velocity_y=jnp.sin(2.0 * jnp.pi * x),
        velocity_z=jnp.zeros_like(x),
        magnetic_field_x=-b_0 * jnp.sin(2.0 * jnp.pi * y),
        magnetic_field_y=b_0 * jnp.sin(4.0 * jnp.pi * x),
        magnetic_field_z=jnp.zeros_like(x),
        gas_pressure=jnp.full_like(x, 5.0 / (12.0 * jnp.pi)),
    )
    config = finalize_config(config, state.shape)
    return np.asarray(time_integration(state, config, params, registered_variables))


def vl2_blast_3d() -> np.ndarray:
    """Hydro blast, finite-volume VL2, 12^3 cells with open boundaries (ghost cells), to t = 0.02."""
    num_cells = 12
    open_axis = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
    config = SimulationConfig(
        dimensionality=3,
        num_cells=num_cells,
        solver_mode=FINITE_VOLUME,
        solver_config=FVSolverConfig(time_integrator=VL2),
        backend_config=_NATIVE,
        boundary_settings=BoundarySettings(open_axis, open_axis, open_axis),
    )
    params = SimulationParams(t_end=0.02, gamma=5.0 / 3.0, C_cfl=0.4)
    registered_variables = get_registered_variables(config)
    centres = _cell_centres(num_cells) - 0.5
    x, y, z = jnp.meshgrid(centres, centres, centres, indexing="ij")
    radius = jnp.sqrt(x**2 + y**2 + z**2)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=1.0 + 0.2 * jnp.exp(-(radius / 0.2) ** 2),
        velocity_x=0.1 * jnp.sin(2.0 * jnp.pi * y),
        velocity_y=jnp.zeros_like(x),
        velocity_z=jnp.zeros_like(x),
        gas_pressure=jnp.where(radius < 0.2, 10.0, 0.1),
    )
    config = finalize_config(config, state.shape)
    return np.asarray(time_integration(state, config, params, registered_variables))


#: The golden cases by name (the keys of the stored npz file).
CASES = {
    "fd_hydro_shock_tube_1d": fd_hydro_shock_tube_1d,
    "fd_hydro_step_retry_1d": fd_hydro_step_retry_1d,
    "fd_mhd_orszag_tang_2d": fd_mhd_orszag_tang_2d,
    "vl2_blast_3d": vl2_blast_3d,
}
