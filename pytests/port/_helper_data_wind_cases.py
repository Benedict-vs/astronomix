"""
Small 3D finite-difference runs with upstream's stellar wind, the one upstream module that reads the helper data.

The wind injects mass and energy inside ``helper_data.r`` around the box centre, so these runs exercise the helper
data the time integrator builds (``r`` and ``geometric_centers`` on the padded grid). ``make_golden_helper_data.py``
stores their final states from the code before the sharded helper-data build (port task C4c);
``test_helper_data.py`` reruns them and compares.

Every case runs in 64-bit floats, on the native JAX backend, for a handful of adaptive steps; the sharded cases split
the state over the four CPU devices of the test session.
"""

# jax
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# numerics
import numpy as np

# astronomix constants
from astronomix import NATIVE_JAX, OPEN_BOUNDARY, PERIODIC_BOUNDARY

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    SimulationConfig,
    SimulationParams,
    WindParams,
)
from astronomix.option_classes import WindConfig

# astronomix functions
from astronomix import finalize_config, get_registered_variables, time_integration

#: Cells per side of the cubic box.
CELLS = 16

#: Mesh axis names of the state (variable, x, y, z).
AXES = ("variable", "x", "y", "z")

#: name -> (open boundaries, mesh layout of the state or None for one device)
CASES = {
    "periodic_one_device": (False, None),
    "open_one_device": (True, None),
    "periodic_mesh_1x4x1x1": (False, (1, 4, 1, 1)),
    "open_mesh_1x4x1x1": (True, (1, 4, 1, 1)),
    "open_mesh_1x2x2x1": (True, (1, 2, 2, 1)),
}


def state_sharding(layout):
    """The sharding of the state on a mesh of the given layout over the first devices."""
    devices = jax.devices()[: int(np.prod(layout))]
    mesh = jax.make_mesh(layout, AXES, axis_types=(AxisType.Auto,) * 4, devices=devices)
    return NamedSharding(mesh, PartitionSpec(*AXES))


def run_case(name, outer_jit=False) -> np.ndarray:
    """The final state of one case (64-bit floats expected from the caller); with ``outer_jit`` the call of
    ``time_integration`` is wrapped in a ``jax.jit``, so the helper data is built while tracing."""
    open_boundaries, layout = CASES[name]
    kind = OPEN_BOUNDARY if open_boundaries else PERIODIC_BOUNDARY
    side = BoundarySettings1D(kind, kind)
    config = SimulationConfig(
        dimensionality=3,
        num_cells=CELLS,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        boundary_settings=BoundarySettings(side, side, side),
        wind_config=WindConfig(stellar_wind=True, num_injection_cells=2),
        progress_bar=False,
    )
    registered_variables = get_registered_variables(config)
    state = np.zeros((registered_variables.num_vars,) + (CELLS,) * 3)
    state[registered_variables.density_index] = 1.0
    state[registered_variables.pressure_index] = 0.02
    state = jnp.asarray(state)
    config = finalize_config(config, state.shape)
    params = SimulationParams(
        t_end=0.01,
        C_cfl=0.4,
        gamma=5.0 / 3.0,
        wind_params=WindParams(wind_mass_loss_rate=0.08, wind_final_velocity=5.0),
    )
    sharding = None
    if layout is not None:
        sharding = state_sharding(layout)
        state = jax.device_put(state, sharding)
    def integrate(state):
        return time_integration(state, config, params, registered_variables, sharding=sharding)

    if outer_jit:
        integrate = jax.jit(integrate)
    return np.asarray(integrate(state))
