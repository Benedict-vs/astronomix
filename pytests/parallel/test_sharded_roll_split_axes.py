"""
The periodic roll on a mesh that splits the state over several array axes (``_sharded_roll_any_axis``).

Under a multi-device ``pallas_mesh_context`` whose state spec names several mesh axes, ``custom_roll`` along a split
axis is a ``shard_map`` in which every shard passes ``|shift|`` planes to its ring neighbour along the rolled axis.
On four CPU devices (``JAX_PLATFORMS=cpu``) the tests check that

* the roll equals ``np.roll`` bit for bit, for the ``(var, x, y, z)`` state and a single ``(x, y, z)`` field, every
  spatial axis and shifts -3..3, on meshes split over two array axes (and over one axis named in a full spec, where
  shifts larger than a shard fall back to GSPMD's roll);
* the compiled roll moves only the ``|shift|`` boundary planes (collective-permutes), with no all-gather or
  all-to-all of the array. On CPU, GSPMD lowers an isolated roll to the same plane exchange, so this check guards
  the shape of the exchange, not its difference to GSPMD;
* a short native finite-difference run with periodic boundaries on a 2 x 2 split takes this path and gives the
  result of one device to float32 rounding.

    JAX_PLATFORMS=cpu python -m pytest pytests/parallel/test_sharded_roll_split_axes.py
"""

# general
import re

# testing
import pytest

# numerics
import numpy as np

# jax
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# astronomix constants
from astronomix import (
    FINITE_DIFFERENCE,
    NATIVE_JAX,
    PERIODIC_BOUNDARY,
)
from astronomix.option_classes.simulation_config import (
    VARAXIS,
    XAXIS,
    YAXIS,
    ZAXIS,
)

# astronomix containers
from astronomix import (
    BoundarySettings,
    BoundarySettings1D,
    SimulationConfig,
    SimulationParams,
)
from astronomix.option_classes.simulation_config import (
    BackendConfig,
    StaticFloatVector,
    StaticIntVector,
)

# astronomix functions
import astronomix._pallas_helpers as pallas_helpers
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
from astronomix._pallas_helpers import pallas_mesh_context, sharded_roll
from astronomix._stencil_operations._stencil_operations import custom_roll

#: The state spec of a run split over several mesh axes (every axis named, as in the CGOLS runs).
STATE_SPEC = PartitionSpec(VARAXIS, XAXIS, YAXIS, ZAXIS)

#: The (var, x, y, z) shape of the rolled state: x and y divide over two and four devices.
STATE_SHAPE = (5, 8, 12, 6)

SHIFTS = tuple(range(-3, 4))

pytestmark = pytest.mark.devices(4)


@pytest.fixture(autouse=True, scope="module")
def without_shardy():
    """The GSPMD partitioner for the module (the state mesh has integer axis names, which Shardy does not take)."""
    previous = jax.config.jax_use_shardy_partitioner
    jax.config.update("jax_use_shardy_partitioner", False)
    yield
    jax.config.update("jax_use_shardy_partitioner", previous)


def state_mesh(shape):
    """A mesh over the (var, x, y, z) axes of the state."""
    return jax.make_mesh(
        shape,
        (VARAXIS, XAXIS, YAXIS, ZAXIS),
        axis_types=(AxisType.Auto,) * 4,
        devices=jax.devices()[: int(np.prod(shape))],
    )


def rolled_array(mesh, field: bool):
    """The random state (or its first field), split like the state on ``mesh``, and its host copy."""
    values = np.random.default_rng(7).standard_normal(STATE_SHAPE).astype(np.float32)
    spec = STATE_SPEC
    if field:
        values = values[0]
        spec = PartitionSpec(*STATE_SPEC[1:])
    return jax.device_put(jnp.asarray(values), NamedSharding(mesh, spec)), values


def spatial_axes(field: bool):
    """The spatial axes of the state (1, 2, 3) or of a field (0, 1, 2)."""
    return (0, 1, 2) if field else (1, 2, 3)


@pytest.mark.parametrize("mesh_shape", [(1, 2, 2, 1), (1, 1, 2, 2), (1, 4, 1, 1)],
                         ids=["split_xy", "split_yz", "split_x_full_spec"])
@pytest.mark.parametrize("field", [False, True], ids=["state", "field"])
def test_roll_equals_numpy_roll(mesh_shape, field):
    """Every spatial axis and shift, as one compiled program per array: bit for bit ``np.roll``."""
    mesh = state_mesh(mesh_shape)
    array, values = rolled_array(mesh, field)
    cases = [(axis, shift) for axis in spatial_axes(field) for shift in SHIFTS]

    def rolls(x):
        return [custom_roll(x, shift, axis) for axis, shift in cases]

    with pallas_mesh_context(mesh, STATE_SPEC):
        results = jax.jit(rolls)(array)
    for (axis, shift), result in zip(cases, results, strict=True):
        np.testing.assert_array_equal(np.asarray(result), np.roll(values, shift, axis), err_msg=f"{axis=} {shift=}")


@pytest.mark.parametrize("field", [False, True], ids=["state", "field"])
def test_roll_takes_the_halo_exchange_on_split_axes(field):
    """On a 2 x 2 split the roll along x and y is a ``shard_map``; along the unsplit z it is left to the caller."""
    mesh = state_mesh((1, 2, 2, 1))
    array, _ = rolled_array(mesh, field)
    x_axis, y_axis, z_axis = spatial_axes(field)
    taken = {}

    def probe(x):
        for axis in (x_axis, y_axis, z_axis, -1):
            for shift in (-3, 1, 3):
                taken[axis, shift] = sharded_roll(x, shift, axis) is not None
        return x

    with pallas_mesh_context(mesh, STATE_SPEC):
        jax.jit(probe).lower(array)
    for (axis, shift), was_taken in taken.items():
        assert was_taken == (axis in (x_axis, y_axis)), (axis, shift)


def _collectives(hlo_text: str):
    """(kind, result shape) of every cross-device collective in an optimised HLO module."""
    found = []
    for line in hlo_text.splitlines():
        match = re.search(
            r"= (\(?[a-z0-9]+\[[\d,]*\])\S*.*? (all-to-all|all-gather|collective-permute|reduce-scatter)(-start)?\(",
            line,
        )
        if match:
            dims = re.search(r"\[([\d,]*)\]", match.group(1)).group(1)
            found.append((match.group(2), tuple(int(d) for d in dims.split(",")) if dims else ()))
    return found


@pytest.mark.parametrize("field", [False, True], ids=["state", "field"])
@pytest.mark.parametrize("shift", [-3, -1, 2], ids=lambda shift: f"shift{shift}")
def test_roll_exchanges_only_the_boundary_planes(field, shift):
    """The compiled roll along x or y on a 2 x 2 split: collective-permutes of ``|shift|`` planes, nothing else."""
    mesh = state_mesh((1, 2, 2, 1))
    array, _ = rolled_array(mesh, field)
    local_shape = list(array.shape)
    x_axis, y_axis, _ = spatial_axes(field)
    local_shape[x_axis] //= 2
    local_shape[y_axis] //= 2
    for axis in (x_axis, y_axis):
        with pallas_mesh_context(mesh, STATE_SPEC):
            compiled = jax.jit(lambda x, axis=axis: custom_roll(x, shift, axis)).lower(array).compile()
        collectives = _collectives(compiled.as_text())
        plane_shape = list(local_shape)
        plane_shape[axis] = abs(shift)
        assert collectives, "the roll along a split axis exchanges no planes"
        for kind, shape in collectives:
            assert kind == "collective-permute", (axis, kind, shape)
            assert shape == tuple(plane_shape), (axis, shape, plane_shape)


def _periodic_fd_box(num_cells: int):
    """A 3D periodic box of perturbed gas for the native finite-difference solver (2 fixed steps)."""
    config = SimulationConfig(
        dimensionality=3,
        box_size=StaticFloatVector(1.0, 1.0, 1.0),
        num_cells=StaticIntVector(num_cells, num_cells, num_cells),
        solver_mode=FINITE_DIFFERENCE,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        boundary_settings=BoundarySettings(
            x=BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
            y=BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
            z=BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
        ),
        progress_bar=False,
        fixed_timestep=True,
        num_timesteps=2,
        donate_state=False,
    )
    shape = (num_cells,) * 3
    config = finalize_config(config, (5,) + shape)
    params = SimulationParams(t_end=2e-3, gamma=5.0 / 3.0)
    registered_variables = get_registered_variables(config)
    rng = np.random.default_rng(1)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(1.0 + 0.1 * rng.standard_normal(shape)),
        velocity_x=jnp.asarray(0.1 * rng.standard_normal(shape)),
        velocity_y=jnp.asarray(0.1 * rng.standard_normal(shape)),
        velocity_z=jnp.asarray(0.1 * rng.standard_normal(shape)),
        gas_pressure=jnp.asarray(1.0 + 0.1 * rng.standard_normal(shape)),
    )
    return config, params, registered_variables, state


def test_periodic_fd_run_on_a_2x2_split_equals_one_device(monkeypatch):
    """16^3 cells, 2 steps of the native FD solver: the WENO rolls along x and y go through the halo exchange."""
    config, params, registered_variables, state = _periodic_fd_box(16)
    expected = np.asarray(time_integration(state, config, params, registered_variables))

    exchanged_rolls = []
    roll_any_axis = pallas_helpers._sharded_roll_any_axis

    def counting_roll(*args, **kwargs):
        rolled = roll_any_axis(*args, **kwargs)
        exchanged_rolls.append(rolled is not None)
        return rolled

    monkeypatch.setattr(pallas_helpers, "_sharded_roll_any_axis", counting_roll)
    mesh = state_mesh((1, 2, 2, 1))
    sharding = NamedSharding(mesh, STATE_SPEC)
    result = time_integration(
        jax.device_put(state, sharding), config, params, registered_variables, sharding=sharding
    )
    result = np.asarray(result)

    assert sum(exchanged_rolls) > 0
    assert np.all(np.isfinite(result))
    assert np.max(np.abs(result - expected)) <= 1e-5 * np.max(np.abs(expected))
