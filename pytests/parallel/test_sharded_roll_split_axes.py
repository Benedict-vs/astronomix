"""
The periodic roll on a mesh that splits the state over several array axes (``_sharded_roll_any_axis``).

Under a multi-device ``pallas_mesh_context(..., multi_axis_roll=True)`` whose state spec names several mesh axes,
``custom_roll`` along a split axis is a ``shard_map`` in which every shard passes ``|shift|`` planes to its ring
neighbour along the rolled axis. On four CPU devices (``JAX_PLATFORMS=cpu``) the tests check that

* the roll equals ``np.roll`` bit for bit, for the ``(var, x, y, z)`` state and a single ``(x, y, z)`` field, every
  spatial axis and shifts -3..3, on meshes split over two array axes (and over one axis named in a full spec, where
  shifts larger than a shard fall back to GSPMD's roll); so do its JVP and VJP on the integer-named state mesh;
* the compiled roll moves only the ``|shift|`` boundary planes (collective-permutes), with no all-gather or
  all-to-all of the array. On CPU, GSPMD lowers an isolated roll to the same plane exchange, so this check guards
  the shape of the exchange, not its difference to GSPMD;
* short native finite-difference runs with periodic boundaries take this path and give the result of one device to
  rounding: hydro on a 2 x 2 split, a non-cubic box whose transposed sweeps do not divide over the mesh, and the
  reverse-mode gradient of an MHD run;
* without ``multi_axis_roll`` (the default) the path is never entered and a run is the one of GSPMD's roll.

``time_integration`` enters its own ``pallas_mesh_context``; the solver tests switch the flag on there by patching
the name in its module.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/parallel/test_sharded_roll_split_axes.py
"""

# general
import functools
import importlib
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
    BACKWARDS,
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
import astronomix._stencil_operations._stencil_operations as stencil_operations
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
from astronomix._pallas_helpers import pallas_mesh_context, sharded_roll
from astronomix._stencil_operations._stencil_operations import custom_roll

#: The module of ``time_integration`` (the package exports the function under the same name).
TIME_INTEGRATION_MODULE = importlib.import_module("astronomix.time_stepping.time_integration")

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
    """A mesh over the (var, x, y, z) axes of the state, named by the integers ``VARAXIS`` ... ``ZAXIS``."""
    return jax.make_mesh(
        shape,
        (VARAXIS, XAXIS, YAXIS, ZAXIS),
        axis_types=(AxisType.Auto,) * 4,
        devices=jax.devices()[: int(np.prod(shape))],
    )


def multi_axis_context(mesh):
    """The mesh context with the multi-axis roll switched on."""
    return pallas_mesh_context(mesh, STATE_SPEC, multi_axis_roll=True)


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


@pytest.fixture
def counted_multi_axis_rolls(monkeypatch):
    """Records, per call of ``_sharded_roll_any_axis``, whether it exchanged planes (True) or returned None."""
    calls = []
    roll_any_axis = pallas_helpers._sharded_roll_any_axis

    def counting_roll(*args, **kwargs):
        rolled = roll_any_axis(*args, **kwargs)
        calls.append(rolled is not None)
        return rolled

    monkeypatch.setattr(pallas_helpers, "_sharded_roll_any_axis", counting_roll)
    return calls


@pytest.fixture
def multi_axis_roll_in_time_integration(monkeypatch):
    """``time_integration`` enters its mesh context with the multi-axis roll switched on."""
    monkeypatch.setattr(
        TIME_INTEGRATION_MODULE, "pallas_mesh_context", functools.partial(pallas_mesh_context, multi_axis_roll=True)
    )


# ------------------------------------------------------------------------------------------------------------------
# The roll itself
# ------------------------------------------------------------------------------------------------------------------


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

    with multi_axis_context(mesh):
        results = jax.jit(rolls)(array)
    for (axis, shift), result in zip(cases, results, strict=True):
        np.testing.assert_array_equal(np.asarray(result), np.roll(values, shift, axis), err_msg=f"{axis=} {shift=}")


@pytest.mark.parametrize("field", [False, True], ids=["state", "field"])
def test_roll_takes_the_halo_exchange_on_split_axes_only_when_switched_on(field):
    """
    On a 2 x 2 split with the flag the roll along x and y is a ``shard_map``, along the unsplit z it is left to the
    caller; without the flag every roll is left to the caller.
    """
    mesh = state_mesh((1, 2, 2, 1))
    array, _ = rolled_array(mesh, field)
    x_axis, y_axis, z_axis = spatial_axes(field)
    taken = {}

    def probe(x, switched_on):
        for axis in (x_axis, y_axis, z_axis, -1):
            for shift in (-3, 1, 3):
                taken[switched_on, axis, shift] = sharded_roll(x, shift, axis) is not None
        return x

    with multi_axis_context(mesh):
        jax.jit(functools.partial(probe, switched_on=True)).lower(array)
    with pallas_mesh_context(mesh, STATE_SPEC):
        jax.jit(functools.partial(probe, switched_on=False)).lower(array)
    for (switched_on, axis, shift), was_taken in taken.items():
        assert was_taken == (switched_on and axis in (x_axis, y_axis)), (switched_on, axis, shift)


@pytest.mark.parametrize("field", [False, True], ids=["state", "field"])
def test_roll_derivatives_on_the_integer_named_mesh(field):
    """JVP and VJP of the roll along x and y on a 2 x 2 split: the roll of the tangent, the roll back of the weights."""
    mesh = state_mesh((1, 2, 2, 1))
    array, _ = rolled_array(mesh, field)
    weights = np.random.default_rng(8).standard_normal(array.shape).astype(np.float32)
    sharded_weights = jax.device_put(jnp.asarray(weights), array.sharding)
    x_axis, y_axis, _ = spatial_axes(field)
    for axis in (x_axis, y_axis):
        for shift in (-2, 1, 3):
            def rolled(x, axis=axis, shift=shift):
                result = sharded_roll(x, shift, axis)
                assert result is not None
                return result

            def loss(x, rolled=rolled):
                return jnp.sum(sharded_weights * rolled(x))

            with multi_axis_context(mesh):
                _, tangent_out = jax.jit(lambda x, t, rolled=rolled: jax.jvp(rolled, (x,), (t,)))(
                    array, sharded_weights
                )
                gradient = jax.jit(jax.grad(loss))(array)
            np.testing.assert_array_equal(
                np.asarray(tangent_out), np.roll(weights, shift, axis), err_msg=f"jvp {axis=} {shift=}"
            )
            np.testing.assert_array_equal(
                np.asarray(gradient), np.roll(weights, -shift, axis), err_msg=f"vjp {axis=} {shift=}"
            )


def test_roll_with_an_axis_that_does_not_divide():
    """
    A state-shaped array (5, 8, 7, 6) on a 2 x 2 split: the rolled x axis divides, the named y axis (7 cells) does
    not, so the roll is left to the caller instead of a ``shard_map`` that cannot split it; the result is the roll.
    """
    mesh = state_mesh((1, 2, 2, 1))
    values = np.random.default_rng(9).standard_normal((5, 8, 7, 6)).astype(np.float32)
    taken = []

    def roll(x):
        taken.append(sharded_roll(x, 2, 1) is not None)
        return custom_roll(x, 2, 1)

    with multi_axis_context(mesh):
        result = jax.jit(roll)(jnp.asarray(values))
    assert taken == [False]
    np.testing.assert_array_equal(np.asarray(result), np.roll(values, 2, 1))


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
        with multi_axis_context(mesh):
            compiled = jax.jit(lambda x, axis=axis: custom_roll(x, shift, axis)).lower(array).compile()
        collectives = _collectives(compiled.as_text())
        plane_shape = list(local_shape)
        plane_shape[axis] = abs(shift)
        assert collectives, "the roll along a split axis exchanges no planes"
        for kind, shape in collectives:
            assert kind == "collective-permute", (axis, kind, shape)
            assert shape == tuple(plane_shape), (axis, shape, plane_shape)


# ------------------------------------------------------------------------------------------------------------------
# Solver runs
# ------------------------------------------------------------------------------------------------------------------


def _periodic_fd_box(num_cells, mhd: bool = False, differentiation_mode=None):
    """A 3D periodic box of perturbed gas (and field) for the native finite-difference solver (2 fixed steps)."""
    num_cells = tuple(num_cells)
    sides = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    settings = dict(
        dimensionality=3,
        box_size=StaticFloatVector(*(cells / max(num_cells) for cells in num_cells)),
        num_cells=StaticIntVector(*num_cells),
        solver_mode=FINITE_DIFFERENCE,
        mhd=mhd,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        boundary_settings=BoundarySettings(sides, sides, sides),
        progress_bar=False,
        fixed_timestep=True,
        num_timesteps=2,
        donate_state=False,
    )
    if differentiation_mode is not None:
        settings["differentiation_mode"] = differentiation_mode
    config = SimulationConfig(**settings)
    registered_variables = get_registered_variables(config)
    rng = np.random.default_rng(1)
    fields = dict(
        density=1.0 + 0.1 * rng.standard_normal(num_cells),
        velocity_x=0.1 * rng.standard_normal(num_cells),
        velocity_y=0.1 * rng.standard_normal(num_cells),
        velocity_z=0.1 * rng.standard_normal(num_cells),
        gas_pressure=1.0 + 0.1 * rng.standard_normal(num_cells),
    )
    if mhd:
        magnetic_field = dict(
            magnetic_field_x=0.3 + 0.05 * rng.standard_normal(num_cells),
            magnetic_field_y=0.05 * rng.standard_normal(num_cells),
            magnetic_field_z=0.2 + 0.05 * rng.standard_normal(num_cells),
        )
        fields.update(magnetic_field)
        fields.update({"interface_" + name: value for name, value in magnetic_field.items()})
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        **{name: jnp.asarray(value) for name, value in fields.items()},
    )
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=2e-3, gamma=5.0 / 3.0)
    return config, params, registered_variables, state


def _sharded_run(state, config, params, registered_variables, mesh_shape):
    """The run with the state split over ``mesh_shape`` under the full spec."""
    sharding = NamedSharding(state_mesh(mesh_shape), STATE_SPEC)
    result = time_integration(
        jax.device_put(state, sharding), config, params, registered_variables, sharding=sharding
    )
    return np.asarray(result)


@pytest.mark.parametrize(
    "num_cells, mesh_shape",
    [
        pytest.param((16, 16, 16), (1, 2, 2, 1), id="cube_2x2"),
        # eight devices: run with XLA_FLAGS=--xla_force_host_platform_device_count=8 (the suite has four)
        pytest.param((10, 16, 8), (1, 2, 4, 1), id="non_cubic_2x4", marks=pytest.mark.devices(8)),
    ],
)
def test_periodic_fd_run_equals_one_device(
    num_cells, mesh_shape, counted_multi_axis_rolls, multi_axis_roll_in_time_integration
):
    """
    Two native FD steps: the WENO rolls along the split axes go through the halo exchange. In the 10 x 16 x 8 box on
    2 x 4 devices the y sweep rolls the transposed array (5, 16, 10, 8), whose x axis (10 cells) does not divide over
    the four devices of the mesh axis at its position; that roll is left to GSPMD (the ``shard_map`` raised before).
    On four devices every split of a divisible state keeps the transposed axes divisible, which is why this case
    needs eight; ``test_roll_with_an_axis_that_does_not_divide`` covers the check on four.
    """
    config, params, registered_variables, state = _periodic_fd_box(num_cells)
    expected = np.asarray(time_integration(state, config, params, registered_variables))
    result = _sharded_run(state, config, params, registered_variables, mesh_shape)

    assert sum(counted_multi_axis_rolls) > 0
    assert np.all(np.isfinite(result))
    assert np.max(np.abs(result - expected)) <= 1e-5 * np.max(np.abs(expected))


def test_without_the_flag_a_run_is_gspmds(counted_multi_axis_rolls, monkeypatch):
    """With the default context the multi-axis path is never entered: the run equals the one with GSPMD's roll."""
    config, params, registered_variables, state = _periodic_fd_box((16, 16, 16))
    default_run = _sharded_run(state, config, params, registered_variables, (1, 2, 2, 1))
    assert counted_multi_axis_rolls == []

    monkeypatch.setattr(stencil_operations, "sharded_roll", lambda *args, **kwargs: None)
    gspmd_run = _sharded_run(state, config, params, registered_variables, (1, 2, 2, 1))
    np.testing.assert_array_equal(default_run, gspmd_run)


@pytest.mark.slow
def test_mhd_gradient_on_a_2x2_split_equals_one_device(counted_multi_axis_rolls, multi_axis_roll_in_time_integration):
    """
    The reverse-mode gradient (``BACKWARDS``) of a weighted sum of the state after two native FD MHD steps, 16^3
    cells, in 64-bit floats, on 2 x 2 devices against one device. The caller holds the mesh context around the
    gradient trace, as ``pallas_mesh_context`` asks of callers that differentiate a sharded run.
    """
    with jax.enable_x64(True):
        config, params, registered_variables, state = _periodic_fd_box((16, 16, 16), True, BACKWARDS)
        weights = jnp.asarray(np.random.default_rng(11).standard_normal(state.shape))

        def loss(initial_state, sharding=None):
            final_state = time_integration(initial_state, config, params, registered_variables, sharding=sharding)
            return jnp.sum(weights * final_state)

        expected = np.asarray(jax.grad(loss)(state))
        sharding = NamedSharding(state_mesh((1, 2, 2, 1)), STATE_SPEC)
        with multi_axis_context(sharding.mesh):
            gradient = jax.grad(functools.partial(loss, sharding=sharding))(jax.device_put(state, sharding))
            gradient = np.asarray(gradient)

    assert sum(counted_multi_axis_rolls) > 0
    assert np.all(np.isfinite(gradient))
    assert np.max(np.abs(gradient - expected)) <= 1e-10 * np.max(np.abs(expected))
