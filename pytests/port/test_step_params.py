"""
The parameters of the time step (``port/PORT_SPEC.md``, decisions D3 and D8, features F5 and F7).

* ``_place_params_on_mesh``: on a device mesh every parameter leaf is a replicated array, except a populated external
  potential, which gets the spatial sharding of the state (a potential already placed so is passed on as it is). The
  gate is on the potential leaf only: a 1-D ``(6,)`` array in another field stays replicated, also in a 1D run. The
  same placement reaches the run through ``time_integration`` and every ``TO_DISK`` segment.
* ``prepare_step_params``: with an external potential on a ghost-cell grid the step gets the potential padded once,
  before the time loop, split like the state; nothing is padded inside the loop any more. On one device the results
  are bit for bit those of padding in every stage (finite differences and VL2, open boundaries); on four devices
  both agree with the one-device run to rounding. The compiled four-device program moves only thin slabs of the
  potential and of the state between devices (no all-gather, no all-to-all).
* With the Pallas backend ``time_integration`` enters its Pallas mesh context with the multi-axis sharded roll
  switched on (off for the native backend); a Pallas-interpret run with an external potential on a 2 x 2 split
  equals the one-device run to rounding.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_step_params.py
"""

# general
import functools
import importlib
import re

# testing
import pytest

# jax
import jax
import jax.numpy as jnp
from jax.extend import core as jax_core
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# numerics
import numpy as np

# astronomix constants
from astronomix import (
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PALLAS,
    TO_DISK,
)
from astronomix.option_classes.simulation_config import VL2

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FVSolverConfig,
    GravityConfig,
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
from astronomix import _pallas_helpers
from astronomix._pallas_helpers import pallas_mesh_context
from astronomix.data_classes.simulation_helper_data import _helper_data_requirements, get_helper_data
from astronomix.time_stepping._step_params import _place_params_on_mesh, prepare_step_params

from _backend_rule import assert_bitwise_on_cpu, largest_per_variable

# the module (the package re-exports the function under the same name)
time_integration_module = importlib.import_module("astronomix.time_stepping.time_integration")

NUM_CELLS = 16


def _sharding(split=(2, 2, 1), dimensionality=3):
    """The state (variables, then the spatial axes) split over four CPU devices."""
    names = ("variable", "x", "y", "z")[: 1 + dimensionality]
    mesh = jax.make_mesh((1,) + split[:dimensionality], names, axis_types=(AxisType.Auto,) * len(names),
                         devices=jax.devices()[:4])
    return NamedSharding(mesh, PartitionSpec(*names))


def _spatial(sharding, dimensionality=3):
    return NamedSharding(sharding.mesh, PartitionSpec(*sharding.spec[1 : 1 + dimensionality]))


def _gravity_problem(solver, **options):
    """A blob in a point-mass-like external potential, 16^3 cells, open boundaries (ghost cells)."""
    if solver == "fd":
        scheme = dict(solver_mode=FINITE_DIFFERENCE)
    else:
        scheme = dict(solver_mode=FINITE_VOLUME, solver_config=FVSolverConfig(time_integrator=VL2))
    boundary = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
    settings = dict(
        dimensionality=3,
        box_size=1.0,
        num_cells=NUM_CELLS,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        boundary_settings=BoundarySettings(boundary, boundary, boundary),
        gravity_config=GravityConfig(external_potential=True),
        progress_bar=False,
        **scheme,
    )
    config = SimulationConfig(**{**settings, **options})
    registered_variables = get_registered_variables(config)
    centres = (jnp.arange(NUM_CELLS) + 0.5) / NUM_CELLS
    x, y, z = jnp.meshgrid(centres, centres, centres, indexing="ij")
    radius_squared = (x - 0.5) ** 2 + (y - 0.45) ** 2 + (z - 0.55) ** 2
    potential = -1.0 / jnp.sqrt(radius_squared + 0.05)
    density = 1.0 + 0.5 * jnp.exp(-radius_squared / 0.02)
    zero = jnp.zeros_like(density)
    state = construct_primitive_state(
        config, registered_variables, density=density, velocity_x=zero, velocity_y=zero, velocity_z=zero,
        gas_pressure=jnp.ones_like(density),
    )
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=0.02, C_cfl=0.4, gravitational_potential=potential)
    return config, params, registered_variables, state


@pytest.fixture
def fresh_traces():
    """Clear JAX's trace caches before and after a test that monkeypatches a function the jitted integration calls,
    so that neither the test nor a later one reuses a trace made with the other version."""
    jax.clear_caches()
    yield
    jax.clear_caches()


# -------------------------------------------------------------
# =================== placement on the mesh ===================
# -------------------------------------------------------------


@pytest.mark.devices(4)
def test_placement_shards_the_potential_and_replicates_the_rest():
    config, params, _, _ = _gravity_problem("fd")
    sharding = _sharding()
    # a (6,) array in another field (like the CGOLS wind schedule) and a raw Python float
    params = params._replace(snapshot_timepoints=jnp.arange(6.0), gamma=5.0 / 3.0)
    placed = _place_params_on_mesh(params, sharding, config)

    potential = placed.gravitational_potential
    assert potential.sharding.is_equivalent_to(_spatial(sharding), 3)
    assert not potential.sharding.is_fully_replicated
    assert [shard.data.shape for shard in potential.addressable_shards] == [(8, 8, 16)] * 4
    np.testing.assert_array_equal(np.asarray(potential), np.asarray(params.gravitational_potential))

    others = placed._replace(gravitational_potential=None)
    leaves = jax.tree.leaves(others)
    assert leaves
    for leaf in leaves:
        assert isinstance(leaf, jax.Array)
        assert leaf.sharding.is_fully_replicated
        assert leaf.sharding.mesh == sharding.mesh
    assert placed.snapshot_timepoints.shape == (6,)
    assert placed.gamma.dtype == jnp.asarray(5.0 / 3.0).dtype

    # a potential that is already split like the state is passed on as it is
    assert _place_params_on_mesh(placed, sharding, config).gravitational_potential is potential
    # without a sharding nothing changes
    assert _place_params_on_mesh(params, None, config) is params


@pytest.mark.devices(4)
def test_placement_gate_is_narrow_in_1d():
    """In 1D a (6,) array in another field has the dimensionality of a potential, but only the potential leaf is
    split; the empty default potential is replicated."""
    config = SimulationConfig(dimensionality=1, num_cells=64)
    sharding = _sharding(split=(4,), dimensionality=1)
    schedule = jnp.arange(6.0)
    placed = _place_params_on_mesh(SimulationParams(snapshot_timepoints=schedule), sharding, config)
    assert placed.snapshot_timepoints.sharding.is_fully_replicated
    assert placed.gravitational_potential.size == 0 and placed.gravitational_potential.sharding.is_fully_replicated

    potential = jnp.linspace(0.0, 1.0, 64)
    placed = _place_params_on_mesh(
        SimulationParams(snapshot_timepoints=schedule, gravitational_potential=potential), sharding, config
    )
    assert placed.snapshot_timepoints.sharding.is_fully_replicated
    assert placed.gravitational_potential.sharding.is_equivalent_to(_spatial(sharding, 1), 1)
    assert [shard.data.shape for shard in placed.gravitational_potential.addressable_shards] == [(16,)] * 4


@pytest.mark.devices(4)
@pytest.mark.parametrize("mode", ["one-shot", "to-disk"])
def test_placement_through_a_run(tmp_path, monkeypatch, mode):
    """``time_integration`` (and every ``TO_DISK`` segment) places the parameters with the helper: the potential is
    split once and then kept, the other leaves are replicated."""
    options = {}
    if mode == "to-disk":
        options = dict(snapshot_storage_mode=TO_DISK, snapshot_storage_path=str(tmp_path / "checkpoints"),
                       num_snapshots=2)
    config, params, registered_variables, state = _gravity_problem("fd", **options)
    sharding = _sharding()
    placements = []

    def recording_placement(params, sharding, config):
        placed = _place_params_on_mesh(params, sharding, config)
        placements.append(placed)
        return placed

    monkeypatch.setattr(time_integration_module, "_place_params_on_mesh", recording_placement)
    final = time_integration(jax.device_put(state, sharding), config, params, registered_variables, sharding=sharding)
    assert np.all(np.isfinite(np.asarray(final)))

    assert len(placements) == (1 if mode == "one-shot" else 1 + 2)
    first_potential = placements[0].gravitational_potential
    for placed in placements:
        assert placed.gravitational_potential is first_potential
        assert placed.gravitational_potential.sharding.is_equivalent_to(_spatial(sharding), 3)
        for leaf in jax.tree.leaves(placed._replace(gravitational_potential=None)):
            assert leaf.sharding.is_fully_replicated


# -------------------------------------------------------------
# ================= the potential padded once =================
# -------------------------------------------------------------


def test_prepare_step_params_without_external_potential_is_the_identity():
    config = finalize_config(SimulationConfig(dimensionality=1, num_cells=32), (3, 32))
    params = SimulationParams()
    assert prepare_step_params(params, config, None, get_registered_variables(config), (3, 40)) is params


@pytest.mark.parametrize("solver", ["fd", "vl2"])
def test_prepared_potential_is_the_per_stage_pad(solver):
    """The prepared potential equals what ``_pad_external_potential`` gives in a stage, and passes through it."""
    from astronomix._modules._gravity._utils import _pad_external_potential

    config, params, registered_variables, state = _gravity_problem(solver)
    padded_density = jnp.zeros(tuple(n + 2 * config.num_ghost_cells for n in state.shape[1:]))
    padded_shape = (state.shape[0],) + padded_density.shape
    prepared = prepare_step_params(params, config, None, registered_variables, padded_shape)
    per_stage = _pad_external_potential(params.gravitational_potential, padded_density, config,
                                        registered_variables, params)
    assert prepared.gravitational_potential.shape == padded_density.shape
    np.testing.assert_array_equal(np.asarray(prepared.gravitational_potential), np.asarray(per_stage))
    passed = _pad_external_potential(prepared.gravitational_potential, padded_density, config,
                                     registered_variables, prepared)
    np.testing.assert_array_equal(np.asarray(passed), np.asarray(per_stage))
    # everything else unchanged
    others = zip(prepared._replace(gravitational_potential=None), params._replace(gravitational_potential=None))
    assert all(prepared_leaf is leaf for prepared_leaf, leaf in others)


@pytest.mark.devices(4)
@pytest.mark.parametrize("solver", ["fd", "vl2"])
def test_prepared_potential_keeps_the_sharding(solver):
    config, params, registered_variables, state = _gravity_problem(solver)
    sharding = _sharding()
    placed = _place_params_on_mesh(params, sharding, config)
    padded_shape = (state.shape[0],) + tuple(n + 2 * config.num_ghost_cells for n in state.shape[1:])
    with sharding.mesh:
        padded = jax.jit(
            lambda params: prepare_step_params(params, config, None, registered_variables, padded_shape)
        )(placed).gravitational_potential
    assert padded.shape == padded_shape[1:]
    assert padded.sharding.is_equivalent_to(_spatial(sharding), 3)
    local = tuple(n // 2 for n in padded_shape[1:3]) + padded_shape[3:]
    assert [shard.data.shape for shard in padded.addressable_shards] == [local] * 4


def _in_loop_pad_calls(jaxpr, in_loop=False):
    """The number of calls of the jitted ``_pad`` inside a ``while`` loop of ``jaxpr`` (at any depth)."""
    count = 0
    for equation in jaxpr.eqns:
        if in_loop and equation.params.get("name") == "_pad":
            count += 1
        inner_in_loop = in_loop or equation.primitive.name == "while"
        for value in equation.params.values():
            for inner in value if isinstance(value, (tuple, list)) else (value,):
                if isinstance(inner, jax_core.ClosedJaxpr):
                    count += _in_loop_pad_calls(inner.jaxpr, inner_in_loop)
                elif isinstance(inner, jax_core.Jaxpr):
                    count += _in_loop_pad_calls(inner, inner_in_loop)
    return count


@pytest.mark.parametrize("solver", ["fd", "vl2"])
def test_no_pad_inside_the_time_loop(monkeypatch, fresh_traces, solver):
    """The traced integration pads nothing inside the time loop; padding in every stage (``prepare_step_params``
    patched to the identity) pads the potential there."""
    config, params, registered_variables, state = _gravity_problem(solver)
    helper_data = get_helper_data(config, None, padded=True, requirements=_helper_data_requirements(config))
    integration = functools.partial(
        time_integration_module._time_integration,
        config=config,
        registered_variables=registered_variables,
        snapshot_callable=None,
    )

    def in_loop_pads():
        jaxpr = jax.make_jaxpr(lambda state, params: integration(state, params=params, helper_data_pad=helper_data))(
            state, params
        )
        return _in_loop_pad_calls(jaxpr.jaxpr)

    assert in_loop_pads() == 0
    monkeypatch.setattr(time_integration_module, "prepare_step_params", lambda params, *arguments: params)
    assert in_loop_pads() > 0


def _final_states(solver, shardings):
    """The final states of the gravity problem on each sharding (``None``: one device)."""
    config, params, registered_variables, state = _gravity_problem(solver)
    finals = []
    for sharding in shardings:
        initial = jax.device_put(state, sharding if sharding is not None else jax.devices()[0])
        finals.append(np.asarray(time_integration(initial, config, params, registered_variables, sharding=sharding)))
    assert np.all(np.isfinite(finals[0])) and np.any(finals[0] != np.asarray(state))
    return finals


@pytest.mark.devices(4)
@pytest.mark.parametrize("solver", ["fd", "vl2"])
def _largest_relative_difference(result, reference):
    """The largest difference of a variable, in units of that variable's largest magnitude, over the variables."""
    return max(
        np.max(np.abs(result[index] - reference[index])) / np.max(np.abs(reference[index]))
        for index in range(reference.shape[0])
    )


#: Tolerance of a four-device run against the one-device run, relative to the largest magnitude of each variable.
#: Measured (jax 0.10.1, CPU, float32): finite differences 3.9e-7 of the largest value (the split program rounds 15000
#: of 20480 values differently, padded once or in every stage alike); VL2 padded in every stage 8e-8 (3251 values, up
#: to 10 ulp), padded once 0 here. Both depend on XLA's code generation, hence the margin.
FOUR_DEVICE_TOLERANCE = 1e-5

#: PROVISIONAL (gpu.json pending). Off the CPU: padding once against padding in every stage on one device.
PADDING_TOLERANCE = 1e-6


@pytest.mark.devices(4)
@pytest.mark.parametrize("solver", ["fd", "vl2"])
def test_padding_once_gives_the_same_run(monkeypatch, fresh_traces, solver):
    """Padding once gives bit for bit the one-device run that pads in every stage (the same program up to where the
    potential is padded, and the pad only moves values; bit for bit on the CPU, see ``PADDING_TOLERANCE``). On four
    devices the partitioned programs round differently from one device: both variants are compared with the one-device
    run to rounding."""
    shardings = [None, _sharding()]
    prepared_one, prepared_four = _final_states(solver, shardings)
    jax.clear_caches()
    monkeypatch.setattr(time_integration_module, "prepare_step_params", lambda params, *arguments: params)
    per_stage_one, per_stage_four = _final_states(solver, shardings)

    assert_bitwise_on_cpu(
        prepared_one, per_stage_one, PADDING_TOLERANCE * largest_per_variable(per_stage_one), "padded once"
    )
    for four in (prepared_four, per_stage_four):
        assert _largest_relative_difference(four, prepared_one) <= FOUR_DEVICE_TOLERANCE


# -------------------------------------------------------------
# ============ collectives of the four-device program ===========
# -------------------------------------------------------------

_COLLECTIVE = re.compile(
    r"= (\S+) (all-to-all|all-reduce|collective-permute|all-gather|reduce-scatter)(?:-start)?\("
)


def _collectives(hlo_text):
    """(kind, shape) of every collective in a compiled HLO module."""
    return [
        (kind, tuple(int(n) for n in re.match(r"\w+\[([\d,]*)\]", shape).group(1).split(",") if n))
        for shape, kind in _COLLECTIVE.findall(hlo_text)
    ]


@pytest.mark.devices(4)
def test_split_program_moves_no_whole_block_of_the_potential():
    """
    The compiled program of a finite-difference run with open boundaries and an external potential on a 2 x 2 split
    holds no all-gather or all-to-all, and every collective is a slab at most ``num_ghost_cells`` thick along one
    spatial axis (halos, edge cells of the open fill, the one pad of the potential). Before the masked open fills
    the pad of the split potential all-gathered it along the split axes.
    """
    config, params, registered_variables, state = _gravity_problem("fd", fixed_timestep=True, num_timesteps=2)
    sharding = _sharding()
    params = _place_params_on_mesh(params, sharding, config)
    helper_data = get_helper_data(config, sharding, padded=True, requirements=_helper_data_requirements(config))
    integration = jax.jit(
        time_integration_module._time_integration,
        static_argnames=["config", "registered_variables", "snapshot_callable"],
    )
    with sharding.mesh, pallas_mesh_context(sharding.mesh, sharding.spec, config.backend_config.halo_exchange):
        hlo_text = integration.lower(
            jax.device_put(state, sharding), config, params, registered_variables, helper_data, None
        ).compile().as_text()

    collectives = _collectives(hlo_text)
    assert collectives, "the split axes need the halos of the neighbours"
    assert [c for c in collectives if c[0] in ("all-gather", "all-to-all")] == []
    # spatial extents: drop the variable axis of state-shaped (4-D) arrays
    thick = [(kind, shape) for kind, shape in collectives
             if min(shape[1:] if len(shape) == 4 else shape) > config.num_ghost_cells]
    assert thick == []


# -------------------------------------------------------------
# =========== the multi-axis roll with the Pallas backend ========
# -------------------------------------------------------------


@pytest.mark.devices(4)
@pytest.mark.parametrize("backend", [PALLAS, NATIVE_JAX], ids=["pallas-interpret", "native"])
def test_multi_axis_roll_with_the_pallas_backend(monkeypatch, backend):
    """``time_integration`` switches the multi-axis sharded roll on for the Pallas backend only (the flag of the
    context, read at trace time from a per-step update, and the rolls that take the plane exchange); the split
    Pallas-interpret run with an external potential equals the one-device run to rounding."""
    flags = []

    def probe(primitive_state, dt, current_time, config, params, helper_data, registered_variables):
        flags.append(_pallas_helpers._pallas_multi_axis_roll_ctx.get())
        return primitive_state

    multi_axis_rolls = []
    roll_any_axis = _pallas_helpers._sharded_roll_any_axis

    def counting_roll(*args, **kwargs):
        rolled = roll_any_axis(*args, **kwargs)
        multi_axis_rolls.append(rolled is not None)
        return rolled

    monkeypatch.setattr(_pallas_helpers, "_sharded_roll_any_axis", counting_roll)
    config, params, registered_variables, state = _gravity_problem(
        "fd",
        backend_config=BackendConfig(backend=backend, pallas_interpret=backend == PALLAS),
        fixed_timestep=True,
        num_timesteps=2,
        per_step_update=probe,
    )
    params = params._replace(t_end=0.004)
    one_device = np.asarray(time_integration(state, config, params, registered_variables))
    flags.clear()
    sharding = _sharding()
    four_devices = np.asarray(
        time_integration(jax.device_put(state, sharding), config, params, registered_variables, sharding=sharding)
    )

    pallas = backend == PALLAS
    assert flags and all(flag is pallas for flag in flags)
    assert (sum(multi_axis_rolls) > 0) is pallas
    assert np.any(one_device != np.asarray(state))
    assert _largest_relative_difference(four_devices, one_device) <= FOUR_DEVICE_TOLERANCE
