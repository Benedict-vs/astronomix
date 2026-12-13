"""
Open and diode boundaries (fork features F10, F11).

* The open ghost fill is a masked select (``jnp.where(index_mask, edge_slab, state)``) instead of the scatter
  ``state.at[ghosts].set(edge_slab)``: the two give the same bits, for 1-D, 2-D and 3-D, every state type the
  boundary handler takes and several ghost widths (the scatter is kept below as a private copy).
* ``OPEN_BOUNDARY_DIODE`` is the open copy with the boundary-normal velocity in the ghost cells limited to outflow
  (left face v_n <= 0, right face v_n >= 0); magnetic-field stacks and a state without that variable get the plain
  open copy, passive scalars are filled as at an open boundary. Mixed boundary types per face work.
* Short 3-D runs (finite-difference WENO and finite-volume VL2) with diode boundaries stay finite; a flow that leaves
  the box through every face gives the same bits as open boundaries, an inflow does not.
* On four devices, the compiled open / diode fill of a state split along the filled axis holds no all-gather or
  all-to-all of the whole array (the scatter does, which the test checks as well).

    JAX_PLATFORMS=cpu python -m pytest pytests/hydrodynamics/test_open_diode_boundaries.py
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
    FINITE_VOLUME,
    OPEN_BOUNDARY,
    OPEN_BOUNDARY_DIODE,
    PERIODIC_BOUNDARY,
)
from astronomix.option_classes.simulation_config import (
    CONSERVATIVE_GAS_STATE,
    HLLC,
    MAGNETIC_FIELD_ONLY,
    PRIMITIVE_GAS_STATE,
    VELOCITY_ONLY,
    VL2,
    StaticIntVector,
)
from astronomix.option_classes.presets import FD_RIEMANN_IDEAL_GAS

# astronomix containers
from astronomix import (
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    FVSolverConfig,
    SimulationConfig,
    SimulationParams,
)

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_helper_data,
    get_registered_variables,
    time_integration,
)
from astronomix._fluid_equations._passive_scalars import _fill_scalar_ghost_cells
from astronomix._geometry.boundaries import (
    _axis_slice,
    _boundary_handler,
    _open_left_boundary,
    _open_right_boundary,
)

#: Interior cells per axis of the fill tests.
INTERIOR = (7, 6, 5)

STATE_TYPES = [PRIMITIVE_GAS_STATE, CONSERVATIVE_GAS_STATE, VELOCITY_ONLY, MAGNETIC_FIELD_ONLY]

OPEN = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
PERIODIC = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)


# -----------------------------------------------------------------------------
# The fill before the port (upstream 4e18d3a), kept as the reference
# -----------------------------------------------------------------------------

def _scatter_open_left(state, num_ghost_cells, axis):
    src = _axis_slice(axis, num_ghost_cells, num_ghost_cells + 1, state.ndim)
    dst = _axis_slice(axis, 0, num_ghost_cells, state.ndim)
    return state.at[dst].set(state[src])


def _scatter_open_right(state, num_ghost_cells, axis):
    src = _axis_slice(axis, -num_ghost_cells - 1, -num_ghost_cells, state.ndim)
    dst = _axis_slice(axis, -num_ghost_cells, None, state.ndim)
    return state.at[dst].set(state[src])


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _boundary_settings(dimensionality, per_axis):
    """``BoundarySettings1D`` in 1-D, ``BoundarySettings`` (open on unused axes) otherwise."""
    if dimensionality == 1:
        return per_axis[0]
    return BoundarySettings(*(list(per_axis) + [OPEN] * (3 - dimensionality)))


def _config(dimensionality, num_ghost_cells, per_axis):
    interior = INTERIOR[:dimensionality]
    num_cells = interior[0] if dimensionality == 1 else StaticIntVector(*(list(interior) + [1] * (3 - dimensionality)))
    return SimulationConfig(
        dimensionality=dimensionality,
        num_cells=num_cells,
        num_ghost_cells=num_ghost_cells,
        boundary_settings=_boundary_settings(dimensionality, per_axis),
    )


def _num_vars(state_type, registered_variables):
    if state_type in (VELOCITY_ONLY, MAGNETIC_FIELD_ONLY):
        return 3
    return registered_variables.num_vars


def _random_state(num_vars, dimensionality, num_ghost_cells, specials=False, seed=0):
    """Random values of both signs on the padded grid; with ``specials`` also a NaN, an infinity and a negative zero
    in edge cells (their bits must be copied as they are)."""
    shape = (num_vars,) + tuple(n + 2 * num_ghost_cells for n in INTERIOR[:dimensionality])
    state = np.random.default_rng(seed).normal(size=shape).astype(np.float32)
    if not specials:
        return state
    g = num_ghost_cells
    state[(0,) + (g,) * dimensionality] = np.nan
    state[(num_vars - 1,) + (-g - 1,) * dimensionality] = np.inf
    state[(min(1, num_vars - 1), g) + (-g - 1,) * (dimensionality - 1)] = -0.0
    return state


def _bits(array):
    return np.asarray(array).view(np.uint32)


def _normal_index(axis, state_type):
    """The variable the diode clamps at a face of ``axis`` (None: plain open copy)."""
    if state_type == MAGNETIC_FIELD_ONLY:
        return None
    return axis - 1 if state_type == VELOCITY_ONLY else axis


def _reference_fill(state, num_ghost_cells, per_axis, state_type):
    """The ghost fill in NumPy, axis by axis as the handler does: edge copy at open and diode faces, wrap at periodic
    ones, then the normal velocity of a diode face limited to outflow."""
    state = np.array(state)
    g = num_ghost_cells
    for axis, settings in enumerate(per_axis, start=1):
        n = state.shape[axis]

        def at(start, stop, axis=axis):
            return _axis_slice(axis, start, stop, state.ndim)

        if settings.left_boundary == PERIODIC_BOUNDARY:
            state[at(0, g)] = state[at(n - 2 * g, n - g)]
            state[at(n - g, n)] = state[at(g, 2 * g)]
            continue
        for side, ghosts, edge, clamp in (
            (settings.left_boundary, (0, g), (g, g + 1), np.minimum),
            (settings.right_boundary, (n - g, n), (n - g - 1, n - g), np.maximum),
        ):
            state[at(*ghosts)] = state[at(*edge)]
            index = _normal_index(axis, state_type)
            if side == OPEN_BOUNDARY_DIODE and index is not None and index < state.shape[0]:
                ghost_cells = (index,) + at(*ghosts)[1:]
                state[ghost_cells] = clamp(state[ghost_cells], np.float32(0.0))
    return state


# -----------------------------------------------------------------------------
# F11: the masked open fill equals the scatter
# -----------------------------------------------------------------------------

@pytest.mark.parametrize("dimensionality", [1, 2, 3])
@pytest.mark.parametrize("num_ghost_cells", [1, 2, 3, 4])
@pytest.mark.parametrize("state_type", STATE_TYPES)
def test_masked_open_fill_equals_the_scatter(dimensionality, num_ghost_cells, state_type):
    """Per axis and through the boundary handler, the masked open fill gives the bits of the scatter."""
    config = _config(dimensionality, num_ghost_cells, [OPEN] * dimensionality)
    registered_variables = get_registered_variables(config)
    state = jnp.asarray(
        _random_state(_num_vars(state_type, registered_variables), dimensionality, num_ghost_cells, specials=True)
    )

    reference = state
    for axis in range(1, dimensionality + 1):
        np.testing.assert_array_equal(
            _bits(_open_left_boundary(state, num_ghost_cells, axis)),
            _bits(_scatter_open_left(state, num_ghost_cells, axis)),
        )
        np.testing.assert_array_equal(
            _bits(_open_right_boundary(state, num_ghost_cells, axis)),
            _bits(_scatter_open_right(state, num_ghost_cells, axis)),
        )
        reference = _scatter_open_right(_scatter_open_left(reference, num_ghost_cells, axis), num_ghost_cells, axis)

    filled = _boundary_handler(state, config, registered_variables, SimulationParams(), state_type)
    np.testing.assert_array_equal(_bits(filled), _bits(reference))


# -----------------------------------------------------------------------------
# F10: the diode
# -----------------------------------------------------------------------------

DIODE_CASES = {
    "1d-left": (1, [BoundarySettings1D(OPEN_BOUNDARY_DIODE, OPEN_BOUNDARY)]),
    "1d-right": (1, [BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY_DIODE)]),
    "1d-both": (1, [BoundarySettings1D(OPEN_BOUNDARY_DIODE, OPEN_BOUNDARY_DIODE)]),
    "2d-mixed": (
        2,
        [BoundarySettings1D(OPEN_BOUNDARY_DIODE, OPEN_BOUNDARY), BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY_DIODE)],
    ),
    "3d-all": (3, [BoundarySettings1D(OPEN_BOUNDARY_DIODE, OPEN_BOUNDARY_DIODE)] * 3),
    "3d-mixed": (
        3,
        [
            BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY_DIODE),
            PERIODIC,
            BoundarySettings1D(OPEN_BOUNDARY_DIODE, OPEN_BOUNDARY),
        ],
    ),
}


@pytest.mark.parametrize("case", list(DIODE_CASES))
@pytest.mark.parametrize("num_ghost_cells", [1, 3])
@pytest.mark.parametrize("state_type", STATE_TYPES)
def test_diode_limits_only_the_inflowing_normal_velocity(case, num_ghost_cells, state_type):
    """The diode fill equals the reference fill bit for bit, and against the open fill it changes only the normal
    velocity of the ghost cells of a diode face, only where it pointed inwards, to zero."""
    dimensionality, per_axis = DIODE_CASES[case]
    config = _config(dimensionality, num_ghost_cells, per_axis)
    registered_variables = get_registered_variables(config)
    state = _random_state(_num_vars(state_type, registered_variables), dimensionality, num_ghost_cells)
    params = SimulationParams()

    # The edge cells of a diode face carry inflow and outflow in a checkerboard (inflow only in 1-D).
    for axis, settings in enumerate(per_axis, start=1):
        index = _normal_index(axis, state_type)
        if index is None:
            continue
        for side, edge, inflow_sign in (
            (settings.left_boundary, num_ghost_cells, 1.0),
            (settings.right_boundary, state.shape[axis] - num_ghost_cells - 1, -1.0),
        ):
            if side != OPEN_BOUNDARY_DIODE:
                continue
            cells = (index,) + _axis_slice(axis, edge, edge + 1, state.ndim)[1:]
            parity = np.indices(state[cells].shape).sum(axis=0) % 2
            state[cells] = np.abs(state[cells]) * np.where(parity == 0, inflow_sign, -inflow_sign)

    filled = np.asarray(_boundary_handler(jnp.asarray(state), config, registered_variables, params, state_type))
    np.testing.assert_array_equal(_bits(filled), _bits(_reference_fill(state, num_ghost_cells, per_axis, state_type)))

    open_per_axis = [PERIODIC if settings == PERIODIC else OPEN for settings in per_axis]
    open_config = _config(dimensionality, num_ghost_cells, open_per_axis)
    opened = np.asarray(_boundary_handler(jnp.asarray(state), open_config, registered_variables, params, state_type))
    changed = _bits(filled) != _bits(opened)
    if state_type == MAGNETIC_FIELD_ONLY:
        assert not changed.any()
        return
    assert changed.any()

    g = num_ghost_cells
    interior = (slice(None),) + (slice(g, -g),) * dimensionality
    assert not changed[interior].any()
    normal_rows = {
        _normal_index(axis, state_type)
        for axis, settings in enumerate(per_axis, start=1)
        if OPEN_BOUNDARY_DIODE in settings
    }
    assert set(np.nonzero(changed.any(axis=tuple(range(1, changed.ndim))))[0]) <= normal_rows

    # On the ghost slab of a diode face (away from the other axes' ghost cells, which later fills overwrite), only
    # the normal velocity changes, and only an inflow, which becomes zero.
    for axis, settings in enumerate(per_axis, start=1):
        index = _normal_index(axis, state_type)
        for side, ghosts, inflow in (
            (settings.left_boundary, slice(0, g), lambda v: v > 0),
            (settings.right_boundary, slice(-g, None), lambda v: v < 0),
        ):
            slab = list(interior)
            slab[axis] = ghosts
            slab = tuple(slab)
            if side != OPEN_BOUNDARY_DIODE:
                assert not changed[slab].any()
                continue
            others = np.ones(changed.shape[0], bool)
            others[index] = False
            assert not changed[slab][others].any()
            open_velocity = opened[slab][index]
            diode_velocity = filled[slab][index]
            inflowing = inflow(open_velocity)
            np.testing.assert_array_equal(changed[slab][index], inflowing)
            assert np.all(diode_velocity[inflowing] == 0.0)


@pytest.mark.parametrize("dimensionality", [1, 2, 3])
def test_diode_without_the_normal_variable_is_open(dimensionality):
    """A state with one variable (the padded external potential) gets the plain open copy at a diode face."""
    num_ghost_cells = 2
    config = _config(dimensionality, num_ghost_cells, [BoundarySettings1D(OPEN_BOUNDARY_DIODE, OPEN_BOUNDARY_DIODE)]
                     * dimensionality)
    open_config = _config(dimensionality, num_ghost_cells, [OPEN] * dimensionality)
    registered_variables = get_registered_variables(config)
    state = jnp.asarray(_random_state(1, dimensionality, num_ghost_cells))
    params = SimulationParams()
    np.testing.assert_array_equal(
        _bits(_boundary_handler(state, config, registered_variables, params)),
        _bits(_boundary_handler(state, open_config, registered_variables, params)),
    )


@pytest.mark.parametrize("dimensionality", [1, 3])
def test_passive_scalars_fill_the_diode_like_open(dimensionality):
    num_ghost_cells = 3
    config = _config(dimensionality, num_ghost_cells, [BoundarySettings1D(OPEN_BOUNDARY_DIODE, OPEN_BOUNDARY_DIODE)]
                     * dimensionality)
    open_config = _config(dimensionality, num_ghost_cells, [OPEN] * dimensionality)
    scalars = jnp.asarray(_random_state(2, dimensionality, num_ghost_cells))
    filled = _fill_scalar_ghost_cells(scalars, config)
    np.testing.assert_array_equal(_bits(filled), _bits(_fill_scalar_ghost_cells(scalars, open_config)))
    assert not np.array_equal(_bits(filled), _bits(scalars))


def test_riemann_flux_scheme_takes_the_diode():
    """``finalize_config`` serves the diode wherever it serves open boundaries (the scheme with a Riemann flux
    refuses boundary types it has not been checked with)."""
    config = SimulationConfig(
        dimensionality=3,
        num_cells=StaticIntVector(8, 8, 8),
        solver_config=FD_RIEMANN_IDEAL_GAS,
        boundary_settings=BoundarySettings(*[BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY_DIODE)] * 3),
    )
    registered_variables = get_registered_variables(config)
    finalize_config(config, (registered_variables.num_vars, 8, 8, 8))


# -----------------------------------------------------------------------------
# Short 3-D runs
# -----------------------------------------------------------------------------

RUN_SCHEMES = {
    "FD WENO": (FINITE_DIFFERENCE, FDSolverConfig()),
    "FV VL2": (FINITE_VOLUME, FVSolverConfig(time_integrator=VL2, riemann_solver=HLLC)),
}


def _run(solver_mode, solver_config, boundary, flow):
    num_cells = 12
    config = SimulationConfig(
        dimensionality=3,
        num_cells=StaticIntVector(num_cells, num_cells, num_cells),
        solver_mode=solver_mode,
        solver_config=solver_config,
        boundary_settings=BoundarySettings(*[BoundarySettings1D(boundary, boundary)] * 3),
        progress_bar=False,
    )
    registered_variables = get_registered_variables(config)
    centers = get_helper_data(config).geometric_centers
    if flow == "outflow":
        # Away from the box centre along every axis: every face sees outflow.
        velocities = [2.0 * (centers[..., i] - 0.5) for i in range(3)]
    else:
        # A uniform flow along x enters through the left x face.
        velocities = [jnp.full(centers.shape[:-1], 0.5), jnp.zeros(centers.shape[:-1]),
                      jnp.zeros(centers.shape[:-1])]
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.ones(centers.shape[:-1]),
        velocity_x=velocities[0],
        velocity_y=velocities[1],
        velocity_z=velocities[2],
        gas_pressure=jnp.ones(centers.shape[:-1]),
    )
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=0.05, C_cfl=0.4, gamma=5.0 / 3.0)
    return np.asarray(time_integration(state, config, params, registered_variables))


@pytest.mark.parametrize("scheme", list(RUN_SCHEMES))
def test_diode_runs(scheme):
    """Outflow through every face: diode and open boundaries give the same bits. A uniform inflow: the diode run
    differs from the open one (which keeps the uniform state) and stays finite."""
    solver_mode, solver_config = RUN_SCHEMES[scheme]
    diode = _run(solver_mode, solver_config, OPEN_BOUNDARY_DIODE, "outflow")
    assert np.all(np.isfinite(diode))
    opened = _run(solver_mode, solver_config, OPEN_BOUNDARY, "outflow")
    # The diode leaves an outflow untouched, but the extra select can change how the compiler fuses the step, so the
    # two runs are only guaranteed to agree to rounding; on this suite's CPU backend they agree bit for bit.
    np.testing.assert_allclose(diode, opened, rtol=1e-5, atol=1e-6)
    if jax.default_backend() == "cpu":
        np.testing.assert_array_equal(_bits(diode), _bits(opened))

    diode = _run(solver_mode, solver_config, OPEN_BOUNDARY_DIODE, "inflow")
    opened = _run(solver_mode, solver_config, OPEN_BOUNDARY, "inflow")
    assert np.all(np.isfinite(diode))
    assert not np.array_equal(diode, opened)


# -----------------------------------------------------------------------------
# No whole-array collective for a fill of a split state
# -----------------------------------------------------------------------------

_COLLECTIVE = re.compile(
    r"= (\S+) (all-to-all|all-reduce|collective-permute|all-gather|reduce-scatter)(?:-start)?\("
)


def _collectives(function, state, sharding):
    """(kind, shape) of every collective in the compiled program of ``function`` on the split ``state``."""
    compiled = jax.jit(function, in_shardings=sharding, out_shardings=sharding).lower(state).compile()
    return [
        (kind, tuple(int(n) for n in re.match(r"\w+\[([\d,]*)\]", shape).group(1).split(",") if n))
        for shape, kind in _COLLECTIVE.findall(compiled.as_text())
    ]


def _whole_array_collectives(collectives):
    """The all-gathers / all-to-alls, and every collective thicker than one cell along each spatial axis."""
    return [
        (kind, shape) for kind, shape in collectives
        if kind in ("all-gather", "all-to-all") or min(shape[1:], default=1) > 1
    ]


@pytest.fixture(params=[True, False], ids=["shardy", "gspmd"])
def partitioner(request):
    previous = jax.config.jax_use_shardy_partitioner
    jax.config.update("jax_use_shardy_partitioner", request.param)
    yield
    jax.config.update("jax_use_shardy_partitioner", previous)


@pytest.mark.devices(4)
@pytest.mark.parametrize("layout", [(1, 4, 1, 1), (1, 2, 2, 1), (1, 1, 1, 4)])
@pytest.mark.parametrize("boundary", [OPEN_BOUNDARY, OPEN_BOUNDARY_DIODE])
def test_split_fill_has_no_whole_array_collective(partitioner, layout, boundary):
    """The boundary handler on a state split over four devices moves only edge slabs; the scatter fill it replaced
    gathers the whole array along the split axis (checked, so that the test can see the problem)."""
    num_ghost_cells = 4
    config = SimulationConfig(
        dimensionality=3,
        num_cells=StaticIntVector(24, 16, 8),
        num_ghost_cells=num_ghost_cells,
        boundary_settings=BoundarySettings(*[BoundarySettings1D(boundary, boundary)] * 3),
    )
    registered_variables = get_registered_variables(config)
    shape = (registered_variables.num_vars, 32, 24, 16)
    mesh = jax.make_mesh(layout, ("v", "x", "y", "z"), axis_types=(AxisType.Auto,) * 4,
                         devices=jax.devices()[:4])
    sharding = NamedSharding(mesh, PartitionSpec("v", "x", "y", "z"))
    state = jax.device_put(jnp.asarray(np.random.default_rng(0).normal(size=shape), jnp.float32), sharding)
    params = SimulationParams()

    collectives = _collectives(
        lambda s: _boundary_handler(s, config, registered_variables, params, CONSERVATIVE_GAS_STATE), state, sharding
    )
    assert collectives, "the split axis needs the edge slab of another device"
    assert _whole_array_collectives(collectives) == []

    split_axis = layout.index(4) if 4 in layout else 1

    def scatter_fill(s):
        return _scatter_open_right(_scatter_open_left(s, num_ghost_cells, split_axis), num_ghost_cells, split_axis)

    scatter_collectives = _whole_array_collectives(_collectives(scatter_fill, state, sharding))
    assert any(kind == "all-gather" for kind, _ in scatter_collectives)
