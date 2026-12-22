"""
The fused VL2 Pallas stage on a device mesh with ghost cells (``port/PORT_SPEC.md`` task FV2, fork feature F15).

Upstream runs the finite-volume stages natively when a device mesh splits a state with ghost cells, as the halo
exchange of its multi-device wrapper is periodic. The port runs the fused kernel on the shards: along a split axis it
updates every cell of the shard and locates it in the global array from the shard's origin
(``_pallas_call_sharded(pass_shard_layout=True)``); it passes the global ghost cells through with their stage values
and never flags them in the failure codes of the first-order flux correction, as on one device.

Four CPU devices (eight for the tests marked so), Pallas interpret mode, float64 unless stated, the finite-volume
scheme of the CGOLS runs (VL2, HLLC, van Leer limited PLM, first-order flux correction, hard floors) with a static
external potential (``SIMPLE_SOURCE``):

* ``test_sharded_run_equals_one_device``: splits (1, 2, 2, 1) and (1, 4, 1, 1), open and diode boundaries, with and
  without the flux correction, one fixed step and a few CFL steps, on grids whose shards the block tiles and on grids
  whose shards the wrapper extends to a block multiple; also two ghost layers more than the scheme needs, and RK2 SSP,
  whose stages are the same kernel. The fused kernel runs on the shards with their layout (not the native stages),
  and the final state equals the one-device run to rounding. A blast sits across the shard edges at the box centre
  (frozen or twice-updated shard-edge cells would show there), and the gas at the high-x edge is hot and dense next
  to cold thin gas at the low-x edge, so the halo that the periodic exchange wraps around the box differs strongly
  from the boundary values (global ghost cells that were updated, flagged or read as interior cells would show).
* ``test_mhd_sharded_run_equals_one_device``: the same for GLM MHD (HLLD, extended Dedner source).
* ``test_flux_correction_acts``: the first-order flux correction acts on this problem in the first step.
* ``test_explicit_source_after_the_stage``: an explicit source added after each stage, with the gravity source, on
  the mesh equals one device.
* ``test_stage_on_shards_equals_one_device``: the stage itself, with nonsense in the ghost cells that fails the
  positivity check, without and with a correction mask (flagged cells at the shard edges): the failure codes equal
  those of one device everywhere (no global ghost cell flagged), the interior equals one device, and the global
  ghost cells keep their stage values. On grids whose shards the block tiles and grids whose shards the wrapper
  extends, in float64 and float32, on mesh axes with string names in reversed order, and (eight devices) on splits
  (1, 2, 2, 2) and (1, 8, 1, 1).
* ``test_more_layouts_run_equals_one_device``: runs on those layouts (reversed names, float32, three split axes,
  eight shards).
* ``test_indivisible_split_runs_natively``, ``test_two_mesh_axes_on_one_array_axis_warn_and_run_natively``: a split
  the ghost-padded extent does not divide into, and an array axis split over two mesh axes, run the native stages
  with a warning, and still equal one device; a mesh that splits no spatial axis runs the kernel as one device does
  (``test_mesh_without_split_spatial_axis_runs_the_kernel_on_the_whole_array``).
* ``test_split_step_has_no_all_gather``: the compiled four-device step holds no all-gather and moves no whole shard.
* ``test_reverse_mode_equals_forward_mode``: through one step on the mesh the reverse mode equals the forward mode.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/port/test_vl2_sharded_ghost_cells.py

The eight-device tests skip on the suite's four CPU devices; ``XLA_FLAGS=--xla_force_host_platform_device_count=8``
runs them (the conftest puts the user's flags after its own).
"""

# general
import functools
import re
import warnings

# testing
import pytest

# jax
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

# numerics
import numpy as np

# astronomix constants
from astronomix import (
    DONOR_CELL,
    FINITE_VOLUME,
    HLLC,
    OPEN_BOUNDARY,
    OPEN_BOUNDARY_DIODE,
    PALLAS,
    PIECEWISE_LINEAR,
    RK2_SSP,
    VAN_LEER,
    VL2,
)
from astronomix.option_classes.simulation_config import (
    POSITIVITY_HARD_FLOOR,
    SIMPLE_SOURCE,
    VARAXIS,
    XAXIS,
    YAXIS,
    ZAXIS,
    StaticFloatVector,
    StaticIntVector,
)

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FVSolverConfig,
    GravityConfig,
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
import astronomix._finite_volume._integrators as fv_integrators
import astronomix._finite_volume._stage_pallas as stage_pallas
from astronomix._finite_volume._integrators import vl2_step
from astronomix._finite_volume._stage import _update_ghost_cells
from astronomix._modules._gravity._utils import _pad_external_potential
from astronomix._pallas_helpers import pallas_mesh_context
from astronomix.option_classes.presets import ATHENAPK_VL2
from astronomix.time_stepping._utils import _pad

pytestmark = [pytest.mark.x64, pytest.mark.devices(4)]

#: Cells per axis of the default grid (16 x 16 x 20 with the two ghost layers: shards of 8 x 8 and 4 x 16 cells,
#: which the block tiles), and a grid whose shards the wrapper extends (20 cells: shards of 10 x 10 and 5 x 20).
NUM_CELLS = (12, 12, 16)
EXTENDED_CELLS = (16, 16, 12)

#: The cell size (box extent = cells x cell size).
CELL_SIZE = 1.0 / 32.0

#: The block of the CGOLS runs.
BLOCK_SHAPE = (4, 4, 8)

#: The fixed time step of the one-step runs, and the end time of the CFL runs (a few steps).
TIME_STEP = 1.5e-4
CFL_END_TIME = 8e-4

GAMMA = 5.0 / 3.0

#: Rounding tolerance of a four-device result against one device, relative to each variable's largest magnitude.
ROUNDING = 1e-12

_OPEN = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
_DIODE = BoundarySettings1D(OPEN_BOUNDARY_DIODE, OPEN_BOUNDARY_DIODE)

SPLITS = {"2x2": (1, 2, 2, 1), "4x1": (1, 4, 1, 1)}


# -------------------------------------------------------------
# ======================= ↓ Problem ↓ =========================
# -------------------------------------------------------------


def _fields(num_cells):
    """The initial primitive fields and the external potential (float64, bare grid)."""
    x, y, z = np.meshgrid(*[np.arange(n) + 0.5 - 0.5 * n for n in num_cells], indexing="ij")  # in cells
    rng = np.random.default_rng(11)

    def noise():
        return 1.0 + 0.1 * rng.uniform(-1.0, 1.0, size=num_cells)

    # Hot dense gas in the last three cells along x, cold thin gas elsewhere: the halo that the periodic exchange
    # wraps around the box differs strongly from the boundary values at both x edges.
    edge = 0.5 * (1.0 + np.tanh(x - (0.5 * num_cells[0] - 3.0)))
    # A blast across the shard edges at the box centre (x = y = 0 lies on a shard edge for every split here).
    blast = np.exp(-(x**2 + y**2 + (z - 1.0) ** 2) / 2.0)
    density = (0.1 + 2.0 * edge) * noise()
    # The cold gas (Mach numbers of hundreds) makes the flux correction act.
    gas_pressure = (1e-7 + 50.0 * blast + 5.0 * edge) * noise()
    radius = CELL_SIZE * np.sqrt((x - 1.3) ** 2 + (y + 0.7) ** 2 + (z - 0.4) ** 2)
    return {
        "density": density,
        # The flow diverges from the box centre (a rarefaction into near vacuum across the shard edges).
        "velocity_x": 8.0 * np.tanh(x / 1.5) + 0.3 * rng.uniform(-1.0, 1.0, size=num_cells),
        "velocity_y": 0.3 * np.cos(0.5 * z) + 0.3 * rng.uniform(-1.0, 1.0, size=num_cells),
        "velocity_z": 0.4 * np.tanh(x / 2.0) - 0.1,
        "gas_pressure": gas_pressure,
        "potential": -0.5 / np.sqrt(radius**2 + 0.1**2),
    }


def _problem(
    num_cells,
    boundary,
    flux_correction,
    fixed_timestep=True,
    time_integrator=VL2,
    num_ghost_cells=None,
    reconstruction=PIECEWISE_LINEAR,
):
    """The finalized configuration, parameters, registry and initial state (bare grid) of the test problem (the
    corrector's ``reconstruction``: PLM, or PPM for the tests of ``test_vl2_ppm_sharded.py``)."""
    extra = {} if num_ghost_cells is None else {"num_ghost_cells": num_ghost_cells}
    config = SimulationConfig(
        dimensionality=3,
        box_size=StaticFloatVector(*(CELL_SIZE * n for n in num_cells)),
        num_cells=StaticIntVector(*num_cells),
        solver_mode=FINITE_VOLUME,
        solver_config=FVSolverConfig(
            time_integrator=time_integrator,
            riemann_solver=HLLC,
            reconstruction=reconstruction,
            limiter=VAN_LEER,
            first_order_flux_correction=flux_correction,
        ),
        positivity_config=PositivityConfig(per_step_mode=POSITIVITY_HARD_FLOOR),
        backend_config=BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_block_shape=BLOCK_SHAPE),
        boundary_settings=BoundarySettings(boundary, boundary, boundary),
        gravity_config=GravityConfig(self_gravity=False, self_gravity_version=SIMPLE_SOURCE, external_potential=True),
        fixed_timestep=fixed_timestep,
        num_timesteps=1,
        progress_bar=False,
        donate_state=False,
        **extra,
    )
    fields = _fields(num_cells)
    registered_variables = get_registered_variables(config)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(fields["density"]),
        velocity_x=jnp.asarray(fields["velocity_x"]),
        velocity_y=jnp.asarray(fields["velocity_y"]),
        velocity_z=jnp.asarray(fields["velocity_z"]),
        gas_pressure=jnp.asarray(fields["gas_pressure"]),
    )
    config = finalize_config(config, state.shape)
    params = SimulationParams(
        t_end=TIME_STEP if fixed_timestep else CFL_END_TIME,
        gamma=GAMMA,
        C_cfl=0.4,
        minimum_density=1e-4,
        minimum_pressure=1e-9,
        gravitational_potential=jnp.asarray(fields["potential"]),
    )
    return config, params, registered_variables, state


def _sharding(split, reversed_names=False):
    """
    The ``(var, x, y, z)`` sharding of a split over the first devices; with ``reversed_names`` on a mesh of the
    three spatial axes only, with string names in the reversed order (``("c", "b", "a")`` for z, y, x).
    """
    devices = jax.devices()[: int(np.prod(split))]
    if reversed_names:
        mesh = Mesh(
            np.array(devices).reshape(split[1:]).transpose(2, 1, 0), ("c", "b", "a"), axis_types=(AxisType.Auto,) * 3
        )
        return NamedSharding(mesh, PartitionSpec(None, "a", "b", "c"))
    mesh = jax.make_mesh(split, (VARAXIS, XAXIS, YAXIS, ZAXIS), axis_types=(AxisType.Auto,) * 4, devices=devices)
    return NamedSharding(mesh, PartitionSpec(VARAXIS, XAXIS, YAXIS, ZAXIS))


def _relative_difference(state, reference):
    """The largest difference per variable relative to the variable's largest magnitude, over the variables."""
    scale = np.max(np.abs(reference), axis=tuple(range(1, reference.ndim)), keepdims=True)
    return float(np.max(np.abs(state - reference) / scale))


@pytest.fixture
def without_shardy():
    """The GSPMD partitioner for the duration of a test (the mesh wrapper of the kernels needs it)."""
    previous = jax.config.jax_use_shardy_partitioner
    jax.config.update("jax_use_shardy_partitioner", False)
    yield
    jax.config.update("jax_use_shardy_partitioner", previous)


@pytest.fixture
def kernel_builds(monkeypatch):
    """
    The shard layouts of the fused stage kernel's builds (``None`` for a build without one), in a fresh trace;
    and the number of stages that took the fused kernel in the integrators. The jit caches are cleared before and
    after, so that no trace is reused across tests.
    """
    layouts = []
    stages = []
    build = stage_pallas._fv_stage_pallas_local
    fused_stage = fv_integrators._fv_stage_pallas

    def recording_build(*args, **kwargs):
        layouts.append(kwargs.get("shard_layout"))
        return build(*args, **kwargs)

    def counting_stage(*args, **kwargs):
        stages.append(1)
        return fused_stage(*args, **kwargs)

    monkeypatch.setattr(stage_pallas, "_fv_stage_pallas_local", recording_build)
    monkeypatch.setattr(fv_integrators, "_fv_stage_pallas", counting_stage)
    jax.clear_caches()
    yield layouts, stages
    jax.clear_caches()


def _run(problem, sharding=None):
    """The final state of ``problem`` on one device (``sharding`` None) or split by ``sharding``."""
    config, params, registered_variables, state = problem
    if sharding is not None:
        state = jax.device_put(state, sharding)
    final = time_integration(state, config, params, registered_variables, sharding=sharding)
    return np.asarray(final)


# -------------------------------------------------------------
# ======================= ↑ Problem ↑ =========================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ================= ↓ Four devices = one ↓ ====================
# -------------------------------------------------------------

#: (grid, boundary, flux correction, fixed step, integrator, ghost cells) of the runs. ``SLOW_RUNS`` are deselected
#: by default (``pytest -m ""`` runs them).
RUNS = {
    "open_fofc_step": (NUM_CELLS, _OPEN, True, True, VL2, None),
    "diode_fofc_cfl": (NUM_CELLS, _DIODE, True, False, VL2, None),
    "open_plain_cfl": (NUM_CELLS, _OPEN, False, False, VL2, None),
    "diode_plain_step_extended": (EXTENDED_CELLS, _DIODE, False, True, VL2, None),
    "open_fofc_step_extended": (EXTENDED_CELLS, _OPEN, True, True, VL2, None),
    "open_fofc_step_4_ghost_cells": ((12, 12, 8), _OPEN, True, True, VL2, 4),
    # RK2 SSP needs three ghost layers here; with four the 12 cells give 20, which split as the bare grid does.
    "open_rk2_ssp_step": (NUM_CELLS, _OPEN, False, True, RK2_SSP, 4),
}


SLOW_RUNS = ("open_plain_cfl", "diode_plain_step_extended", "open_fofc_step_4_ghost_cells", "open_rk2_ssp_step")


@pytest.mark.parametrize("split", list(SPLITS), ids=list(SPLITS))
@pytest.mark.parametrize(
    "run", [pytest.param(run, marks=[pytest.mark.slow] if run in SLOW_RUNS else []) for run in RUNS], ids=list(RUNS)
)
def test_sharded_run_equals_one_device(run, split, without_shardy, kernel_builds):
    """The fused stage runs on the shards (with their layout) and the result equals one device to rounding."""
    num_cells, boundary, flux_correction, fixed_timestep, time_integrator, num_ghost_cells = RUNS[run]
    problem = _problem(num_cells, boundary, flux_correction, fixed_timestep, time_integrator, num_ghost_cells)
    layouts, stages = kernel_builds

    expected = _run(problem)
    assert stages and all(layout is None for layout in layouts)
    layouts.clear()
    stages.clear()

    result = _run(problem, _sharding(SPLITS[split]))
    split_axes = {axis for axis, count in enumerate(SPLITS[split][1:]) if count > 1}
    assert stages, "the four-device run took the native stages"
    assert layouts and all(
        layout is not None and {axis for axis, entry in enumerate(layout) if entry is not None} == split_axes
        for layout in layouts
    ), "the fused kernel ran without the shard layout"

    assert np.all(np.isfinite(result))
    assert np.any(result != np.asarray(problem[3]))
    difference = _relative_difference(result, expected)
    print(f"{run} {split}: largest relative difference four devices vs one {difference:.3e}")
    assert difference < ROUNDING


@pytest.mark.slow
@pytest.mark.parametrize("split", list(SPLITS), ids=list(SPLITS))
def test_mhd_sharded_run_equals_one_device(split, without_shardy, kernel_builds):
    """GLM MHD (AthenaPK's VL2 with HLLD and the extended Dedner source), 8^3 cells with open boundaries (12 per
    axis with the ghost cells: shards of 6 x 6 and 3 x 12, which the wrapper extends), two fixed steps: the fused
    stage runs on the shards and equals one device to rounding."""
    layouts, _ = kernel_builds
    boundary = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
    config = SimulationConfig(
        dimensionality=3,
        mhd=True,
        num_cells=8,
        box_size=1.0,
        solver_mode=FINITE_VOLUME,
        solver_config=ATHENAPK_VL2,
        backend_config=BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_block_shape=BLOCK_SHAPE),
        boundary_settings=BoundarySettings(boundary, boundary, boundary),
        fixed_timestep=True,
        num_timesteps=2,
        progress_bar=False,
        donate_state=False,
    )
    registered_variables = get_registered_variables(config)
    rng = np.random.default_rng(21)
    shape = (8, 8, 8)
    fields = {
        "density": 1.0 + 0.5 * rng.uniform(size=shape),
        "gas_pressure": 1.0 + 0.5 * rng.uniform(size=shape),
    }
    for strength, name in zip((0.4, 0.3, 0.1), "xyz"):
        fields[f"velocity_{name}"] = 0.3 * rng.normal(size=shape)
        fields[f"magnetic_field_{name}"] = strength + 0.05 * rng.normal(size=shape)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        **{name: jnp.asarray(value) for name, value in fields.items()},
    )
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=2e-2, gamma=GAMMA)
    problem = (config, params, registered_variables, state)

    expected = _run(problem)
    layouts.clear()
    result = _run(problem, _sharding(SPLITS[split]))
    assert layouts and all(layout is not None for layout in layouts)
    assert np.all(np.isfinite(result)) and np.any(result != np.asarray(state))
    difference = _relative_difference(result, expected)
    print(f"MHD {split}: largest relative difference four devices vs one {difference:.3e}")
    assert difference < ROUNDING


def test_flux_correction_acts():
    """The first-order flux correction acts on the problem: one step with it differs from one step without it, in
    the cells around the rarefaction at the box centre."""
    with_correction = _run(_problem(NUM_CELLS, _OPEN, True))
    without_correction = _run(_problem(NUM_CELLS, _OPEN, False))
    difference = _relative_difference(with_correction, without_correction)
    print(f"largest relative difference with and without the flux correction {difference:.3e}")
    assert difference > 1e-3


#: The heating rate (energy per volume and time) of ``_uniform_heating``.
_HEATING_RATE = 50.0


def _uniform_heating(conserved_state, dt, gamma, config, params, helper_data, registered_variables, **kwargs):
    """An explicit source in place of the modules' ones: the energy increment ``q dt`` in every cell."""
    return jnp.zeros_like(conserved_state).at[registered_variables.energy_index].set(_HEATING_RATE * dt)


def test_explicit_source_after_the_stage(monkeypatch, without_shardy, kernel_builds):
    """An explicit source (uniform heating) added after each stage, with the gravity source: on the (1, 2, 2, 1) mesh
    the result equals one device, and the source acts."""
    layouts, _ = kernel_builds
    problem = _problem(NUM_CELLS, _DIODE, True)
    without_source = _run(problem)
    monkeypatch.setattr(fv_integrators, "has_explicit_sources", lambda config: True)
    monkeypatch.setattr(fv_integrators, "explicit_sources", _uniform_heating)
    jax.clear_caches()
    expected = _run(problem)
    layouts.clear()
    result = _run(problem, _sharding(SPLITS["2x2"]))
    assert layouts and all(layout is not None for layout in layouts)
    registered_variables = problem[2]
    pressure = registered_variables.pressure_index
    assert np.max(np.abs(expected[pressure] - without_source[pressure])) > 1e-3
    assert _relative_difference(result, expected) < ROUNDING


# -------------------------------------------------------------
# ================= ↑ Four devices = one ↑ ====================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ================= ↓ The stage on the shards ↓ ===============
# -------------------------------------------------------------


#: The device layouts of the stage test and of ``test_more_layouts_run_equals_one_device``: (split, mesh axes with
#: string names in reversed order, grid, ghost layers, precision, marks). The "aligned" grids give shards the wrapper
#: extends (10 -> 12 and 5 -> 8 cells); the 8-way split of 40 + 8 cells gives shards of 6.
LAYOUTS = {
    "2x2": ((1, 2, 2, 1), False, NUM_CELLS, None, "float64", []),
    "4x1": ((1, 4, 1, 1), False, NUM_CELLS, None, "float64", []),
    "2x2_aligned": ((1, 2, 2, 1), False, EXTENDED_CELLS, None, "float64", []),
    "4x1_aligned": ((1, 4, 1, 1), False, EXTENDED_CELLS, None, "float64", []),
    "2x2_aligned_float32": ((1, 2, 2, 1), False, EXTENDED_CELLS, None, "float32", []),
    "2x2_reversed_names": ((1, 2, 2, 1), True, EXTENDED_CELLS, None, "float64", []),
    "2x2x2": ((1, 2, 2, 2), False, NUM_CELLS, None, "float64", [pytest.mark.devices(8)]),
    "8x1": ((1, 8, 1, 1), False, (40, 12, 8), 4, "float64", [pytest.mark.devices(8)]),
}
LAYOUT_PARAMS = [pytest.param(name, marks=LAYOUTS[name][5], id=name) for name in LAYOUTS]


@pytest.mark.parametrize("layout", LAYOUT_PARAMS)
@pytest.mark.parametrize("corrector", [False, True], ids=["predictor", "corrector"])
def test_stage_on_shards_equals_one_device(corrector, layout, without_shardy):
    """
    One evaluation of the stage that reports its failure codes, on a state whose ghost cells hold gas that rushes
    out of the box at high speed (their own updates fail the positivity check), then one with a correction mask
    (the cells flagged on one device and a few more, shard edges included). Split against one device, for each:
    the codes are equal everywhere (on one device the ghost cells are never flagged), the interior is equal, and
    the global ghost cells the split kernel writes (those along a split axis) keep their stage values.
    """
    split, reversed_names, num_cells, num_ghost_cells, precision, _ = LAYOUTS[layout]
    with jax.enable_x64(precision == "float64"):
        config, params, registered_variables, state = _problem(
            num_cells, _OPEN, True, num_ghost_cells=num_ghost_cells
        )
        padded = np.array(_update_ghost_cells(_pad(state, config), config, params, registered_variables))
        assert padded.dtype == np.dtype(precision)
        ghosts = config.num_ghost_cells
        interior = (slice(None),) + (slice(ghosts, -ghosts),) * 3
        is_ghost = np.ones(padded.shape[1:], bool)
        is_ghost[interior[1:]] = False
        rng = np.random.default_rng(5)
        for axis, velocity in enumerate(registered_variables.velocity_index):
            outward = np.sign(np.arange(padded.shape[axis + 1]) - 0.5 * (padded.shape[axis + 1] - 1))
            shape = [1, 1, 1]
            shape[axis] = -1
            padded[velocity] = np.where(
                is_ghost, 400.0 * outward.reshape(shape) * rng.uniform(0.5, 1.0), padded[velocity]
            )
        padded[registered_variables.density_index] = np.where(
            is_ghost, 1e-3, padded[registered_variables.density_index]
        )
        padded = jnp.asarray(padded)
        base = None
        if corrector:
            base = padded * (1.0 + 0.01 * jnp.asarray(rng.uniform(-1.0, 1.0, size=padded.shape), padded.dtype))
        reconstruction = PIECEWISE_LINEAR if corrector else DONOR_CELL

        def stage(stage_state, base_state, mask):
            return stage_pallas._fv_stage_pallas_once(
                stage_state,
                base_state,
                mask,
                TIME_STEP,
                0.0,
                1.0,
                GAMMA,
                reconstruction,
                True,
                config,
                params,
                registered_variables,
            )

        expected_state, expected_codes = (np.asarray(array) for array in jax.jit(stage)(padded, base, None))
        if corrector:
            # Interior cells fail as well (the donor-cell predictor keeps them positive here).
            assert np.any(expected_codes[0][~is_ghost] != 0), "no interior cell fails, the test sees too little"
        # The correction mask: the flagged cells and a few interior cells more, among them the last cell before every
        # shard edge but not the first after it, so that the face between them is corrected only through the mask's
        # halo on the right shard.
        split_axes = [axis for axis, count in enumerate(split[1:]) if count > 1]
        flagged = (expected_codes[0] != 0) | (~is_ghost & (rng.uniform(size=is_ghost.shape) < 0.05))
        for axis in split_axes:
            shard_extent = padded.shape[axis + 1] // split[axis + 1]
            first_cells = np.zeros(is_ghost.shape, bool)
            first_cells[(slice(None),) * axis + ([shard * shard_extent for shard in range(1, split[axis + 1])],)] = True
            flagged &= ~first_cells
        for axis in split_axes:
            shard_extent = padded.shape[axis + 1] // split[axis + 1]
            edges = [shard * shard_extent - 1 for shard in range(1, split[axis + 1])]
            on_edges = np.zeros(is_ghost.shape, bool)
            on_edges[(slice(None),) * axis + (edges,)] = True
            flagged |= on_edges & ~is_ghost
        mask = jnp.asarray(flagged[None], padded.dtype)
        expected_masked_state, expected_masked_codes = (
            np.asarray(array) for array in jax.jit(stage)(padded, base, mask)
        )
        assert np.max(np.abs(expected_masked_state - expected_state)[interior]) > 0.0

        sharding = _sharding(split, reversed_names)
        with sharding.mesh, pallas_mesh_context(sharding.mesh, sharding.spec):
            assert stage_pallas._fv_stage_pallas_supported(padded, config)
            split_base = None if base is None else jax.device_put(base, sharding)
            split_state = jax.device_put(padded, sharding)
            results = [
                tuple(np.asarray(array) for array in jax.jit(stage)(split_state, split_base, split_mask))
                for split_mask in (None, jax.device_put(mask, sharding))
            ]

    # The kernel writes the global ghost cells along the split axes (with their stage values); along the axes that
    # are not split it writes the interior only, as on one device.
    written = np.ones(padded.shape[1:], bool)
    for axis in range(3):
        if axis not in split_axes:
            inside = np.zeros(padded.shape[axis + 1], bool)
            inside[ghosts:-ghosts] = True
            written &= inside.reshape([-1 if other == axis else 1 for other in range(3)])
    passed_through = written & is_ghost
    assert np.any(passed_through)
    tolerance = ROUNDING if precision == "float64" else 1e-6
    for (result_state, result_codes), (reference_state, reference_codes) in zip(
        results, [(expected_state, expected_codes), (expected_masked_state, expected_masked_codes)]
    ):
        np.testing.assert_array_equal(result_codes, reference_codes)
        assert np.all(reference_codes[0][is_ghost] == 0)
        assert _relative_difference(result_state[interior], reference_state[interior]) < tolerance
        np.testing.assert_array_equal(result_state[:, passed_through], np.asarray(padded)[:, passed_through])


#: The layouts of ``test_more_layouts_run_equals_one_device`` (the others: ``test_sharded_run_equals_one_device``).
RUN_LAYOUTS = ["2x2_reversed_names", "2x2_aligned_float32", "2x2x2", "8x1"]


@pytest.mark.parametrize("layout", [param for param in LAYOUT_PARAMS if param.id in RUN_LAYOUTS])
def test_more_layouts_run_equals_one_device(layout, without_shardy, kernel_builds):
    """One step with the flux correction and gravity (diode boundaries): mesh axes with string names in reversed
    order, float32, a split over three axes and an 8-way split. The fused kernel runs on the shards with their
    layout, and the result equals one device."""
    split, reversed_names, num_cells, num_ghost_cells, precision, _ = LAYOUTS[layout]
    layouts, _ = kernel_builds
    with jax.enable_x64(precision == "float64"):
        problem = _problem(num_cells, _DIODE, True, num_ghost_cells=num_ghost_cells)
        expected = _run(problem)
        assert expected.dtype == np.dtype(precision)
        layouts.clear()
        result = _run(problem, _sharding(split, reversed_names))
    split_axes = {axis for axis, count in enumerate(split[1:]) if count > 1}
    assert layouts and all(
        layout is not None and {axis for axis, entry in enumerate(layout) if entry is not None} == split_axes
        for layout in layouts
    )
    assert np.all(np.isfinite(result))
    difference = _relative_difference(result, expected)
    print(f"{layout}: largest relative difference to one device {difference:.3e}")
    assert difference < (ROUNDING if precision == "float64" else 1e-5)


def test_two_mesh_axes_on_one_array_axis_warn_and_run_natively(without_shardy, kernel_builds):
    """x split over two mesh axes (2 x 2 devices): the shard's origin is not defined, so the stages run natively
    with a warning, and the result equals one device."""
    layouts, stages = kernel_builds
    problem = _problem(NUM_CELLS, _OPEN, True)
    expected = _run(problem)
    layouts.clear()
    stages.clear()
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("p", "q"), axis_types=(AxisType.Auto,) * 2)
    with pytest.warns(UserWarning, match="over several mesh axes"):
        result = _run(problem, NamedSharding(mesh, PartitionSpec(None, ("p", "q"), None, None)))
    assert not stages and not layouts
    assert _relative_difference(result, expected) < ROUNDING


def test_mesh_without_split_spatial_axis_runs_the_kernel_on_the_whole_array(without_shardy, kernel_builds):
    """A four-device mesh with the state replicated (no spatial axis split): the fused kernel runs on the whole
    array as on one device (no shard layout, no warning), and the result equals one device."""
    layouts, stages = kernel_builds
    problem = _problem(NUM_CELLS, _OPEN, True)
    expected = _run(problem)
    layouts.clear()
    stages.clear()
    mesh = jax.make_mesh((1, 2, 2, 1), (VARAXIS, XAXIS, YAXIS, ZAXIS), axis_types=(AxisType.Auto,) * 4,
                         devices=jax.devices()[:4])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = _run(problem, NamedSharding(mesh, PartitionSpec()))
    assert not [warning for warning in caught if "Finite-volume Pallas stage" in str(warning.message)]
    assert stages and layouts and all(layout is None for layout in layouts)
    assert _relative_difference(result, expected) < ROUNDING


def test_indivisible_split_runs_natively(without_shardy, kernel_builds):
    """16 interior cells and 3 ghost layers give 22 cells per axis, which do not split into four shards: the stages
    run natively, with a warning, and the result equals one device."""
    layouts, stages = kernel_builds
    problem = _problem((16, 12, 8), _OPEN, True, num_ghost_cells=3)
    expected = _run(problem)
    layouts.clear()
    stages.clear()
    with pytest.warns(UserWarning, match="does not split into 4 shards"):
        result = _run(problem, _sharding(SPLITS["4x1"]))
    assert not stages and not layouts
    assert _relative_difference(result, expected) < ROUNDING


# -------------------------------------------------------------
# ================= ↑ The stage on the shards ↑ ===============
# -------------------------------------------------------------

# -------------------------------------------------------------
# ============== ↓ Collectives and derivatives ↓ ==============
# -------------------------------------------------------------

_COLLECTIVE = re.compile(
    r"= \(?\w+\[([\d,]*)\][^=]*? (all-to-all|all-reduce|collective-permute|all-gather|reduce-scatter)(?:-start)?\("
)


def _collectives(hlo_text):
    """(kind, number of elements of its (first) result, replica groups or None) of every collective in a compiled
    HLO module."""
    collectives = []
    for line in hlo_text.splitlines():
        match = _COLLECTIVE.search(line)
        if match is None:
            continue
        groups = re.search(r"replica_groups=\{(\{[\d,]*\}(?:,\{[\d,]*\})*)\}", line)
        if groups is not None:
            groups = [group.split(",") for group in re.findall(r"\{([\d,]*)\}", groups.group(1))]
        collectives.append((match.group(2), int(np.prod([int(n) for n in match.group(1).split(",") if n])), groups))
    return collectives


def _padded_step_problem(split):
    """The ghost-padded state and potential of the problem, split by ``split``, and the step's arguments."""
    config, params, registered_variables, state = _problem(NUM_CELLS, _DIODE, True)
    padded = _update_ghost_cells(_pad(state, config), config, params, registered_variables)
    potential = _pad_external_potential(
        params.gravitational_potential,
        padded[registered_variables.density_index],
        config,
        registered_variables,
        params,
    )
    sharding = _sharding(split)
    potential_sharding = NamedSharding(sharding.mesh, PartitionSpec(*sharding.spec[1:]))
    params = params._replace(gravitational_potential=jax.device_put(potential, potential_sharding))
    return jax.device_put(padded, sharding), config, params, registered_variables, sharding


@pytest.mark.parametrize("split", list(SPLITS), ids=list(SPLITS))
def test_split_step_has_no_all_gather(split, without_shardy, kernel_builds):
    """The compiled four-device VL2 step (flux correction, gravity, diode boundaries) runs the fused kernel on the
    shards and moves only halos and edge slabs between the devices: no all-gather, all-to-alls only between pairs of
    neighbours, no collective as large as a shard."""
    layouts, _ = kernel_builds
    state, config, params, registered_variables, sharding = _padded_step_problem(SPLITS[split])
    step = jax.jit(
        functools.partial(
            vl2_step, gamma=GAMMA, config=config, helper_data=None, registered_variables=registered_variables
        ),
        out_shardings=sharding,
    )
    with sharding.mesh, pallas_mesh_context(
        sharding.mesh, sharding.spec, config.backend_config.halo_exchange, multi_axis_roll=True
    ):
        hlo_text = step.lower(state, dt=TIME_STEP, params=params).compile().as_text()
    assert layouts and all(layout is not None for layout in layouts)

    collectives = _collectives(hlo_text)
    kinds = {kind for kind, _, _ in collectives}
    assert kinds & {"collective-permute", "all-to-all"}, "no halo exchange in the program"
    assert "all-gather" not in kinds
    # The pairwise halo exchange is an all-to-all within pairs of neighbours (``_pairwise_halos``).
    assert all(
        groups is not None and all(len(group) == 2 for group in groups)
        for kind, _, groups in collectives
        if kind == "all-to-all"
    )
    # Halos and edge slabs only: every collective moves less than a whole shard.
    shard_size = state.size // int(np.prod(SPLITS[split]))
    assert max(size for _, size, _ in collectives) < shard_size


def test_reverse_mode_equals_forward_mode(without_shardy):
    """Through one VL2 step on the (1, 2, 2, 1) mesh (fused stages on the shards, flux correction, gravity): the
    reverse mode is finite and equals the forward mode, with respect to the state and the potential."""
    state, config, params, registered_variables, sharding = _padded_step_problem(SPLITS["2x2"])
    rng = np.random.default_rng(0)
    weights = jax.device_put(jnp.asarray(rng.normal(size=state.shape)), sharding)
    potential = params.gravitational_potential

    def loss(state, potential):
        new_state = vl2_step(
            state,
            TIME_STEP,
            GAMMA,
            config,
            params._replace(gravitational_potential=potential),
            None,
            registered_variables,
        )
        return jnp.sum(weights * new_state)

    tangents = (
        jax.device_put(jnp.asarray(rng.normal(size=state.shape)), sharding),
        jax.device_put(jnp.asarray(rng.normal(size=potential.shape)), potential.sharding),
    )
    with sharding.mesh, pallas_mesh_context(sharding.mesh, sharding.spec, multi_axis_roll=True):
        assert stage_pallas._fv_stage_pallas_supported(state, config)
        gradients = jax.jit(jax.grad(loss, argnums=(0, 1)))(state, potential)
        _, forward = jax.jit(lambda primals, tangents: jax.jvp(loss, primals, tangents))((state, potential), tangents)
    assert all(np.all(np.isfinite(np.asarray(gradient))) for gradient in gradients)
    reverse = sum(float(jnp.vdot(gradient, tangent)) for gradient, tangent in zip(gradients, tangents))
    np.testing.assert_allclose(reverse, float(forward), rtol=1e-10)


# -------------------------------------------------------------
# ============== ↑ Collectives and derivatives ↑ ==============
# -------------------------------------------------------------
