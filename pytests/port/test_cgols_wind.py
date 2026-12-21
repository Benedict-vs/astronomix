"""
The CGOLS wind in the time step of the port (``port/PORT_SPEC.md`` D5, task M1), in 64-bit floats.

The wind is a branch of ``explicit_sources``, so the stages of every scheme add it, with its schedule read at
``params.step_start_time``; its onset limit is a branch of ``source_time_step_limit``. These tests run it through
``time_integration`` (the source itself equals the fork's bit for bit, ``test_cgols_wind_golden.py``):

* ``test_central_sphere_injects_mdot_dt_and_edot_dt``: one fixed step of the finite-difference scheme (LSRK4, the
  CGOLS integrator) and of VL2 in a periodic box injects ``Mdot dt`` of mass and ``Edot dt`` of energy (summed over
  the grid, to rounding), with gravity off and on (a static external potential with ``SIMPLE_SOURCE``, the CGOLS
  coupling; for VL2 the cell-centred coupling of PORT_SPEC D6, whose stage sources include the explicit ones). With
  gravity on the energy is compared with the same step without the wind: the potential is flat around the sphere,
  so the two runs differ only by the wind.
* ``test_every_finite_volume_integrator_carries_the_wind``: RK2_SSP and MUSCL_HANCOCK add the wind as well (the
  fork's VL2-only restriction is gone).
* ``test_onset_limit_sets_the_time_step``: with ``timestep_limit`` the first step of a cold box is the onset limit
  ``(C_cfl dx)^(2/3) / (gamma (gamma - 1) q_max)^(1/3)``, with the rates at the start of the step.
* ``test_onset_limit_skipped_with_a_fixed_time_step``: with ``fixed_timestep`` the step is the fixed one even where
  it exceeds the onset limit (the fixed-step benchmarks keep their step).
* ``test_wind_reads_the_start_time_also_after_a_retry``: on a steep schedule the mass injected over a run with
  retried steps is the sum of ``Mdot(t_start) dt`` over the accepted attempts.
* ``test_pallas_equals_native``: a few adaptive steps with open boundaries and the wind on (central sphere; clusters
  with the local-box kernel and comoving ejecta), Pallas in interpret mode against native JAX, both schemes.
* ``test_sharded_equals_one_device``: the same runs on four CPU devices (the local-box kernel in its ``shard_map``)
  equal the one-device runs.
* ``test_finalize_*``: the wind is a 3D Cartesian option of every scheme.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_cgols_wind.py
"""

# general
import os
import sys

# testing
import pytest

# jax
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# numerics
import numpy as np

# astronomix constants
from astronomix import (
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    HLLC,
    LSRK4,
    MUSCL_HANCOCK,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PALLAS,
    PERIODIC_BOUNDARY,
    PIECEWISE_LINEAR,
    RK2_SSP,
    VAN_LEER,
    VL2,
)
from astronomix.option_classes.simulation_config import (
    SIMPLE_SOURCE,
    SPHERICAL,
    VARAXIS,
    XAXIS,
    YAXIS,
    ZAXIS,
    StaticFloatVector,
    StaticIntVector,
)
from astronomix._modules._cgols_wind.cgols_wind_options import (
    CENTRAL_SPHERE,
    CLUSTER_KERNEL_LOCAL_BOX,
    CLUSTER_MOMENTUM_CLUSTER,
    CLUSTER_SPHERES,
    cluster_box_cells,
)

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    FVSolverConfig,
    GravityConfig,
    PositivityConfig,
    SimulationConfig,
    SimulationParams,
)
from astronomix._modules._cgols_wind.cgols_wind_options import (
    CGOLSClusterParams,
    CGOLSWindConfig,
    CGOLSWindParams,
)

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
import astronomix._modules._cgols_wind._cgols_wind as wind_module

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from test_step_hooks import _exact_callback  # noqa: E402

pytestmark = pytest.mark.x64

GAMMA = 5.0 / 3.0
C_CFL = 0.4

#: The rates of the constant schedule and the radius of the central sphere.
MDOT = 5.0
EDOT = 50.0
INJECTION_RADIUS = 0.25

_NATIVE = BackendConfig(backend=NATIVE_JAX)
_PALLAS_INTERPRET = BackendConfig(backend=PALLAS, pallas_interpret=True)
_PERIODIC = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
_OPEN = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)

#: The schemes: the CGOLS finite-difference integrator and the CGOLS finite-volume scheme.
_SOLVERS = {
    "fd": (FINITE_DIFFERENCE, FDSolverConfig(time_integrator=LSRK4)),
    "vl2": (
        FINITE_VOLUME,
        FVSolverConfig(
            time_integrator=VL2,
            riemann_solver=HLLC,
            reconstruction=PIECEWISE_LINEAR,
            limiter=VAN_LEER,
            first_order_flux_correction=True,
        ),
    ),
    "rk2_ssp": (FINITE_VOLUME, FVSolverConfig(time_integrator=RK2_SSP)),
    "muscl_hancock": (FINITE_VOLUME, FVSolverConfig(time_integrator=MUSCL_HANCOCK)),
}
_SIMPLE_EXTERNAL = GravityConfig(self_gravity=False, self_gravity_version=SIMPLE_SOURCE, external_potential=True)


def _schedule(mass_rates=(MDOT, MDOT), energy_rates=(EDOT, EDOT), times=(0.0, 1.0)):
    return dict(
        schedule_times=jnp.asarray(times),
        schedule_mass_rates=jnp.asarray(mass_rates),
        schedule_energy_rates=jnp.asarray(energy_rates),
    )


def _clusters():
    """Four cluster slots about the box centre, one orbiting, one replaced at t = 0.02 (radius 2.4 cells)."""
    return CGOLSClusterParams(
        cluster_radius=0.15,
        birth_times=jnp.asarray([[0.0, 0.0, 0.0, 0.0], [0.02, 9.0, 9.0, 9.0]]),
        radii=jnp.asarray([[0.15, 0.2, 0.05, 0.25], [0.1, 0.0, 0.0, 0.0]]),
        azimuths=jnp.asarray([[0.3, 2.0, 4.0, 5.0], [1.0, 0.0, 0.0, 0.0]]),
        heights=jnp.asarray([[0.0, 0.05, -0.08, 0.1], [0.02, 0.0, 0.0, 0.0]]),
        angular_velocities=jnp.asarray([[0.0, 3.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]),
        rate_fractions=jnp.asarray([[1.0, 2.0, 1.0, 0.5], [1.5, 1.0, 1.0, 1.0]]),
    )


def _build(
    solver="fd",
    backend_config=_NATIVE,
    boundary=_PERIODIC,
    num_cells=(16, 16, 32),
    box_size=(1.0, 1.0, 2.0),
    gravity=False,
    wind=True,
    wind_config=None,
    schedule=None,
    density=1.0,
    gas_pressure=1.0,
    flow=0.0,
    t_start=0.0,
    t_end=1e-3,
    fixed_timestep=True,
    step_retry=False,
    per_step_update=None,
):
    """
    A 3D box with the central sphere (or ``wind_config``) at its centre. With ``gravity`` the static potential
    ``phi = 0.5 max(|z - z_c| - 0.5, 0)^2`` acts only more than 0.5 from the mid-plane, far from the sphere.

    Returns:
        The primitive state, the finalized configuration, the parameters and the registered variables.
    """
    solver_mode, solver_config = _SOLVERS[solver]
    if wind_config is None:
        wind_config = CGOLSWindConfig(cgols_wind=wind)
    config = SimulationConfig(
        dimensionality=3,
        box_size=StaticFloatVector(*box_size),
        num_cells=StaticIntVector(*num_cells),
        solver_mode=solver_mode,
        solver_config=solver_config,
        backend_config=backend_config,
        boundary_settings=BoundarySettings(boundary, boundary, boundary),
        positivity_config=PositivityConfig(step_retry=step_retry),
        gravity_config=_SIMPLE_EXTERNAL if gravity else GravityConfig(),
        cgols_wind_config=wind_config,
        fixed_timestep=fixed_timestep,
        num_timesteps=1,
        per_step_update=per_step_update,
    )
    registered_variables = get_registered_variables(config)
    axes = [(np.arange(n) + 0.5) * extent / n for n, extent in zip(num_cells, box_size)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    wind_params = CGOLSWindParams(
        injection_radius=INJECTION_RADIUS,
        clusters=_clusters(),
        **(schedule or _schedule()),
    )
    params = SimulationParams(t_start=t_start, t_end=t_end, gamma=GAMMA, C_cfl=C_CFL, cgols_wind_params=wind_params)
    if gravity:
        potential = 0.5 * np.maximum(np.abs(z - box_size[2] / 2) - 0.5, 0.0) ** 2
        params = params._replace(gravitational_potential=jnp.asarray(potential))
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(density * (1.0 + 0.1 * np.sin(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y))),
        velocity_x=jnp.asarray(flow * np.sin(2.0 * np.pi * y)),
        velocity_y=jnp.asarray(flow * np.cos(2.0 * np.pi * z / box_size[2])),
        velocity_z=jnp.asarray(flow * np.sin(2.0 * np.pi * x)),
        gas_pressure=jnp.asarray(gas_pressure * np.ones(num_cells)),
    )
    config = finalize_config(config, state.shape)
    return state, config, params, registered_variables


def _totals(primitive_state, config, registered_variables):
    """Total mass and total energy (thermal + kinetic) of a primitive state on the bare grid."""
    state = np.asarray(primitive_state)
    density = state[registered_variables.density_index]
    velocities = state[registered_variables.velocity_index.x : registered_variables.velocity_index.z + 1]
    pressure = state[registered_variables.pressure_index]
    cell_volume = config.grid_spacing**3
    energy = pressure / (GAMMA - 1.0) + 0.5 * density * np.sum(velocities**2, axis=0)
    return np.sum(density) * cell_volume, np.sum(energy) * cell_volume


def _run(check_finite=True, **options):
    """Run :func:`_build`'s problem; returns the initial state, the final state, the config and the registry."""
    state, config, params, registered_variables = _build(**options)
    final = np.asarray(time_integration(state, config, params, registered_variables))
    jax.effects_barrier()
    if check_finite:
        assert np.all(np.isfinite(final))
    return np.asarray(state), final, config, registered_variables


# -------------------------------------------------------------
# ==================== ↓ Budget of a step ↓ ===================
# -------------------------------------------------------------


@pytest.mark.parametrize("gravity", [False, True], ids=["no_gravity", "gravity"])
@pytest.mark.parametrize("solver", ["fd", "vl2"])
def test_central_sphere_injects_mdot_dt_and_edot_dt(solver, gravity):
    """One fixed step ``dt`` in a periodic box: the mass grows by ``Mdot dt`` and the energy by ``Edot dt``."""
    dt = 1e-3
    initial, final, config, registered_variables = _run(solver=solver, gravity=gravity, flow=0.0 if gravity else 0.2)
    mass_0, energy_0 = _totals(initial, config, registered_variables)
    mass_1, energy_1 = _totals(final, config, registered_variables)
    assert (mass_1 - mass_0) / (MDOT * dt) == pytest.approx(1.0, abs=1e-11)
    if not gravity:
        assert (energy_1 - energy_0) / (EDOT * dt) == pytest.approx(1.0, abs=1e-11)
        return

    # The same step without the wind: gravity changes the energy far from the sphere, the wind only near it.
    _, no_wind, _, _ = _run(solver=solver, gravity=True, wind=False)
    gravity_work = _totals(no_wind, config, registered_variables)[1] - energy_0
    velocity_z = no_wind[registered_variables.velocity_index.z]
    assert np.max(np.abs(velocity_z)) > 1e-5, "gravity did not act"
    assert gravity_work != 0.0
    assert (energy_1 - energy_0 - gravity_work) / (EDOT * dt) == pytest.approx(1.0, abs=1e-11)


@pytest.mark.parametrize("solver", ["rk2_ssp", "muscl_hancock"])
def test_every_finite_volume_integrator_carries_the_wind(solver):
    """The other finite-volume integrators add the wind in their stages too (one fixed step, periodic box)."""
    dt = 1e-3
    initial, final, config, registered_variables = _run(solver=solver, flow=0.2)
    mass_0, energy_0 = _totals(initial, config, registered_variables)
    mass_1, energy_1 = _totals(final, config, registered_variables)
    assert (mass_1 - mass_0) / (MDOT * dt) == pytest.approx(1.0, abs=1e-11)
    assert (energy_1 - energy_0) / (EDOT * dt) == pytest.approx(1.0, abs=1e-11)


# -------------------------------------------------------------
# ==================== ↑ Budget of a step ↑ ===================
# -------------------------------------------------------------

# -------------------------------------------------------------
# =============== ↓ Time step and start time ↓ ================
# -------------------------------------------------------------


def _step_probe(records, poison=False):
    """A ``config.per_step_update`` that records ``(params.step_start_time, dt)`` of every attempt. With ``poison``
    it returns a non-finite state for an attempt whose dt exceeds ``params.per_step_update_params`` (the step retry
    repeats it at half the step)."""

    def record(step_start_time, dt):
        records.append((float(step_start_time), float(dt)))

    def per_step_update(primitive_state, dt, current_time, config, params, helper_data, registered_variables):
        _exact_callback(record, params.step_start_time, dt)
        if not poison:
            return primitive_state
        return jnp.where(dt > params.per_step_update_params, jnp.nan, primitive_state)

    return per_step_update


@pytest.mark.parametrize("solver", ["fd", "vl2"])
def test_onset_limit_sets_the_time_step(solver):
    """
    A cold box (CFL step 0.4 dx / c ~ 0.6) with the wind switched on at the start: the first step is the onset limit
    ``(C_cfl dx)^(2/3) / (gamma (gamma - 1) q_max)^(1/3)``, ``q_max = Edot(t_start) / (rho V)`` at the sphere's
    centre, ``V = sum(w) dx^3``. Without ``timestep_limit`` the step is the CFL step.
    """
    t_start = 0.1
    schedule = _schedule(energy_rates=(0.0, 2.0 * EDOT))  # Edot(t_start) = 10, Edot(t_start + dt) larger
    records = []
    _run(
        solver=solver,
        boundary=_OPEN,
        num_cells=(16, 16, 16),
        box_size=(1.0, 1.0, 1.0),
        wind_config=CGOLSWindConfig(cgols_wind=True, timestep_limit=True),
        schedule=schedule,
        gas_pressure=1e-3,
        density=1.0,
        t_start=t_start,
        t_end=t_start + 0.02,
        fixed_timestep=False,
        per_step_update=_step_probe(records),
    )
    dx = 1.0 / 16.0
    axis = (np.arange(16) + 0.5) * dx - 0.5
    radius = np.sqrt(axis[:, None, None] ** 2 + axis[None, :, None] ** 2 + axis[None, None, :] ** 2)
    weights = np.clip((INJECTION_RADIUS + dx / 2 - radius) / dx, 0.0, 1.0)
    volume = np.sum(weights) * dx**3
    # The densest gas has 1.1 rho at the sphere's centre column; the lightest 0.9 rho limits.
    x, y = axis[:, None, None] + 0.5, axis[None, :, None] + 0.5
    density = 1.0 + 0.1 * np.sin(2.0 * np.pi * x) * np.cos(2.0 * np.pi * y)
    q_max = np.max(2.0 * EDOT * t_start / volume * weights / np.broadcast_to(density, weights.shape))
    expected = (C_CFL * dx) ** (2.0 / 3.0) / np.cbrt(GAMMA * (GAMMA - 1.0) * q_max)
    assert records[0][0] == t_start
    assert records[0][1] == pytest.approx(expected, rel=1e-12)

    # Without the limit the first step is the CFL step of the cold gas (which the injection then wrecks, so the
    # final state is not checked).
    records_without_limit = []
    _run(
        check_finite=False,
        solver=solver,
        boundary=_OPEN,
        num_cells=(16, 16, 16),
        box_size=(1.0, 1.0, 1.0),
        wind_config=CGOLSWindConfig(cgols_wind=True, timestep_limit=False),
        schedule=schedule,
        gas_pressure=1e-3,
        t_start=t_start,
        t_end=t_start + 0.2,
        fixed_timestep=False,
        per_step_update=_step_probe(records_without_limit),
    )
    assert records_without_limit[0][1] > 5.0 * expected


@pytest.mark.parametrize("solver", ["fd", "vl2"])
def test_onset_limit_skipped_with_a_fixed_time_step(solver):
    """
    The cold box of ``test_onset_limit_sets_the_time_step`` with the onset limit on, but a fixed step of 0.05, more
    than three times the limit there: the step taken is the fixed step (the state is not checked: the injection
    wrecks the cold gas at that step).
    """
    records = []
    _run(
        check_finite=False,
        solver=solver,
        boundary=_OPEN,
        num_cells=(16, 16, 16),
        box_size=(1.0, 1.0, 1.0),
        wind_config=CGOLSWindConfig(cgols_wind=True, timestep_limit=True),
        gas_pressure=1e-3,
        t_start=0.0,
        t_end=0.05,
        fixed_timestep=True,
        per_step_update=_step_probe(records),
    )
    # The limit at the start, as in test_onset_limit_sets_the_time_step (Edot = EDOT, the lightest gas 0.9 rho).
    dx = 1.0 / 16.0
    axis = (np.arange(16) + 0.5) * dx - 0.5
    radius = np.sqrt(axis[:, None, None] ** 2 + axis[None, :, None] ** 2 + axis[None, None, :] ** 2)
    weights = np.clip((INJECTION_RADIUS + dx / 2 - radius) / dx, 0.0, 1.0)
    q_max = EDOT / (np.sum(weights) * dx**3) / 0.9
    limit = (C_CFL * dx) ** (2.0 / 3.0) / np.cbrt(GAMMA * (GAMMA - 1.0) * q_max)
    assert 0.05 > 3.0 * limit
    assert [record[1] for record in records] == [pytest.approx(0.05, rel=1e-12)]


@pytest.mark.parametrize("solver", ["fd", "vl2"])
def test_wind_reads_the_start_time_also_after_a_retry(solver):
    """
    A steep schedule (``Mdot = 100 t``, ``Edot = 20 t``) in a periodic box; every attempt with a step above 3/4 of
    the first CFL step is poisoned, so the step retry repeats it at half the step. The mass injected over the run is
    the sum of ``Mdot(t_start) dt`` over the accepted attempts (the last attempt of each start time): the wind reads
    the start of the step in every stage of the accepted attempt, not the time of a rejected one.
    """
    schedule = _schedule(mass_rates=(0.0, 100.0), energy_rates=(0.0, 20.0))
    records = []
    state, config, params, registered_variables = _build(
        solver=solver,
        num_cells=(16, 16, 16),
        box_size=(1.0, 1.0, 1.0),
        schedule=schedule,
        flow=0.2,
        t_start=0.01,
        t_end=0.06,
        fixed_timestep=False,
        step_retry=True,
        per_step_update=_step_probe(records, poison=True),
    )
    # The run without poisoning gives the first CFL step; then the same program runs with the threshold at 3/4 of it.
    time_integration(state, config, params._replace(per_step_update_params=jnp.asarray(jnp.inf)), registered_variables)
    jax.effects_barrier()
    first_step = records[0][1]
    records.clear()
    params = params._replace(per_step_update_params=jnp.asarray(0.75 * first_step))
    final = np.asarray(time_integration(state, config, params, registered_variables))
    jax.effects_barrier()
    assert np.all(np.isfinite(final))

    accepted = {}
    num_retries = 0
    for start_time, dt in records:
        if start_time in accepted:
            num_retries += 1
            assert dt == pytest.approx(0.5 * accepted[start_time], rel=1e-12)
        accepted[start_time] = dt
    print(f"{len(records)} attempts, {num_retries} retries")
    assert num_retries >= 1 and len(accepted) >= 3
    assert sum(accepted.values()) == pytest.approx(0.05, rel=1e-12)
    expected_mass = sum(100.0 * start_time * dt for start_time, dt in accepted.items())
    mass_0, _ = _totals(state, config, registered_variables)
    mass_1, _ = _totals(final, config, registered_variables)
    assert (mass_1 - mass_0) / expected_mass == pytest.approx(1.0, abs=1e-11)


# -------------------------------------------------------------
# =============== ↑ Time step and start time ↑ ================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ================ ↓ Backends and devices ↓ ===================
# -------------------------------------------------------------

#: The wind configurations of the backend and device comparisons.
_WIND_CONFIGS = {
    "central": CGOLSWindConfig(cgols_wind=True, timestep_limit=True, injection_geometry=CENTRAL_SPHERE),
    "local_box": CGOLSWindConfig(
        cgols_wind=True,
        timestep_limit=True,
        injection_geometry=CLUSTER_SPHERES,
        cluster_momentum=CLUSTER_MOMENTUM_CLUSTER,
        cluster_kernel=CLUSTER_KERNEL_LOCAL_BOX,
        cluster_box_cells=cluster_box_cells(0.15, 1.0 / 16.0),
    ),
}


def _short_run_options(solver, wind):
    """A few adaptive steps from cold gas with open boundaries, the wind switching on (CGOLS-like onset)."""
    return dict(
        solver=solver,
        boundary=_OPEN,
        num_cells=(16, 16, 16),
        box_size=(1.0, 1.0, 1.0),
        wind_config=_WIND_CONFIGS[wind],
        schedule=_schedule(mass_rates=(0.0, 20.0), energy_rates=(0.0, 400.0), times=(0.0, 0.05)),
        gas_pressure=0.05,
        flow=0.1,
        t_start=0.01,
        t_end=0.025,
        fixed_timestep=False,
    )


def _relative_difference(state, reference):
    """The largest difference per variable relative to the variable's largest magnitude, over the variables."""
    scale = np.max(np.abs(reference), axis=tuple(range(1, reference.ndim)), keepdims=True)
    return float(np.max(np.abs(state - reference) / scale))


@pytest.mark.parametrize("wind", sorted(_WIND_CONFIGS))
@pytest.mark.parametrize("solver", ["fd", "vl2"])
def test_pallas_equals_native(solver, wind):
    """With the Pallas backend (interpret mode) the wind enters the fused stages' results as natively."""
    initial, native, config, registered_variables = _run(**_short_run_options(solver, wind))
    _, pallas, _, _ = _run(backend_config=_PALLAS_INTERPRET, **_short_run_options(solver, wind))
    assert _totals(native, config, registered_variables)[0] > _totals(initial, config, registered_variables)[0]
    difference = _relative_difference(pallas, native)
    print(f"{solver}/{wind}: largest relative difference Pallas vs native {difference:.3e}")
    assert difference < 1e-11


@pytest.fixture
def without_shardy():
    """The GSPMD partitioner for the duration of a test (the integer mesh axis names of the state need it)."""
    previous = jax.config.jax_use_shardy_partitioner
    jax.config.update("jax_use_shardy_partitioner", False)
    yield
    jax.config.update("jax_use_shardy_partitioner", previous)


@pytest.mark.devices(4)
@pytest.mark.parametrize("wind", sorted(_WIND_CONFIGS))
@pytest.mark.parametrize("solver", ["fd", "vl2"])
def test_sharded_equals_one_device(solver, wind, monkeypatch, without_shardy):
    """The short run on 2 x 2 devices equals the one-device run; the local-box kernel runs in its ``shard_map``."""
    state, config, params, registered_variables = _build(**_short_run_options(solver, wind))
    expected = np.asarray(time_integration(state, config, params, registered_variables))

    calls = []
    original = wind_module.shard_map

    def counting_shard_map(*args, **kwargs):
        calls.append(kwargs.get("mesh"))
        return original(*args, **kwargs)

    monkeypatch.setattr(wind_module, "shard_map", counting_shard_map)
    # The jit caches do not know the mesh context: trace the sharded run afresh.
    jax.clear_caches()
    mesh = jax.make_mesh(
        (1, 2, 2, 1), (VARAXIS, XAXIS, YAXIS, ZAXIS), axis_types=(AxisType.Auto,) * 4, devices=jax.devices()[:4]
    )
    sharding = NamedSharding(mesh, PartitionSpec(VARAXIS, XAXIS, YAXIS, ZAXIS))
    result = np.asarray(
        time_integration(jax.device_put(state, sharding), config, params, registered_variables, sharding=sharding)
    )
    jax.clear_caches()
    assert (len(calls) > 0) == (wind == "local_box")
    assert all(mesh_used.size == 4 for mesh_used in calls)
    difference = _relative_difference(result, expected)
    print(f"{solver}/{wind}: largest relative difference sharded vs one device {difference:.3e}")
    assert difference < 1e-12


# -------------------------------------------------------------
# ================ ↑ Backends and devices ↑ ===================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ===================== ↓ Configuration ↓ =====================
# -------------------------------------------------------------


@pytest.mark.parametrize("solver", sorted(_SOLVERS))
def test_finalize_accepts_every_scheme_in_3d(solver):
    """The fork's restriction of the finite-volume wind to VL2 is gone: every scheme carries it."""
    _, config, _, _ = _build(solver=solver)
    assert config.cgols_wind_config.cgols_wind


@pytest.mark.parametrize("case", ["2d", "spherical"])
def test_finalize_rejects_other_grids(case):
    """The wind's volumes are those of a 3D Cartesian grid."""
    if case == "2d":
        config = SimulationConfig(dimensionality=2, num_cells=16, cgols_wind_config=CGOLSWindConfig(cgols_wind=True))
        shape = (4, 16, 16)
    else:
        config = SimulationConfig(
            dimensionality=1,
            num_cells=16,
            geometry=SPHERICAL,
            solver_mode=FINITE_VOLUME,
            cgols_wind_config=CGOLSWindConfig(cgols_wind=True),
        )
        shape = (3, 16)
    with pytest.raises(ValueError, match="cgols_wind"):
        finalize_config(config, shape)
