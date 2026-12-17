"""
VL2 with a static external potential and the cell-centred ``SIMPLE_SOURCE`` coupling (``port/PORT_SPEC.md`` D6,
task FV1).

The fork's CGOLS finite-volume runs couple a static external potential (no self-gravity) to the VL2 stages through
the cell-centred source ``rho a`` / ``rho v . a``, evaluated at each stage's initial state and added after the
stage's flux update, with ``a = -grad(phi)`` from the second-order centred difference. Upstream forces Athena++'s
coupling for every VL2 gravity configuration and then runs the stages natively; the port keeps the cell-centred
coupling as an explicit choice (``self_gravity_version=SIMPLE_SOURCE``), on either backend.

* ``test_equals_fork``: the port reproduces the fork's final states (``make_golden_vl2_simple_gravity.py``, one
  fixed step and a few adaptive steps of a 16 x 16 x 32 problem) to rounding.
* ``test_pallas_stage_used_and_equals_native``: with the Pallas backend (interpret mode on the CPU) the fused stage
  runs with the simple source and gives the native result to rounding.
* ``test_uniform_gas_sign_and_magnitude``, ``test_isothermal_atmosphere_stays_near_equilibrium``: the source has the
  right sign and size, and a hydrostatic atmosphere stays near equilibrium.
* ``test_gravity_with_explicit_source``, ``test_isothermal_uniform_gas``: an explicit source in the same stages is
  added once with the stage's time step; an isothermal gas receives no energy source.
* ``test_acceleration_reads_the_ghost_layer``, ``test_potential_padded_once_per_step``: the gradient next to the
  domain edge reads the potential's ghost layer, and a step pads the potential at most once (not per stage).
* ``test_pallas_reverse_mode_equals_forward_mode``: with Pallas and ghost cells the reverse mode is finite and
  equals the forward mode.
* ``test_finalize_*``: ``finalize_config`` keeps ``SIMPLE_SOURCE`` for VL2 only for a static external potential
  without self-gravity; every other configuration is as upstream.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_vl2_simple_gravity.py
"""

# general
import os
import sys

# testing
import pytest

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np

# astronomix constants
from astronomix import (
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    HLL,
    HLLC,
    ISOTHERMAL,
    MUSCL_HANCOCK,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    OPEN_BOUNDARY_DIODE,
    PALLAS,
    PERIODIC_BOUNDARY,
    PIECEWISE_LINEAR,
    RK2_SSP,
    VAN_LEER,
    VL2,
)
from astronomix.option_classes.simulation_config import (
    ATHENA_SECOND_ORDER,
    FOURTH_ORDER_CONSERVATIVE,
    POSITIVITY_HARD_FLOOR,
    SIMPLE_SOURCE,
    StaticFloatVector,
    StaticIntVector,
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

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
import astronomix._finite_volume._integrators as fv_integrators
from astronomix._finite_volume._gravity_coupling import (
    _external_gravitational_acceleration,
    uses_vl2_athena_gravity,
    uses_vl2_simple_gravity_source,
)
from astronomix._finite_volume._integrators import vl2_step
from astronomix._modules._gravity._utils import _pad_external_potential
from astronomix.time_stepping._utils import _pad

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _vl2_gravity_cases as cases  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "vl2_simple_gravity.npz")

pytestmark = pytest.mark.x64

_NATIVE = BackendConfig(backend=NATIVE_JAX)
_PALLAS_INTERPRET = BackendConfig(backend=PALLAS, pallas_interpret=True)
_OPEN = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
_DIODE = BoundarySettings1D(OPEN_BOUNDARY_DIODE, OPEN_BOUNDARY_DIODE)
_PERIODIC = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)

#: The scheme of the CGOLS finite-volume runs on the new configuration API.
_CGOLS_FV_SOLVER = FVSolverConfig(
    time_integrator=VL2,
    riemann_solver=HLLC,
    reconstruction=PIECEWISE_LINEAR,
    limiter=VAN_LEER,
    first_order_flux_correction=True,
)
_SIMPLE_EXTERNAL = GravityConfig(self_gravity=False, self_gravity_version=SIMPLE_SOURCE, external_potential=True)

#: Rounding tolerance of the comparisons (relative to the largest value of each variable).
_ROUNDING = 1e-12


def _config(
    num_cells,
    box_size,
    backend_config=_NATIVE,
    gravity_config=_SIMPLE_EXTERNAL,
    boundary=_OPEN,
    solver_config=_CGOLS_FV_SOLVER,
    **kwargs,
):
    """A 3D VL2 configuration, by default of the CGOLS finite-volume scheme with open boundaries (not finalized)."""
    return SimulationConfig(
        dimensionality=3,
        box_size=StaticFloatVector(*box_size),
        num_cells=StaticIntVector(*num_cells),
        solver_mode=FINITE_VOLUME,
        solver_config=solver_config,
        positivity_config=PositivityConfig(per_step_mode=POSITIVITY_HARD_FLOOR),
        backend_config=backend_config,
        boundary_settings=BoundarySettings(boundary, boundary, boundary),
        gravity_config=gravity_config,
        **kwargs,
    )


def _run(fields, config, params):
    """Build the state of ``fields``, finalize ``config`` and integrate; returns the final state and the config."""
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
    final = time_integration(state, config, params, registered_variables)
    return np.asarray(final), config, registered_variables


def run_port_case(name, backend_config=_NATIVE):
    """One case of ``_vl2_gravity_cases`` with the port; returns the final primitive state and the config."""
    fixed_timestep, end_time = cases.CASES[name]
    fields = cases.initial_fields()
    config = _config(
        cases.NUM_CELLS,
        cases.BOX_SIZE,
        backend_config=backend_config,
        fixed_timestep=fixed_timestep,
        num_timesteps=1,
    )
    params = SimulationParams(
        t_end=end_time,
        gamma=cases.GAMMA,
        C_cfl=cases.C_CFL,
        minimum_density=cases.MINIMUM_DENSITY,
        minimum_pressure=cases.MINIMUM_PRESSURE,
        gravitational_potential=jnp.asarray(fields["potential"]),
    )
    final, config, _ = _run(fields, config, params)
    return final, config


def _relative_difference(state, reference):
    """The largest difference per variable relative to the variable's largest magnitude, over the variables."""
    scale = np.max(np.abs(reference), axis=tuple(range(1, reference.ndim)), keepdims=True)
    return float(np.max(np.abs(state - reference) / scale))


# -------------------------------------------------------------
# ==================== ↓ Port vs fork ↓ =======================
# -------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(cases.CASES))
def test_equals_fork(name):
    """The port's final state equals the fork's (golden, native JAX, float64) to rounding."""
    with np.load(GOLDEN_PATH) as golden:
        reference = golden[name]
    final, config = run_port_case(name)
    assert config.gravity_config.self_gravity_version == SIMPLE_SOURCE
    assert final.shape == reference.shape
    difference = _relative_difference(final, reference)
    print(f"{name}: largest relative difference port vs fork {difference:.3e}")
    assert difference < _ROUNDING


# -------------------------------------------------------------
# ==================== ↑ Port vs fork ↑ =======================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ================= ↓ Pallas stage in use ↓ ===================
# -------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(cases.CASES))
def test_pallas_stage_used_and_equals_native(name, monkeypatch):
    """With the Pallas backend (interpret mode) the fused VL2 stage runs with the simple source, and the result
    equals the native one to rounding."""
    calls = []
    fused_stage = fv_integrators._fv_stage_pallas

    def counting_stage(*args, **kwargs):
        calls.append(kwargs.get("stage_time_step"))
        return fused_stage(*args, **kwargs)

    monkeypatch.setattr(fv_integrators, "_fv_stage_pallas", counting_stage)
    # A fresh trace, so that the stage is looked up (and counted) again.
    jax.clear_caches()
    pallas_final, config = run_port_case(name, backend_config=_PALLAS_INTERPRET)
    assert uses_vl2_simple_gravity_source(config) and not uses_vl2_athena_gravity(config)
    # The predictor and the corrector of the step (traced once).
    assert len(calls) >= 2

    native_final, _ = run_port_case(name)
    difference = _relative_difference(pallas_final, native_final)
    print(f"{name}: largest relative difference Pallas vs native {difference:.3e}")
    assert difference < _ROUNDING


# -------------------------------------------------------------
# ================= ↑ Pallas stage in use ↑ ===================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ================= ↓ Physics of the source ↓ =================
# -------------------------------------------------------------

#: The grid of the physics tests: cubic cells of size 1/32, gravity along z.
_COLUMN_CELLS = (8, 8, 32)
_COLUMN_BOX = (0.25, 0.25, 1.0)
_GRAVITY = 1.0


def _column_fields(density, gas_pressure):
    """Fields at rest on the column grid with the potential ``g z``."""
    z = (np.arange(_COLUMN_CELLS[2]) + 0.5) / _COLUMN_CELLS[2] - 0.5
    z = np.broadcast_to(z, _COLUMN_CELLS)
    zeros = np.zeros(_COLUMN_CELLS)
    return {
        "density": np.broadcast_to(density(z), _COLUMN_CELLS),
        "velocity_x": zeros,
        "velocity_y": zeros,
        "velocity_z": zeros,
        "gas_pressure": np.broadcast_to(gas_pressure(z), _COLUMN_CELLS),
        "potential": _GRAVITY * z,
    }


def _column_params(fields, t_end, gamma=5.0 / 3.0):
    return SimulationParams(
        t_end=t_end,
        gamma=gamma,
        C_cfl=0.4,
        minimum_density=1e-6,
        minimum_pressure=1e-8,
        gravitational_potential=jnp.asarray(fields["potential"]),
    )


@pytest.mark.parametrize("backend_config", [_NATIVE, _PALLAS_INTERPRET], ids=["native", "pallas"])
def test_uniform_gas_sign_and_magnitude(backend_config):
    """
    Uniform gas at rest in the potential ``g z``, one fixed step ``dt``. Away from the z edges the fluxes vanish, so
    the step is the source alone: the predictor gives ``v = -g dt / 2``, the corrector ``rho v_z = -rho g dt`` and
    ``E += dt rho (-g dt / 2)(-g) = rho (g dt)^2 / 2``, the kinetic energy gained, so the pressure is unchanged.
    """
    density, pressure, dt = 2.0, 1.5, 1e-3
    fields = _column_fields(lambda z: np.full_like(z, density), lambda z: np.full_like(z, pressure))
    config = _config(_COLUMN_CELLS, _COLUMN_BOX, backend_config=backend_config, fixed_timestep=True, num_timesteps=1)
    final, config, registered_variables = _run(fields, config, _column_params(fields, dt))
    assert uses_vl2_simple_gravity_source(config)

    # The cells whose stencils (two cells per stage) never reach the z edges, where the potential's ghost layer
    # halves the acceleration.
    interior = final[..., 6:-6]
    velocity_z = interior[registered_variables.velocity_index.z]
    np.testing.assert_allclose(velocity_z, -_GRAVITY * dt, rtol=1e-12)
    np.testing.assert_allclose(interior[registered_variables.velocity_index.x], 0.0, atol=1e-15)
    np.testing.assert_allclose(interior[registered_variables.density_index], density, rtol=1e-14)
    np.testing.assert_allclose(interior[registered_variables.pressure_index], pressure, rtol=1e-12)
    # The gas falls towards lower potential (-z) everywhere, the edge cells included.
    assert np.all(final[registered_variables.velocity_index.z] < 0.0)


#: The heating rate (energy per volume and time) of ``_uniform_heating``.
_HEATING_RATE = 50.0


def _uniform_heating(conserved_state, dt, gamma, config, params, helper_data, registered_variables, **kwargs):
    """An explicit source in place of the modules' ones: the energy increment ``q dt`` in every cell."""
    return jnp.zeros_like(conserved_state).at[registered_variables.energy_index].set(_HEATING_RATE * dt)


@pytest.fixture
def uniform_heating(monkeypatch):
    """The VL2 stages add ``_uniform_heating`` as their explicit source. The jit caches are cleared before and
    after, so that no trace with or without the heating is reused across tests."""
    monkeypatch.setattr(fv_integrators, "has_explicit_sources", lambda config: True)
    monkeypatch.setattr(fv_integrators, "explicit_sources", _uniform_heating)
    jax.clear_caches()
    yield
    jax.clear_caches()


@pytest.mark.parametrize("backend_config", [_NATIVE, _PALLAS_INTERPRET], ids=["native", "pallas"])
def test_gravity_with_explicit_source(backend_config, uniform_heating):
    """
    Gravity and an explicit source in the same VL2 stages (the branch the CGOLS wind runs through): the uniform gas
    of ``test_uniform_gas_sign_and_magnitude``, heated at the rate ``q``, one fixed step ``dt``. Away from the z
    edges the gravity part is unchanged and the corrector adds ``q dt`` to the energy, so ``v_z = -g dt`` and the
    pressure rises by ``(gamma - 1) q dt``.
    """
    density, pressure, dt, gamma = 2.0, 1.5, 1e-3, 5.0 / 3.0
    fields = _column_fields(lambda z: np.full_like(z, density), lambda z: np.full_like(z, pressure))
    config = _config(_COLUMN_CELLS, _COLUMN_BOX, backend_config=backend_config, fixed_timestep=True, num_timesteps=1)
    final, config, registered_variables = _run(fields, config, _column_params(fields, dt, gamma=gamma))
    assert uses_vl2_simple_gravity_source(config)

    interior = final[..., 6:-6]
    np.testing.assert_allclose(interior[registered_variables.velocity_index.z], -_GRAVITY * dt, rtol=1e-12)
    np.testing.assert_allclose(interior[registered_variables.density_index], density, rtol=1e-14)
    np.testing.assert_allclose(
        interior[registered_variables.pressure_index], pressure + (gamma - 1.0) * _HEATING_RATE * dt, rtol=1e-12
    )


@pytest.mark.parametrize("backend_config", [_NATIVE, _PALLAS_INTERPRET], ids=["native", "pallas"])
def test_isothermal_uniform_gas(backend_config):
    """
    An isothermal gas has no energy equation, so the source adds only ``rho a`` to the momentum: uniform gas at
    rest in the potential ``g z``, one fixed step ``dt``, gives ``v_z = -g dt`` and the density unchanged away
    from the z edges.
    """
    density, dt = 2.0, 1e-3
    fields = _column_fields(lambda z: np.full_like(z, density), lambda z: np.full_like(z, 1.0))
    config = _config(
        _COLUMN_CELLS,
        _COLUMN_BOX,
        backend_config=backend_config,
        solver_config=_CGOLS_FV_SOLVER._replace(riemann_solver=HLL),
        equation_of_state=ISOTHERMAL,
        fixed_timestep=True,
        num_timesteps=1,
    )
    final, config, registered_variables = _run(fields, config, _column_params(fields, dt))
    assert uses_vl2_simple_gravity_source(config)
    # density and velocity only, no pressure row
    assert final.shape[0] == 4

    interior = final[..., 6:-6]
    np.testing.assert_allclose(interior[registered_variables.velocity_index.z], -_GRAVITY * dt, rtol=1e-12)
    np.testing.assert_allclose(interior[registered_variables.velocity_index.x], 0.0, atol=1e-15)
    np.testing.assert_allclose(interior[registered_variables.density_index], density, rtol=1e-14)


def test_isothermal_atmosphere_stays_near_equilibrium():
    """
    An isothermal atmosphere ``rho = exp(-g z / c^2)``, ``p = c^2 rho`` in the potential ``g z`` stays near rest
    for a few steps: its velocity stays far below the free-fall velocity ``g t`` it would reach without the source
    (the same atmosphere without the potential is the control).
    """
    sound_speed_squared = 1.0
    fields = _column_fields(
        lambda z: np.exp(-_GRAVITY * z / sound_speed_squared),
        lambda z: sound_speed_squared * np.exp(-_GRAVITY * z / sound_speed_squared),
    )
    t_end = 0.05
    final, config, registered_variables = _run(
        fields,
        _config(_COLUMN_CELLS, _COLUMN_BOX),
        _column_params(fields, t_end, gamma=1.4),
    )
    assert uses_vl2_simple_gravity_source(config)
    # Away from the z edges, where the open boundary is not in balance (a sound wave moves in from there).
    velocity_z = final[registered_variables.velocity_index.z][..., 8:-8]
    balanced = np.max(np.abs(velocity_z))

    no_gravity = GravityConfig()
    control, _, _ = _run(
        fields,
        _config(_COLUMN_CELLS, _COLUMN_BOX, gravity_config=no_gravity),
        _column_params(fields, t_end, gamma=1.4),
    )
    unbalanced = np.max(np.abs(control[registered_variables.velocity_index.z][..., 8:-8]))
    print(f"atmosphere: max |v_z| {balanced:.3e} with the source, {unbalanced:.3e} without, g t = {_GRAVITY * t_end}")
    assert unbalanced > 0.5 * _GRAVITY * t_end
    assert balanced < 1e-2 * _GRAVITY * t_end
    np.testing.assert_allclose(
        final[registered_variables.density_index][..., 8:-8],
        np.asarray(fields["density"])[..., 8:-8],
        rtol=1e-3,
    )


# -------------------------------------------------------------
# ================= ↑ Physics of the source ↑ =================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ============ ↓ Potential: ghost layer, one pad ↓ ============
# -------------------------------------------------------------


def _finalized_column(backend_config=_NATIVE, boundary=_OPEN):
    """The finalized column configuration, its registry and a state of the padded shape."""
    fields = _column_fields(lambda z: np.ones_like(z), lambda z: np.ones_like(z))
    config = _config(_COLUMN_CELLS, _COLUMN_BOX, backend_config=backend_config, boundary=boundary)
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
    padded_state = _pad(state, config)
    return fields, config, registered_variables, padded_state


def test_acceleration_reads_the_ghost_layer():
    """
    ``-grad(phi)`` of ``phi = g z``: ``-g`` inside; in the cells next to the z edges the centred difference reads
    the potential's ghost layer, which the open boundary fills with the edge value, so there it is ``-g / 2`` (no
    wrap-around into the opposite edge). The pre-padded potential gives the same field as the one on the bare
    grid (padded inside).
    """
    fields, config, registered_variables, padded_state = _finalized_column()
    params = _column_params(fields, 1.0)
    density = padded_state[registered_variables.density_index]
    padded_potential = _pad_external_potential(
        params.gravitational_potential, density, config, registered_variables, params
    )
    assert padded_potential.shape == density.shape

    from_padded = _external_gravitational_acceleration(
        density, config, params._replace(gravitational_potential=padded_potential), registered_variables
    )
    from_bare = _external_gravitational_acceleration(density, config, params, registered_variables)
    for axis in range(3):
        np.testing.assert_array_equal(np.asarray(from_padded[axis]), np.asarray(from_bare[axis]))

    ghosts = config.num_ghost_cells
    interior = (slice(ghosts, -ghosts),) * 3
    acceleration_z = np.asarray(from_padded[2])[interior]
    np.testing.assert_allclose(acceleration_z[..., 1:-1], -_GRAVITY, rtol=1e-12)
    np.testing.assert_allclose(acceleration_z[..., 0], -0.5 * _GRAVITY, rtol=1e-12)
    np.testing.assert_allclose(acceleration_z[..., -1], -0.5 * _GRAVITY, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(from_padded[0])[interior], 0.0, atol=1e-15)


def _count_potential_pads(jaxpr):
    """
    The number of calls of ``_pad_external_potential`` that pad (output shape differs from the input's) in a jaxpr
    and every jaxpr nested in it. Every call of the jitted function is an equation of its own, also when its trace
    is cached.
    """
    count = 0
    for equation in jaxpr.eqns:
        if equation.params.get("name") == "_pad_external_potential":
            count += equation.invars[0].aval.shape != equation.outvars[0].aval.shape
        for parameter in equation.params.values():
            nested = parameter if isinstance(parameter, (list, tuple)) else [parameter]
            for item in nested:
                if isinstance(item, jax.extend.core.ClosedJaxpr):
                    count += _count_potential_pads(item.jaxpr)
                elif isinstance(item, jax.extend.core.Jaxpr):
                    count += _count_potential_pads(item)
    return count


@pytest.mark.parametrize("backend_config", [_NATIVE, _PALLAS_INTERPRET], ids=["native", "pallas"])
def test_potential_padded_once_per_step(backend_config):
    """
    A VL2 step pads the potential at most once: with the pre-padded potential (as ``prepare_step_params`` hands it
    to the step) not at all, and with the potential on the bare grid once (once per step, not per stage).
    """
    fields, config, registered_variables, padded_state = _finalized_column(backend_config)
    params = _column_params(fields, 1.0)
    density = padded_state[registered_variables.density_index]
    padded_params = params._replace(
        gravitational_potential=_pad_external_potential(
            params.gravitational_potential, density, config, registered_variables, params
        )
    )

    def pads(step_params):
        def step(state):
            return vl2_step(state, 1e-3, 5.0 / 3.0, config, step_params, None, registered_variables)

        return _count_potential_pads(jax.make_jaxpr(step)(padded_state).jaxpr)

    assert pads(padded_params) == 0
    assert pads(params) == 1


# -------------------------------------------------------------
# ============ ↑ Potential: ghost layer, one pad ↑ ============
# -------------------------------------------------------------

# -------------------------------------------------------------
# ================ ↓ Reverse mode on Pallas ↓ =================
# -------------------------------------------------------------


def test_pallas_reverse_mode_equals_forward_mode():
    """
    The derivative of a VL2 step on the Pallas backend (interpret mode) with diode boundaries (ghost cells), with
    respect to the state and the potential: the reverse mode is finite and equals the forward mode. The fused stage
    writes the interior only, so the ghost cells of its output are filled before the sources convert the whole
    array.
    """
    fields, config, registered_variables, padded_state = _finalized_column(_PALLAS_INTERPRET, _DIODE)
    assert fv_integrators._fv_stage_pallas_supported(padded_state, config)
    params = _column_params(fields, 1.0)
    rng = np.random.default_rng(0)
    state = padded_state + 0.1 * rng.uniform(size=padded_state.shape)
    potential = params.gravitational_potential
    weights = rng.normal(size=padded_state.shape)

    def loss(state, potential):
        step_params = params._replace(gravitational_potential=potential)
        new_state = vl2_step(state, 1e-3, 5.0 / 3.0, config, step_params, None, registered_variables)
        return jnp.sum(weights * new_state)

    tangents = (rng.normal(size=state.shape), rng.normal(size=potential.shape))
    gradients = jax.grad(loss, argnums=(0, 1))(state, potential)
    assert all(np.all(np.isfinite(gradient)) for gradient in gradients)
    reverse = sum(float(jnp.vdot(gradient, tangent)) for gradient, tangent in zip(gradients, tangents))
    _, forward = jax.jvp(loss, (state, potential), tangents)
    np.testing.assert_allclose(reverse, float(forward), rtol=1e-10)


# -------------------------------------------------------------
# ================ ↑ Reverse mode on Pallas ↑ =================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ================== ↓ finalize_config rules ↓ ================
# -------------------------------------------------------------

_SHAPE = (5, 8, 8, 8)


def _finalized_gravity(solver_mode, solver_config, gravity_config, boundary=_OPEN):
    """The gravity config of a finalized 3D configuration."""
    config = SimulationConfig(
        dimensionality=3,
        num_cells=8,
        solver_mode=solver_mode,
        solver_config=solver_config,
        backend_config=_NATIVE,
        boundary_settings=BoundarySettings(boundary, boundary, boundary),
        gravity_config=gravity_config,
    )
    return finalize_config(config, _SHAPE).gravity_config


def test_finalize_keeps_simple_source_for_vl2_external_potential():
    """VL2, static external potential, no self-gravity, SIMPLE_SOURCE requested: kept."""
    gravity_config = _finalized_gravity(FINITE_VOLUME, _CGOLS_FV_SOLVER, _SIMPLE_EXTERNAL)
    assert gravity_config.self_gravity_version == SIMPLE_SOURCE
    assert gravity_config.gravity


def test_finalize_rejects_time_centred_energy_source_with_simple_source():
    """The time-centred energy source belongs to Athena++'s coupling."""
    with pytest.raises(ValueError, match="time_centred_energy_source"):
        _finalized_gravity(
            FINITE_VOLUME, _CGOLS_FV_SOLVER, _SIMPLE_EXTERNAL._replace(time_centred_energy_source=True)
        )


@pytest.mark.parametrize(
    "gravity_config, boundary",
    [
        # an external potential with the default coupling (upstream's default is not SIMPLE_SOURCE)
        (GravityConfig(external_potential=True), _OPEN),
        # an external potential with a conservative coupling of the finite-difference solver
        (GravityConfig(external_potential=True, self_gravity_version=FOURTH_ORDER_CONSERVATIVE), _OPEN),
        # self-gravity, also with SIMPLE_SOURCE requested
        (GravityConfig(self_gravity=True, self_gravity_version=SIMPLE_SOURCE), _PERIODIC),
        # self-gravity and an external potential with SIMPLE_SOURCE requested
        (GravityConfig(self_gravity=True, external_potential=True, self_gravity_version=SIMPLE_SOURCE), _PERIODIC),
    ],
    ids=["external_default", "external_conservative", "self_gravity_simple", "self_and_external_simple"],
)
def test_finalize_forces_athena_coupling_otherwise(gravity_config, boundary):
    """Every other VL2 gravity configuration gets Athena++'s coupling, as upstream."""
    finalized = _finalized_gravity(FINITE_VOLUME, _CGOLS_FV_SOLVER, gravity_config, boundary)
    assert finalized.self_gravity_version == ATHENA_SECOND_ORDER
    config = SimulationConfig(gravity_config=finalized)
    assert uses_vl2_athena_gravity(config) and not uses_vl2_simple_gravity_source(config)


@pytest.mark.parametrize("time_integrator", [RK2_SSP, MUSCL_HANCOCK], ids=["rk2_ssp", "muscl_hancock"])
@pytest.mark.parametrize("version", [SIMPLE_SOURCE, FOURTH_ORDER_CONSERVATIVE], ids=["simple", "default"])
def test_finalize_other_fv_integrators_unchanged(time_integrator, version):
    """RK2_SSP and MUSCL_HANCOCK take SIMPLE_SOURCE, as upstream."""
    solver_config = FVSolverConfig(time_integrator=time_integrator)
    gravity_config = GravityConfig(external_potential=True, self_gravity_version=version)
    assert _finalized_gravity(FINITE_VOLUME, solver_config, gravity_config).self_gravity_version == SIMPLE_SOURCE


@pytest.mark.parametrize("version", [SIMPLE_SOURCE, FOURTH_ORDER_CONSERVATIVE], ids=["simple", "default"])
def test_finalize_finite_difference_unchanged(version):
    """The finite-difference solver keeps the requested coupling, as upstream."""
    gravity_config = GravityConfig(external_potential=True, self_gravity_version=version)
    assert _finalized_gravity(FINITE_DIFFERENCE, FDSolverConfig(), gravity_config).self_gravity_version == version


# -------------------------------------------------------------
# ================== ↑ finalize_config rules ↑ ================
# -------------------------------------------------------------
