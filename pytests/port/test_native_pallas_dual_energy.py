"""
The native WENO flux against its Pallas kernel where the dual-energy switch is active (port task O3).

Where the internal energy recovered from the total energy is below ``DUAL_ENERGY_ETA`` of the total energy, both take
the pressure from the separately advected ``g``. In the energy flux ``(E + p) v`` the kernel then uses the stored
``E``, the native flux one rebuilt from the switched pressure, ``g + KE (+ ME)``. The two differ by ``(g - e_E) v``,
so only where the switch is active and ``g`` is not the recovered value (within every step: ``g`` is advected first).
Report: ``port/NATIVE_PALLAS_DUAL_ENERGY.md``.

* ``test_native_equals_pallas_with_active_switch`` and ``test_native_equals_pallas_after_one_step`` state the rule of
  the code base (native = Pallas to rounding). They fail today and are strict xfails: whoever fixes one side has to
  remove the mark.
* The other tests pass: the two agree with the switch inactive or ``g = e_E`` (the states of the earlier
  comparisons), and with the stored ``E`` in the native energy flux.

Pallas in interpret mode, float64, on the CPU::

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_native_pallas_dual_energy.py
"""

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np

# testing
import pytest

# astronomix constants
from astronomix import LSRK4, NATIVE_JAX, PALLAS, PERIODIC_BOUNDARY
from astronomix._fluid_equations._dual_energy_switch import DUAL_ENERGY_ETA
from astronomix.option_classes.simulation_config import FINITE_DIFFERENCE, StaticFloatVector, StaticIntVector

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    SimulationConfig,
    SimulationParams,
)

# astronomix functions
from astronomix import construct_primitive_state, finalize_config, get_registered_variables, time_integration
from astronomix._finite_difference._interface_fluxes import _weno

pytestmark = pytest.mark.x64

GAMMA = 5.0 / 3.0
GRIDS = {1: (24,), 2: (12, 16), 3: (8, 8, 12)}

#: Fraction of cells below the switch threshold, their Mach number (e / E = 1.8e-4) and ``g / e_E`` in them.
COLD_FRACTION, COLD_MACH, INTERNAL_ENERGY_RATIO = 0.3, 100.0, 1.1

#: Agreement asked of the two backends: max |difference| over max |value| per variable.
ROUNDING = 1e-10

ACTIVE_SWITCH_MISMATCH = pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="energy flux in cells with an active dual-energy switch: the kernel uses the stored E, the native flux "
    "g + KE; relative difference 2e-5 to 1.1e-3 for g = 1.1 e_E (port/NATIVE_PALLAS_DUAL_ENERGY.md)",
)


def _config(num_cells, backend, positivity_preserving, mhd=False):
    """A periodic finite-difference configuration with dual energy, not finalized."""
    periodic = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    dimensionality = len(num_cells)
    block = (4,) * dimensionality + (1,) * (3 - dimensionality)
    if dimensionality == 1:
        grid = dict(num_cells=num_cells[0], box_size=num_cells[0] / 16.0, boundary_settings=periodic)
    else:
        grid = dict(
            num_cells=StaticIntVector(*(num_cells + (-1,))[:3]),
            box_size=StaticFloatVector(*(n / 16.0 for n in (num_cells + (1,))[:3])),
            boundary_settings=BoundarySettings(*[periodic] * dimensionality),
        )
    return SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        dimensionality=dimensionality,
        mhd=mhd,
        backend_config=BackendConfig(backend=backend, pallas_interpret=True, pallas_block_shape=block),
        solver_config=FDSolverConfig(
            time_integrator=LSRK4, weno_positivity_preserving=positivity_preserving, dual_energy=True
        ),
        fixed_timestep=True,
        num_timesteps=1,
        progress_bar=False,
        **grid,
    )


def _conserved_state(num_cells, cold_fraction, ratio, registered_variables, mhd=False):
    """
    Random conserved gas (and field) rows, ``g`` and the switched cells: ``|v| ~ 1``, warm cells with
    ``e / KE = 0.4``, a fraction ``cold_fraction`` of Mach ``COLD_MACH`` with ``g = ratio * e_E``.
    """
    rng = np.random.default_rng(0)
    components = 3 if mhd else len(num_cells)
    density = np.exp(0.5 * rng.normal(size=num_cells))
    velocity = 1.0 + 0.3 * rng.normal(size=(components,) + num_cells)
    kinetic = 0.5 * density * np.sum(velocity**2, axis=0)
    order = rng.permutation(kinetic.size).reshape(num_cells)
    cold = order < round(cold_fraction * kinetic.size)
    internal = np.where(cold, kinetic / (0.5 * GAMMA * (GAMMA - 1.0) * COLD_MACH**2), 0.4 * kinetic)

    state = np.zeros(((8 if mhd else components + 2),) + num_cells)
    momentum_index = registered_variables.momentum_index
    momentum_rows = [momentum_index] if components == 1 else list(momentum_index)[:components]
    state[registered_variables.density_index] = density
    state[momentum_rows] = density * velocity
    state[registered_variables.energy_index] = kinetic + internal
    if mhd:
        field = 0.05 * rng.normal(size=(3,) + num_cells)
        state[list(registered_variables.magnetic_index)[:3]] = field
        state[registered_variables.energy_index] += 0.5 * np.sum(field**2, axis=0)
    return jnp.asarray(state), jnp.asarray(np.where(cold, ratio * internal, internal)), cold


def _flux_difference(num_cells, positivity_preserving, cold_fraction, ratio, mhd=False):
    """The largest relative difference of the native and the kernel flux over the axes, and the switched fraction."""
    fluxes = []
    for backend in (NATIVE_JAX, PALLAS):
        config = _config(num_cells, backend, positivity_preserving, mhd)
        registered_variables = get_registered_variables(config)
        config = finalize_config(config, (registered_variables.num_vars,) + num_cells)
        params = SimulationParams(gamma=GAMMA, minimum_density=1e-10, minimum_pressure=1e-14)
        state, internal_energy, cold = _conserved_state(
            num_cells, cold_fraction, ratio, registered_variables, mhd
        )
        # the WENO flux sees the rows in front of the interface field and of g (_evolve_state)
        registered_variables = registered_variables._replace(num_vars=state.shape[0], internal_energy_index=-1)
        fluxes.append(
            np.stack(
                [
                    np.asarray(
                        _weno._weno_flux(
                            state,
                            params,
                            config,
                            registered_variables,
                            axis=axis,
                            internal_energy_density=internal_energy,
                        )
                    )
                    for axis in range(len(num_cells))
                ]
            )
        )
    # the switch acts in exactly the cold cells
    kinetic = 0.5 * jnp.sum(state[jnp.array(_momentum_rows(registered_variables, state, mhd))] ** 2, axis=0) / state[0]
    magnetic = 0.5 * jnp.sum(state[jnp.array(list(registered_variables.magnetic_index)[:3])] ** 2, axis=0) if mhd else 0.0
    energy = state[registered_variables.energy_index]
    switched = np.asarray(energy - kinetic - magnetic <= DUAL_ENERGY_ETA * energy)
    np.testing.assert_array_equal(switched, cold)
    native, kernel = fluxes
    scale = np.max(np.abs(native), axis=tuple(range(2, native.ndim)), keepdims=True)
    return float(np.max(np.abs(kernel - native) / np.maximum(scale, 1e-300))), switched.mean()


def _momentum_rows(registered_variables, state, mhd):
    """The rows of the momentum components."""
    components = 3 if mhd else state.ndim - 1
    index = registered_variables.momentum_index
    return [index] if components == 1 else list(index)[:components]


@pytest.mark.parametrize("positivity_preserving", [True, False])
@pytest.mark.parametrize("dimensionality", [1, 2, 3])
@pytest.mark.parametrize("cold_fraction, ratio", [(0.0, 1.0), (COLD_FRACTION, 1.0)], ids=["inactive", "g_equal"])
def test_native_equals_pallas_without_a_difference_of_g(cold_fraction, ratio, dimensionality, positivity_preserving):
    """Control: no switched cell, or switched cells whose ``g`` is the recovered internal energy."""
    difference, switched = _flux_difference(GRIDS[dimensionality], positivity_preserving, cold_fraction, ratio)
    assert switched == pytest.approx(cold_fraction, abs=0.05)
    assert difference <= ROUNDING


@ACTIVE_SWITCH_MISMATCH
@pytest.mark.parametrize("positivity_preserving", [True, False])
@pytest.mark.parametrize("dimensionality", [1, 2, 3])
def test_native_equals_pallas_with_active_switch(dimensionality, positivity_preserving):
    """A third of the cells switched, ``g`` 10 % above the recovered internal energy (hydrodynamics)."""
    difference, _ = _flux_difference(
        GRIDS[dimensionality], positivity_preserving, COLD_FRACTION, INTERNAL_ENERGY_RATIO
    )
    assert difference <= ROUNDING, difference


@ACTIVE_SWITCH_MISMATCH
def test_native_equals_pallas_with_active_switch_mhd():
    """The same in ideal MHD (without the positivity preservation, whose joint limiter is a separate kernel)."""
    difference, _ = _flux_difference(GRIDS[3], False, COLD_FRACTION, INTERNAL_ENERGY_RATIO, mhd=True)
    assert difference <= ROUNDING, difference


@pytest.mark.parametrize("positivity_preserving", [True, False])
@pytest.mark.parametrize("dimensionality", [1, 2, 3])
def test_stored_energy_in_the_native_flux_gives_the_kernel(dimensionality, positivity_preserving, monkeypatch):
    """The energy flux is the whole difference: with ``(E_stored + p) v`` the native flux is the kernel's."""
    recover_primitives, euler_flux = _weno.primitive_state_from_conserved, _weno._euler_flux
    stored = {}

    def recording_recovery(conserved_state, gamma, config, registered_variables, **options):
        stored["energy"] = conserved_state[registered_variables.energy_index]
        return recover_primitives(conserved_state, gamma, config, registered_variables, **options)

    def flux_with_stored_energy(primitive_state, gamma, config, registered_variables, axis, **options):
        flux = euler_flux(primitive_state, gamma, config, registered_variables, axis, **options)
        energy_flux = (stored["energy"] + primitive_state[registered_variables.pressure_index]) * primitive_state[axis]
        return flux.at[registered_variables.energy_index].set(energy_flux)

    monkeypatch.setattr(_weno, "primitive_state_from_conserved", recording_recovery)
    monkeypatch.setattr(_weno, "_euler_flux", flux_with_stored_energy)
    jax.clear_caches()
    try:
        difference, _ = _flux_difference(
            GRIDS[dimensionality], positivity_preserving, COLD_FRACTION, INTERNAL_ENERGY_RATIO
        )
    finally:
        jax.clear_caches()
    assert difference <= ROUNDING


@ACTIVE_SWITCH_MISMATCH
def test_native_equals_pallas_after_one_step():
    """
    One LSRK4 step of a Mach-60 flow with compressions (2D, every cell switched at the start): ``g`` starts equal to
    the recovered internal energy and differs from it after its own advection. Measured, relative to the largest value:
    density 6e-3, velocity 2e-3, pressure 0.33 (cells that leave the switch in one of the two runs).
    """
    num_cells = (16, 16)
    x, y = np.meshgrid(*[2.0 * np.pi * np.arange(n) / n for n in num_cells], indexing="ij")
    fields = {
        "density": np.exp(0.6 * np.sin(x - y)),
        "velocity_x": 1.0 + 0.3 * np.sin(x + y),
        "velocity_y": 1.0 + 0.3 * np.cos(x),
    }
    speed_squared = fields["velocity_x"] ** 2 + fields["velocity_y"] ** 2
    fields["gas_pressure"] = fields["density"] * speed_squared / (GAMMA * 60.0**2)
    finals = []
    for backend in (NATIVE_JAX, PALLAS):
        config = _config(num_cells, backend, True)
        registered_variables = get_registered_variables(config)
        state = construct_primitive_state(
            config=config,
            registered_variables=registered_variables,
            **{name: jnp.asarray(field) for name, field in fields.items()},
        )
        config = finalize_config(config, state.shape)
        params = SimulationParams(gamma=GAMMA, t_end=0.008, minimum_density=1e-10, minimum_pressure=1e-14)
        finals.append(np.asarray(time_integration(state, config, params, registered_variables)))
    native, kernel = finals
    assert np.all(np.isfinite(native)) and np.all(np.isfinite(kernel))
    difference = np.max(np.abs(kernel - native), axis=(1, 2)) / np.max(np.abs(native), axis=(1, 2))
    assert np.max(difference) <= ROUNDING, difference
