"""
The native WENO flux against its Pallas kernels where the dual-energy switch is active (port task O3).

Where the internal energy recovered from the total energy is below ``DUAL_ENERGY_ETA`` of the total energy, both take
the pressure from the separately advected ``g``. The energy flux ``(E + p) v`` uses the stored ``E`` in both. Upstream's
native flux (``f5639bd4``) and the native flux of the fork's old main rebuild it from the switched pressure instead,
``g + KE (+ ME)``, and so differ from the kernels by ``(g - e_E) v`` in the switched cells (2e-5 to 1.2e-3 of the
largest value in the states below, 0.33 in the pressure after one step). A comparison sees this only if the switch is
active and ``g`` is not the recovered value; the states here are. Report: ``port/NATIVE_PALLAS_DUAL_ENERGY.md``.

* fluxes in 1D, 2D and 3D, with and without the positivity preservation, and in MHD (with it one difference is left on
  the Pallas side, a strict xfail);
* one step of a cold flow;
* the gradient of the native flux against the Pallas adjoint kernels, with respect to the state and to ``g``.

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
from astronomix import BACKWARDS, LSRK4, NATIVE_JAX, PALLAS, PERIODIC_BOUNDARY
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
from astronomix._finite_difference._interface_fluxes._weno import _weno_flux

pytestmark = pytest.mark.x64

GAMMA = 5.0 / 3.0
GRIDS = {1: (24,), 2: (12, 16), 3: (8, 8, 12)}

#: Fraction of cells below the switch threshold, their Mach number (e / E = 1.8e-4) and ``g / e_E`` in them.
COLD_FRACTION, COLD_MACH, INTERNAL_ENERGY_RATIO = 0.3, 100.0, 1.1

#: Agreement asked of the two backends: max |difference| over max |value| per variable.
ROUNDING = 1e-10

#: The same for the gradients (the weights and the limiter amplify rounding further in the derivative).
GRADIENT_ROUNDING = 1e-8


def _config(num_cells, backend, positivity_preserving, mhd=False, **options):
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
        backend_config=BackendConfig(
            backend=backend, pallas_interpret=True, pallas_block_shape=block, pallas_adjoint=backend == PALLAS
        ),
        solver_config=FDSolverConfig(
            time_integrator=LSRK4, weno_positivity_preserving=positivity_preserving, dual_energy=True
        ),
        fixed_timestep=True,
        num_timesteps=1,
        progress_bar=False,
        **grid,
        **options,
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


def _flux_problem(num_cells, backend, positivity_preserving, cold_fraction, ratio, mhd=False, **options):
    """``flux(state, g, axis)`` of a backend, the state, ``g`` and the switched cells."""
    config = _config(num_cells, backend, positivity_preserving, mhd, **options)
    registered_variables = get_registered_variables(config)
    config = finalize_config(config, (registered_variables.num_vars,) + num_cells)
    params = SimulationParams(gamma=GAMMA, minimum_density=1e-10, minimum_pressure=1e-14)
    state, internal_energy, cold = _conserved_state(num_cells, cold_fraction, ratio, registered_variables, mhd)
    # the WENO flux sees the rows in front of the interface field and of g (_evolve_state)
    registered_variables = registered_variables._replace(num_vars=state.shape[0], internal_energy_index=-1)

    def flux(state, internal_energy, axis):
        return _weno_flux(
            state, params, config, registered_variables, axis=axis, internal_energy_density=internal_energy
        )

    # the switch acts in exactly the cold cells
    momentum = state[jnp.array(_momentum_rows(registered_variables, state, mhd))]
    recovered = state[registered_variables.energy_index] - 0.5 * jnp.sum(momentum**2, axis=0) / state[0]
    if mhd:
        recovered -= 0.5 * jnp.sum(state[jnp.array(list(registered_variables.magnetic_index)[:3])] ** 2, axis=0)
    switched = recovered <= DUAL_ENERGY_ETA * state[registered_variables.energy_index]
    np.testing.assert_array_equal(np.asarray(switched), cold)
    return flux, state, internal_energy, cold


def _flux_difference(num_cells, positivity_preserving, cold_fraction, ratio, mhd=False):
    """The largest relative difference of the native and the kernel flux over the axes, and the switched fraction."""
    fluxes = []
    for backend in (NATIVE_JAX, PALLAS):
        flux, state, internal_energy, cold = _flux_problem(
            num_cells, backend, positivity_preserving, cold_fraction, ratio, mhd
        )
        fluxes.append(np.stack([np.asarray(flux(state, internal_energy, axis)) for axis in range(len(num_cells))]))
    native, kernel = fluxes
    scale = np.max(np.abs(native), axis=tuple(range(2, native.ndim)), keepdims=True)
    return float(np.max(np.abs(kernel - native) / np.maximum(scale, 1e-300))), cold.mean()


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


@pytest.mark.parametrize("positivity_preserving", [True, False])
@pytest.mark.parametrize("dimensionality", [1, 2, 3])
def test_native_equals_pallas_with_active_switch(dimensionality, positivity_preserving):
    """A third of the cells switched, ``g`` 10 % above the recovered internal energy (hydrodynamics)."""
    difference, _ = _flux_difference(
        GRIDS[dimensionality], positivity_preserving, COLD_FRACTION, INTERNAL_ENERGY_RATIO
    )
    assert difference <= ROUNDING, difference


@pytest.mark.slow  # 20 s or more on the CPU
def test_native_equals_pallas_with_active_switch_mhd():
    """The same in ideal MHD without the positivity preservation."""
    difference, _ = _flux_difference(GRIDS[3], False, COLD_FRACTION, INTERNAL_ENERGY_RATIO, mhd=True)
    assert difference <= ROUNDING, difference


@pytest.mark.slow  # 20 s or more on the CPU
@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="positivity-preserving MHD with dual energy: the recombination behind the Pallas kernel takes the cell "
    "flux of mhd_physical_flux, with the pressure recovered from E, not the switched one; relative difference 4e-4 "
    "(port/NATIVE_PALLAS_DUAL_ENERGY.md)",
)
def test_native_equals_pallas_with_active_switch_mhd_positivity_preserving():
    """
    Ideal MHD with the positivity preservation: a second difference, on the Pallas side and independent of the energy
    flux (``_weno_flux_mhd_pallas_local`` calls ``mhd_physical_flux``, whose docstring names it).
    """
    difference, _ = _flux_difference(GRIDS[3], True, COLD_FRACTION, INTERNAL_ENERGY_RATIO, mhd=True)
    assert difference <= ROUNDING, difference


@pytest.mark.slow  # 20 s or more on the CPU
@pytest.mark.parametrize(
    "dimensionality, positivity_preserving, mhd",
    [(2, True, False), (2, False, False), (3, True, False), (3, False, True)],
    ids=["2d_pp", "2d", "3d_pp", "3d_mhd"],
)
def test_native_gradient_equals_the_adjoint_kernel(dimensionality, positivity_preserving, mhd):
    """
    The cotangents of the state and of ``g``: reverse mode through the native flux against the Pallas adjoint kernel.
    With the rebuilt energy the state cotangents differed by 0.4 to 1.0 of the largest value.
    """
    num_cells = GRIDS[dimensionality]
    cotangents = []
    for backend in (NATIVE_JAX, PALLAS):
        flux, state, internal_energy, _ = _flux_problem(
            num_cells,
            backend,
            positivity_preserving,
            COLD_FRACTION,
            INTERNAL_ENERGY_RATIO,
            mhd,
            differentiation_mode=BACKWARDS,
        )
        weight = jnp.asarray(np.random.default_rng(1).normal(size=state.shape))

        def projected_flux(state, internal_energy, flux=flux, weight=weight):
            return sum(jnp.sum(flux(state, internal_energy, axis) * weight) for axis in range(len(num_cells)))

        cotangents.append([np.asarray(c) for c in jax.grad(projected_flux, argnums=(0, 1))(state, internal_energy)])
    for native, kernel in zip(*cotangents):
        assert np.max(np.abs(native)) > 0.0
        difference = np.max(np.abs(kernel - native)) / np.max(np.abs(native))
        assert difference <= GRADIENT_ROUNDING, difference


def test_native_equals_pallas_after_one_step():
    """
    One LSRK4 step of a Mach-60 flow with compressions (2D, every cell switched at the start): ``g`` starts equal to
    the recovered internal energy and differs from it after its own advection. With the rebuilt energy the density was
    6e-3 off, the pressure 0.33 (cells that leave the switch in one of the two runs).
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
