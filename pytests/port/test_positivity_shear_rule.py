"""
The opt-in splitting speed of the shear waves in the positivity-preserving WENO flux
(``FDSolverConfig.weno_positivity_shear_own_speed``, port task PP1): ``False`` splits every field of an ideal gas with
the common speed |v_n| + c (upstream's rule), ``True`` splits the shear waves with their own speed |v_n| (the
fork's rule before the port) and keeps upstream's corrected limiter.

* ``test_rule_of_every_gas`` / ``test_rejected_where_it_has_no_effect``: the fields that keep their own speed for every
  gas and dimensionality, with the flag as on the fork's main, without it as upstream; ``finalize_config`` refuses the
  flag where it has no effect.
* ``test_flag_off_equals_upstream``: the fluxes (bit for bit on the CPU, elsewhere to the measured rounding of
  ``FLUX_ROUNDING_OFF_CPU``) and one step equal clean upstream's.
* ``test_smooth_*_equal_main``: where the limiter does not act the flag gives the fork's old result: fluxes bit for
  bit on the CPU, one step and short runs (LSRK4, WENO-Z; open and periodic, with and without the dual energy) to
  rounding (the switch is inactive in these states: e / E > 0.85; with the dual energy the energy flux takes the
  stored E, port task O3, main one rebuilt from the pressure: at most 2.1e-15 of a variable's largest value).
* ``test_strong_run_near_main`` / ``test_corrected_limiter_differs_from_main``: where the limiter acts the corrected
  limiter differs from the old one, within the bounds given here.
* ``test_update_stays_positive*``: the forward-Euler update of adversarial states (random cells with densities over
  five decades and Mach numbers up to 1e4; shear jumps next to cold gas, contrasts of 1e5 and near vacuum along every
  axis), every cell at the limit of the CFL condition of the proof, keeps density and pressure positive; the old
  limiter of the fork's main (golden fluxes) does not.
* ``test_own_speed_needs_densities_above_the_floor``: the limit of the guarantee, a counterexample below
  ``params.minimum_density``.
* ``test_dual_energy_is_the_net_below_the_floor`` / ``test_note_without_dual_energy``: that counterexample as a run
  stays valid with the dual energy and ends at a negative pressure without it, also with the step retry;
  ``finalize_config`` prints a note for the flag without the dual energy.
* ``test_pallas_*``, ``test_four_devices_equal_one``: the kernels (interpret mode) with the flag, their adjoint, and
  the run on a device mesh.
* ``test_shear_wave_*``, ``test_kelvin_helmholtz_*``: the flag gives the lower dissipation of shear motion.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_positivity_shear_rule.py

The golden files come from ``make_golden_shear_rule.py``.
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
    BACKWARDS,
    FINITE_DIFFERENCE,
    IDEAL_GAS,
    ISOTHERMAL,
    LSRK4,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PALLAS,
    PERIODIC_BOUNDARY,
    RIEMANN_FLUX,
)
from astronomix.option_classes.simulation_config import (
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
    FDSolverConfig,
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
import astronomix._finite_difference._interface_fluxes._weno_pallas as weno_pallas
from astronomix._finite_difference._interface_fluxes._weno import _weno_flux
from astronomix._finite_difference._interface_fluxes._weno_positivity import mass_free_modes

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _shear_rule_cases as cases  # noqa: E402
from _backend_rule import assert_bitwise_on_cpu, on_cpu  # noqa: E402

pytestmark = pytest.mark.x64

#: The commits the golden results come from (recorded by ``make_golden_shear_rule.py``).
LIBRARY_COMMITS = {
    "main": "3f5b3df41c698bc2cbd8df3ba0852121c25bc47d",
    "upstream": "f5639bd4cf4e73b6e3b508d92b7058f06f37e644",
}

#: Rounding tolerance of whole steps, relative to the largest value of each variable (XLA:CPU's code for a step can
#: depend on the thread count at the 1e-16 level).
ROUNDING = 1e-12

#: The same between two code paths (kernels, device meshes) where the limiter acts. The nonlinear weights and the
#: scaling theta amplify rounding there: one unit in the last place of the input moves the native fluxes of the strong
#: and the adversarial state by up to 2e-5 of a component's largest value, with and without the flag, and the runs
#: by a few 1e-12.
LIMITED_FLUX_ROUNDING = 2e-5
LIMITED_RUN_ROUNDING = 1e-10

#: Off the CPU the fluxes without the flag are compared with the CPU golden to rounding (``_backend_rule.py``): the
#: largest difference per direction and variable relative to its largest flux, and the largest fraction of values that
#: differ by more than ``ROUNDING``. The largest difference is three times the response of the flux to one unit in the
#: last place of the input (12 random perturbations on the CPU: 1.3e-5 and 1.9e-7, on an H200 1.5e-5 and 3.0e-7; the
#: H200 against the golden: 1.3e-12 and 1.2e-7), the fraction twice that of the values which one perturbation moves by
#: more than ``ROUNDING`` (0.28 % and 5 %; the H200 differs in 0.08 % and 3.1 %). What amplifies the rounding is the
#: WENO reconstruction, not the limiter (the response is the same with theta = 1, and at most 1e-10 with the first-
#: order flux):
#: * strong: next to the cloud two smoothness indicators of order 1e3 are equal and the third is zero, so the WENO-Z
#:   weights read the rounding of ``tau = |IS_0 - IS_2|`` against ``epsilon`` = 1e-7 (2e-14 with constant weights);
#: * adversarial: gas with a sound speed of 3e-4 next to gas at a velocity of 65. The left eigenvectors of the cold
#:   interface scale with 1 / c^2 = 1e7, the characteristic differences reach 1e11 and cancel in the flux.
#: The measurement: ``port/gpu_diag/measure_shear_rule.py``.
FLUX_ROUNDING_OFF_CPU = {"smooth": (ROUNDING, 0.0), "strong": (4e-5, 0.006), "adversarial": (6e-7, 0.1)}

#: The same for one step of the strong flow without the flag (response 4.2e-9; an H200 against the golden: 7e-15).
STRONG_STEP_ROUNDING_OFF_CPU = 1.3e-8

_BOUNDARIES = {
    "open": BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY),
    "periodic": BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
}
_NATIVE = BackendConfig(backend=NATIVE_JAX)
_PALLAS_INTERPRET = BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_block_shape=(4, 4, 8))


# -------------------------------------------------------------
# ======================= ↓ Problem ↓ =========================
# -------------------------------------------------------------


def _golden(reference):
    """The golden results of ``main`` or ``upstream``."""
    with np.load(os.path.join(_HERE, "golden", f"shear_rule_{reference}.npz")) as golden:
        assert str(golden["library_commit"]) == LIBRARY_COMMITS[reference]
        return {name: golden[name] for name in golden.files}


def _problem(
    fields,
    own_speed,
    boundary="periodic",
    dual_energy=False,
    fixed_timestep=True,
    end_time=1.0,
    num_timesteps=1,
    backend=_NATIVE,
    minimum_density=cases.MINIMUM_DENSITY,
    positivity_preserving=True,
    **options,
):
    """The finalized configuration, parameters, registry and initial state of a problem in 2D or 3D."""
    num_cells = fields["density"].shape
    config = SimulationConfig(
        dimensionality=len(num_cells),
        solver_mode=FINITE_DIFFERENCE,
        box_size=StaticFloatVector(*(n * cases.CELL_SIZE for n in (num_cells + (1,))[:3])),
        num_cells=StaticIntVector(*(num_cells + (-1,))[:3]),
        solver_config=FDSolverConfig(
            time_integrator=LSRK4,
            weno_z=True,
            weno_positivity_preserving=positivity_preserving,
            weno_positivity_shear_own_speed=own_speed,
            dual_energy=dual_energy,
        ),
        backend_config=backend,
        boundary_settings=BoundarySettings(*[_BOUNDARIES[boundary]] * len(num_cells)),
        fixed_timestep=fixed_timestep,
        num_timesteps=num_timesteps,
        progress_bar=False,
        **options,
    )
    registered_variables = get_registered_variables(config)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        **{name: jnp.asarray(field) for name, field in fields.items()},
    )
    config = finalize_config(config, state.shape)
    params = SimulationParams(
        t_end=end_time,
        gamma=cases.GAMMA,
        C_cfl=cases.C_CFL,
        minimum_density=minimum_density,
        minimum_pressure=cases.MINIMUM_PRESSURE,
    )
    return config, params, registered_variables, state


def _run_case(name, own_speed, **options):
    """The final primitive state of a run of ``_shear_rule_cases.RUNS``."""
    state_name, boundary, dual_energy, fixed_timestep, end_time = cases.RUNS[name]
    fields = cases.FLUX_STATES[state_name]()
    config, params, registered_variables, state = _problem(
        fields, own_speed, boundary, dual_energy, fixed_timestep, end_time, **options
    )
    return np.asarray(time_integration(state, config, params, registered_variables))


def _fluxes(fields, own_speed, **options):
    """The interface fluxes of a periodic state along every axis (``_shear_rule_cases.conserved`` layout)."""
    config, params, registered_variables, _ = _problem(fields, own_speed, **options)
    state = jnp.asarray(cases.conserved(fields))
    assert registered_variables.density_index == 0 and registered_variables.energy_index == state.shape[0] - 1
    return np.stack(
        [
            np.asarray(_weno_flux(state, params, config, registered_variables, axis=axis))
            for axis in range(config.dimensionality)
        ]
    )


def _relative_difference(state, reference):
    """The largest difference per variable relative to the variable's largest magnitude, over the variables."""
    scale = np.max(np.abs(reference), axis=tuple(range(1, reference.ndim)), keepdims=True)
    return float(np.max(np.abs(state - reference) / np.where(scale > 0.0, scale, 1.0)))


def _assert_fluxes_equal(fluxes, reference, name):
    """Bit for bit on the CPU, elsewhere to the rounding of the state ``name`` (``FLUX_ROUNDING_OFF_CPU``)."""
    largest, fraction = FLUX_ROUNDING_OFF_CPU[name]
    scale = np.max(np.abs(reference), axis=(2, 3, 4), keepdims=True)
    assert_bitwise_on_cpu(fluxes, reference, largest * scale, f"fluxes of {name}")
    differing = np.mean(np.abs(fluxes - reference) > ROUNDING * scale)
    assert differing <= fraction, f"fluxes of {name}: {differing:.2%} of the values differ by more than {ROUNDING}"


# -------------------------------------------------------------
# ======================= ↑ Problem ↑ =========================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ==================== ↓ Configuration ↓ ======================
# -------------------------------------------------------------

#: (equation of state, MHD, dimensionality) -> the fields that keep their own speed (flag off, flag on). The second
#: entry is the rule of the fork's main before the port (its ``mass_free_modes``).
RULES = {
    (IDEAL_GAS, False, 1): ((), ()),
    (IDEAL_GAS, False, 2): ((), (2,)),
    (IDEAL_GAS, False, 3): ((), (2, 3)),
    (IDEAL_GAS, True, 3): ((), ()),
    (ISOTHERMAL, False, 1): ((), ()),
    (ISOTHERMAL, False, 2): ((1,), (1,)),
    (ISOTHERMAL, False, 3): ((1, 2), (1, 2)),
    (ISOTHERMAL, True, 3): ((1, 4), (1, 4)),
}


@pytest.mark.parametrize("gas", list(RULES))
def test_rule_of_every_gas(gas):
    """The own-speed fields without the flag (upstream's) and with it (the fork's old rule)."""
    equation_of_state, mhd, dimensionality = gas
    for own_speed, expected in zip((False, True), RULES[gas]):
        config = SimulationConfig(
            dimensionality=dimensionality,
            mhd=mhd,
            equation_of_state=equation_of_state,
            solver_mode=FINITE_DIFFERENCE,
            solver_config=FDSolverConfig(
                weno_positivity_preserving=True, weno_positivity_shear_own_speed=own_speed
            ),
        )
        assert mass_free_modes(config) == expected
    assert FDSolverConfig().weno_positivity_shear_own_speed is False


@pytest.mark.parametrize(
    "options, solver_options",
    [
        ({}, dict(weno_positivity_preserving=False)),
        (dict(mhd=True), {}),
        (dict(equation_of_state=ISOTHERMAL), {}),
        (dict(dimensionality=1), {}),
        ({}, dict(scheme=RIEMANN_FLUX, weno_positivity_preserving=False)),
    ],
    ids=["without_pp", "mhd", "isothermal", "1d", "riemann_flux"],
)
def test_rejected_where_it_has_no_effect(options, solver_options):
    """``finalize_config`` refuses the flag outside positivity-preserving ideal-gas hydrodynamics in 2D and 3D."""
    solver_options = {"weno_positivity_preserving": True, "weno_positivity_shear_own_speed": True, **solver_options}
    options = {"dimensionality": 3, **options}
    config = SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        solver_config=FDSolverConfig(**solver_options),
        **options,
    )
    shape = (get_registered_variables(config).num_vars,) + (16,) * options["dimensionality"]
    with pytest.raises(ValueError, match="weno_positivity_shear_own_speed requires"):
        finalize_config(config, shape)


@pytest.mark.parametrize("own_speed, dual_energy", [(True, False), (True, True), (False, False)])
def test_note_without_dual_energy(own_speed, dual_energy, capsys):
    """The flag without the dual energy is accepted (it reproduces old runs) with a note that names the risk."""
    _problem(cases.smooth_fields(), own_speed, dual_energy=dual_energy)
    noted = "weno_positivity_shear_own_speed is ON without dual_energy" in capsys.readouterr().out
    assert noted == (own_speed and not dual_energy)


# -------------------------------------------------------------
# ==================== ↑ Configuration ↑ ======================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ============== ↓ Upstream and the fork's main ↓ =============
# -------------------------------------------------------------


@pytest.mark.parametrize("name", list(cases.FLUX_STATES))
def test_flag_off_equals_upstream(name):
    """The fluxes without the flag are clean upstream's; so is one step (below)."""
    golden = _golden("upstream")
    _assert_fluxes_equal(_fluxes(cases.FLUX_STATES[name](), own_speed=False), golden[f"flux_{name}"], name)
    tolerance = ROUNDING if on_cpu() or name == "smooth" else STRONG_STEP_ROUNDING_OFF_CPU
    for run in (key[len("run_"):] for key in golden if key.startswith(f"run_{name}")):
        assert _relative_difference(_run_case(run, own_speed=False), golden[f"run_{run}"]) <= tolerance


def test_smooth_fluxes_equal_main():
    """In smooth flow the flag gives the fork's old fluxes; the common speed does not."""
    reference = _golden("main")["flux_smooth"]
    _assert_fluxes_equal(_fluxes(cases.smooth_fields(), own_speed=True), reference, "smooth")
    assert _relative_difference(_fluxes(cases.smooth_fields(), own_speed=False), reference) > 1e-4


@pytest.mark.parametrize("name", [name for name in cases.RUNS if name.startswith("smooth")])
def test_smooth_run_equals_main(name):
    """One step and a few CFL steps of the smooth flow with the flag equal the fork's main."""
    reference = _golden("main")[f"run_{name}"]
    assert _relative_difference(_run_case(name, own_speed=True), reference) <= ROUNDING


@pytest.mark.parametrize("name", [name for name in cases.RUNS if name.startswith("strong")])
def test_strong_run_near_main(name):
    """
    Where the limiter acts, the shift jump in its inflow state makes the difference to the fork's main: measured
    7.1e-5 of the largest value (1.2e-6 in the mean) after one step and 4.7e-3 (8e-5) after the CFL steps. The common
    speed is further away in the mean.
    """
    reference = _golden("main")[f"run_{name}"]
    final = _run_case(name, own_speed=True)
    assert np.all(np.isfinite(final)) and np.all(final[0] > 0.0) and np.all(final[4] > 0.0)

    def mean_difference(state):
        return np.sum(np.abs(state - reference)) / np.sum(np.abs(reference))

    largest, mean = (2e-4, 5e-6) if name.endswith("step") else (1e-2, 3e-4)
    assert 1e-6 < _relative_difference(final, reference) < largest
    assert 1e-8 < mean_difference(final) < mean
    assert mean_difference(_run_case(name, own_speed=False)) > 5.0 * mean_difference(final)


def test_corrected_limiter_differs_from_main_only_where_it_acts():
    """The fluxes of the strong flow equal main's bit for bit except at about one interface in a hundred."""
    reference = _golden("main")["flux_strong"]
    fluxes = _fluxes(cases.strong_fields(), own_speed=True)
    scale = np.max(np.abs(reference), axis=(2, 3, 4), keepdims=True)
    changed = np.any(np.abs(fluxes - reference) > ROUNDING * scale, axis=1)
    assert 0.0 < np.mean(changed) < 0.02


# -------------------------------------------------------------
# ============== ↑ Upstream and the fork's main ↑ =============
# -------------------------------------------------------------

# -------------------------------------------------------------
# ====================== ↓ Positivity ↓ =======================
# -------------------------------------------------------------


def _inadmissible_cells(fields, fluxes):
    """The number of cells whose forward-Euler update at the CFL limit has no positive density and pressure."""
    update = cases.forward_euler(cases.conserved(fields), fluxes)
    return int(np.sum(~((update[0] > 0.0) & (cases.pressure(update) > 0.0))))


@pytest.mark.parametrize("dimensionality", [2, 3])
def test_update_stays_positive_for_random_cells(dimensionality):
    """Random independent cells: no inadmissible update in 40 states."""
    for seed in range(40):
        fields = cases.adversarial_fields(seed, dimensionality)
        assert _inadmissible_cells(fields, _fluxes(fields, own_speed=True)) == 0, seed


def test_old_limiter_fails_where_the_corrected_one_holds():
    """The state of the golden fluxes: the fork's old limiter leaves three cells with a negative pressure."""
    fields = cases.adversarial_fields()
    assert _inadmissible_cells(fields, _golden("main")["flux_adversarial"]) == 3
    assert _inadmissible_cells(fields, _fluxes(fields, own_speed=True)) == 0


#: Two cell states (density, normal velocity, tangential velocities, pressure) alternating in slabs along one axis.
INTERFACES = {
    # the interface of pytests/hydrodynamics/test_positivity_shear_shift.py
    "upstream_shear_test": ((1.0, 0.0, 0.0, 0.0, 1.0), (1.0, 6.0, 8.0, 0.0, 0.02)),
    "cold_shear": ((1.0, 0.0, 50.0, -30.0, 1e-6), (1.0, 0.1, -50.0, 30.0, 1e-3)),
    "contrast_1e5": ((1.0, 0.0, 0.0, 0.0, 1e-5), (1e-5, 1.0, 30.0, -10.0, 1e-5)),
    "cloud_in_wind": ((1.0, 0.0, 0.1, 0.0, 1e-5), (1e-5, 10.0, 3.0, 3.0, 1e-5)),
    "near_vacuum": ((1e-8, -5.0, 1.0, 2.0, 1e-12), (1.0, 5.0, -1.0, -2.0, 0.4)),
    "receding": ((1.0, -20.0, 7.0, 0.0, 1e-4), (0.1, 20.0, -7.0, 3.0, 1e-4)),
}


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("name", list(INTERFACES))
def test_update_stays_positive_at_shear_interfaces(name, axis):
    """Slabs of two states (three cells each, so that the reconstruction meets both jumps) along each axis."""
    index = np.meshgrid(*[np.arange(12)] * 3, indexing="ij")[axis]
    density, normal, tangential_1, tangential_2, gas_pressure = (
        np.where(index // 3 % 2 == 0, left, right) for left, right in zip(*INTERFACES[name])
    )
    velocities = [tangential_1, tangential_2]
    velocities.insert(axis, normal)
    fields = {"density": density, "gas_pressure": gas_pressure}
    fields.update({f"velocity_{component}": velocity for component, velocity in zip("xyz", velocities)})
    assert _inadmissible_cells(fields, _fluxes(fields, own_speed=True)) == 0


def _shear_jump_below_the_floor():
    """Uniform cold gas (density 0.5, pressure 1e-3) at rest along x with a jump of the tangential velocity."""
    column = np.arange(16)[:, None] * np.ones((1, 8))
    return {
        "density": np.full(column.shape, 0.5),
        "velocity_x": np.zeros(column.shape),
        "velocity_y": np.where(column < 8, 3.0, 2.0),
        "gas_pressure": np.full(column.shape, 1e-3),
    }


def test_own_speed_needs_densities_above_the_floor():
    """
    The limit of the guarantee (``mass_free_modes``): in gas at half of ``params.minimum_density`` the interface
    velocity is no longer momentum weighted. A jump of the tangential velocity from 3 to 2 in uniform gas at rest
    along the normal (density 0.5, floor 1, pressure 1e-3) then gives a negative pressure with the own speed, not with
    the common one; with the floor at the density both hold.
    """
    fields = _shear_jump_below_the_floor()
    assert _inadmissible_cells(fields, _fluxes(fields, own_speed=True, minimum_density=1.0)) > 0
    assert _inadmissible_cells(fields, _fluxes(fields, own_speed=False, minimum_density=1.0)) == 0
    assert _inadmissible_cells(fields, _fluxes(fields, own_speed=True, minimum_density=0.5)) == 0


@pytest.mark.parametrize("step_retry", [False, True])
def test_dual_energy_is_the_net_below_the_floor(step_retry):
    """
    The same counterexample as a run (LSRK4, CFL number 0.9 as the CGOLS driver, floor 1, to t = 0.05). With the dual
    energy it stays valid (smallest pressure 9.5e-4 of initially 1e-3). Without it the pressure ends at -0.016, and the
    step retry does not change that: the statement of the field's documentation. If the last assertion fails because
    the pressure stays positive, correct that documentation and the refusal in cgols.py (CGOLS_PP_SHEAR).
    """

    def final_state(own_speed, dual_energy):
        config, params, registered_variables, state = _problem(
            _shear_jump_below_the_floor(),
            own_speed,
            dual_energy=dual_energy,
            fixed_timestep=False,
            end_time=0.05,
            minimum_density=1.0,
            positivity_config=PositivityConfig(step_retry=step_retry),
        )
        final = np.asarray(time_integration(state, config, params._replace(C_cfl=0.9), registered_variables))
        assert np.all(np.isfinite(final)) and np.all(final[registered_variables.density_index] > 0.0)
        return final[registered_variables.pressure_index]

    assert np.min(final_state(own_speed=True, dual_energy=True)) > 9e-4
    assert np.min(final_state(own_speed=False, dual_energy=False)) > 0.0
    assert np.min(final_state(own_speed=True, dual_energy=False)) < -0.01


# -------------------------------------------------------------
# ====================== ↑ Positivity ↑ =======================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ================ ↓ Kernels and ghost cells ↓ ================
# -------------------------------------------------------------


@pytest.fixture
def kernel_modes(monkeypatch):
    """The own-speed fields of every build of the hydro WENO kernel, in a fresh trace (jit caches cleared)."""
    modes = []
    build = weno_pallas._weno_flux_hydro_pallas_local

    def recording_build(state, params, config, *args, **kwargs):
        modes.append(mass_free_modes(config))
        return build(state, params, config, *args, **kwargs)

    monkeypatch.setattr(weno_pallas, "_weno_flux_hydro_pallas_local", recording_build)
    jax.clear_caches()
    yield modes
    jax.clear_caches()


#: The runs through the kernels; the second one is deselected by default.
_KERNEL_RUNS = ["strong_open_dual_run", pytest.param("strong_periodic_plain_run", marks=pytest.mark.slow)]


@pytest.mark.parametrize("name", list(cases.FLUX_STATES))
def test_pallas_fluxes_equal_native(name, kernel_modes):
    """The kernel fluxes with the flag equal the native ones to rounding, also where the limiter acts."""
    fields = cases.FLUX_STATES[name]()
    native = _fluxes(fields, own_speed=True)
    assert not kernel_modes
    kernel = _fluxes(fields, own_speed=True, backend=_PALLAS_INTERPRET)
    assert kernel_modes == [(2, 3)] * 3
    tolerance = ROUNDING if name == "smooth" else LIMITED_FLUX_ROUNDING
    assert max(_relative_difference(*pair) for pair in zip(kernel, native)) <= tolerance
    if name == "adversarial":
        assert _inadmissible_cells(fields, kernel) == 0


@pytest.mark.parametrize("name", _KERNEL_RUNS)
def test_pallas_run_equals_native(name, kernel_modes):
    """A few CFL steps through the kernels equal the native run."""
    native = _run_case(name, own_speed=True)
    kernel = _run_case(name, own_speed=True, backend=_PALLAS_INTERPRET)
    assert kernel_modes and set(kernel_modes) == {(2, 3)}
    assert _relative_difference(kernel, native) <= LIMITED_RUN_ROUNDING


def test_pallas_adjoint_equals_native_gradient(monkeypatch):
    """
    Reverse mode through the adjoint kernel with the flag equals the gradient of the native flux. The normal velocity
    gets noise: where it is equal in several cells of a stencil, the kernel and the native flux share the derivative
    of the stencil maximum differently between them (with and without the flag).
    """
    rng = np.random.default_rng(5)
    fields = cases.smooth_fields()
    fields["velocity_y"] = fields["velocity_y"] * (1.0 + 1e-3 * rng.normal(size=cases.NUM_CELLS))
    cotangent = rng.normal(size=(5,) + cases.NUM_CELLS)
    adjoint_builds = []
    build = weno_pallas._weno_flux_hydro_pallas_vjp_local

    def recording_build(*args, **kwargs):
        adjoint_builds.append(kwargs["axis"])
        return build(*args, **kwargs)

    monkeypatch.setattr(weno_pallas, "_weno_flux_hydro_pallas_vjp_local", recording_build)
    adjoint_backend = _PALLAS_INTERPRET._replace(pallas_adjoint=True)
    gradients = []
    for own_speed, backend in ((True, _NATIVE), (True, adjoint_backend), (False, _NATIVE)):
        config, params, registered_variables, _ = _problem(
            fields, own_speed, backend=backend, differentiation_mode=BACKWARDS
        )

        def projected_flux(state, config=config, params=params, registered_variables=registered_variables):
            return jnp.sum(_weno_flux(state, params, config, registered_variables, axis=1) * cotangent)

        gradients.append(np.asarray(jax.grad(projected_flux)(jnp.asarray(cases.conserved(fields)))))
    assert adjoint_builds == [1]
    native, kernel, common_speed = gradients
    assert _relative_difference(kernel, native) <= 1e-9
    assert _relative_difference(common_speed, native) > 1e-3


@pytest.fixture
def without_shardy():
    """The GSPMD partitioner for the duration of a test (the mesh wrapper of the kernels needs it)."""
    previous = jax.config.jax_use_shardy_partitioner
    jax.config.update("jax_use_shardy_partitioner", False)
    yield
    jax.config.update("jax_use_shardy_partitioner", previous)


@pytest.mark.devices(4)
@pytest.mark.parametrize("name", _KERNEL_RUNS)
def test_four_devices_equal_one(name, without_shardy, kernel_modes):
    """The kernels with the flag on a (1, 2, 2, 1) mesh equal the one-device run."""
    state_name, boundary, dual_energy, fixed_timestep, end_time = cases.RUNS[name]
    config, params, registered_variables, state = _problem(
        cases.FLUX_STATES[state_name](),
        True,
        boundary,
        dual_energy,
        fixed_timestep,
        end_time,
        backend=_PALLAS_INTERPRET,
        donate_state=False,
    )
    one_device = np.asarray(time_integration(state, config, params, registered_variables))
    kernel_modes.clear()
    mesh = jax.make_mesh(
        (1, 2, 2, 1), (VARAXIS, XAXIS, YAXIS, ZAXIS), axis_types=(AxisType.Auto,) * 4, devices=jax.devices()[:4]
    )
    sharding = NamedSharding(mesh, PartitionSpec(VARAXIS, XAXIS, YAXIS, ZAXIS))
    four_devices = np.asarray(
        time_integration(
            jax.device_put(state, sharding), config, params, registered_variables, sharding=sharding
        )
    )
    assert kernel_modes and set(kernel_modes) == {(2, 3)}
    assert _relative_difference(four_devices, one_device) <= LIMITED_RUN_ROUNDING


def test_ghost_cells_suffice():
    """The flag needs no more ghost cells: four layers as on the fork's main, and more change nothing."""
    name = "strong_open_dual_run"
    state_name, boundary, dual_energy, fixed_timestep, end_time = cases.RUNS[name]
    fields = cases.FLUX_STATES[state_name]()
    config, *_ = _problem(fields, True, boundary, dual_energy, fixed_timestep, end_time)
    assert config.num_ghost_cells == 4
    more_layers = _run_case(name, own_speed=True, num_ghost_cells=8)
    assert _relative_difference(more_layers, _run_case(name, own_speed=True)) <= ROUNDING


# -------------------------------------------------------------
# ================ ↑ Kernels and ghost cells ↑ ================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ================= ↓ Shear dissipation ↓ =====================
# -------------------------------------------------------------


#: (label, flag, positivity-preserving flux) of the compared runs.
SHEAR_RULES = (("own", True, True), ("common", False, True), ("off", False, False))


def test_shear_wave_error_is_smaller():
    """
    A shear wave of Mach 0.1 advected at Mach 0.1 for one tenth of its length (32 cells): the common speed damps it
    (|v| + c) / |v| = 11 times more. Measured L1 errors: 2.4e-7 with the flag, 2.2e-6 without, 2.0e-7 without the
    positivity-preserving flux.
    """
    num_cells = 32
    x = (np.arange(num_cells)[:, None] + 0.5) / num_cells * np.ones((1, 8))
    length = num_cells * cases.CELL_SIZE
    fields = {
        "density": np.ones_like(x),
        "velocity_x": np.full_like(x, 0.1),
        "velocity_y": 0.1 * np.sin(2.0 * np.pi * x),
        "gas_pressure": np.full_like(x, 1.0 / cases.GAMMA),
    }
    exact = 0.1 * np.sin(2.0 * np.pi * (x - 0.1))
    errors = {}
    for label, own_speed, positivity_preserving in SHEAR_RULES:
        config, params, registered_variables, state = _problem(
            fields,
            own_speed,
            end_time=length,
            num_timesteps=int(np.ceil(1.1 * num_cells / 0.3)),
            positivity_preserving=positivity_preserving,
        )
        final = np.asarray(time_integration(state, config, params, registered_variables))
        errors[label] = np.mean(np.abs(final[registered_variables.velocity_index.y] - exact))
    assert errors["own"] < 1.3 * errors["off"]
    assert errors["common"] > 7.0 * errors["own"]


def test_kelvin_helmholtz_grows_faster():
    """
    The transverse kinetic energy of a Kelvin-Helmholtz layer (Mach 0.3, 32^2 cells) at one crossing time: measured
    2.5e-4 with the flag, 6.5e-5 without, 2.6e-4 without the positivity-preserving flux.
    """
    num_cells = 32
    centres = (np.arange(num_cells) + 0.5) / num_cells
    x, y = np.meshgrid(centres, centres, indexing="ij")
    band = np.abs(y - 0.5) < 0.25
    fields = {
        "density": np.where(band, 2.0, 1.0),
        "velocity_x": np.where(band, 0.5, -0.5),
        "velocity_y": 0.01 * np.sin(4.0 * np.pi * x),
        "gas_pressure": np.full_like(x, 2.5),
    }
    energies = {}
    for label, own_speed, positivity_preserving in SHEAR_RULES:
        config, params, registered_variables, state = _problem(
            fields,
            own_speed,
            fixed_timestep=False,
            end_time=num_cells * cases.CELL_SIZE,
            positivity_preserving=positivity_preserving,
        )
        final = np.asarray(time_integration(state, config, params, registered_variables))
        energies[label] = 0.5 * np.mean(final[0] * final[registered_variables.velocity_index.y] ** 2)
    assert energies["own"] > 0.85 * energies["off"]
    assert energies["own"] > 3.0 * energies["common"]


# -------------------------------------------------------------
# ================= ↑ Shear dissipation ↑ =====================
# -------------------------------------------------------------
