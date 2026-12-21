"""
Radiative cooling: the CGOLS piecewise-parabolic CIE curve and its integrator.

The pytest form of the fork's script ``pytests/cooling/cie_cooling.py`` (port task M2); the checks keep their numbers.
Verifies the ``CIE_PARABOLIC`` cooling curve, the ``TOTAL_NUMBER_DENSITY`` convention, the sub-cycled explicit
integrator, the cooling-time step limit and the differentiability of the whole chain against independent references:

  1. curve identity vs the analytic Eq. A4 of CGOLS I
  2. the volumetric prefactor (n^2 vs n_e n_H, a factor ~4.30)
  3. a single cooling cell vs a ``scipy.integrate.solve_ivp`` reference in cgs
  4. sub-cycling vs a single explicit step at dt = 5 t_cool
  5. the cooling-time timestep limit
  6. ``jax.grad`` through the sub-cycle loop
  7. a small 3D smoke run with cooling active
  8. the mixing-layer run (the cooling of upstream) and the defaults of the new options

Changes against the script: check 1 compares with the local rendering of Eq. A4 only (the script also imported
``cooling_lambda_cgs`` from ``cgols.py``, which is ported later, task G1); the figures are not drawn; checks 2 and 4
pass the mean molecular weight by keyword (the script passed it in the place of ``heating_rate``, so its check 2
fails on the fork's main); check 7 runs on 16^3 instead of 32^3 cells (CPU time) and no longer asserts that the
coolest cell reaches the floor (it does not on the fork's main either); check 8 cannot compare with the script's
checksum, which was recorded with the fork's old finite-difference solver (the port runs upstream's), and checks
instead that the default placement keeps the cooling in the stages and the operator split takes it out of them.

Checks 1-6 run in double precision so the tolerances mean something; check 1 is additionally repeated in float32,
the precision the production runs use.

    JAX_PLATFORMS=cpu python -m pytest pytests/cooling/test_cie_cooling.py
"""

# testing
import pytest

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np
from scipy.integrate import solve_ivp

# units and constants
import astropy.constants as c
from astropy import units as u

# astronomix constants
from astronomix import (
    FINITE_DIFFERENCE,
    LSRK4,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PERIODIC_BOUNDARY,
)
from astronomix._modules._cooling.cooling_options import (
    CIE_PARABOLIC,
    COOLING_FLOOR_CLIP,
    COOLING_IN_RK_STAGES,
    COOLING_OPERATOR_SPLIT,
    ELECTRON_HYDROGEN_DENSITY,
    EXPLICIT_COOLING,
    IMPLICIT_COOLING,
    SIMPLE_MIXING_LAYER_COOLING,
    SUBCYCLED_EXPLICIT_COOLING,
    TOTAL_NUMBER_DENSITY,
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
from astronomix._modules._cooling.cooling_options import (
    CoolingConfig,
    CoolingCurveConfig,
    CoolingParams,
    MixingCoolingParams,
)
from astronomix.option_classes.simulation_config import StaticFloatVector, StaticIntVector
from astronomix.units.unit_helpers import CodeUnits

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
from astronomix._finite_difference._timestep import _cfl_time_step_fd_hydro
from astronomix._modules._cooling._cooling import (
    _cooling_rate,
    _volumetric_cooling_prefactor,
    cooling_time,
    cooling_time_step_limit,
    dtemperature_dt,
    get_effective_molecular_weights,
    get_pressure_from_temperature,
    get_temperature_from_pressure,
    update_pressure_by_cooling,
)
from astronomix._modules._cooling._cooling_tables import cie_parabolic_cooling
from astronomix._modules._explicit_sources import has_explicit_sources
from astronomix._modules._post_step_updates import has_post_step_updates

pytestmark = pytest.mark.x64

# The cgols code-unit system: 1 kpc, 1e6 Msun, 100 km/s.
code_units = CodeUnits(1 * u.kpc, 1e6 * u.M_sun, 100 * u.km / u.s)
CIE_PARAMS = cie_parabolic_cooling(code_units)
T_SCALE = 10.0**CIE_PARAMS.log10_temperature_to_kelvin  # K per code temperature
LAMBDA_SCALE = 10.0**CIE_PARAMS.log10_lambda_cgs_to_code  # code Lambda per cgs Lambda
TIME_SCALE_S = (1.0 * code_units.code_time).to(u.s).value
DENSITY_SCALE_CGS = (1.0 * code_units.code_mass / code_units.code_length**3).to(u.g / u.cm**3).value

X_H, Z_METAL, MU = 0.76, 0.02, 0.6
GAMMA = 5.0 / 3.0
FLOOR_K = 1e4
FLOOR_CODE = float((FLOOR_K * u.K * c.k_B / c.m_p).to(code_units.code_energy / code_units.code_mass).value)

CIE_CONFIG = CoolingCurveConfig(
    cooling_curve_type=CIE_PARABOLIC,
    density_convention=TOTAL_NUMBER_DENSITY,
)


def kelvin_to_code(T_K):
    """Kelvin -> the cooling module's rescaled temperature."""
    return T_K / T_SCALE


def code_to_kelvin(T_code):
    """The cooling module's rescaled temperature -> Kelvin."""
    return T_code * T_SCALE


def lambda_reference_cgs(T_K):
    """Eq. A4 of CGOLS I in plain Kelvin / cgs."""
    logT = np.log10(T_K)
    lam = np.where(
        logT < 5.9,
        10.0 ** (-1.3 * (logT - 5.25) ** 2 - 21.25),
        np.where(
            logT < 7.4,
            10.0 ** (0.7 * (logT - 7.1) ** 2 - 22.8),
            10.0 ** (0.45 * logT - 26.065),
        ),
    )
    return np.where(T_K < 1e4, 0.0, lam)


# -------------------------------------------------------------
# ============ ↓ 1. curve identity vs the paper ↓ =============
# -------------------------------------------------------------
def test_1_curve_identity():
    """The wired-in curve reproduces Eq. A4 exactly, in x64 and in float32."""
    T_K = np.logspace(3.5, 8.5, 2001)
    T_code = kelvin_to_code(T_K)
    reference = lambda_reference_cgs(T_K)

    lam_code = np.asarray(_cooling_rate(jnp.array(T_code), jnp.ones_like(jnp.array(T_code)), CIE_CONFIG, CIE_PARAMS))
    lam_cgs = lam_code / LAMBDA_SCALE

    cooling = reference > 0.0
    rel_err = np.max(np.abs(lam_cgs[cooling] - reference[cooling]) / reference[cooling])
    assert rel_err < 1e-10, "curve matches Eq. A4 to < 1e-10 in double precision"
    assert np.all(lam_cgs[~cooling] == 0.0), "Lambda is exactly zero below 10^4 K"

    # The fit is genuinely DISCONTINUOUS at log10 T = 5.9; assert the jump has the analytic magnitude rather than
    # asserting continuity, which catches an off-by-one in the where-chain.
    log_low = -1.3 * (5.9 - 5.25) ** 2 - 21.25
    log_mid = 0.7 * (5.9 - 7.1) ** 2 - 22.8
    expected_jump = 10.0 ** (log_mid - log_low)
    eps = 1e-9
    below = np.asarray(
        _cooling_rate(jnp.array(kelvin_to_code(10.0 ** (5.9 - eps))), jnp.array(1.0), CIE_CONFIG, CIE_PARAMS)
    )
    above = np.asarray(
        _cooling_rate(jnp.array(kelvin_to_code(10.0 ** (5.9 + eps))), jnp.array(1.0), CIE_CONFIG, CIE_PARAMS)
    )
    assert abs(float(above / below) - expected_jump) < 1e-6, "the ~1.6 % discontinuity has the analytic magnitude"

    # Repeat in float32 - the precision the production runs use. The conversion is applied inside the 10**(...)
    # exponent precisely so no 1e-22-scale intermediate is materialised.
    with jax.enable_x64(False):
        lam32 = np.asarray(
            _cooling_rate(
                jnp.array(T_code, dtype=jnp.float32),
                jnp.ones(T_code.shape, dtype=jnp.float32),
                CIE_CONFIG,
                CIE_PARAMS,
            )
        )
    assert lam32.dtype == np.float32
    assert np.all(np.isfinite(lam32)), "float32 curve is finite everywhere (no over/underflow)"
    assert np.all(lam32 >= 0.0), "float32 curve is non-negative everywhere"
    # Exclude a narrow band around the 10^4 K cutoff: the curve is discontinuous there, so a sample on the boundary
    # lands on either side depending on the float32 rounding of log10 T.
    away_from_cutoff = cooling & (np.abs(np.log10(T_K) - 4.0) > 5e-3)
    rel32 = np.max(
        np.abs(lam32[away_from_cutoff] / LAMBDA_SCALE - reference[away_from_cutoff]) / reference[away_from_cutoff]
    )
    assert rel32 < 1e-5, "float32 curve matches Eq. A4 to < 1e-5"
    assert np.all(lam32[~cooling] == 0.0), "float32 curve is exactly zero below 10^4 K"


# -------------------------------------------------------------
# ============ ↓ 2. the volumetric prefactor ↓ ================
# -------------------------------------------------------------
def test_2_prefactor():
    """n^2 vs n_e n_H is a factor mu_e mu_H / mu^2 ~ 4.30 - guard it."""
    mu, mu_e, mu_H = get_effective_molecular_weights(X_H, Z_METAL, MU)
    assert abs(float(mu) - MU) < 1e-12, "mean_molecular_weight override pins mu"

    rho = jnp.array(1.0)
    T = jnp.array(kelvin_to_code(1e7))
    lam = _cooling_rate(T, rho, CIE_CONFIG, CIE_PARAMS)

    rate_total = dtemperature_dt(rho, T, X_H, Z_METAL, GAMMA, CIE_CONFIG, CIE_PARAMS, mean_molecular_weight=MU)
    expected = -(GAMMA - 1.0) * rho * lam / MU
    assert abs(float(rate_total - expected)) <= 1e-13 * abs(float(expected)), (
        "TOTAL_NUMBER_DENSITY gives dT/dt = -(gamma-1) rho Lambda / mu"
    )

    eh_config = CIE_CONFIG._replace(density_convention=ELECTRON_HYDROGEN_DENSITY)
    rate_eh = dtemperature_dt(rho, T, X_H, Z_METAL, GAMMA, eh_config, CIE_PARAMS, mean_molecular_weight=MU)
    ratio = float(rate_total / rate_eh)
    expected_ratio = float(mu_e * mu_H / MU**2)
    assert abs(ratio - expected_ratio) < 1e-10 * expected_ratio, (
        "switching the convention changes the rate by exactly mu_e mu_H / mu^2"
    )

    assert abs(float(_volumetric_cooling_prefactor(CIE_CONFIG, MU, mu_e, mu_H)) - 1.0 / MU) < 1e-14
    assert abs(float(_volumetric_cooling_prefactor(eh_config, MU, mu_e, mu_H)) - MU / (mu_e * mu_H)) < 1e-14

    # cooling_time must pick up the same convention, and be infinite where the curve is exactly zero.
    t_cool = cooling_time(rho, T, X_H, Z_METAL, GAMMA, CIE_CONFIG, CIE_PARAMS, MU)
    assert abs(float(t_cool) - float(T / jnp.abs(rate_total))) < 1e-12 * float(t_cool)
    t_cold = cooling_time(rho, jnp.array(kelvin_to_code(1e3)), X_H, Z_METAL, GAMMA, CIE_CONFIG, CIE_PARAMS, MU)
    assert jnp.isinf(t_cold), "cooling_time is inf below the curve's 10^4 K cutoff"


# -------------------------------------------------------------
# ====== ↓ helpers for the single-cell integration checks ↓ ===
# -------------------------------------------------------------
def _single_cell_state(density_code, T_K):
    """A 1-cell primitive state (rho, vx, vy, vz, P) at the given T."""
    T_code = kelvin_to_code(T_K)
    rho = jnp.array([density_code])
    pressure = get_pressure_from_temperature(rho, jnp.array([T_code]), X_H, Z_METAL, MU)
    zero = jnp.zeros_like(rho)
    return jnp.stack([rho, zero, zero, zero, pressure])


class _CellRegistry:
    """The minimal registered-variable indices ``update_pressure_by_cooling`` needs for the 5-row state above."""

    density_index = 0
    pressure_index = 4


def _cool_single_cell(
    state,
    dt_code,
    method,
    max_subcycles=16,
    floor_mode=COOLING_FLOOR_CLIP,
    max_fractional_temperature_change=0.01,
):
    """Apply one cooling operator step to the single-cell state."""
    cooling_config = CoolingConfig(
        cooling=True,
        cooling_method=method,
        cooling_placement=COOLING_OPERATOR_SPLIT,
        floor_mode=floor_mode,
        max_subcycles=max_subcycles,
        max_fractional_temperature_change=max_fractional_temperature_change,
        cooling_curve_config=CIE_CONFIG,
    )
    params = SimulationParams(
        gamma=GAMMA,
        cooling_params=CoolingParams(
            hydrogen_mass_fraction=X_H,
            metal_mass_fraction=Z_METAL,
            mean_molecular_weight=MU,
            floor_temperature=FLOOR_CODE,
            cooling_curve_params=CIE_PARAMS,
        ),
    )
    return update_pressure_by_cooling(state, _CellRegistry, cooling_config, params, dt_code)


def _state_temperature_K(state):
    """The Kelvin temperature of the single-cell state."""
    T_code = get_temperature_from_pressure(state[0], state[4], X_H, Z_METAL, MU)
    return float(code_to_kelvin(T_code)[0])


def _reference_temperature_K(T0_K, n_cgs, dt_code):
    """LSODA reference for dT/dt = -(gamma-1) n Lambda(T) / k_B, clipped at 10^4 K, in pure cgs (shares no code path
    with astronomix); n is the TOTAL number density, the convention the code uses."""
    k_B = c.k_B.cgs.value
    t_end_s = dt_code * TIME_SCALE_S

    def rhs(_, y):
        T = max(y[0], 1e4)
        return [-(GAMMA - 1.0) * n_cgs * float(lambda_reference_cgs(np.array(T))) / k_B]

    def hit_floor(_, y):
        return y[0] - 1e4

    hit_floor.terminal = True
    hit_floor.direction = -1

    sol = solve_ivp(rhs, (0.0, t_end_s), [T0_K], method="LSODA", rtol=1e-10, atol=1e-6, events=hit_floor)
    return max(float(sol.y[0, -1]), 1e4)


def _density_for_number_density(n_cgs):
    """Code-unit mass density for a total number density n [cm^-3] at mu = 0.6."""
    rho_cgs = n_cgs * MU * c.m_p.cgs.value
    return rho_cgs / DENSITY_SCALE_CGS


def _cooling_time_of(rho, T_K):
    return float(
        cooling_time(jnp.array(rho), jnp.array(kelvin_to_code(T_K)), X_H, Z_METAL, GAMMA, CIE_CONFIG, CIE_PARAMS, MU)
    )


# -------------------------------------------------------------
# ====== ↓ 3. single cell vs an independent ODE solve ↓ =======
# -------------------------------------------------------------
def test_3_single_cell():
    """The operator matches an LSODA reference, reaches the floor and holds it."""
    n_cgs = 1.0
    rho = _density_for_number_density(n_cgs)
    T0_K = 1e7
    t_cool = _cooling_time_of(rho, T0_K)

    # Step at the production cadence: dt = 0.1 t_cool, recomputed from the current state each step as
    # ``cooling_time_step_limit`` does in the run.
    state = _single_cell_state(rho, T0_K)
    T_reference = T0_K
    for _ in range(6):
        T_now = get_temperature_from_pressure(state[0], state[4], X_H, Z_METAL, MU)
        dt = 0.1 * float(jnp.min(cooling_time(state[0], T_now, X_H, Z_METAL, GAMMA, CIE_CONFIG, CIE_PARAMS, MU)))
        state = _cool_single_cell(state, dt, SUBCYCLED_EXPLICIT_COOLING)
        T_reference = _reference_temperature_K(T_reference, n_cgs, dt)
        # ~2.5e-4 per step, accumulating: the first-order truncation error of the 1 % sub-cycle rule.
        assert abs(_state_temperature_K(state) - T_reference) / T_reference < 5e-3

    # Tightening the per-sub-cycle fraction must shrink the error proportionally (a consistent first-order
    # integrator); a wrong prefactor or curve would not move.
    dt_conv = 0.1 * t_cool
    T_ref_conv = _reference_temperature_K(T0_K, n_cgs, dt_conv)
    conv_errors = {}
    for fraction in (0.01, 0.001):
        T_conv = _state_temperature_K(
            _cool_single_cell(
                _single_cell_state(rho, T0_K),
                dt_conv,
                SUBCYCLED_EXPLICIT_COOLING,
                max_subcycles=256,
                max_fractional_temperature_change=fraction,
            )
        )
        conv_errors[fraction] = abs(T_conv - T_ref_conv) / T_ref_conv
    assert conv_errors[0.001] < 0.2 * conv_errors[0.01], "first-order convergent in the sub-cycle fraction"

    # Sub-cycle exhaustion: at 16 sub-cycles the loop covers ~15 % of T, so a step far beyond the 10 % rule degrades
    # to the residual catch-all step; more sub-cycles recover the accuracy.
    state0 = _single_cell_state(rho, T0_K)
    T_ref_big = _reference_temperature_K(T0_K, n_cgs, 0.5 * t_cool)
    errors = {}
    for subcycles in (16, 64):
        T_big = _state_temperature_K(_cool_single_cell(state0, 0.5 * t_cool, SUBCYCLED_EXPLICIT_COOLING, subcycles))
        errors[subcycles] = abs(T_big - T_ref_big) / T_ref_big
    assert errors[64] < 0.02 < errors[16]

    # Drive it well past the floor and confirm it lands exactly there and stays.
    state = _cool_single_cell(state, 100.0 * t_cool, SUBCYCLED_EXPLICIT_COOLING)
    T_floor = _state_temperature_K(state)
    assert abs(T_floor - FLOOR_K) < 1e-6 * FLOOR_K, "the cell lands exactly on the 10^4 K floor"
    state_again = _cool_single_cell(state, 100.0 * t_cool, SUBCYCLED_EXPLICIT_COOLING)
    assert abs(_state_temperature_K(state_again) - T_floor) < 1e-12 * T_floor, "idempotent at the floor"

    # The revert floor mode must also hold the cell at (or above) the floor.
    state_revert = _cool_single_cell(
        _single_cell_state(rho, T0_K), 100.0 * t_cool, SUBCYCLED_EXPLICIT_COOLING, floor_mode=0
    )
    assert _state_temperature_K(state_revert) >= FLOOR_K * (1 - 1e-9)


# -------------------------------------------------------------
# ====== ↓ 4. sub-cycling vs one big explicit step ↓ ==========
# -------------------------------------------------------------
def test_4_subcycling():
    """At dt = 5 t_cool the sub-cycled step is accurate and Euler is nonsense (rescued by the floor, so the raw
    explicit update is what is compared)."""
    n_cgs = 1.0
    rho = _density_for_number_density(n_cgs)
    T0_K = 1e7
    T0_code = kelvin_to_code(T0_K)
    t_cool = _cooling_time_of(rho, T0_K)
    dt = 5.0 * t_cool
    T_reference = _reference_temperature_K(T0_K, n_cgs, dt)

    state0 = _single_cell_state(rho, T0_K)
    T_sub = _state_temperature_K(_cool_single_cell(state0, dt, SUBCYCLED_EXPLICIT_COOLING))
    rel_sub = abs(T_sub - T_reference) / T_reference
    assert rel_sub < 1e-2, "SUBCYCLED_EXPLICIT_COOLING is within 1 % of the reference"

    rate = dtemperature_dt(
        jnp.array(rho), jnp.array(T0_code), X_H, Z_METAL, GAMMA, CIE_CONFIG, CIE_PARAMS, mean_molecular_weight=MU
    )
    T_euler_raw = float(code_to_kelvin(T0_code + rate * dt))
    rel_euler = abs(T_euler_raw - T_reference) / T_reference
    assert T_euler_raw < 0.0, "the unfloored explicit step goes negative at dt = 5 t_cool"
    assert rel_euler > 100.0 * max(rel_sub, 1e-12)
    assert abs(_state_temperature_K(_cool_single_cell(state0, dt, EXPLICIT_COOLING)) - FLOOR_K) < 1e-6 * FLOOR_K

    # At a moderate step, where the floor masks nothing, sub-cycling is still the more accurate of the two.
    dt_mid = 0.25 * t_cool
    T_ref_mid = _reference_temperature_K(T0_K, n_cgs, dt_mid)
    T_sub_mid = _state_temperature_K(_cool_single_cell(state0, dt_mid, SUBCYCLED_EXPLICIT_COOLING))
    T_euler_mid = _state_temperature_K(_cool_single_cell(state0, dt_mid, EXPLICIT_COOLING))
    assert abs(T_sub_mid - T_ref_mid) < abs(T_euler_mid - T_ref_mid)


# -------------------------------------------------------------
# ====== ↓ 5. the cooling-time timestep constraint ↓ ==========
# -------------------------------------------------------------
def _random_cooling_state(key, shape, n_cgs=1.0, T_K=1e7):
    """A small random 3D state around n ~ 1 cm^-3 and T ~ 1e7 K."""
    k_rho, k_T = jax.random.split(key)
    rho = _density_for_number_density(n_cgs) * (1.0 + 0.5 * jax.random.uniform(k_rho, shape, minval=-1.0, maxval=1.0))
    T_code = kelvin_to_code(T_K) * (1.0 + 0.5 * jax.random.uniform(k_T, shape, minval=-1.0, maxval=1.0))
    pressure = get_pressure_from_temperature(rho, T_code, X_H, Z_METAL, MU)
    zero = jnp.zeros(shape)
    return jnp.stack([rho, zero, zero, zero, pressure])


def _cooling_box_config(cooling, num_cells=16, timestep_limit=False, subcycles=16):
    """A tiny periodic FD box (the cgols numerics: LSRK4, positivity-preserving WENO, dual energy), optionally with
    the CIE cooling operator split as in model B."""
    periodic = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    return SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        solver_config=FDSolverConfig(time_integrator=LSRK4, weno_positivity_preserving=True, dual_energy=True),
        dimensionality=3,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        num_cells=num_cells,
        box_size=1.0,
        boundary_settings=BoundarySettings(periodic, periodic, periodic),
        positivity_config=PositivityConfig(),
        progress_bar=False,
        **(
            dict(
                cooling_config=CoolingConfig(
                    cooling=True,
                    cooling_method=SUBCYCLED_EXPLICIT_COOLING,
                    cooling_placement=COOLING_OPERATOR_SPLIT,
                    floor_mode=COOLING_FLOOR_CLIP,
                    max_subcycles=subcycles,
                    max_fractional_temperature_change=0.01,
                    cooling_timestep_limit=timestep_limit,
                    cooling_curve_config=CIE_CONFIG,
                )
            )
            if cooling
            else {}
        ),
    )


def _cooling_box_params(t_end, max_thermal_energy_fraction=0.1):
    return SimulationParams(
        t_end=t_end,
        C_cfl=0.4,
        gamma=GAMMA,
        minimum_density=1e-8,
        minimum_pressure=1e-12,
        cooling_params=CoolingParams(
            hydrogen_mass_fraction=X_H,
            metal_mass_fraction=Z_METAL,
            mean_molecular_weight=MU,
            floor_temperature=FLOOR_CODE,
            max_thermal_energy_fraction=max_thermal_energy_fraction,
            cooling_curve_params=CIE_PARAMS,
        ),
    )


def _with_internal_energy(state, registered_variables):
    """The state with the dual-energy row g = p / (gamma - 1) where the registry has one."""
    if not registered_variables.internal_energy_active:
        return state
    return jnp.concatenate([state, (state[4] / (GAMMA - 1.0))[None]], axis=0)


def test_5_timestep_limit():
    """dt is bounded by max_thermal_energy_fraction * min(t_cool), and the constraint is wired into the integrator."""
    num_cells = 16
    config = _cooling_box_config(cooling=True, num_cells=num_cells, timestep_limit=True)
    registered_variables = get_registered_variables(config)
    state = _with_internal_energy(_random_cooling_state(jax.random.PRNGKey(0), (num_cells,) * 3), registered_variables)
    config = finalize_config(config, state.shape)
    params = _cooling_box_params(t_end=1e-3)

    dt_cool = float(cooling_time_step_limit(state, config, params, registered_variables))
    T_code = get_temperature_from_pressure(state[0], state[4], X_H, Z_METAL, MU)
    t_cool = cooling_time(state[0], T_code, X_H, Z_METAL, GAMMA, CIE_CONFIG, CIE_PARAMS, MU)
    expected = 0.1 * float(jnp.min(t_cool))
    assert abs(dt_cool - expected) < 1e-12 * expected, "dt limit is 0.1 * min(t_cool)"

    # Non-cooling gas must not constrain the step at all.
    cold = state.at[4].set(
        get_pressure_from_temperature(state[0], jnp.full_like(state[0], kelvin_to_code(5e3)), X_H, Z_METAL, MU)
    )
    assert jnp.isinf(cooling_time_step_limit(cold, config, params, registered_variables))

    # And the limit must be live in the integrator: with a binding constraint the trajectory differs, with a
    # non-binding one it is bit-identical to no limit.
    dt_cfl = float(
        _cfl_time_step_fd_hydro(
            state, config.grid_spacing, params.dt_max, params.gamma, config, params, registered_variables, params.C_cfl
        )
    )
    binding_fraction = 0.1 * (0.2 * dt_cfl / dt_cool)
    assert binding_fraction / 0.1 * dt_cool < dt_cfl
    t_end = 5.0 * dt_cfl

    def run(timestep_limit, fraction):
        cfg = _cooling_box_config(cooling=True, num_cells=num_cells, timestep_limit=timestep_limit)
        rv = get_registered_variables(cfg)
        cfg = finalize_config(cfg, state.shape)
        return time_integration(state, cfg, _cooling_box_params(t_end, fraction), rv)

    without = run(False, 0.1)
    binding = run(True, binding_fraction)
    loose = run(True, 1e6)
    assert not bool(jnp.array_equal(without, binding)), "the binding cooling-time limit changes the trajectory"
    assert bool(jnp.array_equal(without, loose)), "a non-binding cooling-time limit is bit-identical to no limit"


# -------------------------------------------------------------
# ====== ↓ 6. differentiability through the sub-cycles ↓ ======
# -------------------------------------------------------------
def test_6_differentiability():
    """jax.grad through the fori_loop sub-cycles is finite and non-zero."""
    rho = _density_for_number_density(1.0)
    t_cool = _cooling_time_of(rho, 1e7)

    def cooled_pressure(coefficient, field, state, dt):
        """sum(P) after one sub-cycled cooling step, as a function of one cooling-curve coefficient."""
        params = SimulationParams(
            gamma=GAMMA,
            cooling_params=CoolingParams(
                hydrogen_mass_fraction=X_H,
                metal_mass_fraction=Z_METAL,
                mean_molecular_weight=MU,
                floor_temperature=FLOOR_CODE,
                cooling_curve_params=CIE_PARAMS._replace(**{field: coefficient}),
            ),
        )
        cooling_config = CoolingConfig(
            cooling=True,
            cooling_method=SUBCYCLED_EXPLICIT_COOLING,
            cooling_placement=COOLING_OPERATOR_SPLIT,
            floor_mode=COOLING_FLOOR_CLIP,
            max_subcycles=16,
            max_fractional_temperature_change=0.01,
            cooling_curve_config=CIE_CONFIG,
        )
        out = update_pressure_by_cooling(state, _CellRegistry, cooling_config, params, dt)
        return jnp.sum(out[_CellRegistry.pressure_index])

    # Differentiate with respect to the coefficient of the branch the cell is on.
    for field, T0_K in (("c_mid", 1e7), ("c_low", 1e5)):
        state = _single_cell_state(rho, T0_K)
        grad = float(
            jax.grad(cooled_pressure)(getattr(CIE_PARAMS, field), field, state, 0.5 * _cooling_time_of(rho, T0_K))
        )
        assert np.isfinite(grad), f"the gradient w.r.t. {field} is finite"
        assert grad != 0.0, f"the gradient w.r.t. {field} is non-zero (the loop is not detached)"

    # A cell parked at the floor never enters the loop body; its gradient is a clean zero, not a NaN.
    grad_floor = float(
        jax.grad(cooled_pressure)(CIE_PARAMS.c_mid, "c_mid", _single_cell_state(rho, FLOOR_K), 0.5 * t_cool)
    )
    assert np.isfinite(grad_floor) and grad_floor == 0.0


# -------------------------------------------------------------
# ====== ↓ 7. a small 3D smoke run with cooling on ↓ ==========
# -------------------------------------------------------------
def test_7_smoke_run():
    """A 16^3 FD box with the full cooling stack (operator split, dt limit, dual energy) stays finite and floored."""
    num_cells = 16
    config = _cooling_box_config(cooling=True, num_cells=num_cells, timestep_limit=True)
    registered_variables = get_registered_variables(config)
    state = _with_internal_energy(_random_cooling_state(jax.random.PRNGKey(1), (num_cells,) * 3), registered_variables)
    config_final = finalize_config(config, state.shape)

    dt_cool = float(cooling_time_step_limit(state, config_final, _cooling_box_params(1.0), registered_variables))
    params = _cooling_box_params(t_end=20.0 * dt_cool)
    final_state = time_integration(state, config_final, params, registered_variables)

    assert bool(jnp.all(jnp.isfinite(final_state)))
    assert bool(jnp.all(final_state[0] > 0.0)) and bool(jnp.all(final_state[4] > 0.0))

    T_final = get_temperature_from_pressure(final_state[0], final_state[4], X_H, Z_METAL, MU)
    T_min_K = float(code_to_kelvin(jnp.min(T_final)))
    # The per-step pressure floor can be the hotter of the two constraints in rarefied cells.
    P_floor_T_K = float(
        code_to_kelvin(
            get_temperature_from_pressure(
                jnp.max(final_state[0]), jnp.array(params.minimum_pressure), X_H, Z_METAL, MU
            )
        )
    )
    assert T_min_K >= min(FLOOR_K, P_floor_T_K) * (1 - 1e-6), "no cell ends below the 10^4 K cooling floor"

    T_initial = get_temperature_from_pressure(state[0], state[4], X_H, Z_METAL, MU)
    assert float(jnp.mean(T_final)) < float(jnp.mean(T_initial)), "the box has cooled (mean T decreased)"
    # The script also asserted that the coolest cell sits on the floor; that fails on the fork's main as well (32^3,
    # main 3f5b3df4: T_min = 3.05e6 K), so here only that the fastest-cooling cells have cooled substantially.
    assert T_min_K < 0.5 * float(code_to_kelvin(jnp.min(T_initial))), "the fastest-cooling cells have cooled"

    # The dual-energy g follows the cooled pressure (resynced after the operator-split cooling).
    internal_energy = final_state[registered_variables.internal_energy_index]
    np.testing.assert_array_equal(np.asarray(internal_energy), np.asarray(final_state[4] / (GAMMA - 1.0)))


# -------------------------------------------------------------
# ====== ↓ 8. mixing-layer run and the defaults ↓ =============
# -------------------------------------------------------------
def _mixing_layer(num_cells=16, **cooling_options):
    """A short 3D mixing-layer run (implicit cooling of the mixing-layer curve, upstream's cooling)."""
    density_contrast = 100.0
    xi, mach_number, P0 = 3.0, 0.5, 1.0
    rho_hot = 1.0
    rho_cold = density_contrast * rho_hot
    c_hot = (GAMMA * P0 / rho_hot) ** 0.5
    v_rel = mach_number * c_hot
    L_x = 1.0
    L_z = 1.5
    t_sh = L_x / v_rel
    num_cells_z = int(1.5 * num_cells)

    config = SimulationConfig(
        solver_config=FDSolverConfig(weno_positivity_preserving=True),
        positivity_config=PositivityConfig(),
        backend_config=BackendConfig(backend=NATIVE_JAX),
        progress_bar=False,
        dimensionality=3,
        box_size=StaticFloatVector(L_x, L_x, L_z),
        num_cells=StaticIntVector(num_cells, num_cells, num_cells_z),
        boundary_settings=BoundarySettings(
            x=BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
            y=BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY),
            z=BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY),
        ),
        cooling_config=CoolingConfig(
            cooling=True,
            cooling_method=IMPLICIT_COOLING,
            cooling_curve_config=CoolingCurveConfig(cooling_curve_type=SIMPLE_MIXING_LAYER_COOLING),
            **cooling_options,
        ),
    )
    registered_variables = get_registered_variables(config)

    z = jnp.linspace(0, L_z, num_cells_z, endpoint=False)
    Z = jnp.broadcast_to(z, (num_cells, num_cells, num_cells_z))
    blend = jnp.tanh((Z - L_z / 2) / ((L_x / num_cells) / 2))
    density = 0.5 * (rho_cold * (1 - blend) + rho_hot * (1 + blend))
    velocity_x = 0.5 * (-v_rel / 2 * (1 - blend) + v_rel / 2 * (1 + blend))
    zero = jnp.zeros_like(density)
    initial_state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=density,
        velocity_x=velocity_x,
        velocity_y=zero,
        velocity_z=zero,
        gas_pressure=P0 * jnp.ones_like(density),
    )
    config = finalize_config(config, initial_state.shape)
    params = SimulationParams(
        t_end=0.05 * t_sh,
        C_cfl=1.5,
        gamma=GAMMA,
        minimum_density=rho_cold / 100,
        minimum_pressure=P0 / 100,
        cooling_params=CoolingParams(
            cooling_curve_params=MixingCoolingParams(xi=xi, mach_number=mach_number, density_contrast=density_contrast),
            floor_temperature=P0 / rho_cold,
        ),
    )
    return config, initial_state, time_integration(initial_state, config, params, registered_variables)


def test_8_mixing_layer_and_defaults():
    """The mixing-layer run stays finite and cools; the new fields default to the historical behaviour (cooling in
    the stages), so the default placement adds no post-step update."""
    config, initial_state, final_state = _mixing_layer()
    assert bool(jnp.all(jnp.isfinite(final_state)))
    assert not bool(jnp.array_equal(final_state, initial_state))

    default = CoolingConfig()
    assert default.cooling_placement == COOLING_IN_RK_STAGES
    assert default.floor_mode == 0
    assert not default.cooling_timestep_limit
    assert CoolingCurveConfig().density_convention == ELECTRON_HYDROGEN_DENSITY
    assert CoolingParams().mean_molecular_weight == 0.0

    assert has_explicit_sources(config) and not has_post_step_updates(config)
    # the operator-split placement takes the mixing-layer curve out of the stages and runs it once per step
    split_config, _, split_state = _mixing_layer(cooling_placement=COOLING_OPERATOR_SPLIT)
    assert has_post_step_updates(split_config) and not has_explicit_sources(split_config)
    assert bool(jnp.all(jnp.isfinite(split_state)))
    assert not bool(jnp.array_equal(split_state, final_state))
