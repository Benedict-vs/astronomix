"""
The fixed cooling problems of the golden cooling tests (``port/PORT_SPEC.md`` D4, task M2).

Everything here uses only the API of the cooling module that the fork's main and the port share
(``cooling_options``, ``_cooling``, ``_cooling_tables``, ``SimulationParams``), so that ``make_golden_cooling.py`` can
evaluate the same problems with the fork's library (main checkout first on ``PYTHONPATH``) and ``test_cooling_port.py``
with the port.

* ``MODEL_B_CASES``: ``update_pressure_by_cooling`` as the CGOLS model B uses it (Koyama & Inutsuka 2002 + Gnat &
  Ferland 2012 in TIGRESS conventions, sub-cycled update with 32 sub-cycles, hard floor, evenly log-spaced tables,
  FUV point-source heating with line-of-sight attenuation and the disk term), its variants (the cached line-of-sight
  factor, the other attenuations, uniform heating, the implicit and the tabulated integrators) and the CGOLS CIE
  curve (n^2 convention, mu = 0.6). On a sub-box of 8 x 8 x 16 cells of a model-B grid (dx = 10 kpc / 64) around the
  starburst, with densities and temperatures spread log-uniformly over the range of the wind.
* ``LIMIT_CASES``: ``cooling_time_step_limit`` on the same state.
* ``UPSTREAM_CASES``: the cooling curves and methods of upstream's own module (simple and piecewise power law,
  explicit and implicit, the floor variants, the per-step cap, the resolution limiter, uniform heating), compared with
  upstream's ``_cooling.py`` of ``4e18d3a``.

Code units of CGOLS: 1 kpc, 1e6 Msun, 100 km/s.
"""

# general
from typing import NamedTuple

# jax
import jax.numpy as jnp

# numerics
import numpy as np

# units and constants
import astropy.constants as const
import astropy.units as u

# astronomix constants
from astronomix._modules._cooling.cooling_options import (
    CIE_PARABOLIC,
    COOLING_FLOOR_CLIP,
    COOLING_OPERATOR_SPLIT,
    ELECTRON_HYDROGEN_DENSITY,
    EXPLICIT_COOLING,
    FUV_ATTENUATION_LINE_OF_SIGHT,
    FUV_ATTENUATION_LOCAL_JEANS,
    FUV_ATTENUATION_NONE,
    FUV_ATTENUATION_SLAB,
    IMPLICIT_COOLING,
    PIECEWISE_POWER_LAW,
    SIMPLE_POWER_LAW,
    SUBCYCLED_EXPLICIT_COOLING,
    TABULATED_EXACT_COOLING,
    TOTAL_NUMBER_DENSITY,
)

# astronomix containers
from astronomix import SimulationParams
from astronomix._modules._cooling.cooling_options import (
    CoolingConfig,
    CoolingCurveConfig,
    CoolingParams,
    FUVSourceParams,
    PiecewisePowerLawParams,
    SimplePowerLawParams,
)
from astronomix.units.unit_helpers import CodeUnits

# astronomix functions
from astronomix._modules._cooling._cooling import (
    fuv_line_of_sight_factor,
    get_effective_molecular_weights,
    get_pressure_from_temperature,
    tabulated_cooling_from_curve,
)
from astronomix._modules._cooling._cooling_tables import (
    TIGRESS_MU_H,
    TIGRESS_X_PART,
    cie_parabolic_cooling,
    ki02_gf12_cooling,
)

CODE_UNITS = CodeUnits(1 * u.kpc, 1e6 * u.M_sun, 100 * u.km / u.s)
GAMMA = 5.0 / 3.0

#: The sub-box: its shape, the cell size of a 64 x 64 x 128 model-B grid of a 10 x 10 x 20 kpc box, and the index of
#: its first cell on that grid (centred on the starburst at the box centre).
SHAPE = (8, 8, 16)
GRID_SPACING = 10.0 / 64
OFFSETS = (28, 28, 56)

#: The time step (a model-B step at this resolution) and the time of the FUV sources (6.8 Myr, while the star
#: formation rate rises from 5 to 20 Msun / yr).
TIME_STEP = 7.5e-4
TIME = 0.7

#: The composition of the KI02 + GF12 tables (cgols.py ``_KI02_X``, ``_KI02_Z``).
X_KI02, Z_KI02 = 0.76, 0.02


class Registry(NamedTuple):
    """The registered-variable indices ``update_pressure_by_cooling`` and ``cooling_time_step_limit`` read, for a
    state of five rows (density, three velocities, pressure)."""

    density_index: int = 0
    pressure_index: int = 4


REGISTRY = Registry()


class CellCenters(NamedTuple):
    """The three 1D cell-centre axes the FUV field reads (a stand-in for the helper data)."""

    cell_centers_x: jnp.ndarray
    cell_centers_y: jnp.ndarray
    cell_centers_z: jnp.ndarray


class _Positivity(NamedTuple):
    clamp_in_estimates: bool


class LimitConfig(NamedTuple):
    """The two fields of ``SimulationConfig`` that ``cooling_time_step_limit`` reads."""

    cooling_config: CoolingConfig
    positivity_config: _Positivity


def cell_centers(dtype):
    """The cell centres of the sub-box (code lengths)."""
    return CellCenters(
        *(jnp.asarray((offset + np.arange(n) + 0.5) * GRID_SPACING, dtype) for offset, n in zip(OFFSETS, SHAPE))
    )


def los_tau_table():
    """A smooth line-of-sight optical depth tau(R, z) of the first source: a disk-like column that falls off with the
    height and grows with the radius (stand-in for cgols.py ``build_fuv_los_tau_table``)."""
    radius = np.arange(0.0, 7.2 + 0.1, 0.2)
    height = np.arange(-10.1, 10.1 + 0.1, 0.2)
    tau = 3.0 * np.exp(-np.abs(height)[None, :] / 0.3) * (radius / (radius + 0.5))[:, None] + 0.01 * radius[:, None]
    return dict(los_tau_table=tau, los_r_spacing=0.2, los_z_min=float(height[0]), los_z_spacing=0.2)


def fuv_source_params():
    """The FUV field of model B (cgols.py ``build_fuv_source_params``): the starburst at the box centre with the
    feedback schedule's star formation rate (floored at 5 Msun / yr), softened over 300 pc, dust opacity of the
    TIGRESS composition, the Jeans cap at 40 K, the Kennicutt-Schmidt disk term."""
    myr_to_code = (1 * u.Myr).to(CODE_UNITS.code_time).value
    sfr_to_area = ((1 * u.M_sun / u.yr) / (2.5e-3 * u.M_sun / u.yr / u.kpc**2)).to(CODE_UNITS.code_length**2).value
    times_myr = [0.0, 5.0, 6.0, 10.0, 40.0, 45.0]
    sfr = [max(x, 5.0) for x in (0.0, 0.0, 5.0, 20.0, 20.0, 5.0)]
    return FUVSourceParams(
        source_positions=jnp.array([[5.0, 5.0, 10.0]]),
        source_weights=jnp.ones((1,)),
        softening_length=(300 * u.pc).to(CODE_UNITS.code_length).value,
        luminosity_times=jnp.array(times_myr) * myr_to_code,
        luminosity_values=jnp.array(sfr) * sfr_to_area,
        background=0.0024,
        dust_opacity=(1e-21 * u.cm**2 / (TIGRESS_MU_H * const.m_p))
        .to(CODE_UNITS.code_length**2 / CODE_UNITS.code_mass)
        .value,
        jeans_sound_speed_squared_cap=(const.k_B * 40 * u.K * TIGRESS_X_PART / (TIGRESS_MU_H * const.m_p))
        .to(CODE_UNITS.code_velocity**2)
        .value,
        gravitational_constant=const.G.to(
            CODE_UNITS.code_length**3 / (CODE_UNITS.code_mass * CODE_UNITS.code_time**2)
        ).value,
        disk_sfr_coefficient=2.5e-4 / 2.5e-3,
        disk_sfr_index=1.4,
        **{key: (jnp.asarray(value) if key == "los_tau_table" else value) for key, value in los_tau_table().items()},
    )


def ki02_setup():
    """The KI02 + GF12 tables of model B (the table top raised to T1 = 1e10 K, as cgols.py does)."""
    return ki02_gf12_cooling(
        CODE_UNITS,
        hydrogen_mass_fraction=X_KI02,
        metal_mass_fraction=Z_KI02,
        log10_T1_max=10.0,
    )


def ki02_curve_config():
    return CoolingCurveConfig(
        cooling_curve_type=PIECEWISE_POWER_LAW,
        density_convention=ELECTRON_HYDROGEN_DENSITY,
        uniform_log_tables=True,
    )


def model_b_cooling_config(**options):
    """The ``CoolingConfig`` of model B (cgols.py ``build_config``), with ``options`` replaced."""
    settings = dict(
        cooling=True,
        cooling_method=SUBCYCLED_EXPLICIT_COOLING,
        cooling_placement=COOLING_OPERATOR_SPLIT,
        floor_mode=COOLING_FLOOR_CLIP,
        max_subcycles=32,
        max_fractional_temperature_change=0.01,
        cooling_curve_config=ki02_curve_config(),
        fuv_point_source_heating=True,
        fuv_attenuation=FUV_ATTENUATION_LINE_OF_SIGHT,
        fuv_disk_source=True,
    )
    settings.update(options)
    return CoolingConfig(**settings)


def model_b_cooling_params(fuv=True, tabulated=False):
    """The ``CoolingParams`` of model B (cgols.py ``_cooling_params_kwargs``)."""
    setup = ki02_setup()
    params = CoolingParams(
        hydrogen_mass_fraction=X_KI02,
        metal_mass_fraction=Z_KI02,
        floor_temperature=setup.floor_temperature,
        max_thermal_energy_fraction=0.1,
        heating_rate=setup.heating_rate,
        heating_log10_T_table=setup.heating_log10_T_table,
        heating_factor_table=setup.heating_factor_table,
        fuv_source_params=fuv_source_params() if fuv else FUVSourceParams(),
        cooling_curve_params=setup.cooling_curve_params,
    )
    if tabulated:
        # cgols.py ``_with_tabulated_cooling`` with its defaults (CGOLS_COOLING_TAB_PSI=720, _REFINE=2)
        mu, mu_e, mu_H = get_effective_molecular_weights(X_KI02, Z_KI02, 0.0)
        prefactor = float(mu / (mu_e * mu_H))
        heating_rate = float(params.heating_rate)
        params = params._replace(
            tabulated_cooling=tabulated_cooling_from_curve(
                ki02_curve_config(),
                params,
                psi_minimum=heating_rate * 1e-4 / (prefactor * 1e7),
                psi_maximum=heating_rate * 1e5 / (prefactor * 1e-8),
                num_psi=720,
                refinement=2,
            )
        )
    return params


def kelvin_to_code_temperature(temperature_kelvin):
    """Kelvin to the rescaled temperature T k_B / m_p of the cooling module."""
    return float(
        (temperature_kelvin * u.K * const.k_B / const.m_p).to(CODE_UNITS.code_energy / CODE_UNITS.code_mass).value
    )


def cie_cooling_config():
    """Model B with the CGOLS CIE curve (cgols.py ``CGOLS_COOLING_CURVE=cie``)."""
    return CoolingConfig(
        cooling=True,
        cooling_method=SUBCYCLED_EXPLICIT_COOLING,
        cooling_placement=COOLING_OPERATOR_SPLIT,
        floor_mode=COOLING_FLOOR_CLIP,
        max_subcycles=32,
        max_fractional_temperature_change=0.01,
        cooling_curve_config=CoolingCurveConfig(
            cooling_curve_type=CIE_PARABOLIC, density_convention=TOTAL_NUMBER_DENSITY
        ),
    )


def cie_cooling_params():
    return CoolingParams(
        hydrogen_mass_fraction=0.76,
        metal_mass_fraction=0.02,
        mean_molecular_weight=0.6,
        floor_temperature=kelvin_to_code_temperature(1e4),
        max_thermal_energy_fraction=0.1,
        cooling_curve_params=cie_parabolic_cooling(CODE_UNITS),
    )


def with_cached_los_factor(cooling_params, centres):
    """``cooling_params`` with the line-of-sight factor evaluated once (``FUVSourceParams.los_factor_cache``)."""
    source = cooling_params.fuv_source_params
    return cooling_params._replace(
        fuv_source_params=source._replace(los_factor_cache=fuv_line_of_sight_factor(source, *centres))
    )


def model_b_state(cooling_params, dtype, seed=0):
    """Five rows (density, zero velocities, pressure) on the sub-box: densities 10^-4.5 .. 10^4.5 code units and
    temperatures from the floor to 10^7.5 times the floor, log-uniform (numpy, so the same in every process); about
    5 % of the cells start below the floor (0.1 .. 1 times it), which the hard floor lifts and a revert would not."""
    rng = np.random.default_rng(seed)
    density = 10.0 ** rng.uniform(-4.5, 4.5, SHAPE)
    temperature = float(cooling_params.floor_temperature) * 10.0 ** rng.uniform(0.0, 7.5, SHAPE)
    below_floor = rng.uniform(size=SHAPE) < 0.05
    temperature = np.where(
        below_floor, float(cooling_params.floor_temperature) * 10.0 ** rng.uniform(-1.0, 0.0, SHAPE), temperature
    )
    density = jnp.asarray(density, dtype)
    pressure = get_pressure_from_temperature(
        density,
        jnp.asarray(temperature, dtype),
        cooling_params.hydrogen_mass_fraction,
        cooling_params.metal_mass_fraction,
        cooling_params.mean_molecular_weight,
    )
    state = jnp.zeros((5,) + SHAPE, dtype)
    state = state.at[REGISTRY.density_index].set(density)
    return state.at[REGISTRY.pressure_index].set(pressure.astype(dtype))


def model_b_case(name):
    """``(cooling_config, cooling_params builder (centres -> CoolingParams))`` of a model-B case."""
    if name == "b_fuv_los":
        return model_b_cooling_config(), lambda centres: model_b_cooling_params()
    if name == "b_fuv_los_cache":
        return (
            model_b_cooling_config(cache_fuv_geometry=True),
            lambda centres: with_cached_los_factor(model_b_cooling_params(), centres),
        )
    if name == "b_fuv_slab":
        return model_b_cooling_config(fuv_attenuation=FUV_ATTENUATION_SLAB), lambda centres: model_b_cooling_params()
    if name == "b_fuv_jeans":
        return (
            model_b_cooling_config(fuv_attenuation=FUV_ATTENUATION_LOCAL_JEANS, fuv_disk_source=False),
            lambda centres: model_b_cooling_params(),
        )
    if name == "b_fuv_none":
        return (
            model_b_cooling_config(fuv_attenuation=FUV_ATTENUATION_NONE, fuv_disk_source=False),
            lambda centres: model_b_cooling_params(),
        )
    if name == "b_uniform_heating":
        return (
            model_b_cooling_config(fuv_point_source_heating=False, fuv_disk_source=False),
            lambda centres: model_b_cooling_params(fuv=False),
        )
    if name == "b_implicit":
        return (
            model_b_cooling_config(cooling_method=IMPLICIT_COOLING),
            lambda centres: model_b_cooling_params(),
        )
    if name == "b_tabulated":
        return (
            model_b_cooling_config(cooling_method=TABULATED_EXACT_COOLING),
            lambda centres: model_b_cooling_params(tabulated=True),
        )
    if name == "cie":
        return cie_cooling_config(), lambda centres: cie_cooling_params()
    raise ValueError(name)


#: The model-B cases, each evaluated in float32 (the production precision) and, for the ones named in
#: ``X64_CASES``, also in float64.
MODEL_B_CASES = (
    "b_fuv_los",
    "b_fuv_los_cache",
    "b_fuv_slab",
    "b_fuv_jeans",
    "b_fuv_none",
    "b_uniform_heating",
    "b_implicit",
    "b_tabulated",
    "cie",
)
X64_CASES = ("b_fuv_los", "b_fuv_los_cache", "cie")


def evaluate_model_b_case(name, dtype, update_pressure_by_cooling):
    """The pressure after one ``update_pressure_by_cooling`` (of the given library) on the fixed state, at the
    production call (``grid_spacing``, cell centres, the time, no backend: native). The state has no ghost cells: for
    the port the caller binds ``num_ghost_cells=0``, an argument the fork's main does not have."""
    cooling_config, make_cooling_params = model_b_case(name)
    centres = cell_centers(dtype)
    cooling_params = make_cooling_params(centres)
    params = SimulationParams(gamma=GAMMA, cooling_params=cooling_params)
    state = model_b_state(cooling_params, dtype)
    cooled = update_pressure_by_cooling(
        state,
        REGISTRY,
        cooling_config,
        params,
        TIME_STEP,
        grid_spacing=GRID_SPACING,
        helper_data=centres,
        time=TIME,
    )
    return np.asarray(state), np.asarray(cooled[REGISTRY.pressure_index])


#: ``(case, clamp_in_estimates)`` of the cooling-time limit.
LIMIT_CASES = (("b_fuv_los", False), ("b_fuv_los", True), ("cie", False))


def evaluate_limit_case(name, clamp_in_estimates, dtype, cooling_time_step_limit):
    """``cooling_time_step_limit`` (of the given library) on the fixed state; the minimum density is high, so that
    the clamp of ``clamp_in_estimates`` changes the limit."""
    cooling_config, make_cooling_params = model_b_case(name)
    cooling_params = make_cooling_params(cell_centers(dtype))
    params = SimulationParams(
        gamma=GAMMA, cooling_params=cooling_params, minimum_density=1e5, minimum_pressure=1e-6
    )
    state = model_b_state(cooling_params, dtype)
    config = LimitConfig(cooling_config, _Positivity(clamp_in_estimates))
    return np.asarray(cooling_time_step_limit(state, config, params, REGISTRY))


# -------------------------------------------------------------
# ============ upstream's own curves and methods ==============
# -------------------------------------------------------------


def _piecewise_curve():
    """The piecewise power-law curve of ``pytests/hydrodynamics/test_cooling_solver.py``."""
    log10_temperature = np.array([-4.0, -3.5, -3.0, -2.5, -2.0, -1.0, 0.0, 1.0])
    log10_cooling_function = np.array([-3.0, -1.5, -1.0, -1.3, -1.8, -2.3, -2.4, -2.1])
    slopes = np.diff(log10_cooling_function) / np.diff(log10_temperature)
    slopes = np.append(slopes, slopes[-1])
    return CoolingCurveConfig(cooling_curve_type=PIECEWISE_POWER_LAW), PiecewisePowerLawParams(
        log10_T_table=jnp.asarray(log10_temperature),
        log10_Lambda_table=jnp.asarray(log10_cooling_function),
        alpha_table=jnp.asarray(slopes),
        Y_table=jnp.zeros(len(log10_temperature)),
        reference_temperature=10.0,
    )


def upstream_case(name):
    """``(cooling_config, cooling_params, grid_spacing)`` of a case on upstream's options only."""
    curve_config, curve_params = _piecewise_curve()
    base = dict(hydrogen_mass_fraction=0.7, metal_mass_fraction=0.02, floor_temperature=1e-4)
    if name.startswith("simple"):
        curve_config = CoolingCurveConfig(cooling_curve_type=SIMPLE_POWER_LAW)
        curve_params = SimplePowerLawParams(factor=0.3, exponent=0.5, reference_temperature=1.0)
    method = EXPLICIT_COOLING if "explicit" in name else IMPLICIT_COOLING
    extra = {}
    grid_spacing = 0.0
    if "clamp" in name:
        extra["clamp_to_floor"] = True
    if "cap" in name:
        extra["max_cooling_fraction"] = 0.3
    if "heating" in name:
        extra["heating_rate"] = 0.02
    if "limiter" in name:
        extra["resolution_limiter_alpha"] = 4.0
        grid_spacing = 0.05
    cooling_config = CoolingConfig(cooling=True, cooling_method=method, cooling_curve_config=curve_config)
    cooling_params = CoolingParams(cooling_curve_params=curve_params, **base, **extra)
    return cooling_config, cooling_params, grid_spacing


UPSTREAM_CASES = (
    "piecewise_implicit",
    "piecewise_explicit",
    "piecewise_implicit_clamp",
    "piecewise_explicit_cap",
    "piecewise_implicit_heating",
    "piecewise_implicit_limiter",
    "simple_explicit",
    "simple_implicit_heating",
)


#: The cells of the upstream comparison (enough to count the ill-conditioned cells of the implicit update).
NUM_UPSTREAM_CELLS = 4096


def upstream_state(dtype, seed=1, density_ulps=0):
    """Five rows on ``NUM_UPSTREAM_CELLS`` cells: densities 10^-1 .. 10^3, temperatures 10^-4.5 .. 10^1 (around the
    curve's table); with ``density_ulps=1`` every density is moved up by one ulp (the pressure is kept)."""
    rng = np.random.default_rng(seed)
    density = 10.0 ** rng.uniform(-1.0, 3.0, NUM_UPSTREAM_CELLS)
    temperature = 10.0 ** rng.uniform(-4.5, 1.0, NUM_UPSTREAM_CELLS)
    density = jnp.asarray(density, dtype)
    pressure = get_pressure_from_temperature(density, jnp.asarray(temperature, dtype), 0.7, 0.02)
    if density_ulps:
        density = jnp.nextafter(density, jnp.asarray(jnp.inf, dtype))
    state = jnp.zeros((5, NUM_UPSTREAM_CELLS), dtype)
    state = state.at[REGISTRY.density_index].set(density)
    return state.at[REGISTRY.pressure_index].set(pressure.astype(dtype))


def evaluate_upstream_case(name, dtype, update_pressure_by_cooling, density_ulps=0):
    """The pressure after one ``update_pressure_by_cooling`` (of the given module) with upstream's signature."""
    cooling_config, cooling_params, grid_spacing = upstream_case(name)
    params = SimulationParams(gamma=GAMMA, cooling_params=cooling_params)
    state = upstream_state(dtype, density_ulps=density_ulps)
    cooled = update_pressure_by_cooling(state, REGISTRY, cooling_config, params, 0.05, grid_spacing=grid_spacing)
    return np.asarray(state), np.asarray(cooled[REGISTRY.pressure_index])
