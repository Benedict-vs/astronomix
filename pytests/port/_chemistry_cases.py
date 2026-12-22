"""
The fixed chemistry problems of the golden tests (``test_chemistry_port.py``, ``make_golden_chemistry.py``; task M3).

Imported by the generator in a process with the FORK's library on the path (main) and by the tests with the port's,
so everything here works with both APIs: where they differ (the dual energy and the passive scalars of the
configuration, the double precision of the fork's ``numerical_precision``) ``IS_PORT`` tells them apart.

The network is a small hydrogen-carbon network in the KROME format with photo-reactions, Lyman-Werner
dissociation, cosmic rays, recombination on dust and KROME's heating and cooling (the network of
``pytests/chemistry/test_radiation_field.py``); no data files. The emulator is a small fully connected net with
seeded random weights written to an npz in the format of ``attach_emulator``. The toy networks (``Counter``,
``Frozen``) are equinox modules for the transport and the clock.

Every function needs 64-bit floats (``jax.enable_x64``).
"""

# general
import os

# numerics
import numpy as np

# jax
import jax
import jax.numpy as jnp
import equinox as eqx

# astronomix
import astronomix.option_classes.simulation_config as simulation_config_module
from astronomix import SimulationConfig, SimulationParams, get_registered_variables
from astronomix._modules._chemistry.chemistry_options import (
    EMULATOR,
    SOURCE_COMPOSITION_FIXED,
    ChemistryConfig,
    ChemistryParams,
)
from astronomix._modules._chemistry._krome_photo import draine_intensity, photo_spectrum
from astronomix._modules._cooling.cooling_options import FUVSourceParams
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.option_classes.simulation_config import (
    FINITE_DIFFERENCE,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    PERIODIC_BOUNDARY,
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
)

#: The port has the solver-config API of upstream (``FDSolverConfig``); the fork has flat options.
IS_PORT = hasattr(simulation_config_module, "FDSolverConfig")

GAMMA = 5.0 / 3.0
COSMIC_RAY_RATE = 3.0e-17
DRAINE_LYMAN_WERNER = float(draine_intensity(12.87))
TIME_UNIT_SECONDS = 3.0e11

NETWORK = """# test network with radiation
@common: user_crate
@common: user_myfluxLW
@format:idx,R,R,P,P,rate
1,H2,H+,H2+,H,6.4d-10
@format:idx,R,R,P,rate
2,H+,E,H,H_recombination_on_dust(n,Tgas)
3,C+,E,C,4.67d-12*(Tgas/3d2)**(-0.6)
4,H+,E,H,3.5d-12*(Tgas/3d2)**(-0.75)
@format:idx,R,P,P,rate
5,H2,H,H,H2_solomonLW(user_myfluxLW)*krome_fshield(n,Tgas)
@photo_start
@format:idx,R,P,P,Tmin,Tmax,rate
6,C,C+,E,>11.26d0,<1.d2,1.2d-17*(energy_eV/11.26d0)**(-2)
7,H2+,H+,H,>2.65d0,<1.d2,1.0d-18
@photo_stop
@CR_start
@format:idx,R,P,P,rate
8,H,H+,E,4.6d-1*user_crate
@CR_stop
"""
FRACTIONS = {"H": 0.9, "H+": 1.0e-3, "H2": 5.0e-2, "H2+": 1.0e-9, "C": 1.0e-4, "C+": 4.0e-5}

#: The grid of the reaction cases: 2 x 2 x 4 cells of 0.5 in a box of 1 x 1 x 2.
REACTION_GRID = (2, 2, 4)


def network_file(directory):
    """Write the network into ``directory`` and return its path."""
    path = os.path.join(directory, "react_chemistry_port")
    with open(path, "w") as file:
        file.write(NETWORK)
    return path


# -------------------------------------------------------------
# ===================== ↓ configurations ↓ ====================
# -------------------------------------------------------------


def simulation_config(
    dimensionality=3, num_cells=None, dual_energy=False, num_passive_scalars=0, lsrk4=False, **options
):
    """A finite-difference ``SimulationConfig`` in either API, in double precision on the fork; ``lsrk4``: the
    low-storage RK4 of the CGOLS runs (the fork's ``RK4_LSRK``, upstream's ``LSRK4``)."""
    if IS_PORT:
        from astronomix.option_classes.simulation_config import LSRK4, FDSolverConfig, PassiveScalarConfig

        if dual_energy or lsrk4:
            solver_options = dict(time_integrator=LSRK4) if lsrk4 else {}
            options["solver_config"] = FDSolverConfig(dual_energy=dual_energy, **solver_options)
        if num_passive_scalars:
            options["passive_scalar_config"] = PassiveScalarConfig(num_scalars=num_passive_scalars)
    else:
        from astronomix.option_classes.simulation_config import DOUBLE_PRECISION

        options["numerical_precision"] = DOUBLE_PRECISION
        if lsrk4:
            from astronomix.option_classes.simulation_config import RK4_LSRK

            options["time_integrator"] = RK4_LSRK
        if dual_energy:
            options["dual_energy"] = True
        if num_passive_scalars:
            options["num_passive_scalars"] = num_passive_scalars
    if num_cells is not None:
        options["num_cells"] = num_cells
    return SimulationConfig(
        dimensionality=dimensionality,
        solver_mode=FINITE_DIFFERENCE,
        backend_config=options.pop("backend_config", BackendConfig(backend=NATIVE_JAX)),
        progress_bar=False,
        **options,
    )


def periodic_boundaries():
    """Periodic boundaries on every axis."""
    edge = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    return BoundarySettings(edge, edge, edge)


# -------------------------------------------------------------
# ===================== ↓ reaction solvers ↓ ==================
# -------------------------------------------------------------


def krome_chemistry(directory, field=1.0, **overrides):
    """The KROME test network with thermochemistry, as ``build_chemistry_from_network_file`` builds it."""
    from astronomix.setup_helpers import build_chemistry_from_network_file

    chemistry_config, chemistry_params, species = build_chemistry_from_network_file(
        network_file(directory), "krome",
        number_density_unit_cgs=1.0, temperature_unit_kelvin=1.0, time_unit_seconds=TIME_UNIT_SECONDS,
        cosmic_ray_rate=COSMIC_RAY_RATE, thermochemistry=True, cooling_courant=1e3, floor_temperature=10.0,
        absolute_tolerance=1e-14, relative_tolerance=1e-8, max_steps=4096,
        krome_h2_formation_on_dust=True, krome_shielding="WG11",
        krome_photo_bins=photo_spectrum("draine", 5.0, 13.6, 10, scale=field),
        krome_user_variables={"user_myfluxLW": field * DRAINE_LYMAN_WERNER},
        krome_radiation_user_variables=("user_myfluxLW",),
        temperature_from_species=True,
    )  # fmt: skip
    return chemistry_config._replace(**overrides), chemistry_params, tuple(species)


def emulator_npz(directory, species, seed=0, hidden=8):
    """A fully connected emulator (softplus, residual) with small seeded random weights, in the format of
    ``attach_emulator``; returns its path."""
    rng = np.random.default_rng(seed)
    quantities = len(species) + 1
    path = os.path.join(directory, f"emulator_{seed}.npz")
    np.savez(
        path,
        quantity_names=np.asarray(list(species) + ["T"]),
        architecture=np.asarray("fcnn"),
        activation=np.asarray("softplus"),
        residual=np.asarray(True),
        n_layers=np.asarray(2),
        W0=0.05 * rng.standard_normal((hidden, quantities + 2)),
        b0=0.05 * rng.standard_normal(hidden),
        W1=0.05 * rng.standard_normal((quantities, hidden)),
        b1=0.01 * rng.standard_normal(quantities),
        input_mean=rng.uniform(-3.0, 0.0, quantities),
        input_std=rng.uniform(1.0, 2.0, quantities),
        param_mean=np.asarray(1.0),
        param_std=np.asarray(1.5),
        time_grid_seconds=np.geomspace(1.0e9, 1.0e13, 16),
        domain_log_nh=np.asarray([-2.0, 4.0]),
        domain_log_t=np.asarray([1.0, 5.0]),
    )
    return path


#: The reaction cases: solver, radiation field per cell, sub-cycling (the ``chemistry_dt`` handed to the per-step
#: update in units of ``dt``, ``None``: none), density gate [cm^-3], dual energy.
REACTION_CASES = {
    "kvaerno5": dict(solver="kvaerno5"),
    "kvaerno5_radiation": dict(solver="kvaerno5", radiation=True),
    "kvaerno5_subcycle_due": dict(solver="kvaerno5", chemistry_dt=3.0),
    "kvaerno5_subcycle_skip": dict(solver="kvaerno5", chemistry_dt=0.0),
    "kvaerno5_density_gate": dict(solver="kvaerno5", chemistry_dt=2.5, gate=50.0),
    "kvaerno5_dual_energy": dict(solver="kvaerno5", dual_energy=True),
    "kernel": dict(solver="kernel"),
    "kernel_radiation": dict(solver="kernel", radiation=True),
    "emulator": dict(solver="emulator"),
    "hybrid": dict(solver="hybrid", chemistry_dt=2.5, gate=50.0),
}
#: The cases that need gradsolve and warp-lang.
KERNEL_CASES = ("kernel", "kernel_radiation")

#: The time step and the time at its end; the FUV sources of the radiation cases (``fuv_sources``) are a point
#: source above the box whose luminosity rises 100-fold over the step, so the field at the start, the middle and the
#: end of the step differ by factors of ten.
REACTION_DT = 0.02
REACTION_END_TIME = 0.5


def fuv_sources():
    """The FUV sources of the radiation cases (built when called, in the precision of the caller)."""
    return FUVSourceParams(
        source_positions=jnp.asarray([[0.5, 0.5, 1.6]]),
        source_weights=jnp.ones((1,)),
        softening_length=0.2,
        luminosity_times=jnp.asarray([REACTION_END_TIME - REACTION_DT, REACTION_END_TIME]),
        luminosity_values=jnp.asarray([3.0, 300.0]),
        background=0.0024,
    )


def reaction_case(directory, name):
    """``(config, params, registered_variables, state, helper_data, dt, current_time, chemistry_dt)`` of a case."""
    case = REACTION_CASES[name]
    solver = case["solver"]
    overrides = {}
    if case.get("radiation"):
        overrides["radiation_field_per_cell"] = True
    if case.get("chemistry_dt") is not None:
        overrides["chemistry_step_target"] = 4.0 * REACTION_DT
    if case.get("gate"):
        overrides["chemistry_subcycle_density_threshold_cgs"] = case["gate"]
    chemistry_config, chemistry_params, species = krome_chemistry(directory, **overrides)
    if case.get("radiation"):
        chemistry_params = chemistry_params._replace(fuv_source_params=fuv_sources())
    if solver == "kernel":
        from astronomix.setup_helpers import attach_per_cell_kernel

        chemistry_config = attach_per_cell_kernel(
            chemistry_config, chemistry_params, GAMMA, cache_key=("chemistry-port-golden", name)
        )
    elif solver in ("emulator", "hybrid"):
        from astronomix.setup_helpers import attach_emulator

        chemistry_config, chemistry_params = attach_emulator(
            chemistry_config, chemistry_params, emulator_npz(directory, species)
        )
        if solver == "hybrid":
            chemistry_config = chemistry_config._replace(stiff_core_capacity=4)
    assert chemistry_config.solver == EMULATOR or solver not in ("emulator", "hybrid")

    config = simulation_config(
        num_cells=REACTION_GRID[0],
        box_size=1.0,
        dual_energy=bool(case.get("dual_energy")),
        chemistry_config=chemistry_config,
    )
    registered_variables = get_registered_variables(config)
    params = SimulationParams(gamma=GAMMA, chemistry_params=chemistry_params, t_end=1.0)
    if IS_PORT:
        params = params._replace(step_start_time=REACTION_END_TIME - REACTION_DT)

    # hydrogen nuclei from 3 to 300 per cm^3, temperatures from 50 K to 8000 K, ionisation and H2 vary per cell
    rng = np.random.default_rng(1)
    hydrogen = 10.0 ** rng.uniform(0.5, 2.5, REACTION_GRID)
    temperature = 10.0 ** rng.uniform(np.log10(50.0), np.log10(8000.0), REACTION_GRID)
    state = np.zeros((registered_variables.num_vars,) + REACTION_GRID)
    state[registered_variables.density_index] = 1.4 * hydrogen
    for axis, index in enumerate((registered_variables.velocity_index.x, registered_variables.velocity_index.y,
                                  registered_variables.velocity_index.z)):  # fmt: skip
        state[index] = rng.uniform(-1.0, 1.0, REACTION_GRID)
    start = registered_variables.chemistry_species_index
    particles = np.zeros(REACTION_GRID)
    ionised = 10.0 ** rng.uniform(-4.0, -1.0, REACTION_GRID)
    molecular = 10.0 ** rng.uniform(-3.0, -0.5, REACTION_GRID)
    fractions = dict(FRACTIONS)
    for index, name in enumerate(species):
        if name == "E":
            continue
        value = fractions[name] * hydrogen
        if name == "H+":
            value = ionised * hydrogen
        if name == "H2":
            value = molecular * hydrogen
        state[start + index] = value
        particles += value
    electrons = state[start + species.index("H+")] + state[start + species.index("H2+")] + state[start + species.index("C+")]
    state[start + species.index("E")] = electrons
    particles += electrons
    state[registered_variables.pressure_index] = particles * temperature
    if registered_variables.internal_energy_active:
        # a stale g on purpose: the update must resync it
        state[registered_variables.internal_energy_index] = 0.5 * state[registered_variables.pressure_index] / (GAMMA - 1.0)

    centres = [jnp.asarray((np.arange(n) + 0.5) * 0.5) for n in REACTION_GRID]
    helper_data = HelperData(cell_centers_x=centres[0], cell_centers_y=centres[1], cell_centers_z=centres[2])
    chemistry_dt = None if case.get("chemistry_dt") is None else jnp.asarray(case["chemistry_dt"] * REACTION_DT)
    return (
        config,
        params,
        registered_variables,
        jnp.asarray(state),
        helper_data,
        jnp.asarray(REACTION_DT),
        jnp.asarray(REACTION_END_TIME),
        chemistry_dt,
    )


def per_step_reaction(directory, name):
    """The once-per-step update with the chemistry of a case, through the library's hook (the fork:
    ``_iteration_level_updates``; the port: ``per_step_updates``)."""
    config, params, registered_variables, state, helper_data, dt, current_time, chemistry_dt = reaction_case(
        directory, name
    )
    if IS_PORT:
        from astronomix._modules._per_step_updates import per_step_updates

        return per_step_updates(
            state, dt, config, params, helper_data, registered_variables, current_time, chemistry_dt=chemistry_dt
        )
    from astronomix._modules._iteration_level_updates import _iteration_level_updates

    return _iteration_level_updates(
        state, None, None, dt, config, params, helper_data, registered_variables, current_time,
        chemistry_dt=chemistry_dt,
    )[2]  # fmt: skip


# -------------------------------------------------------------
# =================== ↓ transport (golden b) ↓ ================
# -------------------------------------------------------------


class Frozen(eqx.Module):
    """No reactions: the species are only transported."""

    def __call__(self, time, abundances, temperature, cr_rate, fuv, av, modifier_a, modifier_b):
        return jnp.zeros_like(abundances)


class Counter(eqx.Module):
    """The first species grows at a constant rate, the others stay: after reactions over a total time ``T`` the
    first species has grown by ``rate T`` exactly (a constant right-hand side is integrated exactly), however the
    time was split into reactions."""

    rate: jax.Array

    def __call__(self, time, abundances, temperature, cr_rate, fuv, av, modifier_a, modifier_b):
        return jnp.zeros_like(abundances).at[0].set(self.rate)


HYDROGEN_HELIUM = ("H", "H+", "He", "He+", "He++", "E")
#: per unit mass: 0.7 hydrogen nuclei and 0.075 helium nuclei, neutral gas
SOURCE_GAS = np.array([0.35, 0.35, 0.025, 0.025, 0.025, 0.35 + 0.025 + 0.05])


def toy_chemistry(species, network, composition=True, **overrides):
    """The chemistry containers of a toy network (code units = CGS units)."""
    from astronomix.setup_helpers.chemistry_setup import species_composition

    chemistry_config = ChemistryConfig(
        chemistry=True,
        number_of_chemical_species=len(species),
        species_names=tuple(species),
        number_of_reactions=1,
        electron_index=species.index("E") if "E" in species else -1,
        **(species_composition(species) if composition else {}),
    )._replace(**overrides)
    chemistry_params = ChemistryParams(
        network=network, atol=1e-12, rtol=1e-9, rate_modifier_a=jnp.ones(1), rate_modifier_b=jnp.zeros(1)
    )
    return chemistry_config, chemistry_params


#: The transport cases: the restoration of the element totals (the default), without it, a run of one
#: composition, and a CGOLS wind whose gas has a composition of its own.
TRANSPORT_CASES = {
    "restored": dict(),
    "not_restored": dict(conserve_elements_in_transport=False),
    "uniform": dict(uniform_composition=True),
    "wind_source_composition": dict(source_composition=SOURCE_COMPOSITION_FIXED, wind=True),
}
TRANSPORT_CELLS = 12
TRANSPORT_DT = 0.01
TRANSPORT_START_TIME = 0.3


def transport_case(name):
    """``(config, params, registered_variables, state, helper_data)`` of a transport case: a 12^3 periodic box,
    an over-dense blob in a shear flow, hydrogen and helium with ionisation fronts and a composition gradient."""
    from astronomix._modules._cgols_wind.cgols_wind_options import CGOLSWindConfig, CGOLSWindParams
    from astronomix.data_classes.simulation_helper_data import _helper_data_requirements, get_helper_data

    case = dict(TRANSPORT_CASES[name])
    wind = case.pop("wind", False)
    chemistry_config, chemistry_params = toy_chemistry(HYDROGEN_HELIUM, Frozen(), **case)
    chemistry_params = chemistry_params._replace(source_abundances=jnp.asarray(SOURCE_GAS))
    options = {}
    params_options = {}
    if wind:
        options["cgols_wind_config"] = CGOLSWindConfig(cgols_wind=True)
        params_options["cgols_wind_params"] = CGOLSWindParams(
            injection_radius=0.2,
            schedule_times=jnp.asarray([0.0, 0.25, 1.0]),
            schedule_mass_rates=jnp.asarray([0.5, 2.0, 4.0]),
            schedule_energy_rates=jnp.asarray([10.0, 40.0, 80.0]),
        )
    cells = TRANSPORT_CELLS
    config = simulation_config(
        num_cells=cells,
        box_size=1.0,
        boundary_settings=periodic_boundaries(),
        chemistry_config=chemistry_config,
        lsrk4=True,
        **options,
    )
    from astronomix import finalize_config

    registered_variables = get_registered_variables(config)
    config = finalize_config(config, (registered_variables.num_vars,) + (cells,) * 3)
    params = SimulationParams(gamma=GAMMA, chemistry_params=chemistry_params, t_end=1.0, **params_options)
    if IS_PORT:
        params = params._replace(step_start_time=TRANSPORT_START_TIME)
    helper_data = get_helper_data(config, None, padded=False, requirements=_helper_data_requirements(config))

    axis = (np.arange(cells) + 0.5) / cells
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    density = 1.0 + 2.0 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2) / 0.02)
    state = np.zeros((registered_variables.num_vars, cells, cells, cells))
    state[registered_variables.density_index] = density
    state[registered_variables.velocity_index.x] = 0.5
    state[registered_variables.velocity_index.y] = 0.3 * np.sin(2.0 * np.pi * x)
    state[registered_variables.velocity_index.z] = 0.2 * np.cos(2.0 * np.pi * y)
    state[registered_variables.pressure_index] = 1.0
    # hydrogen per unit mass 0.6 to 0.8 (a gradient), helium 0.1; fronts of the ionisation in the same cells
    hydrogen = 0.7 + 0.1 * np.tanh((x - 0.5) / 0.1)
    ionised = 0.5 * (1.0 + np.tanh((np.hypot(x - 0.5, y - 0.5) - 0.25) / 0.05))
    doubly = ionised * 0.5 * (1.0 + np.tanh((z - 0.6) / 0.05))
    per_mass = np.stack([
        hydrogen * (1.0 - ionised), hydrogen * ionised,
        0.1 * (1.0 - ionised), 0.1 * (ionised - doubly), 0.1 * doubly,
        hydrogen * ionised + 0.1 * (ionised - doubly) + 0.2 * doubly,
    ])  # fmt: skip
    start = registered_variables.chemistry_species_index
    state[start : start + len(HYDROGEN_HELIUM)] = per_mass * density[None]
    return config, params, registered_variables, jnp.asarray(state), helper_data


def transport_pieces(name):
    """The pieces of the species transport of one step, each from a fixed input: the advected abundances per unit
    mass, the density the sources add (``None`` without them) and the reattached species with a fixed density
    after the step (1.1 times the density at the start)."""
    config, params, registered_variables, state, helper_data = transport_case(name)
    if IS_PORT:
        from astronomix._modules._chemistry._species_transport import (
            reattach_chemical_species,
            split_off_chemical_species,
        )

        without, transported, reduced = split_off_chemical_species(
            state, jnp.asarray(TRANSPORT_DT), config, params, helper_data, registered_variables
        )
        abundances, source_density = transported
        reattached = reattach_chemical_species(
            without.at[reduced.density_index].multiply(1.1), transported, config, params, reduced
        )
    else:
        from astronomix._fluid_equations._passive_scalars import _fill_scalar_ghost_cells
        from astronomix._modules._chemistry._species_transport import (
            advect_chemical_species,
            mix_source_composition,
            species_from_abundances,
        )
        from astronomix._modules._time_integrator_sources import _density_added_by_sources
        from astronomix.option_classes.simulation_config import GHOST_CELLS

        start = registered_variables.chemistry_species_index
        reduced = registered_variables._replace(
            num_vars=start, chemistry_species_index=-1, num_chemical_species=0, chemistry_species_active=False
        )
        without = state[:start]
        abundances = advect_chemical_species(
            state[start:], without, jnp.asarray(TRANSPORT_DT), config, reduced,
            reference_abundances=params.chemistry_params.source_abundances,
        )  # fmt: skip
        source_density = None
        if (
            config.chemistry_config.source_composition == SOURCE_COMPOSITION_FIXED
            and not config.chemistry_config.uniform_composition
        ):
            source_density = _density_added_by_sources(
                without, jnp.asarray(TRANSPORT_DT), config, params, helper_data, reduced, TRANSPORT_START_TIME
            )
        new_density = 1.1 * without[reduced.density_index]
        mixed = abundances
        if source_density is not None:
            mixed = mix_source_composition(
                abundances, new_density, source_density, params.chemistry_params.source_abundances,
                config.chemistry_config,
            )  # fmt: skip
        if config.boundary_handling == GHOST_CELLS:
            mixed = _fill_scalar_ghost_cells(mixed, config)
        reattached = jnp.concatenate(
            [without.at[reduced.density_index].multiply(1.1), species_from_abundances(mixed, new_density)], axis=0
        )
    return abundances, source_density, reattached


def evolve_one_step(name):
    """One finite-difference step (``_evolve_state_fd``, LSRK4) of a transport case."""
    config, params, registered_variables, state, helper_data = transport_case(name)
    if IS_PORT:
        from astronomix._finite_difference._evolve_state import _evolve_state_fd

        return _evolve_state_fd(
            state, jnp.asarray(TRANSPORT_DT), GAMMA, config, params, helper_data, registered_variables
        )
    from astronomix._finite_difference._state_evolution._evolve_state import _evolve_state_fd

    return _evolve_state_fd(
        state, jnp.asarray(TRANSPORT_DT), GAMMA, config, params, helper_data, registered_variables,
        TRANSPORT_START_TIME,
    )  # fmt: skip


# -------------------------------------------------------------
# ================ ↓ open boundaries (golden d) ↓ ==============
# -------------------------------------------------------------

#: The runs with ghost cells: open boundaries on every axis, the flow along x into the box on the left and out of it
#: on the right (``inflow``), or out of the box on every side (``outflow``).
BOUNDARY_CASES = ("inflow", "outflow")
BOUNDARY_CELLS = 12
BOUNDARY_STEPS = 3
#: The ghost layers of the fork in 3D (the port sets the larger number the species transport reads).
MAIN_GHOST_LAYERS = 4


def boundary_problem(name):
    """``(state, config, params, registered_variables)`` of a run with open boundaries (not finalized: the caller
    calls ``finalize_config``): hydrogen and helium without reactions, whose composition and ionisation differ from
    cell to cell, also in the cells next to the boundaries, in ``BOUNDARY_STEPS`` fixed LSRK4 steps."""
    from astronomix import construct_primitive_state

    chemistry_config, chemistry_params = toy_chemistry(HYDROGEN_HELIUM, Frozen(), chemistry_step_target=1.0e30)
    cells = BOUNDARY_CELLS
    edge = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
    config = simulation_config(
        num_cells=cells, box_size=1.0, boundary_settings=BoundarySettings(edge, edge, edge),
        chemistry_config=chemistry_config, lsrk4=True, fixed_timestep=True, num_timesteps=BOUNDARY_STEPS,
    )  # fmt: skip
    registered_variables = get_registered_variables(config)
    axis = (np.arange(cells) + 0.5) / cells
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    density = 1.0 + 0.5 * np.sin(5.0 * x + 3.0 * y) * np.cos(4.0 * z)
    velocities = [np.full(x.shape, 0.8), 0.8 * (y - 0.5), 0.8 * (z - 0.5)]
    if name == "outflow":
        velocities[0] = 0.8 * (x - 0.5)
    state = construct_primitive_state(
        config=config, registered_variables=registered_variables, density=jnp.asarray(density),
        velocity_x=jnp.asarray(velocities[0]), velocity_y=jnp.asarray(velocities[1]),
        velocity_z=jnp.asarray(velocities[2]), gas_pressure=jnp.ones(density.shape),
    )  # fmt: skip
    # neutral gas on the left, ionised gas on the right, a cell-to-cell variation on top
    rng = np.random.default_rng(5)
    ionised = 0.8 * x + 0.2 * rng.uniform(0.0, 1.0, x.shape)
    doubly = ionised * rng.uniform(0.2, 0.8, x.shape)
    hydrogen = 0.7 + 0.1 * np.sin(6.0 * x)
    per_mass = np.stack([
        hydrogen * (1.0 - ionised), hydrogen * ionised,
        0.1 * (1.0 - ionised), 0.1 * (ionised - doubly), 0.1 * doubly,
        hydrogen * ionised + 0.1 * (ionised - doubly) + 0.2 * doubly,
    ])  # fmt: skip
    state = state.at[registered_variables.chemistry_species_index :].set(jnp.asarray(per_mass * density[None]))
    # a sound speed of 1.6 and a flow of at most 0.9: well inside the stability limit
    params = SimulationParams(t_end=BOUNDARY_STEPS * 0.15 / cells, gamma=GAMMA, chemistry_params=chemistry_params)
    return state, config, params, registered_variables


def boundary_run(name, ghost_layers=None):
    """The final state of a run with open boundaries; ``ghost_layers`` replaces the number ``finalize_config`` set."""
    from astronomix import finalize_config, time_integration

    state, config, params, registered_variables = boundary_problem(name)
    config = finalize_config(config, state.shape)
    if ghost_layers is not None:
        config = config._replace(num_ghost_cells=ghost_layers)
    elif not IS_PORT:
        assert config.num_ghost_cells == MAIN_GHOST_LAYERS
    return time_integration(state, config, params, registered_variables)


# -------------------------------------------------------------
# ===================== ↓ registry (golden c) ↓ ===============
# -------------------------------------------------------------

#: The layouts of the registry golden: the species block behind everything (dual energy, passive scalars, MHD).
REGISTRY_CASES = {
    "hydro_3d": dict(dimensionality=3),
    "hydro_1d": dict(dimensionality=1),
    "dual_energy_scalars_3d": dict(dimensionality=3, dual_energy=True, num_passive_scalars=2),
    "mhd_3d": dict(dimensionality=3, mhd=True),
    "mhd_dual_energy_scalars_3d": dict(dimensionality=3, mhd=True, dual_energy=True, num_passive_scalars=3),
}
REGISTRY_FIELDS = (
    "num_vars", "density_index", "pressure_index", "internal_energy_index", "passive_scalar_index",
    "num_passive_scalars", "chemistry_species_index", "num_chemical_species", "chemistry_species_active",
)  # fmt: skip


def registry_layout(name):
    """The registry fields of a layout with four species (``REGISTRY_FIELDS``), as integers."""
    chemistry_config, _ = toy_chemistry(("He", "He+", "He++", "E"), Frozen())
    config = simulation_config(chemistry_config=chemistry_config, **REGISTRY_CASES[name])
    registered_variables = get_registered_variables(config)
    return np.asarray([int(getattr(registered_variables, field)) for field in REGISTRY_FIELDS])


# -------------------------------------------------------------
# ===================== ↓ the chemistry clock ↓ ===============
# -------------------------------------------------------------

#: The rate of ``Counter`` in the clock runs, per code time unit.
COUNTER_RATE = 0.25
#: The clock runs: the target of the sub-cycling and the end time (about ten adaptive steps of 6e-3).
CLOCK_STEP_TARGET = 0.014
CLOCK_END_TIME = 0.06
CLOCK_CELLS = 8


def clock_problem(step_target=CLOCK_STEP_TARGET, t_end=CLOCK_END_TIME, **config_options):
    """``(state, config, params, registered_variables)`` of the clock runs: a periodic 8^3 box with a blob in a
    shear flow and the ``Counter`` network on the species ``A`` (reacts) and ``B`` (does not)."""
    from astronomix import construct_primitive_state, finalize_config

    chemistry_config, chemistry_params = toy_chemistry(
        ("A", "B"), Counter(jnp.asarray(COUNTER_RATE)), composition=False, chemistry_step_target=step_target
    )
    cells = CLOCK_CELLS
    config_options.setdefault("lsrk4", True)
    config = simulation_config(
        num_cells=cells, box_size=1.0, boundary_settings=periodic_boundaries(), chemistry_config=chemistry_config,
        **config_options,
    )  # fmt: skip
    registered_variables = get_registered_variables(config)
    axis = (np.arange(cells) + 0.5) / cells
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    density = jnp.asarray(1.0 + 2.0 * np.exp(-((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2) / 0.02))
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=density,
        velocity_x=jnp.full(density.shape, 0.5),
        velocity_y=jnp.asarray(0.3 * np.sin(2.0 * np.pi * x)),
        velocity_z=jnp.zeros(density.shape),
        gas_pressure=jnp.ones_like(density),
    )
    start = registered_variables.chemistry_species_index
    state = state.at[start].set(0.5 * density).at[start + 1].set(0.5 * density)
    config = finalize_config(config, state.shape)
    params = SimulationParams(t_end=t_end, gamma=GAMMA, chemistry_params=chemistry_params)
    return state, config, params, registered_variables


def record_reactions(monkeypatch=None):
    """Patch ``update_chemistry`` where the library's per-step chemistry calls it so that every call that runs
    appends its time step to the returned list (through ``jax.debug.callback``: a skipped branch of the clock's
    ``lax.cond`` records nothing). With ``monkeypatch`` (pytest) the patch is undone after the test."""
    import importlib

    module = importlib.import_module(
        "astronomix._modules._chemistry._reaction_step" if IS_PORT else "astronomix._modules._iteration_level_updates"
    )
    original = module.update_chemistry
    calls = []

    def recorded(state, registered_variables, chemistry_config, simulation_params, time_step, *arguments, **keywords):
        # The step travels as its bits: the host callback runs in another thread, where the 64-bit mode of a
        # ``jax.enable_x64`` context is off and a float64 array would arrive rounded to float32.
        dtype = np.dtype(jnp.asarray(time_step).dtype)
        bits = jax.lax.bitcast_convert_type(jnp.asarray(time_step), jnp.uint32)
        jax.debug.callback(
            lambda value: calls.append(float(np.asarray(value, np.uint32).reshape(-1).view(dtype)[0])), bits
        )
        return original(state, registered_variables, chemistry_config, simulation_params, time_step, *arguments,
                        **keywords)  # fmt: skip

    if monkeypatch is None:
        module.update_chemistry = recorded
    else:
        monkeypatch.setattr(module, "update_chemistry", recorded)
    jax.clear_caches()
    return calls


def clock_run(**problem_options):
    """A clock run through ``time_integration``: ``(final state, time steps of the reactions)``. Patches
    ``update_chemistry`` for good (for the generator's process)."""
    from astronomix import time_integration

    calls = record_reactions()
    state, config, params, registered_variables = clock_problem(**problem_options)
    final = np.asarray(time_integration(state, config, params, registered_variables))
    jax.effects_barrier()
    return final, np.asarray(calls)
