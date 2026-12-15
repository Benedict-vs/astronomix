"""
Iteration-level updates applied once before each hydro step.

These are the physics modules that run as a discrete update on the primitive
state at the start of every time step — stellar wind, cosmic-ray injection,
cooling, the neural-net / CNN correctors, viscosity, turbulent forcing, frame
tracking and the per-step positivity floor. Their counterpart is
``_time_integrator_sources``, which instead enters the hydro integrator as a
right-hand-side source term.
"""

# general
from functools import partial

# typing
from typing import Union
from jaxtyping import Array, Float

# jax
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec

# astronomix constants
from astronomix.option_classes.simulation_config import (
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    IDEAL_GAS,
    POSITIVITY_HARD_FLOOR,
    STATE_TYPE,
)

# astronomix containers
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix functions
from astronomix._modules._chemistry._chemistry import update_chemistry
from astronomix._pallas_helpers import (
    _current_pallas_mesh,
    _resolve_state_pspec,
    pallas_mesh_context,
    shard_map,
)
from astronomix._finite_volume._sharding import (
    run_in_shard_map,
    get_active_fv_sharding,
)
from astronomix._modules._cnn_mhd_corrector._cnn_mhd_corrector import _cnn_mhd_corrector
from astronomix._modules._cooling._cooling import fuv_radiation_field, update_pressure_by_cooling
from astronomix._modules._cooling._simple_mixing_cooling import (
    update_pressure_by_cooling_mixing,
)
from astronomix._modules._cooling.cooling_options import (
    COOLING_IN_RK_STAGES,
    COOLING_OPERATOR_SPLIT,
    SIMPLE_MIXING_LAYER_COOLING,
)
from astronomix._modules._cosmic_rays.cr_injection import inject_crs_at_strongest_shock
from astronomix._modules._frame_tracking._frame_tracking import _frame_tracking
from astronomix._modules._magnetic_injection._magnetic_injection import (
    inject_cluster_magnetic_fields,
)
from astronomix._modules._neural_net_force._neural_net_force import _neural_net_force
from astronomix._modules._stellar_wind.stellar_wind import _wind_injection
from astronomix._modules._turbulent_forcing._turbulent_forcing import (
    _apply_forcing,
    _apply_ou_forcing,
)
from astronomix._modules._viscosity._viscosity import fv_viscosity_update
from astronomix.shock_finder.shock_finder import shock_criteria


def _apply_cooling(
    primitive_state: STATE_TYPE,
    dt: Float[Array, ""],
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
    helper_data=None,
    time=0.0,
) -> STATE_TYPE:
    """Apply the cooling operator to the primitive state for one step ``dt``.

    Dispatches the mixing-layer curve to its own driver, exactly as the
    finite-difference source-term path in ``_time_integrator_sources`` does.
    """
    if (
        config.cooling_config.cooling_curve_config.cooling_curve_type
        == SIMPLE_MIXING_LAYER_COOLING
    ):
        return update_pressure_by_cooling_mixing(
            primitive_state,
            registered_variables,
            config.cooling_config,
            params,
            dt,
        )

    return update_pressure_by_cooling(
        primitive_state,
        registered_variables,
        config.cooling_config,
        params,
        dt,
        grid_spacing=config.grid_spacing,
        helper_data=helper_data,
        time=time,
        backend_config=config.backend_config,
    )


def has_post_step_updates(config: SimulationConfig) -> bool:
    """Whether ``_post_step_updates`` has anything to do (static gate)."""
    return (
        config.cooling_config.cooling
        and config.cooling_config.cooling_placement == COOLING_OPERATOR_SPLIT
    ) or config.magnetic_injection_config.magnetic_injection


@partial(jax.jit, static_argnames=["config", "registered_variables"])
def _post_step_updates(
    primitive_state: STATE_TYPE,
    dt: Float[Array, ""],
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
    helper_data=None,
    time=0.0,
) -> STATE_TYPE:
    """Apply the operator-split physics that runs *after* the hydro update.

    The counterpart of ``_iteration_level_updates`` (which runs *before* the
    hydro update) and of ``_time_integrator_sources`` (which enters the RK
    stages). Currently this holds only cooling with
    ``cooling_placement == COOLING_OPERATOR_SPLIT``, i.e. the true Lie splitting
    Cholla / CGOLS use: one cooling application per hydro step, on the state the
    hydro update just produced. Solver-mode agnostic, so FV and FD get identical
    splitting.

    After the cooling come the cluster magnetic loops
    (``magnetic_injection_config``), FD MHD only.

    Args:
        primitive_state: The primitive state array, post hydro update.
        dt: The time step just taken.
        config: The simulation configuration.
        params: The simulation parameters.
        registered_variables: The registered variables.
        helper_data: The helper data (cell centres for the FUV heating).
        time: The time at the middle of the step just taken (FUV heating).

    Returns:
        The primitive state with the operator-split updates applied.
    """

    if (
        config.cooling_config.cooling
        and config.cooling_config.cooling_placement == COOLING_OPERATOR_SPLIT
    ):
        primitive_state = _apply_cooling(
            primitive_state, dt, config, params, registered_variables,
            helper_data=helper_data, time=time,
        )
        # Cooling only lowers the pressure row; with dual energy the carried
        # internal-energy density g must follow, or the next step's switched
        # pressure recovery (e_E/E < eta cells) and the advected g start from
        # the uncooled value.
        if registered_variables.internal_energy_active:
            primitive_state = primitive_state.at[
                registered_variables.internal_energy_index
            ].set(
                primitive_state[registered_variables.pressure_index]
                / (params.gamma - 1.0)
            )

    # Cluster magnetic loops (CGOLS model C + MHD). Leaves the pressure, and so
    # the dual-energy row, unchanged.
    if config.magnetic_injection_config.magnetic_injection:
        primitive_state = inject_cluster_magnetic_fields(
            primitive_state, dt, config, params, registered_variables,
            helper_data, time,
        )

    return primitive_state


@partial(jax.jit, static_argnames=["config", "registered_variables"])
def _apply_density_floor(
    primitive_state: STATE_TYPE,
    minimum_density: Union[float, Float[Array, ""]],
    gamma: Union[float, Float[Array, ""]],
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
    maximum_alfven_speed: Union[float, Float[Array, ""]] = float("inf"),
) -> STATE_TYPE:
    """
    AthenaPK's density floor (``ConsToPrim`` in ``eos/adiabatic_glmmhd.hpp``):
    rho <- max(rho, minimum_density) with the momentum and the total energy
    unchanged. The velocity of a floored cell therefore drops to
    v rho_old / rho_new, and for an ideal gas the kinetic energy this removes
    goes into the pressure (and the dual-energy internal energy). Cells above
    the floor are left exactly as they are.

    With a finite ``maximum_alfven_speed`` (MHD) the floor also includes
    AthenaPK's Alfven-speed ceiling (``vAceil`` in
    ``pgen/cluster/cluster_clips.cpp``): rho >= |B|^2 / maximum_alfven_speed^2,
    which bounds the Alfven speed of near-vacuum, strongly magnetised cells, and
    so the time step, however strong their field grows. AthenaPK raises the
    density to sqrt(B^2 / vAceil^2) there, which is not a density; here it is
    B^2 / vAceil^2. With the default ``inf`` the ceiling adds nothing, and the
    result is that of the plain floor bit for bit.

    Args:
        primitive_state: The primitive state.
        minimum_density: The density floor.
        gamma: The adiabatic index.
        config: The simulation configuration.
        registered_variables: The registered variables.
        maximum_alfven_speed: The Alfven-speed ceiling (``inf``: off).

    Returns:
        The floored primitive state.
    """
    density_index = registered_variables.density_index
    velocity_index = registered_variables.velocity_index
    if isinstance(velocity_index, int):
        velocity_indices = (velocity_index,)
    else:
        velocity_indices = tuple(
            index for index in (velocity_index.x, velocity_index.y, velocity_index.z) if index >= 0
        )

    density = primitive_state[density_index]
    density_floor = minimum_density
    if config.mhd:
        magnetic_index = registered_variables.magnetic_index
        magnetic_squared = sum(
            primitive_state[index] ** 2
            for index in (magnetic_index.x, magnetic_index.y, magnetic_index.z)
        )
        density_floor = jnp.maximum(density_floor, magnetic_squared / maximum_alfven_speed ** 2)
    floored_density = jnp.maximum(density, density_floor)
    # Exactly 1 in every cell above the floor, so those cells keep their
    # velocity bit for bit.
    momentum_ratio = density / floored_density

    if config.equation_of_state == IDEAL_GAS:
        velocity_squared = sum(primitive_state[index] ** 2 for index in velocity_indices)
        released_kinetic_energy = 0.5 * density * velocity_squared * (1.0 - momentum_ratio)
        primitive_state = primitive_state.at[registered_variables.pressure_index].add(
            (gamma - 1.0) * released_kinetic_energy
        )
        if registered_variables.internal_energy_index >= 0:
            primitive_state = primitive_state.at[registered_variables.internal_energy_index].add(
                released_kinetic_energy
            )

    primitive_state = primitive_state.at[density_index].set(floored_density)
    for index in velocity_indices:
        primitive_state = primitive_state.at[index].multiply(momentum_ratio)

    # Chemical species in the finite-difference solver: that solver moves them
    # as abundances per unit mass, so the mass the floor adds has to come with
    # the composition of its cell, or the species of a floored cell would stop
    # adding up to its density for good. (Cells above the floor: a factor of
    # exactly 1.) The finite-volume solver carries the species as densities of
    # their own, and its floor leaves them as they are.
    if (
        registered_variables.chemistry_species_active
        and config.solver_mode == FINITE_DIFFERENCE
    ):
        species_start = registered_variables.chemistry_species_index
        species_stop = species_start + registered_variables.num_chemical_species
        primitive_state = primitive_state.at[species_start:species_stop].multiply(
            (floored_density / density)[None, ...]
        )
    return primitive_state


def _iteration_level_updates(
    primitive_state: STATE_TYPE,
    key,
    forcing,
    dt: Float[Array, ""],
    config: SimulationConfig,
    params: SimulationParams,
    helper_data: HelperData,
    registered_variables: RegisteredVariables,
    current_time: Union[float, Float[Array, ""]],
    chemistry_dt=None,
) -> STATE_TYPE:
    """
    Apply the updates that run once before each hydro iteration.

    The counterpart of this are the ``_time_integrator_sources``, which are
    handled as right-hand-side source terms inside the hydro integrator.

    Args:
        primitive_state: The primitive state array.
        key: The PRNG key.
        forcing: The persistent Ornstein-Uhlenbeck forcing field (or ``None``
            when OU forcing is inactive). Carried across steps in ``LoopState``.
        dt: The time step.
        config: The simulation configuration.
        params: The simulation parameters.
        helper_data: The helper data.
        registered_variables: The registered variables.
        current_time: The current simulation time.

    Returns:
        ``(key, forcing, primitive_state)`` with the iteration-level updates
        applied.
    """

    # Stellar wind.
    # In the finite-difference case this is instead handled as a source term
    # inside the hydro integrator.
    if config.wind_config.stellar_wind and config.solver_mode == FINITE_VOLUME:
        primitive_state = _wind_injection(
            primitive_state,
            dt,
            config,
            params,
            helper_data,
            registered_variables,
        )

    # Cosmic-ray injection at the selected shock (strongest or outermost, see
    # ``CosmicRayConfig.shock_selection``).
    if config.cosmic_ray_config.diffusive_shock_acceleration:
        shock_present = shock_criteria(
            primitive_state,
            config,
            registered_variables,
            helper_data,
        )

        # Injecting cosmic rays only after a certain amount of time is an
        # ad-hoc fix for the problems that arise when a shock has not yet
        # properly formed.
        diffusive_shock_acceleration_started = (
            current_time
            >= params.cosmic_ray_params.diffusive_shock_acceleration_start_time
        )
        primitive_state = jax.lax.cond(
            jnp.logical_and(
                diffusive_shock_acceleration_started,
                jnp.any(shock_present),
            ),
            lambda primitive_state: inject_crs_at_strongest_shock(
                primitive_state,
                params.gamma,
                helper_data,
                params.cosmic_ray_params,
                config,
                registered_variables,
                dt,
            ),
            lambda primitive_state: primitive_state,
            primitive_state,
        )

    # Cooling.
    # In the finite-difference case this is instead handled as a source term
    # inside the hydro integrator; with COOLING_OPERATOR_SPLIT it runs once per
    # step after the hydro update instead (see _post_step_updates below).
    if (
        config.cooling_config.cooling
        and config.solver_mode == FINITE_VOLUME
        and config.cooling_config.cooling_placement == COOLING_IN_RK_STAGES
    ):
        primitive_state = _apply_cooling(
            primitive_state, dt, config, params, registered_variables,
            helper_data=helper_data, time=current_time - 0.5 * dt,
        )

    # Astrochemistry. The species advect with the flow (handled by the solver:
    # with a flux of their own in the finite-volume solver, as abundances per
    # unit mass in the finite-difference solver, see
    # ``_chemistry/_species_transport.py``); here they are reacted per cell.
    if config.chemistry_config.chemistry:
        # Multi-GPU (cgols-chemistry): the fork runs the reaction inside its own
        # finite-volume shard_map (``fv_sharding_context``), which this branch
        # does not activate. The multi-GPU path here is the mesh context of
        # ``_pallas_helpers`` (set by ``time_integration`` when it is given a
        # sharding), so on a multi-device mesh the reaction runs in a shard_map
        # over that mesh: each device reacts the cells of its own block. Without
        # it the vmapped stiff solve would go through the SPMD partitioner (an
        # all-gather of the grid to one device), and the Warp kernel, an opaque
        # call, could not be partitioned at all.
        active_mesh = _current_pallas_mesh()
        multi_device = active_mesh is not None and active_mesh.devices.size > 1
        # The per-cell reaction is embarrassingly parallel (no stencil). Under
        # multi-GPU sharding run it inside a shard_map so each device reacts only
        # its local slab: this avoids gathering the whole grid to one device (an
        # all-gather that also confuses diffrax's closure conversion) and gives a
        # near-linear speed-up on the dominant cost. On one device it is a plain
        # call.
        # With chemistry sub-cycling (``chemistry_step_target`` > 0) the caller
        # passes ``chemistry_dt``: the hydro time accumulated since the last
        # reaction, or 0 on the steps where the chemistry is skipped entirely.
        fv_sharding = get_active_fv_sharding()

        # The radiation field of every cell (``radiation_field_per_cell``): the
        # FUV field J / J_0 of the sources at the middle of the step, from the
        # gas as it is now. It is the function that scales the photoelectric
        # heating of a cooling curve, evaluated here on the whole grid (its
        # dust columns run along z and its geometry needs the cell centres),
        # and handed to the reaction as one number per cell.
        radiation = None
        if config.chemistry_config.radiation_field_per_cell:
            if fv_sharding is not None:
                raise NotImplementedError(
                    "radiation_field_per_cell is not implemented for the finite-volume shard_map"
                )
            if primitive_state.ndim != 4 or helper_data.cell_centers_x.shape[0] != primitive_state.shape[1]:
                raise ValueError(
                    "radiation_field_per_cell needs a 3D state and the cell centres of its grid "
                    f"(state {primitive_state.shape}, {helper_data.cell_centers_x.shape[0]} cell centres along x)"
                )
            radiation = fuv_radiation_field(
                primitive_state[registered_variables.density_index],
                primitive_state[registered_variables.pressure_index],
                params.chemistry_params.fuv_source_params,
                config.chemistry_config.radiation_attenuation,
                config.chemistry_config.radiation_disk_source,
                helper_data,
                current_time - 0.5 * dt,
            )

        def _reported(result):
            # ChemistryConfig.count_unfinished_cells: update_chemistry returns (state, unfinished); a call that
            # left cells unfinished prints a line (per device in a sharded run), the state goes on
            if not config.chemistry_config.count_unfinished_cells:
                return result
            reacted, unfinished = result
            jax.lax.cond(
                unfinished > 0,
                lambda count: jax.debug.print(
                    "[chemistry] {count} cells did not reach the end of their reaction step", count=count
                ),
                lambda count: None,
                unfinished,
            )
            return reacted

        def _react(state, dt_react, accumulated=None):
            if multi_device:
                # Only what ``update_chemistry`` reads is passed (replicated):
                # the other fields of ``params`` can be sharded arrays (an
                # external potential), which a replicated spec would gather.
                accumulated_args = () if accumulated is None else (accumulated,)
                if radiation is not None:
                    # the field of the cells travels as one more row of the
                    # state, so that it is split over the devices like the state
                    state = jnp.concatenate([state, radiation[None].astype(state.dtype)], axis=0)

                def react_block(
                    local_state, dt_local, gamma_local, chemistry_params_local, *accumulated_local
                ):
                    params_local = SimulationParams(
                        gamma=gamma_local, chemistry_params=chemistry_params_local
                    )
                    local_radiation = None
                    if radiation is not None:
                        local_state, local_radiation = local_state[:-1], local_state[-1]
                        if accumulated_local:
                            raise NotImplementedError(
                                "radiation_field_per_cell is not implemented with the density gate"
                            )
                    # no mesh inside the block: it is one device's local array
                    with pallas_mesh_context(None):
                        return _reported(update_chemistry(
                            local_state,
                            registered_variables,
                            config.chemistry_config,
                            params_local,
                            dt_local,
                            *accumulated_local,
                            radiation_scale=local_radiation,
                        ))

                state_spec = _resolve_state_pspec(state, active_mesh)
                replicated = PartitionSpec()
                return shard_map(
                    react_block,
                    mesh=active_mesh,
                    in_specs=(state_spec,) + (replicated,) * (3 + len(accumulated_args)),
                    out_specs=state_spec,
                    check_rep=False,
                )(
                    state,
                    dt_react,
                    jnp.asarray(params.gamma),
                    params.chemistry_params,
                    *accumulated_args,
                )
            if fv_sharding is not None:
                # dt and params are passed as replicated shard_map arguments (not
                # closed over: explicit-mesh mode forbids capturing sharded inputs).
                if accumulated is None:
                    return run_in_shard_map(
                        lambda local_state, dt_local, params_local: _reported(update_chemistry(
                            local_state,
                            registered_variables,
                            config.chemistry_config,
                            params_local,
                            dt_local,
                        )),
                        state,
                        fv_sharding,
                        replicated_args=(dt_react, params),
                    )
                return run_in_shard_map(
                    lambda local_state, dt_local, params_local, acc_local: _reported(update_chemistry(
                        local_state,
                        registered_variables,
                        config.chemistry_config,
                        params_local,
                        dt_local,
                        acc_local,
                    )),
                    state,
                    fv_sharding,
                    replicated_args=(dt_react, params, accumulated),
                )
            return _reported(update_chemistry(
                state,
                registered_variables,
                config.chemistry_config,
                params,
                dt_react,
                accumulated,
                radiation,
            ))

        if chemistry_dt is None:
            primitive_state = _react(primitive_state, dt)
        elif config.chemistry_config.chemistry_subcycle_density_threshold_cgs > 0.0:
            # Density-gated sub-cycling: every step, dense cells take the hydro
            # step and the rest take the accumulated clock (0 = skip).
            primitive_state = _react(primitive_state, dt, accumulated=chemistry_dt)
        else:
            primitive_state = jax.lax.cond(
                chemistry_dt > 0.0,
                lambda state: _react(state, chemistry_dt),
                lambda state: state,
                primitive_state,
            )

        # With thermochemistry the reaction writes the pressure row. Under dual
        # energy (finite-difference solver) the carried internal-energy density
        # g must follow, as after the cooling step: the pressure of the cells
        # where the switch is active (kinetic energy dominates, e.g. a fast
        # wind) is recovered from g, and a stale g would give them back the
        # pressure they had before the reaction.
        if (
            config.chemistry_config.thermochemistry
            and registered_variables.internal_energy_active
        ):
            primitive_state = primitive_state.at[
                registered_variables.internal_energy_index
            ].set(
                primitive_state[registered_variables.pressure_index]
                / (params.gamma - 1.0)
            )

    # Neural-network body force.
    if config.neural_net_force_config.neural_net_force:
        primitive_state = _neural_net_force(
            primitive_state,
            config,
            registered_variables,
            params,
            helper_data,
            dt,
            current_time,
        )

    # CNN-based MHD corrector.
    if config.cnn_mhd_corrector_config.cnn_mhd_corrector:
        primitive_state = _cnn_mhd_corrector(
            primitive_state,
            config,
            registered_variables,
            params,
            dt,
        )

    # Viscosity.
    # In the finite-difference case this is instead handled as a source term
    # inside the hydro integrator.
    if config.diffusion and config.solver_mode == FINITE_VOLUME:
        primitive_state = fv_viscosity_update(
            primitive_state,
            params,
            config,
            registered_variables,
            dt,
        )

    # Turbulent forcing. The PRNG key and (for OU forcing) the persistent
    # forcing field are threaded through the loop in ``LoopState`` (see
    # astronomix/time_stepping/time_integration.py).
    if config.turbulent_forcing_config.turbulent_forcing:
        if config.turbulent_forcing_config.ou_forcing:
            # OU forcing carries a persistent solenoidal field ``forcing``;
            # bundle it with the key into the (key, field) state the OU update
            # expects and unpack the advanced state back out.
            (key, forcing), primitive_state = _apply_ou_forcing(
                (key, forcing),
                primitive_state,
                dt,
                params.turbulent_forcing_params,
                config,
                registered_variables,
            )
        else:
            key, primitive_state = _apply_forcing(
                key,
                primitive_state,
                dt,
                params.turbulent_forcing_params,
                config,
                registered_variables,
            )

    # Frame tracking. Preliminary and currently very specialized; only 3D is
    # supported at the moment.
    if config.frame_tracking:
        primitive_state = _frame_tracking(
            primitive_state,
            config,
            params,
            registered_variables,
            helper_data,
        )

    # Per-step state floor (HARD_FLOOR): AthenaPK's density floor, momentum and
    # total energy kept (see _apply_density_floor), then the pressure floor.
    # The finite-difference scheme stays positive through the
    # positivity-preserving WENO; there the density floor bounds the Alfven
    # speed of near-vacuum, strongly magnetised cells, which would otherwise
    # set a vanishing time step. It also serves the finite-volume solver and,
    # with ``per_step_specific_floor``, acts as the temperature floor of
    # radiatively cooled runs. The time loop applies the density floor once
    # more right after the state update, so the time step and the snapshots
    # see the floored state; here it then only acts on density that a module
    # above has changed.
    if config.positivity_config.per_step_mode == POSITIVITY_HARD_FLOOR:
        primitive_state = _apply_density_floor(
            primitive_state,
            params.minimum_density,
            params.gamma,
            config,
            registered_variables,
            params.maximum_alfven_speed,
        )
        if config.equation_of_state == IDEAL_GAS:
            pressure_floor = params.minimum_pressure
            if config.positivity_config.per_step_specific_floor:
                # With the density-scaled temperature floor
                # p >= rho * minimum_specific_pressure, radiatively cooled
                # dense layers keep isothermal pressure support instead of
                # falling onto the comparatively negligible constant floor.
                pressure_floor = jnp.maximum(
                    pressure_floor,
                    primitive_state[registered_variables.density_index]
                    * params.minimum_specific_pressure,
                )
            primitive_state = primitive_state.at[registered_variables.pressure_index].set(
                jnp.maximum(
                    primitive_state[registered_variables.pressure_index],
                    pressure_floor,
                )
            )

    return key, forcing, primitive_state
