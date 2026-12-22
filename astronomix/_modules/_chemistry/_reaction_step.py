"""
The reaction of the chemical species, once per time step (fork, PORT_SPEC D9).

``react_chemistry`` is the built-in chemistry branch of ``per_step_updates``
(``_modules/_per_step_updates.py``): it runs before the evolve of every step,
inside the step retry, on the padded primitive state, and reacts the species of
every cell over the step (or over the time of the chemistry sub-cycling, see
``ChemistryConfig.chemistry_step_target`` and ``LoopState.chemistry_clock``)
with :func:`update_chemistry`. The species advect with the flow in the
finite-difference solver (``_species_transport.py``); here they are reacted
per cell at frozen density.
"""

# typing
from types import NoneType
from typing import Union
from jaxtyping import Array, Float

# jax
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec

# astronomix constants
from astronomix.option_classes.simulation_config import GHOST_CELLS, STATE_TYPE

# astronomix containers
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix functions
from astronomix._modules._chemistry._chemistry import update_chemistry
from astronomix._modules._cooling._cooling import fuv_radiation_field
from astronomix._modules._post_step_updates import _resync_internal_energy
from astronomix._pallas_helpers import (
    _current_pallas_mesh,
    _resolve_state_pspec,
    pallas_mesh_context,
    shard_map,
)


def react_chemistry(
    primitive_state: STATE_TYPE,
    dt: Float[Array, ""],
    config: SimulationConfig,
    params: SimulationParams,
    helper_data: HelperData,
    registered_variables: RegisteredVariables,
    current_time: Union[float, Float[Array, ""]],
    chemistry_dt: Union[NoneType, Float[Array, ""]] = None,
) -> STATE_TYPE:
    """
    React the chemical species of every cell over one step.

    Args:
        primitive_state: The (padded) primitive state at the start of the step.
        dt: The time step that follows.
        config: The simulation configuration.
        params: The simulation parameters.
        helper_data: The (padded) helper data (cell centres for
            ``radiation_field_per_cell``).
        registered_variables: The registered variables.
        current_time: The time at the end of the step that follows; the
            radiation field is evaluated at the middle of the step,
            ``current_time - 0.5 dt``.
        chemistry_dt: With chemistry sub-cycling the hydro time accumulated
            since the last reaction, or 0 on the steps where the chemistry is
            skipped; ``None`` reacts over ``dt`` every step.

    Returns:
        The primitive state with the species reacted (and with thermochemistry
        the pressure and the dual-energy ``g`` updated).
    """
    # Multi-device: on a multi-device mesh (the mesh context of ``_pallas_helpers``, set by ``time_integration``
    # when it is given a sharding) the reaction runs in a shard_map over that mesh, so each device reacts the cells
    # of its own block. The per-cell reaction is embarrassingly parallel (no stencil). Without it the vmapped stiff
    # solve would go through the SPMD partitioner (an all-gather of the grid to one device, which also confuses
    # diffrax's closure conversion), and the Warp kernel, an opaque call, could not be partitioned at all.
    active_mesh = _current_pallas_mesh()
    multi_device = active_mesh is not None and active_mesh.devices.size > 1

    # The radiation field of every cell (``radiation_field_per_cell``): the FUV field J / J_0 of the sources at the
    # middle of the step, from the gas as it is now. It is the function that scales the photoelectric heating of a
    # cooling curve, evaluated here on the whole grid (its dust columns run along z and its geometry needs the cell
    # centres), and handed to the reaction as one number per cell. The columns hold the cells of the box only, so the
    # field does not depend on the number of ghost layers (the fork's main summed the ghost cells too).
    radiation = None
    if config.chemistry_config.radiation_field_per_cell:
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
            num_ghost_cells=config.num_ghost_cells if config.boundary_handling == GHOST_CELLS else 0,
        )

    def _reported(result):
        # ChemistryConfig.count_unfinished_cells: update_chemistry returns (state, unfinished); a call that left
        # cells unfinished prints a line (per device in a sharded run), the state goes on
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
            # Only what ``update_chemistry`` reads is passed (replicated): the other fields of ``params`` can be
            # sharded arrays (an external potential), which a replicated spec would gather.
            accumulated_args = () if accumulated is None else (accumulated,)
            if radiation is not None:
                # the field of the cells travels as one more row of the state, so that it is split over the
                # devices like the state
                state = jnp.concatenate([state, radiation[None].astype(state.dtype)], axis=0)

            def react_block(local_state, dt_local, gamma_local, chemistry_params_local, *accumulated_local):
                params_local = SimulationParams(gamma=gamma_local, chemistry_params=chemistry_params_local)
                local_radiation = None
                if radiation is not None:
                    local_state, local_radiation = local_state[:-1], local_state[-1]
                    if accumulated_local:
                        raise NotImplementedError(
                            "radiation_field_per_cell is not implemented with the density gate"
                        )
                # no mesh inside the block: it is one device's local array
                with pallas_mesh_context(None):
                    return _reported(
                        update_chemistry(
                            local_state,
                            registered_variables,
                            config.chemistry_config,
                            params_local,
                            dt_local,
                            *accumulated_local,
                            radiation_scale=local_radiation,
                        )
                    )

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
        return _reported(
            update_chemistry(
                state,
                registered_variables,
                config.chemistry_config,
                params,
                dt_react,
                accumulated,
                radiation,
            )
        )

    if chemistry_dt is None:
        primitive_state = _react(primitive_state, dt)
    elif config.chemistry_config.chemistry_subcycle_density_threshold_cgs > 0.0:
        # Density-gated sub-cycling: every step, dense cells take the hydro step and the rest take the accumulated
        # clock (0 = skip).
        primitive_state = _react(primitive_state, dt, accumulated=chemistry_dt)
    else:
        primitive_state = jax.lax.cond(
            chemistry_dt > 0.0,
            lambda state: _react(state, chemistry_dt),
            lambda state: state,
            primitive_state,
        )

    # With thermochemistry the reaction writes the pressure row. Under dual energy (finite-difference solver) the
    # carried internal-energy density g must follow, as after the cooling step: the pressure of the cells where the
    # switch is active (kinetic energy dominates, e.g. a fast wind) is recovered from g, and a stale g would give
    # them back the pressure they had before the reaction.
    if config.chemistry_config.thermochemistry:
        primitive_state = _resync_internal_energy(primitive_state, params, registered_variables)

    return primitive_state
