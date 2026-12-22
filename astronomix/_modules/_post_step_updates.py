"""
Hook 3 of the physics modules: the operator-split updates after the evolve (fork).

``post_step_updates`` runs once per time step on the primitive state the
evolve has just produced, inside the step retry, at the middle of the step:
the operator-split cooling (``CoolingConfig.cooling_placement ==
COOLING_OPERATOR_SPLIT``, what CGOLS / Cholla do), then the resync of the
dual-energy ``g = p / (gamma - 1)``. Its counterparts are
``_per_step_updates.py`` (before the evolve) and ``_explicit_sources.py``
(inside the stages). See ``port/PORT_SPEC.md``, decision D3.

The time loop calls it only where ``has_post_step_updates(config)`` is True,
so a configuration without such an update traces nothing extra.

Each update is one block of ``post_step_updates`` behind its own static gate
(a ``*_active(config)`` function, also part of ``has_post_step_updates``); a
new update adds its gate and its block after the ones it must follow.
"""

# typing
from typing import Union
from jaxtyping import Array, Float

# astronomix constants
from astronomix.option_classes.simulation_config import STATE_TYPE
from astronomix._modules._cooling.cooling_options import (
    COOLING_OPERATOR_SPLIT,
    SIMPLE_MIXING_LAYER_COOLING,
)

# astronomix containers
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix functions
from astronomix._modules._cooling._cooling import gas_column_ghost_cells, update_pressure_by_cooling
from astronomix._modules._cooling._simple_mixing_cooling import update_pressure_by_cooling_mixing


def operator_split_cooling_active(config: SimulationConfig) -> bool:
    """Whether the cooling runs once per step after the evolve (``COOLING_OPERATOR_SPLIT``) rather than in the
    stages (``COOLING_IN_RK_STAGES``, ``_explicit_sources.py``)."""
    cooling_config = config.cooling_config
    return cooling_config.cooling and cooling_config.cooling_placement == COOLING_OPERATOR_SPLIT


def has_post_step_updates(config: SimulationConfig) -> bool:
    """
    Whether any update runs after the evolve (a static gate of the time loop).

    Args:
        config: The simulation configuration.

    Returns:
        True if :func:`post_step_updates` has something to do.
    """
    return operator_split_cooling_active(config)


def _resync_internal_energy(
    primitive_state: STATE_TYPE,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
) -> STATE_TYPE:
    """
    Set the internal-energy density ``g`` of the dual-energy formalism to ``p / (gamma - 1)``.

    An update that changes only the pressure row leaves ``g`` at its old value, so the pressure recovery of the
    next step (``e_E / E < eta`` cells) and the advected ``g`` would start from the old pressure.
    """
    if not registered_variables.internal_energy_active:
        return primitive_state
    return primitive_state.at[registered_variables.internal_energy_index].set(
        primitive_state[registered_variables.pressure_index] / (params.gamma - 1.0)
    )


def post_step_updates(
    primitive_state: STATE_TYPE,
    dt: Float[Array, ""],
    config: SimulationConfig,
    params: SimulationParams,
    helper_data: HelperData,
    registered_variables: RegisteredVariables,
    mid_step_time: Union[float, Float[Array, ""]],
) -> STATE_TYPE:
    """
    Apply the operator-split updates that run after the evolve of a step.

    Args:
        primitive_state: The (padded) primitive state after the evolve.
        dt: The time step just taken (the retried one after a step retry).
        config: The simulation configuration.
        params: The simulation parameters of the step (``step_start_time`` is
            the time at the start of the step).
        helper_data: The (padded) helper data.
        registered_variables: The registered variables.
        mid_step_time: The time at the middle of the step just taken.

    Returns:
        The primitive state with the updates applied.
    """
    # Operator-split cooling (Lie splitting, as Cholla / CGOLS): one cooling update over the whole step on the state
    # the evolve has produced, the FUV sources at the middle of the step; then g follows the cooled pressure.
    if operator_split_cooling_active(config):
        if config.cooling_config.cooling_curve_config.cooling_curve_type == SIMPLE_MIXING_LAYER_COOLING:
            primitive_state = update_pressure_by_cooling_mixing(
                primitive_state,
                registered_variables,
                config.cooling_config,
                params,
                dt,
            )
        else:
            primitive_state = update_pressure_by_cooling(
                primitive_state,
                registered_variables,
                config.cooling_config,
                params,
                dt,
                grid_spacing=config.grid_spacing,
                helper_data=helper_data,
                time=mid_step_time,
                backend_config=config.backend_config,
                num_ghost_cells=gas_column_ghost_cells(config),
            )
        primitive_state = _resync_internal_energy(primitive_state, params, registered_variables)

    return primitive_state
