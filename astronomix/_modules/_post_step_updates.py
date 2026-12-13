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

Port skeleton (task C1): no update is active yet; the cooling task fills in
the gate and the body.
"""

# typing
from typing import Union
from jaxtyping import Array, Float

# astronomix constants
from astronomix.option_classes.simulation_config import STATE_TYPE

# astronomix containers
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables


def has_post_step_updates(config: SimulationConfig) -> bool:
    """
    Whether any update runs after the evolve (a static gate of the time loop).

    Args:
        config: The simulation configuration.

    Returns:
        True if :func:`post_step_updates` has something to do.
    """
    return False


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
        The primitive state with the updates applied (unchanged for now).
    """
    return primitive_state
