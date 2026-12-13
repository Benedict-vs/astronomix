"""
Time-step limits set by the physics sources (fork).

``source_time_step_limit`` returns the largest time step the active sources
allow at the start of a step: the limit of the CGOLS wind (its onset), then
the cooling-time limit (``CoolingConfig.cooling_timestep_limit``). The time
loop applies it right after the estimate of the scheme and before the limit
of the turbulence driving, as ``dt = min(dt, limit)``; it is not applied with
``fixed_timestep``. See ``port/PORT_SPEC.md``, decision D3.

The time loop calls it only where ``has_source_time_step_limit(config)`` is
True, so a configuration without such a limit traces nothing extra.

Port skeleton (task C1): no limit is active yet; the wind and the cooling
tasks fill in the gate and the body.
"""

# typing
from typing import Union
from jaxtyping import Array, Float

# jax
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import STATE_TYPE

# astronomix containers
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables


def has_source_time_step_limit(config: SimulationConfig) -> bool:
    """
    Whether any source limits the time step (a static gate of the time loop).

    Args:
        config: The simulation configuration.

    Returns:
        True if :func:`source_time_step_limit` can return a finite limit.
    """
    return False


def source_time_step_limit(
    primitive_state: STATE_TYPE,
    time: Union[float, Float[Array, ""]],
    config: SimulationConfig,
    params: SimulationParams,
    helper_data: HelperData,
    registered_variables: RegisteredVariables,
) -> Float[Array, ""]:
    """
    The largest time step the active sources allow.

    Args:
        primitive_state: The (padded) primitive state at the start of the step.
        time: The time at the start of the step.
        config: The simulation configuration.
        params: The simulation parameters of the step (``step_start_time`` is
            the time at the start of the step, the same as ``time``).
        helper_data: The (padded) helper data.
        registered_variables: The registered variables.

    Returns:
        The limit on the time step (``inf`` for now).
    """
    return jnp.inf
