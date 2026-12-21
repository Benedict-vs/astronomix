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

Each limit is one block of ``source_time_step_limit`` behind its own static
gate (a ``*_limit_active(config)`` function, also part of
``has_source_time_step_limit``).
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

# astronomix functions
from astronomix._modules._cgols_wind._cgols_wind import cgols_wind_time_step_limit
from astronomix._modules._cooling._cooling import cooling_time_step_limit


def _cgols_wind_limit_active(config: SimulationConfig) -> bool:
    """Whether the CGOLS wind limits the time step (its onset)."""
    return config.cgols_wind_config.cgols_wind and config.cgols_wind_config.timestep_limit


def cooling_time_step_limit_active(config: SimulationConfig) -> bool:
    """Whether the cooling time limits the step (``CoolingConfig.cooling_timestep_limit``)."""
    cooling_config = config.cooling_config
    return cooling_config.cooling and cooling_config.cooling_timestep_limit


def has_source_time_step_limit(config: SimulationConfig) -> bool:
    """
    Whether any source limits the time step (a static gate of the time loop).

    Args:
        config: The simulation configuration.

    Returns:
        True if :func:`source_time_step_limit` can return a finite limit.
    """
    return _cgols_wind_limit_active(config) or cooling_time_step_limit_active(config)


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
        The limit on the time step (``inf`` where no source limits it).
    """
    limit = jnp.inf

    # The CGOLS wind: the heating of the injection region must not by itself
    # break the CFL condition in the step it switches on.
    if _cgols_wind_limit_active(config):
        limit = jnp.minimum(
            limit,
            cgols_wind_time_step_limit(
                params.cgols_wind_params,
                primitive_state,
                time,
                params.C_cfl,
                params.gamma,
                config,
                helper_data,
                registered_variables,
            ),
        )

    # The cooling time: no cell may lose more than ``CoolingParams.max_thermal_energy_fraction`` of its thermal
    # energy in one step (Schneider & Robertson 2018). Applied here, outside the estimators, so that the native and
    # the Pallas estimators see the same limit.
    if cooling_time_step_limit_active(config):
        limit = jnp.minimum(
            limit,
            cooling_time_step_limit(primitive_state, config, params, registered_variables),
        )

    return limit
