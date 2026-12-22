"""
The clock of the chemistry sub-cycling (fork, PORT_SPEC D8, D9).

With ``ChemistryConfig.chemistry_step_target`` > 0 the chemistry does not react
every hydro step: the time loop carries the hydro time since the last reaction
in ``LoopState.chemistry_clock``, and a step reacts over the accumulated time
once it reaches the target, or on the last step of the integration call (a
TO_DISK segment). Every call starts with an empty clock and flushes it on its
last step, so every segment end, and with it every checkpoint, is a reaction
time and the clock is never saved.

The schedule is a function of the step size, so that a retried step
(``PositivityConfig.step_retry``) reacts over the step it actually takes, and
the clock is advanced once per step, with the step that was accepted.
"""

# typing
from types import NoneType
from typing import Tuple, Union
from jaxtyping import Array, Float

# jax
import jax.numpy as jnp

# astronomix containers
from astronomix.option_classes.simulation_config import SimulationConfig


def initial_chemistry_clock(config: SimulationConfig):
    """
    The clock at the start of an integration call (or TO_DISK segment): zero
    accumulated chemistry time with sub-cycling, else ``None`` (no carry).

    Args:
        config: The simulation configuration.

    Returns:
        ``jnp.asarray(0.0)`` or ``None``.
    """
    if config.chemistry_config.chemistry and config.chemistry_config.chemistry_step_target > 0.0:
        return jnp.asarray(0.0)
    return None


def chemistry_schedule(
    chemistry_clock,
    time: Float[Array, ""],
    step_size: Float[Array, ""],
    end_time: Union[float, Float[Array, ""]],
    config: SimulationConfig,
) -> Tuple[Union[NoneType, Float[Array, ""]], Union[NoneType, Float[Array, ""]]]:
    """
    The chemistry of a hydro step of ``step_size`` from ``time``.

    Args:
        chemistry_clock: The hydro time since the last reaction (the carry), or
            ``None`` without sub-cycling.
        time: The time at the start of the step.
        step_size: The step (the retried one after a step retry).
        end_time: The end time of the integration call (of the TO_DISK segment).
        config: The simulation configuration.

    Returns:
        ``(chemistry_dt, new_clock)``: the time the chemistry reacts over in
        this step (the accumulated hydro time once it reaches
        ``chemistry_step_target`` or on the last step of the call, else 0) and
        the clock carried to the next step; ``(None, None)`` without
        sub-cycling.
    """
    if chemistry_clock is None:
        return None, None
    accumulated = chemistry_clock + step_size
    # The step was clipped to end_time - time, so time + step_size lands on the end time. The second form is the
    # same condition without the rounding of the sum, which in single precision can fall below the end time.
    last_step = jnp.logical_or(
        time + step_size >= end_time * (1.0 - 1e-12),
        step_size >= end_time - time,
    )
    react_now = jnp.logical_or(accumulated >= config.chemistry_config.chemistry_step_target, last_step)
    return (
        jnp.where(react_now, accumulated, 0.0),
        jnp.where(react_now, 0.0, accumulated),
    )
