"""
The simulation parameters the time step runs with (fork).

Some parameters are static over a run, but a source would rebuild a derived
form of them in every stage, and XLA does not hoist that out of the time
loop: the external potential padded onto the ghost-cell grid (on a sharded
grid the edge pad is an all-to-all of the whole local potential) and the
line-of-sight attenuation of the FUV point source (depends on the geometry
only). ``prepare_step_params`` builds them once, before the loop; the step
uses the prepared parameters, the snapshot diagnostics (on the unpadded grid)
keep the original ones. See ``port/PORT_SPEC.md``, decision D3.

Port skeleton (task C1): nothing is prepared yet; the tasks of the padded
potential and of the FUV cache fill in the body.
"""

# typing
from typing import Tuple, Union
from types import NoneType

# astronomix containers
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables


def prepare_step_params(
    params: SimulationParams,
    config: SimulationConfig,
    helper_data: Union[HelperData, NoneType],
    registered_variables: RegisteredVariables,
    state_shape: Tuple[int, ...],
) -> SimulationParams:
    """
    The parameters of the time step, with the static derived fields built once.

    Called once per integration (per ``TO_DISK`` segment), inside the jitted
    integration and before the time loop.

    Args:
        params: The simulation parameters (after the snapshot ``dt_max`` clamp).
        config: The simulation configuration.
        helper_data: The (padded) helper data.
        registered_variables: The registered variables.
        state_shape: The shape of the (padded) primitive state the step
            evolves, ``(num_vars, *cells)``.

    Returns:
        The parameters the step uses (``params`` unchanged for now).
    """
    return params
