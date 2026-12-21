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

``_place_params_on_mesh`` puts the parameters on the device mesh of a sharded
run (decision D8, F7): every leaf replicated, except a populated external
potential, which is split like the state.

Prepared: the padded external potential (F5) and the FUV line-of-sight cache
(F6, ``CoolingConfig.cache_fuv_geometry``).
"""

# typing
from typing import Tuple, Union
from types import NoneType

# jax
import jax
import jax.numpy as jnp
from jax.sharding import PartitionSpec

# astronomix constants
from astronomix._modules._cooling.cooling_options import FUV_ATTENUATION_LINE_OF_SIGHT

# astronomix containers
from astronomix.data_classes.simulation_helper_data import HelperData
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix functions
from astronomix._modules._cooling._cooling import fuv_line_of_sight_factor
from astronomix._modules._gravity._utils import _pad_external_potential
from astronomix._pallas_helpers import _current_pallas_mesh, _current_pallas_spec


def _is_populated_potential(potential, config: SimulationConfig) -> bool:
    """
    Whether ``potential`` is an external potential on the grid: one value per
    cell, ``ndim == dimensionality`` and more than one value.

    The gate is narrow on purpose. The default ``jnp.array([])`` (ndim 1, size
    0) is not a potential, and other parameter leaves must never be treated as
    one: in a 1D run a 1-D schedule array, e.g. a (6,) array of the CGOLS wind
    parameters, would pass a gate on ``ndim`` alone.
    """
    return (
        potential is not None
        and hasattr(potential, "ndim")
        and potential.ndim == config.dimensionality
        and potential.size > 1
    )


def _carries_sharding(leaf, sharding: jax.NamedSharding) -> bool:
    """Whether ``leaf`` is a concrete array already placed on ``sharding``."""
    if isinstance(leaf, jax.core.Tracer) or not isinstance(leaf, jax.Array):
        return False
    return leaf.sharding.is_equivalent_to(sharding, leaf.ndim)


def _place_params_on_mesh(
    params: SimulationParams,
    sharding: Union[jax.NamedSharding, NoneType],
    config: SimulationConfig,
) -> SimulationParams:
    """
    Give every leaf of ``params`` a concrete sharding on the mesh of the state.

    pjit dispatch on a multi-device mesh needs every input leaf on a sharding
    of that mesh. ``SimulationParams`` holds Python scalars (gamma, t_end,
    C_cfl, ...) and size-(0,) placeholder arrays, for which pjit cannot infer
    one (``'UnspecifiedValue' object has no attribute
    '_addressable_device_assignment'`` at dispatch). So every leaf goes through
    ``jnp.asarray`` and is replicated. ``jnp.asarray`` is needed: a replicated
    ``device_put`` across processes checks that every process passed the same
    value, gathering it at the canonical float32 and comparing it with the raw
    float64 Python scalar (e.g. gamma = 5/3), which fails on the dtype alone
    (only with more than one process).

    The exception is a populated external potential
    (``params.gravitational_potential``, see :func:`_is_populated_potential`):
    a field the size of one state variable, 68.7 GB per device if replicated at
    2048 x 2048 x 4096 cells. It gets the spatial sharding of the state
    instead; its consumers are elementwise or stencils on the padded grid,
    like the state. A potential that already carries that sharding is passed
    on as it is (no move, no copy).

    Args:
        params: The simulation parameters.
        sharding: The sharding of the primitive state (variables, then the
            spatial axes), or ``None`` (then ``params`` is returned unchanged).
        config: The simulation configuration.

    Returns:
        The parameters, every leaf on the mesh of ``sharding``.
    """
    if sharding is None:
        return params

    replicated = jax.NamedSharding(sharding.mesh, PartitionSpec())
    spatial = jax.NamedSharding(
        sharding.mesh, PartitionSpec(*sharding.spec[1 : 1 + config.dimensionality])
    )

    potential = params.gravitational_potential
    shard_potential = _is_populated_potential(potential, config)
    if shard_potential:
        # taken out of the tree, so it is not replicated below
        params = params._replace(gravitational_potential=None)

    params = jax.tree.map(
        lambda leaf: jax.device_put(jnp.asarray(leaf), replicated),
        params,
    )

    if shard_potential:
        if not _carries_sharding(potential, spatial):
            potential = jax.device_put(potential, spatial)
        params = params._replace(gravitational_potential=potential)

    return params


def fuv_line_of_sight_cache_active(config: SimulationConfig) -> bool:
    """Whether the line-of-sight factor of the FUV point source is evaluated once, before the loop."""
    cooling_config = config.cooling_config
    return (
        cooling_config.cooling
        and cooling_config.fuv_point_source_heating
        and cooling_config.cache_fuv_geometry
        and cooling_config.fuv_attenuation == FUV_ATTENUATION_LINE_OF_SIGHT
    )


def _spatial_sharding_of_the_state(config: SimulationConfig) -> Union[jax.NamedSharding, NoneType]:
    """
    The sharding of one spatial field of the state on the device mesh of the run, or ``None`` on one device.

    ``time_integration`` enters the mesh context of the Pallas helpers (``pallas_mesh_context``) with the sharding
    of the state for every sharded run, on either backend, while the integration is traced; its spatial entries
    split a field like the state.
    """
    mesh, spec = _current_pallas_mesh(), _current_pallas_spec()
    if mesh is None or spec is None:
        return None
    spatial_spec = tuple(spec[1 : 1 + config.dimensionality])
    spatial_spec = spatial_spec + (None,) * (config.dimensionality - len(spatial_spec))
    return jax.NamedSharding(mesh, PartitionSpec(*spatial_spec))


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

    The external potential is given on the bare grid, and the gravity source
    pads it onto the ghost-cell grid of the state on every call, i.e. in every
    stage (``_pad_external_potential``). Here it is padded once, with the same
    function; in the step ``_pad_external_potential`` then finds the shape of
    the padded field and passes the potential through unchanged, so the step
    computes with the same values as before. The padded potential stays split
    like the state (sharding propagation from the sharded potential).

    The line-of-sight attenuation of the FUV point source depends only on the
    geometry (``fuv_line_of_sight_factor`` of the padded cell centres); with
    ``CoolingConfig.cache_fuv_geometry`` it is evaluated here once and stored
    in ``cooling_params.fuv_source_params.los_factor_cache``, which the
    cooling then reads instead (one extra scalar field). It is built from the
    replicated 1D cell-centre axes, so on a device mesh it is pinned to the
    sharding of the state (one field per device otherwise).

    Args:
        params: The simulation parameters (after the snapshot ``dt_max`` clamp).
        config: The simulation configuration.
        helper_data: The (padded) helper data.
        registered_variables: The registered variables.
        state_shape: The shape of the (padded) primitive state the step
            evolves, ``(num_vars, *cells)``.

    Returns:
        The parameters the step uses; ``params`` itself when nothing is
        prepared.
    """
    step_params = params

    # The external potential padded to the grid of the state (F5). Without
    # ghost cells (periodic roll) the shapes match already.
    potential = params.gravitational_potential
    field_shape = tuple(state_shape[1:])
    if config.gravity_config.external_potential and tuple(potential.shape) != field_shape:
        # only the shape of the reference field is read; under jit the zeros
        # are never materialised
        reference_field = jnp.zeros(field_shape, potential.dtype)
        step_params = step_params._replace(
            gravitational_potential=_pad_external_potential(
                potential,
                reference_field,
                config,
                registered_variables,
                params,
            )
        )

    # The FUV line-of-sight factor of the cooling, once (F6).
    if fuv_line_of_sight_cache_active(config):
        fuv_source_params = step_params.cooling_params.fuv_source_params
        los_factor = fuv_line_of_sight_factor(
            fuv_source_params,
            helper_data.cell_centers_x,
            helper_data.cell_centers_y,
            helper_data.cell_centers_z,
        )
        spatial_sharding = _spatial_sharding_of_the_state(config)
        if spatial_sharding is not None:
            los_factor = jax.lax.with_sharding_constraint(los_factor, spatial_sharding)
        step_params = step_params._replace(
            cooling_params=step_params.cooling_params._replace(
                fuv_source_params=fuv_source_params._replace(los_factor_cache=los_factor)
            )
        )

    return step_params
