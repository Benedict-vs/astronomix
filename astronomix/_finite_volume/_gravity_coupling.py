"""
The gravity coupling of the VL2 scheme, as Athena++ couples it: every stage
adds the source of ``_add_athena_gravity_source``, built from the potential of
the stage's initial state (``_vl2_gravitational_potential``) and the stage's
Riemann mass fluxes, optionally with the time-centred energy source of Mullen,
Hanawa & Gammie (2021). A barotropic gas has no energy equation: the coupling
then acts on the momenta alone.

``RK2_SSP`` and ``MUSCL_HANCOCK`` take gravity from the explicit sources of the
modules (``_modules/_explicit_sources.py``), as the finite-difference schemes
do.

fork: a static external potential without self-gravity can instead couple to
the VL2 stages through the cell-centred ``SIMPLE_SOURCE`` (``rho a`` and
``rho v . a`` at the stage's initial state, added after each stage by
``_integrators._add_vl2_stage_sources``), when the configuration asks for it.
That source needs no face mass fluxes, so the fused Pallas stages stay usable.
This module holds its gate and the acceleration ``-grad(phi)``
(``PORT_SPEC`` D6).
"""

# astronomix constants
from astronomix.option_classes.simulation_config import (
    FIELD_TYPE,
    SIMPLE_SOURCE,  # fork: the cell-centred coupling of an external potential (D6)
    STATE_TYPE,
)

# astronomix containers
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix functions
from astronomix._fluid_equations._equation_of_state import is_barotropic
from astronomix._modules._gravity._gravity import (
    _component_index,
    _compute_total_potential,
)
from astronomix._stencil_operations._stencil_operations import (
    _shift,
    _stencil_add,  # fork: the centred difference of the external potential (D6)
)

# -------------------------------------------------------------
# =========== ↓ fork: choice of the VL2 coupling ↓ ============
# -------------------------------------------------------------


# fork: PORT_SPEC D6.
def uses_vl2_simple_gravity_source(config: SimulationConfig) -> bool:
    """
    Whether a static external potential (without self-gravity) couples to the
    VL2 stages through the cell-centred ``SIMPLE_SOURCE``, added after each
    stage's flux update, instead of Athena++'s coupling inside the stage.
    ``finalize_config`` keeps ``SIMPLE_SOURCE`` for VL2 in this case only.

    Args:
        config: The simulation configuration.

    Returns:
        True for the cell-centred coupling.
    """
    gravity_config = config.gravity_config
    return (
        gravity_config.gravity
        and gravity_config.external_potential
        and not gravity_config.self_gravity
        and gravity_config.self_gravity_version == SIMPLE_SOURCE
    )


# fork: PORT_SPEC D6.
def uses_vl2_athena_gravity(config: SimulationConfig) -> bool:
    """
    Whether gravity couples to the VL2 stages as in Athena++
    (``_add_athena_gravity_source`` inside the native stage, from the stage's
    mass fluxes): every VL2 gravity configuration but the cell-centred one of
    ``uses_vl2_simple_gravity_source``.

    Args:
        config: The simulation configuration.

    Returns:
        True for Athena++'s coupling.
    """
    return config.gravity_config.gravity and not uses_vl2_simple_gravity_source(config)


# -------------------------------------------------------------
# =========== ↑ fork: choice of the VL2 coupling ↑ ============
# -------------------------------------------------------------

# -------------------------------------------------------------
# ============== ↓ Coupling inside the VL2 stage ↓ ============
# -------------------------------------------------------------


def _vl2_gravitational_potential(
    density,
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
):
    """
    The total gravitational potential (self-gravity and external) of a density
    field of the VL2 scheme.

    Args:
        density: The density field.
        config: The simulation configuration.
        params: The simulation parameters.
        registered_variables: The registered variables.

    Returns:
        The potential, shaped like the density.
    """
    return _compute_total_potential(
        density,
        config.grid_spacing,
        config,
        params,
        registered_variables,
        params.gravitational_constant,
    )


def _add_athena_gravity_source(
    conserved_state: STATE_TYPE,
    stage_density: FIELD_TYPE,
    mass_fluxes_per_axis,
    stage_potential: FIELD_TYPE,
    work_potential: FIELD_TYPE,
    stage_time_step,
    config: SimulationConfig,
    registered_variables: RegisteredVariables,
) -> STATE_TYPE:
    """
    Add Athena++'s self-gravity source of one VL2 stage to the conserved state
    (Athena++: ``HydroSourceTerms::SelfGravity``, ``self_gravity.cpp``).

    With the face accelerations ``g_{i-1/2} = -(phi_i - phi_{i-1}) / dx``, cell
    ``i`` receives along every axis

        (rho v)_i += (beta dt / 2) rho_i (g_{i-1/2} + g_{i+1/2})
        E_i       += (beta dt / 2) (F_{i-1/2} g_{i-1/2} + F_{i+1/2} g_{i+1/2})

    where ``rho`` and the momentum potential are those of the stage's initial
    state and ``F`` are the stage's Riemann mass fluxes, the same fluxes that
    update the density. The momentum source is the cell-centred
    ``rho grad(phi)`` of Mullen, Hanawa & Gammie (2021); with the potential of
    the discrete Laplacian (``GravityConfig.poisson_discrete_laplacian``) it is
    the divergence of a discrete gravitational stress tensor. The energy
    source is ``-div(F phi_face) + phi_i div(F)`` with the face potential
    ``(phi_i + phi_{i+1}) / 2``, so summed over the domain it equals
    ``sum phi_i * (density change)``: total energy is conserved for the
    time-continuous update. The expressions follow Athena++'s arithmetic, axis
    by axis, so the two codes agree to round-off. A barotropic gas receives
    the momentum source only.

    Args:
        conserved_state: The conserved state after the stage's flux update.
        stage_density: The density of the stage's initial (primitive) state.
        mass_fluxes_per_axis: The stage's density fluxes per axis, at the faces
            ``i - 1/2``.
        stage_potential: The potential of the stage's initial state (momentum
            source).
        work_potential: The potential the mass fluxes are charged with (energy
            source): ``stage_potential`` in Athena++, the time-centred average
            with ``GravityConfig.time_centred_energy_source``.
        stage_time_step: The stage's time-step weight ``beta * dt``.
        config: The simulation configuration.
        registered_variables: The registered variables.

    Returns:
        The conserved state with the gravity source added.
    """
    half_step_over_spacing = 0.5 * stage_time_step / config.grid_spacing
    energy_index = registered_variables.energy_index
    has_energy_equation = not is_barotropic(config)

    for spatial_axis, mass_flux in enumerate(mass_fluxes_per_axis):
        momentum_index = _component_index(registered_variables.momentum_index, spatial_axis)

        # The face accelerations times dx at i - 1/2 and i + 1/2 (Athena++'s
        # dpl and dpr).
        stage_acceleration_left = -(
            stage_potential - _shift(stage_potential, 1, axis=spatial_axis)
        )
        stage_acceleration_right = -(
            _shift(stage_potential, -1, axis=spatial_axis) - stage_potential
        )
        momentum_change = (
            half_step_over_spacing
            * stage_density
            * (stage_acceleration_left + stage_acceleration_right)
        )
        conserved_state = conserved_state.at[momentum_index].add(momentum_change)

        if has_energy_equation:
            work_acceleration_left = -(
                work_potential - _shift(work_potential, 1, axis=spatial_axis)
            )
            work_acceleration_right = -(
                _shift(work_potential, -1, axis=spatial_axis) - work_potential
            )
            energy_change = half_step_over_spacing * (
                mass_flux * work_acceleration_left
                + _shift(mass_flux, -1, axis=spatial_axis) * work_acceleration_right
            )
            conserved_state = conserved_state.at[energy_index].add(energy_change)

    return conserved_state


# -------------------------------------------------------------
# ============== ↑ Coupling inside the VL2 stage ↑ ============
# -------------------------------------------------------------

# -------------------------------------------------------------
# ====== ↓ fork: cell-centred source after the VL2 stage ↓ ====
# -------------------------------------------------------------


# fork: PORT_SPEC D6 (the fork's ``_van_leer_integrator._external_gravitational_acceleration``).
def _external_gravitational_acceleration(
    reference_density: FIELD_TYPE,
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
):
    """
    The cell-centred acceleration ``-grad(phi)`` of the static external
    potential, one field per spatial axis, from the second-order centred
    difference ``-(phi_{i+1} - phi_{i-1}) / (2 dx)`` (the order of the VL2
    scheme).

    The potential has the layout of the state: with ghost cells it carries
    them (padded once before the time loop by ``prepare_step_params``, or here
    by ``_pad_external_potential`` if it arrives on the bare grid), so the
    cells next to the domain edge read the potential's ghost layer and the
    difference never wraps around into the domain. The stages share the
    acceleration: the integrator computes it once per step.

    Args:
        reference_density: A density field with the layout of the state.
        config: The simulation configuration.
        params: The simulation parameters (the external potential).
        registered_variables: The registered variables.

    Returns:
        The list of the acceleration components, shaped like the density.
    """
    potential = _vl2_gravitational_potential(
        reference_density,
        config,
        params,
        registered_variables,
    )
    return [
        -_stencil_add(
            potential,
            indices=(1, -1),
            factors=(1.0, -1.0),
            axis=axis,
        ) / (2.0 * config.grid_spacing)
        for axis in range(config.dimensionality)
    ]


# -------------------------------------------------------------
# ====== ↑ fork: cell-centred source after the VL2 stage ↑ ====
# -------------------------------------------------------------
