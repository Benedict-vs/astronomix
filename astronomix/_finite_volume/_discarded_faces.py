"""
(fork: F12, ``port/PORT_SPEC.md`` task FV3) The derivative of a stage's flux update with the piecewise-parabolic
reconstruction where the update discards high-order fluxes.

The parabolic face states can overshoot to a negative pressure or density, whose flux is not a number. The stage
discards such fluxes with a ``where``: the first-order flux correction replaces the fluxes of the faces around a
flagged cell, and the faces between two ghost cells enter the update of ghost cells only, which the boundary handler
fills after the stage. For the ideal gas the correction flags every interior cell with a flux that is not a number,
as its check reads the density and the internal energy; the check of a barotropic gas reads the density only and
misses a momentum flux that is not a number (``finalize_config`` rejects PPM for it). The value and the forward-mode
tangent are clean, but in the reverse mode the zero cotangent of a discarded flux meets its infinite or undefined
partial derivatives, and ``0 * nan`` spreads into the gradient; so does the conversion of the ghost cells such a flux
has entered. (The van Leer limited face states lie between two cell values and the donor-cell ones are cell values, so
the other reconstructions do not need this.)

The remedy is the usual one, harmless inputs in the discarded branch: the derivative is taken of the flux update whose
discarded high-order fluxes are evaluated on the donor-cell states (``_with_harmless_states``). Which faces are
discarded is known only after the correction attempts, so the native stage takes this derivative through a
``jax.custom_jvp`` (``_flux_update_with_safe_derivative``); without differentiation nothing changes, and with it the
updated ghost cells, which the stage does not define, are the only values that do. The tangent of the Pallas stage
gets the final correction mask as an input and evaluates the same flux update directly.

A face state with a negative pressure or density does not always give a flux that is not a number: HLL returns a finite
flux for all of them and HLLD for a negative pressure with a positive density (they clamp or do not select the wave
speed that is not a number), HLLC where pressure and density are both negative (the squared sound speed is positive),
HLLC_EINFELDT never (natively). Such a face is kept unless its cells are flagged for another reason
(``_reconstruction_ppm.py``). The reverse mode of HLLC is finite there, but in HLL and HLLD the discarded branch of the
solver leaks in the same way as above. For these two the flux of the derivative is linear in the partial derivatives of
the forward mode (``_with_forward_mode_partials``), which drops the discarded branches; its transpose multiplies finite
numbers only.

What this gives is tested in float64 (``pytests/port/test_vl2_ppm_reverse_mode.py``): on the strong states of
``pytests/port/_ppm_cases.py`` the gradient is finite and equals the forward mode, which on the cold state equals
finite differences. In float32, the precision of the production
runs, extreme states still give derivatives that are not finite, with PLM and on upstream's code as well: HLLC between
exactly mirror-symmetric colliding supersonic streams (the contact speed is zero and ``1 / S**2`` of a clamped wave
speed overflows, in the forward mode too), and cold or nearly empty gas in a box with ghost cells (the reverse mode;
with HLL and PPM the forward mode as well).
"""

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np

# astronomix constants
from astronomix.option_classes.simulation_config import (
    HLL,
    HLLD,
)

#: The Riemann solvers whose reverse mode can be not a number where their flux is finite (face states with a negative
#: pressure or density). HLLC is not one of them: its reverse mode is finite wherever its flux is (float64).
SOLVERS_WITH_LEAKING_REVERSE_MODE = (HLL, HLLD)


def _discarded_faces_per_axis(correction_mask, interior_cells, axes):
    """
    The faces (``i - 1/2``, stored at ``i``) per axis whose high-order flux the stage discards: those bordering a cell
    of the correction mask and those between two ghost cells.

    Args:
        correction_mask: Boolean mask of the cells whose faces take first-order fluxes, or ``None`` (no correction).
        interior_cells: Boolean mask of the interior cells.
        axes: The spatial axes (1-based) of the fluxes.

    Returns:
        A boolean array per axis (no variable axis).
    """
    discarded_faces_per_axis = []
    for axis in axes:
        discarded_faces = ~(interior_cells | jnp.roll(interior_cells, 1, axis=axis - 1))
        if correction_mask is not None:
            discarded_faces = discarded_faces | correction_mask | jnp.roll(correction_mask, 1, axis=axis - 1)
        discarded_faces_per_axis.append(discarded_faces)
    return discarded_faces_per_axis


def _with_harmless_states(left_states, right_states, primitive_state, axis: int, discarded_faces):
    """
    The face states with the values of the two adjacent cells (the donor-cell states) at the discarded faces.

    Args:
        left_states: The reconstructed states left of the faces ``i - 1/2``.
        right_states: The reconstructed states right of the faces.
        primitive_state: The primitive state.
        axis: The spatial axis (1-based) of the faces.
        discarded_faces: Boolean mask of the discarded faces (no variable axis).

    Returns:
        The left and the right states.
    """
    left_states = jnp.where(discarded_faces[None], jnp.roll(primitive_state, 1, axis=axis), left_states)
    right_states = jnp.where(discarded_faces[None], primitive_state, right_states)
    return left_states, right_states


def _with_forward_mode_partials(function, *inputs):
    """
    ``function(*inputs)`` for a function that is elementwise in its array inputs, with the tangent as the sum of its
    partial derivatives, each computed in the forward mode, times the tangents of the inputs. The reverse mode is the
    transpose of that sum, so a branch of the function that a ``where`` discards cannot leak into it.

    Args:
        function: The function, elementwise in its inputs (arrays of one shape and scalars), with a tuple of arrays
            as result.
        inputs: The inputs, pytrees of arrays and scalars.

    Returns:
        The result of the function.
    """
    # Values the function closes over (the parameters of a barotropic law) become inputs as well.
    function, closed_values = jax.closure_convert(function, *inputs)

    @jax.custom_jvp
    def evaluate(*arguments):
        return function(*arguments)

    @evaluate.defjvp
    def evaluate_jvp(primals, tangents):
        values, linear_function = jax.linearize(function, *primals)
        input_leaves, input_structure = jax.tree.flatten(primals)
        value_tangents = jax.tree.map(jnp.zeros_like, values)
        for position, tangent in enumerate(jax.tree.leaves(tangents)):
            basis = [
                jnp.ones_like(leaf) if index == position else jnp.zeros_like(leaf)
                for index, leaf in enumerate(input_leaves)
            ]
            partials = linear_function(*jax.tree.unflatten(input_structure, basis))
            value_tangents = jax.tree.map(
                lambda total, partial: total + partial * tangent, value_tangents, partials
            )
        return values, value_tangents

    return evaluate(*inputs, *closed_values)


def _flux_update_with_safe_derivative(flux_update, discarded_faces_of, inputs):
    """
    The flux update of a native stage that finds its own correction mask. Without differentiation it is the plain
    update; under differentiation the plain update gives the correction mask, and value and tangent are those of the
    update whose discarded high-order fluxes are evaluated on harmless states. The two values agree but for the ghost
    cells and the faces between them (the value there must be harmless as well, as the rest of the stage is
    linearised around it).

    Args:
        flux_update: ``flux_update(inputs, correction_mask, discarded_faces_per_axis) -> (conserved state, fluxes per
            axis, final correction mask or None)``; with ``None`` for both masks the plain update, which runs the
            correction attempts itself, otherwise the update with the given masks (the correction mask as the float
            ``(1, *grid)`` array of ``_stage._flux_update``).
        discarded_faces_of: ``discarded_faces_of(stage_primitive_state, correction_mask)``, the discarded faces per
            axis (``_discarded_faces_per_axis``).
        inputs: The differentiable inputs of the update, a tuple whose first entry is the primitive state the fluxes
            are computed from. Traced values must enter here and not by closure.

    Returns:
        The updated conserved state and the interface fluxes per axis.
    """

    @jax.custom_jvp
    def update(inputs):
        return flux_update(inputs, None, None)

    @update.defjvp
    def update_jvp(primals, tangents):
        stage_primitive_state = primals[0][0]
        correction_mask = update(*primals)[2]
        discarded_faces_per_axis = discarded_faces_of(stage_primitive_state, correction_mask)
        # The mask is piecewise constant in the inputs, a constant of the derivative.
        float_mask, mask_tangent = None, None
        if correction_mask is not None:
            float_mask = correction_mask[None].astype(stage_primitive_state.dtype)
            mask_tangent = np.zeros(correction_mask.shape, dtype=jax.dtypes.float0)
        values, value_tangents = jax.jvp(
            lambda inputs: flux_update(inputs, float_mask, discarded_faces_per_axis)[:2],
            primals,
            tangents,
        )
        return (*values, correction_mask), (*value_tangents, mask_tangent)

    conserved_state, fluxes_per_axis, _ = update(inputs)
    return conserved_state, fluxes_per_axis
