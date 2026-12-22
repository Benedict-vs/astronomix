"""
(fork: F12, ``port/PORT_SPEC.md`` task FV3) The piecewise-parabolic reconstruction of the VL2 corrector
(``FVSolverConfig.reconstruction = PIECEWISE_PARABOLIC``): AthenaPK's ``PPM`` (``ppm_simple.hpp``), the
Colella & Woodward (1984) interface values with the smooth-extremum preserving limiter of Colella & Sekora (2008) /
McCorquodale & Colella (2011), per primitive variable. The predictor of the VL2 step stays donor cell, as in
AthenaPK.

The functions are elementwise, so the fused stage kernel (``_stage_pallas.py``) calls them as well; the native
stage reaches them through ``_reconstruction._reconstructed_face_states``. They are the fork's
(``_van_leer_integrator.py`` of its main), unchanged.

Known limitation, inherited from the fork's main: at a strong jump next to nearly equal cells the parabola can
overshoot to a face state with a negative density or pressure, and the stage keeps the flux of such a face when it is
finite and the update leaves its two cells with positive density and pressure, because the first-order flux correction
tests the updated cells only, not the face states. HLLC returns a finite flux where density and pressure are both
negative, HLL and HLLD already where the pressure alone is; ``HLLC_EINFELDT`` never does (its flux is not a number
there, so both cells are corrected). PLM has no negative face state up to rounding: a face can go negative when three
neighbouring cells span more than 14.7 decades in float32 (32 in float64). This holds for the native stage and the
interpreted kernel. In the kernel compiled for a GPU ``max`` and ``min`` return the operand that is a number, which
changes the wave speeds of such faces: HLLC gives the same fluxes there, but HLLC_EINFELDT returns finite ones and HLL
and HLLD other values than the native stage. The stage therefore takes the kernel with PPM and HLLC only and runs
natively with the other solvers (``_stage_pallas._fv_stage_pallas_supported``). Smallest example and counts:
``port/PORT_SPEC.md`` D13; pinned by
``pytests/port/test_vl2_ppm.py::test_known_limitation_negative_ppm_face_state_keeps_its_flux``.
"""

# jax
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import (
    DONOR_CELL,
    PIECEWISE_LINEAR,
    PIECEWISE_PARABOLIC,
)

#: The number of cells a stage reads on each side of the cell it updates, per
#: reconstruction: the faces of the cell are reconstructed from its
#: neighbours, whose reconstruction reaches zero, one or two cells further.
#: It is the halo of the fused stage kernel on a device mesh and the smallest
#: number of ghost cells of a VL2 run.
STENCIL_REACH = {DONOR_CELL: 1, PIECEWISE_LINEAR: 2, PIECEWISE_PARABOLIC: 3}

#: The constant ``C2 > 1`` of the second-derivative limiter of PPM (Colella &
#: Sekora 2008), as in AthenaPK.
PPM_SECOND_DERIVATIVE_LIMIT = 1.25


def _athena_sign(value):
    """
    Athena's ``SIGN``: ``+1`` for ``value >= 0`` and ``-1`` otherwise (unlike
    ``jnp.sign``, which is zero at zero). The arms are built from the typed
    operand, as a select between two bare literals enters Triton untyped.
    """
    one = jnp.ones_like(value)
    return jnp.where(value >= 0.0, one, -one)


def _same_sign(first_value, *other_values):
    """Whether all values have the same Athena ``SIGN``."""
    first_sign = _athena_sign(first_value)
    same_sign = _athena_sign(other_values[0]) == first_sign
    for value in other_values[1:]:
        same_sign = same_sign & (_athena_sign(value) == first_sign)
    return same_sign


def _ppm_limited_interface_value(
    cell_minus,
    cell_plus,
    interface_value,
    curvature_minus,
    curvature_plus,
):
    """
    The PPM interface value between two cells after AthenaPK's limiter for a
    local extremum at the interface (Colella et al. 2011, Sec. 4.3.1): where
    the interpolated value is not between the two cell values, it is replaced
    by the cells' mean corrected with the limited second derivative.

    Args:
        cell_minus: The value in the cell left of the interface.
        cell_plus: The value in the cell right of the interface.
        interface_value: The interpolated interface value.
        curvature_minus: The undivided second difference of the left cell.
        curvature_plus: The undivided second difference of the right cell.

    Returns:
        The limited interface value.
    """
    is_extremum = (interface_value - cell_minus) * (cell_plus - interface_value) < 0.0
    # The off-centred quantities are added first, as in AthenaPK, which keeps
    # the result mirror symmetric in floating point.
    interface_curvature = 3.0 * (cell_minus + cell_plus - 2.0 * interface_value)
    limited_magnitude = jnp.minimum(
        PPM_SECOND_DERIVATIVE_LIMIT * jnp.abs(curvature_minus),
        jnp.minimum(
            PPM_SECOND_DERIVATIVE_LIMIT * jnp.abs(curvature_plus),
            jnp.abs(interface_curvature),
        ),
    )
    limited_curvature = jnp.where(
        _same_sign(interface_curvature, curvature_minus, curvature_plus),
        _athena_sign(interface_curvature) * limited_magnitude,
        0.0,
    )
    limited_value = 0.5 * (cell_minus + cell_plus) - limited_curvature / 6.0
    return jnp.where(is_extremum, limited_value, interface_value)


def _ppm_face_values(cell_minus_2, cell_minus_1, cell, cell_plus_1, cell_plus_2):
    """
    The piecewise-parabolic reconstruction of one cell, a line-by-line port of
    AthenaPK's ``PPM`` (``ppm_simple.hpp``): the fourth-order interface values
    of Colella & Woodward (1984, eq. 1.6), limited at local extrema of the
    interfaces, and then the parabola limited with the smooth-extremum
    preserving limiter of Colella & Sekora (2008) / McCorquodale & Colella
    (2011) (constant ``C2 = 1.25``, roundoff thresholds ``1e-12``). The
    operations are grouped as in AthenaPK so that the reconstruction is mirror
    symmetric in floating point. Elementwise, so the Pallas kernels call it as
    well; divisions are guarded so that discarded branches stay finite.

    The limiter is discontinuous in its data: its extremum test is the exact
    sign of ``(q_{i+1} - q_i) (q_i - q_{i-1})``, so where two neighbouring
    cells are equal (a plateau, e.g. a uniform medium next to a jump), a
    round-off difference decides between flattening the cell and keeping a
    parabola with an overshoot. Runs that differ only in round-off (backend,
    sharding) therefore drift apart to the truncation-error level, unlike
    with the continuous van Leer slope.

    Args:
        cell_minus_2: The value two cells to the left.
        cell_minus_1: The value in the left neighbour.
        cell: The value in the cell.
        cell_plus_1: The value in the right neighbour.
        cell_plus_2: The value two cells to the right.

    Returns:
        ``(value at the cell's right face, value at the cell's left face)``.
    """
    # Step 1: interface values at i - 1/2 and i + 1/2 (CW eq. 1.6), with the
    # biased stencil quantities grouped for floating-point symmetry.
    difference_left = cell - cell_minus_1
    difference_right = cell_plus_1 - cell
    mean_slope_minus = 0.5 * difference_left + 0.5 * (cell_minus_1 - cell_minus_2)
    mean_slope = 0.5 * difference_right + 0.5 * difference_left
    mean_slope_plus = 0.5 * (cell_plus_2 - cell_plus_1) + 0.5 * difference_right
    left_interface = 0.5 * (cell_minus_1 + cell) + (mean_slope_minus - mean_slope) / 6.0
    right_interface = 0.5 * (cell + cell_plus_1) + (mean_slope - mean_slope_plus) / 6.0

    # Step 2: limit the interface values at local extrema, with the undivided
    # second differences of the cells (the off-centred values added first).
    curvature_minus = cell_minus_2 + cell - 2.0 * cell_minus_1
    curvature = cell_minus_1 + cell_plus_1 - 2.0 * cell
    curvature_plus = cell + cell_plus_2 - 2.0 * cell_plus_1
    left_interface = _ppm_limited_interface_value(
        cell_minus_1,
        cell,
        left_interface,
        curvature_minus,
        curvature,
    )
    right_interface = _ppm_limited_interface_value(
        cell,
        cell_plus_1,
        right_interface,
        curvature,
        curvature_plus,
    )

    # The parabola's curvature (-2 times its a6 coefficient).
    face_curvature = 6.0 * (left_interface + right_interface - 2.0 * cell)

    # Step 3: the cell-centred differences to the interface values.
    difference_to_left_face = cell - left_interface
    difference_to_right_face = right_interface - cell

    # Step 4: the limiter of Colella & Sekora (2008) on the parabola. At a
    # smooth extremum (all second differences of one sign) the curvature is
    # limited (CS eq. 22) and the parabola scaled by the limited ratio (MC
    # eq. 27), unless the curvature is at roundoff level.
    is_smooth = _same_sign(curvature_minus, curvature, curvature_plus, face_curvature)
    limited_magnitude = jnp.minimum(
        jnp.minimum(
            PPM_SECOND_DERIVATIVE_LIMIT * jnp.abs(curvature_minus),
            PPM_SECOND_DERIVATIVE_LIMIT * jnp.abs(curvature),
        ),
        jnp.minimum(
            PPM_SECOND_DERIVATIVE_LIMIT * jnp.abs(curvature_plus),
            jnp.abs(face_curvature),
        ),
    )
    limited_curvature = jnp.where(
        is_smooth,
        _athena_sign(face_curvature) * limited_magnitude,
        0.0,
    )
    stencil_scale = jnp.maximum(
        jnp.maximum(jnp.abs(cell_minus_1), jnp.abs(cell_minus_2)),
        jnp.maximum(jnp.maximum(jnp.abs(cell), jnp.abs(cell_plus_1)), jnp.abs(cell_plus_2)),
    )
    is_above_roundoff = jnp.abs(face_curvature) > 1.0e-12 * stencil_scale
    # The denominator is guarded so that the discarded branch stays finite.
    safe_face_curvature = jnp.where(is_above_roundoff, face_curvature, 1.0)
    limited_ratio = jnp.where(is_above_roundoff, limited_curvature / safe_face_curvature, 0.0)

    is_local_extremum = (difference_to_left_face * difference_to_right_face <= 0.0) | (
        difference_right * difference_left <= 0.0
    )
    # At an extremum, limit unless the limited ratio is one up to roundoff
    # (CS eq. 23); elsewhere, clip the side of the parabola that overshoots.
    limit_extremum = limited_ratio <= 1.0 - 1.0e-12
    clip_left = jnp.abs(difference_to_left_face) >= 2.0 * jnp.abs(difference_to_right_face)
    clip_right = jnp.abs(difference_to_right_face) >= 2.0 * jnp.abs(difference_to_left_face)
    left_face_value = jnp.where(
        is_local_extremum,
        jnp.where(limit_extremum, cell - limited_ratio * difference_to_left_face, left_interface),
        jnp.where(clip_left, cell - 2.0 * difference_to_right_face, left_interface),
    )
    right_face_value = jnp.where(
        is_local_extremum,
        jnp.where(limit_extremum, cell + limited_ratio * difference_to_right_face, right_interface),
        jnp.where(clip_right, cell + 2.0 * difference_to_left_face, right_interface),
    )
    return right_face_value, left_face_value
