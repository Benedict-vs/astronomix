"""
fork: the per-step diagnostics monitor (``config.monitor_diagnostics``, PORT_SPEC D10).

Two halves:

* :func:`diagnostic_reductions` and :func:`build_diagnostics_monitor` run on the device, inside the jitted time
  loop: a handful of full-grid reductions of the (padded) primitive state to scalars. Only these scalars go to the
  host, never the state.
* :func:`_show_diagnostics` runs on the host (``jax.debug.callback``) and writes one ``[diag]`` line per call: to the
  terminal (rewritten in place), to stdout (throttled when it is not a terminal) and to the file named by
  ``$ASTRONOMIX_DIAG_LOG`` (every line).

The line format is fixed: analysis scripts and the job watchdogs of the CGOLS runs parse it
(``cgols_diag_analyse.py``, ``cgols_fv_precision.py``, ``cgols_fv_vs_fd.py``, ``cgols_fvfd_synthesis.py``)::

    [ 45.7%] [diag] t=2.500000e-01  min_rho=1.000e-04  min_P=1.032e-05  max|v|=1.927e+01  max_T(code)=7.172e+01  \
max_rho=9.844e+02@(491,633,1020)  mass=1.7099733e+03 dM=-6.470e-03  max|B|=...  min_beta=...  divB=...

The percentage appears only with ``config.progress_bar`` (it replaces the bar), the mass only on Cartesian grids,
the three magnetic fields only for finite-difference MHD, and ``  <-- NaN/inf!`` once the state holds a non-finite
value.

Environment:

* ``ASTRONOMIX_DIAG_LOG``: a file every line is appended to (unset or empty: no file).
* ``ASTRONOMIX_STATUS_EVERY_PCT``: when stdout is not a terminal and the line carries a percentage, print a line
  only when the percentage enters a new bucket of this width (default 1; <= 0 prints every line). Lines without a
  percentage, NaN lines and the log file are never throttled.
"""

# general
import math
import os
import shutil
import sys

# jax
import jax
import jax.numpy as jnp

# astronomix constants
from astronomix.option_classes.simulation_config import (
    CARTESIAN,
    FINITE_DIFFERENCE,
    GHOST_CELLS,
)

# astronomix containers
from astronomix.option_classes.simulation_config import SimulationConfig
from astronomix.option_classes.simulation_params import SimulationParams
from astronomix.variable_registry.registered_variables import RegisteredVariables

# astronomix functions
from astronomix._fluid_equations._equation_of_state import pressure_of
from astronomix._spatial_operators._differencing import (
    _interface_field_divergence,
    finite_difference_int6,
)
from astronomix.time_stepping import _progress_bar


# -------------------------------------------------------------
# ==================== ↓ device side ↓ ========================
# -------------------------------------------------------------


def _interior_mask(shape, width):
    """
    The cells at least ``width`` cells away from every face of an array of ``shape``.

    Built from ``broadcasted_iota`` comparisons, not from a slice: a slice of a state split over devices reshards
    it (an all-gather along the split axis) on every call; the mask is computed shard by shard.
    """
    mask = jnp.ones(shape, dtype=bool)
    for axis, length in enumerate(shape):
        index = jax.lax.broadcasted_iota(jnp.int32, shape, axis)
        mask = mask & (index >= width) & (index < length - width)
    return mask


def _first_location_of_max(field, maximum):
    """
    The index of the first cell (in C order) where ``field`` equals ``maximum``, as an int32 vector.

    The same cell as ``argmax`` for a finite field, found without it: on a field split over devices XLA partitions
    the (value, index) reduce of ``argmax`` as an all-gather of the whole field along an axis, and its flat int32
    index overflows past 2^31 cells. Narrowing the cells equal to the maximum one axis at a time needs only scalar
    reductions. A field holding a NaN has a NaN maximum that no cell equals: every entry is then int32 max (the
    line shows it minus the ghost width; the NaN flag reports the failure).
    """
    is_max = field == maximum
    big = jnp.iinfo(jnp.int32).max
    location = []
    for axis in range(field.ndim):
        index = jax.lax.broadcasted_iota(jnp.int32, field.shape, axis)
        first = jnp.min(jnp.where(is_max, index, big))
        is_max = is_max & (index == first)
        location.append(first)
    return jnp.stack(location)


def diagnostic_reductions(
    primitive_state,
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
) -> dict:
    """
    The scalars of one ``[diag]`` line, reduced on the device from the padded primitive state of the time loop.

    Args:
        primitive_state: The primitive state as the loop carries it (with ghost cells in ``GHOST_CELLS`` mode, with
            the dual-energy and passive-scalar rows if registered).
        config: The simulation configuration.
        params: The simulation parameters (the barotropic law, for a gas without a pressure row; its pressure is
            the law's pressure of the density).
        registered_variables: The registered variables.

    Returns:
        A dict with ``min_density``, ``min_pressure``, ``max_speed``, ``max_temperature`` (``p / rho`` in code
        units), ``has_nan`` (any non-finite value in any row, ghost cells included), ``max_density`` and
        ``max_density_index`` (its first cell, in interior indices: negative or past the end means a ghost cell),
        ``total_mass`` (interior cells; ``None`` off Cartesian grids) and, for finite-difference MHD,
        ``max_magnetic_field``, ``min_plasma_beta`` and ``relative_divergence`` (max |div B| dx / max |B| of the
        face field over the cells at least three cells inside the ghost layer).
    """
    ghost_width = config.num_ghost_cells if config.boundary_handling == GHOST_CELLS else 0

    rho = primitive_state[registered_variables.density_index]
    min_density = jnp.min(rho)
    # The density has a floor but no ceiling, so a runaway shows only from above: report the maximum and its cell.
    max_density = jnp.max(rho)
    max_density_index = _first_location_of_max(rho, max_density) - ghost_width

    # A barotropic gas has no pressure row: its pressure is the law's.
    pressure = pressure_of(primitive_state, params, config, registered_variables)
    min_pressure = jnp.min(pressure)
    max_temperature = jnp.max(pressure / rho)

    # The speed from the velocity components the layout stores (a vector index of -1 marks an absent component;
    # the MHD layouts store all three in any dimensionality).
    velocity_index = registered_variables.velocity_index
    if isinstance(velocity_index, int):
        velocity_rows = (velocity_index,)
    else:
        velocity_rows = tuple(index for index in velocity_index if index >= 0)
    speed_squared = primitive_state[velocity_rows[0]] ** 2
    for row in velocity_rows[1:]:
        speed_squared = speed_squared + primitive_state[row] ** 2
    max_speed = jnp.sqrt(jnp.max(speed_squared))

    has_nan = jnp.logical_not(jnp.all(jnp.isfinite(primitive_state)))

    # The gas mass of the interior cells. The density floor can create mass (a cell the update drives negative is
    # reset to the floor), which no minimum or maximum shows; the change of this sum between lines does.
    total_mass = None
    if config.geometry == CARTESIAN:
        interior = _interior_mask(rho.shape, ghost_width)
        total_mass = jnp.sum(jnp.where(interior, rho, 0.0)) * config.grid_spacing ** config.dimensionality

    reductions = dict(
        min_density=min_density,
        min_pressure=min_pressure,
        max_speed=max_speed,
        max_temperature=max_temperature,
        has_nan=has_nan,
        max_density=max_density,
        max_density_index=max_density_index,
        total_mass=total_mass,
    )

    # Finite-difference MHD: the field strength, the lowest plasma beta and the divergence error of the face
    # field. The sixth-order divergence stencil wraps around the padded box and the open ghost fill of the face
    # field is not divergence-free, so only cells at least three cells inside the ghost layer count.
    if config.mhd and config.solver_mode == FINITE_DIFFERENCE:
        magnetic_index = registered_variables.magnetic_index
        face_index = registered_variables.interface_magnetic_field_index
        magnetic_pressure = 0.5 * (
            primitive_state[magnetic_index.x] ** 2
            + primitive_state[magnetic_index.y] ** 2
            + primitive_state[magnetic_index.z] ** 2
        )
        max_field = jnp.sqrt(2.0 * jnp.max(magnetic_pressure))
        if config.dimensionality == 3:
            divergence = _interface_field_divergence(
                primitive_state[face_index.x],
                primitive_state[face_index.y],
                primitive_state[face_index.z],
                config.grid_spacing,
            )
        elif config.dimensionality == 2:
            # in 2D only the face components along the grid axes have a derivative
            divergence = sum(
                finite_difference_int6(primitive_state[face_index[axis]], axis=axis) / config.grid_spacing
                for axis in range(config.dimensionality)
            )
        else:
            # The stencil on a periodically padded copy, cropped back: the same values in every cell as on the
            # field itself. The form matters: on the field itself XLA:CPU fuses the open ghost fill, the six rolls
            # and the mask into one kernel whose LLVM optimisation does not finish (the compile hangs).
            padded = jnp.pad(primitive_state[face_index.x], 3, mode="wrap")
            divergence = finite_difference_int6(padded, axis=0)[3:-3] / config.grid_spacing
        divergence = jnp.abs(divergence)
        deep_interior = _interior_mask(divergence.shape, ghost_width + 3)
        reductions.update(
            max_magnetic_field=max_field,
            min_plasma_beta=jnp.min(pressure / jnp.maximum(magnetic_pressure, 1e-30)),
            relative_divergence=jnp.max(jnp.where(deep_interior, divergence, 0.0))
            * config.grid_spacing
            / jnp.maximum(max_field, 1e-30),
        )

    return reductions


def build_diagnostics_monitor(
    config: SimulationConfig,
    params: SimulationParams,
    registered_variables: RegisteredVariables,
):
    """
    The ``monitor(t, loop_state)`` hook of :func:`astronomix.time_stepping._time_loop.integrate`.

    It reduces the primitive state of the loop carry (:func:`diagnostic_reductions`) and sends the scalars to
    :func:`_show_diagnostics`. With ``config.progress_bar`` the completion fraction ``t / params.t_end`` rides on
    the line, which then replaces the progress bar (the caller turns the bar off).

    Args:
        config: The simulation configuration.
        params: The simulation parameters of the run (``t_end`` for the percentage).
        registered_variables: The registered variables.

    Returns:
        The traced hook.
    """

    def monitor(t, loop_state):
        # The barrier keeps XLA from fusing the reductions into the last
        # operations of the step: without it the fusion of the step changes
        # (seen for finite-difference MHD on the CPU) and so does the rounding
        # of the state the run carries on with. With it, the monitor changes
        # no bit of the run.
        primitive_state = jax.lax.optimization_barrier(loop_state.primitive_state)
        reductions = diagnostic_reductions(primitive_state, config, params, registered_variables)
        positional = (
            t,
            reductions.pop("min_density"),
            reductions.pop("min_pressure"),
            reductions.pop("max_speed"),
            reductions.pop("max_temperature"),
            reductions.pop("has_nan"),
            reductions.pop("max_density"),
            reductions.pop("max_density_index"),
        )
        if config.progress_bar:
            positional = positional + (t / params.t_end,)
        jax.debug.callback(_print_line, *positional, **reductions)

    return monitor


def _print_line(*args, **kwargs):
    """The host callback of the monitor: :func:`_show_diagnostics`, looked up when called, not when traced (a
    compiled program kept in JAX's cache then still reaches a printer that a test put in its place)."""
    _show_diagnostics(*args, **kwargs)


# -------------------------------------------------------------
# ===================== ↓ host side ↓ =========================
# -------------------------------------------------------------

#: The percentage bucket of the last line printed to a non-terminal stdout, per stream.
_last_bucket = {}

#: The total mass of the previous line, for the mass change ``dM``.
_last_mass = {}


def _reset_diagnostics_log() -> None:
    """Start a new run: forget the previous mass (the first ``dM`` reads ``n/a``) and the stdout throttle."""
    _last_bucket.clear()
    _last_mass.clear()


def _advanced_a_bucket(fraction, key):
    """True when ``fraction`` entered a new ``ASTRONOMIX_STATUS_EVERY_PCT`` bucket (or throttling is off)."""
    step = float(os.environ.get("ASTRONOMIX_STATUS_EVERY_PCT", "1"))
    if step <= 0:
        return True
    frac = float(fraction)
    frac = 1.0 if not math.isfinite(frac) else min(max(frac, 0.0), 1.0)
    bucket = int(100.0 * frac / step)
    if _last_bucket.get(key) == bucket:
        return False
    _last_bucket[key] = bucket
    return True


def _show_diagnostics(
    t, min_density, min_pressure, max_speed, max_temperature, has_nan,
    max_density=None, max_density_index=None,
    fraction=None, total_mass=None,
    max_magnetic_field=None, min_plasma_beta=None, relative_divergence=None,
) -> None:
    """
    Write one ``[diag]`` line (host side of the monitor).

    Rank 0 only: the values are global reductions, the same on every process, so the other ranks would only
    duplicate the output (and interleave the log file on a shared filesystem). Every line goes to
    ``$ASTRONOMIX_DIAG_LOG`` if set. On a terminal the line is rewritten in place, except a NaN line, which is
    kept. When stdout is not a terminal, a line with a percentage is printed only when the percentage enters a new
    ``ASTRONOMIX_STATUS_EVERY_PCT`` bucket; a line without one is printed every time.

    Args:
        t: The simulation time after the step.
        min_density, min_pressure, max_speed, max_temperature: Reductions (``max_temperature`` is ``p / rho``).
        has_nan: Whether the state holds a non-finite value.
        max_density, max_density_index: The maximum density and its interior cell index.
        fraction: The completion fraction (adds ``[ xx.x%]`` in front), or ``None``.
        total_mass: The interior gas mass (adds ``mass=`` and ``dM=``), or ``None``.
        max_magnetic_field, min_plasma_beta, relative_divergence: The MHD fields, or ``None``.
    """
    if not _progress_bar._is_primary():
        return

    nan = bool(has_nan)
    flag = "  <-- NaN/inf!" if nan else ""

    # A diverged run has a non-finite time: clamp the percentage, the NaN flag reports the failure.
    pct = ""
    if fraction is not None:
        frac = float(fraction)
        frac = 1.0 if not math.isfinite(frac) else min(max(frac, 0.0), 1.0)
        pct = f"[{100 * frac:5.1f}%] "

    max_rho = ""
    if max_density is not None:
        at = ""
        if max_density_index is not None:
            at = "@(" + ",".join(str(int(i)) for i in max_density_index) + ")"
        max_rho = f"  max_rho={float(max_density):.3e}{at}"

    # The total mass and its change since the previous line (code units).
    mass = ""
    if total_mass is not None:
        m = float(total_mass)
        prev = _last_mass.get("m")
        _last_mass["m"] = m
        dm = f"{m - prev:+.3e}" if prev is not None else "n/a"
        mass = f"  mass={m:.7e} dM={dm}"

    magnetic = ""
    if max_magnetic_field is not None:
        magnetic = (
            f"  max|B|={float(max_magnetic_field):.3e}"
            f"  min_beta={float(min_plasma_beta):.3e}"
            f"  divB={float(relative_divergence):.2e}"
        )

    msg = (
        f"{pct}[diag] t={float(t):.6e}  min_rho={float(min_density):.3e}  "
        f"min_P={float(min_pressure):.3e}  max|v|={float(max_speed):.3e}  "
        f"max_T(code)={float(max_temperature):.3e}{max_rho}{mass}{magnetic}{flag}"
    )

    log_path = os.environ.get("ASTRONOMIX_DIAG_LOG")
    if log_path:
        with open(log_path, "a") as fh:
            fh.write(msg + "\n")

    interactive = sys.stdout.isatty()
    if nan:
        # keep the divergence line in the scrollback
        print(f"\r{msg}" if interactive else msg, flush=True)
    elif interactive:
        # one status line rewritten in place, clipped and padded to the terminal width
        width = shutil.get_terminal_size((80, 20)).columns
        print(f"\r{msg[:width].ljust(width)}", end="", flush=True)
    elif fraction is None or _advanced_a_bucket(fraction, "diag"):
        print(msg, flush=True)
