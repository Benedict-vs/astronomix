"""
Where the compiled PPM stage kernel and the native stage differ in finiteness (task FV3, ``port/PORT_SPEC.md`` D13).

A parabolic face state can have a negative density or pressure, whose flux natively is not a number. JAX's ``max`` and
``min`` propagate NaN in the native program and in the interpreted kernel, but Pallas lowers them to Triton's
``maxnumf`` / ``minnumf``, which return the operand that is a number. Two places of the stage are affected:

* the density and pressure floors of the conversion to primitives (``max(NaN, floor) = floor``), after the failure code
  of the cell is computed, so without consequence for the flux correction;
* the wave speeds of the Riemann solvers (``min(v_roe - c_roe, v - c)`` of HLLC_EINFELDT, HLL and HLLD; the shock
  factors of HLLC), where a flux can become finite and the cell may stay unflagged.

For every problem the script runs the corrector stage before any correction, the correction attempts, and one full
``vl2_step``, natively and with the kernel, and reports

* the cells that are finite on one side only, their failure codes on both sides and the kernel's values there;
* the cells whose failure codes differ, before the correction and in the final masks;
* the silent faces: high-order faces kept by the kernel's final mask whose native flux is not a number, and those
  whose reconstructed density or pressure is negative (HLL is finite natively as well, with another value);
* the largest difference of the full step.

In float32 the failure code of a cell at the threshold can differ by rounding alone (one cell of ``test_stage``, also
on the CPU without the emulation), which changes the step in the cells around it; float64 separates the two effects.

On a GPU the kernel is compiled. On the CPU it is interpreted, and ``--emulate-maxnum`` replaces ``max`` and ``min``
inside the kernel by the Triton rule, which predicts the GPU result.

    python port/gpu_diag/ppm_nan_cells.py --out ppm_nan_cells.txt                                   # one GPU
    JAX_PLATFORMS=cpu python port/gpu_diag/ppm_nan_cells.py --emulate-maxnum --out ppm_nan_cpu.txt  # CPU
"""

# general
import argparse
import contextlib
import os
import sys

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [_ROOT, os.path.join(_ROOT, "pytests", "port")]

# astronomix
import astronomix  # noqa: E402
import astronomix._finite_volume._stage_pallas as stage_pallas  # noqa: E402
from astronomix import (  # noqa: E402
    DONOR_CELL,
    HLL,
    HLLC,
    HLLC_EINFELDT,
    NATIVE_JAX,
    PERIODIC_BOUNDARY,
    PIECEWISE_PARABOLIC,
    BoundarySettings1D,
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
)
from astronomix._finite_volume._flux_correction import (  # noqa: E402
    NUM_FLUX_CORRECTION_ATTEMPTS,
    _interior_mask,
    _newly_flagged_cells,
)
from astronomix._finite_volume._integrators import vl2_step  # noqa: E402
from astronomix._finite_volume._reconstruction import _reconstructed_face_states  # noqa: E402
from astronomix._finite_volume._stage import (  # noqa: E402
    _fluxes_per_axis,
    _native_stage_from_primitive_base,
    _update_ghost_cells,
)
from astronomix.time_stepping._utils import _pad  # noqa: E402

import _ppm_cases as ppm_cases  # noqa: E402
import test_vl2_sharded_ghost_cells as shard_cases  # noqa: E402

SOLVERS = {"hllc": HLLC, "hll": HLL, "hllc_einfeldt": HLLC_EINFELDT}

#: The smallest example of a kept unphysical face state (PORT_SPEC D13), a periodic row of rho = p at rest.
SMALLEST_ROW = (0.01, 0.1, 0.01, 0.01, 0.1, 1.0, 0.01, 0.1)
SMALLEST_TIME_STEP = 6.455e-3


# -------------------------------------------------------------
# ======================= ↓ Problems ↓ ========================
# -------------------------------------------------------------


def _test_problem():
    """The state, base state and mask of ``test_emulated_shard_equals_native_stage`` on the whole array."""
    config, params, registered_variables, state = shard_cases._problem(
        (22, 10, 16), shard_cases._DIODE, True, num_ghost_cells=4, reconstruction=PIECEWISE_PARABOLIC
    )
    state = _update_ghost_cells(_pad(state, config), config, params, registered_variables)
    rng = np.random.default_rng(3)
    interior = np.asarray(_interior_mask(state, config))
    mask = np.where(interior & (rng.uniform(size=interior.shape) < 0.05), 1.0, 0.0)
    mask[14:16, 4:-4, 4:-4] = 1.0
    base_state = state * (1.0 + 0.01 * jnp.asarray(rng.uniform(-1.0, 1.0, state.shape), state.dtype))
    # The external potential of the runs of that module is not needed for the stages.
    config = config._replace(gravity_config=config.gravity_config._replace(external_potential=False, gravity=False))
    return config, params, registered_variables, state, shard_cases.TIME_STEP, base_state, mask[None]


def _box_problem(density, velocity, pressure, time_step, floors):
    """A periodic box (cell size 1/16) with the given fields, in the settings of the test problem."""
    num_cells = density.shape
    config, params, registered_variables, _ = shard_cases._problem(
        (16, 16, 8), shard_cases._DIODE, True, reconstruction=PIECEWISE_PARABOLIC
    )
    periodic = BoundarySettings1D(PERIODIC_BOUNDARY, PERIODIC_BOUNDARY)
    config = config._replace(
        box_size=type(config.box_size)(*(cells / 16.0 for cells in num_cells)),
        num_cells=type(config.num_cells)(*num_cells),
        boundary_settings=type(config.boundary_settings)(periodic, periodic, periodic),
        gravity_config=config.gravity_config._replace(external_potential=False, gravity=False),
    )
    registered_variables = get_registered_variables(config)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(density),
        velocity_x=jnp.asarray(velocity[0]),
        velocity_y=jnp.asarray(velocity[1]),
        velocity_z=jnp.asarray(velocity[2]),
        gas_pressure=jnp.asarray(pressure),
    )
    config = finalize_config(config, state.shape)
    params = params._replace(minimum_density=floors[0], minimum_pressure=floors[1])
    return config, params, registered_variables, state, time_step, None, None


def _problems():
    """``name -> (config, params, registry, state, time step, base state, mask)``; the last two only for the stage of
    the test (``None``: the corrector stage of a step from the state)."""
    row = np.broadcast_to(np.asarray(SMALLEST_ROW)[:, None, None], (8, 8, 8))
    problems = {
        "test_stage": _test_problem(),
        "test_step": _test_problem()[:5] + (None, None),
        "smallest_example": _box_problem(row, np.zeros((3, 8, 8, 8)), row, SMALLEST_TIME_STEP, (1e-9, 1e-12)),
    }
    states, time_steps = ppm_cases.strong_states((16, 16, 8))
    floors = (ppm_cases.STRONG_DENSITY_FLOOR, ppm_cases.STRONG_PRESSURE_FLOOR)
    for name in ("cold", "vacuum"):
        problems[f"strong_{name}"] = _box_problem(*states[name], time_steps[name], floors)
    return problems


# -------------------------------------------------------------
# ======================= ↑ Problems ↑ ========================
# -------------------------------------------------------------

# -------------------------------------------------------------
# ====================== ↓ Comparison ↓ =======================
# -------------------------------------------------------------


@contextlib.contextmanager
def _triton_max_min(active):
    """Inside the kernel, ``jnp.maximum`` and ``jnp.minimum`` that return the operand that is a number."""
    if not active:
        yield
        return
    build, maximum, minimum = stage_pallas._fv_stage_pallas_local, jnp.maximum, jnp.minimum

    def number_of(function):
        def evaluate(first, second):
            value = function(first, second)
            value = jnp.where(jnp.isnan(first), second, value)
            return jnp.where(jnp.isnan(second), first, value)

        return evaluate

    def patched_build(*args, **kwargs):
        jnp.maximum, jnp.minimum = number_of(maximum), number_of(minimum)
        try:
            return build(*args, **kwargs)
        finally:
            jnp.maximum, jnp.minimum = maximum, minimum

    stage_pallas._fv_stage_pallas_local = patched_build
    jax.clear_caches()
    try:
        yield
    finally:
        stage_pallas._fv_stage_pallas_local = build
        jax.clear_caches()


def _final_mask(evaluate, codes):
    """The final correction mask of the attempts of ``_fv_stage_pallas`` (``evaluate(mask) -> (state, codes)``)."""
    mask = np.zeros_like(codes)
    for attempt in range(NUM_FLUX_CORRECTION_ATTEMPTS):
        new_mask = np.where(np.asarray(_newly_flagged_cells(codes, attempt)), 1.0, mask).astype(codes.dtype)
        if attempt == NUM_FLUX_CORRECTION_ATTEMPTS - 1 or np.array_equal(new_mask, mask):
            return new_mask
        mask = new_mask
        codes = evaluate(mask)[1]


def _code_counts(codes):
    """The number of cells per failure code."""
    return {int(code): int(np.sum(codes == code)) for code in np.unique(codes)}


def _compare(name, solver_name, problem, interpret, emulate, report):
    """Report one problem with one solver."""
    config, params, registered_variables, state, time_step, base_state, mask = problem
    config = config._replace(
        solver_config=config.solver_config._replace(riemann_solver=SOLVERS[solver_name]),
        backend_config=config.backend_config._replace(pallas_interpret=interpret),
    )
    native_config = config._replace(backend_config=config.backend_config._replace(backend=NATIVE_JAX))
    if config.num_ghost_cells and state.shape[1] == config.num_cells.x:
        state = _pad(state, config)
    assert stage_pallas._fv_stage_pallas_supported(state, config), f"{name}: the kernel does not run"
    interior = np.asarray(_interior_mask(state, config))
    dtype, gamma = state.dtype, params.gamma
    stage_state = state
    if base_state is None:
        # The corrector of a step: the half-step state of the native predictor.
        base_state = _update_ghost_cells(state, config, params, registered_variables)
        half_step = _native_stage_from_primitive_base(
            base_state, base_state, 0.5 * time_step, DONOR_CELL, 0.0, 1.0, gamma, config, params, registered_variables
        )
        stage_state = _update_ghost_cells(half_step, config, params, registered_variables)
    mask = jnp.zeros((1, *state.shape[1:]), dtype) if mask is None else jnp.asarray(mask, dtype)

    @jax.jit
    def native_stage(mask):
        return _native_stage_from_primitive_base(
            stage_state, base_state, time_step, PIECEWISE_PARABOLIC, 0.0, 1.0, gamma, config, params,
            registered_variables, correction_mask=mask,
        )

    @jax.jit
    def kernel_stage(mask):
        return stage_pallas._fv_stage_pallas_once(
            stage_state, base_state, mask, time_step, 0.0, 1.0, gamma, PIECEWISE_PARABOLIC, True, config, params,
            registered_variables,
        )

    def evaluated(stage):
        return lambda mask: tuple(np.asarray(value) for value in stage(jnp.asarray(mask, dtype)))

    with _triton_max_min(emulate):
        (native_state, native_codes), (kernel_state, kernel_codes) = (
            evaluated(stage)(mask) for stage in (native_stage, kernel_stage)
        )
        native_mask, kernel_mask = (
            _final_mask(evaluated(stage), evaluated(stage)(np.zeros_like(native_codes))[1])[0] > 0.5
            for stage in (native_stage, kernel_stage)
        )
        steps = [
            np.asarray(jax.jit(vl2_step, static_argnums=(3, 6))(
                state, time_step, gamma, step_config, params, None, registered_variables
            ))
            for step_config in (native_config, config)
        ]

    # The cells that are finite on one side only.
    native_finite, kernel_finite = (np.isfinite(value) & interior for value in (native_state, kernel_state))
    finiteness_differs = np.any(native_finite != kernel_finite, axis=0)
    native_codes, kernel_codes = native_codes[0], kernel_codes[0]
    report(f"\n== {name}, {solver_name}, {dtype}: {int(interior.sum())} interior cells")
    report(
        f"stage before the correction: values not finite, native {int(np.sum(~native_finite & interior))}, kernel "
        f"{int(np.sum(~kernel_finite & interior))}; finite on one side only: {int(np.sum(native_finite != kernel_finite))} "
        f"values in {int(finiteness_differs.sum())} cells"
    )
    if finiteness_differs.any():
        cells = finiteness_differs
        per_variable = np.sum((native_finite != kernel_finite)[:, cells], axis=1)
        density = kernel_state[registered_variables.density_index][cells]
        pressure = kernel_state[registered_variables.pressure_index][cells]
        at_floor = (density == dtype.type(params.minimum_density)) & (pressure == dtype.type(params.minimum_pressure))
        all_finite = np.all(kernel_finite[:, cells], axis=0)
        report(f"  failure codes there: native {_code_counts(native_codes[cells])}, kernel "
               f"{_code_counts(kernel_codes[cells])}")
        report(f"  values per variable (rho, v, p) that differ in finiteness: {per_variable.tolist()}")
        report(f"  kernel values there: at both floors {int(at_floor.sum())}, all variables finite "
               f"{int(all_finite.sum())}, of those with rho > 0 and p > 0 above the floors "
               f"{int(np.sum(all_finite & ~at_floor & (density > 0) & (pressure > 0)))}")
        for cell in np.argwhere(cells)[:3]:
            index = (slice(None), *cell)
            report(f"  cell {cell.tolist()}: native {native_state[index].tolist()} code "
                   f"{int(native_codes[tuple(cell)])}, kernel {kernel_state[index].tolist()} code "
                   f"{int(kernel_codes[tuple(cell)])}")
    report(f"cells whose failure code differs before the correction: {int(np.sum(native_codes != kernel_codes))}; "
           f"flagged natively only {int(np.sum((native_codes > 0) & (kernel_codes == 0)))}")

    # The faces the kernel's final mask keeps although their native flux is not a number.
    fluxes = _fluxes_per_axis(
        stage_state, (1, 2, 3), PIECEWISE_PARABOLIC, SOLVERS[solver_name], gamma, 0.0, native_config, params,
        registered_variables,
    )
    num_undefined, num_silent, silent_cells, num_unphysical = 0, 0, np.zeros(interior.shape, bool), 0
    positive_rows = np.asarray([registered_variables.density_index, registered_variables.pressure_index])
    for axis, flux in enumerate(fluxes):
        enters_interior = interior | np.roll(interior, 1, axis)
        is_kept = enters_interior & ~(kernel_mask | np.roll(kernel_mask, 1, axis))
        undefined = ~np.all(np.isfinite(np.asarray(flux)), axis=0) & enters_interior
        silent = undefined & is_kept
        face_states = _reconstructed_face_states(
            stage_state, axis + 1, PIECEWISE_PARABOLIC, config.solver_config.limiter, None
        )
        is_negative = np.any([np.any(np.asarray(side)[positive_rows] < 0.0, axis=0) for side in face_states], axis=0)
        num_unphysical += int(np.sum(is_negative & is_kept))
        num_undefined += int(undefined.sum())
        num_silent += int(silent.sum())
        silent_cells |= silent | np.roll(silent, -1, axis)
    report(f"correction attempts from an empty mask: cells flagged natively {int(native_mask.sum())}, by the kernel "
           f"{int(kernel_mask.sum())}, on one side only {int(np.sum(native_mask != kernel_mask))}")
    report(f"faces whose native flux is not a number: {num_undefined}; of those SILENT (kept by the kernel): "
           f"{num_silent}, in {int(np.sum(silent_cells & interior))} unflagged cells; faces with a negative "
           f"reconstructed density or pressure kept by the kernel: {num_unphysical}")

    native_step, kernel_step = steps
    scale = np.max(np.abs(native_step[:, interior]), axis=1)[:, None]
    scale = np.where(scale > 0.0, scale, 1.0)
    differences = np.max(np.abs(kernel_step - native_step)[:, interior] / scale, axis=0)
    report(f"full vl2_step: all finite native {bool(np.isfinite(native_step).all())}, kernel "
           f"{bool(np.isfinite(kernel_step).all())}; largest difference / largest value {np.max(differences):.2e}; "
           f"cells above 1e-4: {int(np.sum(~(differences <= 1e-4)))}")


# -------------------------------------------------------------
# ====================== ↑ Comparison ↑ =======================
# -------------------------------------------------------------


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="the report file (also printed)")
    parser.add_argument("--emulate-maxnum", action="store_true", help="CPU: Triton's max and min in the kernel")
    parser.add_argument("--solvers", nargs="+", choices=list(SOLVERS), default=list(SOLVERS))
    parser.add_argument("--precisions", nargs="+", choices=["float32", "float64"], default=["float32", "float64"])
    arguments = parser.parse_args()
    interpret = jax.default_backend() != "gpu"
    if arguments.emulate_maxnum and not interpret:
        parser.error("--emulate-maxnum is for the interpreted kernel on the CPU")

    with open(arguments.out, "w") as file:

        def report(line):
            print(line, flush=True)
            print(line, file=file, flush=True)

        report(f"astronomix {astronomix.__file__}, jax {jax.__version__}")
        report(f"backend {jax.default_backend()}, device {jax.devices()[0].device_kind}, kernel "
               f"{'interpreted' if interpret else 'compiled'}, max/min of Triton emulated: {arguments.emulate_maxnum}")
        for precision in arguments.precisions:
            with jax.enable_x64(precision == "float64"):
                for name, problem in _problems().items():
                    for solver_name in arguments.solvers:
                        _compare(name, solver_name, problem, interpret, arguments.emulate_maxnum, report)


if __name__ == "__main__":
    main()
