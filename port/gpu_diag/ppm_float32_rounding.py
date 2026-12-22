"""
How far rounding alone moves one VL2 step on the strong states (``port/PORT_SPEC.md`` D13): the native program against
itself on the CPU, HLLC, flux correction on. The scale for the difference between the compiled kernel and the native
stage in float32 (``ppm_nan_cells.py``).

* op by op: the same step without compilation (no fusion, no contracted multiply-adds), from the same state;
* 1 ulp: the compiled step from the state with every value moved by one unit in the last place up or down at random
  (the largest of four seeds).

Printed per state, precision and reconstruction: the largest difference over the largest value (and the cells above
1e-4), the Mach numbers, and the fraction of the total energy that is internal energy. Then the HLLC flux between two
colliding hypersonic streams, mirror symmetric and with one velocity moved by one ulp.

    JAX_PLATFORMS=cpu python port/gpu_diag/ppm_float32_rounding.py
"""

# general
import os
import sys

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ppm_nan_cells as nan_cells  # noqa: E402  (sets the paths of the checkout)
from astronomix import HLLC, NATIVE_JAX, PIECEWISE_LINEAR, PIECEWISE_PARABOLIC  # noqa: E402
from astronomix._finite_volume._integrators import vl2_step  # noqa: E402
from astronomix._finite_volume._interface_frame import _interface_flux_from_states  # noqa: E402


def _difference(state, reference):
    """The largest difference over the largest value of its variable, and the number of cells above 1e-4."""
    scale = np.max(np.abs(reference), axis=(1, 2, 3), keepdims=True)
    difference = np.max(np.abs(state.astype(np.float64) - reference) / np.where(scale > 0.0, scale, 1.0), axis=0)
    return float(np.max(difference)), int(np.sum(difference > 1e-4))


def main():
    for precision in ("float32", "float64"):
        with jax.enable_x64(precision == "float64"):
            problems = nan_cells._problems()
            for name in ("strong_cold", "strong_vacuum", "test_step"):
                config, params, registered_variables, state, time_step, _, _ = problems[name]
                values = np.asarray(state)
                kinetic = 0.5 * values[0] * np.sum(values[1:4] ** 2, axis=0)
                pressure = values[registered_variables.pressure_index]
                mach = np.sqrt(2.0 * kinetic / (params.gamma * pressure))
                internal_fraction = 1.0 / (1.0 + kinetic * (params.gamma - 1.0) / pressure)
                lost = int(np.sum(internal_fraction < np.finfo(np.float32).eps))
                print(f"{name}, {precision}: Mach number median {np.median(mach):.1e}, largest {np.max(mach):.1e}; "
                      f"internal over total energy median {np.median(internal_fraction):.1e}, below the float32 "
                      f"epsilon in {lost} of {mach.size} cells")
                for label, reconstruction in (("PPM", PIECEWISE_PARABOLIC), ("PLM", PIECEWISE_LINEAR)):
                    native = config._replace(
                        backend_config=config.backend_config._replace(backend=NATIVE_JAX),
                        solver_config=config.solver_config._replace(
                            riemann_solver=HLLC, reconstruction=reconstruction
                        ),
                    )

                    def step(state):
                        return vl2_step(state, time_step, params.gamma, native, params, None, registered_variables)

                    reference = np.asarray(step(state))
                    with jax.disable_jit():
                        op_by_op = _difference(np.asarray(step(state)), reference)
                    moved = []
                    for seed in range(4):
                        up = np.random.default_rng(seed).random(values.shape) < 0.5
                        towards = np.where(up, np.inf, -np.inf).astype(values.dtype)
                        moved_state = jnp.asarray(np.nextafter(values, towards))
                        moved.append(_difference(np.asarray(step(moved_state)), reference))
                    print(f"  {label}: op by op {op_by_op[0]:.1e} ({op_by_op[1]} cells), 1 ulp {max(moved)[0]:.1e} "
                          f"({max(moved)[1]} cells)", flush=True)

    with jax.enable_x64(True):
        print("HLLC flux (mass, momentum) of colliding streams, rho = 1e-8, p = 1e-10, v = +-46.875:")
        for label, velocity in (("symmetric", 46.875), ("left velocity + 1 ulp", np.nextafter(46.875, 50.0))):
            left, right = (
                tuple(jnp.asarray(value) for value in (1e-8, normal, 0.0, 0.0, 1e-10)) for normal in (velocity, -46.875)
            )
            flux = _interface_flux_from_states(left, right, 5.0 / 3.0, 0.0, HLLC, False)
            print(f"  {label}: {float(flux[0]):.3e}, {float(flux[1]):.3e}")


if __name__ == "__main__":
    main()
