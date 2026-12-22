"""
A CUDA fault of programs that XLA compiles for a GPU at optimisation level 0: the reproducer (JAX only) and the note.

What faults (jax and jaxlib 0.10.1, one NVIDIA H200, 2026-12-22): programs compiled with
``xla_backend_optimization_level = 0`` end with ``CUDA_ERROR_MISALIGNED_ADDRESS`` or ``CUDA_ERROR_ILLEGAL_ADDRESS``,
after which the CUDA context of the process is unusable. The programs are derivatives of one VL2 finite-volume step
(3D, piecewise-linear reconstruction, first-order flux correction): the forward mode in float64 and float32 and the
reverse mode in float64. The forward mode of clean upstream astronomix (f5639bd4) faults in the same way.

What does not: every one of the 26 programs compiled with JAX's default options, level 1, and
``xla_llvm_disable_expensive_passes`` alone, with the results of the CPU (float64: equal to 4e-12; float32: the median
difference is 4e-8, single cells at switches of the scheme differ by order one, as between two compilations on the
CPU). At level 0 the step without a derivative
and most variants (other grids, solvers, boundaries, PPM, no flux correction) run as well, so which program is hit
depends on the fusions XLA forms. Command buffers and autotuning make no difference.

Where: with blocking launches the smallest faulting program found (the forward mode of the corrector stage, which
this file holds as StableHLO) stops in the kernel ``loop_concatenate_multiply_subtract_fusion`` (block 128 x 1 x 1,
grid 80 x 1 x 1, 17 buffers). At level 0 its PTX keeps 44 functions and 81 calls. Whether the wrong code comes from
LLVM or from the GPU assembler is open: ``level0_ptxas0`` below, not run yet, separates them. The same program with
its calls inlined in the jaxpr does not fault, so there is no smaller reproducer. (The program faulted when astronomix
built it; this stand-alone form has run on a CPU only so far.)

What it means here: the library is compiled with the default options, which run in every case tried; the test that
faulted uses level 0 only on the CPU now. This is no proof for the default options in general:
``pytests/mhd/test_riemann_flux_kernels.py`` and ``time_integration._compiler_options`` describe faults of other large
fusions with them (jaxlib 0.9.2).

    python port/gpu_diag/xla_level0_fault.py        # on the card given by CUDA_VISIBLE_DEVICES, a minute

prints one line per set of options, each from a process of its own. The bisection: ``plm_jvp_fault.py``.
"""

# general
import gzip
import os
import subprocess
import sys

# numerics
import numpy as np

PROGRAM = os.path.splitext(os.path.abspath(__file__))[0] + ".stablehlo.txt.gz"

OPTIONS = {
    "default": {},
    "level0": {"xla_backend_optimization_level": 0},
    "level1": {"xla_backend_optimization_level": 1},
    "level0_ptxas0": {"xla_backend_optimization_level": 0, "xla_gpu_disable_gpuasm_optimizations": True},
    "level0_no_multi_output_fusion": {
        "xla_backend_optimization_level": 0,
        "xla_disable_hlo_passes": "multi_output_fusion",
    },
}


def run(name):
    """Compile the program with a set of options, run it on a random gas state and print the largest tangent."""
    import jax

    jax.config.update("jax_enable_x64", True)
    from jax.extend.backend import get_backend, get_compile_options

    rng = np.random.default_rng(3)
    shape = (16, 16, 8)
    state = np.stack(
        [np.exp(3.0 * rng.normal(size=shape)), *(10.0 * rng.normal(size=(3, *shape))),
         1e-7 * np.exp(rng.normal(size=shape))]
    )
    time_step, gamma = 1e-4, 5.0 / 3.0
    arguments = (state, time_step, gamma, state * rng.normal(size=state.shape), 0.1 * time_step, 0.1 * gamma)
    with gzip.open(PROGRAM, "rt") as file:
        program = file.read()
    options = get_compile_options(num_replicas=1, num_partitions=1, env_options_overrides=OPTIONS[name])
    device = jax.devices()[0]
    executable = get_backend().compile_and_load(program, [device], options)
    buffers = [jax.device_put(np.asarray(value, np.float64), device) for value in arguments]
    (result,) = executable.execute(buffers)
    print(f"OK, largest tangent {np.max(np.abs(np.asarray(result))):.15e} ({device.device_kind})", flush=True)


def main():
    if len(sys.argv) > 1:
        try:
            run(sys.argv[1])
        except Exception as error:  # the CUDA error, or a wrong option
            print(f"{type(error).__name__}: {' '.join(str(error).split())[:250]}", flush=True)
        os._exit(0)  # the teardown can hang on a dead CUDA context
    environment = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"}
    for name in OPTIONS:
        output = subprocess.run(
            [sys.executable, os.path.abspath(__file__), name],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, env=environment, timeout=600, check=False,
        ).stdout
        print(f"{name:30s} {output.strip() or 'the process died'}", flush=True)


if __name__ == "__main__":
    main()
