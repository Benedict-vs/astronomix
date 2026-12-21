"""
Write the golden results of the cooling tests (``test_cooling_port.py``, ``port/PORT_SPEC.md`` D4, task M2).

Two references, each from its own process:

``main``: the FORK's library. Run with the main checkout first on the path, on the CPU::

    JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/export/home/bschuber/astronomix \\
        python pytests/port/make_golden_cooling.py main

  For every case of ``_cooling_cases.MODEL_B_CASES`` (float32; ``X64_CASES`` also float64) the state and the pressure
  after ``update_pressure_by_cooling``; ``cooling_time_step_limit`` of ``LIMIT_CASES``; for the operator check of
  ``b_fuv_los`` the fused Pallas kernel (interpret mode) and the sub-cycled update converged in its sub-cycle size.
  Recorded with the commit and the path of the library (``meta/...``). Output: ``golden/cooling_main.npz``.

``upstream FILE``: upstream's own cooling module, ``_cooling.py`` of commit ``4e18d3a`` (before the port), extracted
to ``FILE``, run with the port's checkout on the path::

    git show 4e18d3a:astronomix/_modules/_cooling/_cooling.py > /some/dir/upstream_cooling.py
    JAX_PLATFORMS=cpu PYTHONPATH=<port checkout> python pytests/port/make_golden_cooling.py upstream \\
        /some/dir/upstream_cooling.py

  For every case of ``UPSTREAM_CASES`` (float32 and float64) the state and the pressure after upstream's
  ``update_pressure_by_cooling``, and the pressure upstream gives with every density moved up by one ulp (its own
  conditioning, the yardstick of the ill-conditioned implicit cases). Output: ``golden/cooling_upstream.npz``.
"""

# general
import hashlib
import importlib.util
import os
import subprocess
import sys

# jax
import jax
import jax.numpy as jnp

# numerics
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _cooling_cases as cases  # noqa: E402

GOLDEN_DIR = os.path.join(_HERE, "golden")

#: Where the upstream reference comes from.
UPSTREAM_SOURCE = "4e18d3a:astronomix/_modules/_cooling/_cooling.py"

#: The block shape of the Pallas kernel in the operator check (divides the 8 x 8 x 16 sub-box).
PALLAS_BLOCK_SHAPE = (4, 4, 8)

#: The sub-cycles of the converged reference of the operator check (0.1 % per sub-cycle).
REFERENCE_SUBCYCLES = 20000


def _library_commit():
    """The commit of the checkout the imported ``astronomix`` comes from, and whether its library is clean."""
    import astronomix

    package = os.path.dirname(os.path.abspath(astronomix.__file__))
    commit = subprocess.run(
        ["git", "-C", package, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", package, "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True
    ).stdout.strip()
    return package, commit, dirty


def operator_check_results(update_pressure_by_cooling, dtype=jnp.float32):
    """The pressures of the operator check on the ``b_fuv_los`` case: the fused Pallas kernel (interpret mode) and the
    sub-cycled update converged in its sub-cycle size (the reference of the tabulated integrator)."""
    from astronomix import SimulationParams
    from astronomix.option_classes.simulation_config import PALLAS, BackendConfig

    cooling_config, make_cooling_params = cases.model_b_case("b_fuv_los")
    centres = cases.cell_centers(dtype)
    cooling_params = make_cooling_params(centres)
    params = SimulationParams(gamma=cases.GAMMA, cooling_params=cooling_params)
    state = cases.model_b_state(cooling_params, dtype)

    def pressure(config, backend_config=None):
        return np.asarray(
            update_pressure_by_cooling(
                state,
                cases.REGISTRY,
                config,
                params,
                cases.TIME_STEP,
                grid_spacing=cases.GRID_SPACING,
                helper_data=centres,
                time=cases.TIME,
                backend_config=backend_config,
            )[cases.REGISTRY.pressure_index]
        )

    pallas_backend = BackendConfig(backend=PALLAS, pallas_interpret=True, pallas_block_shape=PALLAS_BLOCK_SHAPE)
    return {
        "operator/pallas": pressure(cooling_config._replace(pallas_subcycling=True), pallas_backend),
        "operator/converged": pressure(
            cooling_config._replace(max_subcycles=REFERENCE_SUBCYCLES, max_fractional_temperature_change=1e-3)
        ),
    }


def write_main(output_path):
    """The fork's results (main checkout on the path)."""
    from astronomix._modules._cooling._cooling import cooling_time_step_limit, update_pressure_by_cooling

    package, commit, dirty = _library_commit()
    print(f"astronomix from {package} at {commit}")
    if dirty:
        raise SystemExit(f"the library of {package} has uncommitted changes:\n{dirty}")

    results = {"meta/library_path": np.array(package), "meta/commit": np.array(commit)}
    for x64 in (False, True):
        dtype = jnp.float64 if x64 else jnp.float32
        tag = "f64" if x64 else "f32"
        with jax.enable_x64(x64):
            for name in cases.MODEL_B_CASES:
                if x64 and name not in cases.X64_CASES:
                    continue
                state, pressure = cases.evaluate_model_b_case(name, dtype, update_pressure_by_cooling)
                results[f"{name}/{tag}/state"] = state
                results[f"{name}/{tag}/pressure"] = pressure
                print(f"{name}/{tag}: finite {np.all(np.isfinite(pressure))}")
            for name, clamp in cases.LIMIT_CASES:
                limit = cases.evaluate_limit_case(name, clamp, dtype, cooling_time_step_limit)
                results[f"limit/{name}/clamp{int(clamp)}/{tag}"] = limit
                print(f"limit/{name}/clamp{int(clamp)}/{tag}: {float(limit):.6e}")
    with jax.enable_x64(False):
        results.update(operator_check_results(update_pressure_by_cooling))
    np.savez_compressed(output_path, **results)
    print(f"wrote {output_path} ({os.path.getsize(output_path) / 1024:.1f} kB)")


def write_upstream(upstream_file, output_path):
    """Upstream's own cooling module (``_cooling.py`` of 4e18d3a) on upstream's cases."""
    spec = importlib.util.spec_from_file_location("upstream_cooling", upstream_file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    with open(upstream_file, "rb") as source:
        digest = hashlib.sha256(source.read()).hexdigest()
    results = {"meta/upstream_source": np.array(UPSTREAM_SOURCE), "meta/upstream_sha256": np.array(digest)}
    for x64 in (False, True):
        dtype = jnp.float64 if x64 else jnp.float32
        tag = "f64" if x64 else "f32"
        with jax.enable_x64(x64):
            for name in cases.UPSTREAM_CASES:
                state, pressure = cases.evaluate_upstream_case(name, dtype, module.update_pressure_by_cooling)
                results[f"state/{tag}"] = state  # the same for every case
                results[f"{name}/{tag}/pressure"] = pressure
                # upstream against itself with every density one ulp up: its own conditioning
                _, pressure = cases.evaluate_upstream_case(
                    name, dtype, module.update_pressure_by_cooling, density_ulps=1
                )
                results[f"{name}/{tag}/pressure_density_one_ulp_up"] = pressure
                print(f"{name}/{tag}: finite {np.all(np.isfinite(pressure))}, changed {np.any(pressure != state[4])}")
    np.savez_compressed(output_path, **results)
    print(f"wrote {output_path} ({os.path.getsize(output_path) / 1024:.1f} kB)")


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "main":
        write_main(sys.argv[2] if len(sys.argv) > 2 else os.path.join(GOLDEN_DIR, "cooling_main.npz"))
    elif len(sys.argv) >= 3 and sys.argv[1] == "upstream":
        output = sys.argv[3] if len(sys.argv) > 3 else os.path.join(GOLDEN_DIR, "cooling_upstream.npz")
        write_upstream(sys.argv[2], output)
    else:
        raise SystemExit(f"usage: {sys.argv[0]} main [OUT.npz] | upstream UPSTREAM_COOLING.py [OUT.npz]")
