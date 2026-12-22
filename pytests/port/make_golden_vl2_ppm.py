"""
Write the golden results of the PPM corrector of the VL2 scheme (fork feature F12, ``_ppm_cases.py``), computed with
the FORK's library (its old configuration API: ``time_integrator=VL2, limiter=PPM``):

* the PPM face states (``_reconstructed_face_states`` of the fork's ``_van_leer_integrator.py``) of the fixed states
  of ``_ppm_cases.face_value_states`` along all three axes;
* the final states of the runs of ``_ppm_cases.RUNS``: the problem of ``_vl2_gravity_cases.py`` in the settings of
  the CGOLS finite-volume runs (VL2, HLLC, PPM, first-order flux correction, hard floor, ``SIMPLE_SOURCE`` external
  gravity, native JAX), open or diode boundaries, one fixed step or a few CFL steps.

Float64 on the CPU. Run it in a separate process with the fork's main checkout first on the path, writing nothing into
that checkout:

    JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/export/home/bschuber/astronomix \\
        python pytests/port/make_golden_vl2_ppm.py

The results go to ``pytests/port/golden/vl2_ppm.npz`` with the fork's commit; ``test_vl2_ppm.py`` compares the port
with them.
"""

# general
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

import _ppm_cases as ppm_cases  # noqa: E402
import _vl2_gravity_cases as cases  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "vl2_ppm.npz")


def fork_face_states():
    """The fork's PPM face states of every fixed state along every axis: ``{f"{name}_axis{axis}_{side}": array}``."""
    from astronomix._finite_volume._state_evolution._van_leer_integrator import (
        PIECEWISE_PARABOLIC,
        _reconstructed_face_states,
    )

    results = {}
    for name, state in ppm_cases.face_value_states().items():
        for axis in (1, 2, 3):
            left, right = jax.jit(_reconstructed_face_states, static_argnums=(1, 2))(
                jnp.asarray(state), axis, PIECEWISE_PARABOLIC
            )
            results[f"faces_{name}_axis{axis}_left"] = np.asarray(left)
            results[f"faces_{name}_axis{axis}_right"] = np.asarray(right)
    return results


def run_fork_case(name) -> np.ndarray:
    """One run of ``_ppm_cases.RUNS`` with the fork's library; returns the final primitive state."""
    from astronomix import (
        construct_primitive_state,
        finalize_config,
        get_registered_variables,
        time_integration,
    )
    from astronomix.option_classes.simulation_config import (
        FINITE_VOLUME,
        HLLC,
        NATIVE_JAX,
        OPEN_BOUNDARY,
        OPEN_BOUNDARY_DIODE,
        POSITIVITY_HARD_FLOOR,
        PPM,
        SIMPLE_SOURCE,
        VL2,
        BackendConfig,
        BoundarySettings,
        BoundarySettings1D,
        GravityConfig,
        PositivityConfig,
        SimulationConfig,
        StaticFloatVector,
        StaticIntVector,
    )
    from astronomix.option_classes.simulation_params import SimulationParams

    fixed_timestep, end_time, boundary = ppm_cases.run_settings(name, cases)
    side = OPEN_BOUNDARY if boundary == "open" else OPEN_BOUNDARY_DIODE
    axis_boundary = BoundarySettings1D(left_boundary=side, right_boundary=side)
    config = SimulationConfig(
        dimensionality=3,
        box_size=StaticFloatVector(*cases.BOX_SIZE),
        num_cells=StaticIntVector(*cases.NUM_CELLS),
        solver_mode=FINITE_VOLUME,
        time_integrator=VL2,
        riemann_solver=HLLC,
        limiter=PPM,
        first_order_flux_correction=True,
        positivity_config=PositivityConfig(per_step_mode=POSITIVITY_HARD_FLOOR),
        backend_config=BackendConfig(backend=NATIVE_JAX),
        boundary_settings=BoundarySettings(axis_boundary, axis_boundary, axis_boundary),
        gravity_config=GravityConfig(
            self_gravity=False,
            self_gravity_version=SIMPLE_SOURCE,
            external_potential=True,
        ),
        fixed_timestep=fixed_timestep,
        num_timesteps=1,
    )
    fields = cases.initial_fields()
    params = SimulationParams(
        t_end=end_time,
        gamma=cases.GAMMA,
        C_cfl=cases.C_CFL,
        minimum_density=cases.MINIMUM_DENSITY,
        minimum_pressure=cases.MINIMUM_PRESSURE,
        gravitational_potential=jnp.asarray(fields["potential"]),
    )
    registered_variables = get_registered_variables(config)
    state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=jnp.asarray(fields["density"]),
        velocity_x=jnp.asarray(fields["velocity_x"]),
        velocity_y=jnp.asarray(fields["velocity_y"]),
        velocity_z=jnp.asarray(fields["velocity_z"]),
        gas_pressure=jnp.asarray(fields["gas_pressure"]),
    )
    config = finalize_config(config, state.shape)
    assert config.limiter == PPM and config.num_ghost_cells == 3
    assert config.gravity_config.self_gravity_version == SIMPLE_SOURCE
    return np.asarray(time_integration(state, config, params, registered_variables))


def main():
    """Evaluate the face states and the runs in 64-bit floats and store them with the fork's commit."""
    import astronomix

    library = os.path.dirname(os.path.dirname(os.path.abspath(astronomix.__file__)))
    commit = subprocess.run(
        ["git", "-C", library, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    library_changes = subprocess.run(
        ["git", "-C", library, "status", "--porcelain", "astronomix"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert not library_changes, f"the fork's library has uncommitted changes:\n{library_changes}"
    print(f"fork library: {library} at {commit} (jax {jax.__version__}, {jax.default_backend()})")
    results = {}
    with jax.enable_x64(True):
        results.update(fork_face_states())
        for name in ppm_cases.RUNS:
            results[f"run_{name}"] = run_fork_case(name)
            print(f"{name}: shape {results[f'run_{name}'].shape}, finite {np.all(np.isfinite(results[f'run_{name}']))}")
    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    np.savez_compressed(GOLDEN_PATH, fork_commit=np.array(commit), **results)
    print(f"wrote {GOLDEN_PATH} ({os.path.getsize(GOLDEN_PATH) / 1024:.1f} kB)")


if __name__ == "__main__":
    main()
