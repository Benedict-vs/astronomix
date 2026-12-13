"""
Write the golden final states of the VL2 runs with a static external potential and the cell-centred
``SIMPLE_SOURCE`` coupling (``_vl2_gravity_cases.py``), computed with the FORK's library (its old configuration
API, the configuration of the CGOLS finite-volume runs: VL2, HLLC, first-order flux correction, hard floor, native
JAX, float64).

Run with the fork's main checkout first on the path (main ``7e6f28aa``, library as of ``e876fe23``), on the CPU:

    JAX_PLATFORMS=cpu PYTHONPATH=/export/home/bschuber/astronomix \\
        python pytests/port/make_golden_vl2_simple_gravity.py

The states go to ``pytests/port/golden/vl2_simple_gravity.npz``; ``test_vl2_simple_gravity.py`` compares the port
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

import _vl2_gravity_cases as cases  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "vl2_simple_gravity.npz")


def run_fork_case(fixed_timestep: bool, end_time: float) -> np.ndarray:
    """One case with the fork's library and its old configuration API; returns the final primitive state."""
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
        POSITIVITY_HARD_FLOOR,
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

    open_axis = BoundarySettings1D(left_boundary=OPEN_BOUNDARY, right_boundary=OPEN_BOUNDARY)
    config = SimulationConfig(
        dimensionality=3,
        box_size=StaticFloatVector(*cases.BOX_SIZE),
        num_cells=StaticIntVector(*cases.NUM_CELLS),
        solver_mode=FINITE_VOLUME,
        time_integrator=VL2,
        riemann_solver=HLLC,
        first_order_flux_correction=True,
        positivity_config=PositivityConfig(per_step_mode=POSITIVITY_HARD_FLOOR),
        backend_config=BackendConfig(backend=NATIVE_JAX),
        boundary_settings=BoundarySettings(open_axis, open_axis, open_axis),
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
    assert config.gravity_config.self_gravity_version == SIMPLE_SOURCE
    return np.asarray(time_integration(state, config, params, registered_variables))


def main():
    """Run both cases in 64-bit floats and store the final states with the fork's commit."""
    import astronomix

    library = os.path.dirname(os.path.dirname(os.path.abspath(astronomix.__file__)))
    commit = subprocess.run(
        ["git", "-C", library, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    print(f"fork library: {library} at {commit}")
    states = {}
    with jax.enable_x64(True):
        for name, (fixed_timestep, end_time) in cases.CASES.items():
            states[name] = run_fork_case(fixed_timestep, end_time)
            print(f"{name}: shape {states[name].shape}, finite {np.all(np.isfinite(states[name]))}")
    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    np.savez_compressed(GOLDEN_PATH, fork_commit=np.array(commit), **states)
    print(f"wrote {GOLDEN_PATH} ({os.path.getsize(GOLDEN_PATH) / 1024:.1f} kB)")


if __name__ == "__main__":
    main()
