"""
Write the golden results of the splitting speed of the shear waves (``_shear_rule_cases.py``, port task PP1) with one
of two reference libraries:

* ``main``: the fork's main before the port, whose positivity-preserving flux splits the shear waves of an ideal gas
  with their own speed and whose limiter lacks the shift jump of the neighbour. Fluxes and runs, for the flag on.
* ``upstream``: clean upstream f5639bd4, whose rule is the common speed. Fluxes and one step, for the flag off.

Stored are the native interface fluxes of the fixed states along the three axes (periodic arrays) and the final
primitive states of the runs, in float64 on the CPU. Run it in a separate process with the reference checkout first
on the path, writing nothing into that checkout:

    JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/export/home/bschuber/astronomix \\
        python pytests/port/make_golden_shear_rule.py main
    JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/export/scratch/bschuber/worktrees/port_up_ref2 \\
        python pytests/port/make_golden_shear_rule.py upstream

The results go to ``pytests/port/golden/shear_rule_<reference>.npz`` with the commit of the library.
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

import _shear_rule_cases as cases  # noqa: E402

#: The runs stored of upstream (the flag off is upstream's program, one step per state is enough).
UPSTREAM_RUNS = ("smooth_open_dual_step", "strong_periodic_plain_step")


def solver_settings(options, reference, dual_energy):
    """The configuration keywords of the scheme (LSRK4, WENO-Z, positivity-preserving) in the API of the library."""
    if reference == "main":
        return dict(
            time_integrator=options.RK4_LSRK,
            weno_z=True,
            weno_positivity_preserving=True,
            dual_energy=dual_energy,
        )
    return dict(
        solver_config=options.FDSolverConfig(
            time_integrator=options.LSRK4,
            weno_z=True,
            weno_positivity_preserving=True,
            dual_energy=dual_energy,
        )
    )


def finalized_problem(reference, state_name, boundary, dual_energy, fixed_timestep, end_time):
    """The finalized configuration, parameters, registry and initial state of a run."""
    from astronomix import construct_primitive_state, finalize_config, get_registered_variables
    from astronomix.option_classes import simulation_config as options
    from astronomix.option_classes.simulation_params import SimulationParams

    side = options.OPEN_BOUNDARY if boundary == "open" else options.PERIODIC_BOUNDARY
    axis_boundary = options.BoundarySettings1D(left_boundary=side, right_boundary=side)
    config = options.SimulationConfig(
        dimensionality=3,
        solver_mode=options.FINITE_DIFFERENCE,
        box_size=options.StaticFloatVector(*(n * cases.CELL_SIZE for n in cases.NUM_CELLS)),
        num_cells=options.StaticIntVector(*cases.NUM_CELLS),
        backend_config=options.BackendConfig(backend=options.NATIVE_JAX),
        boundary_settings=options.BoundarySettings(axis_boundary, axis_boundary, axis_boundary),
        fixed_timestep=fixed_timestep,
        num_timesteps=1,
        **solver_settings(options, reference, dual_energy),
    )
    registered_variables = get_registered_variables(config)
    fields = {name: jnp.asarray(field) for name, field in cases.FLUX_STATES[state_name]().items()}
    state = construct_primitive_state(config=config, registered_variables=registered_variables, **fields)
    config = finalize_config(config, state.shape)
    params = SimulationParams(
        t_end=end_time,
        gamma=cases.GAMMA,
        C_cfl=cases.C_CFL,
        minimum_density=cases.MINIMUM_DENSITY,
        minimum_pressure=cases.MINIMUM_PRESSURE,
    )
    return config, params, registered_variables, state


def interface_fluxes(reference, state_name):
    """The native interface fluxes of a state (periodic array) along the three axes, stacked."""
    import astronomix._finite_difference._interface_fluxes._weno as weno

    config, params, registered_variables, _ = finalized_problem(reference, state_name, "periodic", False, True, 1.0)
    state = jnp.asarray(cases.conserved(cases.FLUX_STATES[state_name]()))
    if reference == "main":
        sweeps = [weno._weno_flux_x, weno._weno_flux_y, weno._weno_flux_z]
        fluxes = [sweep(state, params, config, registered_variables) for sweep in sweeps]
    else:
        fluxes = [weno._weno_flux(state, params, config, registered_variables, axis=axis) for axis in range(3)]
    return np.stack([np.asarray(flux) for flux in fluxes])


def main():
    """Evaluate the fluxes and the runs in 64-bit floats and store them with the commit of the library."""
    import astronomix
    from astronomix import time_integration

    reference = sys.argv[1]
    assert reference in ("main", "upstream")
    library = os.path.dirname(os.path.dirname(os.path.abspath(astronomix.__file__)))
    git = ["git", "-C", library]
    commit = subprocess.run(git + ["rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    changes = subprocess.run(
        git + ["status", "--porcelain", "astronomix"], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert not changes, f"the library has uncommitted changes:\n{changes}"
    print(f"{reference}: {library} at {commit} (jax {jax.__version__}, {jax.default_backend()})")
    results = {}
    with jax.enable_x64(True):
        for name in cases.FLUX_STATES:
            results[f"flux_{name}"] = interface_fluxes(reference, name)
        for name in cases.RUNS if reference == "main" else UPSTREAM_RUNS:
            config, params, registered_variables, state = finalized_problem(reference, *cases.RUNS[name])
            results[f"run_{name}"] = np.asarray(time_integration(state, config, params, registered_variables))
            print(f"{name}: {config.num_ghost_cells} ghost cells, finite {np.all(np.isfinite(results[f'run_{name}']))}")
    path = os.path.join(_HERE, "golden", f"shear_rule_{reference}.npz")
    np.savez_compressed(path, library_commit=np.array(commit), **results)
    print(f"wrote {path} ({os.path.getsize(path) / 1024:.1f} kB)")


if __name__ == "__main__":
    main()
