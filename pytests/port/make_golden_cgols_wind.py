"""
Write the golden results of the CGOLS wind (``_cgols_wind_cases.py``), computed with the FORK's library: the source
``_cgols_wind_source`` of every case at every time, the source of the fork's stage hook ``_time_integrator_sources``
(the finite-difference branch that carried the wind) and the local-box kernel on two device meshes of four CPU
devices (both checked here to equal the source bit for bit, and not stored), the time-step limit
``cgols_wind_time_step_limit``, and the host-side cluster tables (``draw_cluster_schedule``,
``cholla_cluster_schedule``, ``cluster_positions``). Float32, as the CGOLS runs.

It also stores full steps through ``time_integration`` with the wind on (``cases.STEP_CASES``, float64): VL2 with
the CGOLS finite-volume settings and FD LSRK4 without the positivity-preserving WENO, which pin where the stages
evaluate the source and over which stage time step. They are built with the old configuration API of the fork or
the new one of the port, whichever library is on the path.

Run with the fork's main checkout first on the path, on the CPU, without writing byte code into the checkout:

    JAX_PLATFORMS=cpu PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=/export/home/bschuber/astronomix \\
        python pytests/port/make_golden_cgols_wind.py

The results go to ``pytests/port/golden/cgols_wind.npz`` with the fork's commit; ``test_cgols_wind.py`` compares
the port with them. The evaluation functions below use only names that both libraries share, and the test calls
them with the port's library.
"""

# general
import os
import subprocess
import sys

# four CPU devices for the meshes, before JAX starts (the test session splits the CPU the same way)
if __name__ == "__main__":
    os.environ["XLA_FLAGS"] = " ".join(
        ["--xla_force_host_platform_device_count=4", os.environ.get("XLA_FLAGS", "")]
    ).strip()

# jax
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
from jax.sharding import Mesh, PartitionSpec  # noqa: E402

# numerics
import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _cgols_wind_cases as cases  # noqa: E402

GOLDEN_PATH = os.path.join(_HERE, "golden", "cgols_wind.npz")


def wind_params(schedule=None):
    """The wind parameters of the cases (schedule, central sphere, cluster table, smooth disk); ``schedule`` =
    (times, mass rates, energy rates) replaces the schedule of the cases."""
    from astronomix._modules._cgols_wind.cgols_wind_options import (
        CGOLSClusterParams,
        CGOLSSmoothDiskParams,
        CGOLSWindParams,
    )

    times, mass_rates, energy_rates = schedule or (
        cases.SCHEDULE_TIMES,
        cases.SCHEDULE_MASS_RATES,
        cases.SCHEDULE_ENERGY_RATES,
    )
    return CGOLSWindParams(
        injection_radius=cases.INJECTION_RADIUS,
        schedule_times=jnp.asarray(times),
        schedule_mass_rates=jnp.asarray(mass_rates),
        schedule_energy_rates=jnp.asarray(energy_rates),
        clusters=CGOLSClusterParams(
            cluster_radius=cases.CLUSTER_RADIUS,
            birth_times=jnp.asarray(cases.CLUSTER_BIRTH_TIMES),
            radii=jnp.asarray(cases.CLUSTER_RADII),
            azimuths=jnp.asarray(cases.CLUSTER_AZIMUTHS),
            heights=jnp.asarray(cases.CLUSTER_HEIGHTS),
            angular_velocities=jnp.asarray(cases.CLUSTER_ANGULAR_VELOCITIES),
            rate_fractions=jnp.asarray(cases.CLUSTER_RATE_FRACTIONS),
        ),
        smooth_disk=CGOLSSmoothDiskParams(
            radii=jnp.asarray(cases.DISK_RADII),
            surface_density=jnp.asarray(cases.DISK_SURFACE_DENSITY),
            circular_velocity=jnp.asarray(cases.DISK_CIRCULAR_VELOCITY),
            heights=jnp.asarray(cases.DISK_HEIGHTS),
            vertical_profile=jnp.asarray(cases.DISK_VERTICAL_PROFILE),
        ),
    )


def wind_options(name):
    """The ``CGOLSWindConfig`` of a case (the onset limit on)."""
    from astronomix._modules._cgols_wind.cgols_wind_options import CGOLSWindConfig

    geometry, overlap, momentum, kernel = cases.CASES[name]
    return CGOLSWindConfig(
        cgols_wind=True,
        timestep_limit=True,
        injection_geometry=geometry,
        cluster_overlap=overlap,
        cluster_momentum=momentum,
        cluster_kernel=kernel,
        cluster_box_cells=cases.CLUSTER_BOX_CELLS if kernel == cases.KERNEL_LOCAL_BOX else 0,
    )


def wind_config(name):
    """The (3D Cartesian, finite-difference) configuration of a case, with its grid spacing set."""
    from astronomix.option_classes.simulation_config import (
        SimulationConfig,
        StaticFloatVector,
        StaticIntVector,
    )

    return SimulationConfig(
        dimensionality=3,
        box_size=StaticFloatVector(*cases.BOX_SIZE),
        num_cells=StaticIntVector(*cases.NUM_CELLS),
        grid_spacing=cases.GRID_SPACING,
        cgols_wind_config=wind_options(name),
    )


def helper_data():
    """The padded helper data of the wind: ``r`` and the three cell-centre axes."""
    from astronomix.data_classes.simulation_helper_data import HelperData

    x, y, z = cases.padded_axes()
    return HelperData(
        cell_centers_x=jnp.asarray(x),
        cell_centers_y=jnp.asarray(y),
        cell_centers_z=jnp.asarray(z),
        r=jnp.asarray(cases.padded_radius()),
    )


def registered_variables(config):
    """The registry of the case's configuration, checked against the row layout of the cases' states."""
    from astronomix import get_registered_variables

    variables = get_registered_variables(config)
    assert variables.num_vars == 5
    assert (variables.density_index, variables.energy_index) == (0, 4)
    assert tuple(variables.momentum_index) == (1, 2, 3)
    return variables


def evaluate_source(name, time):
    """The fork's/port's ``_cgols_wind_source`` of case ``name`` at ``time`` (float32 array)."""
    from astronomix._modules._cgols_wind._cgols_wind import _cgols_wind_source

    config = wind_config(name)
    return np.asarray(
        _cgols_wind_source(
            wind_params(),
            jnp.asarray(cases.conserved_state()),
            jnp.asarray(cases.DT),
            jnp.asarray(time),
            config,
            helper_data(),
            registered_variables(config),
        )
    )


def evaluate_limit(name, time):
    """The fork's/port's ``cgols_wind_time_step_limit`` of case ``name`` at ``time`` (float32 scalar)."""
    from astronomix._modules._cgols_wind._cgols_wind import cgols_wind_time_step_limit

    config = wind_config(name)
    return np.asarray(
        cgols_wind_time_step_limit(
            wind_params(),
            jnp.asarray(cases.primitive_state()),
            jnp.asarray(time),
            cases.C_CFL,
            cases.GAMMA,
            config,
            helper_data(),
            registered_variables(config),
        )
    )


def mesh_and_spec(split):
    """A mesh of four devices over the spatial axes of ``cases.MESH_SPLITS[split]`` and the state's spec."""
    shape = cases.MESH_SPLITS[split]
    names = [axis for axis, count in zip(("x", "y", "z"), shape) if count > 1]
    devices = np.asarray(jax.devices()[:4]).reshape([count for count in shape if count > 1])
    mesh = Mesh(devices, tuple(names))
    spec = PartitionSpec(None, *(axis if count > 1 else None for axis, count in zip(("x", "y", "z"), shape)))
    return mesh, spec


def evaluate_source_on_mesh(name, time, split, mesh_context):
    """``evaluate_source`` inside the library's ``pallas_mesh_context`` of a four-device mesh.

    The jit caches are cleared before and after: the cache of the jitted source does not know the mesh context,
    so a trace of the same inputs without a mesh would be reused (and the other way round)."""
    mesh, spec = mesh_and_spec(split)
    jax.clear_caches()
    try:
        with mesh_context(mesh, spec):
            return evaluate_source(name, time)
    finally:
        jax.clear_caches()


def placement_tables():
    """The host-side cluster tables of ``cases.PLACEMENT_SETTINGS`` and the living clusters at every case time."""
    from astronomix._modules._cgols_wind.cluster_placement import (
        ClusterPlacementSettings,
        cholla_cluster_schedule,
        cluster_positions,
        draw_cluster_schedule,
    )

    tables = {}
    for label, settings in cases.PLACEMENT_SETTINGS.items():
        settings = ClusterPlacementSettings(**settings)
        draws = {"static": None, "corotating": cases.corotation}
        for motion, angular_velocity in draws.items():
            if label == "cholla":
                clusters = cholla_cluster_schedule(settings, angular_velocity)
                assert clusters is not None, "the C library is not glibc"
            else:
                clusters = draw_cluster_schedule(settings, angular_velocity)
            prefix = f"placement/{label}/{motion}"
            tables[f"{prefix}/cluster_radius"] = np.asarray(clusters.cluster_radius)
            for field in ("birth_times", "radii", "azimuths", "heights", "angular_velocities", "rate_fractions"):
                tables[f"{prefix}/{field}"] = np.asarray(getattr(clusters, field))
            for time in cases.TIMES + (0.31, 0.74):
                xyz, shares = cluster_positions(clusters, time)
                tables[f"{prefix}/positions@{time}"] = np.asarray(xyz)
                tables[f"{prefix}/shares@{time}"] = np.asarray(shares)
    return tables


def _step_scheme_options(scheme):
    """The scheme options of a full step, in the configuration API of the library on the path."""
    import astronomix.option_classes.simulation_config as options

    is_port = hasattr(options, "FDSolverConfig")
    if scheme == "fd":
        positivity = options.PositivityConfig()
        if is_port:
            solver = options.FDSolverConfig(
                time_integrator=options.LSRK4, weno_z=True, weno_positivity_preserving=False
            )
            return dict(solver_mode=options.FINITE_DIFFERENCE, solver_config=solver, positivity_config=positivity)
        return dict(
            solver_mode=options.FINITE_DIFFERENCE,
            time_integrator=options.RK4_LSRK,
            weno_z=True,
            weno_positivity_preserving=False,
            positivity_config=positivity,
        )
    positivity = options.PositivityConfig(per_step_mode=options.POSITIVITY_HARD_FLOOR)
    if is_port:
        solver = options.FVSolverConfig(
            time_integrator=options.VL2, riemann_solver=options.HLLC, first_order_flux_correction=True
        )
        return dict(solver_mode=options.FINITE_VOLUME, solver_config=solver, positivity_config=positivity)
    return dict(
        solver_mode=options.FINITE_VOLUME,
        time_integrator=options.VL2,
        riemann_solver=options.HLLC,
        first_order_flux_correction=True,
        positivity_config=positivity,
    )


def run_step(name):
    """
    The final primitive state of the full-step case ``name`` (``cases.STEP_CASES``): one fixed step, or adaptive
    steps with the onset limit over ``cases.STEP_ADAPTIVE_DURATION``. Call with 64-bit floats enabled.
    """
    import astronomix.option_classes.simulation_config as options
    from astronomix import construct_primitive_state, finalize_config, get_registered_variables, time_integration
    from astronomix.option_classes.simulation_params import SimulationParams

    scheme, wind, fixed, gravity = cases.STEP_CASES[name]
    open_axis = options.BoundarySettings1D(left_boundary=options.OPEN_BOUNDARY, right_boundary=options.OPEN_BOUNDARY)
    config = options.SimulationConfig(
        dimensionality=3,
        box_size=options.StaticFloatVector(*cases.STEP_BOX_SIZE),
        num_cells=options.StaticIntVector(*cases.STEP_NUM_CELLS),
        backend_config=options.BackendConfig(backend=options.NATIVE_JAX),
        boundary_settings=options.BoundarySettings(open_axis, open_axis, open_axis),
        gravity_config=(
            options.GravityConfig(
                self_gravity=False, self_gravity_version=options.SIMPLE_SOURCE, external_potential=True
            )
            if gravity
            else options.GravityConfig()
        ),
        cgols_wind_config=wind_options(wind),
        fixed_timestep=fixed,
        num_timesteps=1,
        **_step_scheme_options(scheme),
    )
    fields, potential = cases.step_fields()
    duration = cases.STEP_FIXED_DT if fixed else cases.STEP_ADAPTIVE_DURATION
    params = SimulationParams(
        t_start=cases.STEP_T_START,
        # a fixed step is t_end / num_timesteps, clamped to the end time: here STEP_FIXED_DT
        t_end=cases.STEP_T_START + duration,
        gamma=cases.GAMMA,
        C_cfl=cases.C_CFL,
        minimum_density=cases.STEP_MINIMUM_DENSITY,
        minimum_pressure=cases.STEP_MINIMUM_PRESSURE,
        cgols_wind_params=wind_params(
            (cases.STEP_SCHEDULE_TIMES, cases.STEP_SCHEDULE_MASS_RATES, cases.STEP_SCHEDULE_ENERGY_RATES)
        ),
    )
    if gravity:
        params = params._replace(gravitational_potential=jnp.asarray(potential))
    variables = get_registered_variables(config)
    state = construct_primitive_state(
        config=config, registered_variables=variables, **{key: jnp.asarray(value) for key, value in fields.items()}
    )
    config = finalize_config(config, state.shape)
    final = np.asarray(time_integration(state, config, params, variables))
    assert final.dtype == np.float64 and np.all(np.isfinite(final)), name
    return final


def _fork_stage_hook(name, time):
    """The source of the fork's finite-difference stage hook ``_time_integrator_sources`` (only the wind is on)."""
    from astronomix._modules._time_integrator_sources import _time_integrator_sources
    from astronomix.option_classes.simulation_params import SimulationParams

    config = wind_config(name)
    params = SimulationParams(gamma=cases.GAMMA, C_cfl=cases.C_CFL, cgols_wind_params=wind_params())
    hook = jax.jit(_time_integrator_sources, static_argnames=["config", "registered_variables"])
    return np.asarray(
        hook(
            jnp.asarray(cases.conserved_state()),
            None,
            None,
            jnp.asarray(cases.DT),
            cases.GAMMA,
            config=config,
            params=params,
            helper_data=helper_data(),
            registered_variables=registered_variables(config),
            current_time=jnp.asarray(time),
        )
    )


def main():
    """Evaluate every case with the fork's library and store the results with the fork's commit."""
    import astronomix
    from astronomix._pallas_helpers import pallas_mesh_context

    library = os.path.dirname(os.path.dirname(os.path.abspath(astronomix.__file__)))
    commit = subprocess.run(
        ["git", "-C", library, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    status = subprocess.run(
        ["git", "--no-optional-locks", "-C", library, "status", "--porcelain", "--", "astronomix"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    print(f"fork library: {library} at {commit}{' (library modified!)' if status else ''}")
    assert len(jax.devices()) >= 4, "four CPU devices are needed for the meshes"

    # The source of every case and time. The fork's stage hook and the local-box kernel on the meshes give the
    # same arrays bit for bit; that is checked here, and only the source is stored.
    results = {}
    for name in cases.CASES:
        for time in cases.TIMES:
            source = evaluate_source(name, time)
            assert np.array_equal(_fork_stage_hook(name, time), source), (name, time)
            if cases.CASES[name][3] == cases.KERNEL_LOCAL_BOX:
                for split in cases.MESH_SPLITS:
                    assert np.array_equal(
                        evaluate_source_on_mesh(name, time, split, pallas_mesh_context), source
                    ), (name, time, split)
            results[f"source/{name}@{time}"] = source
            results[f"limit/{name}@{time}"] = evaluate_limit(name, time)
        print(f"{name}: done (stage hook = source; local box: mesh = one device, bit for bit)")
    results.update(placement_tables())
    with jax.enable_x64(True):
        for name in cases.STEP_CASES:
            results[f"step/{name}"] = run_step(name)
            print(f"step {name}: done")

    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    np.savez_compressed(GOLDEN_PATH, fork_commit=np.array(commit), **results)
    print(f"wrote {GOLDEN_PATH} ({os.path.getsize(GOLDEN_PATH) / 1024:.1f} kB, {len(results)} arrays)")


if __name__ == "__main__":
    main()
