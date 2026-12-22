"""
A sharded disk-checkpointed run (``snapshot_storage_mode=TO_DISK``) restarted from a checkpoint equals the
uninterrupted sharded run bit for bit (``port/PORT_SPEC.md``, decision D8, task F5).

The segment program, the sharding of its inputs and the restored state are the same in both runs. What can differ are
the segment ends: the driver recomputes the grid ``t_start + (t_end - t_start) * k / n`` from the restart time, and
that misses the grid of the uninterrupted run by rounding in some segments (more often on a device mesh in float32,
where ``t_start`` is rounded first). The caller therefore hands on the segment ends of the uninterrupted run
(``use_specific_snapshot_timepoints`` with ``params.snapshot_timepoints``), as ``cgols.py`` does.

* ``test_sharded_restart_equals_the_uninterrupted_run``: finite differences and VL2, float32 and float64, four CPU
  devices split (1, 2, 2, 1) and (1, 4, 1, 1), on an end time for which the recomputed grid is off by rounding: every
  later checkpoint (state, time, step count) and the final state are identical.
* ``test_explicit_segment_ends``: a run ends its segments at the given times; a wrong number of them raises.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/port/test_sharded_restart.py
"""

# general
import shutil

# testing
import pytest

# jax
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# numerics
import numpy as np

# astronomix constants
from astronomix import (
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    HLLC,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    TO_DISK,
    VL2,
)

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    FVSolverConfig,
    SimulationConfig,
    SimulationParams,
)

# astronomix functions
from astronomix import (
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    restart_from_latest_checkpoint,
    time_integration,
)
from astronomix._snapshotting._orbax_storage import load_loop_checkpoint

NUM_CELLS = 16
#: With these the end of segment 3 recomputed from the restart time is off by rounding, on a mesh in either precision.
T_END, NUM_SEGMENTS, RESTART_STEP = 0.05, 5, 2

SOLVERS = {
    "fd": (FINITE_DIFFERENCE, FDSolverConfig()),
    "vl2": (FINITE_VOLUME, FVSolverConfig(time_integrator=VL2, riemann_solver=HLLC)),
}


def _setup(directory, solver, num_segments=NUM_SEGMENTS):
    """Configuration, parameters, registered variables and the initial state of a smooth 3D flow, open boundaries."""
    solver_mode, solver_config = SOLVERS[solver]
    boundary = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
    config = SimulationConfig(
        solver_mode=solver_mode,
        solver_config=solver_config,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        dimensionality=3,
        box_size=1.0,
        num_cells=NUM_CELLS,
        progress_bar=False,
        boundary_settings=BoundarySettings(boundary, boundary, boundary),
        snapshot_storage_mode=TO_DISK,
        snapshot_storage_path=str(directory),
        num_snapshots=num_segments,
        donate_state=True,
    )
    registered_variables = get_registered_variables(config)
    centres = (jnp.arange(NUM_CELLS) + 0.5) / NUM_CELLS
    x, y, z = jnp.meshgrid(centres, centres, centres, indexing="ij")
    two_pi = 2.0 * jnp.pi
    state = construct_primitive_state(
        config,
        registered_variables,
        density=1.0 + 0.3 * jnp.sin(two_pi * x) * jnp.cos(two_pi * y) + 0.1 * jnp.cos(two_pi * z),
        velocity_x=0.4 * jnp.sin(two_pi * y) * jnp.cos(two_pi * z),
        velocity_y=0.3 * jnp.cos(two_pi * x) + 0.1 * jnp.sin(two_pi * z),
        velocity_z=0.2 * jnp.sin(two_pi * (x + y)),
        gas_pressure=1.0 + 0.2 * jnp.cos(two_pi * x) * jnp.sin(two_pi * z),
    )
    config = finalize_config(config, state.shape)
    return config, SimulationParams(t_end=T_END, C_cfl=0.4), registered_variables, state


def _segment_grid(t_start, t_end, num_segments):
    """The segment times of the TO_DISK driver on a mesh: from ``t_start`` and ``t_end`` in the default precision."""
    t_start, t_end = float(jnp.asarray(t_start)), float(jnp.asarray(t_end))
    return [t_start + (t_end - t_start) * k / num_segments for k in range(num_segments + 1)]


@pytest.mark.devices(4)
@pytest.mark.parametrize("split", [(1, 2, 2, 1), (1, 4, 1, 1)], ids=["2x2", "4x1"])
@pytest.mark.parametrize("x64", [False, True], ids=["float32", "float64"])
@pytest.mark.parametrize("solver", list(SOLVERS))
def test_sharded_restart_equals_the_uninterrupted_run(tmp_path, solver, x64, split):
    with jax.enable_x64(x64):
        names = ("variable", "x", "y", "z")
        mesh = jax.make_mesh(split, names, axis_types=(AxisType.Auto,) * 4, devices=jax.devices()[:4])
        sharding = NamedSharding(mesh, PartitionSpec(*names))
        config, params, registered_variables, state = _setup(tmp_path / "A", solver)
        assert state.dtype == (jnp.float64 if x64 else jnp.float32)

        times = _segment_grid(0.0, T_END, NUM_SEGMENTS)
        recomputed = _segment_grid(times[RESTART_STEP], T_END, NUM_SEGMENTS - RESTART_STEP)
        # the case the explicit segment ends are for
        assert np.any(np.asarray(recomputed, state.dtype) != np.asarray(times[RESTART_STEP:], state.dtype))

        final = np.asarray(
            time_integration(jax.device_put(state, sharding), config, params, registered_variables, sharding=sharding)
        )

        shutil.copytree(tmp_path / "A" / str(RESTART_STEP), tmp_path / "B" / str(RESTART_STEP))
        state, params, restart_state = restart_from_latest_checkpoint(tmp_path / "B", params, sharding=sharding)
        params = params._replace(t_start=times[RESTART_STEP], snapshot_timepoints=np.array(times[RESTART_STEP + 1:]))
        config = config._replace(
            snapshot_storage_path=str(tmp_path / "B"),
            num_snapshots=NUM_SEGMENTS - RESTART_STEP,
            use_specific_snapshot_timepoints=True,
        )
        restarted = time_integration(
            state, config, params, registered_variables, sharding=sharding, restart_state=restart_state
        )

        steps_before = int(load_loop_checkpoint(tmp_path / "A", RESTART_STEP, sharding=sharding).num_iterations)
        for step in range(RESTART_STEP + 1, NUM_SEGMENTS + 1):
            expected = load_loop_checkpoint(tmp_path / "A", step, sharding=sharding)
            checkpoint = load_loop_checkpoint(tmp_path / "B", step, sharding=sharding)
            assert float(checkpoint.time) == float(expected.time)
            assert int(checkpoint.num_iterations) + steps_before == int(expected.num_iterations)
            np.testing.assert_array_equal(
                np.asarray(checkpoint.primitive_state), np.asarray(expected.primitive_state)
            )
        np.testing.assert_array_equal(np.asarray(restarted), final)


def test_explicit_segment_ends(tmp_path):
    """Segments end at ``snapshot_timepoints`` (here uneven); their number must be ``num_snapshots``."""
    ends = (0.0078125, 0.03125)
    config, params, registered_variables, state = _setup(tmp_path / "A", "vl2", num_segments=len(ends))
    config = config._replace(use_specific_snapshot_timepoints=True, donate_state=False)
    time_integration(state, config, params._replace(snapshot_timepoints=np.array(ends)), registered_variables)
    times = [float(load_loop_checkpoint(tmp_path / "A", step).time) for step in (1, 2)]
    np.testing.assert_allclose(times, ends, rtol=2e-7)  # the float32 clock can end one unit in the last place later

    with pytest.raises(ValueError, match="1 snapshot_timepoints for num_snapshots = 2"):
        time_integration(state, config, params._replace(snapshot_timepoints=np.array(ends[:1])), registered_variables)
