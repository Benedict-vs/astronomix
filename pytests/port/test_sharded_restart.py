"""
A disk-checkpointed run (``snapshot_storage_mode=TO_DISK``), sharded or not, restarted from a checkpoint equals the
uninterrupted run bit for bit (``port/PORT_SPEC.md``, decision D8, task F5).

The segment program, the sharding of its inputs and the restored state are the same in both runs. What can differ are
the segment ends: the driver recomputes the grid ``t_start + (t_end - t_start) * k / n`` from the restart time, and
that misses the grid of the uninterrupted run by rounding in some segments (more often on a device mesh in float32,
where ``t_start`` is rounded first). The caller therefore hands on the segment ends of the uninterrupted run
(``use_specific_snapshot_timepoints`` with ``params.snapshot_timepoints``), as ``cgols.py`` does.

* ``test_restart_equals_the_uninterrupted_run``: finite differences and VL2, float32 and float64 on four CPU devices
  split (1, 2, 2, 1) and (1, 4, 1, 1), float64 on one device, on an end time for which the recomputed grid is off by
  rounding: every later checkpoint (state, time, step count) and the final state are identical.
* ``test_explicit_segment_ends``: a run ends its segments at the given times.
* ``test_invalid_segment_ends_raise``: a wrong number of times, times that do not increase strictly from ``t_start``,
  and a last time other than ``t_end`` raise, among them the default ``snapshot_timepoints``.
* ``test_without_the_option_the_points_are_not_read``: the option off, whatever the points: the grid of the driver, and
  the same segments as with the option on and that grid as the points.
* ``test_cgols_restart_hands_on_the_ends_of_the_uninterrupted_run``: the segments the library integrates after the
  restart code of ``cgols.py`` against those of the uninterrupted run, for production and other frame grids and restart
  steps over the whole run, on one device and a mesh, float32 and float64. The driver is imported, but nothing is
  integrated.

    JAX_PLATFORMS=cpu python -m pytest -m "" pytests/port/test_sharded_restart.py
"""

# general
import os
import shutil
import subprocess
import sys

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
#: With these the end of segment 3 recomputed from the restart time is off by rounding, on a mesh in either precision
#: and on one device in float64.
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
    """The segment times of the TO_DISK driver on a mesh, and in float64 also on one device: from ``t_start`` and
    ``t_end`` in the default precision."""
    t_start, t_end = float(jnp.asarray(t_start)), float(jnp.asarray(t_end))
    return [t_start + (t_end - t_start) * k / num_segments for k in range(num_segments + 1)]


@pytest.mark.parametrize(
    "x64, split",
    [
        pytest.param(False, (1, 2, 2, 1), marks=pytest.mark.devices(4), id="float32-2x2"),
        pytest.param(False, (1, 4, 1, 1), marks=pytest.mark.devices(4), id="float32-4x1"),
        pytest.param(True, (1, 2, 2, 1), marks=pytest.mark.devices(4), id="float64-2x2"),
        pytest.param(True, (1, 4, 1, 1), marks=pytest.mark.devices(4), id="float64-4x1"),
        pytest.param(True, None, id="float64-one_device"),
    ],
)
@pytest.mark.parametrize("solver", list(SOLVERS))
def test_restart_equals_the_uninterrupted_run(tmp_path, solver, x64, split):
    with jax.enable_x64(x64):
        sharding = None
        if split is not None:
            names = ("variable", "x", "y", "z")
            mesh = jax.make_mesh(split, names, axis_types=(AxisType.Auto,) * 4, devices=jax.devices()[:4])
            sharding = NamedSharding(mesh, PartitionSpec(*names))
        config, params, registered_variables, state = _setup(tmp_path / "A", solver)
        assert state.dtype == (jnp.float64 if x64 else jnp.float32)

        times = _segment_grid(0.0, T_END, NUM_SEGMENTS)
        recomputed = _segment_grid(times[RESTART_STEP], T_END, NUM_SEGMENTS - RESTART_STEP)
        # the case the explicit segment ends are for
        assert np.any(np.asarray(recomputed, state.dtype) != np.asarray(times[RESTART_STEP:], state.dtype))

        if sharding is not None:
            state = jax.device_put(state, sharding)
        final = np.asarray(time_integration(state, config, params, registered_variables, sharding=sharding))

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
    """Segments end at ``snapshot_timepoints`` (here uneven)."""
    ends = (0.0078125, T_END)
    config, params, registered_variables, state = _setup(tmp_path / "A", "vl2", num_segments=len(ends))
    config = config._replace(use_specific_snapshot_timepoints=True)
    time_integration(state, config, params._replace(snapshot_timepoints=np.array(ends)), registered_variables)
    times = [float(load_loop_checkpoint(tmp_path / "A", step).time) for step in (1, 2)]
    np.testing.assert_allclose(times, ends, rtol=2e-7)  # the float32 clock can end one unit in the last place later


NOT_A_GRID = "must increase strictly from t_start"


@pytest.mark.parametrize(
    "points, num_segments, message",
    [
        ([T_END], 2, "1 snapshot_timepoints for num_snapshots = 2"),
        (None, 2, "1 snapshot_timepoints for num_snapshots = 2"),
        (None, 1, NOT_A_GRID),
        ([0.0, T_END], 2, NOT_A_GRID),
        ([0.04, 0.02, T_END], 3, NOT_A_GRID),
        ([0.02, 0.02, T_END], 3, NOT_A_GRID),
        ([0.02, 0.02 + 1e-12, T_END], 3, NOT_A_GRID),
        ([0.02, float("nan")], 2, NOT_A_GRID),
        ([0.02, 0.04], 2, NOT_A_GRID),
        ([0.02, 0.06], 2, NOT_A_GRID),
    ],
    ids=["too_few", "default", "default_one_segment", "starts_at_t_start", "decreasing", "repeated",
         "equal_in_float32", "nan", "ends_early", "ends_late"],
)
def test_invalid_segment_ends_raise(tmp_path, points, num_segments, message):
    """Points that are not ``num_snapshots`` segment ends up to ``t_end`` raise (``None``: the default points)."""
    config, params, registered_variables, state = _setup(tmp_path / "A", "vl2", num_segments=num_segments)
    config = config._replace(use_specific_snapshot_timepoints=True)
    if points is not None:
        params = params._replace(snapshot_timepoints=np.array(points))
    with pytest.raises(ValueError, match=message):
        time_integration(state, config, params, registered_variables)
    assert not (tmp_path / "A").exists()


def test_without_the_option_the_points_are_not_read(tmp_path):
    """The option off with points that would be refused, and the option on with the driver's own grid as the points,
    both give the checkpoints of the run without either, bit for bit."""
    grid = [T_END * k / NUM_SEGMENTS for k in range(1, NUM_SEGMENTS + 1)]
    runs = {"default": (False, None), "refused_points": (False, [0.04, 0.02]), "grid": (True, grid)}
    checkpoints = {}
    for name, (option, points) in runs.items():
        config, params, registered_variables, state = _setup(tmp_path / name, "vl2")
        config = config._replace(use_specific_snapshot_timepoints=option)
        if points is not None:
            params = params._replace(snapshot_timepoints=np.array(points))
        time_integration(state, config, params, registered_variables)
        checkpoints[name] = [load_loop_checkpoint(tmp_path / name, step + 1) for step in range(NUM_SEGMENTS)]
    np.testing.assert_allclose([float(checkpoint.time) for checkpoint in checkpoints["default"]], grid, rtol=2e-7)
    for name in ("refused_points", "grid"):
        for checkpoint, expected in zip(checkpoints[name], checkpoints["default"], strict=True):
            assert float(checkpoint.time) == float(expected.time)
            assert int(checkpoint.num_iterations) == int(expected.num_iterations)
            np.testing.assert_array_equal(checkpoint.primitive_state, expected.primitive_state)


_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_CGOLS = os.path.join(_REPO, "pytests", "self_gravity", "cgols")

#: Imports the driver and records the (start, end) of every segment that the TO_DISK driver of the library hands to its
#: segment program, for the uninterrupted run and for each restart through the driver's ``_resume_on_frame_grid``. The
#: segment program and the checkpoints are replaced by stand-ins. Prints the restarts that differ and those for which
#: a grid recomputed from the restart time would have differed.
_CHILD = """
import sys
from contextlib import nullcontext
from types import SimpleNamespace

sys.path.insert(0, sys.argv[1])
import cgols
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import AxisType, NamedSharding, PartitionSpec
from astronomix import TO_DISK, FDSolverConfig, SimulationConfig, SimulationParams
from astronomix._snapshotting import _orbax_storage

library = sys.modules["astronomix.time_stepping.time_integration"]
segments = []

def record_segment(state, config, params, registered_variables, helper_data, driving_state):
    return (params.t_start, params.t_end), state, driving_state, 0

library._run_segment = record_segment
library.gc = SimpleNamespace(collect=lambda: None)
_orbax_storage.latest_step = lambda directory: None
_orbax_storage.loop_checkpointer = lambda directory: nullcontext()
_orbax_storage.save_loop_checkpoint = lambda writer, time, **rest: segments.append(tuple(map(np.asarray, time)))
cgols.rprint = lambda *args, **options: None

def integrate(state, config, params, sharding):
    segments.clear()
    params = library._place_params_on_mesh(params, sharding, config)  # as time_integration
    library._time_integration_to_disk(state, config, params, None, None, None, sharding, None)
    return list(segments)

full = float(cgols.END_TIME.to(cgols.code_units.code_time).value) / cgols.END_TIME_FRACTION  # 75 Myr
grids = [(full, 60), (full * 0.5333333333333333, 32), (full * 0.1, 5), (0.05, 5), (0.7, 11)]
for x64 in (False, True):
    for split in (None, (1, 2, 2, 1)):
        with jax.enable_x64(x64):
            sharding = None
            state = jnp.zeros((1, 2, 2, 2))
            if split is not None:
                names = ("variable", "x", "y", "z")
                mesh = jax.make_mesh(split, names, axis_types=(AxisType.Auto,) * 4)
                sharding = NamedSharding(mesh, PartitionSpec(*names))
                state = jax.device_put(state, sharding)
            wrong, recomputed_wrong, restarts = [], 0, 0
            for t_end, num_frames in grids:
                cgols.NUM_SNAPSHOTS = num_frames
                config = SimulationConfig(
                    solver_config=FDSolverConfig(),
                    snapshot_storage_mode=TO_DISK,
                    snapshot_storage_path="unused",
                    num_snapshots=num_frames,
                )
                whole = integrate(state, config, SimulationParams(t_end=t_end), sharding)
                assert len(whole) == num_frames
                for step in range(1, num_frames, 1 + num_frames // 10):
                    # the checkpoint's time: the end of the segment, or one unit later (the float32 clock)
                    time = whole[step - 1][1]
                    time = np.nextafter(time, time.dtype.type(np.inf)) if step % 2 else time
                    resumed = cgols._resume_on_frame_grid(
                        config, SimulationParams(t_end=t_end, t_start=time), sharding, state.dtype
                    )
                    restarts += 1
                    if integrate(state, *resumed, sharding) != whole[step:]:
                        wrong.append((t_end, num_frames, step))
                    recomputed = resumed[0]._replace(use_specific_snapshot_timepoints=False)
                    recomputed_wrong += integrate(state, recomputed, resumed[1], sharding) != whole[step:]
            print("RESULT", "float64" if x64 else "float32", "mesh" if split else "one_device",
                  restarts, recomputed_wrong, wrong)
"""


def test_cgols_restart_hands_on_the_ends_of_the_uninterrupted_run(tmp_path):
    """A restart of ``cgols.py`` integrates the remaining segments of the uninterrupted run, to the last bit."""
    os.symlink(os.path.join(_CGOLS, "cgols.py"), tmp_path / "cgols.py")
    environment = {
        name: value for name, value in os.environ.items() if not name.startswith(("CGOLS_", "SLURM_", "ASTRONOMIX_"))
    }
    environment.update(
        JAX_PLATFORMS="cpu",
        CUDA_VISIBLE_DEVICES="",
        XLA_FLAGS="--xla_force_host_platform_device_count=4",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join([_REPO, os.path.join(_CGOLS, "gpuq", "autocvd_shim")]),
        CGOLS_PALLAS_INTERPRET="1",
        CGOLS_DISTRIBUTED="0",
        CGOLS_DIM="32",
        CGOLS_SHARD_SPLIT="(1, 2, 2, 1)",
        CGOLS_RUN_TAG="_portrestartgrid",
    )
    process = subprocess.run(
        [sys.executable, "-c", _CHILD, str(tmp_path)],
        env=environment,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert process.returncode == 0, process.stderr[-2000:]
    results = [line.split(maxsplit=5)[1:] for line in process.stdout.splitlines() if line.startswith("RESULT")]
    assert len(results) == 4
    for precision, devices, restarts, recomputed_wrong, wrong in results:
        assert wrong == "[]", f"{precision}, {devices}: other segments than the uninterrupted run at {wrong}"
        # the grids are ones where it matters (float32 on one device rounds the difference away)
        assert int(recomputed_wrong) > 0 or (precision, devices) == ("float32", "one_device")
