"""
The disk-checkpointing driver (``snapshot_storage_mode=TO_DISK``) with the snapshot callable and donation
(``port/PORT_SPEC.md``, decision D8, F19), upstream's code since ``69038f62``. Upstream's
``pytests/hydrodynamics/test_to_disk_snapshots.py`` checks the frame times, the resumed run, donation and a sharded run;
this file pins what our CGOLS driver relies on beyond that: the order checkpoint -> callable, the ghost cells of the
frames, frames equal under donation, a cold start into a directory with checkpoints, jitted frames, the dual energy.

* With ``activate_snapshot_callback`` the user callable is called with the padded state at ``t_start`` (cold start
  only) and at every segment end, each time after that segment's checkpoint has been written: ``num_snapshots + 1``
  calls on a cold start, ``num_snapshots`` on a restart, at the snapshot times. The interior of each state it gets
  equals the checkpoint of that time (with the dual energy the frame's ``g`` row is seeded again as ``p / (gamma -
  1)``, as the next segment does on entry, and can differ from the checkpointed ``g`` by rounding; every other row is
  identical), its ghost cells are those the next segment starts from. A cold start into a directory that already
  holds checkpoints continues their step numbering and emits no frame at ``t_start``.
* With ``donate_state`` every segment donates its input state: the run gives the same result bit for bit, and the
  caller's input array is consumed.

A 3D finite-difference hydro run on 16^3 cells with open boundaries in 4 segments, on one device and split over four
CPU devices. The two-process versions of these checks are in ``pytests/parallel/test_orbax_round_trip.py``.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_to_disk_driver.py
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
    FORWARDS,
    NATIVE_JAX,
    OPEN_BOUNDARY,
    TO_DISK,
)

# astronomix containers
from astronomix import (
    BackendConfig,
    BoundarySettings,
    FDSolverConfig,
    BoundarySettings1D,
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
from astronomix.time_stepping._utils import _unpad

NUM_CELLS = 16
NUM_SEGMENTS = 4
RESTART_STEP = 2
T_END = 0.0625
TIMES = [T_END * k / NUM_SEGMENTS for k in range(NUM_SEGMENTS + 1)]
#: one device, and the state split over four CPU devices
SPLITS = [False, pytest.param(True, marks=pytest.mark.devices(4))]


def _setup(directory, donate_state=False, callback=False, dual_energy=False):
    """Configuration, parameters, registered variables and the initial state of a smooth 3D flow."""
    boundary = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
    config = SimulationConfig(
        solver_config=FDSolverConfig(dual_energy=dual_energy),
        solver_mode=FINITE_DIFFERENCE,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        dimensionality=3,
        box_size=1.0,
        num_cells=NUM_CELLS,
        differentiation_mode=FORWARDS,
        progress_bar=False,
        boundary_settings=BoundarySettings(boundary, boundary, boundary),
        snapshot_storage_mode=TO_DISK,
        snapshot_storage_path=str(directory),
        num_snapshots=NUM_SEGMENTS,
        activate_snapshot_callback=callback,
        donate_state=donate_state,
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
    params = SimulationParams(t_end=T_END, C_cfl=0.8)
    return config, params, registered_variables, state


def _state_sharding():
    """The state split over four CPU devices, two along x and two along y."""
    mesh = jax.make_mesh((1, 2, 2, 1), ("variable", "x", "y", "z"), axis_types=(AxisType.Auto,) * 4,
                         devices=jax.devices()[:4])
    return NamedSharding(mesh, PartitionSpec("variable", "x", "y", "z"))


class _FrameRecorder:
    """
    The snapshot callable of the tests: hands the time and the whole (small) padded state to the host and records
    them together with the checkpoint steps that exist in the checkpoint directory at the time of the call.
    """

    def __init__(self, directory):
        self.directory = directory
        self.frames = []  # (time, padded state, sorted list of the checkpoint steps on disk)

    def _record(self, time, state):
        steps = []
        if self.directory.exists():
            steps = sorted(int(p.name) for p in self.directory.iterdir() if p.name.isdigit())
        self.frames.append((float(time), np.array(state), steps))

    def __call__(self, time, state, registered_variables):
        jax.debug.callback(self._record, time, state)


def _run(directory, donate_state=False, sharding=None, recorder=None, dual_energy=False):
    """A cold-start run into ``directory``; returns the final state, the configuration and the parameters."""
    config, params, registered_variables, state = _setup(
        directory, donate_state, callback=recorder is not None, dual_energy=dual_energy
    )
    if sharding is not None:
        state = jax.device_put(state, sharding)
    final = time_integration(state, config, params, registered_variables, snapshot_callable=recorder,
                             sharding=sharding)
    return np.asarray(final), state, config, params, registered_variables


@pytest.mark.parametrize("split", SPLITS, ids=["1-device", "4-devices"])
def test_callable_after_each_checkpoint_on_a_cold_start_and_a_restart(tmp_path, split):
    sharding = _state_sharding() if split else None
    directory = tmp_path / "A"
    recorder = _FrameRecorder(directory)
    final, initial_state, config, params, registered_variables = _run(directory, sharding=sharding, recorder=recorder)

    # cold start: one frame at t_start before any checkpoint, then one per segment once its checkpoint exists
    assert [time for time, _, _ in recorder.frames] == TIMES
    assert [steps for _, _, steps in recorder.frames] == [list(range(1, k + 1)) for k in range(NUM_SEGMENTS + 1)]

    # the padded states: their interior is the initial state, then the checkpoint of the time
    padded_shape = (initial_state.shape[0],) + tuple(n + 2 * config.num_ghost_cells for n in initial_state.shape[1:])
    for k, (_, frame, _) in enumerate(recorder.frames):
        assert frame.shape == padded_shape
        interior = np.asarray(_unpad(jnp.asarray(frame), config))
        expected = (
            np.asarray(initial_state) if k == 0
            else np.asarray(load_loop_checkpoint(directory, k, sharding=sharding).primitive_state)
        )
        np.testing.assert_array_equal(interior, expected)
        # the ghost cells are the boundary fill of the interior (open: copies of the edge cells)
        g = config.num_ghost_cells
        np.testing.assert_array_equal(frame[:, :g, g:-g, g:-g], np.repeat(frame[:, g:g + 1, g:-g, g:-g], g, axis=1))
    np.testing.assert_array_equal(np.asarray(_unpad(jnp.asarray(recorder.frames[-1][1]), config)), final)

    # restart from the checkpoint of segment 2 in a copy of the directory: one frame per remaining segment, no frame
    # at the restart time, the same states as in the uninterrupted run
    restart_directory = tmp_path / "B"
    restart_directory.mkdir()
    for step in range(1, RESTART_STEP + 1):
        shutil.copytree(directory / str(step), restart_directory / str(step))
    state, restart_params, restart_state = restart_from_latest_checkpoint(restart_directory, params, sharding=sharding)
    restart_config = config._replace(
        snapshot_storage_path=str(restart_directory), num_snapshots=NUM_SEGMENTS - RESTART_STEP
    )
    restart_recorder = _FrameRecorder(restart_directory)
    restart_final = time_integration(state, restart_config, restart_params, registered_variables,
                                     snapshot_callable=restart_recorder, sharding=sharding, restart_state=restart_state)
    assert [time for time, _, _ in restart_recorder.frames] == TIMES[RESTART_STEP + 1:]
    assert [steps for _, _, steps in restart_recorder.frames] == [
        list(range(1, k + 1)) for k in range(RESTART_STEP + 1, NUM_SEGMENTS + 1)
    ]
    for (_, frame, _), (_, uninterrupted, _) in zip(restart_recorder.frames, recorder.frames[RESTART_STEP + 1:]):
        np.testing.assert_array_equal(frame, uninterrupted)
    np.testing.assert_array_equal(np.asarray(restart_final), final)


def test_no_frames_without_the_switch(tmp_path):
    """A callable passed without ``activate_snapshot_callback`` is not called."""
    recorder = _FrameRecorder(tmp_path / "A")
    config, params, registered_variables, state = _setup(tmp_path / "A")
    time_integration(state, config, params, registered_variables, snapshot_callable=recorder)
    assert recorder.frames == []


@pytest.mark.parametrize("split", SPLITS, ids=["1-device", "4-devices"])
def test_donated_state_is_consumed_and_the_run_unchanged(tmp_path, split):
    sharding = _state_sharding() if split else None
    reference, _, _, _, _ = _run(tmp_path / "kept", sharding=sharding)
    final, initial_state, _, _, _ = _run(tmp_path / "donated", donate_state=True, sharding=sharding)
    assert initial_state.is_deleted()
    np.testing.assert_array_equal(final, reference)
    for step in range(1, NUM_SEGMENTS + 1):
        np.testing.assert_array_equal(
            np.asarray(load_loop_checkpoint(tmp_path / "donated", step, sharding=sharding).primitive_state),
            np.asarray(load_loop_checkpoint(tmp_path / "kept", step, sharding=sharding).primitive_state),
        )


def test_donation_with_frames(tmp_path):
    """Donation and the callable together: the frames read each segment's state before the next segment donates it."""
    kept = _FrameRecorder(tmp_path / "kept")
    reference, _, _, _, _ = _run(tmp_path / "kept", recorder=kept)
    donated = _FrameRecorder(tmp_path / "donated")
    final, initial_state, _, _, _ = _run(tmp_path / "donated", donate_state=True, recorder=donated)
    assert initial_state.is_deleted()
    np.testing.assert_array_equal(final, reference)
    assert len(donated.frames) == NUM_SEGMENTS + 1
    for (time, frame, _), (reference_time, reference_frame, _) in zip(donated.frames, kept.frames):
        assert time == reference_time
        np.testing.assert_array_equal(frame, reference_frame)


def test_frames_are_jitted(tmp_path):
    """The callable is traced (inside ``jax.jit``), never called eagerly on a concrete state."""
    seen = []

    def callable_(time, state, registered_variables):
        seen.append(isinstance(state, jax.core.Tracer))

    config, params, registered_variables, state = _setup(tmp_path / "A", callback=True)
    time_integration(state, config, params, registered_variables, snapshot_callable=callable_)
    assert seen and all(seen)


def test_cold_start_into_a_directory_with_checkpoints(tmp_path):
    """A second cold start into the same directory numbers its checkpoints after the existing ones (5 .. 8) and,
    since ``latest_step`` is not 0, emits no frame at ``t_start``; its frames and checkpoints repeat the first run's."""
    directory = tmp_path / "A"
    first = _FrameRecorder(directory)
    _run(directory, recorder=first)
    second = _FrameRecorder(directory)
    _run(directory, recorder=second)

    assert [time for time, _, _ in second.frames] == TIMES[1:]
    assert [steps for _, _, steps in second.frames] == [
        list(range(1, NUM_SEGMENTS + k + 1)) for k in range(1, NUM_SEGMENTS + 1)
    ]
    for (_, frame, _), (_, first_frame, _) in zip(second.frames, first.frames[1:]):
        np.testing.assert_array_equal(frame, first_frame)
    for step in range(1, NUM_SEGMENTS + 1):
        np.testing.assert_array_equal(
            np.asarray(load_loop_checkpoint(directory, NUM_SEGMENTS + step).primitive_state),
            np.asarray(load_loop_checkpoint(directory, step).primitive_state),
        )


def test_frames_with_the_dual_energy(tmp_path):
    """With the dual energy the frame's ``g`` row is ``p / (gamma - 1)`` of the checkpoint, seeded again as the next
    segment does on entry: equal to the checkpointed ``g`` to rounding; every other row is the checkpoint's."""
    directory = tmp_path / "A"
    recorder = _FrameRecorder(directory)
    _, _, config, _, registered_variables = _run(directory, recorder=recorder, dual_energy=True)
    assert registered_variables.internal_energy_active
    g = registered_variables.internal_energy_index
    others = [index for index in range(registered_variables.num_vars) if index != g]
    assert len(recorder.frames) == NUM_SEGMENTS + 1
    for step in range(1, NUM_SEGMENTS + 1):
        interior = np.asarray(_unpad(jnp.asarray(recorder.frames[step][1]), config))
        checkpoint = np.asarray(load_loop_checkpoint(directory, step).primitive_state)
        np.testing.assert_array_equal(interior[others], checkpoint[others])
        np.testing.assert_allclose(interior[g], checkpoint[g], rtol=1e-5, atol=0)
