"""
Pin test of the disk checkpoints (``snapshot_storage_mode=TO_DISK``) on a state sharded along x.

A small 3D finite-difference hydro run, the state split along x over the devices:

(a) a TO_DISK run in 4 segments into directory ``A`` (checkpoints ``A/1`` .. ``A/4``);
(b) a copy ``B`` of ``A/1`` and ``A/2``, then ``restart_from_latest_checkpoint(B, ...)`` (the latest step of ``B``
    is 2) and the 2 remaining segments into ``B`` (new checkpoints ``B/3``, ``B/4``);
(c) a restart from ``A/2`` (``step=2``) into ``A`` itself, which numbers its checkpoints after the latest one of
    ``A`` (``A/5``, ``A/6``).

Checks (one PASS/FAIL line each): the final state of (b) and of (c) equals the final state of (a) bit for bit; the
restored ``A/4`` equals the final state of (a); ``B/3``, ``B/4``, ``A/5``, ``A/6`` equal ``A/3``, ``A/4`` (state and
time; the iteration count restarts at 0 per call); ``latest_step`` gives the same value on every process; a restored
state lands on the requested sharding with every device holding the slice of its index. Lines starting with INFO
report without judging (restoring without a sharding, the files of a checkpoint).

Options of the port (``port/PORT_SPEC.md``, D8 F19): ``--donate`` runs (a), (b), (c) with ``donate_state`` (the input
states are consumed); ``--callback`` with a snapshot callable (a checksum of the padded state through
``jax.debug.callback``): (a) gets 5 frames at the snapshot times, (b) and (c) one per segment, with the checksums of
(a) at the same times.

Single process (four CPU devices)::

    JAX_PLATFORMS=cpu python pytests/parallel/_orbax_round_trip.py --workdir /some/fresh/dir [--dp] [--open]

One of N processes (one CPU device each, gloo collectives); see ``run_orbax_round_trip_2proc.sh``::

    python pytests/parallel/_orbax_round_trip.py --workdir DIR --coordinator localhost:PORT \
        --num-processes 2 --process-id I

The work directory must not exist yet or be empty; nothing is deleted. Exit code 1 if any check fails.
"""

# general
import argparse
import os
import shutil
import sys
from pathlib import Path


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--workdir", required=True, help="fresh directory for the checkpoints of this run")
    parser.add_argument("--dp", action="store_true", help="float64 (default float32)")
    parser.add_argument("--open", action="store_true", help="open boundaries (ghost cells; default periodic)")
    parser.add_argument("--cells", type=int, default=32, help="cells per side (default 32)")
    parser.add_argument("--t-end", type=float, default=0.125, help="end time; keep it dyadic (default 1/8)")
    parser.add_argument("--donate", action="store_true", help="run with donate_state")
    parser.add_argument("--callback", action="store_true", help="run with a snapshot callable")
    parser.add_argument("--try-unsharded-restore", action="store_true",
                        help="with several processes, also try load_loop_checkpoint(..., sharding=None) "
                             "(raises a ValueError on every process)")
    parser.add_argument("--coordinator", default=None, help="host:port of the coordinator (multi-process mode)")
    parser.add_argument("--num-processes", type=int, default=1)
    parser.add_argument("--process-id", type=int, default=0)
    return parser.parse_args(argv)


if __name__ == "__main__":
    ARGUMENTS = parse_arguments()
    # the device count must be set before JAX starts its CPU backend
    # (replacing a count inherited from the environment, e.g. from a pytest process)
    count = 1 if ARGUMENTS.coordinator else 4
    flags = [f for f in os.environ.get("XLA_FLAGS", "").split() if "xla_force_host_platform_device_count" not in f]
    os.environ["XLA_FLAGS"] = " ".join(flags + [f"--xla_force_host_platform_device_count={count}"])

# numerics
import numpy as np

# jax (astronomix is imported inside the functions: in the multi-process mode jax.distributed.initialize must come
# first)
import jax
from jax.experimental import multihost_utils
from jax.sharding import AxisType, NamedSharding, PartitionSpec

#: Mesh axis names of the state (variable, x, y, z); the state is split along x only.
AXES = ("variable", "x", "y", "z")

#: Number of TO_DISK segments of run (a); the restarts start from the checkpoint after RESTART_STEP segments.
NUM_SEGMENTS = 4
RESTART_STEP = 2


def versions():
    """The versions this pin test is about."""
    from importlib.metadata import version

    return f"jax {jax.__version__}, jaxlib {version('jaxlib')}, orbax-checkpoint {version('orbax-checkpoint')}"


def state_sharding(devices=None):
    """Split the state along x over ``devices`` (default: every device of every process)."""
    devices = jax.devices() if devices is None else devices
    mesh = jax.make_mesh((1, len(devices), 1, 1), AXES, axis_types=(AxisType.Auto,) * 4, devices=devices)
    return NamedSharding(mesh, PartitionSpec(*AXES))


def gather(array):
    """The whole array on the host of every process (a collective: call it on every process)."""
    if jax.process_count() == 1:
        return np.asarray(array)
    return np.asarray(multihost_utils.process_allgather(array, tiled=True))


def gather_scalars(value):
    """The value of every process, ``[value of process 0, value of process 1, ...]``."""
    if jax.process_count() == 1:
        return [value]
    return [int(v) for v in np.asarray(multihost_utils.process_allgather(np.asarray(value)))]


def barrier(name):
    if jax.process_count() > 1:
        multihost_utils.sync_global_devices(name)


def setup(checkpoint_directory, cells, open_boundaries, sharding):
    """Configuration, parameters, registered variables and the sharded initial state of a smooth 3D flow."""
    from astronomix import (
        FINITE_DIFFERENCE,
        FORWARDS,
        NATIVE_JAX,
        OPEN_BOUNDARY,
        PERIODIC_BOUNDARY,
        TO_DISK,
        BackendConfig,
        BoundarySettings,
        BoundarySettings1D,
        SimulationConfig,
        construct_primitive_state,
        finalize_config,
        get_registered_variables,
    )

    boundary = OPEN_BOUNDARY if open_boundaries else PERIODIC_BOUNDARY
    config = SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        dimensionality=3,
        box_size=1.0,
        num_cells=cells,
        differentiation_mode=FORWARDS,
        progress_bar=False,
        boundary_settings=BoundarySettings(*(BoundarySettings1D(boundary, boundary) for _ in range(3))),
        snapshot_storage_mode=TO_DISK,
        snapshot_storage_path=str(checkpoint_directory),
        num_snapshots=NUM_SEGMENTS,
    )
    registered_variables = get_registered_variables(config)

    # every process builds the same global state on the host, then keeps the slices of its devices
    dtype = jax.dtypes.canonicalize_dtype(np.float64)  # float64 under x64 (also jax.enable_x64 as a context)
    centres = (np.arange(cells) + 0.5) / cells
    x, y, z = np.meshgrid(centres, centres, centres, indexing="ij")
    two_pi = 2.0 * np.pi
    fields = dict(
        density=1.0 + 0.3 * np.sin(two_pi * x) * np.cos(two_pi * y) + 0.1 * np.cos(two_pi * z),
        velocity_x=0.4 * np.sin(two_pi * y) * np.cos(two_pi * z),
        velocity_y=0.3 * np.cos(two_pi * x) + 0.1 * np.sin(two_pi * z),
        velocity_z=0.2 * np.sin(two_pi * (x + y)),
        gas_pressure=1.0 + 0.2 * np.cos(two_pi * x) * np.sin(two_pi * z),
    )
    fields = {name: value.astype(dtype) for name, value in fields.items()}
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        host_state = np.asarray(construct_primitive_state(config, registered_variables, **fields))
    assert host_state.dtype == dtype, host_state.dtype
    initial_state = jax.make_array_from_callback(host_state.shape, sharding, lambda index: host_state[index])

    config = finalize_config(config, initial_state.shape)
    return config, registered_variables, initial_state


def frame_recorder(frames):
    """A snapshot callable that appends ``(time, checksum of the padded state)`` to ``frames`` on the host."""
    import jax.numpy as jnp

    def record(time, checksum):
        frames.append((float(time), float(checksum)))

    def snapshot_callable(time, state, registered_variables):
        weights = 1.0 + jax.lax.broadcasted_iota(state.dtype, state.shape, 1) / state.shape[1]
        jax.debug.callback(record, time, jnp.sum(weights * state**2))

    return snapshot_callable


def round_trip(workdir, cells=32, open_boundaries=False, t_end=0.125, sharding=None, try_unsharded_restore=False,
               donate_state=False, callback=False):
    """
    Run (a), (b), (c) of the module docstring in ``workdir`` (fresh or empty) and return the checks as a list of
    ``(name, passed, detail)``; ``passed`` is ``None`` for an INFO line. Call it on every process. ``donate_state``
    and ``callback``: see the module docstring.
    """
    from astronomix import SimulationParams, restart_from_latest_checkpoint, time_integration
    from astronomix._snapshotting._orbax_storage import latest_step, load_loop_checkpoint

    sharding = state_sharding() if sharding is None else sharding
    workdir = Path(workdir).resolve()
    directory_a, directory_b = workdir / "A", workdir / "B"
    if jax.process_index() == 0:
        workdir.mkdir(parents=True, exist_ok=True)
        leftovers = sorted(p.name for p in workdir.iterdir())
        if leftovers:
            raise FileExistsError(f"{workdir} is not empty ({leftovers}); give a fresh directory")
    barrier("round_trip_workdir")

    checks = []

    def check(name, passed, detail=""):
        checks.append((name, bool(passed), detail))

    def info(name, detail):
        checks.append((name, None, detail))

    def first_difference(a, b):
        if a.shape != b.shape or a.dtype != b.dtype:
            return f"shape/dtype {a.shape} {a.dtype} vs {b.shape} {b.dtype}"
        differing = np.argwhere(a != b)
        if len(differing) == 0:
            return "bit-identical"
        index = tuple(differing[0])
        return f"{len(differing)} values differ, max |diff| {np.max(np.abs(a - b)):.3e}, first at {index}"

    def same(name, a, b):
        a, b = np.asarray(a), np.asarray(b)
        check(name, a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b), first_difference(a, b))

    config, registered_variables, initial_state = setup(directory_a, cells, open_boundaries, sharding)
    config = config._replace(donate_state=donate_state, activate_snapshot_callback=callback)
    params = SimulationParams(t_end=t_end, C_cfl=0.8)
    dtype = initial_state.dtype
    frames = {"a": [], "b": [], "c": []}
    snapshot_times = [t_end * step / NUM_SEGMENTS for step in range(NUM_SEGMENTS + 1)]

    # (a) the uninterrupted run
    final_a = time_integration(initial_state, config, params, registered_variables, sharding=sharding,
                               snapshot_callable=frame_recorder(frames["a"]))
    if donate_state:
        check("(a) input state consumed (donate_state)", initial_state.is_deleted())
    final_a_host = gather(final_a)
    check("(a) run finite", np.all(np.isfinite(final_a_host)), f"dtype {final_a_host.dtype}")
    check(
        "latest_step(A) == 4 on every process",
        all(s == NUM_SEGMENTS for s in gather_scalars(latest_step(directory_a))),
        f"per process {gather_scalars(latest_step(directory_a))}",
    )

    saved = {step: load_loop_checkpoint(directory_a, step, sharding=sharding) for step in range(1, NUM_SEGMENTS + 1)}
    same("restored A/4 == final state of (a)", gather(saved[NUM_SEGMENTS].primitive_state), final_a_host)
    times = [float(saved[step].time) for step in saved]
    check(
        "checkpoint times of A",
        times == [t_end * step / NUM_SEGMENTS for step in saved],
        f"{times}",
    )
    iterations = [int(saved[step].num_iterations) for step in saved]
    check("iteration counts of A increase", all(b > a for a, b in zip(iterations, iterations[1:])), f"{iterations}")

    # the restored state is on the requested sharding and every device holds the slice of its index
    restored = saved[NUM_SEGMENTS].primitive_state
    shards_ok = bool(restored.sharding.is_equivalent_to(sharding, restored.ndim))
    local_shards = []  # (device id, x start, x stop) of the devices of this process
    for shard in restored.addressable_shards:
        shards_ok &= np.array_equal(np.asarray(shard.data), final_a_host[shard.index])
        x_slice = shard.index[1]
        local_shards += [shard.device.id, x_slice.start, x_slice.stop]
    all_ok = gather_scalars(int(shards_ok))
    all_shards = np.asarray(local_shards).reshape(-1, 3)
    if jax.process_count() > 1:
        all_shards = np.asarray(multihost_utils.process_allgather(all_shards)).reshape(-1, 3)
    check(
        "restored A/4 keeps the per-device shards",
        all(all_ok) and sorted(all_shards[:, 1].tolist()) == list(range(0, cells, cells // jax.device_count())),
        "; ".join(f"device {d}: x {a}:{b}" for d, a, b in all_shards.tolist()) + f" (per process ok: {all_ok})",
    )
    same("restored time dtype == state dtype", np.asarray(saved[NUM_SEGMENTS].time).dtype.name, np.dtype(dtype).name)
    if jax.process_index() == 0:
        info("files of A/4", " ".join(sorted(str(p.relative_to(directory_a / "4")) for p in
                                              (directory_a / "4").rglob("*") if p.is_file())))

    # restoring without a sharding targets jax.devices()[0]: fine with one process; with several, only process 0 can
    # address that device, and the other processes would leave the restore early while process 0 waits in Orbax's
    # barrier (a hang); since port task C4a load_loop_checkpoint raises a ValueError there on every process instead.
    # It is tried with several processes only on request
    if jax.process_count() == 1 or try_unsharded_restore:
        try:
            unsharded = load_loop_checkpoint(directory_a, NUM_SEGMENTS).primitive_state
            info(
                "restore A/4 with sharding=None",
                f"sharding {unsharded.sharding}; equal to (a): {np.array_equal(gather(unsharded), final_a_host)}",
            )
        except Exception as error:  # noqa: BLE001 - reported, not judged
            print(f"process {jax.process_index()}: restore A/4 with sharding=None raises "
                  f"{type(error).__name__}: {error}", flush=True)
            info("restore A/4 with sharding=None", f"raises {type(error).__name__}")
    else:
        info("restore A/4 with sharding=None", "not tried with several processes (--try-unsharded-restore)")
    barrier("round_trip_after_unsharded_restore")

    # (b) restart from a copy of the first two checkpoints of A into that copy
    if jax.process_index() == 0:
        directory_b.mkdir()
        for step in range(1, RESTART_STEP + 1):
            shutil.copytree(directory_a / str(step), directory_b / str(step))
    barrier("round_trip_copy_b")
    latest_b = gather_scalars(latest_step(directory_b))
    check("latest_step(B) == 2 on every process", all(s == RESTART_STEP for s in latest_b), f"per process {latest_b}")
    state_b, params_b, restart_b = restart_from_latest_checkpoint(directory_b, params, sharding=sharding)
    check("restart time of B", float(params_b.t_start) == times[RESTART_STEP - 1], f"t_start {float(params_b.t_start)}")
    config_b = config._replace(snapshot_storage_path=str(directory_b), num_snapshots=NUM_SEGMENTS - RESTART_STEP)
    final_b = time_integration(state_b, config_b, params_b, registered_variables, sharding=sharding,
                               restart_state=restart_b, snapshot_callable=frame_recorder(frames["b"]))
    if donate_state:
        check("(b) input state consumed (donate_state)", state_b.is_deleted())
    same("(b) final state == (a) final state", gather(final_b), final_a_host)
    check(
        "latest_step(B) == 4 after (b) on every process",
        all(s == NUM_SEGMENTS for s in gather_scalars(latest_step(directory_b))),
        f"per process {gather_scalars(latest_step(directory_b))}",
    )
    for step in range(RESTART_STEP + 1, NUM_SEGMENTS + 1):
        resumed = load_loop_checkpoint(directory_b, step, sharding=sharding)
        same(f"B/{step} state == A/{step} state", gather(resumed.primitive_state),
             gather(saved[step].primitive_state))
        same(f"B/{step} time == A/{step} time", np.asarray(resumed.time), np.asarray(saved[step].time))
        check(
            f"B/{step} iterations == A/{step} - A/{RESTART_STEP}",
            int(resumed.num_iterations) == iterations[step - 1] - iterations[RESTART_STEP - 1],
            f"{int(resumed.num_iterations)} vs {iterations[step - 1]} - {iterations[RESTART_STEP - 1]}",
        )

    # (c) restart from A/2 into A itself: the new checkpoints follow the latest one of A
    state_c, params_c, restart_c = restart_from_latest_checkpoint(
        directory_a, params, step=RESTART_STEP, sharding=sharding
    )
    config_c = config._replace(num_snapshots=NUM_SEGMENTS - RESTART_STEP)
    final_c = time_integration(state_c, config_c, params_c, registered_variables, sharding=sharding,
                               restart_state=restart_c, snapshot_callable=frame_recorder(frames["c"]))
    if donate_state:
        check("(c) input state consumed (donate_state)", state_c.is_deleted())
    same("(c) final state == (a) final state", gather(final_c), final_a_host)
    latest_a = gather_scalars(latest_step(directory_a))
    expected = NUM_SEGMENTS + NUM_SEGMENTS - RESTART_STEP
    check(f"latest_step(A) == {expected} after (c) on every process", all(s == expected for s in latest_a),
          f"per process {latest_a}")
    for offset in range(1, NUM_SEGMENTS - RESTART_STEP + 1):
        new_step, old_step = NUM_SEGMENTS + offset, RESTART_STEP + offset
        same(f"A/{new_step} state == A/{old_step} state",
             gather(load_loop_checkpoint(directory_a, new_step, sharding=sharding).primitive_state),
             gather(saved[old_step].primitive_state))

    if callback:
        # the frames of this process; the processes that get callbacks get every frame
        counts = gather_scalars(len(frames["a"]))
        info("frames of (a) per process", f"{counts}")
        if frames["a"] or jax.process_index() == 0:
            check("(a) frames at t_start and after each segment",
                  [time for time, _ in frames["a"]] == snapshot_times, f"{frames['a']}")
            for run in ("b", "c"):
                check(f"({run}) frames after each remaining segment",
                      [time for time, _ in frames[run]] == snapshot_times[RESTART_STEP + 1:], f"{frames[run]}")
                same(f"({run}) frame checksums == (a) frame checksums", [c for _, c in frames[run]],
                     [c for _, c in frames["a"][RESTART_STEP + 1:]])
    barrier("round_trip_done")
    return checks


def report(checks, header):
    """Print one line per check (process 0 only); True if every check passed."""
    failed = [name for name, passed, _ in checks if passed is False]
    if jax.process_index() == 0:
        print(header, flush=True)
        for name, passed, detail in checks:
            label = "INFO" if passed is None else ("PASS" if passed else "FAIL")
            print(f"{label}: {name}" + (f" -- {detail}" if detail else ""), flush=True)
        print(f"{'FAIL' if failed else 'PASS'}: all checks ({len(failed)} failed of "
              f"{sum(p is not None for _, p, _ in checks)})", flush=True)
    return not failed


def main(arguments):
    if arguments.coordinator:
        jax.config.update("jax_cpu_collectives_implementation", "gloo")
        jax.distributed.initialize(
            arguments.coordinator, num_processes=arguments.num_processes, process_id=arguments.process_id
        )
    if arguments.dp:
        jax.config.update("jax_enable_x64", True)

    import astronomix

    header = (
        f"orbax round trip: {versions()}; astronomix from {Path(astronomix.__file__).parent}; "
        f"{jax.process_count()} process(es), {jax.device_count()} devices; "
        f"{'float64' if arguments.dp else 'float32'}, {'open' if arguments.open else 'periodic'}, "
        f"{arguments.cells}^3, t_end {arguments.t_end}"
        f"{', donate_state' if arguments.donate else ''}{', snapshot callable' if arguments.callback else ''}"
    )
    checks = round_trip(arguments.workdir, arguments.cells, arguments.open, arguments.t_end,
                        try_unsharded_restore=arguments.try_unsharded_restore, donate_state=arguments.donate,
                        callback=arguments.callback)
    passed = report(checks, header)
    if arguments.coordinator:
        jax.distributed.shutdown()
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main(ARGUMENTS))
