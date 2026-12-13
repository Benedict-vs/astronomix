"""
The rank helpers and the multi-process checkpoint scan on two JAX processes (one CPU device each, gloo collectives).

Each process runs the same program (``worker``) and prints one ``RESULT <name> <json value>`` line per check; the
caller compares the two logs (``pytests/parallel/test_rank_helpers.py``). The checks:

* ``barrier``: process 0 writes a marker file after a delay, then both wait at a named barrier; process 1 sees the
  marker after the barrier. ``broadcast_from_primary`` returns process 0's value (an int and a pytree of arrays).
* ``latest_step`` gives the same number on both processes: for a missing directory, an empty one, one with steps (and
  entries that are not steps), after process 0 alone copied a real checkpoint in and both met at a barrier, and when
  the two processes see different listings of the same (relative) path because each works in its own directory:
  the number is process 0's, also when process 0 sees no checkpoint (the -1 sentinel through the broadcast).
* ``load_loop_checkpoint`` with the sharding restores process 0's latest step; with ``sharding=None`` it raises a
  ``ValueError`` on both processes (before any collective; Orbax would hang otherwise), and so does
  ``restart_from_latest_checkpoint``.
* The progress callback called on the host of both processes prints on process 0 only, as the plain-text log
  (stdout is a file) and as the terminal bar (stdout wrapped to claim a terminal); so does a small sharded run with
  ``progress_bar=True``. The caller counts the lines between the ``BEGIN``/``END`` markers. (With jax 0.10.1 on two
  CPU processes the loop's ``jax.debug.callback`` runs on process 0 only anyway; the direct call shows the guard.)

Run both processes (the work directory must be fresh; the logs are ``WORKDIR/proc0.log`` and ``WORKDIR/proc1.log``)::

    JAX_PLATFORMS=cpu python pytests/parallel/_rank_helpers_2proc.py --launch WORKDIR
"""

# general
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path

#: Cells per side of the small 3D state.
CELLS = 16


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--launch", metavar="WORKDIR", default=None,
                        help="start both processes with WORKDIR (fresh) and report their exit codes")
    parser.add_argument("--workdir", default=None, help="(worker) the shared work directory")
    parser.add_argument("--coordinator", default=None, help="(worker) host:port of the coordinator")
    parser.add_argument("--process-id", type=int, default=0, help="(worker) this process's id")
    parser.add_argument("--timeout", type=float, default=300.0, help="(launch) seconds before both are killed")
    return parser.parse_args(argv)


def launch(workdir, timeout=300.0, python=None):
    """
    Start the two worker processes on a free localhost port and wait for both (each gets half of the cores this
    process may use). Kill both after ``timeout`` seconds, so a hang ends.

    Returns ``(exit codes, logs, timed_out)``; the logs are the text of ``WORKDIR/proc0.log`` and ``proc1.log``.
    """
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=False)
    with socket.socket() as probe:
        probe.bind(("localhost", 0))
        port = probe.getsockname()[1]
    environment = dict(os.environ)
    environment.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    # the processes import the astronomix of this checkout
    repository = str(Path(__file__).resolve().parents[2])
    environment["PYTHONPATH"] = os.pathsep.join(
        [repository] + [p for p in environment.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    cores = sorted(os.sched_getaffinity(0))
    halves = [cores[: max(1, len(cores) // 2)], cores[len(cores) // 2:] or cores]

    processes, log_paths = [], []
    for process_id in (0, 1):
        log_path = workdir / f"proc{process_id}.log"
        log_paths.append(log_path)
        with open(log_path, "w") as log:
            processes.append(subprocess.Popen(
                ["taskset", "-c", ",".join(map(str, halves[process_id])),
                 python or sys.executable, str(Path(__file__).resolve()), "--workdir", str(workdir),
                 "--coordinator", f"localhost:{port}", "--process-id", str(process_id)],
                stdout=log, stderr=subprocess.STDOUT, env=environment,
            ))

    deadline = time.monotonic() + timeout
    timed_out = False
    for process in processes:
        try:
            process.wait(timeout=max(1.0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            timed_out = True
    if timed_out:
        for process in processes:
            if process.poll() is None:
                process.kill()
                process.wait()
    codes = [process.returncode for process in processes]
    return codes, [path.read_text() for path in log_paths], timed_out


def results(log):
    """The ``RESULT`` lines of one process's log as a dict name -> value."""
    found = {}
    for line in log.splitlines():
        if line.startswith("RESULT "):
            _, name, value = line.split(" ", 2)
            found[name] = json.loads(value)
    return found


def between(log, name):
    """The text one process printed between ``BEGIN <name>`` and ``END <name>`` (without the marker lines)."""
    start = log.index(f"BEGIN {name}\n") + len(f"BEGIN {name}\n")
    return log[start: log.index(f"END {name}\n", start)]


class _TerminalStdout:
    """Wraps stdout and claims to be a terminal, so the progress callback draws its bar."""

    def __init__(self, stream):
        self._stream = stream

    def isatty(self):
        return True

    def __getattr__(self, name):
        return getattr(self._stream, name)


def worker(arguments):
    # one CPU device per process (replacing a count inherited from the environment, e.g. from a pytest process)
    flags = [f for f in os.environ.get("XLA_FLAGS", "").split() if "xla_force_host_platform_device_count" not in f]
    os.environ["XLA_FLAGS"] = " ".join(flags + ["--xla_force_host_platform_device_count=1"])

    import numpy as np

    import jax
    from jax.experimental import multihost_utils
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    jax.config.update("jax_cpu_collectives_implementation", "gloo")
    jax.distributed.initialize(arguments.coordinator, num_processes=2, process_id=arguments.process_id)

    # astronomix after jax.distributed.initialize: importing it creates the JAX backend
    import astronomix
    from astronomix import (
        FINITE_DIFFERENCE,
        NATIVE_JAX,
        BackendConfig,
        SimulationConfig,
        SimulationParams,
        construct_primitive_state,
        finalize_config,
        get_registered_variables,
        restart_from_latest_checkpoint,
        time_integration,
    )
    from astronomix._snapshotting._orbax_storage import (
        latest_step,
        load_loop_checkpoint,
        loop_checkpointer,
        save_loop_checkpoint,
    )
    from astronomix.parallel import barrier, broadcast_from_primary, is_primary, process_count, process_index
    from astronomix.time_stepping import _progress_bar

    rank = jax.process_index()
    shared = Path(arguments.workdir).resolve() / "shared"
    own = Path(arguments.workdir).resolve() / f"own{rank}"

    def result(name, value):
        print(f"RESULT {name} {json.dumps(value)}", flush=True)

    print(f"astronomix from {Path(astronomix.__file__).parent}; process {rank} of {jax.process_count()}", flush=True)
    result("process_index", process_index())
    result("process_count", process_count())
    result("is_primary", is_primary())

    # barrier: process 0 creates the marker late; process 1 must see it right after the barrier
    if is_primary():
        shared.mkdir()
        time.sleep(1.0)
        (shared / "marker").write_text("written by process 0")
    barrier("rank_helpers_test:marker")
    result("marker_seen_after_barrier", (shared / "marker").exists())

    # broadcast_from_primary: process 0's value on both processes
    result("broadcast_int", int(broadcast_from_primary(7 + 100 * rank)))
    tree = broadcast_from_primary({"a": np.arange(3, dtype=np.int32) + 10 * rank, "b": np.float32(0.5 + rank)})
    result("broadcast_tree", {"a": np.asarray(tree["a"]).tolist(), "b": float(tree["b"])})

    # latest_step on shared directories (every process sees the same listing)
    result("latest_missing", latest_step(shared / "missing"))
    if is_primary():
        (shared / "empty").mkdir()
        steps = shared / "steps"
        for name in ("1", "3", "10", "not_a_step"):
            (steps / name).mkdir(parents=True)
        (steps / "11").write_text("a file, not a step directory")
    barrier("rank_helpers_test:directories")
    result("latest_empty", latest_step(shared / "empty"))
    result("latest_steps", latest_step(shared / "steps"))

    # latest_step on a relative path that names a different directory on each process (each works in its own
    # directory): the number is process 0's, also when process 0 sees no checkpoint
    own.mkdir()
    os.chdir(own)
    own_steps = {"different": [1, 2, 5] if rank == 0 else [1, 2], "only_process_1": [] if rank == 0 else [4]}
    for directory, steps in own_steps.items():
        Path(directory).mkdir()
        for step in steps:
            (Path(directory) / str(step)).mkdir()
    barrier("rank_helpers_test:own_directories")
    result("latest_different_listings", latest_step("different"))
    result("latest_only_process_1_has_steps", latest_step("only_process_1"))

    # a real checkpoint of a state split over the two processes, copied by process 0 alone
    mesh = jax.make_mesh((1, 2, 1, 1), ("variable", "x", "y", "z"), axis_types=(AxisType.Auto,) * 4)
    sharding = NamedSharding(mesh, PartitionSpec("variable", "x", "y", "z"))
    host_state = np.arange(5 * CELLS**3, dtype=np.float32).reshape(5, CELLS, CELLS, CELLS)
    state = jax.make_array_from_callback(host_state.shape, sharding, lambda index: host_state[index])
    checkpoints = shared / "checkpoints"
    with loop_checkpointer(checkpoints) as writer:
        save_loop_checkpoint(writer, 1, time=np.float32(0.25), primitive_state=state, driving_state=None,
                             num_iterations=np.int32(3))
    if is_primary():
        shutil.copytree(checkpoints / "1", checkpoints / "3")
    barrier("rank_helpers_test:copied_checkpoint")
    result("latest_after_copy", latest_step(checkpoints))
    restored = load_loop_checkpoint(checkpoints, sharding=sharding)
    gathered = np.asarray(multihost_utils.process_allgather(restored.primitive_state, tiled=True))
    result("restored_step", int(restored.step))
    result("restored_equal", bool(np.array_equal(gathered, host_state)))
    result("restored_sharding", bool(restored.primitive_state.sharding.is_equivalent_to(sharding, 4)))

    # without a sharding: a ValueError on both processes (no hang)
    for name, call in (
        ("unsharded_load", lambda: load_loop_checkpoint(checkpoints)),
        ("unsharded_restart", lambda: restart_from_latest_checkpoint(checkpoints, SimulationParams())),
    ):
        try:
            call()
            result(name, "no error")
        except ValueError as error:
            print(f"process {rank}: {name}: ValueError: {error}", flush=True)
            result(name, "ValueError")
    barrier("rank_helpers_test:after_unsharded")

    # the progress output of a small sharded run, as the plain-text log and as the terminal bar
    config = SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        dimensionality=3,
        box_size=1.0,
        num_cells=CELLS,
        progress_bar=True,
    )
    registered_variables = get_registered_variables(config)
    centres = (np.arange(CELLS) + 0.5) / CELLS
    x, y, z = np.meshgrid(centres, centres, centres, indexing="ij")
    fields = dict(
        density=1.0 + 0.2 * np.sin(2 * np.pi * x),
        velocity_x=0.3 * np.sin(2 * np.pi * y),
        velocity_y=0.2 * np.cos(2 * np.pi * z),
        velocity_z=np.zeros_like(x),
        gas_pressure=np.ones_like(x),
    )
    fields = {key: value.astype(np.float32) for key, value in fields.items()}
    with jax.default_device(jax.local_devices(backend="cpu")[0]):
        initial_host = np.asarray(construct_primitive_state(config, registered_variables, **fields))
    initial_state = jax.make_array_from_callback(initial_host.shape, sharding, lambda index: initial_host[index])
    config = finalize_config(config, initial_state.shape)
    params = SimulationParams(t_end=0.05, C_cfl=0.8)

    # the progress callback called on the host of each process: the rank guard keeps process 1 silent
    print("BEGIN progress_direct", flush=True)
    _progress_bar._reset_progress_log()
    _progress_bar._show_progress(0.5, 1.0)
    sys.stdout = _TerminalStdout(sys.__stdout__)
    try:
        _progress_bar._show_progress(1.0, 1.0)
    finally:
        sys.stdout = sys.__stdout__
    print("\nEND progress_direct", flush=True)
    result("progress_rank_cache", list(_progress_bar._is_primary_cache))

    print("BEGIN progress_plain", flush=True)
    final = time_integration(initial_state, config, params, registered_variables, sharding=sharding)
    final.block_until_ready()
    jax.effects_barrier()
    print("\nEND progress_plain", flush=True)

    real_stdout = sys.stdout
    sys.stdout = _TerminalStdout(real_stdout)
    try:
        print("BEGIN progress_terminal", flush=True)
        final = time_integration(initial_state, config, params, registered_variables, sharding=sharding)
        final.block_until_ready()
        jax.effects_barrier()
        print("\nEND progress_terminal", flush=True)
    finally:
        sys.stdout = real_stdout

    result("final_finite", bool(np.all(np.isfinite(
        np.asarray(multihost_utils.process_allgather(final, tiled=True))))))

    barrier("rank_helpers_test:done")
    jax.distributed.shutdown()
    print("DONE", flush=True)
    return 0


def main(argv=None):
    arguments = parse_arguments(argv)
    if arguments.launch:
        codes, logs, timed_out = launch(arguments.launch, timeout=arguments.timeout)
        print(logs[0])
        print(f"exit codes {codes}{' (timed out)' if timed_out else ''}; logs in {Path(arguments.launch).resolve()}")
        return 0 if codes == [0, 0] else 1
    return worker(arguments)


if __name__ == "__main__":
    sys.exit(main())
