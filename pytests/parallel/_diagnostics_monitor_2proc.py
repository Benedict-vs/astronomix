"""
The diagnostics monitor (``monitor_diagnostics``, fork feature F16) on two JAX processes (one CPU device each,
gloo collectives).

Both processes run the same program (``worker``) with ``ASTRONOMIX_DIAG_LOG`` naming the same file in a shared
directory:

* the host printer called directly on both processes (a normal line and a NaN line, which is always printed):
  process 0 prints both and writes them to its log once, process 1 prints and writes nothing;
* a 3D finite-difference hydro run split over the two processes with the monitor on, ``NUM_STEPS`` fixed steps:
  one ``[diag]`` line per step on process 0's stdout, none on process 1's, and ``NUM_STEPS`` lines in the shared
  log (written once, not once per process).

Each process prints ``BEGIN <name>`` / ``END <name>`` around its output and ``RESULT <name> <json>`` lines; the caller
(``pytests/parallel/test_diagnostics_monitor_two_processes.py``) compares them. Run by hand (fresh WORKDIR)::

    JAX_PLATFORMS=cpu python pytests/parallel/_diagnostics_monitor_2proc.py --launch WORKDIR
"""

# general
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

#: Cells per side of the 3D state.
CELLS = 16

#: Fixed steps of the run.
NUM_STEPS = 6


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
    Start the two worker processes on a free localhost port and wait for both (each on half of the cores this
    process may use); kill both after ``timeout`` seconds.

    Returns ``(exit codes, logs, timed_out)``; the logs are the text of ``WORKDIR/proc0.log`` and ``proc1.log``.
    """
    workdir = Path(workdir).resolve()
    workdir.mkdir(parents=True, exist_ok=False)
    (workdir / "shared").mkdir()
    with socket.socket() as probe:
        probe.bind(("localhost", 0))
        port = probe.getsockname()[1]
    environment = dict(os.environ)
    environment.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    environment.pop("ASTRONOMIX_DIAG_LOG", None)
    environment.pop("ASTRONOMIX_STATUS_EVERY_PCT", None)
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
        OPEN_BOUNDARY,
        BackendConfig,
        BoundarySettings,
        BoundarySettings1D,
        SimulationConfig,
        SimulationParams,
        construct_primitive_state,
        finalize_config,
        get_registered_variables,
        time_integration,
    )
    from astronomix.parallel import barrier
    from astronomix.time_stepping._diagnostics_monitor import _show_diagnostics

    rank = jax.process_index()
    shared = Path(arguments.workdir).resolve() / "shared"

    def result(name, value):
        print(f"RESULT {name} {json.dumps(value)}", flush=True)

    print(f"astronomix from {Path(astronomix.__file__).parent}; process {rank} of {jax.process_count()}", flush=True)

    # the printer called on the host of both processes
    os.environ["ASTRONOMIX_DIAG_LOG"] = str(shared / "direct.log")
    print("BEGIN direct", flush=True)
    location = np.array([1, 2, 3], np.int32)
    _show_diagnostics(0.5, 1.0, 1.0, 1.0, 1.0, False, 2.0, location, total_mass=3.0)
    _show_diagnostics(0.6, np.nan, 1.0, 1.0, 1.0, True, 2.0, location, total_mass=3.0)
    print("END direct", flush=True)
    barrier("diagnostics_monitor_test:direct")

    # a run split over the two processes
    os.environ["ASTRONOMIX_DIAG_LOG"] = str(shared / "run.log")
    boundary = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
    config = SimulationConfig(
        solver_mode=FINITE_DIFFERENCE,
        backend_config=BackendConfig(backend=NATIVE_JAX),
        dimensionality=3,
        box_size=1.0,
        num_cells=CELLS,
        boundary_settings=BoundarySettings(boundary, boundary, boundary),
        fixed_timestep=True,
        num_timesteps=NUM_STEPS,
        monitor_diagnostics=True,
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
    mesh = jax.make_mesh((1, 2, 1, 1), ("variable", "x", "y", "z"), axis_types=(AxisType.Auto,) * 4)
    sharding = NamedSharding(mesh, PartitionSpec("variable", "x", "y", "z"))
    initial_state = jax.make_array_from_callback(initial_host.shape, sharding, lambda index: initial_host[index])
    config = finalize_config(config, initial_state.shape)
    params = SimulationParams(t_end=0.006, C_cfl=0.8)

    print("BEGIN run", flush=True)
    final = time_integration(initial_state, config, params, registered_variables, sharding=sharding)
    final.block_until_ready()
    jax.effects_barrier()
    print("END run", flush=True)
    result("final_finite", bool(np.all(np.isfinite(
        np.asarray(multihost_utils.process_allgather(final, tiled=True))))))

    barrier("diagnostics_monitor_test:done")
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
