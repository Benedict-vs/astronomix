"""Run cgols.py as one of several JAX processes on the CPU (gloo collectives).

A local stand-in for the multi-process launch (srun, one process per GPU) of
the driver: ``jax.distributed.initialize`` runs here with an explicit
coordinator, before cgols.py (and therefore astronomix, whose import creates
the JAX backend) is imported, and cgols.py then takes its multi-process path
(``CGOLS_DISTRIBUTED=1``: no autocvd, in-situ IC, split from the device count
unless ``CGOLS_SHARD_SPLIT`` is set). Used by port_smoke.sh; see the memory
note "cgols-multiprocess-cpu-testing" for the recipe it follows.

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=1 \\
        python _cgols_multiprocess_cpu.py --coordinator localhost:PORT \\
        --num-processes 2 --process-id I [--script PATH/cgols.py]

``--script`` defaults to the cgols.py next to this file. Outputs land next to
the script that runs (its SCRIPT_DIR), as for a direct run.
"""

import argparse
import os
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--coordinator", required=True, help="host:port of process 0")
    parser.add_argument("--num-processes", type=int, required=True)
    parser.add_argument("--process-id", type=int, required=True)
    parser.add_argument(
        "--script",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "cgols.py"),
        help="the cgols.py to run (default: the one next to this file)",
    )
    args = parser.parse_args()

    os.environ["CGOLS_DISTRIBUTED"] = "1"

    import jax

    jax.config.update("jax_cpu_collectives_implementation", "gloo")
    jax.distributed.initialize(
        coordinator_address=args.coordinator,
        num_processes=args.num_processes,
        process_id=args.process_id,
    )
    script = os.path.abspath(args.script)
    sys.argv = [script]
    # The directory of the script first on the path, as for `python cgols.py`
    # (cgols.py imports its neighbours lazily, e.g. cgols_chemistry).
    sys.path.insert(0, os.path.dirname(os.path.realpath(script)))
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        jax.distributed.shutdown()


if __name__ == "__main__":
    main()
