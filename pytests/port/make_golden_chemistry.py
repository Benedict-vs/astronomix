"""
Write the golden results of the chemistry tests (``test_chemistry_port.py``, ``port/PORT_SPEC.md`` D9, task M3).

Run with the FORK's library (main checkout) first on the path, on the CPU, with a Python that has diffrax and
(for the per-cell kernel) gradsolve and warp-lang, e.g. the chemistry environment of the CGOLS runs::

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 WARP_CACHE_PATH=<scratch>/warp_cache \\
        PYTHONPATH=/export/home/bschuber/astronomix taskset -c 96-127 /export/scratch/bschuber/envs/chemenv/bin/python \\
        pytests/port/make_golden_chemistry.py <scratch directory>

(32 CPU threads: XLA:CPU splits its loops by the number of threads, so a run on another number of threads can differ
in the last place of a few cells; the tests allow a few units in the last place, see ``test_chemistry_port.py``.)

The scratch directory takes the network file and the emulator of the cases. In 64-bit floats, for the cases of
``_chemistry_cases.py``:

* (a) ``reaction/<case>``: the state after the library's once-per-step update with the chemistry (main:
  ``_iteration_level_updates``) for every reaction solver (vmapped Kvaerno5, per-cell kernel, emulator, stiff-core
  hybrid), with a radiation field per cell, with sub-cycling (due, skipped, density gate), with dual energy;
* (b) ``transport/<case>/...``: the advected abundances, the density the sources add and the reattached species of
  one step of the species transport, each from a fixed input; ``evolve/<case>``: one whole LSRK4 step of
  ``_evolve_state_fd``;
* (c) ``registry/<case>``: the registry fields of ``REGISTRY_FIELDS`` for the layouts of ``REGISTRY_CASES``;
* (d) ``boundary/<case>``: the final state of a short run with open boundaries (ghost cells), with inflow and with
  outflow on every side, on the fork's four ghost layers;
* ``clock/...``: a short run with chemistry sub-cycling, its final state and the time steps of its reactions.

Recorded with the commit and the path of the library (``meta/...``). Output: ``golden/chemistry_main.npz``.
"""

# general
import os
import subprocess
import sys

# jax
import jax

jax.config.update("jax_enable_x64", True)

# numerics
import numpy as np  # noqa: E402

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _chemistry_cases as cases  # noqa: E402

GOLDEN_DIR = os.path.join(_HERE, "golden")
OUTPUT = os.path.join(GOLDEN_DIR, "chemistry_main.npz")


def _library_commit():
    """The commit of the checkout the imported ``astronomix`` comes from, and whether its library is clean."""
    import astronomix

    package = os.path.dirname(os.path.abspath(astronomix.__file__))
    commit = subprocess.run(
        ["git", "-C", package, "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    dirty = subprocess.run(
        ["git", "-C", package, "status", "--porcelain", "--", "."], capture_output=True, text=True, check=True
    ).stdout.strip()
    return package, commit, dirty


def main(scratch):
    if cases.IS_PORT:
        raise SystemExit("run this with the fork's library (main checkout) first on PYTHONPATH")
    os.makedirs(scratch, exist_ok=True)
    package, commit, dirty = _library_commit()
    print(f"astronomix from {package} at {commit}{' (library modified!)' if dirty else ''}")
    results = {
        "meta/library": np.asarray(package),
        "meta/commit": np.asarray(commit),
        "meta/library_clean": np.asarray(not dirty),
        "meta/jax": np.asarray(jax.__version__),
        "meta/cpu_threads": np.asarray(len(os.sched_getaffinity(0))),
    }

    for name in cases.REACTION_CASES:
        print(f"reaction {name}")
        state = cases.reaction_case(scratch, name)[3]
        results[f"reaction/{name}/input"] = np.asarray(state)
        results[f"reaction/{name}/output"] = np.asarray(cases.per_step_reaction(scratch, name))

    for name in cases.TRANSPORT_CASES:
        print(f"transport {name}")
        abundances, source_density, reattached = cases.transport_pieces(name)
        results[f"transport/{name}/abundances"] = np.asarray(abundances)
        if source_density is not None:
            results[f"transport/{name}/source_density"] = np.asarray(source_density)
        results[f"transport/{name}/reattached"] = np.asarray(reattached)
        results[f"evolve/{name}"] = np.asarray(cases.evolve_one_step(name))

    for name in cases.REGISTRY_CASES:
        results[f"registry/{name}"] = cases.registry_layout(name)
    results["registry/fields"] = np.asarray(cases.REGISTRY_FIELDS)

    for name in cases.BOUNDARY_CASES:
        print(f"boundary {name}")
        results[f"boundary/{name}"] = np.asarray(cases.boundary_run(name))

    print("clock")
    final, calls = cases.clock_run()
    results["clock/final"] = final
    results["clock/reaction_steps"] = calls

    os.makedirs(GOLDEN_DIR, exist_ok=True)
    np.savez_compressed(OUTPUT, **results)
    print(f"wrote {OUTPUT} ({len(results)} arrays)")


if __name__ == "__main__":
    main(sys.argv[1])
