"""Round trip of cgols_final_to_checkpoint.py on the port (task G2).

The converter turns a run's final-state .npy into an Orbax checkpoint step. On the port it must write what the port's
own driver writes and reads, so this script

1. builds two tiny run folders under OUT (the JARVIS archive layout ``<run>/final/cgols_final_state_<tag>.npy`` +
   ``<run>/frames/frame_*.npz``) from a port smoke run: the float32 state as written, and the same state as float64;
2. runs the converter on both (as a subprocess, exactly as on JARVIS);
3. reads each written step back with the port's ``load_loop_checkpoint`` and ``restart_from_latest_checkpoint``
   (float64 under ``jax_enable_x64``) and requires the state bit for bit, the dtype, the time, and a checkpoint tree
   that the driver's format check (``cgols._restart_step``) accepts;
4. ``--driver``: resumes cgols.py once from the source run's own checkpoint and once from the converted one (same
   step, same settings, CPU, Pallas interpreted) and requires the two final states to be bit-identical.

    JAX_PLATFORMS=cpu PYTHONPATH=<worktree>/pytests/self_gravity/cgols/gpuq/autocvd_shim:<worktree> \\
        python port/g2/final_to_checkpoint_roundtrip.py --source /path/to/port_smoke/A --tag _portA --out OUT [--driver]

``--source`` is a run folder of ``port_smoke.sh`` (``data/final/``, ``data/cgols_checkpoints<tag>/``,
``cgols_snapshots<tag>/``). OUT must not exist; nothing outside OUT is written.
"""

import argparse
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.dirname(os.path.dirname(HERE))
CGOLS_DIR = os.path.join(WORKTREE, "pytests", "self_gravity", "cgols")

READ_BACK = r'''
import os, sys
import numpy as np
x64 = sys.argv[3] == "1"
import jax
jax.config.update("jax_enable_x64", x64)
sys.path.insert(0, sys.argv[4])
import cgols
from astronomix import restart_from_latest_checkpoint, SimulationParams
from astronomix._snapshotting._orbax_storage import load_loop_checkpoint
directory, npy = sys.argv[1], sys.argv[2]
reference = np.load(npy)
checkpoint = load_loop_checkpoint(directory)
state, params, restart = restart_from_latest_checkpoint(directory, SimulationParams())
cgols.RESTART_STEP = ""
step = cgols._restart_step(directory)  # the driver's format check; exits on a tree it refuses
same = lambda a: a.dtype == reference.dtype and a.shape == reference.shape and np.array_equal(np.asarray(a), reference)
ok = same(checkpoint.primitive_state) and same(state) and restart.driving_state is None
ok = ok and float(params.t_start) == float(checkpoint.time) and step == checkpoint.step
print(f"READBACK {'OK' if ok else 'FAIL'}: step {checkpoint.step}, {np.asarray(state).dtype} {state.shape}, "
      f"t {checkpoint.time!r}, num_iterations {checkpoint.num_iterations!r}, driver step {step}")
sys.exit(0 if ok else 1)
'''


def make_run(out, source, tag, name, dtype):
    """A run folder in the archive layout, from the port smoke run ``source``."""
    run = os.path.join(out, "model_A", "32", name)
    os.makedirs(os.path.join(run, "final"))
    state = np.load(os.path.join(source, "data", "final", f"cgols_final_state{tag}.npy")).astype(dtype)
    npy = os.path.join(run, "final", f"cgols_final_state_{name}.npy")
    np.save(npy, state)
    shutil.copytree(os.path.join(source, f"cgols_snapshots{tag}"), os.path.join(run, "frames"))
    return run, npy


def run_driver(out, name, env_extra):
    """cgols.py (a copy in its own folder, so its outputs stay there) with env_extra; returns the final state."""
    folder = os.path.join(out, name)
    os.makedirs(folder)
    shutil.copy(os.path.join(CGOLS_DIR, "cgols.py"), folder)
    env = dict(os.environ, **env_extra)
    with open(os.path.join(out, f"{name}.log"), "w") as log:
        rc = subprocess.call([sys.executable, "cgols.py"], cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT)
    if rc != 0:
        raise SystemExit(f"FAIL driver run {name}: exit {rc}, see {out}/{name}.log")
    return np.load(os.path.join(folder, "data", "final", f"cgols_final_state{env_extra['CGOLS_RUN_TAG']}.npy"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", required=True, help="a port_smoke.sh run folder, e.g. <smoke>/A")
    parser.add_argument("--tag", required=True, help="its run tag, e.g. _portA")
    parser.add_argument("--out", required=True, help="output folder (must not exist)")
    parser.add_argument("--driver", action="store_true", help="also resume cgols.py from both checkpoints")
    args = parser.parse_args()
    if os.path.exists(args.out):
        raise SystemExit(f"{args.out} exists")
    out = os.path.abspath(args.out)
    os.makedirs(out)
    # The driver's module copy for the format check (importing it creates nothing until a run starts).
    cgols_copy = os.path.join(out, "cgols_module")
    os.makedirs(cgols_copy)
    shutil.copy(os.path.join(CGOLS_DIR, "cgols.py"), cgols_copy)

    failures = 0
    runs = {}
    for name, dtype, x64 in (("portRT32", np.float32, "0"), ("portRT64", np.float64, "1")):
        run, npy = make_run(out, args.source, args.tag, name, dtype)
        log = os.path.join(out, "convert.tsv")
        rc = subprocess.call(
            [sys.executable, os.path.join(CGOLS_DIR, "cgols_final_to_checkpoint.py"), "--run", run, "--log", log]
        )
        if rc != 0:
            print(f"FAIL converter on {run}: exit {rc}")
            failures += 1
            continue
        env = dict(os.environ, CGOLS_X64=x64, CGOLS_DIM="32", CGOLS_RUN_TAG="_portRTcheck")
        rc = subprocess.call(
            [sys.executable, "-c", READ_BACK, os.path.join(run, "checkpoints"), npy, x64, cgols_copy], env=env
        )
        failures += rc != 0
        runs[name] = run

    if args.driver and "portRT32" in runs:
        steps = sorted(int(e) for e in os.listdir(os.path.join(runs["portRT32"], "checkpoints")) if e.isdigit())
        step = str(steps[-1])
        common = {
            "CGOLS_DIM": "32",
            "CGOLS_IC_MODE": "insitu",
            "CGOLS_PALLAS_INTERPRET": "1",
            "CGOLS_EMISSION_FRAMES": "0",
            # one more frame interval past the source run's end (0.08 of 75 Myr, 4 frames): 6 -> 7.5 Myr
            "CGOLS_END_FRACTION": "0.1",
            "CGOLS_NUM_SNAPSHOTS": "5",
            "CGOLS_RESTART_STEP": step,
        }
        original = run_driver(
            out,
            "resume_original",
            dict(common, CGOLS_RUN_TAG="_portRTo",
                 CGOLS_RESTART_FROM=os.path.join(os.path.abspath(args.source), "data", f"cgols_checkpoints{args.tag}")),
        )
        converted = run_driver(
            out,
            "resume_converted",
            dict(common, CGOLS_RUN_TAG="_portRTc", CGOLS_RESTART_FROM=os.path.join(runs["portRT32"], "checkpoints")),
        )
        same = original.dtype == converted.dtype and np.array_equal(original, converted)
        print(f"DRIVER {'OK' if same else 'FAIL'}: resumed from step {step} of the source run and of the converted "
              f"checkpoint, final states bit-identical: {same}")
        failures += not same

    print("ALL PASS" if failures == 0 else f"{failures} FAIL")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
