"""Turn a CGOLS final-state .npy into an Orbax checkpoint step, bit for bit.

Storage clean-up of the CGOLS archive on JARVIS (2026-12-15): every run keeps
its full states only as Orbax checkpoints. Runs whose final state exists only
as ``<run>/final/cgols_final_state<tag>.npy`` (seeds, variants, the N sweep)
get it written as ``<run>/checkpoints/<step>/`` instead, so the ``final/``
folders can go. The new step holds

  primitive_state   the .npy array, same dtype and shape (zstd, like the runs)
  time              the run's end time in code units (dtype of the run's checkpoints)
  num_iterations    -1: unknown (the .npy does not store it)

and no PRNG key: analysis scripts read only ``primitive_state`` and ``time``.
``<step>`` is the index of the run's last frame (60 for a 75 Myr run), the
time is that frame's ``time_myr``.

Format: this tree is the loop checkpoint of the upstream-API astronomix (the
port, 2026-12): ``time``, ``primitive_state``, ``num_iterations`` and, for
turbulence-driven runs only, ``turbulence_driving`` (CGOLS runs have none), with
the dtypes the port writes (float32 / int32, float64 / int64 for x64 states).
So the port's ``load_loop_checkpoint`` / ``restart_from_latest_checkpoint`` and
cgols.py's restart read such a step (port/g2/final_to_checkpoint_roundtrip.py:
bit for bit, and a resumed run equals one resumed from the run's own
checkpoint). The fork's old astronomix (before the port) wanted a ``key_data``
leaf and cannot restore it; its own checkpoints (``key_data`` / ``forcing``)
are still read by every tensorstore-based analysis script, but cgols.py on the
port refuses to resume from them.

After writing, the step is read back through tensorstore (the path every
analysis script uses) and compared with the .npy (np.array_equal, and the
time). The .npy is never touched; one TSV line per run goes to --log, and a
``CONVERTED_FROM_FINAL.txt`` note (source, md5, time) next to the step dirs.

CPU only, numpy + jax + orbax + tensorstore (no astronomix import). Usage:

    python cgols_final_to_checkpoint.py --run model_A/256/A256s1 --log convert.tsv
    python cgols_final_to_checkpoint.py --runs-file runs.txt --log convert.tsv
"""

import argparse
import glob
import hashlib
import os
import time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
# ruff: noqa: E402

import numpy as np

#: 1 kpc / (100 km/s) in Myr, the CGOLS code time unit (cgols.py CodeUnits).
CODE_TIME_MYR = 9.777922216807891
#: Chunk size of the written state: bounded so a 1024^3 state is not one chunk.
CHUNK_BYTES = 256 * 2**20


def md5_of(path, block=64 * 2**20):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        while chunk := handle.read(block):
            digest.update(chunk)
    return digest.hexdigest()


def run_frames(run):
    """The run's frame files: ``<run>/frames`` or ``<model>/_*/<tag>/`` (diagnostics, sweeps)."""
    tag = os.path.basename(run.rstrip("/"))
    base = os.path.dirname(os.path.dirname(run.rstrip("/")))
    files = sorted(glob.glob(os.path.join(run, "frames", "frame_*.npz")))
    if not files:
        files = sorted(glob.glob(os.path.join(base, "_*", tag, "frame_*.npz")))
    return files


def open_array(step_directory, name):
    import tensorstore

    return tensorstore.open(
        {
            "driver": "zarr",
            "kvstore": {"driver": "ocdbt", "base": f"file://{os.path.abspath(step_directory)}/", "path": name},
        }
    ).result()


def convert(run, log_path, dry_run=False):
    run = run.rstrip("/")
    tag = os.path.basename(run)
    source = os.path.join(run, "final", f"cgols_final_state_{tag}.npy")
    if not os.path.isfile(source):
        raise SystemExit(f"{run}: no {source}")
    frames = run_frames(run)
    if not frames:
        raise SystemExit(f"{run}: no frames, end time unknown; not converted")
    with np.load(frames[-1]) as frame:
        time_myr = float(frame["time_myr"])
    step = len(frames) - 1
    checkpoint_root = os.path.join(run, "checkpoints")
    step_directory = os.path.join(checkpoint_root, str(step))
    if os.path.exists(step_directory):
        raise SystemExit(f"{run}: {step_directory} exists already; not overwritten")

    state = np.load(source, mmap_mode="r")  # header only until the dry run is past
    time_dtype = np.float64 if state.dtype == np.float64 else np.float32
    iteration_dtype = np.int64 if state.dtype == np.float64 else np.int32
    time_code = time_dtype(time_myr / CODE_TIME_MYR)
    print(f"{run}: {state.shape} {state.dtype} -> {step_directory} (t = {time_myr:g} Myr = {time_code!r})", flush=True)
    if dry_run:
        return

    start = time.perf_counter()
    state = np.array(state)  # the whole state in memory (41 GB for a 1024^3 FV run)
    source_md5 = md5_of(source)
    import jax

    # JAX is 32-bit by default and would silently write an fp64 state as fp32.
    jax.config.update("jax_enable_x64", state.dtype == np.float64)
    import jax.numpy as jnp
    import orbax.checkpoint as ocp

    tree = {
        "primitive_state": jnp.asarray(state),
        "time": jnp.asarray(time_code),
        "num_iterations": jnp.asarray(iteration_dtype(-1)),
    }
    save_args = {
        "primitive_state": ocp.SaveArgs(chunk_byte_size=CHUNK_BYTES),
        "time": ocp.SaveArgs(),
        "num_iterations": ocp.SaveArgs(),
    }
    os.makedirs(checkpoint_root, exist_ok=True)
    checkpointer = ocp.Checkpointer(ocp.StandardCheckpointHandler())
    try:
        checkpointer.save(os.path.abspath(step_directory), args=ocp.args.StandardSave(tree, save_args=save_args))
    finally:
        checkpointer.close()
    del tree

    stored = open_array(step_directory, "primitive_state")
    stored_time = open_array(step_directory, "time").read().result()
    identical = (
        stored.dtype.numpy_dtype == state.dtype
        and tuple(stored.shape) == state.shape
        and np.array_equal(stored.read().result(), state)
        and stored_time == time_code
    )
    written_bytes = sum(
        os.path.getsize(os.path.join(directory, name))
        for directory, _, names in os.walk(step_directory)
        for name in names
    )
    line = "\t".join(
        str(value)
        for value in (
            run,
            source,
            source_md5,
            os.path.getsize(source),
            step_directory,
            step,
            time_myr,
            repr(float(time_code)),
            written_bytes,
            "IDENTICAL" if identical else "MISMATCH",
            f"{time.perf_counter() - start:.1f}",
        )
    )
    with open(log_path, "a") as log:
        log.write(line + "\n")
    with open(os.path.join(checkpoint_root, "CONVERTED_FROM_FINAL.txt"), "a") as note:
        note.write(
            f"step {step} written {time.strftime('%Y-%m-%d %H:%M')} from {os.path.basename(source)} "
            f"(md5 {source_md5}) by cgols_final_to_checkpoint.py; t = {time_myr:g} Myr; "
            f"num_iterations -1 = unknown, no PRNG key (upstream-API checkpoint format); read-back "
            f"{'bit-identical' if identical else 'MISMATCH'}\n"
        )
    print(f"  {'IDENTICAL' if identical else 'MISMATCH'}: {written_bytes / 1e9:.2f} GB written", flush=True)
    if not identical:
        raise SystemExit(f"{run}: read-back differs from {source}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", action="append", default=[], help="run directory, e.g. model_A/256/A256s1")
    parser.add_argument("--runs-file", help="file with one run directory per line")
    parser.add_argument("--log", required=True, help="TSV log, one line per converted run (appended)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    runs = list(args.run)
    if args.runs_file:
        with open(args.runs_file) as handle:
            runs += [line.strip() for line in handle if line.strip() and not line.startswith("#")]
    skipped = []
    for run in runs:
        try:
            convert(run, args.log, args.dry_run)
        except SystemExit as reason:  # this run only; the rest still go
            print(f"SKIPPED {reason}", flush=True)
            skipped.append(str(reason))
    if skipped:
        raise SystemExit(f"{len(skipped)} run(s) not converted:\n" + "\n".join(skipped))


if __name__ == "__main__":
    main()
