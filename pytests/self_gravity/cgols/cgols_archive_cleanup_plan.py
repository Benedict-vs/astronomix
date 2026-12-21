"""Write the delete / move / thinning scripts of the JARVIS CGOLS archive clean-up (2026-12-15).

Checks first, deletes nothing itself: it writes shell scripts with one explicit
path per line for the user to read and run.

  1. every final .npy whose run has checkpoint 60 is compared with it value by value
     (x-slab by slab); only identical ones are listed for deletion;
  2. final .npy files converted by cgols_final_to_checkpoint.py (IDENTICAL in its TSV log);
  3. A1024fv <- A1024fvr merge: all frames md5-equal, and fvr's checkpoints 24/48/60
     equal fv's (whole arrays); then fv's own checkpoints go, fvr's move in, fvr goes;
  4. the still render volumes (regenerable from kept checkpoints);
  5. thin_5myr.sh: every checkpoint dir keeps k % 4 == 0 plus its newest step.

Output in --out: verify.tsv, cleanup.sh, thin_5myr.sh, summary.txt.
Run on JARVIS from the archive root (/home/bschuber/asgard). CPU only, numpy + tensorstore.

    python cgols_archive_cleanup_plan.py --out ~/asgard_work/cleanup_20261215 \
        --convert-log ~/asgard_work/final2ckpt/convert.tsv
"""

import argparse
import glob
import hashlib
import os

import numpy as np
import tensorstore

KEEP_EVERY = 4  # 5 Myr at 1.25 Myr per checkpoint step
STILL_RENDERS = ("model_A/2048/A2048/renders/f1", "model_C/1024/C1024n1000/renders/f1")
MERGE = ("model_A/1024/A1024fv", "model_A/1024/A1024fvr")


def open_state(step_directory):
    return tensorstore.open(
        {
            "driver": "zarr",
            "kvstore": {"driver": "ocdbt", "base": f"file://{os.path.abspath(step_directory)}/", "path": "primitive_state"},
            "context": {
                "cache_pool": {"total_bytes_limit": 0},
                "data_copy_concurrency": {"limit": 8},
                "file_io_concurrency": {"limit": 8},
            },
        }
    ).result()


def arrays_equal(first, second, slab=64):
    """Value-by-value equality of two (vars, x, y, z) arrays (npy memmap or tensorstore), x-slab by slab."""
    if tuple(first.shape) != tuple(second.shape):
        return False
    for start in range(0, first.shape[1], slab):
        part = slice(start, min(start + slab, first.shape[1]))
        a = first[:, part]
        b = second[:, part]
        a = a.read().result() if hasattr(a, "read") else np.asarray(a)
        b = b.read().result() if hasattr(b, "read") else np.asarray(b)
        if a.dtype != b.dtype or not np.array_equal(a, b):
            return False
    return True


def md5_of(path):
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        while chunk := handle.read(64 * 2**20):
            digest.update(chunk)
    return digest.hexdigest()


def size_of(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    return sum(os.path.getsize(os.path.join(d, n)) for d, _, names in os.walk(path) for n in names)


def steps_of(checkpoint_root):
    return sorted(int(e) for e in os.listdir(checkpoint_root) if e.isdigit()) if os.path.isdir(checkpoint_root) else []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True)
    parser.add_argument("--convert-log", required=True)
    args = parser.parse_args()
    os.makedirs(args.out, exist_ok=True)
    verify = open(os.path.join(args.out, "verify.tsv"), "w")
    removals = []  # (path, bytes, reason)
    problems = []

    # 1 + 2: final states
    converted = {}
    with open(args.convert_log) as log:
        for line in log:
            fields = line.rstrip("\n").split("\t")
            if len(fields) >= 10:
                converted[fields[1]] = fields[9]  # last verdict wins (A512fvf64 was redone)
    finals = sorted(glob.glob("model_*/*/*/final/*.npy") + glob.glob("chemistry/*/*/final/*.npy"))
    for npy in finals:
        run = os.path.dirname(os.path.dirname(npy))
        if converted.get(npy) == "IDENTICAL":
            verify.write(f"final\t{npy}\tconverted\tIDENTICAL\n")
            removals.append((npy, os.path.getsize(npy), "final .npy converted to a checkpoint (bit-identical)"))
            continue
        step60 = os.path.join(run, "checkpoints", "60")
        if not os.path.isdir(step60):
            verify.write(f"final\t{npy}\tno checkpoint\tKEPT\n")
            continue
        identical = arrays_equal(np.load(npy, mmap_mode="r"), open_state(step60))
        verify.write(f"final\t{npy}\tvs {step60}\t{'IDENTICAL' if identical else 'DIFFERENT'}\n")
        verify.flush()
        print(f"{npy}: {'IDENTICAL' if identical else 'DIFFERENT'}", flush=True)
        if identical:
            removals.append((npy, os.path.getsize(npy), "final .npy identical to checkpoint 60"))
        else:
            problems.append(f"{npy} differs from {step60}: kept")

    # 3: A1024fv <- A1024fvr
    keep_run, rerun = MERGE
    moves = []
    frames_keep = sorted(glob.glob(os.path.join(keep_run, "frames", "frame_*.npz")))
    frames_rerun = sorted(glob.glob(os.path.join(rerun, "frames", "frame_*.npz")))
    frames_ok = [os.path.basename(p) for p in frames_keep] == [os.path.basename(p) for p in frames_rerun] and all(
        md5_of(a) == md5_of(b) for a, b in zip(frames_keep, frames_rerun)
    )
    shared = sorted(set(steps_of(os.path.join(keep_run, "checkpoints"))) & set(steps_of(os.path.join(rerun, "checkpoints"))))
    ckpts_ok = all(
        arrays_equal(open_state(os.path.join(keep_run, "checkpoints", str(k))), open_state(os.path.join(rerun, "checkpoints", str(k))))
        for k in shared
    )
    verify.write(f"merge\t{rerun} -> {keep_run}\tframes {len(frames_keep)} md5-equal={frames_ok}; shared ckpts {shared} equal={ckpts_ok}\n")
    print(f"merge: frames equal {frames_ok}, checkpoints {shared} equal {ckpts_ok}", flush=True)
    if frames_ok and ckpts_ok:
        for k in steps_of(os.path.join(keep_run, "checkpoints")):
            path = os.path.join(keep_run, "checkpoints", str(k))
            removals.append((path, size_of(path), f"{os.path.basename(keep_run)} checkpoint, identical copy in {os.path.basename(rerun)}"))
        moves.append((os.path.join(rerun, "checkpoints"), os.path.join(keep_run, "checkpoints")))
        removals.append((os.path.join(rerun, "frames"), size_of(os.path.join(rerun, "frames")), "frames md5-identical to A1024fv"))
    else:
        problems.append("A1024fv / A1024fvr not identical: merge left out")

    # 4: still render volumes
    for path in STILL_RENDERS:
        if os.path.isdir(path):
            removals.append((path, size_of(path), "still render volume, regenerable from kept checkpoints"))

    # 5: thinning list (state after the merge: A1024fvr's checkpoints count as A1024fv's)
    thin = []
    for root in sorted(glob.glob("model_*/*/*/checkpoints") + glob.glob("chemistry/*/*/checkpoints")):
        if frames_ok and ckpts_ok and root.startswith(keep_run + "/"):
            continue  # fv's own checkpoints are removed by cleanup.sh
        steps = steps_of(root)
        if not steps:
            continue
        target = os.path.join(keep_run, "checkpoints") if (frames_ok and ckpts_ok and root.startswith(rerun + "/")) else root
        for k in steps:
            if k % KEEP_EVERY and k != steps[-1]:
                thin.append((os.path.join(target, str(k)), size_of(os.path.join(root, str(k)))))
    verify.close()

    cleanup = os.path.join(args.out, "cleanup.sh")
    with open(cleanup, "w") as script:
        script.write("#!/bin/bash\n# CGOLS archive clean-up 2026-12-15 (generated by cgols_archive_cleanup_plan.py, see verify.tsv)\n")
        script.write("set -euo pipefail\ncd /home/bschuber/asgard\nLOG=/home/bschuber/asgard/CLEANUP_2026-12-15.log\n")
        script.write('echo "$(date -Is) cleanup start" >> $LOG\n')
        for path, size, reason in removals:
            script.write(f"rm -r -- '{path}' && echo \"$(date -Is) deleted {path} ({size} B): {reason}\" >> $LOG\n")
        for source, target in moves:
            # The target's own steps were removed above; drop its now-empty dir, otherwise
            # mv puts the source INSIDE it (target/checkpoints/checkpoints, as on 2026-12-17).
            script.write(f"rmdir -- '{target}'\n")
            script.write(f"mv -T -- '{source}' '{target}' && echo \"$(date -Is) moved {source} -> {target}\" >> $LOG\n")
            script.write(f"rmdir -- '{os.path.dirname(source)}/final' 2>/dev/null || true\n")
            script.write(f"rmdir -- '{os.path.dirname(source)}' && echo \"$(date -Is) removed empty {os.path.dirname(source)}\" >> $LOG\n")
        script.write("find model_* chemistry -maxdepth 4 -type d -name final -empty -print -delete >> $LOG\n")
        script.write('echo "$(date -Is) cleanup done" >> $LOG\n')
    thin_script = os.path.join(args.out, "thin_5myr.sh")
    with open(thin_script, "w") as script:
        script.write("#!/bin/bash\n# Thin every checkpoint dir to 5 Myr (k % 4 == 0) + its newest step. Run AFTER cleanup.sh.\n")
        script.write("set -euo pipefail\ncd /home/bschuber/asgard\nLOG=/home/bschuber/asgard/THINNING_2026-12-15.log\n")
        script.write(f"[ -d '{rerun}' ] && {{ echo 'run cleanup.sh first ({rerun} still exists)'; exit 1; }}\n")
        script.write('echo "$(date -Is) start" >> $LOG\n')
        for path, size in thin:
            script.write(f"rm -r -- '{path}' && echo \"$(date -Is) deleted {path} ({size} B)\" >> $LOG\n")
        script.write('echo "$(date -Is) done" >> $LOG\n')
    os.chmod(cleanup, 0o755)
    os.chmod(thin_script, 0o755)

    with open(os.path.join(args.out, "summary.txt"), "w") as summary:
        groups = {}
        for _, size, reason in removals:
            groups.setdefault(reason, [0, 0])
            groups[reason][0] += 1
            groups[reason][1] += size
        for reason, (count, size) in groups.items():
            summary.write(f"cleanup.sh  {count:4d} x  {size / 1e12:7.3f} TB  {reason}\n")
        summary.write(f"cleanup.sh  moves: {moves}\n")
        summary.write(f"thin_5myr.sh {len(thin):4d} x  {sum(s for _, s in thin) / 1e12:7.3f} TB  checkpoint steps not on the 5 Myr grid\n")
        for problem in problems:
            summary.write(f"PROBLEM: {problem}\n")
    print(open(os.path.join(args.out, "summary.txt")).read())


if __name__ == "__main__":
    main()
