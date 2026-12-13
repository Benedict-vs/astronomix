#!/bin/bash
# Jade (gpu-b200) copy of run_horeka_2048.sh: same parameter set and launch
# path, partition gpu-b200 (4x GB200 186 GB per node, aarch64) and the
# horeka2arm site branch (env astro-arm). See run_horeka_2048.sh for the notes.
# Used for B2048 (jobs 144754 + 146535, 12-07..12-09, with --exclusive then).
#SBATCH --job-name=cgols_2048
#SBATCH --account=hk-project-pai00101
#SBATCH --partition=gpu-b200
#SBATCH --time=48:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
# No --exclusive (2026-12-12): HoreKa bills an exclusive job for every core of
# its nodes (192 per H200 node, 144 per B200 node), and the project grants only
# 19 CPU-h per GPU-h. --gres=gpu:4 keeps all four GPUs, --mem=0 all memory;
# 4 tasks x 8 cores are billed. _site_env.sh passes the 8 cores on to srun.

#SBATCH --nodes=8
#SBATCH --ntasks-per-node=4
#SBATCH --gres=gpu:4

#SBATCH --output=cgols_%j.out
#SBATCH --error=cgols_%j.err

# Production 2048^2 x 4096 CGOLS run on HoreKa 2 Ruby (gpu-h200): 32x H200
# across 8 of its 13 nodes, one process per GPU, 75 Myr, adiabatic A-series
# (pure hydro, no cooling), split (1, 8, 4, 1).
#
#   sbatch --export=ALL,CGOLS_RUN_TAG=_A2048 run_horeka_2048.sh    # leg 1, fresh
#   sbatch --export=ALL,CGOLS_RUN_TAG=_A2048,CGOLS_RESTART_FROM=latest \
#          run_horeka_2048.sh                                      # legs 2, 3, ...
#
# Every leg uses the SAME tag: a resumed leg continues the checkpoint numbering,
# the frame numbering, the diag log and the run's frame grid, so one run is one
# directory each. Full states: one Orbax checkpoint per frame (344 GB at 2048);
# CGOLS_CHECKPOINT_KEEP=0 keeps all of them, CGOLS_CHECKPOINT_ARCHIVE_EVERY=k
# keeps every k-th on top of the newest CGOLS_CHECKPOINT_KEEP.
#
# This file is only the production PARAMETER SET; all of the launch mechanics
# (environment, preflight banner, workspace check, srun flags, NCCL watchdog)
# live in run_cgols_multinode.sh + _site_env.sh, so a bench run or a different
# node count reuses exactly the same code path.
#
# SIZING (extrapolated from the completed 1024/4x H200 run: 140.2 GB/device,
# ~3.13 s/step, 70,576 steps in 61.45 h):
#   per-device slice   256 x 512 x 4096   = 1.013x the 1024 run's padded cells
#   memory             ~127-129 GB/device vs the 147.7 GB cuda_async pool
#   steps              ~133-140k          (step count scales with dim)
#   wall               ~120-150 h         => 3-4 legs of 48 h, ~3,900-4,800 GPU-h
#                      (the per-device load equals the 1024 run's, so the
#                      unknown is the inter-node halo cost: Leonard's GH200
#                      weak scaling lost ~20% going 1 -> 8 nodes, i.e. ~4 s/step)
#   disk               ~344 GB/checkpoint; KEEP=4 + one in flight ~1.7 TB
#
# BEFORE COMMITTING THE SLOT, run the ladder (see the plan's section 5) - in
# particular the 20-step 2048 bench (run_cgols_bench.sh at these node counts)
# and READ ITS memory read-out. Note the memory_analysis printer labels MiB as
# "MB": the 1024 run's "133,723.81 MB" was 140.2 GB. The estimate above rests on
# a single measurement and sits only ~12 GB under the proven program size.
#
# Alternative if the Ruby queue is unobtainable: gpu-h100 (Teal), 16 of 21 nodes /
# 64 GPUs, split (1, 8, 8, 1) - ~65 of 94 GB/device, more headroom and fewer
# legs, but slower cards and only 22 such nodes exist.
#
# NOT usable: 48 GPUs / 12 nodes. Every shard count must divide 512 (2048/gx
# divisible by the Pallas block 4, 4096/gz by 8), i.e. must be a power of two.

export CGOLS_DIM=2048
export CGOLS_SHARD_SPLIT="(1, 8, 4, 1)"
export CGOLS_SITE="${CGOLS_SITE:-horeka2arm}"

# Empty unless overridden, so a bare sbatch is a fresh leg.
export CGOLS_RESTART_FROM="${CGOLS_RESTART_FROM:-}"
export CGOLS_RUN_TAG="${CGOLS_RUN_TAG:-}"

# Under sbatch this file runs as Slurm's spool copy
# (/var/spool/slurmd/job<id>/slurm_script), so BASH_SOURCE does not lead back to
# the repo; ask Slurm for the path that was submitted instead.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ ! -f "$HERE/_site_env.sh" ] && [ -n "${SLURM_JOB_ID:-}" ]; then
    _cmd="$(scontrol show job "$SLURM_JOB_ID" 2>/dev/null | sed -n 's/^ *Command=//p')"
    if [ -n "$_cmd" ]; then
        case "$_cmd" in /*) ;; *) _cmd="${SLURM_SUBMIT_DIR:-.}/$_cmd" ;; esac
        HERE="$(cd "$(dirname "$_cmd")" 2>/dev/null && pwd)"
    else
        HERE="${SLURM_SUBMIT_DIR:-}"
    fi
fi
if [ ! -f "$HERE/_site_env.sh" ]; then
    echo "ERROR: cannot locate the cgols directory (got '$HERE')" >&2
    exit 1
fi
exec "$HERE/run_cgols_multinode.sh"
