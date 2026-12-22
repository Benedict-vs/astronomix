#!/bin/bash
# CGOLS_TAG_PREFIX (optional, default empty): prefixes every run tag this runner sets (_port -> run tag _port_dev, IC file cgols_initial_state_port_d512.npy); tags and paths follow it.
#SBATCH --job-name=cgols_dev
#SBATCH --account=hk-project-pai00101
#SBATCH --partition=dev-gpu-h100
#SBATCH --time=00:30:00

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --mem=0

#SBATCH --output=cgols_dev_%j.out
#SBATCH --error=cgols_dev_%j.err

# Pipeline validation on the dev queue (~15 min): builds the 512 ICs if
# missing, then runs a 5-step fixed-dt benchmark through the production
# sharding path. Exercises everything the real run needs (modules, env,
# linker paths, autocvd under slurm, Pallas compile on Hopper, multi-GPU
# NCCL, workspace I/O) without the multi-hour commit.
# - run with: sbatch run_dev.sh   (from pytests/self_gravity/cgols/)
# - success: per-device memory analysis + elapsed-time printout, exit 0
#   (bench steps are fixed-dt, physically meaningless; no state is saved)
#
# Upstream port (task G2): HoreKa 2 (the legacy dev_accelerated-h100 queue and
# its CUDA module are gone with the old HoreKa): the environment comes from
# _site_env.sh (CGOLS_SITE, default horeka2) like every other runner, and
# PYTHONPATH=$REPO makes the job import the astronomix of THIS checkout, not the
# one the env's editable install points at.

export CGOLS_DIM=512
BENCH_SPLIT="(1, 2, 2, 1)"   # same shard layout as production, product = #GPUs

export CGOLS_SITE="${CGOLS_SITE:-horeka2}"
source "$SLURM_SUBMIT_DIR/_site_env.sh" || exit 1
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
cgols_preflight

# ICs go to the workspace, same as production:
#   ws_allocate cgols 60 && ln -s "$(ws_find cgols)" data
cd "$CGOLS_DIR" || exit 1
cgols_check_workspace || exit 1

# debugging
echo "Running on node: $SLURM_JOB_NODELIST"
echo "GPUs: $CUDA_VISIBLE_DEVICES"
nvidia-smi -L

# build the 512 ICs once, then a 5-step benchmark on the sharded path
P="${CGOLS_TAG_PREFIX:-}"   # run-tag prefix, e.g. _port: own run tag and own IC files
if [ -n "$P" ]; then export CGOLS_RUN_TAG="${P}_dev" CGOLS_IC_TAG="${P}_d${CGOLS_DIM}"; fi
IC_FILE="data/initial/cgols_initial_state${CGOLS_IC_TAG:-_d${CGOLS_DIM}}.npy"
[ -f "$IC_FILE" ] || CGOLS_CREATE_IC=1 CGOLS_SHARD_SPLIT="(1, 1, 1, 1)" python cgols.py
CGOLS_BENCH_STEPS=5 CGOLS_SHARD_SPLIT="$BENCH_SPLIT" python cgols.py \
    && echo "DEV VALIDATION PASSED" || echo "DEV VALIDATION FAILED (see .err)"
