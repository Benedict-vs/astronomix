#!/bin/bash
# CGOLS_TAG_PREFIX (optional, default empty): prefixes the run tag CGOLS_RUN_TAG given to this runner (_port with _chem512 -> _port_chem512); all output paths follow it.
#SBATCH --job-name=cgols_chem
#SBATCH --account=hk-project-pai00101
#SBATCH --partition=gpu-b200
#SBATCH --time=01:00:00

#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:4

#SBATCH --output=cgols_%j.out
#SBATCH --error=cgols_%j.err

# CGOLS with non-equilibrium chemistry (KROME network, float64, per-cell Warp
# kernel) on one HoreKa 2 node, on either side of the machine: Jade (gpu-b200,
# dev-gpu-b200; aarch64, env astro-arm) or Ruby/Teal (gpu-h200, gpu-h100,
# dev-gpu-h100; x86, env astro). The site follows from the node it lands on.
# The settings are those of the local runs (run_chemistry_local.sh,
# _chem256fuv_v3): the corrected network with the field of every cell, dust
# heating only in neutral gas, unfinished cells counted.
#
# Run from a code COPY of the repo (not ~/astronomix), from its cgols
# directory, with ./data linked to the workspace. The chemistry packages
# (diffrax, lineax, optimistix, warp-lang, gradsolve) are NOT in the astro
# envs: they are installed from wheels, offline, into data/chem/site-<arch> on
# the first run, and only this job puts them on its PYTHONPATH, so the envs of
# the other runs stay as they are. Expected under data/chem/ (copied from
# compgpu12 /export/scratch/bschuber/horeka_chem and krome_networks):
#   wheelhouse-x86_64/, wheelhouse-aarch64/   the wheels
#   krome_data/                               the data folder of KROME
#   krome_networks/                           the network files
#
# Tests (tags: _chem<dim><gpu>x<gpus>t<k>): 2.5 Myr on the frame grid of a full
# run (frames 1.25 Myr apart: NUM_SNAPSHOTS 2 for END_FRACTION 1/30), no
# checkpoints. Passed 2026-12-05 (code before the upstream port) on 4 GB200 (dev-gpu-b200): 256^3 job 144016,
# 81 s, frames at 2.5 Myr equal to the 1-GPU local run _chem256fuv_v3 in 99 %
# of the cells to 1e-4; 512^3 job 144019, 107 steps in 624 s.
#   sbatch --partition=dev-gpu-b200 \
#          --export=ALL,CGOLS_DIM=512,SPLIT=1-2-2-1,CGOLS_END_FRACTION=0.03333333333333333,CGOLS_NUM_SNAPSHOTS=2,CGOLS_CHECKPOINT_EVERY=0,CGOLS_RUN_TAG=_chem512b200x4t1 \
#          run_horeka_chemistry.sh
# A full run (75 Myr, 60 frames, every 4th checkpoint kept):
#   sbatch --partition=gpu-b200 --time=48:00:00 \
#          --export=ALL,CGOLS_DIM=512,SPLIT=1-2-2-1,CGOLS_RUN_TAG=_chem512 run_horeka_chemistry.sh
# x86: --partition=dev-gpu-h100 (94 GB: 256^3 only) or gpu-h200 (141 GB).
#
# Memory: the Warp kernel allocates outside XLA's pool, so XLA gets a cap
# (CHEM_MEM_FRACTION, default 0.8 of the card) and no preallocation. Allocator
# cuda_async (CHEM_XLA_ALLOCATOR): 512^3 on 4 GPUs compiles to 87 GiB per GPU
# with a 71 GiB temp arena, which the BFC allocator wants in one piece - under
# a 101 GiB cap (H200 size) it found none (job 144028). cuda_async ran it under
# the same cap at 92 GiB per GPU (nvidia-smi peak), the same speed and with
# frames bit-identical to the BFC run (jobs 144040, 144019). So 512^3 fits 4
# H200 as well as 4 B200. GPU memory and load are logged every 10 s to
# gpu_<job>.csv.

export CGOLS_SOLVER=fd
export CGOLS_X64=1
export CGOLS_CHEMISTRY=1
export CGOLS_DIM="${CGOLS_DIM:?set CGOLS_DIM}"
export CGOLS_RUN_TAG="${CGOLS_TAG_PREFIX:-}${CGOLS_RUN_TAG:?set CGOLS_RUN_TAG}"
export CGOLS_END_FRACTION="${CGOLS_END_FRACTION:-1}"
export CGOLS_NUM_SNAPSHOTS="${CGOLS_NUM_SNAPSHOTS:-60}"
export CGOLS_IC_MODE="${CGOLS_IC_MODE:-insitu}"
export CGOLS_CHECKPOINT_EVERY="${CGOLS_CHECKPOINT_EVERY:-1}"
export CGOLS_CHECKPOINT_KEEP="${CGOLS_CHECKPOINT_KEEP:-4}"
export CGOLS_CHECKPOINT_ARCHIVE_EVERY="${CGOLS_CHECKPOINT_ARCHIVE_EVERY:-4}"
export CGOLS_RESTART_FROM="${CGOLS_RESTART_FROM:-}"
SPLIT="${SPLIT:-1-1-1-1}"
export CGOLS_SHARD_SPLIT="(${SPLIT//-/, })"
case "$(uname -m)" in
    aarch64) export CGOLS_SITE="${CGOLS_SITE:-horeka2arm}" ;;
    *)       export CGOLS_SITE="${CGOLS_SITE:-horeka2}" ;;
esac

source "$SLURM_SUBMIT_DIR/_site_env.sh" || exit 1
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR="${CHEM_XLA_ALLOCATOR:-cuda_async}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${CHEM_MEM_FRACTION:-0.8}"

cgols_preflight
[ -f "$REPO/COMMIT" ] && echo "code copy of: $(cat "$REPO/COMMIT")"
cgols_check_workspace || exit 1

ARCH="$(uname -m)"
CHEM="$CGOLS_DIR/data/chem"
SITE_PACKAGES="$CHEM/site-$ARCH"
if [ ! -f "$SITE_PACKAGES/.installed" ]; then
    echo "installing the chemistry packages into $SITE_PACKAGES"
    python -m pip install --no-index --no-deps --target "$SITE_PACKAGES" "$CHEM/wheelhouse-$ARCH"/*.whl || exit 1
    touch "$SITE_PACKAGES/.installed"
fi
export PYTHONPATH="$REPO:$SITE_PACKAGES${PYTHONPATH:+:$PYTHONPATH}"
export WARP_CACHE_PATH="$CHEM/warp-cache-$ARCH"
export CGOLS_CHEM_NETWORK="${CGOLS_CHEM_NETWORK:-$CHEM/krome_networks/react_galaxy_ism_plus_cr_fuv_savin}"
export CGOLS_CHEM_KROME_DATA="${CGOLS_CHEM_KROME_DATA:-$CHEM/krome_data}"
JAX_PLATFORMS=cpu python - <<'PY'
import importlib
for name in ("warp", "gradsolve", "diffrax", "lineax", "optimistix", "equinox"):
    module = importlib.import_module(name)
    print(f"{name + ':':11} {getattr(module, '__version__', '?')}  {module.__file__}")
PY
echo "network:   $CGOLS_CHEM_NETWORK"
echo "KROME data: $CGOLS_CHEM_KROME_DATA"
echo "XLA pool:  ${XLA_PYTHON_CLIENT_ALLOCATOR}, at most ${XLA_PYTHON_CLIENT_MEM_FRACTION} of each GPU"

# frames into the workspace (HOME quota)
cd "$CGOLS_DIR" || exit 1
if [ ! -e "cgols_snapshots${CGOLS_RUN_TAG}" ]; then
    mkdir -p "data/frames/cgols_snapshots${CGOLS_RUN_TAG}"
    ln -s "data/frames/cgols_snapshots${CGOLS_RUN_TAG}" "cgols_snapshots${CGOLS_RUN_TAG}"
fi

echo "Running on node: $SLURM_JOB_NODELIST ($SLURM_JOB_PARTITION)"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 10 > "gpu_${SLURM_JOB_ID}.csv" &
SAMPLER=$!
python cgols.py
rc=$?
kill "$SAMPLER" 2>/dev/null
echo "exit $rc; peak GPU memory [MiB]: $(awk -F', ' 'NR > 1 {v = $3; sub(/ MiB/, "", v); v += 0; if (v > m) m = v} END {print m}' "gpu_${SLURM_JOB_ID}.csv")"
exit $rc
