#!/bin/bash
# Machine-specific environment for the cgols runners.
#
#   source "$(dirname "${BASH_SOURCE[0]}")/_site_env.sh"
#
# Everything that differs between clusters lives behind CGOLS_SITE
# (horeka2 | horeka2arm | horeka | jupiter | local), so run_cgols_multinode.sh /
# run_cgols_bench.sh stay portable and a new machine is a ~15-line branch here
# plus a different SBATCH header. Defaults to `horeka2` (HoreKa 2, x86 side:
# Ruby gpu-h200 / Teal gpu-h100); `horeka` is the legacy system, retired 12/2026.
#
# No `set -e` anywhere in these scripts: `module` and `micromamba` are shell
# functions that misbehave under it.
#
# Provides, after sourcing:
#   REPO, CGOLS_DIR       - repo root and the cgols script directory
#   cgols_preflight       - version banner (jax / orbax / ptxas / git) into the .out
#   cgols_check_workspace - the ./data symlink exists AND is globally visible
#   start_gpu_logger / stop_gpu_logger - per-node nvidia-smi sampling

CGOLS_SITE="${CGOLS_SITE:-horeka2}"

# Resolve the repo from THIS file's location, never from $0: under Slurm $0 is
# a copy in the spool directory, so $0-relative paths point nowhere.
CGOLS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$CGOLS_DIR/../../.." && pwd)"   # pytests/self_gravity/cgols -> repo root
export REPO CGOLS_DIR

_cgols_activate_env() {
    source ~/.bashrc
    # A non-interactive batch shell can return from ~/.bashrc before reaching
    # the micromamba init block; fall back to the hook from the binary itself.
    if ! declare -F micromamba >/dev/null; then
        eval "$("${MAMBA_EXE:-$HOME/.local/bin/micromamba}" shell hook --shell bash)"
    fi
    # micromamba, NOT conda: `conda activate` inside a batch job silently falls
    # back to the system python when conda's shell hook was never initialised.
    micromamba activate "${CGOLS_ENV:-astro}"
}

_cgols_pip_nvidia_libs() {
    # Every pip-installed NVIDIA lib, independent of the python version. The
    # glob matters: it picks up nvidia/nccl/lib, which a fixed list of
    # cublas/cufft/cudnn/... misses. NCCL on LD_LIBRARY_PATH is ESSENTIAL once
    # traffic leaves the node - without it the inter-node rendezvous hangs.
    local pysite d
    pysite=$(python -c 'import site; print(site.getsitepackages()[0])')
    for d in "$pysite"/nvidia/*/lib; do
      [ -d "$d" ] && export LD_LIBRARY_PATH="$d:${LD_LIBRARY_PATH:-}"
    done
}

# `module`, ~/.bashrc and the micromamba hook are shell code that reads unset
# variables (HoreKa's /etc/bashrc references BASHRCSOURCED), so under the
# runners' `set -u` they abort the job. Run the site block with nounset off and
# restore the caller's setting afterwards.
_cgols_had_nounset=0
case $- in *u*) _cgols_had_nounset=1; set +u ;; esac

case "$CGOLS_SITE" in
  horeka2)
    # HoreKa 2, x86 login hk2-x86.scc.kit.edu (Ruby gpu-h200, Teal gpu-h100).
    # Jade (gpu-b200) is aarch64 and needs its own env - not this branch.
    # No CUDA module: the software stack moved to EasyBuild with new names,
    # and nothing here needs one - the pip nvidia-* wheels provide every
    # runtime lib incl. NCCL, and ptxas comes from nvidia/cuda_nvcc (the
    # preflight banner prints which ptxas actually won).
    if [ ! -d /hfs2 ]; then
        echo "ERROR: CGOLS_SITE=horeka2 but $(hostname) has no /hfs2 - this is legacy" >&2
        echo "       HoreKa. Submit from hk2-x86.scc.kit.edu (or set CGOLS_SITE=horeka)." >&2
        return 1 2>/dev/null || exit 1
    fi
    module purge 2>/dev/null
    _cgols_activate_env
    _cgols_pip_nvidia_libs
    ;;

  horeka2arm)
    # HoreKa 2 Jade (gpu-b200 / dev-gpu-b200): 4x GB200 per node, Grace ARM
    # CPUs, aarch64. Needs its own env: the x86 micromamba binary and the x86
    # `astro` env do not run here. The aarch64 micromamba lives at
    # ~/.local/bin/aarch64/micromamba (same root prefix ~/micromamba), and
    # ~/.bashrc may set up the x86 binary, so the hook is taken directly from
    # the aarch64 binary instead of sourcing ~/.bashrc. Env astro-arm =
    # jax[cuda13]==0.10.1 + orbax 0.12.1 (cuda13 wheels: cuBLAS >= 13.2 is
    # required on Blackwell; older cuBLAS warns of silent data corruption).
    if [ "$(uname -m)" != aarch64 ] || [ ! -d /hfs2 ]; then
        echo "ERROR: CGOLS_SITE=horeka2arm but $(hostname) is $(uname -m) / has no /hfs2" >&2
        return 1 2>/dev/null || exit 1
    fi
    module purge 2>/dev/null
    export MAMBA_EXE="$HOME/.local/bin/aarch64/micromamba"
    export MAMBA_ROOT_PREFIX="$HOME/micromamba"
    eval "$("$MAMBA_EXE" shell hook --shell bash)"
    micromamba activate "${CGOLS_ENV:-astro-arm}"
    _cgols_pip_nvidia_libs
    ;;

  horeka)
    # Legacy HoreKa (decommissioned 12/2026).
    module purge
    module load devel/cuda/12.9
    _cgols_activate_env
    _cgols_pip_nvidia_libs
    ;;

  jupiter)
    # JSC JUPITER Booster (GH200, aarch64). The env is a venv built on the
    # Stages Python module, so that module must be loaded for its libpython.
    # No CUDA module: as on horeka2, the pip nvidia-* (cuda12) wheels provide
    # every runtime lib incl. NCCL and ptxas, and the system stack is CUDA 13.
    # The venv lives under the per-user project directory because $HOME is
    # too small (~20 GB / 80k inodes) for a jax install. The project is shared,
    # so every user points this at their OWN venv, never at someone else's.
    # A batch shell started without the login environment has no `module`
    # function; JSC's profile script defines it together with MODULEPATH
    # (Lmod's bare init script leaves MODULEPATH empty).
    if ! declare -F module >/dev/null; then
        source /e/software/default/configs/modules.sh >/dev/null 2>&1
    fi
    # Python sits below GCCcore in the module hierarchy, so after a purge the
    # (hidden) compiler module has to be loaded first.
    module purge 2>/dev/null
    module load Stages/2026 GCCcore/.14.3.0 Python/3.13.5
    source "${CGOLS_VENV:-/e/project1/astronomix/$USER/envs/cgols}/bin/activate"
    _cgols_pip_nvidia_libs
    ;;

  local)
    # Bare workstation: assume the environment is already active.
    ;;

  *)
    echo "ERROR: unknown CGOLS_SITE='$CGOLS_SITE' (horeka2 | horeka2arm | horeka | jupiter | local)" >&2
    return 1 2>/dev/null || exit 1
    ;;
esac

[ "$_cgols_had_nounset" = 1 ] && set -u
unset _cgols_had_nounset

# --- JAX runtime knobs ------------------------------------------------------
# cuda_async instead of the default BFC allocator: the compiled step needs a
# ~112 GB CONTIGUOUS temp arena at 1024 that BFC could not place next to the
# resident arguments (job 4675223 OOM'd with the memory nominally free). 0.98
# because the program totals ~134 GB of the H200's ~151 GB.
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_ALLOCATOR="${XLA_PYTHON_CLIENT_ALLOCATOR:-cuda_async}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.98}"

# astronomix names its mesh axes with integers (VARAXIS=0, XAXIS=1, ...), which
# jax >= 0.10's default Shardy partitioner rejects (sdy.MeshAxisAttr.get wants a
# str). cgols.py also sets this via jax.config, but exporting it here makes it
# hold regardless of import ordering.
export JAX_USE_SHARDY_PARTITIONER=false

# Surface NCCL problems instead of hanging silently. WARN is quiet on a healthy
# run; NCCL_DEBUG=INFO is the escalation when a rendezvous does hang.
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

# srun does not inherit --cpus-per-task from sbatch (Slurm >= 22.05): without
# this, a job submitted with --cpus-per-task=8 runs every rank on one core.
[ -n "${SLURM_CPUS_PER_TASK:-}" ] && export SRUN_CPUS_PER_TASK="${SRUN_CPUS_PER_TASK:-$SLURM_CPUS_PER_TASK}"

# Unbuffered Python output: Slurm kills a job that overruns its time limit with
# SIGKILL, which discards block-buffered stdout, so a hung run's .out stopped
# at the last flush=True print and showed nothing of where it got to (67285).
export PYTHONUNBUFFERED=1

# No cross-process waits inside the XLA compiler. Sharded autotuning splits the
# autotuning of each multi-process compile across ranks and exchanges results
# through the distributed key-value store, so every rank blocks until all have
# published theirs; ranks whose compile histories differ can wait forever. Job
# 68965 (D2, DIM=256) sat 20 min with all 4 ranks in backend_compile of the
# trivial t=0 frame program (the same program compiled in seconds at 128). Off,
# every rank autotunes its own compile - a little slower, and independent.
case " ${XLA_FLAGS:-} " in
    *xla_gpu_shard_autotuning*) ;;
    *) export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_shard_autotuning=false" ;;
esac

# The same compiled program in every launch. With autotuning on, XLA times two
# code generators for every fusion that holds a reduction and keeps the faster
# one, anew in every launch and on every rank. The two add in a different
# order, so a sum over the grid comes out 1 ulp different from launch to
# launch. The full-grid cluster kernel of model C feeds such a sum back into
# the gas, so two launches of the same run parted at rounding level: 8 launches
# gave 5 final states (run_horeka_launch_determinism.sh, job 134433). Level 0
# skips that choice and always takes the first generator. The other things it
# switches off, the cuBLAS and cuDNN autotuning, have nothing to act on here:
# the autotuner's own list for this program holds reductions only. Measured
# (jobs 134433, 134545): every launch bit-identical; model A and the local-box
# kernel unchanged bit for bit; the full-grid kernel differs from a default
# launch as two default launches differ from each other; at most 1 % per step
# at 512^3, same compiled memory. A caller that sets the level itself keeps
# it (XLA's default is --xla_gpu_autotune_level=4).
case " ${XLA_FLAGS:-} " in
    *xla_gpu_autotune_level*) ;;
    *) export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_autotune_level=0" ;;
esac


cgols_preflight() {
    # Version banner. Every job's .out then documents exactly which jax, orbax,
    # CUDA toolchain and commit produced it - the single most useful thing when
    # a run from three months ago has to be reproduced or blamed.
    echo "=== preflight $(date -Is) ==="
    echo "site:      $CGOLS_SITE"
    echo "repo:      $REPO"
    echo "commit:    $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo '?') \
$(git -C "$REPO" describe --always --dirty --broken 2>/dev/null || true)"
    echo "branch:    $(git -C "$REPO" rev-parse --abbrev-ref HEAD 2>/dev/null || echo '?')"
    # JAX_PLATFORMS=cpu so the banner never grabs (or preallocates on) a GPU.
    JAX_PLATFORMS=cpu python - <<'PY'
import sys
print(f"python:    {sys.version.split()[0]}  ({sys.executable})")
for label, mod, attr in (
    ("jax", "jax", "__version__"),
    ("jaxlib", "jaxlib", "__version__"),
    ("orbax", "orbax.checkpoint", "__version__"),
):
    try:
        import importlib
        print(f"{label + ':':10} {getattr(importlib.import_module(mod), attr)}")
    except Exception as exc:
        print(f"{label + ':':10} UNAVAILABLE ({type(exc).__name__}: {exc})")
try:
    import astronomix
    print(f"astronomix: {astronomix.__file__}")
except Exception as exc:
    print(f"astronomix: IMPORT FAILED ({type(exc).__name__}: {exc})")
PY
    # ptxas: the CUDA toolchain that actually compiles the Pallas/Triton
    # kernels. A mismatch against the driver shows up here, not at runtime.
    # Two places it can come from - the loaded CUDA module, or the pip
    # nvidia-cuda-nvcc wheel that jax[cuda12] pulls in - and which one wins is
    # exactly the kind of thing this banner exists to record.
    local ptxas_bin
    ptxas_bin="$(command -v ptxas 2>/dev/null)"
    if [ -z "$ptxas_bin" ]; then
        ptxas_bin="$(JAX_PLATFORMS=cpu python -c \
            'import site,glob;print(next(iter(glob.glob(site.getsitepackages()[0]+"/nvidia/*/bin/ptxas")),""))' \
            2>/dev/null)"
    fi
    if [ -n "$ptxas_bin" ] && [ -x "$ptxas_bin" ]; then
        echo "ptxas:     $ptxas_bin"
        echo "           $("$ptxas_bin" --version 2>&1 | tr '\n' ' ')"
    else
        echo "ptxas:     NOT FOUND (neither on PATH nor in site-packages/nvidia)"
    fi
    echo "XLA_FLAGS: ${XLA_FLAGS:-<unset>}"
    echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-<unset>}"
    nvidia-smi -L 2>/dev/null || echo "nvidia-smi: unavailable"
    echo "=== end preflight ==="
}


cgols_check_workspace() {
    # Bulk data (~2.5 TB at 2048) must live on a workspace, and - unlike the
    # single-node 1024 run - that workspace must be GLOBALLY visible: with 8
    # nodes a node-local ./data means eight private, silently diverging output
    # trees. Checking the link exists is not enough; compare the device:inode
    # every rank sees.
    cd "$CGOLS_DIR" || return 1
    if [ ! -L data ] || [ ! -d data ]; then
        echo "ERROR: link ./data to a workspace first, e.g." >&2
        echo "         ws_allocate cgols 60 && ln -s \"\$(ws_find cgols)\" data" >&2
        return 1
    fi
    echo "workspace: $(readlink -f data)"

    if [ "${SLURM_NNODES:-1}" -gt 1 ]; then
        # Write a token from the batch host and have every node read it back.
        # device:inode is NOT usable here: on Jade (gpu-b200) the same parallel
        # filesystem gets a different local device number on each node (job
        # 143855: 51:367460595 vs 52:367460595, same inode), which the old
        # check took for two private trees. A node-local ./data would not
        # contain the token, so this still catches the real failure.
        local token probe seen n
        token="$(hostname)-$$-${SLURM_JOB_ID:-local}-$RANDOM"
        probe="$CGOLS_DIR/data/.wscheck_${SLURM_JOB_ID:-local}"
        echo "$token" > "$probe" && sync
        seen=$(srun --gpu-bind=none --ntasks-per-node=1 \
                   bash -c "cat '$probe' 2>/dev/null || echo MISSING-\$(hostname)" 2>/dev/null | sort -u)
        rm -f "$probe"
        n=$(echo "$seen" | grep -c .)
        if [ "$n" -ne 1 ] || [ "$seen" != "$token" ]; then
            echo "ERROR: ./data is NOT the same directory on every node" >&2
            echo "       (token written: $token; read back: $(echo "$seen" | tr '\n' ' '))." >&2
            echo "       A node-local workspace gives each node its own private" >&2
            echo "       checkpoint/frame tree - silent at 1 node, fatal at 8." >&2
            return 1
        fi
        echo "workspace visible identically on all $SLURM_NNODES nodes (token read back by every node)"
    fi
}


start_gpu_logger() {
    # One CSV per NODE. A plain `nvidia-smi -l` in the batch script only ever
    # samples the batch host, which on a 8-node job is 1/8 of the picture.
    GPU_LOG_DIR="${CGOLS_DIR}/cgols_logs"
    mkdir -p "$GPU_LOG_DIR"
    local jobid="${SLURM_JOB_ID:-local}"
    if [ "${SLURM_NNODES:-1}" -gt 1 ]; then
        # --overlap so this step can coexist with the solver's srun rather than
        # queueing behind it (without it the logger waits for the whole run).
        srun --gpu-bind=none --ntasks-per-node=1 --overlap bash -c \
            "nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total \
             --format=csv -l 30 > '$GPU_LOG_DIR/gpu_${jobid}_'\$(hostname).csv" &
    else
        nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used,memory.total \
            --format=csv -l 30 > "$GPU_LOG_DIR/gpu_${jobid}.csv" 2>/dev/null &
    fi
    GPU_LOGGER_PID=$!
}

stop_gpu_logger() {
    [ -n "${GPU_LOGGER_PID:-}" ] && kill "$GPU_LOGGER_PID" 2>/dev/null
    return 0
}
