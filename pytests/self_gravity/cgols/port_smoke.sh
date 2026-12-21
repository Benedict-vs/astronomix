#!/usr/bin/env bash
# Smoke runs of cgols.py on the upstream API (port task G1): models A, B, C (both cluster kernels) and FV-A at a small
# grid and a short end time, a restart from a checkpoint (same final state and frames as the uninterrupted run, bit for
# bit on one process), a run that is already complete, a 2-process run (gloo on the CPU; frames from rank 0 only) and
# its restart, and 4-device sharded runs (equal to one device to rounding).
#
#   pytests/self_gravity/cgols/port_smoke.sh OUTDIR
#
# OUTDIR must not exist (nothing is ever deleted). Every run gets its own directory OUTDIR/<name> holding a symlink to
# this folder's cgols.py, so cgols.py's outputs (data/, cgols_snapshots*/, cgols_logs/, figures/ are anchored at the
# script's directory) land there and never in this checkout or its data/ symlink. All run tags start with _port.
#
# Environment (defaults for the CPU):
#   SMOKE_ONLY       names of the runs to do, space-separated (default: all, in this order):
#                    A A_restart A_done A_oldckpt mp2 mp2_restart sharded4 sharded4_restart B B_restart C Clocal FV
#                    FV_sharded4 (A_restart, A_done, mp2, sharded4 and sharded4_restart compare with A; B_restart with
#                    B; FV_sharded4 with FV)
#   SMOKE_DEVICE     cpu (default: JAX_PLATFORMS=cpu, CGOLS_PALLAS_INTERPRET=1) or gpu (the caller picks the GPUs with
#                    CUDA_VISIBLE_DEVICES; compiled Pallas kernels; mp2 runs one process per visible GPU)
#   DIM              CGOLS_DIM (32); END: CGOLS_END_FRACTION (0.08 = 6 Myr, one Myr past the wind onset); NSNAP:
#                    CGOLS_NUM_SNAPSHOTS (4)
#   EMISSION         CGOLS_EMISSION_FRAMES (xy if astronomix.analysis_helpers.emission imports, else 0)
#   SMOKE_REPO       the directory holding the astronomix package to run (default: this checkout)
#   OLD_CKPT         a checkpoint directory written by the fork's old main, for A_oldckpt (skipped when unset)
#   PYTHON           the interpreter (python)
#
# GPU, e.g. on compgpu12 through gpuq (one GPU; sharded4 and FV_sharded4 need four, mp2 two):
#   SMOKE_DEVICE=gpu DIM=64 SMOKE_ONLY="A A_restart A_done B B_restart C Clocal FV" port_smoke.sh /path/to/fresh/dir
#
# Exit code: non-zero if a run fails or a check prints FAIL. Summary: OUTDIR/SUMMARY.
set -u

if [ $# -ne 1 ]; then
    echo "usage: $0 OUTDIR (must not exist)" >&2
    exit 2
fi
OUT=$1
if [ -e "$OUT" ]; then
    echo "$OUT exists; give a fresh directory (this script deletes nothing)" >&2
    exit 2
fi
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The astronomix to run: this checkout (first on PYTHONPATH, ahead of any installed copy), or SMOKE_REPO.
REPO=${SMOKE_REPO:-"$(cd "$HERE/../../.." && pwd)"}
PYTHON=${PYTHON:-python}
DIM=${DIM:-32}
END=${END:-0.08}
NSNAP=${NSNAP:-4}
DEVICE=${SMOKE_DEVICE:-cpu}
ONLY=${SMOKE_ONLY:-A A_restart A_done A_oldckpt mp2 mp2_restart sharded4 sharded4_restart B B_restart C Clocal FV FV_sharded4}
# Sharded against one device: the in-situ IC built in a jit with out_shardings differs from the one-device build by
# rounding (4e-8), and the wind onset amplifies it to ~1e-6 of the largest density / pressure and ~1e-3 of the largest
# velocity at 6 Myr (main itself: 1.2e-6 and 8.5e-4 on the same run). SHARDED_RTOL bounds max |diff| / max |value| per
# variable; a broken halo exchange gives O(1).
SHARDED_RTOL=${SHARDED_RTOL:-2e-3}
CHECK="$PYTHON $HERE/_port_smoke_check.py"

export PYTHONPATH="$REPO:$HERE/gpuq/autocvd_shim${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
if [ "$DEVICE" = cpu ]; then
    export JAX_PLATFORMS=cpu
    export CUDA_VISIBLE_DEVICES=
    export CGOLS_PALLAS_INTERPRET=${CGOLS_PALLAS_INTERPRET:-1}
else
    export CGOLS_PALLAS_INTERPRET=${CGOLS_PALLAS_INTERPRET:-0}
fi
if [ -z "${EMISSION:-}" ]; then
    if "$PYTHON" -c "import importlib.util as u, sys; sys.exit(u.find_spec('astronomix.analysis_helpers.emission') is None)" 2>/dev/null; then
        EMISSION=xy
    else
        EMISSION=0
    fi
fi

# The settings every run shares: in-situ IC (no IC files), short run, the default checkpoint retention of main
# (every second checkpoint plus the newest).
COMMON=(CGOLS_DIM="$DIM" CGOLS_END_FRACTION="$END" CGOLS_NUM_SNAPSHOTS="$NSNAP" CGOLS_IC_MODE=insitu
        CGOLS_EMISSION_FRAMES="$EMISSION")
B_ENV=(CGOLS_COOLING=1 CGOLS_COOLING_DT_LIMIT=0 CGOLS_COOLING_SUBCYCLES=32)  # production model B (run_series_local.sh)
FRAMES=$((NSNAP + 1))
# KEEP=1, ARCHIVE_EVERY=2: the even steps and the newest
KEPT=$(seq 2 2 "$NSNAP" | paste -sd,)
if [ $((NSNAP % 2)) -eq 1 ]; then KEPT="${KEPT:+$KEPT,}$NSNAP"; fi
NFAIL=0

wants() { [[ " $ONLY " == *" $1 "* ]]; }
fail() {
    echo "FAIL $*" | tee -a "$OUT/SUMMARY"
    NFAIL=$((NFAIL + 1))
}

# run NAME [VAR=VALUE ...]: cgols.py in OUT/NAME, log OUT/NAME.log; prints the wall time. A non-zero exit counts as a
# failure unless EXPECT_EXIT (default 0) names it.
run() {
    local name=$1
    shift
    mkdir -p "$OUT/$name"
    ln -s "$HERE/cgols.py" "$OUT/$name/cgols.py"
    local start=$SECONDS
    (cd "$OUT/$name" && env "${COMMON[@]}" "$@" "$PYTHON" cgols.py) > "$OUT/$name.log" 2>&1
    local code=$?
    echo "RUN $name: exit $code, $((SECONDS - start)) s" | tee -a "$OUT/SUMMARY"
    if [ $code -ne "${EXPECT_EXIT:-0}" ]; then
        fail "$name: exit $code (log $OUT/$name.log)"
    fi
    return $code
}

# multiprocess NAME NPROC DEVICES_PER_PROCESS [VAR=VALUE ...]: cgols.py as NPROC JAX processes (gloo on the CPU)
multiprocess() {
    local name=$1 nproc=$2 per=$3
    shift 3
    mkdir -p "$OUT/$name"
    ln -s "$HERE/cgols.py" "$OUT/$name/cgols.py"
    local port
    port=$("$PYTHON" -c "import socket; s = socket.socket(); s.bind(('localhost', 0)); print(s.getsockname()[1])")
    local cores=()
    if [ "$DEVICE" = cpu ]; then
        # split this shell's cores between the processes
        mapfile -t cores < <("$PYTHON" -c "
import os
c = sorted(os.sched_getaffinity(0)); n = $nproc; k = max(1, len(c) // n)
for i in range(n): print(','.join(map(str, c[i * k:(i + 1) * k] or c)))")
    fi
    local gpus=()
    [ "$DEVICE" = cpu ] || IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:-}"
    local start=$SECONDS pids=() id
    for ((id = 0; id < nproc; id++)); do
        local pin=()
        local extra=()
        if [ "$DEVICE" = cpu ]; then
            pin=(taskset -c "${cores[$id]}")
            extra=(XLA_FLAGS="--xla_force_host_platform_device_count=$per")
        else
            # one of the caller's GPUs per process ($per is 1 on a GPU)
            extra=(CUDA_VISIBLE_DEVICES="${gpus[$id]:-$id}")
        fi
        (cd "$OUT/$name" && env "${COMMON[@]}" "${extra[@]}" "$@" timeout --kill-after=30 3600 "${pin[@]}" \
            "$PYTHON" "$HERE/_cgols_multiprocess_cpu.py" --script "$OUT/$name/cgols.py" \
            --coordinator "localhost:$port" --num-processes "$nproc" --process-id "$id") \
            > "$OUT/$name.proc$id.log" 2>&1 &
        pids+=($!)
    done
    local code=0
    for id in "${!pids[@]}"; do
        wait "${pids[$id]}" || code=$?
    done
    echo "RUN $name: $nproc processes, exit $code, $((SECONDS - start)) s" | tee -a "$OUT/SUMMARY"
    [ $code -eq 0 ] || fail "$name: exit $code (logs $OUT/$name.proc*.log)"
    return $code
}

# check ARGS...: a _port_smoke_check.py call; its lines go to the summary, the non-PASS ones also to the terminal
check() {
    local output code
    output=$($CHECK "$@" 2>&1)
    code=$?
    echo "$output" >> "$OUT/SUMMARY"
    echo "$output" | grep -v "^PASS" || true
    [ $code -eq 0 ] || fail "check $*"
}

final() { echo "$OUT/$1/data/final/cgols_final_state$2.npy"; }

echo "port_smoke: device $DEVICE, D=$DIM, end fraction $END, $NSNAP frames, emission frames '$EMISSION', runs: $ONLY" \
    | tee "$OUT/SUMMARY"

# ---- model A (FD WENO5 + LSRK4, central wind) ----
if wants A && run A CGOLS_RUN_TAG=_portA; then
    check run "$OUT/A" _portA "$FRAMES" --checkpoints "$KEPT"
fi
# Restart from the checkpoint of step 2 into a new tag: the final state and the frames of the remaining segments must
# equal the uninterrupted run's bit for bit (one process).
if wants A_restart && run A_restart CGOLS_RUN_TAG=_portA_r \
        CGOLS_RESTART_FROM="$OUT/A/data/cgols_checkpoints_portA" CGOLS_RESTART_STEP=2; then
    check run "$OUT/A_restart" _portA_r $((NSNAP - 2))
    check same "$(final A _portA)" "$(final A_restart _portA_r)"
    check frames "$OUT/A/cgols_snapshots_portA" "$OUT/A_restart/cgols_snapshots_portA_r"
fi
# A leg chained after the one that finished the run exits 0 without integrating.
if wants A_done && run A_done CGOLS_RUN_TAG=_portA_done \
        CGOLS_RESTART_FROM="$OUT/A/data/cgols_checkpoints_portA" CGOLS_RESTART_STEP="$NSNAP"; then
    if grep -q "Run already complete" "$OUT/A_done.log"; then
        echo "PASS A_done: run already complete, exit 0" | tee -a "$OUT/SUMMARY"
    else
        fail "A_done: no 'Run already complete' line"
    fi
fi
# A checkpoint of the fork's old format is refused with a message (exit 1), not restored.
if wants A_oldckpt && [ -n "${OLD_CKPT:-}" ]; then
    EXPECT_EXIT=1 run A_oldckpt CGOLS_RUN_TAG=_portA_old CGOLS_RESTART_FROM="$OLD_CKPT"
    if grep -q "format of the fork's old astronomix" "$OUT/A_oldckpt.log"; then
        echo "PASS A_oldckpt: old checkpoint refused with a message" | tee -a "$OUT/SUMMARY"
    else
        fail "A_oldckpt: no format message in $OUT/A_oldckpt.log"
    fi
fi
# Two processes, one device each, x split in two: completes, frames from rank 0 only, final equal to one device to
# rounding; and its restart from step 2 (sharded restore) equals it bit for bit.
if wants mp2 && multiprocess mp2 2 1 CGOLS_RUN_TAG=_portAmp2; then
    check run "$OUT/mp2" _portAmp2 "$FRAMES" --checkpoints "$KEPT"
    check ranks "$OUT/mp2.proc0.log" "$OUT/mp2.proc1.log"
    [ -e "$(final A _portA)" ] && check same "$(final A _portA)" "$(final mp2 _portAmp2)" --rtol "$SHARDED_RTOL"
fi
if wants mp2_restart && multiprocess mp2_restart 2 1 CGOLS_RUN_TAG=_portAmp2_r \
        CGOLS_RESTART_FROM="$OUT/mp2/data/cgols_checkpoints_portAmp2" CGOLS_RESTART_STEP=2; then
    check same "$(final mp2 _portAmp2)" "$(final mp2_restart _portAmp2_r)"
    check frames "$OUT/mp2/cgols_snapshots_portAmp2" "$OUT/mp2_restart/cgols_snapshots_portAmp2_r"
fi
# Four devices in one process, split (1, 2, 2, 1): equal to one device to rounding.
if wants sharded4; then
    SHARD_ENV=(CGOLS_SHARD_SPLIT="(1, 2, 2, 1)")
    [ "$DEVICE" = cpu ] && SHARD_ENV+=(XLA_FLAGS=--xla_force_host_platform_device_count=4)
    if run sharded4 CGOLS_RUN_TAG=_portA4 "${SHARD_ENV[@]}"; then
        check run "$OUT/sharded4" _portA4 "$FRAMES" --checkpoints "$KEPT"
        [ -e "$(final A _portA)" ] && check same "$(final A _portA)" "$(final sharded4 _portA4)" --rtol "$SHARDED_RTOL"
    fi
fi
# The same from the one-device run's checkpoint of step 2 (identical input state, no IC difference).
if wants sharded4_restart; then
    SHARD_ENV=(CGOLS_SHARD_SPLIT="(1, 2, 2, 1)")
    [ "$DEVICE" = cpu ] && SHARD_ENV+=(XLA_FLAGS=--xla_force_host_platform_device_count=4)
    if run sharded4_restart CGOLS_RUN_TAG=_portA4_r "${SHARD_ENV[@]}" \
            CGOLS_RESTART_FROM="$OUT/A/data/cgols_checkpoints_portA" CGOLS_RESTART_STEP=2; then
        check same "$(final A _portA)" "$(final sharded4_restart _portA4_r)" --rtol "$SHARDED_RTOL"
    fi
fi

# ---- model B (FD + operator-split KI02 cooling with FUV point-source heating, as production) ----
if wants B && run B CGOLS_RUN_TAG=_portB "${B_ENV[@]}"; then
    check run "$OUT/B" _portB "$FRAMES" --checkpoints "$KEPT"
fi
if wants B_restart && run B_restart CGOLS_RUN_TAG=_portB_r "${B_ENV[@]}" \
        CGOLS_RESTART_FROM="$OUT/B/data/cgols_checkpoints_portB" CGOLS_RESTART_STEP=2; then
    check same "$(final B _portB)" "$(final B_restart _portB_r)"
    check frames "$OUT/B/cgols_snapshots_portB" "$OUT/B_restart/cgols_snapshots_portB_r"
fi

# ---- model C (star clusters; full-grid and local-box kernels) ----
if wants C && run C CGOLS_RUN_TAG=_portC CGOLS_FEEDBACK=clusters; then
    check run "$OUT/C" _portC "$FRAMES" --checkpoints "$KEPT"
fi
if wants Clocal && run Clocal CGOLS_RUN_TAG=_portClocal CGOLS_FEEDBACK=clusters CGOLS_CLUSTER_KERNEL=local \
        CGOLS_CLUSTER_OVERLAP=sum; then
    check run "$OUT/Clocal" _portClocal "$FRAMES" --checkpoints "$KEPT"
fi

# ---- FV-A (VL2 + HLLC + PLM, SIMPLE_SOURCE external gravity) ----
if wants FV && run FV CGOLS_RUN_TAG=_portFV CGOLS_SOLVER=fv; then
    check run "$OUT/FV" _portFV "$FRAMES" --checkpoints "$KEPT"
fi
if wants FV_sharded4; then
    SHARD_ENV=(CGOLS_SHARD_SPLIT="(1, 2, 2, 1)")
    [ "$DEVICE" = cpu ] && SHARD_ENV+=(XLA_FLAGS=--xla_force_host_platform_device_count=4)
    if run FV_sharded4 CGOLS_RUN_TAG=_portFV4 CGOLS_SOLVER=fv "${SHARD_ENV[@]}"; then
        check run "$OUT/FV_sharded4" _portFV4 "$FRAMES" --checkpoints "$KEPT"
        [ -e "$(final FV _portFV)" ] && check same "$(final FV _portFV)" "$(final FV_sharded4 _portFV4)" --rtol "$SHARDED_RTOL"
    fi
fi

if [ "$NFAIL" -eq 0 ]; then
    echo "port_smoke: ALL PASS" | tee -a "$OUT/SUMMARY"
    exit 0
fi
echo "port_smoke: $NFAIL FAILED (see the FAIL lines in $OUT/SUMMARY)" | tee -a "$OUT/SUMMARY"
exit 1
