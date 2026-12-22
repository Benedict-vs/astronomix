#!/usr/bin/env bash
# Smoke runs of cgols.py on the upstream API (port task G1): models A, B, C (both cluster kernels) and FV-A (with the PLM
# corrector and, port task FV3, the PPM corrector) at a small
# grid and a short end time, a restart from a checkpoint (same final state and frames as the uninterrupted run, bit for
# bit on one process; on a GPU the emission maps of the frames only to rounding, see EMISSION_RTOL), a run that is
# already complete, a 2-process run (gloo on the CPU; frames from rank 0 only) and its restart, and 4-device sharded
# runs (equal to one device to rounding; a resumed one equal to the uninterrupted sharded run bit for bit). Port task G1b: the same for
# model B with non-equilibrium chemistry (CGOLS_CHEMISTRY=1, KROME network, per-cell Warp kernel, float64).
#
#   pytests/self_gravity/cgols/port_smoke.sh OUTDIR
#
# OUTDIR must not exist (nothing is ever deleted). Every run gets its own directory OUTDIR/<name> holding a symlink to
# this folder's cgols.py, so cgols.py's outputs (data/, cgols_snapshots*/, cgols_logs/, figures/ are anchored at the
# script's directory) land there and never in this checkout or its data/ symlink. All run tags start with _port.
#
# Environment (defaults for the CPU):
#   SMOKE_ONLY       names of the runs to do, space-separated (default: all, in this order):
#                    A A_restart A_restart3 A_latest A_done A_oldckpt own physics mp2 mp2_restart mp2_restart2 sharded4
#                    sharded4_restart sharded4_resume B B_restart C C_restart Clocal FV FV_restart3 FV_sharded4 FV_ppm
#                    FV_ppm_sharded4 FV_ppm_sharded4_restart chem chem_restart chem_restart2 chem_sharded4
#                    chem_sharded4_restart chem_step chem_step_restart chem_refused (the A_* runs, mp2, sharded4 and
#                    sharded4_restart compare with A; physics branches from A's checkpoint; mp2_restart2 and chem_restart2
#                    restart the runs mp2_restart and chem_restart; sharded4_resume compares with a sharded run of its
#                    own, bit for bit; B_restart with B; C_restart with C;
#                    FV_restart3 and FV_sharded4 with FV; FV_ppm must differ from FV; FV_ppm_sharded4_restart
#                    compares with FV_ppm; chem_* with chem or chem_step). A, FV and chem keep every checkpoint
#                    (CGOLS_CHECKPOINT_KEEP=0) for the restarts from step NSNAP - 1, whose time the upstream clock can
#                    leave one float32 unit off the frame grid; the other runs check main's retention (every second
#                    checkpoint plus the newest).
#   SMOKE_DEVICE     cpu (default: JAX_PLATFORMS=cpu, CGOLS_PALLAS_INTERPRET=1) or gpu (the caller picks the GPUs with
#                    CUDA_VISIBLE_DEVICES; compiled Pallas kernels; mp2 runs one process per visible GPU)
#   DIM              CGOLS_DIM (32); END: CGOLS_END_FRACTION (0.08 = 6 Myr, one Myr past the wind onset); NSNAP:
#                    CGOLS_NUM_SNAPSHOTS (4); the chem* runs and sharded4_resume have a frame grid of their own
#   EMISSION         CGOLS_EMISSION_FRAMES (xy, the production default; the frames must then hold the emission maps)
#   SMOKE_REPO       the directory holding the astronomix package to run (default: this checkout)
#   OLD_CKPT         a checkpoint directory written by the fork's old main, for A_oldckpt (skipped, and said so in
#                    the summary, when unset)
#   PYTHON           the interpreter (python)
#   CHEM_PYTHON      the interpreter of the chem* runs, with diffrax, gradsolve and warp-lang (default: the chemistry
#                    environment of run_chemistry_local.sh); CHEM_NETWORK, CHEM_KROME_DATA: the network file and the KROME
#                    data folder (not in the repository; default: the files of the run _chem256fuv_v3). The chem* runs are
#                    skipped, and said so in the summary, when one of them is missing.
#   CHEM_TABLE       a cached equilibrium table (cgols_chem_equilibrium_<key>.npz) to start from; without it the first
#                    chem* run computes it (4 min on 32 cores) and the others take that one. The driver checks its key.
#
# GPU, e.g. on compgpu12 through gpuq: everything one GPU can run (add A_oldckpt with OLD_CKPT set; the sharded4 runs and
# their restarts need four GPUs, mp2 and mp2_restart two):
#   SMOKE_DEVICE=gpu DIM=64 SMOKE_ONLY="A A_restart A_restart3 A_latest A_done B B_restart C C_restart Clocal FV \
#       FV_restart3 FV_ppm" port_smoke.sh /path/to/fresh/dir
#
# Exit code: non-zero if a run fails or a check prints FAIL. Summary: OUTDIR/SUMMARY.
set -u

if [ $# -ne 1 ]; then
    echo "usage: $0 OUTDIR (must not exist)" >&2
    exit 2
fi
OUT=$1
if [ -e "$OUT" ] || [ -L "$OUT" ]; then
    echo "$OUT exists; give a fresh directory (this script deletes nothing)" >&2
    exit 2
fi
# Stop here if that fails: with an empty OUT every path below would start at /.
mkdir -p "$OUT" && OUT=$(CDPATH='' cd -- "$OUT" && pwd) && [ -n "$OUT" ] || exit 2

# Nothing inherited may steer cgols.py: an exported ASTRONOMIX_DIAG_LOG would send the diag lines outside OUT, an
# inherited CGOLS_* switch would change the runs. CGOLS_PALLAS_INTERPRET is read below (documented above).
unset ASTRONOMIX_DIAG_LOG
for VARIABLE in $(compgen -e | grep '^CGOLS_'); do
    [ "$VARIABLE" = CGOLS_PALLAS_INTERPRET ] || unset "$VARIABLE"
done

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The astronomix to run: this checkout (first on PYTHONPATH, ahead of any installed copy), or SMOKE_REPO.
REPO=${SMOKE_REPO:-"$(cd "$HERE/../../.." && pwd)"}
PYTHON=${PYTHON:-python}
DIM=${DIM:-32}
END=${END:-0.08}
NSNAP=${NSNAP:-4}
DEVICE=${SMOKE_DEVICE:-cpu}
ONLY=${SMOKE_ONLY:-A A_restart A_restart3 A_latest A_done A_oldckpt own physics mp2 mp2_restart mp2_restart2 sharded4 sharded4_restart sharded4_resume B B_restart C C_restart Clocal FV FV_restart3 FV_sharded4 FV_ppm FV_ppm_sharded4 FV_ppm_sharded4_restart chem chem_restart chem_restart2 chem_sharded4 chem_sharded4_restart chem_step chem_step_restart chem_refused}
# Sharded against one device: the in-situ IC built in a jit with out_shardings differs from the one-device build by
# rounding (4e-8), and the wind onset amplifies it to ~1e-6 of the largest density / pressure and ~1e-3 of the largest
# velocity at 6 Myr (main itself: 1.2e-6 and 8.5e-4 on the same run). SHARDED_RTOL bounds max |diff| / max |value| per
# variable; a broken halo exchange gives O(1).
SHARDED_RTOL=${SHARDED_RTOL:-2e-3}
# Four devices from the one-device run's checkpoint (identical input state): measured 7.5e-6 on the CPU.
SHARDED_RESTART_RTOL=${SHARDED_RESTART_RTOL:-5e-5}
# Emission maps of a restarted against the uninterrupted run's frames, max |diff| / max |map|: bit for bit on the CPU. On
# a GPU the maps summed along x come out in one of two variants per process, equal to rounding, although the states are
# bit-identical (H200, D=64: 3 of 6 restarts, up to 1.8e-7; also between cold runs at t = 0). So 4 float32 epsilons
# (4 * 2^-23) are allowed there, for the emission maps only.
EMISSION_RTOL=0
[ "$DEVICE" = cpu ] || EMISSION_RTOL=4.8e-7
# Chemistry (float64), sharded against one device. One step agrees to rounding, but the adaptive stiff kernel answers a
# rounding unit in its input with another number of steps in a few cells: on one device a change of one unit in the last
# place moves single cells by up to 3e-5 (CGOLS_CHEM_RTOL=1e-4). Measured here at 6 Myr: hydro 2e-8, species 2e-6 (main,
# PP-WENO off: 9e-9, 3e-5; the review of G1b: hydro 2e-8, species 2e-5). A smaller CGOLS_CHEM_RTOL does not sharpen the
# test: at 1e-8 cells run into the step limit. So the species (and only they) get 1e-4, and the hydro rows, which the
# reaction feeds back on through the temperature only, a tolerance of their own.
CHEM_SHARDED_RTOL=${CHEM_SHARDED_RTOL:-1e-4}
CHEM_SHARDED_HYDRO_RTOL=${CHEM_SHARDED_HYDRO_RTOL:-1e-6}
CHECK="$PYTHON $HERE/_port_smoke_check.py"

export PYTHONPATH="$REPO:$HERE/gpuq/autocvd_shim${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1  # no __pycache__ in the checkout: every write stays in OUT
if [ "$DEVICE" = cpu ]; then
    export JAX_PLATFORMS=cpu
    export CUDA_VISIBLE_DEVICES=
    export CGOLS_PALLAS_INTERPRET=${CGOLS_PALLAS_INTERPRET:-1}
else
    export CGOLS_PALLAS_INTERPRET=${CGOLS_PALLAS_INTERPRET:-0}
    # As the runners: --xla_gpu_autotune_level=0. To test with XLA's default, where every process picks its own order of
    # the sums, call with XLA_FLAGS=--xla_gpu_autotune_level=4.
    source "$HERE/_xla_reproducible.sh"
fi
EMISSION=${EMISSION:-xy}
if [ "$EMISSION" != 0 ] && ! "$PYTHON" -c "import importlib.util as u, sys; \
sys.exit(u.find_spec('astronomix.analysis_helpers.emission') is None)" 2>/dev/null; then
    echo "EMISSION=$EMISSION, but astronomix.analysis_helpers.emission does not import from $REPO (set EMISSION=0 to" \
        "run without the emission maps)" | tee "$OUT/SUMMARY" >&2
    exit 2
fi

# The settings every run shares: in-situ IC (no IC files), short run, the default checkpoint retention of main
# (every second checkpoint plus the newest).
COMMON=(CGOLS_DIM="$DIM" CGOLS_END_FRACTION="$END" CGOLS_NUM_SNAPSHOTS="$NSNAP" CGOLS_IC_MODE=insitu
        CGOLS_EMISSION_FRAMES="$EMISSION")
B_ENV=(CGOLS_COOLING=1 CGOLS_COOLING_DT_LIMIT=0 CGOLS_COOLING_SUBCYCLES=32)  # production model B (run_series_local.sh)
FRAMES=$((NSNAP + 1))
# KEEP=1, ARCHIVE_EVERY=2: the even steps and the newest
kept() { { seq 2 2 "$1"; [ $(($1 % 2)) -eq 0 ] || echo "$1"; } | paste -sd,; }
KEPT=$(kept "$NSNAP")
ALL_STEPS=$(seq 1 "$NSNAP" | paste -sd,)
LATE=$((NSNAP - 1))  # the late restart step (4.5 Myr with the defaults: its checkpoint time is off the grid)
NFAIL=0

# Non-equilibrium chemistry: as run_chemistry_local.sh (network of the production run _chem256fuv_v3).
CHEM_PYTHON=${CHEM_PYTHON:-/export/scratch/bschuber/envs/chemenv/bin/python}
CHEM_NETWORK=${CHEM_NETWORK:-/export/scratch/bschuber/krome_networks/react_galaxy_ism_plus_cr_fuv_savin}
CHEM_KROME_DATA=${CHEM_KROME_DATA:-/export/scratch/lbranca/krome/data}
CHEM_ENV=(CGOLS_X64=1 CGOLS_CHEMISTRY=1 CGOLS_CHEM_NETWORK="$CHEM_NETWORK" CGOLS_CHEM_KROME_DATA="$CHEM_KROME_DATA"
          XLA_PYTHON_CLIENT_PREALLOCATE=false WARP_CACHE_PATH="${WARP_CACHE_PATH:-$OUT/warp_cache}")
# A frame grid of their own (NSNAP and END not used): five frames to 6 Myr, where the end of segment 3 recomputed from
# the restart time of step 2 is one float64 unit off (5.6e-17), so that the segment ends cgols.py hands to a restart
# matter. With four frames they do not.
CHEM_NSNAP=5
CHEM_ENV+=(CGOLS_NUM_SNAPSHOTS="$CHEM_NSNAP" CGOLS_END_FRACTION=0.08)
CHEM_FRAMES=$((CHEM_NSNAP + 1))
CHEM_KEPT=$(kept "$CHEM_NSNAP")
CHEM_ALL_STEPS=$(seq 1 "$CHEM_NSNAP" | paste -sd,)
CHEM_MISSING=
if [[ " $ONLY " == *" chem"* ]]; then
    if ! "$CHEM_PYTHON" -c "import importlib.util as u, sys
sys.exit(any(u.find_spec(m) is None for m in ('diffrax', 'gradsolve', 'warp')))" 2>/dev/null; then
        CHEM_MISSING="CHEM_PYTHON=$CHEM_PYTHON does not exist or lacks diffrax, gradsolve or warp-lang"
    elif [ ! -f "$CHEM_NETWORK" ]; then
        CHEM_MISSING="no network file CHEM_NETWORK=$CHEM_NETWORK"
    elif [ ! -d "$CHEM_KROME_DATA" ]; then
        CHEM_MISSING="no KROME data folder CHEM_KROME_DATA=$CHEM_KROME_DATA"
    fi
fi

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
    [ -L "$OUT/$name/cgols.py" ] || ln -s "$HERE/cgols.py" "$OUT/$name/cgols.py"  # a second leg reuses the folder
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
# off_grid NAME: whether the restart NAME started from a checkpoint time off the frame grid (the case its fix is for;
# whether the clock lands off the grid depends on the run, e.g. on the CPU thread count)
off_grid() {
    if grep -q "is off the frame grid by rounding" "$OUT/$1.log"; then
        echo "INFO $1: the checkpoint time was off the frame grid (the case of the fix was exercised)"
    else
        echo "INFO $1: the checkpoint time was on the frame grid (the case of the fix was NOT exercised in this run)"
    fi | tee -a "$OUT/SUMMARY"
}
# check_run RUNDIR TAG NUM_FRAMES [--checkpoints LIST]: the run check, with the emission maps of EMISSION
check_run() { check run "$@" --emission "$EMISSION"; }
# check_frames DIR_A DIR_B: the frames of a restart (DIR_B) against the uninterrupted run's, maps within EMISSION_RTOL
check_frames() { check frames "$@" --emission-rtol "$EMISSION_RTOL"; }

echo "port_smoke: device $DEVICE, D=$DIM, end fraction $END, $NSNAP frames, emission frames '$EMISSION', runs: $ONLY," \
    "XLA_FLAGS '${XLA_FLAGS:-}'" \
    | tee "$OUT/SUMMARY"

# ---- model A (FD WENO5 + LSRK4, central wind) ----
if wants A && run A CGOLS_RUN_TAG=_portA CGOLS_CHECKPOINT_KEEP=0; then
    check_run "$OUT/A" _portA "$FRAMES" --checkpoints "$ALL_STEPS"
fi
# Restart from the checkpoint of step 2 into a new tag: the final state and the frames of the remaining segments must
# equal the uninterrupted run's bit for bit (one process).
if wants A_restart && run A_restart CGOLS_RUN_TAG=_portA_r \
        CGOLS_RESTART_FROM="$OUT/A/data/cgols_checkpoints_portA" CGOLS_RESTART_STEP=2; then
    check_run "$OUT/A_restart" _portA_r $((NSNAP - 2))
    check same "$(final A _portA)" "$(final A_restart _portA_r)"
    check_frames "$OUT/A/cgols_snapshots_portA" "$OUT/A_restart/cgols_snapshots_portA_r"
fi
# The same from step NSNAP - 1, whose checkpoint time the upstream clock leaves one float32 unit above the frame grid
# (4.5000005 Myr): cgols.py restarts on the grid time, as the uninterrupted run does (fails without that).
if wants A_restart3 && run A_restart3 CGOLS_RUN_TAG=_portA_r3 \
        CGOLS_RESTART_FROM="$OUT/A/data/cgols_checkpoints_portA" CGOLS_RESTART_STEP="$LATE"; then
    check_run "$OUT/A_restart3" _portA_r3 $((NSNAP - LATE))
    off_grid A_restart3
    check same "$(final A _portA)" "$(final A_restart3 _portA_r3)"
    check_frames "$OUT/A/cgols_snapshots_portA" "$OUT/A_restart3/cgols_snapshots_portA_r3"
fi
# Two legs in one tag, as the production runners chain them: leg 1 runs the first half of the frame grid (half the
# frames to half the end time: the same grid), leg 2 resumes with CGOLS_RESTART_FROM=latest and the run's own frame
# count. It must continue the checkpoint numbering, keep main's retention, append the frames and the diag log, and end
# bit-identical to A.
if wants A_latest && [ $((NSNAP % 2)) -eq 0 ]; then
    HALF_END=$("$PYTHON" -c "print($END / 2)")
    if run A_latest CGOLS_RUN_TAG=_portA_l CGOLS_NUM_SNAPSHOTS=$((NSNAP / 2)) CGOLS_END_FRACTION="$HALF_END"; then
        LEG1_DIAG=$(grep -c '^\[diag\]' "$OUT/A_latest/cgols_logs/cgols_diag_portA_l.log")
        mv "$OUT/A_latest.log" "$OUT/A_latest.leg1.log"
        if run A_latest CGOLS_RUN_TAG=_portA_l CGOLS_RESTART_FROM=latest; then
            check_run "$OUT/A_latest" _portA_l "$FRAMES" --checkpoints "$KEPT"
            check same "$(final A _portA)" "$(final A_latest _portA_l)"
            check_frames "$OUT/A/cgols_snapshots_portA" "$OUT/A_latest/cgols_snapshots_portA_l"
            check record "$OUT/A_latest" _portA_l "1,$((NSNAP / 2 + 1))"
            LEG2_DIAG=$(grep -c '^\[diag\]' "$OUT/A_latest/cgols_logs/cgols_diag_portA_l.log")
            A_DIAG=$(grep -c '^\[diag\]' "$OUT/A/cgols_logs/cgols_diag_portA.log")
            if [ "$LEG2_DIAG" -gt "$LEG1_DIAG" ] && [ "$LEG2_DIAG" -ge "$A_DIAG" ]; then
                echo "PASS A_latest: diag log appended ($LEG1_DIAG lines after leg 1, $LEG2_DIAG after leg 2; A: $A_DIAG)" \
                    | tee -a "$OUT/SUMMARY"
            else
                fail "A_latest: diag log not appended ($LEG1_DIAG lines after leg 1, $LEG2_DIAG after leg 2; A: $A_DIAG)"
            fi
        fi
    fi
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
if wants A_oldckpt && [ -z "${OLD_CKPT:-}" ]; then
    echo "SKIP A_oldckpt: OLD_CKPT (a checkpoint directory of the fork's old main) is not set" | tee -a "$OUT/SUMMARY"
elif wants A_oldckpt; then
    EXPECT_EXIT=1 run A_oldckpt CGOLS_RUN_TAG=_portA_old CGOLS_RESTART_FROM="$OLD_CKPT"
    if grep -q "format of the fork's old astronomix" "$OUT/A_oldckpt.log"; then
        echo "PASS A_oldckpt: old checkpoint refused with a message" | tee -a "$OUT/SUMMARY"
    else
        fail "A_oldckpt: no format message in $OUT/A_oldckpt.log"
    fi
fi
# The own-speed shear waves (CGOLS_PP_SHEAR=own): a run and its restart, bit for bit; a restart of its checkpoint with
# the default rule is refused (other numerics than recorded), and so is the rule without the dual energy.
if wants own && run own CGOLS_RUN_TAG=_portown CGOLS_PP_SHEAR=own; then
    OWN_CKPT=(CGOLS_RESTART_FROM="$OUT/own/data/cgols_checkpoints_portown" CGOLS_RESTART_STEP=2)
    check_run "$OUT/own" _portown "$FRAMES" --checkpoints "$KEPT"
    [ -e "$(final A _portA)" ] && check differs "$(final A _portA)" "$(final own _portown)" --rtol 1e-6
    if run own_restart CGOLS_RUN_TAG=_portown_r CGOLS_PP_SHEAR=own "${OWN_CKPT[@]}"; then
        check same "$(final own _portown)" "$(final own_restart _portown_r)"
        check_frames "$OUT/own/cgols_snapshots_portown" "$OUT/own_restart/cgols_snapshots_portown_r"
    fi
    EXPECT_EXIT=1 run own_changed CGOLS_RUN_TAG=_portown_c "${OWN_CKPT[@]}"
    # port-note: CGOLS_DUAL_ENERGY=0 must be refused with CGOLS_PP_SHEAR=own (for port/g2/check_runner_env.py)
    EXPECT_EXIT=1 run own_nodual CGOLS_RUN_TAG=_portown_n CGOLS_PP_SHEAR=own CGOLS_DUAL_ENERGY=0
    if grep -q "written with other numerics: CGOLS_PP_SHEAR 'own' -> 'common'" "$OUT/own_changed.log" \
            && grep -q "requires CGOLS_DUAL_ENERGY=1" "$OUT/own_nodual.log" \
            && [ ! -e "$OUT/own_changed/cgols_snapshots_portown_c" ]; then
        echo "PASS own: changed rule at a restart and missing dual energy refused" | tee -a "$OUT/SUMMARY"
    else
        fail "own: not refused as expected (logs $OUT/own_changed.log, $OUT/own_nodual.log)"
    fi
fi
# Other physics at a restart: A's checkpoint of step 2 with the cooling switched on is refused without the override; with
# it the run goes on, is recorded with its own physics, and its own restart needs no override and equals it bit for bit.
if wants physics; then
    PHYSICS_ENV=("${B_ENV[@]}" CGOLS_RESTART_FROM="$OUT/A/data/cgols_checkpoints_portA" CGOLS_RESTART_STEP=2)
    EXPECT_EXIT=1 run physics_changed CGOLS_RUN_TAG=_portAph_c "${PHYSICS_ENV[@]}"
    if grep -q "written with other physics: CGOLS_COOLING False -> True. .*CGOLS_RESTART_CHANGE_PHYSICS=1" \
            "$OUT/physics_changed.log" && [ ! -e "$OUT/physics_changed/cgols_snapshots_portAph_c" ]; then
        echo "PASS physics: changed physics at a restart refused" | tee -a "$OUT/SUMMARY"
    else
        fail "physics: not refused as expected (log $OUT/physics_changed.log)"
    fi
    if run physics_branch CGOLS_RUN_TAG=_portAph CGOLS_CHECKPOINT_KEEP=0 CGOLS_RESTART_CHANGE_PHYSICS=1 \
            "${PHYSICS_ENV[@]}"; then
        check_run "$OUT/physics_branch" _portAph $((NSNAP - 2))
        check record "$OUT/physics_branch" _portAph 1 CGOLS_COOLING=true
        check differs "$(final A _portA)" "$(final physics_branch _portAph)" --rtol 1e-6
        if run physics_restart CGOLS_RUN_TAG=_portAph_r "${B_ENV[@]}" \
                CGOLS_RESTART_FROM="$OUT/physics_branch/data/cgols_checkpoints_portAph" CGOLS_RESTART_STEP=1; then
            check same "$(final physics_branch _portAph)" "$(final physics_restart _portAph_r)"
        fi
    fi
fi
# Two processes, one device each, x split in two: completes, frames from rank 0 only, final equal to one device to
# rounding; and its restart from step 2 (sharded restore) equals it bit for bit.
if wants mp2 && multiprocess mp2 2 1 CGOLS_RUN_TAG=_portAmp2; then
    check_run "$OUT/mp2" _portAmp2 "$FRAMES" --checkpoints "$KEPT"
    check ranks "$OUT/mp2.proc0.log" "$OUT/mp2.proc1.log"
    check record "$OUT/mp2" _portAmp2 1
    [ -e "$(final A _portA)" ] && check same "$(final A _portA)" "$(final mp2 _portAmp2)" --rtol "$SHARDED_RTOL"
fi
if wants mp2_restart && multiprocess mp2_restart 2 1 CGOLS_RUN_TAG=_portAmp2_r CGOLS_CHECKPOINT_KEEP=0 \
        CGOLS_RESTART_FROM="$OUT/mp2/data/cgols_checkpoints_portAmp2" CGOLS_RESTART_STEP=2; then
    check same "$(final mp2 _portAmp2)" "$(final mp2_restart _portAmp2_r)"
    check_frames "$OUT/mp2/cgols_snapshots_portAmp2" "$OUT/mp2_restart/cgols_snapshots_portAmp2_r"
fi
# The restart of that restart: its record is there and matches (no warning), and the end is again the same.
if wants mp2_restart2 && multiprocess mp2_restart2 2 1 CGOLS_RUN_TAG=_portAmp2_r2 \
        CGOLS_RESTART_FROM="$OUT/mp2_restart/data/cgols_checkpoints_portAmp2_r" CGOLS_RESTART_STEP=1; then
    check record "$OUT/mp2_restart" _portAmp2_r 1 "" "$OUT/mp2_restart2.proc0.log"
    check same "$(final mp2 _portAmp2)" "$(final mp2_restart2 _portAmp2_r2)"
fi
# Four devices in one process, split (1, 2, 2, 1): equal to one device to rounding.
if wants sharded4; then
    SHARD_ENV=(CGOLS_SHARD_SPLIT="(1, 2, 2, 1)")
    [ "$DEVICE" = cpu ] && SHARD_ENV+=(XLA_FLAGS=--xla_force_host_platform_device_count=4)
    if run sharded4 CGOLS_RUN_TAG=_portA4 "${SHARD_ENV[@]}"; then
        check_run "$OUT/sharded4" _portA4 "$FRAMES" --checkpoints "$KEPT"
        [ -e "$(final A _portA)" ] && check same "$(final A _portA)" "$(final sharded4 _portA4)" --rtol "$SHARDED_RTOL"
    fi
fi
# The same from the one-device run's checkpoint of step 2 (identical input state, no IC difference).
if wants sharded4_restart; then
    SHARD_ENV=(CGOLS_SHARD_SPLIT="(1, 2, 2, 1)")
    [ "$DEVICE" = cpu ] && SHARD_ENV+=(XLA_FLAGS=--xla_force_host_platform_device_count=4)
    if run sharded4_restart CGOLS_RUN_TAG=_portA4_r "${SHARD_ENV[@]}" \
            CGOLS_RESTART_FROM="$OUT/A/data/cgols_checkpoints_portA" CGOLS_RESTART_STEP=2; then
        check same "$(final A _portA)" "$(final sharded4_restart _portA4_r)" --rtol "$SHARDED_RESTART_RTOL"
    fi
fi
# A sharded run and its restart from its own checkpoint of step 2, as the production legs are: bit for bit. On a frame
# grid of its own (NSNAP, END and sharded4 not used): five frames to 7.5 Myr, where the end of segment 3 recomputed
# from the restart time is one float32 unit off, so that the segment ends cgols.py hands to a restart matter.
if wants sharded4_resume; then
    SHARD_ENV=(CGOLS_SHARD_SPLIT="(1, 2, 2, 1)" CGOLS_NUM_SNAPSHOTS=5 CGOLS_END_FRACTION=0.1)
    [ "$DEVICE" = cpu ] && SHARD_ENV+=(XLA_FLAGS=--xla_force_host_platform_device_count=4)
    if run sharded4_whole CGOLS_RUN_TAG=_portA4_w "${SHARD_ENV[@]}" && run sharded4_resume CGOLS_RUN_TAG=_portA4_s \
            "${SHARD_ENV[@]}" CGOLS_RESTART_FROM="$OUT/sharded4_whole/data/cgols_checkpoints_portA4_w" \
            CGOLS_RESTART_STEP=2; then
        check same "$(final sharded4_whole _portA4_w)" "$(final sharded4_resume _portA4_s)"
        check_frames "$OUT/sharded4_whole/cgols_snapshots_portA4_w" "$OUT/sharded4_resume/cgols_snapshots_portA4_s"
    fi
fi

# ---- model B (FD + operator-split KI02 cooling with FUV point-source heating, as production) ----
if wants B && run B CGOLS_RUN_TAG=_portB "${B_ENV[@]}"; then
    check_run "$OUT/B" _portB "$FRAMES" --checkpoints "$KEPT"
fi
if wants B_restart && run B_restart CGOLS_RUN_TAG=_portB_r "${B_ENV[@]}" \
        CGOLS_RESTART_FROM="$OUT/B/data/cgols_checkpoints_portB" CGOLS_RESTART_STEP=2; then
    check same "$(final B _portB)" "$(final B_restart _portB_r)"
    check_frames "$OUT/B/cgols_snapshots_portB" "$OUT/B_restart/cgols_snapshots_portB_r"
fi

# ---- model C (star clusters; full-grid and local-box kernels) ----
if wants C && run C CGOLS_RUN_TAG=_portC CGOLS_FEEDBACK=clusters; then
    check_run "$OUT/C" _portC "$FRAMES" --checkpoints "$KEPT"
fi
if wants C_restart && run C_restart CGOLS_RUN_TAG=_portC_r CGOLS_FEEDBACK=clusters \
        CGOLS_RESTART_FROM="$OUT/C/data/cgols_checkpoints_portC" CGOLS_RESTART_STEP=2; then
    check same "$(final C _portC)" "$(final C_restart _portC_r)"
    check_frames "$OUT/C/cgols_snapshots_portC" "$OUT/C_restart/cgols_snapshots_portC_r"
fi
if wants Clocal && run Clocal CGOLS_RUN_TAG=_portClocal CGOLS_FEEDBACK=clusters CGOLS_CLUSTER_KERNEL=local \
        CGOLS_CLUSTER_OVERLAP=sum; then
    check_run "$OUT/Clocal" _portClocal "$FRAMES" --checkpoints "$KEPT"
fi

# ---- FV-A (VL2 + HLLC + PLM, SIMPLE_SOURCE external gravity) ----
if wants FV && run FV CGOLS_RUN_TAG=_portFV CGOLS_SOLVER=fv CGOLS_CHECKPOINT_KEEP=0; then
    check_run "$OUT/FV" _portFV "$FRAMES" --checkpoints "$ALL_STEPS"
fi
if wants FV_restart3 && run FV_restart3 CGOLS_RUN_TAG=_portFV_r3 CGOLS_SOLVER=fv \
        CGOLS_RESTART_FROM="$OUT/FV/data/cgols_checkpoints_portFV" CGOLS_RESTART_STEP="$LATE"; then
    off_grid FV_restart3
    check same "$(final FV _portFV)" "$(final FV_restart3 _portFV_r3)"
    check_frames "$OUT/FV/cgols_snapshots_portFV" "$OUT/FV_restart3/cgols_snapshots_portFV_r3"
fi
if wants FV_sharded4; then
    SHARD_ENV=(CGOLS_SHARD_SPLIT="(1, 2, 2, 1)")
    [ "$DEVICE" = cpu ] && SHARD_ENV+=(XLA_FLAGS=--xla_force_host_platform_device_count=4)
    if run FV_sharded4 CGOLS_RUN_TAG=_portFV4 CGOLS_SOLVER=fv "${SHARD_ENV[@]}"; then
        check_run "$OUT/FV_sharded4" _portFV4 "$FRAMES" --checkpoints "$KEPT"
        [ -e "$(final FV _portFV)" ] && check same "$(final FV _portFV)" "$(final FV_sharded4 _portFV4)" --rtol "$SHARDED_RTOL"
    fi
fi

# ---- FV-A with the PPM corrector (CGOLS_FV_RECON=ppm, three ghost cells) ----
if wants FV_ppm && run FV_ppm CGOLS_RUN_TAG=_portFVppm CGOLS_SOLVER=fv CGOLS_FV_RECON=ppm; then
    check_run "$OUT/FV_ppm" _portFVppm "$FRAMES" --checkpoints "$KEPT"
    # PPM, not the PLM corrector under a ppm tag.
    [ -e "$(final FV _portFV)" ] && check differs "$(final FV _portFV)" "$(final FV_ppm _portFVppm)" --rtol 1e-6
fi
# PPM's limiter is discontinuous in its data (_reconstruction_ppm._ppm_face_values): a round-off difference flips
# it in single cells. The in-situ IC of a sharded run differs from the one-device IC by rounding (4e-8), which PPM turns
# into differences of 2 % (density) to 20 % (velocity) of the largest values by 1.5 Myr at D=32, as large as a seeded
# 4e-8 perturbation of the one-device IC gives (CGOLS_IC_SEED; PLM: below 1e-6). So the cold sharded run is checked on
# its own, and the comparison with one device starts from the one-device run's checkpoint of step 2 (identical input
# state; 3.8e-4 of the largest velocity at 6 Myr, measured on the CPU).
SHARD_ENV=(CGOLS_SHARD_SPLIT="(1, 2, 2, 1)")
[ "$DEVICE" = cpu ] && SHARD_ENV+=(XLA_FLAGS=--xla_force_host_platform_device_count=4)
if wants FV_ppm_sharded4 && run FV_ppm_sharded4 CGOLS_RUN_TAG=_portFVppm4 CGOLS_SOLVER=fv CGOLS_FV_RECON=ppm \
        "${SHARD_ENV[@]}"; then
    check_run "$OUT/FV_ppm_sharded4" _portFVppm4 "$FRAMES" --checkpoints "$KEPT"
fi
if wants FV_ppm_sharded4_restart && run FV_ppm_sharded4_restart CGOLS_RUN_TAG=_portFVppm4_r CGOLS_SOLVER=fv \
        CGOLS_FV_RECON=ppm "${SHARD_ENV[@]}" CGOLS_RESTART_FROM="$OUT/FV_ppm/data/cgols_checkpoints_portFVppm" \
        CGOLS_RESTART_STEP=2; then
    check same "$(final FV_ppm _portFVppm)" "$(final FV_ppm_sharded4_restart _portFVppm4_r)" --rtol "$SHARDED_RTOL"
fi

# ---- model B with non-equilibrium chemistry (CGOLS_CHEMISTRY=1: FD, float64, KROME network, per-cell Warp kernel) ----
# wants_chem NAME: selected, and what it needs is there (otherwise a SKIP line)
wants_chem() {
    wants "$1" || return 1
    [ -z "$CHEM_MISSING" ] && return 0
    echo "SKIP $1: $CHEM_MISSING" | tee -a "$OUT/SUMMARY"
    return 1
}
# chem_run NAME [VAR=VALUE ...]: run() with the chemistry environment and the equilibrium table of an earlier chem* run
chem_run() {
    local name=$1 table
    shift
    mkdir -p "$OUT/$name/data/initial"
    for table in ${CHEM_TABLE:+"$CHEM_TABLE"} "$OUT"/chem*/data/initial/cgols_chem_equilibrium_*.npz; do
        [ -f "$table" ] && [ ! -e "$OUT/$name/data/initial/${table##*/}" ] && cp "$table" "$OUT/$name/data/initial/"
    done
    PYTHON="$CHEM_PYTHON" run "$name" "${CHEM_ENV[@]}" "$@"
}
# chem_check NAME TAG NUM_FRAMES [--checkpoints LIST]
chem_check() {
    local name=$1 tag=$2
    check_run "$OUT/$name" "$tag" "${@:3}" --chemistry
    # (a restart leg skips the message: its species line is printed by the build of the configuration all the same)
    check chemistry "$OUT/$name" "$tag" "$OUT/$name.log"
}
if wants_chem chem && chem_run chem CGOLS_RUN_TAG=_portchem CGOLS_CHECKPOINT_KEEP=0; then
    chem_check chem _portchem "$CHEM_FRAMES" --checkpoints "$CHEM_ALL_STEPS"
fi
# Bit for bit: cgols.py hands the uninterrupted run's segment ends to the restart (a case where that matters, see
# CHEM_NSNAP).
if wants_chem chem_restart && chem_run chem_restart CGOLS_RUN_TAG=_portchem_r \
        CGOLS_RESTART_FROM="$OUT/chem/data/cgols_checkpoints_portchem" CGOLS_RESTART_STEP=2; then
    chem_check chem_restart _portchem_r $((CHEM_NSNAP - 2))
    check same "$(final chem _portchem)" "$(final chem_restart _portchem_r)"
    check_frames "$OUT/chem/cgols_snapshots_portchem" "$OUT/chem_restart/cgols_snapshots_portchem_r"
fi
# The restart of that restart, from its second checkpoint: its record is there and matches, and the end is the same.
if wants_chem chem_restart2 && chem_run chem_restart2 CGOLS_RUN_TAG=_portchem_r2 \
        CGOLS_RESTART_FROM="$OUT/chem_restart/data/cgols_checkpoints_portchem_r" CGOLS_RESTART_STEP=2; then
    check record "$OUT/chem_restart" _portchem_r 1 CGOLS_CHEMISTRY=true "$OUT/chem_restart2.log"
    check same "$(final chem _portchem)" "$(final chem_restart2 _portchem_r2)"
fi
# XLA on the CPU aborts a collective that waits 40 s for the other devices; the reaction of one block can take longer.
CHEM_CPU_DEVICES="XLA_FLAGS=--xla_force_host_platform_device_count=4 --xla_cpu_collective_call_terminate_timeout_seconds=3600"
if wants_chem chem_sharded4; then
    SHARD_ENV=(CGOLS_SHARD_SPLIT="(1, 2, 2, 1)")
    [ "$DEVICE" = cpu ] && SHARD_ENV+=("$CHEM_CPU_DEVICES")
    if chem_run chem_sharded4 CGOLS_RUN_TAG=_portchem4 "${SHARD_ENV[@]}"; then
        chem_check chem_sharded4 _portchem4 "$CHEM_FRAMES" --checkpoints "$CHEM_KEPT"
        [ -e "$(final chem _portchem)" ] && check same "$(final chem _portchem)" "$(final chem_sharded4 _portchem4)" \
            --rtol "$CHEM_SHARDED_RTOL" --hydro-rtol "$CHEM_SHARDED_HYDRO_RTOL"
    fi
fi
# The same from the one-device run's checkpoint of step 2 (identical input state, no IC difference).
if wants_chem chem_sharded4_restart; then
    SHARD_ENV=(CGOLS_SHARD_SPLIT="(1, 2, 2, 1)")
    [ "$DEVICE" = cpu ] && SHARD_ENV+=("$CHEM_CPU_DEVICES")
    if chem_run chem_sharded4_restart CGOLS_RUN_TAG=_portchem4_r "${SHARD_ENV[@]}" \
            CGOLS_RESTART_FROM="$OUT/chem/data/cgols_checkpoints_portchem" CGOLS_RESTART_STEP=2; then
        check same "$(final chem _portchem)" "$(final chem_sharded4_restart _portchem4_r)" \
            --rtol "$CHEM_SHARDED_RTOL" --hydro-rtol "$CHEM_SHARDED_HYDRO_RTOL"
    fi
fi
# Sub-cycled chemistry (CGOLS_CHEM_STEP_MYR): the clock starts at every checkpoint interval and is flushed at its end,
# so a restart is bit-identical here too; the run must differ from the one that reacts every step.
if wants_chem chem_step && chem_run chem_step CGOLS_RUN_TAG=_portchems CGOLS_CHEM_STEP_MYR=1 CGOLS_CHECKPOINT_KEEP=0; then
    chem_check chem_step _portchems "$CHEM_FRAMES" --checkpoints "$CHEM_ALL_STEPS"
    if grep -q "reacting every 1 Myr" "$OUT/chem_step.log" \
            && ! cmp -s "$(final chem _portchem)" "$(final chem_step _portchems)"; then
        echo "PASS chem_step: reacts every 1 Myr, not every step" | tee -a "$OUT/SUMMARY"
    else
        fail "chem_step: no sub-cycling (log line missing, or the final state is that of chem)"
    fi
fi
if wants_chem chem_step_restart && chem_run chem_step_restart CGOLS_RUN_TAG=_portchems_r CGOLS_CHEM_STEP_MYR=1 \
        CGOLS_RESTART_FROM="$OUT/chem_step/data/cgols_checkpoints_portchems" CGOLS_RESTART_STEP=2; then
    check same "$(final chem_step _portchems)" "$(final chem_step_restart _portchems_r)"
    check_frames "$OUT/chem_step/cgols_snapshots_portchems" "$OUT/chem_step_restart/cgols_snapshots_portchems_r"
fi
# What the port cannot run stops with a message before anything is written: the finite-volume solver with chemistry, and
# the emulator / hybrid reaction solvers (branch chem-hybrid-emulator of the fork, never on main).
if wants_chem chem_refused; then
    refused() {
        local name=$1 message=$2
        shift 2
        EXPECT_EXIT=1 chem_run "$name" CGOLS_RUN_TAG=_portrefused "$@"
        if grep -q "$message" "$OUT/$name.log" && [ ! -e "$OUT/$name/cgols_snapshots_portrefused" ]; then
            echo "PASS $name: refused with a message, no frames" | tee -a "$OUT/SUMMARY"
        else
            fail "$name: not refused as expected (log $OUT/$name.log)"
        fi
    }
    refused chem_refused_fv "finite-difference solver only" CGOLS_SOLVER=fv
    refused chem_refused_hybrid "branch chem-hybrid-emulator" CGOLS_CHEM_SOLVER=hybrid
fi

if [ "$NFAIL" -eq 0 ]; then
    NSKIP=$(grep -c '^SKIP' "$OUT/SUMMARY")
    [ "$NSKIP" -eq 0 ] || SKIPPED=" ($NSKIP skipped, see the SKIP lines)"
    echo "port_smoke: ALL PASS${SKIPPED:-}" | tee -a "$OUT/SUMMARY"
    exit 0
fi
echo "port_smoke: $NFAIL FAILED (see the FAIL lines in $OUT/SUMMARY)" | tee -a "$OUT/SUMMARY"
exit 1
