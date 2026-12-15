#!/bin/bash
#SBATCH --job-name=ccool
#SBATCH --account=hk-project-pai00101
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:1
#SBATCH --mem=200G
#SBATCH --output=cgols_ccool_%j.out
#SBATCH --error=cgols_ccool_%j.err
# Partition and --time on the sbatch line. NOT --exclusive (CPU grant: 19 CPU-h per GPU-h).
#
# 12-11 plan step 1 (M82 comparison, cooled model C tests), one GPU, single process. Model C (clustered
# feedback, default preset, local kernel) WITH model B's ki02gf12 cooling and model B's central FUV field
# (CGOLS_FUV_CLUSTERS=central, the opt-in in cgols.py; the 11-12 Dec runs used the code copy ~/astronomix-ccool-ki02 =
# a4ec3e8 + that opt-in, byte-identical to cgols.py here),
# 0 -> 75 Myr, 60 frames, checkpoints every second frame. Cooling settings = model-B production, as the 12-06 local
# runs _C512n128cool / _C512n128cool_CIE (compgpu12).
#
#   sbatch -p <partition> -t <time> --export=ALL,CGOLS_RUN_TAG=_C256cool,CGOLS_DIM=256,CGOLS_NUM_CLUSTERS=16,\
#          EXP_CL=16x119.1,EXP_CUBE=10 run_horeka_ccool.sh
#   optional: CGOLS_FUV_KS_A=2.5e-3 (disc FUV x10); CGOLS_RESTART_FROM=latest (continuation leg, same tag)
#   MHD (branch M82_MHD): add CGOLS_MHD=1 and the cluster loops CGOLS_B_INJECT_EPS=1e-3[,CGOLS_B_INJECT_SHAPE=poloidal];
#   the start-up check then also requires the MHD lines of cgols.py.
#   EXP_CL "<N>x<R>" and EXP_CUBE <cells> are what the start-up line must show ("<N> x R = <R> pc",
#   "(<cells>^3-cell cubes)"); otherwise the job stops its own run.
#
# GPU: Slurm assigns it (CUDA_VISIBLE_DEVICES); cgols.py's autocvd call is replaced by the no-op shim
# (gpuq/autocvd_shim) so it cannot re-number the device inside the job's cgroup.
# Site/env by architecture: aarch64 (gpu-b200) -> horeka2arm / astro-arm, x86_64 (gpu-h200) -> horeka2 / astro.
case "$(uname -m)" in
    aarch64) export CGOLS_SITE=horeka2arm ;;
    x86_64) export CGOLS_SITE=horeka2 ;;
    *) echo "unknown architecture $(uname -m)"; exit 1 ;;
esac
: "${CGOLS_RUN_TAG:?}" "${CGOLS_DIM:?}" "${CGOLS_NUM_CLUSTERS:?}" "${EXP_CL:?}" "${EXP_CUBE:?}"
export CGOLS_RESTART_FROM="${CGOLS_RESTART_FROM:-}"
source "$SLURM_SUBMIT_DIR/_site_env.sh" || exit 1
export PYTHONPATH="$REPO:$CGOLS_DIR/gpuq/autocvd_shim"
cgols_preflight
[ -f "$REPO/COMMIT" ] && echo "code copy of: $(cat "$REPO/COMMIT")"
git -C "$REPO" rev-parse --short HEAD 2>/dev/null | sed "s/^/git HEAD: /"
echo "cgols.py md5 $(md5sum "$CGOLS_DIR/cgols.py" | cut -d' ' -f1)"
cgols_check_workspace || exit 1
echo "node $SLURM_JOB_NODELIST ($SLURM_JOB_PARTITION), CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
nvidia-smi -L
cd "$CGOLS_DIR" || exit 1
grep -q 'FUV_CLUSTERS = os.environ.get("CGOLS_FUV_CLUSTERS"' cgols.py || { echo "ABORT: no CGOLS_FUV_CLUSTERS opt-in"; exit 4; }
AX=$(JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES="" python -c 'import astronomix; print(astronomix.__file__)' 2>/dev/null)
case "$AX" in "$REPO"/*) echo "astronomix: $AX" ;; *) echo "ABORT: astronomix from '$AX', not the copy"; exit 4 ;; esac
T=${CGOLS_RUN_TAG#_}
[ -L "cgols_snapshots$CGOLS_RUN_TAG" ] && [ -d "cgols_snapshots$CGOLS_RUN_TAG/" ] || { echo "ABORT: frames link missing"; exit 4; }
[ -L "figures/cgols/$T" ] && [ -d "figures/cgols/$T/" ] || { echo "ABORT: figures link missing"; exit 4; }
if [ -z "$CGOLS_RESTART_FROM" ] && [ -n "$(ls -A "data/cgols_checkpoints$CGOLS_RUN_TAG" 2>/dev/null)" ]; then
    echo "ABORT: fresh start but data/cgols_checkpoints$CGOLS_RUN_TAG is not empty (a cold start would wipe it)"; exit 4
fi

export CGOLS_SOLVER=fd CGOLS_IC_MODE=insitu CGOLS_SHARD_SPLIT="(1, 1, 1, 1)"
export CGOLS_FEEDBACK=clusters CGOLS_CLUSTER_KERNEL=local CGOLS_CLUSTER_OVERLAP=sum
export CGOLS_COOLING=1 CGOLS_FUV_CLUSTERS=central CGOLS_COOLING_DT_LIMIT=0 CGOLS_COOLING_SUBCYCLES=32 CGOLS_COOLING_PALLAS=1
export CGOLS_FUV_KS_A="${CGOLS_FUV_KS_A:-2.5e-4}"
export CGOLS_NUM_SNAPSHOTS=60
# Checkpoints: cgols.py default (since 2026-12-14) = every second frame + the newest one.
N=${EXP_CL%x*}; R=${EXP_CL#*x}
WANT_CL=": $N x R = $R pc"; WANT_CUBE="($EXP_CUBE^3-cell cubes)"
WANT_KS="disk SF Kennicutt-Schmidt $(awk -v a="$CGOLS_FUV_KS_A" 'BEGIN { printf "%g", a }') Sigma^1.4"
OUT=cgols_logs/run${CGOLS_RUN_TAG}_console.log
DIAG=cgols_logs/cgols_diag${CGOLS_RUN_TAG}.log
env | grep -E '^(CGOLS_|XLA_|PYTHONPATH|CUDA_VISIBLE|JAX_)' | sort
echo "$(date -Is) start $CGOLS_RUN_TAG; console $OUT (appended)"
start_lines=$(grep -c "^Model-C clusters" "$OUT" 2>/dev/null); start_lines=${start_lines:-0}
python cgols.py >> "$OUT" 2>&1 < /dev/null &
pid=$!
checked=0
stop_own(){ kill "$pid" 2>/dev/null; sleep 30; kill -0 "$pid" 2>/dev/null && kill -9 "$pid"; wait "$pid"; }
while kill -0 "$pid" 2>/dev/null; do
    sleep 30
    if [ $checked = 0 ] && [ "$(grep -c "^Model-C clusters" "$OUT")" -gt "$start_lines" ]; then
        cl=$(grep "^Model-C clusters" "$OUT" | tail -1); co=$(grep "^Radiative cooling" "$OUT" | tail -1)
        echo "$(date -Is) start-up: $cl"; echo "$(date -Is) start-up: $co"
        if ! echo "$cl" | grep -qF "$WANT_CL" || ! echo "$cl" | grep -q "kernel local" || ! echo "$cl" | grep -qF "$WANT_CUBE" \
           || ! echo "$co" | grep -q "ki02gf12 curve" || ! echo "$co" | grep -q "32 sub-cycles" \
           || ! echo "$co" | grep -q "attenuation los" || ! echo "$co" | grep -qF "$WANT_KS"; then
            echo "$(date -Is) START-UP CHECK FAILED: want '$WANT_CL', 'kernel local', '$WANT_CUBE', ki02gf12, 32 sub-cycles, los, '$WANT_KS'"
            stop_own; exit 6
        fi
        # MHD runs (CGOLS_MHD=1, branch M82_MHD): the field set-up and the cluster loops must be on as asked.
        if [ "${CGOLS_MHD:-0}" = 1 ]; then
            mh=$(grep "^MHD ON" "$OUT" | tail -1); ml=$(grep "^MHD cluster loops ON" "$OUT" | tail -1)
            echo "$(date -Is) start-up: $mh"; [ -n "$ml" ] && echo "$(date -Is) start-up: $ml"
            if [ -z "$mh" ] || { [ -n "${CGOLS_B_INJECT_EPS:-}" ] && ! echo "$ml" | grep -q "${CGOLS_B_INJECT_SHAPE:-toroidal} loops"; }; then
                echo "$(date -Is) START-UP CHECK FAILED: want 'MHD ON' and, with CGOLS_B_INJECT_EPS, '${CGOLS_B_INJECT_SHAPE:-toroidal} loops'"
                stop_own; exit 6
            fi
        fi
        echo "$(date -Is) start-up check passed"
        checked=1
    fi
    if [ $checked = 1 ] && [ -f "$DIAG" ]; then
        if tail -n 1 "$DIAG" | grep -qiw nan; then echo "$(date -Is) WATCHDOG: NaN in $(tail -n 1 "$DIAG" | cut -c1-160)"; stop_own; exit 5; fi
        age=$(( $(date +%s) - $(stat -c %Y "$DIAG") ))
        if [ "$age" -gt 3600 ]; then echo "$(date -Is) WATCHDOG: diag log silent for $age s"; stop_own; exit 5; fi
    fi
done
wait "$pid"; rc=$?
echo "$(date -Is) end $CGOLS_RUN_TAG python rc=$rc; frames $(ls cgols_snapshots$CGOLS_RUN_TAG/frame_*.npz 2>/dev/null | wc -l); $(grep '^time_integration wall time' "$OUT" | tail -1)"
exit $rc
