#!/bin/bash
#SBATCH --job-name=cgols_banalysis
#SBATCH --account=hk-project-pai00101
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --output=cgols_banalysis_%j.out
#SBATCH --error=cgols_banalysis_%j.err

# Model-B checkpoint analyses on one HoreKa CPU node, where the checkpoints lie
# (B2048: 60 x 344 GB, not moved): the same set as B256/B512/B1024 on JARVIS.
#   wind       cgols_b_wind.py          -> data/studies/wind_measure_<RUN>.npz
#   emission   cgols_emission.py ki02   -> data/studies/emission_<TAG>.npz
#   mask       same, H-alpha/EM disk mask 0.5 kpc -> emission_<TAG>_diskmask.npz
#   t25        mask, one checkpoint at 25 Myr     -> emission_<TAG>_diskmask_t25.npz
#   coollen    cgols_cooling_length.py  -> data/studies/cooling_length<TAG>.npz
# Emission and cooling length run NPROC processes x THR threads on step ranges
# (one cache each, merged at the end); figures are made later on compgpu12
# from the merged caches (--figures-only).
#
#   cd ~/astronomix-banalysis/pytests/self_gravity/cgols
#   sbatch -p dev-cpu -t 1:00:00 --export=ALL,B_TAG=_B2048,B_SMOKE=20 run_horeka_b_analysis.sh
#   sbatch -p large -t 24:00:00 --export=ALL,B_TAG=_B2048 run_horeka_b_analysis.sh
#
# B_TAG        run tag (_B2048)
# B_ROOTS      checkpoint roots, first match per step wins (default: B2048's three dirs)
# B_TASKS      subset of "wind emission mask t25 coollen" (default all)
# B_SMOKE      one step: every task on that step only, caches in data/studies/smoke/
# NPROC, THR   processes per task and threads per process (default 6 x 8)
# B_STEPS a-b  only these steps, one process per step and task, part caches only
#              (no merge; for 1 h dev-cpu jobs: 4 steps with THR=16 take ~25 min);
#              then one job with B_TASKS=merge merges every part in studies/parts_<RUN>

export CGOLS_SITE="${CGOLS_SITE:-horeka2}"
source "$SLURM_SUBMIT_DIR/_site_env.sh" || exit 1
HERE="$CGOLS_DIR"
export PYTHONPATH="$REPO:$HERE:$HERE/gpuq/autocvd_shim${PYTHONPATH:+:$PYTHONPATH}"
export JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=
[ -f "$REPO/COMMIT" ] && echo "code copy of: $(cat "$REPO/COMMIT")"
cd "$HERE" || exit 1
[ -L data ] && [ -d data ] || { echo "ERROR: link ./data to the workspace first" >&2; exit 1; }
: "${B_TAG:?set B_TAG, e.g. _B2048}"
RUN=${B_TAG#_}
W=$(readlink -f data)
B_ROOTS=${B_ROOTS:-"$W/cgols_checkpoints${B_TAG}e $W/cgols_checkpoints${B_TAG}_archive $W/cgols_checkpoints${B_TAG}"}
B_TASKS=${B_TASKS:-"wind emission mask t25 coollen"}
NPROC=${NPROC:-6}; THR=${THR:-8}
echo "node $SLURM_JOB_NODELIST: $(nproc) CPUs, $(free -g | awk '/Mem:/{print $2}') GB; tasks: $B_TASKS"

# One directory of step links over all roots (first root wins), for the scripts that take one root.
ALL=$W/cgols_checkpoints${B_TAG}_all
mkdir -p "$ALL"
for root in $B_ROOTS; do
    for d in "$root"/[0-9]*; do
        s=$(basename "$d")
        [ -f "$d/_CHECKPOINT_METADATA" ] && [ ! -e "$ALL/$s" ] && ln -s "$d" "$ALL/$s"
    done
done
echo "steps in $ALL: $(ls "$ALL" | sort -n | tr '\n' ' ')"
NSTEPS=$(ls "$ALL" | wc -l)

STUDIES=$W/studies; [ -n "$B_SMOKE" ] && STUDIES=$W/studies/smoke
PARTS=$STUDIES/parts_$RUN; LOGS=$HERE/cgols_logs/banalysis_${SLURM_JOB_ID}
mkdir -p "$STUDIES" "$PARTS" "$LOGS"

ranges() {  # step ranges a-b for NPROC processes (or the smoke step, or one per step of B_STEPS)
    if [ -n "$B_SMOKE" ]; then echo "$B_SMOKE-$B_SMOKE"; return; fi
    if [ -n "$B_STEPS" ]; then
        for ((s=${B_STEPS%-*}; s<=${B_STEPS#*-}; s++)); do [ -e "$ALL/$s" ] && echo "$s-$s"; done
        return
    fi
    for ((i=0; i<NPROC; i++)); do echo "$(( i*NSTEPS/NPROC + 1 ))-$(( (i+1)*NSTEPS/NPROC ))"; done
}

timed() {  # timed <log> <cmd...>: run with peak-RSS accounting
    local log=$1; shift
    /usr/bin/time -v "$@" > "$log" 2>&1
}

emission() {  # emission <cache tag> <extra args...>
    local tag=$1; shift
    local parts=() i=0
    for r in $(ranges); do
        local c=$PARTS/emission${tag}_s$r.npz
        timed "$LOGS/emission${tag}_s$r.log" python cgols_emission.py --tag "$tag" --temperature-model ki02gf12 \
            --checkpoint-dir "$ALL" --steps "$r" --threads "$THR" --no-figures --cache "$c" "$@" &
        parts+=("$c"); i=$((i+1))
    done
    wait
    [ -z "$B_STEPS" ] && python merge_b_analysis.py emission "$STUDIES/emission${tag}.npz" "${parts[@]}"
}

coollen() {
    local parts=() i=0
    for r in $(ranges); do
        local c=$PARTS/cooling_length${B_TAG}_s$r.npz
        timed "$LOGS/coollen_s$r.log" python cgols_cooling_length.py --tag "$B_TAG" --checkpoint-dir "$ALL" \
            --steps "$r" --map-steps 20,48 --threads "$THR" --cache "$c" &
        parts+=("$c"); i=$((i+1))
    done
    wait
    [ -z "$B_STEPS" ] && python merge_b_analysis.py coollen "$STUDIES/cooling_length${B_TAG}.npz" "${parts[@]}"
}

SECONDS=0
pids=()
for task in $B_TASKS; do
    case $task in
        wind)
            steps_arg=(); wtag=$RUN; wout=$STUDIES
            [ -n "$B_SMOKE" ] && steps_arg=(--steps "$B_SMOKE-$B_SMOKE")
            [ -n "$B_STEPS" ] && { steps_arg=(--steps "$B_STEPS"); wtag=${RUN}_s$B_STEPS; wout=$PARTS; }
            timed "$LOGS/wind.log" python cgols_b_wind.py --tag "$wtag" --roots $B_ROOTS --out "$wout" \
                --workers 16 --parts 4 "${steps_arg[@]}" & pids+=($!) ;;
        emission) emission "$B_TAG" > "$LOGS/emission.log" 2>&1 & pids+=($!) ;;
        mask) emission "${B_TAG}_diskmask" --halpha-disk-mask-kpc 0.5 > "$LOGS/mask.log" 2>&1 & pids+=($!) ;;
        coollen) coollen > "$LOGS/coollen.log" 2>&1 & pids+=($!) ;;
        t25) ;;  # after the others (one checkpoint)
        merge)
            python merge_b_analysis.py emission "$STUDIES/emission${B_TAG}.npz" "$PARTS"/emission${B_TAG}_s*.npz
            python merge_b_analysis.py emission "$STUDIES/emission${B_TAG}_diskmask.npz" "$PARTS"/emission${B_TAG}_diskmask_s*.npz
            python merge_b_analysis.py coollen "$STUDIES/cooling_length${B_TAG}.npz" "$PARTS"/cooling_length${B_TAG}_s*.npz
            python merge_b_analysis.py wind "$STUDIES/wind_measure_${RUN}.npz" "$PARTS"/wind_measure_${RUN}_s*.npz ;;
        *) echo "unknown task $task" >&2 ;;
    esac
done
wait "${pids[@]}"
if [[ " $B_TASKS " == *" t25 "* ]]; then
    s=20; [ -n "$B_SMOKE" ] && s=$B_SMOKE
    if [ -z "$B_STEPS" ] || { [ "$s" -ge "${B_STEPS%-*}" ] && [ "$s" -le "${B_STEPS#*-}" ]; }; then
    timed "$LOGS/t25.log" python cgols_emission.py --tag "${B_TAG}_diskmask_t25" --temperature-model ki02gf12 \
        --checkpoint-dir "$ALL" --steps "$s" --map-time-myr 25 --halpha-disk-mask-kpc 0.5 --threads 32 \
        --no-figures --cache "$STUDIES/emission${B_TAG}_diskmask_t25.npz"
    fi
fi
echo "ALL DONE after $SECONDS s"
grep -H "Maximum resident\|Elapsed (wall" "$LOGS"/*.log
grep -lE "Traceback|Error" "$LOGS"/*.log && echo "ERRORS above" || echo "no errors"
ls -la "$STUDIES" | grep -E "$RUN|smoke"; ls "$PARTS" | wc -l
