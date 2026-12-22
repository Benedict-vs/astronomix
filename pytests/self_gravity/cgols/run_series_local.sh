#!/usr/bin/env bash
# CGOLS_TAG_PREFIX (optional, default empty): prefixes every run tag this runner sets (_port -> _port_A256, _port_C256cool); tags and paths follow it.
#
# CGOLS series reruns on the local node, one GPU each, one after the other, on
# the current code (two-sided HSE initial conditions, sharded-stencil and
# boundary fixes). Tags follow the naming _<series><dim> (_A512, _B256, ...).
#
#   nohup ./run_series_local.sh > cgols_logs/series_local.log 2>&1 &            # A: 128 256 512
#   CGOLS_SERIES=B nohup ./run_series_local.sh > cgols_logs/series_local_B.log 2>&1 &
#   nohup ./run_series_local.sh 512 > cgols_logs/series_local.log 2>&1 &        # one size
#   CGOLS_SERIES=C nohup ./run_series_local.sh 256 512 > cgols_logs/series_local_C.log 2>&1 &
#
# A = adiabatic (the paper's A-series). B = radiative: cooling on with the
# settings of the B-512 runs (run_bseries_local.sh), the 10% cooling-dt rule
# off. C = the clustered feedback of model C (CGOLS_FEEDBACK=clusters, the
# physical default of cgols.py; CGOLS_CLUSTER_PRESET=cholla for CGOLS I's
# clusters), adiabatic like A: tagged _C<dim>, like _A<dim> / _B<dim>. Ccool =
# the same clusters with B's cooling, tagged _C<dim>cool (B's cooling is
# parked until the new cooling method). All use cgols.py's positivity-preserving WENO + dual energy. Model C
# needs CGOLS_DIM >= 256 to resolve its 119 pc complexes (3.0 cells; the
# cholla preset's 150 pc: 3.8); 128 is a smoke test.
#
# CGOLS_IC_MODE=insitu builds the initial conditions in-process: files from
# before the two-sided HSE fix (ef6b3f0) must not be reused. CGOLS_CHECKPOINT_KEEP=0
# keeps the full state of every frame (61 per run: 5 GB at 128, 41 GB at 256,
# 330 GB at 512). autocvd waits until a GPU is completely free, so a busy node
# just delays the start.

set -euo pipefail
cd "$(dirname "$0")"
mkdir -p cgols_logs
# The astronomix of this checkout (pytests/self_gravity/cgols -> repo root), not
# the one the env's editable install points at (a code copy or worktree would
# otherwise run another checkout's library).
export PYTHONPATH="$(cd ../../.. && pwd)${PYTHONPATH:+:$PYTHONPATH}"
# The same result in every launch, as on HoreKa (--xla_gpu_autotune_level=0; at most 1 % per step).
source ./_xla_reproducible.sh

SERIES="${CGOLS_SERIES:-A}"
P="${CGOLS_TAG_PREFIX:-}"   # run-tag prefix, e.g. _port
case "$SERIES" in
    A) ;;
    B) export CGOLS_COOLING=1 CGOLS_COOLING_DT_LIMIT=0 CGOLS_COOLING_SUBCYCLES=32 ;;
    C) export CGOLS_FEEDBACK=clusters CGOLS_COOLING=0 ;;
    # Ccool: the ki02gf12 model B needs a stated FUV source for clusters (cgols.py
    # stops otherwise, on main since 11-07): the central starburst, as the Ccool
    # production runs of run_horeka_ccool.sh.
    Ccool) export CGOLS_FEEDBACK=clusters CGOLS_FUV_CLUSTERS=central \
           CGOLS_COOLING=1 CGOLS_COOLING_DT_LIMIT=0 CGOLS_COOLING_SUBCYCLES=32 ;;
    *) echo "CGOLS_SERIES must be A, B, C or Ccool, got '$SERIES'" >&2; exit 1 ;;
esac

for dim in "${@:-128 256 512}"; do
    for d in $dim; do
        # _<series><dim>, except Ccool -> _C<dim>cool.
        # B is ki02gf12 by default (cgols.py) -> _B<dim>; the original CIE
        # model B (CGOLS_COOLING_CURVE=cie) -> _B<dim>_CIE.
        if [ "$SERIES" = Ccool ]; then tag="${P}_C${d}cool"
        elif [ "$SERIES" = B ] && [ "${CGOLS_COOLING_CURVE:-ki02gf12}" = cie ]; then tag="${P}_B${d}_CIE"
        else tag="${P}_${SERIES}${d}"; fi
        log="cgols_logs/run${tag}_console.log"
        echo "$(date -Is) ${SERIES}-${d}: start -> $log"
        CGOLS_DIM="$d" CGOLS_RUN_TAG="$tag" CGOLS_IC_MODE=insitu \
        CGOLS_CHECKPOINT_KEEP=0 CGOLS_SHARD_SPLIT="(1, 1, 1, 1)" \
            python cgols.py > "$log" 2>&1 && rc=0 || rc=$?
        echo "$(date -Is) ${SERIES}-${d}: exit $rc"
    done
done
