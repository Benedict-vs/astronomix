#!/bin/bash
#SBATCH --job-name=chem_hybrid
#SBATCH --account=hk-project-pai00101
#SBATCH --partition=gpu-b200
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --output=cgols_%j.out
#SBATCH --error=cgols_%j.err
# GPU test of Lorenzo's reaction emulator (CGOLS_CHEM_SOLVER=hybrid | emulator) against the per-cell kernel, 256^3
# chemistry run (model B + KROME savin network). One leg per GPU of the allocation, each through
# run_horeka_chemistry.sh with its own CUDA_VISIBLE_DEVICES, log legs/<tag>.log. Legs (LEGS, space separated):
#   H56 E56 K56  hybrid / emulator / kernel from checkpoint 56 (70 Myr) of _chem256fuv_v3 to frame 58 (72.5 Myr)
#   H56o E56o H56t  as H56/E56 with Lorenzo's optimisation patch (o), and the hybrid with the kernel only below
#                2e4 K (CGOLS_CHEM_HYBRID_MAX_TEMPERATURE=2e4, t)
#   HFULL        the whole 75 Myr run with the hybrid (_chem256hyb)
#   K12 H12      kernel / hybrid from checkpoint 12 (15 Myr) of _chem256fuv_v3 to 40 Myr: the run-to-run scatter (K12 vs
#                the original run) and the emulator's effect (H12) where the off-disk H-alpha of _chem256hyb differs
# Example:
#   sbatch --time=02:00:00 --gres=gpu:3 --cpus-per-task=24 --mem=300G --export=ALL,LEGS="H56 E56 K56" run_horeka_chem_hybrid_test.sh
#   sbatch --time=14:00:00 --gres=gpu:1 --cpus-per-task=8 --mem=120G --export=ALL,LEGS=HFULL run_horeka_chem_hybrid_test.sh
cd "$SLURM_SUBMIT_DIR" || exit 1
export PYTHONPATH="$SLURM_SUBMIT_DIR/gpuq/autocvd_shim${PYTHONPATH:+:$PYTHONPATH}"   # the GPU is chosen here, not by autocvd
WS=$(readlink -f data)
EMU="$WS/chem/emulator/v2.npz"
CK="$WS/chem/ckpt_chem256fuv_v3"
ONE="CGOLS_DIM=256 CGOLS_NUM_SNAPSHOTS=60 CGOLS_CHECKPOINT_EVERY=1 CGOLS_RESTART_FROM=$CK CGOLS_RESTART_STEP=56 CGOLS_END_FRACTION=0.9666667 CGOLS_CHECKPOINT_ARCHIVE_EVERY=0 CGOLS_CHECKPOINT_KEEP=4"
TWELVE="CGOLS_DIM=256 CGOLS_NUM_SNAPSHOTS=60 CGOLS_CHECKPOINT_EVERY=1 CGOLS_RESTART_FROM=$CK CGOLS_RESTART_STEP=12 CGOLS_END_FRACTION=0.5333333 CGOLS_CHECKPOINT_ARCHIVE_EVERY=4 CGOLS_CHECKPOINT_KEEP=4"
mkdir -p legs
i=0; PIDS=""
for LEG in ${LEGS:?set LEGS}; do
  case $LEG in
    H56)   E="$ONE CGOLS_RUN_TAG=_hyb_H56 CGOLS_CHEM_SOLVER=hybrid CGOLS_CHEM_EMULATOR=$EMU";;
    E56)   E="$ONE CGOLS_RUN_TAG=_hyb_E56 CGOLS_CHEM_SOLVER=emulator CGOLS_CHEM_EMULATOR=$EMU";;
    H56o)  E="$ONE CGOLS_RUN_TAG=_hyb_H56o CGOLS_CHEM_SOLVER=hybrid CGOLS_CHEM_EMULATOR=$EMU";;
    E56o)  E="$ONE CGOLS_RUN_TAG=_hyb_E56o CGOLS_CHEM_SOLVER=emulator CGOLS_CHEM_EMULATOR=$EMU";;
    H56t)  E="$ONE CGOLS_RUN_TAG=_hyb_H56t CGOLS_CHEM_SOLVER=hybrid CGOLS_CHEM_EMULATOR=$EMU CGOLS_CHEM_HYBRID_MAX_TEMPERATURE=2e4";;
    K56)   E="$ONE CGOLS_RUN_TAG=_hyb_K56";;
    K12)   E="$TWELVE CGOLS_RUN_TAG=_hyb_K12";;
    H12)   E="$TWELVE CGOLS_RUN_TAG=_hyb_H12 CGOLS_CHEM_SOLVER=hybrid CGOLS_CHEM_EMULATOR=$EMU";;
    HFULL) E="CGOLS_DIM=256 CGOLS_RUN_TAG=_chem256hyb CGOLS_CHEM_SOLVER=hybrid CGOLS_CHEM_EMULATOR=$EMU";;
    *) echo "unknown leg $LEG"; exit 1;;
  esac
  TAG=$(echo "$E" | grep -o 'CGOLS_RUN_TAG=[^ ]*' | cut -d= -f2)
  echo "$(date '+%F %T') leg $LEG on GPU $i of the allocation: $E"
  DEV=$(echo "${CUDA_VISIBLE_DEVICES:-0,1,2,3}" | cut -d, -f$((i+1)))
  env CUDA_VISIBLE_DEVICES=$DEV $E bash run_horeka_chemistry.sh > legs/$TAG.log 2>&1 &
  PIDS="$PIDS $!"; i=$((i+1))
done
rc=0; for p in $PIDS; do wait $p || rc=1; done
echo "$(date '+%F %T') all legs ended, rc=$rc"; exit $rc
