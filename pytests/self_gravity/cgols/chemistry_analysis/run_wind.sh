#!/bin/bash
# Wind measurement of the chemistry runs on JARVIS (6 workers, ~47 GB each, nice).
cd ~/asgard_work/chemistry_analysis || exit 1
source /opt/conda/etc/profile.d/conda.sh && conda activate ~/envs/astro
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
ipcrm --all=shm -v
echo "$(date '+%F %T') start; $(uptime)"; free -g | sed -n 2p
nice -n 10 python chem_wind.py ~/asgard/chemistry/512/chem512/checkpoints wind_measure_chem512.npz 6 ~/asgard/chemistry/512/chem512/frames
nice -n 10 python chem_wind.py ~/asgard/chemistry/256/chem256fuv_v3/checkpoints wind_measure_chem256fuv_v3.npz 6
ipcrm --all=shm -v
echo "$(date '+%F %T') WIND DONE"
