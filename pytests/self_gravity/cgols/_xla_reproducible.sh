#!/bin/bash
# The same compiled program in every launch: one XLA option, sourced by _site_env.sh (every cluster runner) and by the
# local runners that run on a GPU (run_series_local.sh, run_bseries_local.sh, run_chemistry_local.sh, port_smoke.sh).
# This is the only place that sets it: a run started by hand (python cgols.py) sources this file first or runs with
# XLA's default.
#
# With autotuning on, XLA times two code generators for every fusion that holds a reduction and keeps the faster
# one, anew in every launch and on every rank. The two add in a different order, so a sum over the grid comes out 1 ulp
# different from launch to launch, and a sum that is fed back into the gas makes two launches of the same run part at
# rounding level: a restarted run then differs from the uninterrupted one. Level 0 skips that choice and always takes
# the first generator. The other things it switches off, the cuBLAS and cuDNN autotuning, have nothing to act on in the
# solver: the autotuner's own list for a model-C run holds reductions only. (The smoothing of the initial conditions
# is a convolution.) It is not XLA's optimisation level.
#
# Measured on H100 (run_horeka_launch_determinism.sh, jobs 134433, 134545): the full-grid cluster kernel of model C
# gave 5 final states in 8 launches without it and one state in all with it; model A and the local-box kernel gave
# the same state with and without; the full-grid kernel differs from a default launch as two default launches
# differ from each other; at most 1 % per step at 512^3, same compiled memory. Measured on one H200
# (port/gpu_diag/gas_column_determinism.py, 2026-12-22): the gas column of model B, the cooling with it and the
# table of the FUV optical depth gave two results in 10 launches without it and one in 3 launches with it.
# The sums of the FUV field are written without a reduction since (fixed_order_sum), so model B does not depend
# on the option; what still does is listed in port/PORT_SPEC.md D14.
#
# A caller that sets the level itself keeps it (XLA's default is --xla_gpu_autotune_level=4).
case " ${XLA_FLAGS:-} " in
    *xla_gpu_autotune_level*) ;;
    *) export XLA_FLAGS="${XLA_FLAGS:+$XLA_FLAGS }--xla_gpu_autotune_level=0" ;;
esac
