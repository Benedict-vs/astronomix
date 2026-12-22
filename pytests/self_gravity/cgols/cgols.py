"""
CGOLS replication.

Sets up the initial conditions for a Cholla-Galactic-OutfLow-Simulations-style
disk + hot-halo galaxy (Schneider & Robertson 2018, arXiv:1803.01008) and runs
the full 75 Myr adiabatic nuclear-outflow simulation with astronomix. A bare
``python cgols.py`` reproduces the validated production configuration; the
CGOLS_* environment knobs below only exist for experiments and scaling.

By default this reproduces the *adiabatic* A-series setup of that paper, which by
design uses NO radiative cooling. ``CGOLS_COOLING=1`` switches on the companion
paper's radiative B-series (arXiv:1803.01005): the same ICs and wind injection
plus the operator-split, sub-cycled CIE cooling described in the cooling section
at the end of this file (outputs are tagged ``_B`` so the two series never
collide). ``CGOLS_FEEDBACK=clusters`` replaces the central injection sphere by
clustered feedback, model C (by default 16 co-rotating, staggered star-cluster
complexes calibrated on M82; ``CGOLS_CLUSTER_PRESET=cholla`` gives CGOLS I's
eight static, re-drawn clusters; see the CGOLS_CLUSTER_* knobs; tagged ``_C``
adiabatic / ``_Ccool`` radiative). ``CGOLS_FEEDBACK=smooth`` is model C's limit
of infinitely many clusters: the same total rates spread smoothly over the
clusters' radial and vertical distributions (tagged ``_Csmooth``).

``CGOLS_MHD=1`` is an experimental ideal-MHD variant beyond the paper: an
observationally (M82) motivated toroidal disk field at constant plasma beta,
evolved with constrained transport (knobs and references at the MHD switch and
in _magnetic_field_ics; analysis in cgols_mhd_compare.py / cgols_mhd_static.py).

Fidelity vs Schneider & Robertson 2018
--------------------------------------
Everything the paper specifies about the *problem* is matched: the static
Miyamoto-Nagai + NFW potential (verified numerically against paper Fig. 4),
the isothermal exponential gas disk + adiabatic hot-halo ICs, adiabatic EOS
with gamma = 5/3 and mu = 0.6 throughout (including the plotted n), the CC85
feedback rates and 300 pc injection radius, the schedule with its hard step
onset at 5 Myr, diode boundaries on all six faces, the 10x10x20 kpc box and
the 75 Myr duration.

Four deliberate deviations remain:
  1. Injection momentum: the paper adds mass momentum-free (new mass at rest);
     astronomix (astronomix/_modules/_cgols_wind/) rescales momentum by
     sqrt(rho_new/rho_old) so exactly Edot enters as thermal energy. Only
     matters inside the 300 pc sphere; the emergent CC85 wind is the same.
  2. Outer disk truncation beyond 4.5 kpc: a Gaussian ramp (see the ``cutoff``
     expression in build_initial_conditions) vs the paper's "exponential"
     truncation - affects only the sparse disk edge.
  3. IC smoothing (CGOLS_SMOOTHING_SIGMA, default 1.5 cells + vertical-HSE
     pressure rebuild; the paper's ICs are sharp): central disk n_c ~ 115 vs
     ~200 cm^-3, T_c ~ 3e4 vs 1e4 K, disk-halo transition ~ 147 vs ~80 pc.
     Forced by resolution - the disk scale height is 0.96 cells at dz = 19.5 pc.
  4. Positivity backstops (rho >= 1e-4, P >= 1e-5 code, |v| <= 5000 km/s,
     T <= 5e9 K; see the params blocks) that DO engage in extreme cells (~5% of
     production steps peg the T ceiling). The paper does not document Cholla's
     equivalents.

Structurally different numerics (equivalent physics, never bit-identical):
WENO5 finite-difference + LSRK4 at CFL 0.9 in float32 (CGOLS_X64=1: float64)
on the PALLAS backend
vs Cholla's VL + PLMC + HLLC finite-volume (2nd order) at CFL 0.3 in double.
CGOLS_CFL=0.3 gives the closer CFL match at ~3x cost. At this resolution the
right comparison target is the paper's own A-512 run (Fig. 11), not the A-2048
flagship (Fig. 6): expect smoother late-time panels (less resolved contact
turbulence/mixing) and a slightly warmer, puffier central disk.
"""

# TODO: move all cgols related code and artifacts into tests/self_gravity_tests/cgols/
# with seperate folder for benchmarks etc. everything neatly organised.

# ==== JAX runtime knobs (must precede EVERY jax import) ====
# At 512x512x1024 the compiled solver peaks at ~28.5 GB/device, which fits on a
# 40 GB A100 but exceeds JAX's default 0.75 preallocation (~30 GB) once BFC
# fragmentation is accounted for. Raise the fraction so a ~20 GB intermediate
# buffer can be placed. This fraction is applied PER DEVICE, so in a multi-GPU
# (SHARD_SPLIT) run every visible GPU independently preallocates 0.95 of its own
# memory - it is not a shared budget. setdefault lets a command-line override win.
import ast
import contextlib
import faulthandler
import hashlib
import io
import json
import math
import os
import re
import signal
import subprocess
import time
from types import SimpleNamespace

os.environ.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.95")

# Opt-in double precision. CGOLS_X64=1 runs the IC build, the external
# potential, the params and the whole time integration in float64 (frames stay
# float32 on disk - they are diagnostics; checkpoints and the final-state .npy
# keep the state dtype). Exported as JAX_ENABLE_X64 BEFORE jax is imported so
# even astronomix's import-time array defaults are float64; the explicit
# jax.config.update after the imports below makes it authoritative either way.
# Side effects of CGOLS_X64=1 (default runs are untouched): IC_MODE defaults to
# "insitu" (a fresh float64 IC every run), the IC file tag and the DEFAULT run
# tag get an "_x64" suffix. Both solvers stay on Pallas in float64: the FD WENO
# kernels carry dedicated double-precision paths, and the fv VL2 stage kernel
# (_van_leer_pallas) has no x64 fallback - it is regression-tested in float64
# against AthenaPK on GPU. (Only the non-VL2 FV kernel in _pallas_evolve.py
# falls back to native JAX under x64.) Default 0 = float32 production.
X64 = os.environ.get("CGOLS_X64", "0") == "1"
if X64:
    os.environ["JAX_ENABLE_X64"] = "1"
# ruff: noqa: E402

# ==== GPU selection / multi-GPU domain decomposition ====
# Two launch models, auto-detected:
#
#   ONE PROCESS, N DEVICES (the default; `python cgols.py`). autocvd picks
#     NUM_GPUS free GPUs on the node and jax drives all of them from one
#     process. This is what the validated 512 / 1024 production runs used.
#
#   ONE PROCESS PER GPU (multi-node; `srun --gpu-bind=none python cgols.py`).
#     Required from 2048 on, which no single node holds. Detected from
#     SLURM_NTASKS > 1, or forced with CGOLS_DISTRIBUTED=1. autocvd is skipped
#     (Slurm already assigned the GPUs) and jax.distributed.initialize() runs
#     BEFORE astronomix is imported - see the _init_distributed note below.
#
# SHARD_SPLIT is the number of shards along each of the four state axes
# (variables, x, y, z); its product is the number of GPUs used.
#   (1, 1, 1, 1) is the original single-GPU path (no sharding)
#   (1, 2, 1, 1) splits the x-axis across 2 GPUs, roughly halving the ~28 GB/device peak
#   (1, 1, 1, 2) splits z instead
# Only split spatial axes (leave VARAXIS = 1), and KEEP Z UNSHARDED: the IC's
# vertical HSE integral is a cumsum along z, and a z-split lowers it to a
# cross-device scan. Two constraints, both asserted in _validate_shard_split():
# the split axis's cell count must divide evenly by its shard count, AND the
# per-device slice must stay divisible by pallas_block_shape (4, 4, 8). Since
# 2048/gx must be divisible by 4 and 4096/gz by 8, every shard count has to
# divide 512 - i.e. it must be a power of two. That rules out 48 GPUs (the
# accelerated-h200 12-node cap) and any 12/24/192-GPU configuration.
#
# Sizing for CGOLS_DIM=2048 (2048 x 2048 x 4096), A-series, no cooling; the
# 1024/4xH200 run measured 140.2 GB/device and ~3.13 s/step:
#
#   GPUs  nodes    split          per-device slice   per-device cells   est. GB/device
#     32  8 x 4    (1, 8, 4, 1)   256 x 512 x 4096   1.013x (padded)      ~127-129
#     64  16 x 4   (1, 8, 8, 1)   256 x 256 x 4096   0.51x                 ~64-65
#    128  32 x 4   (1, 16, 8, 1)  128 x 256 x 4096   0.26x                 ~32-34
#
# Production target: accelerated-h200, 8 nodes / 32 GPUs, (1, 8, 4, 1) - the
# per-device memory and per-device work then nearly match the already-validated
# 1024/4-GPU run. Prefer near-square gx ~ gy: the halo overhead
# (nx+8)(ny+8)(nz+8)/(nx ny nz) is 4.9% at 256x512 but 19.8% at 64x128, so ~512
# GPUs is the practical ceiling.
#
# All of the knobs below default to their literal values, so a plain
# `python cgols.py` is unchanged; the scaling driver (cgols_scaling.py) sets the
# CGOLS_* environment variables to sweep resolution / sharding / a short
# fixed-step benchmark without editing this file.

#: Per-device Pallas block shape; the per-device slice must stay a multiple
#: of it on every axis (see _validate_shard_split and build_config).
PALLAS_BLOCK_SHAPE = (4, 4, 8)

#: CGOLS_PALLAS_INTERPRET=1 runs the Pallas kernels in interpret mode, so the
#: sharded Pallas paths can be tested on CPU host devices (JAX_PLATFORMS=cpu,
#: XLA_FLAGS=--xla_force_host_platform_device_count=N). Off for every real run.
PALLAS_INTERPRET = os.environ.get("CGOLS_PALLAS_INTERPRET", "0") == "1"

# One process per GPU? Auto-detected, so a bare `python cgols.py` is unchanged
# and any srun-launched run does the right thing without an extra knob.
DISTRIBUTED = (
    os.environ.get("CGOLS_DISTRIBUTED", "") == "1"
    or int(os.environ.get("SLURM_NTASKS", "1")) > 1
)

_SHARD_SPLIT_ENV = os.environ.get("CGOLS_SHARD_SPLIT", "")


def _auto_shard_split(num_devices):
    """A near-square (1, gx, gy, 1) split of ``num_devices``, z unsharded.

    Used when a distributed run does not set CGOLS_SHARD_SPLIT, so the runner
    only has to choose nodes x tasks-per-node and the script is portable across
    machines. ``num_devices`` must be a power of two (see the note above);
    the halves are handed to x first, so 32 -> (1, 8, 4, 1).
    """
    gx = gy = 1
    for _ in range(num_devices.bit_length()):
        if gx * gy == num_devices:
            break
        if gx <= gy:
            gx *= 2
        else:
            gy *= 2
    return (1, gx, gy, 1)


if DISTRIBUTED:
    # jax.distributed.initialize() must run before ANY call that creates the
    # JAX backend - and `import astronomix` creates it (some option NamedTuples
    # have jnp.array defaults). So bootstrap with RAW jax here, inline, rather
    # than via astronomix.parallel.init_distributed: importing that goes
    # through astronomix/__init__.py, after which initialize() fails with
    # "must be called before any JAX calls". (The same warning is in
    # astronomix/parallel/distributed.py's own NOTE.)
    import jax

    def _init_distributed():
        """Bootstrap multi-process mode; a no-op when launched single-process.

        Robust to both Slurm GPU-binding modes: with --gpu-bind=none all of a
        node's GPUs are visible and this rank selects its device by node-local
        rank (SLURM_LOCALID); with a single cgroup-bound GPU it falls back to
        the only visible device (ordinal 0). Launch with --gpu-bind=none:
        --gpus-per-task=1 breaks intra-node NCCL P2P and deadlocks the topology
        exchange with "invalid device ordinal".
        """
        multiprocess = (
            int(os.environ.get("SLURM_NTASKS", "1")) > 1
            or int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) > 1
        )
        if not multiprocess:
            return
        visible = [
            d for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d
        ]
        local_rank = int(
            os.environ.get("SLURM_LOCALID")
            or os.environ.get("OMPI_COMM_WORLD_LOCAL_RANK")
            or "0"
        )
        local_device_ids = [local_rank] if len(visible) > 1 else [0]
        jax.distributed.initialize(local_device_ids=local_device_ids)

    _init_distributed()

    # The allocation, not the split, decides how many devices there are; an
    # explicit CGOLS_SHARD_SPLIT is validated against it below.
    SHARD_SPLIT = (
        ast.literal_eval(_SHARD_SPLIT_ENV)
        if _SHARD_SPLIT_ENV
        else _auto_shard_split(jax.device_count())
    )
else:
    SHARD_SPLIT = ast.literal_eval(_SHARD_SPLIT_ENV or "(1, 1, 1, 1)")

    # By default autocvd waits (indefinitely) for completely free GPUs. On a busy
    # shared node that can block forever; CGOLS_GPU_LEAST_USED=1 instead takes the
    # least-used GPU(s) right away. Meant for small runs (e.g. the 256^2x512 A/B
    # experiments, ~4 GB) that comfortably fit next to other jobs - don't use it to
    # squeeze the 512 production run (~28.5 GB) onto a partially occupied card.
    from autocvd import autocvd

    autocvd(
        num_gpus=SHARD_SPLIT[0] * SHARD_SPLIT[1] * SHARD_SPLIT[2] * SHARD_SPLIT[3],
        least_used=os.environ.get("CGOLS_GPU_LEAST_USED", "0") == "1",
    )
    import jax

NUM_GPUS = SHARD_SPLIT[0] * SHARD_SPLIT[1] * SHARD_SPLIT[2] * SHARD_SPLIT[3]

# astronomix names its mesh axes with integers (VARAXIS=0, XAXIS=1, ...). jax
# 0.10.1 defaults to the Shardy partitioner, whose sdy.MeshAxisAttr.get(name,
# size) requires name to be a *str* and raises a TypeError on the integer axis
# names. The older GSPMD partitioner accepts them, so disable Shardy for the
# sharded run. (Harmless on the single-GPU path, which never builds a mesh.)
# Set AFTER the distributed init - touching jax.config beforehand can create the
# backend early. The runner also exports JAX_USE_SHARDY_PARTITIONER=false so this
# holds regardless of import ordering.
if NUM_GPUS > 1:
    jax.config.update("jax_use_shardy_partitioner", False)

if NUM_GPUS != jax.device_count():
    raise SystemExit(
        f"CGOLS_SHARD_SPLIT={SHARD_SPLIT} asks for NUM_GPUS={NUM_GPUS} devices but "
        f"jax.device_count()={jax.device_count()} (global, across all "
        f"{jax.process_count()} process(es)). Under srun the split's product must "
        f"equal nodes x ntasks-per-node."
    )

#: True on the one process allowed to do host-side I/O (prints, figures, file
#: cleanup). Always True in a single-process run, so nothing changes there.
#: Never guard a COLLECTIVE with this (an Orbax save/restore, a barrier) - that
#: deadlocks every other rank; guard only this script's own side effects.
RANK0 = jax.process_index() == 0

# A hung rank is otherwise silent: Slurm's time-limit SIGTERM is followed by a
# SIGKILL that discards the buffered stdout (job 67285 left no trace of where
# it stopped). Dump every thread's Python stack to stderr on SIGTERM, then
# terminate as before; on SIGUSR1 dump without stopping, so a live run can be
# inspected with  scancel --signal=USR1 <jobid>  (steps only, not --full).
# Registered after the distributed init, so any handler JAX installed there is
# chained, not replaced.
faulthandler.enable()
faulthandler.register(signal.SIGTERM, all_threads=True, chain=True)
faulthandler.register(signal.SIGUSR1, all_threads=True)


def rprint(*args, **kwargs):
    """``print`` on rank 0 only.

    Every rank runs this whole script, so an unguarded print is emitted
    ``process_count`` times into one interleaved job log. Everything printed
    here is either a global reduction or a config echo, i.e. identical on all
    ranks, so rank 0's copy is the complete record. Single-process runs are
    unaffected.
    """
    if RANK0:
        print(*args, **kwargs)


import glob
import shutil

import jax.numpy as jnp
from jax.sharding import AxisType, PartitionSpec as P
import numpy as np

import astropy.constants as const
from astropy import units as u

import matplotlib

# Headless by construction: batch ranks have no display, and importing pyplot
# with an interactive backend under srun can hang on the X/Qt probe.
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from astronomix import (
    CARTESIAN,
    CodeUnits,
    SimulationConfig,
    SimulationParams,
    construct_primitive_state,
    get_registered_variables,
    restart_from_latest_checkpoint,
    setup_magnetic_fields_from_vector_potential,
    time_integration,
)
from astronomix.option_classes.simulation_config import (
    OPEN_BOUNDARY,
    FINITE_DIFFERENCE,
    FINITE_VOLUME,
    HLL,
    HLLC,
    LSRK4,
    OPEN_BOUNDARY_DIODE,
    PALLAS,
    PIECEWISE_LINEAR,
    PIECEWISE_PARABOLIC,
    POSITIVITY_HARD_FLOOR,
    VAN_LEER,
    VL2,
    SIMPLE_SOURCE,
    TO_DISK,
    VARAXIS,
    XAXIS,
    YAXIS,
    ZAXIS,
    BackendConfig,
    BoundarySettings,
    BoundarySettings1D,
    FDSolverConfig,
    FVSolverConfig,
    GravityConfig,
    PositivityConfig,
    StaticFloatVector,
    StaticIntVector,
    finalize_config,
)
from astronomix._modules._cgols_wind.cgols_wind_options import (
    CLUSTER_KERNEL_FULL_GRID,
    CLUSTER_KERNEL_LOCAL_BOX,
    CLUSTER_MOMENTUM_CLUSTER,
    CLUSTER_MOMENTUM_REST,
    CLUSTER_MOMENTUM_SCALE,
    CLUSTER_OVERLAP_SUM,
    CLUSTER_OVERLAP_UNION,
    CLUSTER_SPHERES,
    SMOOTH_DISK,
    CGOLSClusterParams,
    CGOLSSmoothDiskParams,
    CGOLSWindConfig,
    CGOLSWindParams,
    cluster_box_cells,
)
from astronomix._modules._cgols_wind.cluster_placement import (
    MASS_EQUAL,
    MASS_POWER_LAW,
    ClusterPlacementSettings,
    cholla_cluster_schedule,
    cluster_positions,
    cluster_table,
    draw_cluster_schedule,
)
from astronomix._modules._cooling._cooling_tables import (
    TIGRESS_MU_H,
    TIGRESS_X_PART,
    cie_parabolic_cooling,
    ki02_gf12_cooling,
    ki02_gf12_temperature,
)
from astronomix._modules._cooling.cooling_options import (
    CIE_PARABOLIC,
    COOLING_FLOOR_CLIP,
    COOLING_OPERATOR_SPLIT,
    ELECTRON_HYDROGEN_DENSITY,
    FUV_ATTENUATION_LINE_OF_SIGHT,
    FUV_ATTENUATION_LOCAL_JEANS,
    FUV_ATTENUATION_NONE,
    FUV_ATTENUATION_SLAB,
    PIECEWISE_POWER_LAW,
    SUBCYCLED_EXPLICIT_COOLING,
    TABULATED_EXACT_COOLING,
    TOTAL_NUMBER_DENSITY,
    CoolingConfig,
    CoolingCurveConfig,
    CoolingParams,
    FUVSourceParams,
)
from astronomix._modules._cooling._cooling import (
    fixed_order_sum,
    fuv_radiation_field,
    get_effective_molecular_weights,
    tabulated_cooling_from_curve,
)
from astronomix.parallel import barrier
from astronomix.setup_helpers.restart import latest_checkpoint_step
from astronomix._spatial_operators._differencing import _interface_field_divergence

# The emission maps of the frames (CGOLS_EMISSION_FRAMES) need
# astronomix/analysis_helpers/emission.py, a module of the fork that upstream's
# astronomix does not have. Its absence is reported where
# CGOLS_EMISSION_FRAMES is parsed, so a run that asks for the maps stops at
# startup instead of writing frames without them; CGOLS_EMISSION_FRAMES=0 runs
# without the module.
try:
    from astronomix.analysis_helpers.emission import (
        EmissionMapSettings,
        emission_conversions,
        emission_maps,
        load_xray_emissivity_table,
    )

    _EMISSION_IMPORT_ERROR = None
except ModuleNotFoundError as _error:
    if _error.name not in ("astronomix.analysis_helpers.emission", "astronomix.analysis_helpers"):
        raise
    _EMISSION_IMPORT_ERROR = _error

jax.config.update("jax_enable_x64", X64)

rprint(
    "[precision] "
    + ("float64 (CGOLS_X64=1)" if X64 else "float32 (default; CGOLS_X64=1 for float64)"),
    flush=True,
)

if jax.process_count() > 1:
    rprint(
        f"[distributed] processes={jax.process_count()} "
        f"global_devices={jax.device_count()} "
        f"local_devices/proc={jax.local_device_count()} "
        f"split={SHARD_SPLIT}"
        + ("" if _SHARD_SPLIT_ENV else " (auto)"),
        flush=True,
    )


def _validate_shard_split(split, num_cells):
    """Check SHARD_SPLIT against the grid and the Pallas block shape.

    ``num_cells`` is the (nx, ny, nz) global cell count. Two hard constraints
    per spatial axis: the axis must divide evenly by its shard count, and the
    resulting per-device slice must stay a multiple of ``PALLAS_BLOCK_SHAPE`` -
    the Pallas kernels are compiled for whole blocks, and a ragged remainder
    silently produces wrong halo values rather than an error. Together these
    force every shard count to be a power of two at the production grid sizes,
    which is why 48 GPUs (the accelerated-h200 12-node cap) cannot be used.

    Raises SystemExit with the offending axis named; called before any device
    memory is committed so a bad launch fails in seconds, not after an hour of
    queueing plus a compile.
    """
    if split[0] != 1:
        raise SystemExit(
            f"CGOLS_SHARD_SPLIT={split}: the variable axis must not be split "
            "(the solver's per-variable kernels assume all variables are local)."
        )
    if split[3] != 1:
        raise SystemExit(
            f"CGOLS_SHARD_SPLIT={split}: keep z unsharded - the IC's vertical "
            "HSE pressure integral is a cumsum along z, which a z-split lowers "
            "to a cross-device scan."
        )
    for axis, name in enumerate("xyz"):
        shards = split[axis + 1]
        cells = num_cells[axis]
        block = PALLAS_BLOCK_SHAPE[axis]
        if shards < 1 or cells % shards:
            raise SystemExit(
                f"CGOLS_SHARD_SPLIT={split}: {name} has {cells} cells, which is "
                f"not divisible by its {shards} shards."
            )
        if (cells // shards) % block:
            raise SystemExit(
                f"CGOLS_SHARD_SPLIT={split}: the per-device {name} slice is "
                f"{cells // shards} cells, not a multiple of the Pallas block "
                f"size {block} (pallas_block_shape={PALLAS_BLOCK_SHAPE}). "
                f"{name} shard counts must divide {cells // block}."
            )


# ---------------------------------------------------------------------------
# Output location
# ---------------------------------------------------------------------------
# Anchor every input/output file to the directory THIS script lives in,
# regardless of the working directory the run was launched from (relative paths
# would otherwise scatter outputs into the cwd). Outputs are sorted by kind:
#   data/initial/, data/final/  - multi-GB .npy states (data/ is a scratch symlink)
#   data/cgols_checkpoints*/    - rolling full-state checkpoints (also scratch)
#   figures/cgols/              - all rendered figures / animations
#   cgols_logs/                 - per-step diag logs (and driver console logs)
#   cgols_snapshots<RUN_TAG>/   - streamed per-frame .npz (small, stays here)
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def _here(name):
    """Resolve ``name`` against the script directory; pass-through if absolute."""
    return os.path.join(SCRIPT_DIR, name)


_CREATED_DIRS = set()


def _in_dir(subdir, name):
    """Resolve ``name`` against ``SCRIPT_DIR/subdir`` (created on demand);
    pass-through if ``name`` is absolute.

    The ``makedirs`` runs on rank 0 only, and at most once per directory: every
    rank calls these path helpers, so an unguarded version fires 32 simultaneous
    ``mkdir``s per directory at every call site on a Lustre filesystem. Rank 0
    is also the only rank that writes into these directories (see RANK0 /
    rprint), so there is nothing for the others to wait for.
    """
    out_dir = _here(subdir)
    if RANK0 and out_dir not in _CREATED_DIRS:
        os.makedirs(out_dir, exist_ok=True)
        _CREATED_DIRS.add(out_dir)
    return os.path.join(out_dir, name)


def _data(name):
    """Resolve ``name`` against the bulk-data directory (multi-GB files).

    ``data/`` next to this script is a symlink to scratch storage
    (/export/scratch/...), keeping the 5 GB state files off the 100 GB home
    quota - a full 512 replay campaign overran it on 2026-07-03. Figures,
    frames and logs are small and stay in the script directory.
    """
    return _in_dir("data", name)


def _data_initial(name):
    """Bulk-data path for initial conditions (data/initial/ on scratch)."""
    return _in_dir(os.path.join("data", "initial"), name)


def _data_final(name):
    """Bulk-data path for final states (data/final/ on scratch)."""
    return _in_dir(os.path.join("data", "final"), name)


def _data_study(name):
    """Bulk-data path for one-off study outputs (data/studies/ on scratch)."""
    return _in_dir(os.path.join("data", "studies"), name)


def _fig(name):
    """Resolve ``name`` against the cgols figures directory (figures/cgols/)."""
    return _in_dir(os.path.join("figures", "cgols"), name)


# Figure layout: one folder per run, named by its tag without the underscore
# (figures/cgols/A512/, ...; "untagged" for the empty tag), cross-run paper
# recreations in figures/cgols/paper/, one-off studies in figures/cgols/studies/.
def _run_fig(name):
    """Resolve ``name`` against this run's figure folder, figures/cgols/<tag>/."""
    return _in_dir(os.path.join("figures", "cgols", FIG_RUN_DIR), name)


def _paper_fig(name):
    """Resolve ``name`` against figures/cgols/paper/ (paper-figure recreations)."""
    return _in_dir(os.path.join("figures", "cgols", "paper"), name)


def _study_fig(name):
    """Resolve ``name`` against figures/cgols/studies/ (one-off studies)."""
    return _in_dir(os.path.join("figures", "cgols", "studies"), name)


def _log(name):
    """Resolve ``name`` against the cgols log directory (cgols_logs/)."""
    return _in_dir("cgols_logs", name)


# ---------------------------------------------------------------------------
# Tunable knobs
# ---------------------------------------------------------------------------
# Optional HSE-preserving smoothing of the initial conditions, in units of cells.
# 0.0 disables it (the run then matches the reference setup exactly). It smooths
# the sharp disk-halo contact so the grid can hold it: the density is
# Gaussian-smoothed and the pressure is then REBUILT from vertical hydrostatic
# equilibrium (so dP/dz = -rho dPhi/dz is satisfied and the disk does not "ring").
# This is a mitigation for the under-resolved vertical disk (intrinsic scale
# height H = 18.8 pc = 0.96 cells at 512^2x1024), not a substitute for resolving it.
#
# Sigma trades IC fidelity against contact sharpness (1D central-column study,
# dz = 19.5 pc; paper Fig. 4 targets: n_c ~ 200 cm^-3, T_disk = 1e4 K,
# disk-halo transition ~80 pc):
#   sigma = 0.0: n_c = 196, T_c = 1.0e4, transition  88 pc  (exact but ~1-cell peak)
#   sigma = 1.5: n_c = 115, T_c = 3.0e4, transition 147 pc  (peak FWHM ~4 cells)
#   sigma = 3.0: n_c =  67, T_c = 8.3e4, transition 225 pc  (previous default)
# 1.5 is the default: half the central-disk distortion of 3.0 while keeping the
# contact wide enough for the WENO5 stencil. Changing sigma requires an IC
# rebuild (CGOLS_CREATE_IC=1); watch vz_diagnostic.png / the static check
# on the next run for disk ringing.
SMOOTHING_SIGMA_CELLS = float(os.environ.get("CGOLS_SMOOTHING_SIGMA", "1.5"))

# Total integration time. The paper runs 75 Myr total; bump this up for a real
# stability test.
TOTAL_TIME = 75 * u.Myr

# Fraction of TOTAL_TIME to actually integrate. 1 is the full production run;
# smaller values give cheap partial runs for stability/A-B experiments. The
# wind schedule uses absolute time, so a partial run is simply a truncation,
# not a rescaling.
END_TIME_FRACTION = float(os.environ.get("CGOLS_END_FRACTION", "1"))
END_TIME = END_TIME_FRACTION * TOTAL_TIME

# Injection radius
INJ_RAD = 300 # pc

# ---- Feedback geometry: central sphere (models A/B) or clusters (model C) ----
# CGOLS_FEEDBACK=central (default) is the single 300 pc sphere of models A and
# B. CGOLS_FEEDBACK=clusters is clustered supernova feedback, model C of the
# suite (Schneider, Robertson & Thompson 2018, arXiv:1803.01005, Sec. 2.2.2;
# named in CGOLS I, arXiv:1803.01008): the SAME total rate schedule and the
# same total injection volume (N R^3 = 300^3 pc^3), shared among star-cluster
# complexes in the disk. The rate/energy split and the injection physics
# (uniform volumetric rates, edge-cell weighting) are those of the central
# sphere.
#
# DEFAULT = the physical model (CGOLS_CLUSTER_PRESET unset, alias "physical"):
# star-cluster complexes that follow the star formation of THIS run's gas disk,
# meant for a Milky-Way-like edge-on disk (GECKOS) with the CGOLS I rates:
#   - 16 complexes of R = 119 pc (16 R^3 = 300^3). At SFR 20 Msun/yr and a
#     40 Myr SN window ~8e8 Msun of stars are SN-active, i.e. ~1e4 clusters
#     for dN/dM ~ M^-2 (slope 1.9 +/- 0.2 in M82, Levy+2024 arXiv:2408.04135;
#     McCrady & Graham 2007 arXiv:0704.0478); every slot is a merged
#     superbubble complex of hundreds of clusters, so the shares are equal
#     (the mass function is aggregated within each complex). R >= 3 dx is the
#     usual resolution floor of an injection region (TIGRESS, Fielding+2018
#     arXiv:1807.08758; SILCC uses 4 dx): R = 119 pc is 3.0 dx at 256^3 and
#     6.1 dx at 512^3, so the default is the same at both.
#   - Radial: Kennicutt-Schmidt on the IC gas disk, Sigma_SFR ~ Sigma_gas^1.4
#     (Kennicutt 1998) with Sigma_gas ~ exp(-R / R_gas), R_gas = 1.6 kpc
#     (CGOLS I Sec. 2; the IC's outer cut-off only acts beyond 4.5 kpc), i.e.
#     an exponential surface density of scale R_gas / 1.4 = 1.14 kpc
#     (RSCALE_PC=ks, KS_INDEX=1.4), truncated at RMAX = 2 kpc. CGOLS V spreads
#     its clusters over the whole disk with N ~ R exp(-R / 1 kpc) out to
#     4.5 kpc (arXiv:2402.12474); young clusters and SNe in Milky-Way-like
#     disks follow the molecular gas / the exponential star-forming disk. The
#     2 kpc cut keeps the feedback in the inner disk (median R = 1.1 kpc),
#     not disk-wide. Spacing: the median nearest-neighbour distance of the 16
#     centres is ~415 pc = 3.5 R (10.6 cells at 256^3, 21 at 512^3); 1.5% of
#     the pairs overlap and ~20% of the complexes touch a neighbour (cholla:
#     221 pc = 1.5 R, 20% / 70%; m82: 93 pc = 0.8 R, 33% / 95%).
#   - Vertical: Gaussian, sigma = 50 pc, truncated at 150 pc: young clusters /
#     SN II in Milky-Way-like disks (SILCC, Walch+2015 arXiv:1412.2749, after
#     Tammann+1994; Milky Way open clusters < 200 Myr have z_h ~ 48 pc,
#     Bonatto+2006; Joung & Mac Low 2006 use an exponential 90 pc).
#   - Lifetimes: staggered, 36 Myr each (the ~4 -> 40 Myr core-collapse window
#     of a single stellar population; TIGRESS, Cholla's supernova.h, CGOLS V
#     uses 40 Myr). The slots are pre-aged evenly at the 5 Myr onset, so one
#     complex is replaced every 36 / 16 = 2.25 Myr and the source never jumps
#     as a whole (CGOLS I ties a large shell at 4-5 kpc to its simultaneous
#     re-draw at 20 Myr).
#   - Kinematics: the complexes co-rotate with Omega(R) of the static
#     potential (CGOLS IV/V, arXiv:2002.10468 / 2402.12474; young clusters
#     share the disk rotation, e.g. Konstantopoulos+2009 arXiv:0906.2006), and
#     their ejecta move with them (CGOLS_CLUSTER_MOMENTUM=cluster: d(rho v) =
#     drho v_c, dE = Edot dt + drho v_c^2 / 2, i.e. mass at rest plus Edot in
#     the cluster frame; TIGRESS injects in the star-particle frame). The
#     kinetic energy of the ejecta is ~1% of Edot (v_c <~ 140 km/s against
#     sqrt(2 Edot / Mdot) ~ 1200 km/s), but the angular momentum is not: the
#     ~4e8 Msun injected in the high state would otherwise spin down the gas
#     they mix with.
#
# Presets for comparison (CGOLS_CLUSTER_PRESET): every preset defines every
# knob; any CGOLS_CLUSTER_* knob given explicitly still overrides its value.
#   m82        - the default, but with M82's compact nuclear starburst: surface
#                density ~ exp(-R / 150 pc) truncated at 500 pc (M82's radio
#                SNRs: scale length 144 (+22/-18) pc, Herrero-Illana+2012
#                arXiv:1203.2927; SSCs within ~300-500 pc, McCrady & Graham
#                2007, Westmoquette+2009 arXiv:0902.0064) and a Gaussian
#                sigma_z = 30 pc truncated at 60 pc (M82's 5 GHz SN disk is
#                750 x 105 pc at i ~ 80 deg, Strickland & Heckman 2009
#                arXiv:0903.4175). The 16 spheres overlap heavily, so at
#                20-40 pc resolution this sits close to model A.
#   cholla     - model C AS RUN in CGOLS I, Cholla's Grid3D::Add_Supernovae
#                (evaneschneider/cholla 645a076): 8 equal static spheres of
#                150 pc, R uniform in [0, 750 pc) (uniform in RADIUS, so
#                centrally concentrated - the paper's "central 1.5 kpc" is a
#                diameter), z uniform in |z| <= 105 pc, all re-drawn every
#                15 Myr from the 5 Myr onset (Cholla's own glibc rand()
#                sequence, so the paper's realisation). Momentum "scale" (the
#                A/B convention), so A and this C differ in geometry only.
#   paper_text - the paper's wording taken literally: R < 1.5 kpc uniform in
#                area, |z| <= 100 pc, everything else as cholla (numpy draw).
#   physical   - alias of the default.
#
# Resolution: model C needs CGOLS_DIM >= 256 (R = 119 pc is 1.5 dx at 128,
# the cholla preset's 150 pc 1.9 dx); 128 is a smoke test. The edge weighting
# keeps the injected totals exact down to R = 0.37 dx; a smaller sphere can
# fall between the cell centres, get no cell at all and inject nothing (a
# warning is printed).
#
# CGOLS_FEEDBACK=smooth is the N -> infinity limit of the default model C at
# fixed total injection volume (R = 300 pc / N^(1/3) -> 0, the cluster-number
# sweep _C<dim>n<N>): the time-averaged injection of N clusters is the
# distribution of their centres smoothed by one sphere, and the fluctuations
# about it fall as 1 / sqrt(N). So the same total rates are injected into the
# static axisymmetric profile Sigma(R) h(z) the centres are drawn from -
# CGOLS_CLUSTER_RADIAL / RSCALE_PC / KS_INDEX / RMAX_PC and VERTICAL /
# ZSCALE_PC / ZMAX_PC of the preset (by default exp(-R / 1.14 kpc) to 2 kpc
# times a Gaussian sigma_z = 50 pc to 150 pc) - and the ejecta orbit with
# v_c(R) (CGOLS_CLUSTER_MOMENTUM / COROTATE as for the clusters). Unlike any
# finite N it has no hot, low-density bubbles: Edot is spread over the dense
# inner disk (sigma_z = 50 pc is 1.3 dx at 256, 2.6 dx at 512).
FEEDBACK = os.environ.get("CGOLS_FEEDBACK", "central")
if FEEDBACK not in ("central", "clusters", "smooth"):
    raise ValueError(f"CGOLS_FEEDBACK must be 'central', 'clusters' or 'smooth', got {FEEDBACK!r}")
CLUSTERS = FEEDBACK == "clusters"
SMOOTH = FEEDBACK == "smooth"
_CLUSTER_PHYSICAL = {
    "PLACEMENT": "random",
    "NUM": "16",
    "RADIAL": "exponential",
    "RMAX_PC": "2000",
    "RSCALE_PC": "ks",
    "KS_INDEX": "1.4",
    "VERTICAL": "gaussian",
    "ZMAX_PC": "150",
    "ZSCALE_PC": "50",
    "REDRAW": "staggered",
    "LIFETIME_MYR": "36",
    "START_MYR": "5",
    "OVERLAP": "sum",
    "MOMENTUM": "cluster",
    "MIN_SEP_PC": "0",
    "COROTATE": "1",
    "MASS_FUNCTION": "equal",
    "SEED": "0",
}
_CLUSTER_CHOLLA = {
    "PLACEMENT": "cholla",
    "NUM": "8",
    "RADIAL": "uniform_radius",
    "RMAX_PC": "750",
    "RSCALE_PC": "1000",
    "KS_INDEX": "1.4",
    "VERTICAL": "uniform",
    "ZMAX_PC": "105",
    "ZSCALE_PC": "50",
    "REDRAW": "simultaneous",
    "LIFETIME_MYR": "15",
    "START_MYR": "5",
    "OVERLAP": "sum",
    "MOMENTUM": "scale",
    "MIN_SEP_PC": "0",
    "COROTATE": "0",
    "MASS_FUNCTION": "equal",
    "SEED": "0",
}
_CLUSTER_PRESETS = {
    "default": _CLUSTER_PHYSICAL,
    "physical": _CLUSTER_PHYSICAL,
    "m82": dict(
        _CLUSTER_PHYSICAL,
        RMAX_PC="500",
        RSCALE_PC="150",
        ZMAX_PC="60",
        ZSCALE_PC="30",
    ),
    "cholla": _CLUSTER_CHOLLA,
    "paper_text": dict(
        _CLUSTER_CHOLLA,
        PLACEMENT="random",
        RADIAL="uniform_area",
        RMAX_PC="1500",
        ZMAX_PC="100",
    ),
}
CLUSTER_PRESET = os.environ.get("CGOLS_CLUSTER_PRESET", "default")
if CLUSTER_PRESET not in _CLUSTER_PRESETS:
    raise ValueError(
        f"CGOLS_CLUSTER_PRESET must be one of {tuple(_CLUSTER_PRESETS)}, got {CLUSTER_PRESET!r}"
    )


def _cluster_knob(name, default=None):
    """CGOLS_CLUSTER_<name>: the explicit env value, else the preset's, else default."""
    return os.environ.get(
        f"CGOLS_CLUSTER_{name}", _CLUSTER_PRESETS[CLUSTER_PRESET].get(name, default)
    )


# "random": a numpy draw from CGOLS_CLUSTER_SEED and the distributions below
# (the default). "cholla": replay Cholla's own glibc rand() sequence, i.e. the
# CGOLS I realisation (if Titan's C library was glibc); falls back to "random"
# with a warning where the C library is not glibc. Only "random" honours the
# RADIAL/VERTICAL/REDRAW/MIN_SEP/MASS knobs; both honour COROTATE.
CLUSTER_PLACEMENT = _cluster_knob("PLACEMENT")
# Number of clusters alive at any time (CGOLS_NUM_CLUSTERS is the older name).
NUM_CLUSTERS = int(os.environ.get("CGOLS_NUM_CLUSTERS", _cluster_knob("NUM")))
# Same total volume as the central sphere by default (119 pc for 16, 150 pc
# for 8).
CLUSTER_RADIUS_PC = float(
    _cluster_knob("RADIUS_PC", f"{INJ_RAD / NUM_CLUSTERS ** (1 / 3):.6g}")
)
# Radial placement: "exponential" (surface density ~ exp(-R / RSCALE), i.e.
# dN/dR ~ R exp(-R / RSCALE), truncated at RMAX), "uniform_radius" (Cholla:
# dN/dR = const inside RMAX) or "uniform_area" (constant surface density, the
# literal paper reading). RSCALE_PC=ks (the default) is the Kennicutt-Schmidt
# scale of the IC gas disk, R_gas / KS_INDEX (Sigma_SFR ~ Sigma_gas^KS_INDEX
# with Sigma_gas ~ exp(-R / R_gas)): 1.6 kpc / 1.4 = 1.14 kpc. The m82 preset
# uses 150 pc / 500 pc, CGOLS V's disk-wide clusters 1 kpc / 4.5 kpc.
CLUSTER_RADIAL = _cluster_knob("RADIAL")
CLUSTER_RMAX_PC = float(_cluster_knob("RMAX_PC"))
CLUSTER_KS_INDEX = float(_cluster_knob("KS_INDEX"))
# Resolved against R_gas in build_cgols_cluster_params (None = "ks").
CLUSTER_RSCALE_PC = (
    None if _cluster_knob("RSCALE_PC") == "ks" else float(_cluster_knob("RSCALE_PC"))
)
# Vertical placement: "gaussian" / "exponential" with scale height ZSCALE
# truncated at ZMAX, "uniform" in |z| <= ZMAX (Cholla), or "midplane" (z = 0).
CLUSTER_VERTICAL = _cluster_knob("VERTICAL")
CLUSTER_ZMAX_PC = float(_cluster_knob("ZMAX_PC"))
CLUSTER_ZSCALE_PC = float(_cluster_knob("ZSCALE_PC"))
# Re-draws: "staggered" (slots pre-aged evenly, one replaced every
# LIFETIME / N) or "simultaneous" (Cholla: all clusters every LIFETIME).
CLUSTER_REDRAW = _cluster_knob("REDRAW")
CLUSTER_LIFETIME_MYR = float(_cluster_knob("LIFETIME_MYR"))
# Time of the first draw: the 5 Myr feedback onset, as in Cholla.
CLUSTER_START_MYR = float(_cluster_knob("START_MYR"))
# Overlapping spheres: "sum" (every cluster injects exactly its share, overlaps
# add up - Cholla's behaviour) or "union" (the union is one uniform region).
CLUSTER_OVERLAP = _cluster_knob("OVERLAP")
# Momentum of the injected mass: "cluster" (the default: the ejecta move with
# their cluster, d(rho v) = drho v_c and dE = Edot dt + drho v_c^2 / 2; the
# mixing with gas moving at another velocity is thermalised, as in an
# inelastic collision), "scale" (the A/B convention: the cell momentum is
# rescaled so its kinetic energy is kept and exactly Edot becomes heat; the
# ejecta effectively get ~half the gas velocity) or "rest" (Cholla: the new
# mass carries no momentum, the cell slows down and the kinetic energy it
# loses is thermalised on top of Edot). For static clusters "cluster" is
# "rest".
CLUSTER_MOMENTUM = _cluster_knob("MOMENTUM")
# Minimum centre-to-centre distance of coexisting clusters, pc (rejection
# sampling). 0 = independent draws; 2 x radius = disjoint.
CLUSTER_MIN_SEP_PC = float(_cluster_knob("MIN_SEP_PC"))
# 1 = the clusters orbit with the circular velocity of the static potential at
# their radius, as the CGOLS IV/V clusters do (v_c = 68 / 99 km/s and the
# period 27 / 31 Myr at R = 0.3 / 0.5 kpc). 0 = at rest in the box frame
# (CGOLS I model C).
CLUSTER_COROTATE = _cluster_knob("COROTATE") == "1"
# Rate shares: "equal" or "power_law" (dN/dM ~ M^-2 on 1e4 - 5e6 Msun, share
# ~ M, as CGOLS V's individual clusters, arXiv:2402.12474; with a few dozen
# slots that is far noisier than M82's ~1e4 clusters).
CLUSTER_MASS_FUNCTION = _cluster_knob("MASS_FUNCTION")
CLUSTER_SEED = int(_cluster_knob("SEED"))
# How the cluster spheres are evaluated. "full" (default, the path of every
# run so far): each cluster's weights on the whole grid, one cluster after the
# other, ~1.5% of a hydro step per cluster (C512: 0.85 s/step at N = 1,
# 2.45 s/step at N = 128). "local": one small cube of cells per cluster,
# merged and written into the grid once - the cost no longer grows with the
# grid and hardly with N, which is what N ~ 1000 needs. Both give the same
# source to rounding (~1e-7); "local" needs CGOLS_CLUSTER_OVERLAP=sum.
CLUSTER_KERNEL = os.environ.get("CGOLS_CLUSTER_KERNEL", "full")
if CLUSTER_KERNEL not in ("full", "local"):
    raise ValueError(f"CGOLS_CLUSTER_KERNEL must be 'full' or 'local', got {CLUSTER_KERNEL!r}")
if CLUSTERS and CLUSTER_KERNEL == "local" and CLUSTER_OVERLAP != "sum":
    raise ValueError("CGOLS_CLUSTER_KERNEL=local needs CGOLS_CLUSTER_OVERLAP=sum")
if SMOOTH:
    # A smooth profile needs a finite surface density at R = 0 and a finite
    # vertical extent.
    for _name, _value, _allowed in (
        ("CGOLS_CLUSTER_RADIAL", CLUSTER_RADIAL, ("uniform_area", "exponential")),
        ("CGOLS_CLUSTER_VERTICAL", CLUSTER_VERTICAL, ("uniform", "gaussian", "exponential")),
        ("CGOLS_CLUSTER_MOMENTUM", CLUSTER_MOMENTUM, ("cluster", "scale", "rest")),
    ):
        if _value not in _allowed:
            raise ValueError(f"{_name} must be one of {_allowed} for CGOLS_FEEDBACK=smooth, got {_value!r}")
if CLUSTERS:
    for _name, _value, _allowed in (
        ("CGOLS_CLUSTER_PLACEMENT", CLUSTER_PLACEMENT, ("cholla", "random")),
        ("CGOLS_CLUSTER_RADIAL", CLUSTER_RADIAL, ("uniform_radius", "uniform_area", "exponential")),
        ("CGOLS_CLUSTER_VERTICAL", CLUSTER_VERTICAL, ("uniform", "gaussian", "exponential", "midplane")),
        ("CGOLS_CLUSTER_REDRAW", CLUSTER_REDRAW, ("simultaneous", "staggered")),
        ("CGOLS_CLUSTER_OVERLAP", CLUSTER_OVERLAP, ("sum", "union")),
        ("CGOLS_CLUSTER_MOMENTUM", CLUSTER_MOMENTUM, ("cluster", "scale", "rest")),
        ("CGOLS_CLUSTER_MASS_FUNCTION", CLUSTER_MASS_FUNCTION, ("equal", "power_law")),
    ):
        if _value not in _allowed:
            raise ValueError(f"{_name} must be one of {_allowed}, got {_value!r}")

# Number of evenly-spaced intermediate snapshots to offload to the host during the
# run (for the animation and the wind time-series). These are cheap 2D slices /
# 1D reductions, not full 3D states (full states would be ~5 GB each and OOM the
# device), so this can be fairly large without a memory cost. The snapshot grid
# spans [t_start, t_end], so a restarted run (CGOLS_RESTART_FROM) distributes the
# same count over just the replayed window - crank it up for dense forensic frames.
NUM_SNAPSHOTS = int(os.environ.get("CGOLS_NUM_SNAPSHOTS", "60"))

CREATE_IC = os.environ.get("CGOLS_CREATE_IC", "0") == "1"  # build the initial conditions and save them to .npy files
# if set to False, the run will load the .npy files and run simulation from them

# Resolution
RESOLUTION = int(os.environ.get("CGOLS_DIM", "512"))  # cells along the x/y axes; z is always 2x this

# Now that the grid is known, check the split. Done here rather than at parse
# time so the error names the actual cell counts.
_validate_shard_split(SHARD_SPLIT, (RESOLUTION, RESOLUTION, 2 * RESOLUTION))

# How the initial conditions are obtained:
#   "file"   - build once with CGOLS_CREATE_IC=1, then jnp.load the .npy pair.
#              The validated path for every run up to 1024.
#   "insitu" - build them in-process, inside a jit with out_shardings, every
#              run. At 2048 the .npy pair would be 344 + 69 GB, jnp.load
#              materialises them on ONE host, there is no sharded loader, and
#              the eager builder would need ~720 GB of host RAM. The build is
#              cheap next to a 48 h leg.
# Defaults to insitu exactly where the file path stops working, so DIM <= 1024,
# run_ic_horeka.sh and every analysis script are untouched.
# CGOLS_X64=1 also defaults to insitu: the saved .npy ICs are float32, and an
# in-process float64 build needs no extra CGOLS_CREATE_IC step.
IC_MODE = os.environ.get(
    "CGOLS_IC_MODE",
    "insitu" if (RESOLUTION >= 2048 or DISTRIBUTED or X64) else "file",
)
if IC_MODE not in ("file", "insitu"):
    raise SystemExit(f"CGOLS_IC_MODE must be 'file' or 'insitu', got {IC_MODE!r}")
INSITU_IC = IC_MODE == "insitu"

# Suffix for the IC .npy filenames. Defaults to the resolution (_d512, _d1024,
# ...), so runs at different resolutions never overwrite each other's initial
# state: changing CGOLS_DIM automatically selects (or, with CGOLS_CREATE_IC=1,
# builds) the matching IC files. Override only for special IC variants.
# CGOLS_X64=1 adds "_x64", so a float64 CGOLS_CREATE_IC never overwrites the
# float32 files (set CGOLS_IC_TAG=_d<dim> to run float64 from the float32 IC).
IC_TAG = os.environ.get("CGOLS_IC_TAG", f"_d{RESOLUTION}" + ("_x64" if X64 else ""))

# Benchmark mode: when CGOLS_BENCH_STEPS > 0 the run does exactly that many
# fixed-size timesteps (no CFL — physically meaningless, but the per-step compute
# work is identical), prints the per-device memory + elapsed time, and skips all
# snapshot I/O. Used by cgols_scaling.py to measure sec/step and peak memory
# without a multi-hour run. 0 = normal production run.
BENCH_STEPS = int(os.environ.get("CGOLS_BENCH_STEPS", "0"))

# Feedback switch-on shape. The paper turns the wind on as a step into the low
# state at 5 Myr; that is the default and is production-proven with the
# positivity clips. CGOLS_STEP_ONSET=0 softens it to a 1 Myr linear ramp
# (5 -> 6 Myr) for experiments (see build_cgols_wind_params).
STEP_ONSET = os.environ.get("CGOLS_STEP_ONSET", "1") == "1"

# Wind-heating time-step bound (CGOLSWindConfig.timestep_limit): the CFL dt of
# the onset step is set by the cold pre-onset gas, ~5x the post-onset CFL dt.
# Without the old density/pressure floors that step went negative at 512
# (_B512pp NaN at 5.02 Myr, step 217). Binds only for the first few post-onset
# steps (>=4.6x slack afterwards at 256). CGOLS_WIND_DT_LIMIT=0 to disable.
WIND_DT_LIMIT = os.environ.get("CGOLS_WIND_DT_LIMIT", "1") == "1"

# Central starburst wind on/off. CGOLS_WIND=0 turns the run into a static
# equilibrium check of the initial conditions (e.g. of the magnetised disk).
WIND = os.environ.get("CGOLS_WIND", "1") == "1"

# Outer boundary condition: "diode" (outflow-only, the paper's choice and the
# default) or "open" (plain zero-gradient copy, which lets the static potential
# pull ghost-reservoir gas back into the box - slow artificial accretion off
# every face). Switchable per run for A/B experiments.
BOUNDARY = os.environ.get("CGOLS_BOUNDARY", "diode")
if BOUNDARY not in ("diode", "open"):
    raise ValueError(f"CGOLS_BOUNDARY must be 'diode' or 'open', got {BOUNDARY!r}")
_BOUNDARY_TYPE = OPEN_BOUNDARY_DIODE if BOUNDARY == "diode" else OPEN_BOUNDARY

# Radiative cooling. Default off: a bare `python cgols.py` stays the adiabatic
# A-series of Schneider & Robertson 2018 (arXiv:1803.01008). CGOLS_COOLING=1
# switches on the companion paper's radiative B-series setup (arXiv:1803.01005):
# the piecewise-parabolic solar-metallicity CIE curve (Eq. A4 of CGOLS I,
# rendered for reference in cooling_lambda_cgs at the bottom of this file),
# applied as an operator-split, sub-cycled source term after each hydro step
# with a 10^4 K floor and n^2 Lambda(T) at mu = 0.6 - the Cholla convention.
COOLING = os.environ.get("CGOLS_COOLING", "0") == "1"
# Cooling temperature floor in Kelvin. Below it Lambda = 0 anyway (the curve's
# own cutoff); this is the hard clamp on the sub-cycled update.
COOLING_FLOOR_K = float(os.environ.get("CGOLS_COOLING_FLOOR_K", "1e4"))
# Fixed sub-cycle trip count. Each sub-cycle changes T by at most 1%; the loop
# always runs all of them (it is a static-bound fori_loop, for
# differentiability), so this is a direct cost knob. 32 is the
# production-validated value for the pure-CFL scheme (the default, see
# CGOLS_COOLING_DT_LIMIT below); any residual dt is consumed in one clipped
# Euler step that lands stiff cells exactly on the floor, Cholla-like.
COOLING_SUBCYCLES = int(os.environ.get("CGOLS_COOLING_SUBCYCLES", "32"))
# Largest fraction of a cell's thermal energy that may be radiated in one hydro
# step (paper: "no cell loses more than 10% of its thermal energy in a given
# hydrodynamic time step").
COOLING_DT_FRACTION = float(os.environ.get("CGOLS_COOLING_DT_FRACTION", "0.1"))

# Whether that rule constrains the hydro timestep at all. The 10% rule is the
# paper's STATED scheme, but it is absent from both public Cholla branches,
# unaffordable at 512^2x1024 (see below), and - after the FCT resolution below
# - unnecessary: the default is now OFF (pure CFL, sub-cycling absorbs the
# stiffness), which is the production-validated configuration. Set
# CGOLS_COOLING_DT_LIMIT=1 to reproduce the paper's stated scheme and expect
# the run to take weeks at 512.
#
# MEASURED (2026-07-31, 512^2x1024 on 2xH200): with the limit ON the run is
# NOT AFFORDABLE at this resolution. dt pins at 1.15e-6 code (~11 yr) -> 6.7e6
# steps ~ 44 days for 75 Myr, versus ~90k steps for the adiabatic A-series.
# The binding cells are the dense disk core: n_c = 112 cm^-3 at T_c = 3.1e4 K
# gives t_cool = 18 yr. This is a direct cost of deviation 3 in the fidelity
# list above - the paper's SHARP disk sits at exactly 1e4 K, where Lambda = 0
# and the rule is free, while our CGOLS_SMOOTHING_SIGMA disk starts a factor ~3
# above the floor and cools furiously. It is also resolution-coupled: at
# CGOLS_DIM=128 the smeared core is only 29 cm^-3 and the limited run is fine.
# Where the B-series science actually lives - the shocked shell, T ~ 1e6 K,
# n ~ 10 - t_cool ~ 6000 yr against a ~830 yr CFL step, i.e. dt/t_cool ~ 0.14,
# comfortably inside what 16 sub-cycles resolve.
#
# *** WARNING: RUNNING WITH THE LIMIT OFF BLEW UP AT 512^2x1024 (2026-07-31). ***
# The argument above - that switching the limit off costs accuracy only in the
# disk transient - is WRONG, and the run that tested it diverged at t = 0.593
# code (5.8 Myr), 0.8 Myr after the wind steps on. Density ran away at ~400-430
# pc from centre (just outside the 300 pc injection sphere, i.e. the wind/disk
# contact), 1e5 -> 1e12 in ~20 steps, ending with max_rho ~ 1e35, |v| pinned at
# 50*sqrt(3) in all three components and T at its ceiling on 98% of steps.
# NO NaN EVER APPEARED - the positivity clips masked the divergence, so watch
# max_rho, not the NaN flag. Control: the adiabatic A-series peaked at
# max_rho = 3.5e4 over the full 75 Myr.
# Forensics: cgols_logs/archive_B_blowup_20260731/.
#
# *** RESOLVED (2026-07-31): the blow-up was NOT the cooling operator and NOT
# the missing dt limit - it was the un-blended WENO interface flux at the
# cooling-sharpened contact. Radiative cooling collapses the shocked shell to
# a ~1-cell, 1e5:1 contrast contact; there the 5th-order flux reconstruction
# overshoots so hard that a single step can move more mass out of the donor
# cell than it contains. The donor is clamped back up by the density floor
# (mass created from nothing), the receiver's density jumps ~100x in ONE step
# (2.6e3 -> 2.9e5 seen at CGOLS_DIM=128), and the floors + velocity/temperature
# clips then lock the region into a mass-pumping runaway. The chain of fixes
# that did NOT work, for the record: sigma=0 sharp ICs (worse - the 1-cell disk
# dies pre-onset), CFL 0.3 (blew up anyway), a 3.2e4 K cooling floor (delayed
# it to the high state only). What fixed it until Oct 2026 was the Hu-Adams-
# Shu/Zalesak FCT positivity flux limiter (CGOLS_PRESERVING_FLUX=1): the full
# 75 Myr B-series at 128 then ran with zero clip engagements and peak max_rho
# ~3.2e4. Upstream has since replaced that limiter (and the clips) with the
# positivity-preserving WENO + dual energy configured below.
# Raise CGOLS_COOLING_SUBCYCLES when running without the limit.
COOLING_DT_LIMIT = os.environ.get("CGOLS_COOLING_DT_LIMIT", "0") == "1"

# Cooling curve (with CGOLS_COOLING=1). "cie" (default) is the published
# B-series: the CGOLS I Eq. A4 fit, n^2 Lambda at mu = 0.6, nothing below the
# 10^4 K floor. "ki02gf12" is leo1200/astronomix#8 (TobiBu): corrected
# Koyama & Inutsuka (2002) below ~10^4.2 K blended into Gnat & Ferland (2012)
# CIE, n_H^2 Lambda - n_H Gamma with n_H = rho / (1.4271 m_H) and
# photoelectric heating that switches off as hydrogen ionises; the floor
# drops to T / mu(T) = 10 K. Its table assumes the module's n_e n_H
# convention with the X/Z-derived mu, so this curve must NOT get the
# n^2 / mu = 0.6 settings of "cie" (a silent 4.3x in the cooling) - both are
# set from this one knob. The cooling module's T~ then carries T / mu(T):
# convert with ki02_gf12_temperature before any temperature cut or emissivity.
# Default (since 2026-11-07): ki02gf12, the physical curve chosen for model B.
# The original CGOLS / Cholla model B (CIE, n^2 at mu = 0.6, 1e4 K floor) is
# CGOLS_COOLING_CURVE=cie, tagged _B<dim>_CIE (the old runs are archived
# under legacy/ as B128_CIE, B256_CIE, B512_CIE).
COOLING_CURVE = os.environ.get("CGOLS_COOLING_CURVE", "ki02gf12")
if COOLING_CURVE not in ("cie", "ki02gf12"):
    raise ValueError(f"CGOLS_COOLING_CURVE must be 'cie' or 'ki02gf12', got {COOLING_CURVE!r}")
KI02 = COOLING and COOLING_CURVE == "ki02gf12"

# Photoelectric heating of the ki02gf12 curve, Gamma = Gamma_0 (1 - x_HII)
# J / J_0 with Gamma_0 = 2e-26 erg/s per H (Kim & Ostriker 2017, eq. heat).
# KO17 normalise J to the star formation of the local disk (4 pi J = Sigma_FUV,
# Sigma_FUV,0 = 6.9 Lsun/pc^2 <-> Sigma_SFR,0); here the starburst is a point
# source, diluted with distance (CGOLS_FUV=1, default):
#   J / J_0 = SFR(t) / (Sigma_SFR,0 * 4 pi (d^2 + r_s^2)) + 0.0024,
# i.e. the field KO17 would assign if the SFR were spread over 4 pi (d^2 +
# r_s^2); the FUV light-to-SFR ratio cancels. Sigma_SFR,0 = 2.5e-3
# Msun/yr/kpc^2 (Kim, Kim & Ostriker 2011), r_s = the 300 pc injection
# radius, 0.0024 = the metagalactic floor. By default (the "disk-SF + line-of-
# sight" FUV model) the starburst term is attenuated by exp(-tau) along its
# line of sight and the disk's own star formation is added; see
# CGOLS_FUV_ATTENUATION and CGOLS_FUV_DISK below. SFR(t) follows the
# feedback schedule (5 -> 20 -> 5 Msun/yr) but never drops below the low state
# CGOLS_FUV_SFR_FLOOR (the pre-onset stars shine before the first SNe);
# CGOLS_FUV_SFR pins it to a constant (static-disk tests). CGOLS_FUV=0 gives a
# uniform field J / J_0 = CGOLS_HEAT_RATIO instead.
FUV = os.environ.get("CGOLS_FUV", "1") == "1"
FUV_SIGMA_SFR0 = float(os.environ.get("CGOLS_FUV_SIGMA_SFR0", "2.5e-3"))
FUV_SFR_FLOOR = float(os.environ.get("CGOLS_FUV_SFR_FLOOR", "5"))
FUV_SFR = os.environ.get("CGOLS_FUV_SFR")
FUV_SOFTENING_PC = float(os.environ.get("CGOLS_FUV_SOFTENING_PC", str(INJ_RAD)))
HEAT_RATIO = float(os.environ.get("CGOLS_HEAT_RATIO", "1"))
# Dust attenuation of the starburst FUV (the metagalactic floor stays
# unattenuated): "los" (default), "none" (the unattenuated point source of the
# first ki02gf12 runs, e.g. _B256ki), "slab" (Ostriker, McKee & Leroy 2010 slab
# factor of the cell's column; KO17 note it but do not use it) or "jeans"
# (local shielding exp(-kappa rho L_J), the Jeans length at T <= the cap,
# Safranek-Shrader+2017). CGOLS_FUV_SIGMA_DUST: FUV dust cross-section per H
# [cm^2] (1e-21, solar dust; uncertain by ~2x); CGOLS_FUV_JEANS_TCAP [K].
# "los": exp(-tau) along the line of sight from the starburst, tau from the
# analytic initial gas outside the 300 pc source radius (build_fuv_los_tau_table).
FUV_ATTENUATION = os.environ.get("CGOLS_FUV_ATTENUATION", "los")
if FUV_ATTENUATION not in ("none", "slab", "jeans", "los"):
    raise ValueError(f"CGOLS_FUV_ATTENUATION must be 'none', 'slab', 'jeans' or 'los', got {FUV_ATTENUATION!r}")
FUV_SIGMA_DUST = float(os.environ.get("CGOLS_FUV_SIGMA_DUST", "1e-21"))
FUV_JEANS_TCAP = float(os.environ.get("CGOLS_FUV_JEANS_TCAP", "40"))
# CGOLS_FUV_DISK=1 (default) adds the FUV of the disk's own star formation: Kennicutt
# (1998) Sigma_SFR = CGOLS_FUV_KS_A (Sigma_gas / Msun pc^-2)^CGOLS_FUV_KS_N
# Msun/yr/kpc^2 of each column, over Sigma_SFR,0, slab-attenuated (TIGRESS /
# OML10 geometry). Default FUV model ("disk-SF + line-of-sight") =
# CGOLS_FUV_DISK=1 CGOLS_FUV_ATTENUATION=los; the earlier unattenuated point
# source alone = CGOLS_FUV_DISK=0 CGOLS_FUV_ATTENUATION=none.
# The gas columns (this term, "slab") hold the cells of the box only; the fork's old main
# summed the ghost cells too (port/PORT_SPEC.md D4).
FUV_DISK = os.environ.get("CGOLS_FUV_DISK", "1") == "1"
# CGOLS_FUV_CACHE=1: evaluate the static line-of-sight attenuation factor once
# per segment instead of every step (CoolingConfig.cache_fuv_geometry; one
# extra scalar field of memory). Default off.
FUV_CACHE = os.environ.get("CGOLS_FUV_CACHE", "0") == "1"
# CGOLS_COOLING_METHOD: "subcycled" (default; Cholla's 1 % sub-cycles, the
# production scheme) or "tabulated" (ki02gf12 only): exact integration of
# cooling plus heating on precomputed tables (TABULATED_EXACT_COOLING,
# astronomix/_modules/_cooling/_cooling_tabulated.py) - fixed cost per cell,
# no sub-cycle count. CGOLS_COOLING_TAB_PSI rows in the heating-over-density
# parameter, CGOLS_COOLING_TAB_REFINE sub-bins per bin of the cooling table.
COOLING_METHOD = os.environ.get("CGOLS_COOLING_METHOD", "subcycled")
if COOLING_METHOD not in ("subcycled", "tabulated"):
    raise ValueError(f"CGOLS_COOLING_METHOD must be 'subcycled' or 'tabulated', got {COOLING_METHOD!r}")
if COOLING_METHOD == "tabulated" and not KI02:
    raise ValueError("CGOLS_COOLING_METHOD=tabulated needs the ki02gf12 curve")
COOLING_TAB_PSI = int(os.environ.get("CGOLS_COOLING_TAB_PSI", "720"))
COOLING_TAB_REFINE = int(os.environ.get("CGOLS_COOLING_TAB_REFINE", "2"))
# CGOLS_COOLING_PALLAS=1: the sub-cycled ki02gf12 update as a fused Pallas
# kernel (CoolingConfig.pallas_subcycling; rounding-level differences to the
# native loop). Default off.
COOLING_PALLAS = os.environ.get("CGOLS_COOLING_PALLAS", "0") == "1"
FUV_KS_A = float(os.environ.get("CGOLS_FUV_KS_A", "2.5e-4"))
FUV_KS_N = float(os.environ.get("CGOLS_FUV_KS_N", "1.4"))
# Table lookup of the ki02gf12 curve and its heating factor: "search" (binary
# search, jnp.searchsorted / jnp.interp) or "direct" (O(1) indexing on the
# evenly log-spaced tables ki02_gf12_cooling builds; same bins, 9x faster on
# the 256 state: 39 vs 351 ms per call, bit-identical output).
COOLING_TABLE_LOOKUP = os.environ.get("CGOLS_COOLING_TABLE_LOOKUP", "direct")
if COOLING_TABLE_LOOKUP not in ("search", "direct"):
    raise ValueError(f"CGOLS_COOLING_TABLE_LOOKUP must be 'search' or 'direct', got {COOLING_TABLE_LOOKUP!r}")
# CGOLS_FUV_CLUSTERS=central (opt-in; unset = the NotImplementedError below):
# a ki02gf12 run with CGOLS_FEEDBACK=clusters keeps model B's FUV field
# unchanged - the one point source at the box centre with the feedback
# schedule's SFR, the same softening (r_s = 300 pc), line-of-sight attenuation
# and disk term (build_fuv_source_params) - and only the mechanical feedback is
# clustered, a one-variable change against the model-B runs. An approximation:
# the default preset spreads the clusters over the disk (exponential surface
# density of scale 1.14 kpc, truncated at R = 2 kpc), so inside the disk the
# starburst term is too concentrated on the centre (and, attenuated along rays
# from the centre, too weak near off-centre clusters); far above the disk,
# where distances exceed the 2 kpc spread, the difference is small. The
# smooth limit (CGOLS_FEEDBACK=smooth) is not covered.
FUV_CLUSTERS = os.environ.get("CGOLS_FUV_CLUSTERS", "")
if FUV_CLUSTERS not in ("", "central"):
    raise ValueError(f"CGOLS_FUV_CLUSTERS must be unset or 'central', got {FUV_CLUSTERS!r}")
if KI02 and FUV and FEEDBACK != "central" and not (CLUSTERS and FUV_CLUSTERS == "central"):
    raise NotImplementedError(
        "CGOLS_FUV point sources follow the central starburst only; the moving "
        "model-C clusters are not wired in yet (use CGOLS_FUV=0 or central feedback)"
    )

# Thermal support of the disk IC under the ki02gf12 curve, as T / mu in Kelvin.
# The paper's disk (T_disk = 1e4 K at mu = 0.6, T / mu = 16667 K) is not an
# equilibrium of this curve: within 5 Myr the gas cools to T / mu ~ 6000 K
# (neutral, T ~ 7300 K at the SFR 5 FUV floor, almost independent of R), loses
# ~2.9x of its support and collapses vertically on the orbital time, bouncing
# for tens of Myr. Keeps Sigma(R) and M_gas; the disk is ~2x thinner than the
# paper's. CGOLS_KI02_DISK_T_OVER_MU=16667 restores the paper's disk.
KI02_DISK_T_OVER_MU = float(os.environ.get("CGOLS_KI02_DISK_T_OVER_MU", "6000"))
if KI02 and "CGOLS_IC_TAG" not in os.environ:
    IC_TAG += f"_ki{KI02_DISK_T_OVER_MU:g}"  # never reuse a paper-disk IC file

# ---- Non-equilibrium chemistry (CGOLS_CHEMISTRY=1) ----
# The gas carries the species of a reaction network in the KROME format
# (astronomix/_modules/_chemistry; Lorenzo Branca's chemistry module). Every
# hydro step the finite-difference solver moves the species with the gas and
# the network is integrated in every cell together with the temperature, so the
# network supplies the heating and cooling: the run takes no cooling curve
# (CGOLS_COOLING stays 0). The set-up is in cgols_chemistry.py. It needs
# CGOLS_X64=1 (the chemistry is double precision), CGOLS_SOLVER=fd, and
#   CGOLS_CHEM_NETWORK     the network file (KROME's react_galaxy_ism_plus;
#                          with its cosmic-ray block uncommented the disk
#                          settles at ~4000 K at 1 cm^-3, without it at ~400 K)
#   CGOLS_CHEM_KROME_DATA  the data folder of a KROME installation
# neither of which is part of the repository (KROME is GPL).
#   CGOLS_CHEM_SOLVER      kernel (default; the per-cell gradsolve kernel) or
#                          kvaerno5 (the vmapped diffrax solver, ~10x slower)
#   CGOLS_CHEM_RTOL/_ATOL  solver tolerances (1e-4, KROME's default; 1e-12 in
#                          cm^-3 and K)
#   CGOLS_CHEM_STEP_MYR    react once the hydro time since the last reaction
#                          reaches this [Myr]; 0 (default) reacts every step
#   CGOLS_CHEM_CR_RATE     cosmic-ray ionisation rate [1/s] (3e-17)
#   CGOLS_CHEM_DRAINE      radiation field in units of the Draine field (1),
#                          the same in every cell, attenuated by dust
#   CGOLS_CHEM_FUV         the radiation of every cell (default 1): the
#                          Draine field times the FUV field J / J_0 of the
#                          cooling-curve runs (model B) at that cell, i.e. the
#                          starburst diluted with distance and attenuated by
#                          dust, plus the disk's own star formation, set by
#                          the CGOLS_FUV_* knobs (attenuation, disk, SFR). It
#                          scales the photo-reactions, the photoelectric
#                          heating and the Lyman-Werner flux that dissociates
#                          H2; the network file must take that flux from
#                          user_myfluxLW (cgols_chemistry.build_chemistry).
#                          0: CGOLS_CHEM_DRAINE in every cell, attenuated by
#                          the local dust column of KROME (the first runs).
#   CGOLS_CHEM_FREE_FREE   bremsstrahlung of the ions (KROME's -cooling=FF),
#                          default 1: the main cooling of the 1e7-1e8 K wind
#   CGOLS_CHEM_FIRST_STEP  first trial step of the kernel as a fraction of the
#                          hydro step, default 1 (quiet halo cells, nine in
#                          ten, then take one solver step instead of four)
#   CGOLS_CHEM_COUNT_UNFINISHED  report cells whose reaction did not reach the
#                          end of the step (default 1): a line "[chemistry] N
#                          cells did not reach the end of their reaction step"
#                          for every such call; the results are the same
#   CGOLS_CHEM_DUST_HEATING_NEUTRAL  photoelectric heating on dust only in the
#                          neutral hydrogen, times 1 - n(H+)/n_H, as model B
#                          (default 1; 0 = KROME's, in hot ionised gas too:
#                          the runs _chem256_v2 / _chem256fuv_v2 of 2026-11-20)
#   CGOLS_CHEM_COOLING_COURANT  largest fractional temperature change per
#                          reaction; 0 (default) = no limit
#   CGOLS_CHEM_DISK_T_OVER_MU   thermal support of the disk IC as T / mu [K].
#                          Default 6000, the disk of the ki02gf12 model B, so
#                          that the two can be compared. It is not an
#                          equilibrium of the network: disk gas denser than
#                          ~1 cm^-3 cools further.
CHEMISTRY = os.environ.get("CGOLS_CHEMISTRY", "0") == "1"
CHEM_NETWORK = os.environ.get("CGOLS_CHEM_NETWORK", "")
CHEM_KROME_DATA = os.environ.get("CGOLS_CHEM_KROME_DATA", "")
CHEM_SOLVER = os.environ.get("CGOLS_CHEM_SOLVER", "kernel")
CHEM_RTOL = float(os.environ.get("CGOLS_CHEM_RTOL", "1e-4"))
CHEM_ATOL = float(os.environ.get("CGOLS_CHEM_ATOL", "1e-12"))
CHEM_STEP_MYR = float(os.environ.get("CGOLS_CHEM_STEP_MYR", "0"))
CHEM_CR_RATE = float(os.environ.get("CGOLS_CHEM_CR_RATE", "3e-17"))
CHEM_DRAINE = float(os.environ.get("CGOLS_CHEM_DRAINE", "1"))
CHEM_FREE_FREE = os.environ.get("CGOLS_CHEM_FREE_FREE", "1") == "1"
CHEM_FUV = os.environ.get("CGOLS_CHEM_FUV", "1") == "1"
# The element abundances of the gas (cgols_chemistry.build_chemistry, elements):
# "uniform" (default) = the run has one composition and the species are scaled
# onto it after every transport step; "source" = only the gas the wind injection
# adds is given it; "cell" = the injected gas copies the composition of its cell
# (the behaviour up to 2026-11-20, in which an error of the composition grows in
# the injection sphere until cells lose whole elements; only to reproduce it).
CHEM_ELEMENTS = os.environ.get("CGOLS_CHEM_ELEMENTS", "uniform")
if CHEM_ELEMENTS not in ("uniform", "source", "cell"):
    raise ValueError(f"CGOLS_CHEM_ELEMENTS must be 'uniform', 'source' or 'cell', not {CHEM_ELEMENTS!r}")
CHEM_FIRST_STEP = float(os.environ.get("CGOLS_CHEM_FIRST_STEP", "1"))
CHEM_COUNT_UNFINISHED = os.environ.get("CGOLS_CHEM_COUNT_UNFINISHED", "1") == "1"
CHEM_DUST_HEATING_NEUTRAL = os.environ.get("CGOLS_CHEM_DUST_HEATING_NEUTRAL", "1") == "1"
CHEM_COOLING_COURANT = float(os.environ.get("CGOLS_CHEM_COOLING_COURANT", "0"))
CHEM_DISK_T_OVER_MU = float(os.environ.get("CGOLS_CHEM_DISK_T_OVER_MU", "6000"))
if CHEMISTRY:
    if not X64:
        raise SystemExit("CGOLS_CHEMISTRY=1 needs CGOLS_X64=1: the chemistry is double precision")
    if COOLING:
        raise SystemExit(
            "CGOLS_CHEMISTRY=1 with CGOLS_COOLING=1 would cool the gas twice: the network "
            "supplies the heating and cooling"
        )
    if CHEM_SOLVER in ("emulator", "hybrid"):
        raise SystemExit(
            f"CGOLS_CHEM_SOLVER={CHEM_SOLVER}: the emulator and the hybrid of the run _chem256hyb are on the "
            "branch chem-hybrid-emulator of the fork only (never on main, not ported). Use kernel or kvaerno5."
        )
    if CHEM_SOLVER not in ("kernel", "kvaerno5"):
        raise SystemExit(f"CGOLS_CHEM_SOLVER must be 'kernel' or 'kvaerno5', got {CHEM_SOLVER!r}")
    if jax.process_count() > 1:
        raise SystemExit("CGOLS_CHEMISTRY=1 is not wired for multi-process runs yet")
    # The chemistry setup lives in cgols_chemistry.py next to this script
    # (imported lazily below): a copy of the driver without it stops here
    # rather than at the first lazy import.
    import importlib.util

    if importlib.util.find_spec("cgols_chemistry") is None:
        raise SystemExit("CGOLS_CHEMISTRY=1 needs cgols_chemistry.py next to cgols.py (or on sys.path)")
    if "CGOLS_IC_TAG" not in os.environ:
        IC_TAG += f"_chem{CHEM_DISK_T_OVER_MU:g}"  # the IC file holds the species too

# Positivity and the energy recovery (upstream astronomix, Oct 2026). Positivity
# of the finite-difference scheme comes from the positivity-preserving WENO
# reconstruction (Zhang & Shu 2012; SimulationConfig.weno_positivity_preserving):
# every stage is a convex combination of admissible states, so density and
# pressure stay above their floors without per-stage clamps. It replaces the
# earlier patchwork - per-stage HARD_FLOOR, vacuum_rest, nan_safe, the velocity
# and temperature clips and the Zalesak/Hu-Adams-Shu preserving-flux blend that
# made the B-series viable - which upstream removed. The density floor of that
# patchwork created mass (A-256: +26.8 code in one step at 20.85 Myr), and the
# per-stage clips fed the contact runaways described above.
# Dual energy (Bryan et al. 1995; SimulationConfig.dual_energy) carries a
# separately advected internal energy g and recovers the pressure from it
# wherever e_int/E < dual_energy_eta, so the fp32 cancellation of E - KE in fast
# cold gas no longer produces the pressureless, floored cells that preceded the
# A-256 knot. Both default ON; CGOLS_PP_WENO=0 / CGOLS_DUAL_ENERGY=0 for tests.
PP_WENO = os.environ.get("CGOLS_PP_WENO", "1") == "1"
DUAL_ENERGY = os.environ.get("CGOLS_DUAL_ENERGY", "1") == "1"
# CGOLS_PP_SHEAR (fd with CGOLS_PP_WENO=1, no MHD): the splitting speed of the
# shear waves in the positivity-preserving flux
# (FDSolverConfig.weno_positivity_shear_own_speed).
#   common (default) - |v_n| + c like every other field: upstream's rule since
#                      Nov 2026. More dissipation of vortical motion: ten times
#                      the error of a Mach-0.1 shear wave, a much slower
#                      Kelvin-Helmholtz growth at a given resolution.
#   own              - their own speed |v_n|, as every FD run of the fork up to
#                      the upstream port, now with upstream's corrected limiter:
#                      equal to those runs wherever the limiter does not act.
#                      For the comparison of the port with them, or if the
#                      shear dissipation matters. The positivity proof then
#                      needs densities above params.minimum_density (1e-4
#                      below), which many runs undershoot in some cells. The
#                      net there is the dual energy: the pressure is taken from
#                      the floored g. The step retry is not (without the dual
#                      energy own needed 30 retries in 5 steps of a crop of a
#                      model-B state and 3 of them stayed at p < 0), so own
#                      with CGOLS_DUAL_ENERGY=0 is refused.
PP_SHEAR = os.environ.get("CGOLS_PP_SHEAR", "common")
if PP_SHEAR not in ("common", "own"):
    raise ValueError(f"CGOLS_PP_SHEAR must be 'common' or 'own', got {PP_SHEAR!r}")
if PP_SHEAR == "own" and not PP_WENO:
    raise ValueError("CGOLS_PP_SHEAR=own requires CGOLS_PP_WENO=1 (it is a rule of that flux)")
if PP_SHEAR == "own" and not DUAL_ENERGY:
    raise ValueError(
        "CGOLS_PP_SHEAR=own requires CGOLS_DUAL_ENERGY=1: in gas below the density floor this rule can give a "
        "negative pressure, only the dual energy catches it, and the step retry does not rescue such a step"
    )
# WENO nonlinear weights: WENO-Z (Borges et al. 2008, default) keeps the optimal
# weights at smooth extrema and is less dissipative than Jiang-Shu - it resolves
# the KH mixing at the wind-disk interface and avoids the asymmetric halo
# artifacts JS showed in model B (128-512 validation, Oct 2026), at +5% (A) to
# +30% (B) wall time. CGOLS_WENO_Z=0 restores JS. Forward runs only: the Pallas
# adjoints use JS weights, so cgols_sensitivity.py forces it off.
WENO_Z = os.environ.get("CGOLS_WENO_Z", "1") == "1"
# Per-step [diag] line (min/max reductions + a host callback): every n-th step
# only. 1 (default) reports every step, as every run so far.
DIAG_EVERY = int(os.environ.get("CGOLS_DIAG_EVERY", "1"))
# Step retry (upstream PositivityConfig.step_retry): a step that leaves a
# non-finite value or a non-positive density / pressure is redone from the same
# state at half the step size (up to 6 times). A safety net behind the wind
# onset time-step limit; costs one admissibility reduction per step. Adaptive
# stepping only, so it stays off in bench mode (fixed steps).
STEP_RETRY = os.environ.get("CGOLS_STEP_RETRY", "1") == "1"

# Ideal MHD (CGOLS_MHD=1; default off, so a bare run stays the hydro A/B series
# of the paper, bit for bit). Switches the finite-difference solver to HOW-MHD:
# the same WENO5 + LSRK4 with PP-WENO and dual energy, plus face-centred
# magnetic fields evolved by constrained transport (div B = 0 to round-off in
# the interior). The initial field is set up in _magnetic_field_ics() from a
# vector potential, motivated by the M82 observations (see the notes there):
#   CGOLS_B_GEOMETRY  toroidal (default) - an azimuthal disk field at constant
#                       plasma beta, confined to the disk gas; the hot halo
#                       starts unmagnetised.
#                     vertical - a uniform B_z through the whole box only.
#                     mixed    - both.
#   CGOLS_B_BETA      midplane beta = P_gas / P_B of the toroidal component
#                       (default 1: ~0.1 mG in the starburst core of the
#                       smoothed IC, the radio equipartition value).
#   CGOLS_B0_UG       the uniform vertical field in microgauss (vertical /
#                       mixed only; default 1).
#   CGOLS_CT_UPWIND   upwind dissipation of the CT edge EMFs (default 1; see
#                       SimulationConfig.ct_upwind_dissipation). A field
#                       oblique to the grid - the toroidal field always is -
#                       otherwise lets grid-scale modes grow.
MHD = os.environ.get("CGOLS_MHD", "0") == "1"
B_GEOMETRY = os.environ.get("CGOLS_B_GEOMETRY", "toroidal")
if B_GEOMETRY not in ("toroidal", "vertical", "mixed"):
    raise SystemExit(
        f"CGOLS_B_GEOMETRY must be 'toroidal', 'vertical' or 'mixed', got {B_GEOMETRY!r}"
    )
B_BETA = float(os.environ.get("CGOLS_B_BETA", "1"))
B0_UG = float(os.environ.get("CGOLS_B0_UG", "1"))
CT_UPWIND = os.environ.get("CGOLS_CT_UPWIND", "1") == "1"

# Optional suffix for per-run outputs (the snapshots directory and the final
# state .npy) so several experiment runs can coexist without clobbering each
# other or the production outputs. Defaults to "_B" for a radiative (ki02gf12) run
# and "_B_CIE" for the original CIE model B, so the A- and B-series, and the
# two B variants, never share snapshot / checkpoint / log / figure filenames.
# Clustered feedback defaults to "_C" (adiabatic, like A) or "_Ccool"
# (radiative); the series runner tags them _C<dim> / _C<dim>cool.
if CLUSTERS:
    _DEFAULT_RUN_TAG = "_Ccool" if COOLING else "_C"
elif SMOOTH:
    _DEFAULT_RUN_TAG = "_Csmoothcool" if COOLING else "_Csmooth"
else:
    _DEFAULT_RUN_TAG = ("_B" if KI02 else "_B_CIE") if COOLING else ""
# CGOLS_X64=1 suffixes the DEFAULT tag with "_x64"; an explicit CGOLS_RUN_TAG
# is used verbatim (pick one that differs from the float32 run's).
if X64:
    _DEFAULT_RUN_TAG += "_x64"
# A chemistry run (always float64) is its model's tag plus "_chem".
if CHEMISTRY:
    _DEFAULT_RUN_TAG = _DEFAULT_RUN_TAG.replace("_x64", "") + "_chem"
RUN_TAG = os.environ.get("CGOLS_RUN_TAG", _DEFAULT_RUN_TAG)
# A cold start clears its tag's frames and checkpoints, so the two model-B
# variants must never take each other's tags: plain _B / _B<dim> (_x64) are the
# ki02gf12 production runs, *_CIE the original CIE model B.
if COOLING and not KI02 and re.fullmatch(r"_B\d*(_x64)?", RUN_TAG):
    raise ValueError(
        f"CGOLS_RUN_TAG={RUN_TAG!r} is a ki02gf12 model-B production tag; a CIE "
        "run would overwrite it. Use _B<dim>_CIE for the original CIE model B."
    )
if KI02 and "_CIE" in RUN_TAG:
    raise ValueError(
        f"CGOLS_RUN_TAG={RUN_TAG!r} is a CIE model-B tag; a ki02gf12 run would "
        "overwrite it. Use _B<dim> (production) or a variant tag."
    )
FIG_RUN_DIR = RUN_TAG.lstrip("_") or "untagged"

# Full-state checkpointing, via astronomix's Orbax TO_DISK mode: the run is
# split into num_snapshots segments and after each one the full loop carry is
# written (each device streams its own shard - no host gather) to
# data/cgols_checkpoints<RUN_TAG>/<step>/ (bulk-data dir on scratch), keeping
# only the newest CGOLS_CHECKPOINT_KEEP step dirs - a bounded, rolling safety
# net that always brackets a potential crash. The frame callback keeps running
# alongside (the driver invokes it at every segment end). CGOLS_CHECKPOINT_EVERY
# is now only the on/off gate (0 = off, plain in-memory run); the write cadence
# is one checkpoint per snapshot frame, dictated by the TO_DISK driver.
# A run is RESUMED with CGOLS_RESTART_FROM=latest (this run-tag's checkpoint
# dir) or =<path to a checkpoint dir>, optionally CGOLS_RESTART_STEP=<n> for a
# specific step (default: newest). params.t_start continues from the stored
# time; the wind schedule uses absolute time, so nothing else shifts. Resuming
# into the same tag continues the checkpoint numbering; a resumed run is
# bit-identical to one left uninterrupted with the same CGOLS_END_FRACTION and
# CGOLS_NUM_SNAPSHOTS (see _resume_on_frame_grid). A resume with other numerics
# or physics than the leg that wrote the checkpoint stops (_check_restart_switches).
CHECKPOINT_EVERY = int(os.environ.get("CGOLS_CHECKPOINT_EVERY", "3"))
CHECKPOINT_KEEP = int(os.environ.get("CGOLS_CHECKPOINT_KEEP", "1"))
# Permanent full-state archive on top of the rolling window: checkpoint step k
# (= frame k, at t = k * t_end / CGOLS_NUM_SNAPSHOTS) is never pruned when
# k % CGOLS_CHECKPOINT_ARCHIVE_EVERY == 0. 1 keeps every frame's full state,
# 0 keeps only the newest CHECKPOINT_KEEP. Default since 2026-12-14 (user):
# ARCHIVE_EVERY = 2 with KEEP = 1, i.e. every second frame (2.5 Myr at 60
# frames over 75 Myr) plus the newest one for a restart; pruning runs only after
# the newest checkpoint is committed, so KEEP = 1 is crash-safe. Before: KEEP = 4,
# ARCHIVE_EVERY = 0 (production runners overrode it, mostly with KEEP = 0 = all).
# Step numbers are global
# frame indices only when every leg resumes into the SAME run tag
# (CGOLS_RESTART_FROM=latest), which continues the numbering.
CHECKPOINT_ARCHIVE_EVERY = int(os.environ.get("CGOLS_CHECKPOINT_ARCHIVE_EVERY", "2"))

# Frame callbacks per device instead of once on device 0. Multi-process only
# (one device per process, so every rank fires exactly once on its replicated
# copy and RANK0 still writes); single-process it would fire once per local
# device. Diagnostic for the multi-process GPU hang of job 67285 - the default
# stays the gathered-on-device-0 callback until the probe has decided.
CALLBACK_PARTITIONED = (
    os.environ.get("CGOLS_CALLBACK_PARTITIONED", "0") == "1"
    and jax.process_count() > 1
)

# Synthetic emission maps in every frame (astronomix/analysis_helpers/
# emission.py): edge-on soft X-ray (the CGOLS I Eq. 17 recipe; the AtomDB
# 0.3-2 keV band split into H+He and Asplund+09 solar metals, plus the full
# band with the Lopez+20 M82 wind abundances), H-alpha and emission
# measure, each a full line-of-sight sum next to mdot_z. They let
# cgols_emission.py analyse runs whose full-state checkpoints are pruned or too
# large to keep (2048). "xy" stores the maps along y (x-z planes) AND along x
# (y-z planes), "y" only the former, "0" none. With checkpointing on (the
# default) the frame jit runs between TO_DISK segments, a separate program from
# the solver, so the maps cannot touch the solver state and add no peak
# memory; their cost is a few fused reductions once per frame.
# A chemistry run (CGOLS_CHEMISTRY=1) stores them too, with the temperature,
# the free electrons and the H+ of the network in place of the mu = 0.6 gas
# (cgols_chemistry.emission_gas); the X-ray emissivities of the metals stay
# those of collisional equilibrium at that temperature.
EMISSION_FRAMES = os.environ.get("CGOLS_EMISSION_FRAMES", "xy")
if EMISSION_FRAMES not in ("0", "y", "xy"):
    raise SystemExit(
        f"CGOLS_EMISSION_FRAMES must be '0', 'y' or 'xy', got {EMISSION_FRAMES!r}"
    )
if EMISSION_FRAMES != "0" and _EMISSION_IMPORT_ERROR is not None:
    raise SystemExit(
        f"CGOLS_EMISSION_FRAMES={EMISSION_FRAMES} needs the emission maps of "
        "astronomix/analysis_helpers/emission.py, which this astronomix does not have "
        f"({_EMISSION_IMPORT_ERROR}). "
        "Set CGOLS_EMISSION_FRAMES=0 to write frames without the maps."
    )

RESTART_FROM = os.environ.get("CGOLS_RESTART_FROM", "")
RESTART_STEP = os.environ.get("CGOLS_RESTART_STEP", "")

# Hydro solver: "fd" (default, the production WENO5 finite-difference scheme
# configured above) or "fv" (the AthenaPK-equivalent VL2 finite-volume scheme:
# donor-cell predictor + van Leer PLM corrector, HLLC, AthenaPK's first-order
# flux correction and density / pressure floors - Cholla's VL + PLM + HLLC of
# the paper, 2nd order). The fv knobs only enter the config when selected, so
# the fd config stays byte-identical.
SOLVER = os.environ.get("CGOLS_SOLVER", "fd")
if SOLVER not in ("fd", "fv"):
    raise ValueError(f"CGOLS_SOLVER must be 'fd' or 'fv', got {SOLVER!r}")
# The MHD variant is the finite-difference HOW-MHD scheme (face fields with
# constrained transport); the VL2 scheme's GLM-MHD has no face fields, so the
# CGOLS_MHD=1 IC and frame products do not apply to it.
if MHD and SOLVER != "fd":
    raise ValueError("CGOLS_MHD=1 requires CGOLS_SOLVER=fd (constrained-transport HOW-MHD)")
# The species are moved by the finite-difference solver; the VL2 scheme has no
# transport for them. Chemistry with MHD has not been run.
if CHEMISTRY and SOLVER != "fd":
    # finalize_config refuses it too; said here with the reason, before the
    # reaction kernel is built.
    raise ValueError(
        f"CGOLS_CHEMISTRY=1 with CGOLS_SOLVER={SOLVER}: the chemistry runs with the finite-difference "
        "solver only (CGOLS_SOLVER=fd). The finite-volume solver of this astronomix does not transport "
        "the chemical species: the fork's old finite-volume species transport was not ported to the "
        "upstream API (port/PORT_SPEC.md, D9 and section 3)."
    )
if CHEMISTRY and MHD:
    raise ValueError("CGOLS_CHEMISTRY=1 with CGOLS_MHD=1 is untested; run them separately")

# Runtime numerics knobs (defaults are the production values).
# CGOLS_CFL: 0.9 is production-proven for fd, whose dt = C dx / sum_d(|v_d| + c)
# (sum over the three axes, ~0.3 per axis); the paper's Cholla setup ran 0.3,
# which is the closer numerics match at ~3x the step count. The fv (VL2)
# dt = C dx / max_d(|v_d| + c) is the Athena / Cholla convention, stable up to
# C = 0.5 in 3D; 0.4 is the default there.
CFL = float(os.environ.get("CGOLS_CFL", "0.9" if SOLVER == "fd" else "0.4"))
# CGOLS_RIEMANN (fv only): hllc (default, AthenaPK's, keeps the contact sharp)
# or hlle (VL2's HLL: diffuses contacts like the fd Lax-Friedrichs splitting).
# The VL2 scheme accepts no other solver for hydro (LLF needs donor cell).
RIEMANN = os.environ.get("CGOLS_RIEMANN", "hllc")
# HLLC with Einfeldt's wave speeds (branch fv-cooling-hllce) was never on main
# and is not ported; upstream's own opt-in HLLC_EINFELDT is a different
# implementation that no CGOLS run has used, so it is not offered here either.
if RIEMANN.lower() in ("hllce", "hllc_einfeldt", "einfeldt"):
    raise ValueError(
        f"CGOLS_RIEMANN={RIEMANN}: the HLLC-Einfeldt solver of branch fv-cooling-hllce "
        "is not ported (port/PORT_SPEC.md, section 3), and upstream's HLLC_EINFELDT is "
        "not wired into this driver. Use hllc or hlle."
    )
if RIEMANN not in ("hllc", "hlle"):
    raise ValueError(f"CGOLS_RIEMANN must be 'hllc' or 'hlle', got {RIEMANN!r}")
# CGOLS_FV_FOFC=stepstart (the step-start first-order flux correction of the
# same branch) is not ported either; only AthenaPK's correction exists here.
if os.environ.get("CGOLS_FV_FOFC", "athenapk") != "athenapk":
    raise ValueError(
        f"CGOLS_FV_FOFC={os.environ['CGOLS_FV_FOFC']}: the step-start flux correction of "
        "branch fv-cooling-hllce is not ported (port/PORT_SPEC.md, section 3); this "
        "driver runs AthenaPK's first-order flux correction only (unset CGOLS_FV_FOFC)."
    )
# CGOLS_IC_SEED (seed-scatter runs): multiply the t = 0 density and pressure by
# the same factor 1 + CGOLS_IC_NOISE * N(0, 1) per cell (temperature unchanged),
# seeded, so repeated runs differ only in a tiny perturbation and their spread
# measures the trajectory noise of the chaotic late phase. Unset = no noise.
IC_SEED = os.environ.get("CGOLS_IC_SEED", "")
IC_NOISE = float(os.environ.get("CGOLS_IC_NOISE", "1e-3"))

# The own-speed shear waves exist in the finite-difference hydro flux only (see PP_SHEAR).
if PP_SHEAR == "own" and (SOLVER != "fd" or MHD):
    raise ValueError("CGOLS_PP_SHEAR=own requires CGOLS_SOLVER=fd and CGOLS_MHD=0")

# CGOLS_FV_RECON (fv only): the VL2 corrector's reconstruction, plm (default,
# AthenaPK's van Leer PLM) or ppm (AthenaPK's PPM with the Colella-Sekora
# extremum limiter, 3 ghost cells). The predictor stays donor cell and the
# time stepping second order either way. Known limitation of ppm (as on the
# old main): next to a strong jump a face state can overshoot to a negative
# density and pressure, and its flux is kept if it is finite (hllc: both
# negative, hlle: one is enough) and both cells stay positive. Only the
# HLLC_EINFELDT solver, which this driver does not offer, is free of it, and
# only natively (port/PORT_SPEC.md D13). ppm needs CGOLS_RIEMANN=hllc: with
# hlle the library runs the native stages (slower, twice the memory), as the
# compiled kernel would differ from them at such faces.
FV_RECON = os.environ.get("CGOLS_FV_RECON", "plm")
if FV_RECON not in ("plm", "ppm"):
    raise ValueError(f"CGOLS_FV_RECON must be 'plm' or 'ppm', got {FV_RECON!r}")
if FV_RECON != "plm" and SOLVER != "fv":
    raise ValueError("CGOLS_FV_RECON=ppm requires CGOLS_SOLVER=fv")
if FV_RECON == "ppm" and RIEMANN != "hllc":
    raise ValueError(
        f"CGOLS_FV_RECON=ppm requires CGOLS_RIEMANN=hllc, got {RIEMANN!r}: the compiled PPM stage kernel equals the "
        "native stage with HLLC only, and the library runs every other solver on the slow native stages "
        "(port/PORT_SPEC.md D13)."
    )


def _fv_num_ghost_cells(split, num_cells, recon, requested="auto"):
    """The VL2 ghost layer for this grid and shard split.

    On a device mesh the padded helper data (``r``) and the VL2 Pallas stage
    (``shard_map``) are split along the GHOST-PADDED extent, so along every
    split axis ``cells + 2 g`` must divide by the shard count. Otherwise the
    run stops at startup (IndivisibleError placing ``r``), and even past that
    ``_vl2_pallas_supported`` would run the stages on the native backend
    (~2x the memory). The scheme needs ``g >= 2`` (PLM) or ``3`` (PPM); "auto" picks the
    smallest such ``g`` that also splits, so every run that already split
    cleanly (unsharded, FV-1024 at (1, 2, 2, 1): 1028 = 2 x 514) keeps the
    minimal layer and its byte-identical config. The extra cells are inert
    (boundary-filled, read by no interior stencil). At 2048 over (1, 8, 4, 1),
    2048 + 2 x 2 = 4 x 513 does not split 8 ways but 2048 + 2 x 4 = 8 x 257
    does - the padded layout the FD scheme (4 ghost cells) already uses.
    """
    minimum = 3 if recon == "ppm" else 2
    splits = [(split[axis + 1], num_cells[axis]) for axis in range(3) if split[axis + 1] > 1]
    if requested == "auto":
        g = minimum
        while any((cells + 2 * g) % shards for shards, cells in splits):
            g += 1
        return g
    g = int(requested)
    if g < minimum:
        raise SystemExit(
            f"CGOLS_FV_GHOST_CELLS={g}: CGOLS_FV_RECON={recon} needs at least {minimum}."
        )
    for shards, cells in splits:
        if (cells + 2 * g) % shards:
            raise SystemExit(
                f"CGOLS_FV_GHOST_CELLS={g}: the ghost-padded extent {cells + 2 * g} "
                f"does not split into {shards} shards (the padded helper data and "
                "the sharded VL2 Pallas stage need it). Use CGOLS_FV_GHOST_CELLS=auto."
            )
    return g


# CGOLS_FV_GHOST_CELLS (fv only): "auto" (default, see _fv_num_ghost_cells) or
# an explicit count. Only a count above the scheme's minimum enters the config,
# so every run that needs no extra layer keeps its byte-identical config.
FV_MIN_GHOST_CELLS = 3 if FV_RECON == "ppm" else 2
FV_NUM_GHOST_CELLS = (
    _fv_num_ghost_cells(
        SHARD_SPLIT,
        (RESOLUTION, RESOLUTION, 2 * RESOLUTION),
        FV_RECON,
        os.environ.get("CGOLS_FV_GHOST_CELLS", "auto"),
    )
    if SOLVER == "fv"
    else None
)
if SOLVER == "fv" and FV_NUM_GHOST_CELLS != FV_MIN_GHOST_CELLS:
    rprint(
        f"[fv] {FV_NUM_GHOST_CELLS} ghost cells (scheme minimum {FV_MIN_GHOST_CELLS}; "
        f"CGOLS_FV_GHOST_CELLS={os.environ.get('CGOLS_FV_GHOST_CELLS', 'auto')}, "
        f"split {SHARD_SPLIT})"
    )


def _ic_state_path():
    """Path to the saved initial primitive state (IC_TAG-suffixed)."""
    return _data_initial(f"cgols_initial_state{IC_TAG}.npy")


def _ic_potential_path():
    """Path to the saved external gravitational potential (IC_TAG-suffixed)."""
    return _data_initial(f"cgols_initial_potential{IC_TAG}.npy")


# ---------------------------------------------------------------------------
# Code units
# ---------------------------------------------------------------------------
# code_time is derived automatically by CodeUnits as code_length / code_velocity.
code_length = 1 * u.kiloparsec
code_mass = 1e6 * u.M_sun
code_velocity = 100 * u.km / u.s
code_units = CodeUnits(code_length, code_mass, code_velocity)


# ---------------------------------------------------------------------------
# Physical constants
# ---------------------------------------------------------------------------
G = const.G
k_B = const.k_B
m_p = const.m_p

# --- Stellar disk + disk gas ---
M_disk = 1e10 * u.M_sun
R_disk = 0.8 * u.kiloparsec
z_disk = 0.15 * u.kiloparsec
R_trunc = 4.5 * u.kiloparsec

R_gas = 1.6 * u.kiloparsec  # = 2 * R_disk
M_gas = 2.5e9 * u.M_sun
T_disk = 1e4 * u.Kelvin

# --- Dark-matter halo + halo gas ---
M_halo = 5e10 * u.M_sun
R_vir = 53 * u.kiloparsec
c = 10  # NFW concentration
R_halo = R_vir / c

rho_0h = 3e3 * u.M_sun / u.kiloparsec**3
T_halo = 1e6 * u.Kelvin  # at r = 100 kpc

mu = 0.6
gamma = 5 / 3

# Code-units-to-Kelvin factor for temperature: T = (P / rho) * T_factor, where
# P / rho is in code_velocity^2. Computing it as a single well-scaled constant
# (~7e5 K) avoids single precision: the individual code-unit constants k_B_code
# (~7e-70) and m_p_code (~8e-64) both underflow to 0.0 in float32, which turns
# T = P * mu * m_p_code / (rho * k_B_code) into 0/0 = NaN. Their ratio does not.
T_factor = (mu * m_p / k_B * code_units.code_velocity**2).to(u.K).value


def physical_temperature(T_mu):
    """Physical T [K] from a ``P / rho * T_factor`` temperature (taken at mu = 0.6).

    Under ki02gf12 the state carries T / mu(T), so the mu = 0.6 temperature of the
    frames and states is ~2x too low in neutral gas; convert it for every figure
    and cut. Other curves keep mu = 0.6 and pass through unchanged. Host-side.
    """
    if not KI02:
        return T_mu
    return ki02_gf12_temperature(np.asarray(T_mu, dtype=np.float64) / mu).astype(np.float32)


def _kelvin_to_code_temperature(T_K):
    """Convert a temperature in Kelvin to the cooling module's rescaled units.

    The cooling module works in ``T~ = T k_B / m_p`` (code_energy / code_mass),
    NOT in Kelvin and not in this file's ``P / rho`` code temperature - the two
    differ by mu, i.e. ``T[K] = T~ * T_factor / mu``. 10^4 K comes out as
    ~8.3e-3, so passing a literal 1e4 to ``CoolingParams.floor_temperature``
    would put the floor at ~1.2e10 K and silently disable cooling everywhere.
    Done via astropy so the conversion is auditable rather than a magic number.
    """
    return float(
        (T_K * u.K * k_B / m_p).to(code_units.code_energy / code_units.code_mass).value
    )


_CHEMISTRY_SETUP = None


def chemistry_setup():
    """The chemistry of this run (cgols_chemistry.ChemistrySetup), built once.

    Units: a species of the state is a number density in units of the code
    density over the proton mass, so the species of a cell add up to its
    density when weighted with their masses in proton masses; ``P / n`` in code
    units times ``m_p code_velocity^2 / k_B`` (= T_factor / mu) is the
    temperature in Kelvin.
    """
    global _CHEMISTRY_SETUP
    if _CHEMISTRY_SETUP is None:
        import cgols_chemistry

        _CHEMISTRY_SETUP = cgols_chemistry.build_chemistry(
            CHEM_NETWORK,
            CHEM_KROME_DATA,
            number_density_unit_cgs=(code_units.code_density / m_p).to(u.cm**-3).value,
            temperature_unit_kelvin=T_factor / mu,
            time_unit_seconds=(1 * code_units.code_time).to(u.s).value,
            adiabatic_index=gamma,
            solver=CHEM_SOLVER,
            relative_tolerance=CHEM_RTOL,
            absolute_tolerance=CHEM_ATOL,
            cosmic_ray_rate=CHEM_CR_RATE,
            draine_field=CHEM_DRAINE,
            step_target=(CHEM_STEP_MYR * u.Myr).to(code_units.code_time).value,
            cooling_courant=CHEM_COOLING_COURANT,
            free_free=CHEM_FREE_FREE,
            first_step_fraction=CHEM_FIRST_STEP,
            radiation_field_per_cell=CHEM_FUV,
            radiation_attenuation={
                "none": FUV_ATTENUATION_NONE,
                "slab": FUV_ATTENUATION_SLAB,
                "jeans": FUV_ATTENUATION_LOCAL_JEANS,
                "los": FUV_ATTENUATION_LINE_OF_SIGHT,
            }[FUV_ATTENUATION],
            radiation_disk_source=FUV_DISK,
            elements=CHEM_ELEMENTS,
            count_unfinished_cells=CHEM_COUNT_UNFINISHED,
            dust_heating_neutral_only=CHEM_DUST_HEATING_NEUTRAL,
        )
        if CHEM_FUV:
            # The sources of model B's FUV field, with the dust opacity per
            # unit mass of this run's own composition.
            _CHEMISTRY_SETUP = _CHEMISTRY_SETUP._replace(
                params=_CHEMISTRY_SETUP.params._replace(
                    fuv_source_params=build_fuv_source_params(
                        mass_per_hydrogen=_CHEMISTRY_SETUP.mass_per_hydrogen
                    )
                )
            )
    return _CHEMISTRY_SETUP


def chemistry_equilibrium_table():
    """The equilibrium table of this run's network (cached next to the ICs)."""
    import cgols_chemistry

    setup = chemistry_setup()
    return cgols_chemistry.equilibrium_table(
        setup,
        cache_path=_data_initial(f"cgols_chem_equilibrium_{setup.equilibrium_key[:12]}.npz"),
        verbose=rprint,
    )


# Cooling-curve parameters in code units (the published Eq. A4 coefficients plus
# the two log10 unit shifts). Cheap to build, so do it unconditionally.
_CIE_COOLING_PARAMS = cie_parabolic_cooling(code_units)

# Composition of the ki02gf12 tables. The builder bakes X, Z into the code-unit
# Lambda, so CoolingParams must get the very same values (and no mu override).
_KI02_X, _KI02_Z = 0.76, 0.02


def _ki02_setup():
    """The ki02gf12 tables in code units (PR #8 builder), or None."""
    if not KI02:
        return None
    # The table top is raised from T1 = 1e9 K (T ~ 6e8 K, above which the
    # piecewise power law returns zero cooling) to 1e10 K, past the hottest
    # wind gas; above GF12's 1e8 K the curve is the builder's log-log
    # extrapolation.
    return ki02_gf12_cooling(
        code_units,
        hydrogen_mass_fraction=_KI02_X,
        metal_mass_fraction=_KI02_Z,
        log10_T1_max=10.0,
    )


_KI02_SETUP = _ki02_setup()


def build_fuv_source_params(mass_per_hydrogen=None):
    """The distance-diluted FUV field of the central starburst (CGOLS_FUV).

    ``mass_per_hydrogen``: the mass of the gas per hydrogen nucleus in proton
    masses, which turns the dust cross section per H into an opacity per unit
    mass; the TIGRESS composition of the cooling curve by default, the
    composition of the network in a chemistry run.
    """
    if mass_per_hydrogen is None:
        mass_per_hydrogen = TIGRESS_MU_H
    myr_to_code = (1 * u.Myr).to(code_units.code_time).value
    # A(t) = L_FUV / (4 pi J_0) = SFR / Sigma_SFR,0, an area.
    sfr_to_area = (
        (1 * u.M_sun / u.yr) / (FUV_SIGMA_SFR0 * u.M_sun / u.yr / u.kpc**2)
    ).to(code_units.code_length**2).value
    if FUV_SFR is not None:
        times_myr, sfr = [0.0], [float(FUV_SFR)]
    else:
        # The feedback schedule's SFR (build_cgols_wind_params), floored.
        onset_myr = 5.0 if STEP_ONSET else 6.0
        times_myr = [0.0, 5.0, onset_myr, 10.0, 40.0, 45.0]
        sfr = [max(x, FUV_SFR_FLOOR) for x in (0.0, 0.0, 5.0, 20.0, 20.0, 5.0)]
    # The box centre (build_config: a 10 x 10 x 20 kpc box), i.e. the centre
    # of the 300 pc injection sphere.
    centre = [
        (size / 2).to(code_units.code_length).value
        for size in (10 * u.kpc, 10 * u.kpc, 20 * u.kpc)
    ]
    return FUVSourceParams(
        source_positions=jnp.array([centre]),
        source_weights=jnp.ones((1,)),
        softening_length=(FUV_SOFTENING_PC * u.pc).to(code_units.code_length).value,
        luminosity_times=jnp.array(times_myr) * myr_to_code,
        luminosity_values=jnp.array(sfr) * sfr_to_area,
        background=0.0024,
        # kappa = sigma_d per H / (rho / n_H) of the TIGRESS composition.
        dust_opacity=(
            FUV_SIGMA_DUST * u.cm**2 / (mass_per_hydrogen * const.m_p)
        ).to(code_units.code_length**2 / code_units.code_mass).value,
        # Neutral gas: mu = TIGRESS_MU_H / TIGRESS_X_PART.
        jeans_sound_speed_squared_cap=(
            const.k_B * FUV_JEANS_TCAP * u.K * TIGRESS_X_PART / (TIGRESS_MU_H * const.m_p)
        ).to(code_units.code_velocity**2).value,
        gravitational_constant=const.G.to(
            code_units.code_length**3 / (code_units.code_mass * code_units.code_time**2)
        ).value,
        # Sigma_SFR / Sigma_SFR,0 = A Sigma^N / Sigma_SFR,0; the code surface
        # density unit, 1e6 Msun / kpc^2, is exactly 1 Msun / pc^2.
        disk_sfr_coefficient=FUV_KS_A / FUV_SIGMA_SFR0,
        disk_sfr_index=FUV_KS_N,
        **(
            build_fuv_los_tau_table(mass_per_hydrogen=mass_per_hydrogen)
            if FUV_ATTENUATION == "los"
            else {}
        ),
    )


def _ki02_curve_config():
    """The CoolingCurveConfig of the ki02gf12 curve."""
    return CoolingCurveConfig(
        cooling_curve_type=PIECEWISE_POWER_LAW,
        density_convention=ELECTRON_HYDROGEN_DENSITY,
        uniform_log_tables=COOLING_TABLE_LOOKUP == "direct",
    )


def _with_tabulated_cooling(cooling_params):
    """Add the tables of CGOLS_COOLING_METHOD=tabulated to the ki02gf12 params.

    The rows span psi = heating rate / (prefactor * density) for FUV fields
    J / J_0 from 1e-4 (below the metagalactic 0.0024) to 1e5 and densities
    from 1e-8 to 1e7 code units - far beyond what any run reaches.
    """
    mu, mu_e, mu_H = get_effective_molecular_weights(_KI02_X, _KI02_Z, 0.0)
    prefactor = float(mu / (mu_e * mu_H))
    heating_rate = float(cooling_params.heating_rate)
    return cooling_params._replace(
        tabulated_cooling=tabulated_cooling_from_curve(
            _ki02_curve_config(),
            cooling_params,
            psi_minimum=heating_rate * 1e-4 / (prefactor * 1e7),
            psi_maximum=heating_rate * 1e5 / (prefactor * 1e-8),
            num_psi=COOLING_TAB_PSI,
            refinement=COOLING_TAB_REFINE,
        )
    )


def _cooling_params_kwargs():
    """The ``cooling_params=`` kwarg for SimulationParams, or {} when adiabatic.

    Kept as a conditional kwarg so the adiabatic run's params are byte-identical
    to what they were before cooling existed.
    """
    if not COOLING:
        return {}
    if KI02:
        cooling_params = CoolingParams(
            hydrogen_mass_fraction=_KI02_X,
            metal_mass_fraction=_KI02_Z,
            floor_temperature=_KI02_SETUP.floor_temperature,
            max_thermal_energy_fraction=COOLING_DT_FRACTION,
            # Gamma_0 per H; the FUV field (or the uniform heat ratio)
            # multiplies it.
            heating_rate=_KI02_SETUP.heating_rate * (1.0 if FUV else HEAT_RATIO),
            heating_log10_T_table=_KI02_SETUP.heating_log10_T_table,
            heating_factor_table=_KI02_SETUP.heating_factor_table,
            fuv_source_params=build_fuv_source_params() if FUV else FUVSourceParams(),
            cooling_curve_params=_KI02_SETUP.cooling_curve_params,
        )
        if COOLING_METHOD == "tabulated":
            cooling_params = _with_tabulated_cooling(cooling_params)
        return dict(cooling_params=cooling_params)
    return dict(
        cooling_params=CoolingParams(
            hydrogen_mass_fraction=0.76,
            metal_mass_fraction=0.02,
            # Pin mu = 0.6 as the paper prescribes ("we take mu = 0.6
            # throughout the calculation"); X, Z alone would give 0.590, a 3.4%
            # error in the cooling rate and an inconsistency with T_factor and
            # every diagnostic in this file.
            mean_molecular_weight=mu,
            floor_temperature=_kelvin_to_code_temperature(COOLING_FLOOR_K),
            max_thermal_energy_fraction=COOLING_DT_FRACTION,
            cooling_curve_params=_CIE_COOLING_PARAMS,
        )
    )


# ---------------------------------------------------------------------------
# CGOLS central starburst wind (Chevalier & Clegg 1985 feedback)
# ---------------------------------------------------------------------------
# Schneider & Robertson 2018, Section 2: mass and thermal energy are injected
# at uniform volumetric rates into a 300 pc sphere at the galaxy center, with
#   Mdot = beta * SFR              and   Edot = alpha * 3e41 erg/s * SFR.
# Low state (SFR = 5 Msun/yr, beta = 0.3, alpha = 1.0):
#   Mdot = 1.5 Msun/yr, Edot = 1.5e42 erg/s.
# High state (SFR = 20 Msun/yr, beta = 0.6, alpha = 0.9):
#   Mdot = 12 Msun/yr,  Edot = 5.4e42 erg/s.
# Schedule: no feedback for the first 5 Myr (equilibration), then the low
# state, a 5 Myr linear ramp up, 30 Myr in the high state, a 5 Myr ramp back
# down, and the low state for the remaining 30 Myr (75 Myr total).
def _disk_ic_temperature():
    """The mu = 0.6 temperature [K] that sets the thermal support of the disk IC.

    The paper's 1e4 K disk for the adiabatic and CIE runs; a given T / mu for
    the runs whose cooling reaches below 1e4 K (ki02gf12, chemistry), where the
    paper's disk is far from thermal balance.
    """
    if KI02:
        return KI02_DISK_T_OVER_MU * mu
    if CHEMISTRY:
        return CHEM_DISK_T_OVER_MU * mu
    return T_disk.to(u.K).value


def circular_angular_velocity(R):
    """Mid-plane circular angular velocity of the static potential, code units.

    Omega = v_c / R with v_c^2 = R dPhi/dR of the Miyamoto-Nagai disk plus the
    NFW halo at z = 0 (analytic derivatives, host-side floats). Used to let the
    clusters co-rotate (CGOLS_CLUSTER_COROTATE=1).
    """
    R = max(float(R), 1e-6)
    disk_ab = R_disk_code + z_disk_code
    dphi_disk = G_code * M_disk_code * R / (R**2 + disk_ab**2) ** 1.5
    f_c = math.log(1 + c) - c / (1 + c)
    dphi_halo = G_code * M_halo_code / f_c * (
        math.log(1 + R / R_halo_code) / R**2 - 1.0 / (R * (R_halo_code + R))
    )
    return math.sqrt(R * (dphi_disk + dphi_halo)) / R


_CLUSTER_PARAMS_CACHE = {}


def cluster_radial_scale_pc():
    """Scale length of the exponential cluster surface density, pc.

    CGOLS_CLUSTER_RSCALE_PC, or for "ks" the Kennicutt-Schmidt scale of the IC
    gas disk: Sigma_SFR ~ Sigma_gas^n with Sigma_gas ~ exp(-R / R_gas) is
    exp(-n R / R_gas), i.e. R_gas / n (1.6 kpc / 1.4 = 1.14 kpc; the IC's
    outer cut-off only acts beyond R_trunc = 4.5 kpc).
    """
    if CLUSTER_RSCALE_PC is not None:
        return CLUSTER_RSCALE_PC
    return R_gas.to(u.pc).value / CLUSTER_KS_INDEX


def build_cgols_cluster_params():
    """Draw the model-C clusters (CGOLS_CLUSTER_* knobs), code units.

    Drawn once per process and cached. The full schedule - every occupant of
    every slot - is printed to the run log and written next to the frames
    (SNAPSHOTS_DIR/clusters.npz + clusters.txt), so a run's cluster positions
    can always be recovered, whichever placement produced them.
    """
    if "params" in _CLUSTER_PARAMS_CACHE:
        return _CLUSTER_PARAMS_CACHE["params"]

    pc = (1 * u.pc).to(code_units.code_length).value
    myr = (1 * u.Myr).to(code_units.code_time).value
    settings = ClusterPlacementSettings(
        num_clusters=NUM_CLUSTERS,
        cluster_radius=CLUSTER_RADIUS_PC * pc,
        start_time=CLUSTER_START_MYR * myr,
        lifetime=CLUSTER_LIFETIME_MYR * myr,
        end_time=TOTAL_TIME.to(u.Myr).value * myr,
        redraw=CLUSTER_REDRAW,
        radial_profile=CLUSTER_RADIAL,
        radial_scale_length=cluster_radial_scale_pc() * pc,
        max_radius=CLUSTER_RMAX_PC * pc,
        vertical_profile=CLUSTER_VERTICAL,
        vertical_scale_height=CLUSTER_ZSCALE_PC * pc,
        max_height=CLUSTER_ZMAX_PC * pc,
        min_separation=CLUSTER_MIN_SEP_PC * pc,
        mass_function=(MASS_EQUAL if CLUSTER_MASS_FUNCTION == "equal" else MASS_POWER_LAW),
        seed=CLUSTER_SEED,
    )

    clusters = None
    placement = CLUSTER_PLACEMENT
    if placement == "cholla":
        clusters = cholla_cluster_schedule(
            settings,
            angular_velocity=circular_angular_velocity if CLUSTER_COROTATE else None,
        )
        if clusters is None:
            rprint(
                "WARNING: CGOLS_CLUSTER_PLACEMENT=cholla needs glibc's rand(), which "
                "this C library does not provide - falling back to the numpy draw "
                f"(CGOLS_CLUSTER_SEED={CLUSTER_SEED}) from the same distributions."
            )
            placement = "random"
    if clusters is None:
        clusters = draw_cluster_schedule(
            settings,
            angular_velocity=circular_angular_velocity if CLUSTER_COROTATE else None,
        )

    summary = (
        f"Model-C clusters (preset {CLUSTER_PRESET}, {placement} placement, "
        f"momentum {CLUSTER_MOMENTUM}"
        f"{', co-rotating' if CLUSTER_COROTATE else ''}): {NUM_CLUSTERS} x "
        f"R = {CLUSTER_RADIUS_PC:.4g} pc, {CLUSTER_RADIAL}"
        f"{f' (scale {cluster_radial_scale_pc():.4g} pc)' if CLUSTER_RADIAL == 'exponential' else ''}"
        f" in R < {CLUSTER_RMAX_PC:.4g} pc, "
        f"{CLUSTER_VERTICAL} in |z| <= {CLUSTER_ZMAX_PC:.4g} pc, {CLUSTER_REDRAW} re-draws "
        f"every {CLUSTER_LIFETIME_MYR:.4g} Myr from {CLUSTER_START_MYR:.4g} Myr, "
        f"overlap {CLUSTER_OVERLAP}, kernel {CLUSTER_KERNEL}"
        + (
            f" ({cluster_box_cells(CLUSTER_RADIUS_PC, 10_000.0 / RESOLUTION)}^3-cell cubes)"
            if CLUSTER_KERNEL == "local"
            else ""
        )
    )
    table = cluster_table(clusters)
    rprint(summary)
    # A cell is weighted if its centre is within R + dx / 2 of the cluster; the
    # farthest a point can be from every cell centre is sqrt(3) / 2 dx.
    if CLUSTER_RADIUS_PC < (3**0.5 - 1) / 2 * 10_000.0 / RESOLUTION:
        rprint(
            f"WARNING: R = {CLUSTER_RADIUS_PC:.4g} pc is below 0.37 dx "
            f"(dx = {10_000.0 / RESOLUTION:.4g} pc): clusters that fall between "
            "the cell centres inject nothing, so the total rates are not reached."
        )
    rprint("  (code units: kpc, rad, kpc/(100 km/s); birth in code time)")
    rprint(table)
    if RANK0:
        out_dir = _here(SNAPSHOTS_DIR)
        os.makedirs(out_dir, exist_ok=True)
        np.savez(
            os.path.join(out_dir, "clusters.npz"),
            placement=placement,
            **{k: np.asarray(v) for k, v in clusters._asdict().items()},
        )
        with open(os.path.join(out_dir, "clusters.txt"), "w") as f:
            f.write(summary + "\n" + table + "\n")

    _CLUSTER_PARAMS_CACHE["params"] = clusters
    return clusters


def build_cgols_smooth_disk_params(num_knots=4001):
    """The smooth-disk limit of model C (CGOLS_FEEDBACK=smooth), code units.

    Tables of the surface density Sigma(R) and the vertical profile h(z) the
    model-C cluster centres are drawn from (exponential: dN/dR ~ R exp(-R /
    R_s), i.e. Sigma ~ exp(-R / R_s); uniform_area: Sigma constant), each up
    to its cut-off, and of the circular velocity v_c(R) of the static
    potential for co-rotating ejecta (zero with CGOLS_CLUSTER_COROTATE=0).
    """
    pc = (1 * u.pc).to(code_units.code_length).value
    max_radius = CLUSTER_RMAX_PC * pc
    max_height = CLUSTER_ZMAX_PC * pc
    radii = np.linspace(0.0, max_radius, num_knots)
    heights = np.linspace(-max_height, max_height, num_knots)

    if CLUSTER_RADIAL == "exponential":
        surface_density = np.exp(-radii / (cluster_radial_scale_pc() * pc))
    else:
        surface_density = np.ones_like(radii)
    scale_height = CLUSTER_ZSCALE_PC * pc
    if CLUSTER_VERTICAL == "gaussian":
        vertical = np.exp(-0.5 * (heights / scale_height) ** 2)
    elif CLUSTER_VERTICAL == "exponential":
        vertical = np.exp(-np.abs(heights) / scale_height)
    else:
        vertical = np.ones_like(heights)
    circular_velocity = np.array(
        [circular_angular_velocity(R) * R if CLUSTER_COROTATE else 0.0 for R in radii]
    )

    rprint(
        f"Model-C smooth-disk limit (preset {CLUSTER_PRESET}, momentum {CLUSTER_MOMENTUM}"
        f"{', co-rotating' if CLUSTER_COROTATE else ''}): Sigma {CLUSTER_RADIAL}"
        f"{f' (scale {cluster_radial_scale_pc():.4g} pc)' if CLUSTER_RADIAL == 'exponential' else ''}"
        f" in R < {CLUSTER_RMAX_PC:.4g} pc, h(z) {CLUSTER_VERTICAL}"
        f"{f' (scale {CLUSTER_ZSCALE_PC:.4g} pc)' if CLUSTER_VERTICAL != 'uniform' else ''}"
        f" in |z| <= {CLUSTER_ZMAX_PC:.4g} pc"
    )
    return CGOLSSmoothDiskParams(
        radii=jnp.asarray(radii),
        surface_density=jnp.asarray(surface_density),
        circular_velocity=jnp.asarray(circular_velocity),
        heights=jnp.asarray(heights),
        vertical_profile=jnp.asarray(vertical),
    )


def build_cgols_wind_params():
    mdot_to_code = lambda x: (x * u.M_sun / u.yr).to(
        code_units.code_mass / code_units.code_time
    ).value
    edot_to_code = lambda x: (x * u.erg / u.s).to(
        code_units.code_energy / code_units.code_time
    ).value
    myr_to_code = (1 * u.Myr).to(code_units.code_time).value

    mdot_low, mdot_high = mdot_to_code(1.5), mdot_to_code(12.0)
    edot_low, edot_high = edot_to_code(1.5e42), edot_to_code(5.4e42)

    # Feedback onset. Default is the paper-faithful step into the low state at
    # 5 Myr (duplicate 5 Myr knot, so jnp.interp jumps 0 -> low there);
    # CGOLS_STEP_ONSET=0 softens it to a 1 Myr linear ramp (5 -> 6 Myr). All
    # other transitions are the paper's 5 Myr linear ramps via interpolation
    # either way.
    onset_myr = 5.0 if STEP_ONSET else 6.0
    knot_times_myr = jnp.array([0.0, 5.0, onset_myr, 10.0, 40.0, 45.0])
    # Model C shares the very same schedule among its clusters; the central
    # path is built exactly as before (no clusters field), so A/B stay
    # bit-identical.
    cluster_kwargs = dict(clusters=build_cgols_cluster_params()) if CLUSTERS else {}
    if SMOOTH:
        cluster_kwargs = dict(smooth_disk=build_cgols_smooth_disk_params())
    return CGOLSWindParams(
        **cluster_kwargs,
        # The paper's 300 pc gain region.
        injection_radius=(INJ_RAD * u.pc).to(code_units.code_length).value,
        schedule_times=knot_times_myr * myr_to_code,
        schedule_mass_rates=jnp.array(
            [0.0, 0.0, mdot_low, mdot_high, mdot_high, mdot_low]
        ),
        schedule_energy_rates=jnp.array(
            [0.0, 0.0, edot_low, edot_high, edot_high, edot_low]
        ),
    )


# ---------------------------------------------------------------------------
# Gravitational potentials
# ---------------------------------------------------------------------------
M_disk_code = M_disk.to(code_units.code_mass).value
R_disk_code = R_disk.to(code_units.code_length).value
z_disk_code = z_disk.to(code_units.code_length).value
G_code = G.to(
    code_units.code_length**3 / (code_units.code_mass * code_units.code_time**2)
).value

M_halo_code = M_halo.to(code_units.code_mass).value
R_halo_code = R_halo.to(code_units.code_length).value


def Phi_disk_function(r, z):
    """Miyamoto-Nagai disk gravitational potential.

    Parameters
    ----------
    r : Cylindrical radius in code units.
    z : Vertical coordinate in code units.
    """
    return -(G_code * M_disk_code) / jnp.sqrt(
        r**2 + (R_disk_code + jnp.sqrt(z**2 + z_disk_code**2)) ** 2
    )


def Phi_halo_function(r):
    """NFW dark-matter halo gravitational potential.

    Parameters
    ----------
    r : Spherical radius in code units.
    """
    return (
        -(G_code * M_halo_code)
        / (r * (jnp.log(1 + c) - c / (1 + c)))
        * jnp.log(1 + r / R_halo_code)
    )


def _ic_gas_density_rz(R, z):
    """Unsmoothed analytic initial gas density (code units) on an (R, z) grid.

    The disk and halo of build_initial_conditions before the grid smoothing:
    the isothermal disk of surface density Sigma(R) in the external potential
    plus the adiabatic hydrostatic halo. Resolution-independent, so the FUV
    optical depth built from it is the same at every CGOLS_DIM.
    """
    Rg, Zg = jnp.meshgrid(jnp.asarray(R), jnp.asarray(z), indexing="ij")
    r_sph = jnp.maximum(jnp.sqrt(Rg**2 + Zg**2), 1e-3)
    phi = Phi_disk_function(Rg, Zg) + Phi_halo_function(r_sph)
    phi_mid = Phi_disk_function(Rg[:, :1], 0.0) + Phi_halo_function(jnp.maximum(Rg[:, :1], 1e-3))
    k_B_code = k_B.to(code_units.code_energy / u.K).value
    m_p_code = m_p.to(code_units.code_mass).value
    T_disk_code = _disk_ic_temperature()
    c2_disk = k_B_code * T_disk_code / (mu * m_p_code)
    M_gas_code = M_gas.to(code_units.code_mass).value
    R_gas_code = R_gas.to(code_units.code_length).value
    R_trunc_code = R_trunc.to(code_units.code_length).value
    delta = (0.15 * u.kiloparsec).to(code_units.code_length).value
    cutoff = jnp.where(Rg < R_trunc_code, 1.0, jnp.exp(-((Rg - R_trunc_code) / delta) ** 2))
    sigma = M_gas_code / (2 * jnp.pi * R_gas_code**2) * jnp.exp(-Rg / R_gas_code) * cutoff
    shape = jnp.exp(-(phi - phi_mid) / c2_disk)
    # fixed_order_sum, here and in build_fuv_los_tau_table: a restarted leg builds the
    # optical depth again, and jnp.sum gives one of two results per process on a GPU.
    rho_disk = sigma[:, :1] * shape / (fixed_order_sum(shape) * (z[1] - z[0]))
    c2_halo = k_B_code * T_halo.to(u.K).value / (mu * m_p_code)
    r_ref = (100 * u.kiloparsec).to(code_units.code_length).value
    phi_0h = Phi_disk_function(0, r_ref) + Phi_halo_function(r_ref)
    bracket = 1 - (gamma - 1) * (Phi_disk_function(0, r_sph) + Phi_halo_function(r_sph) - phi_0h) / c2_halo
    rho_halo = rho_0h.to(code_units.code_density).value * jnp.maximum(bracket, 0.0) ** (1 / (gamma - 1))
    return rho_disk + rho_halo


def build_fuv_los_tau_table(spacing=0.02, n_samples=800, mass_per_hydrogen=None):
    """FUVSourceParams fields of the starburst's line-of-sight optical depth.

    tau(R, z) = kappa * int rho dl along the straight ray from the box centre,
    starting at the source radius r_s (the starburst region, taken as cleared
    by its own feedback), through the analytic initial gas (_ic_gas_density_rz,
    on a 10 pc grid). Static: the disk barely moves radially, and the ionised
    wind gas that does move has no photoelectric heating.
    """
    if mass_per_hydrogen is None:
        mass_per_hydrogen = TIGRESS_MU_H
    kappa = (FUV_SIGMA_DUST * u.cm**2 / (mass_per_hydrogen * const.m_p)).to(
        code_units.code_length**2 / code_units.code_mass
    ).value
    r_s = (FUV_SOFTENING_PC * u.pc).to(code_units.code_length).value
    fine = 0.01
    R_f = jnp.arange(0.0, 7.3, fine)
    z_f = jnp.arange(-10.2, 10.2 + fine / 2, fine)
    rho = _ic_gas_density_rz(R_f, z_f)

    def sample(Rq, zq):
        fi = jnp.clip(Rq / fine, 0, R_f.size - 1.001)
        fj = jnp.clip((zq - z_f[0]) / fine, 0, z_f.size - 1.001)
        i0, j0 = jnp.floor(fi).astype(jnp.int32), jnp.floor(fj).astype(jnp.int32)
        wi, wj = fi - i0, fj - j0
        return ((1 - wi) * (1 - wj) * rho[i0, j0] + wi * (1 - wj) * rho[i0 + 1, j0]
                + (1 - wi) * wj * rho[i0, j0 + 1] + wi * wj * rho[i0 + 1, j0 + 1])

    R_t = jnp.arange(0.0, 7.2 + spacing / 2, spacing)
    z_t = jnp.arange(-10.1, 10.1 + spacing / 2, spacing)
    t = (jnp.arange(n_samples) + 0.5) / n_samples

    @jax.jit
    def row(Ri):
        d = jnp.sqrt(Ri**2 + z_t**2)                       # (nz,)
        length = jnp.maximum(d - r_s, 0.0)
        s = r_s + length[:, None] * t[None, :]             # (nz, n)
        dd = jnp.maximum(d, 1e-9)[:, None]
        mean_rho = fixed_order_sum(sample(Ri * s / dd, z_t[:, None] * s / dd))[:, 0] / n_samples
        return kappa * mean_rho * length

    tau = jnp.stack([row(Ri) for Ri in R_t])
    return dict(
        los_tau_table=tau,
        los_r_spacing=float(spacing),
        los_z_min=float(z_t[0]),
        los_z_spacing=float(spacing),
    )


def vertical_hse_pressure(rho, Phi, dz_, P_top, P_bottom=None):
    """Pressure in discrete vertical HSE: integrate dP/dz = -rho dPhi/dz.

    Trapezoidal integration along each (x, y) column, inward from BOTH z
    boundaries to the midplane: the upper half from the top (P = P_top), the
    lower half from the bottom (P = P_bottom, default P_top). Returns a pressure
    consistent with the vertical force balance for the supplied density, so a
    (re)constructed IC does not ring vertically. (Matches the analytic
    isothermal solution to the discretisation error of the integrator.)

    Two-sided, not one sweep from the top: below the midplane a single sweep
    gets the halo pressure as (midplane pressure) - (a nearly equal sum), a
    cancellation of ~P_mid/P_halo ~ 3e3. In fp32 that left the lower half with
    ~2e-3 pressure errors (8% of max|v| of spurious halo rotation through the
    sqrt in v_phi), and even an exact sum amplified the 3e-7 rounding asymmetry
    of the smoothed density to 9e-4. Each half now only accumulates terms of
    one sign, and the two halves are mirror images to rounding.
    """
    if P_bottom is None:
        P_bottom = P_top
    dPhi_dz = jnp.gradient(Phi, dz_, axis=2)
    q = rho * dPhi_dz  # equals -dP/dz
    incr = 0.5 * (q[:, :, :-1] + q[:, :, 1:]) * dz_  # P[k] - P[k+1]
    mid = rho.shape[2] // 2
    upper = jnp.cumsum(incr[:, :, mid:][:, :, ::-1], axis=2)[:, :, ::-1]  # k = mid..nz-2
    lower = jnp.cumsum(-incr[:, :, : mid - 1], axis=2)  # k = 1..mid-1
    return jnp.concatenate(
        [P_bottom, P_bottom + lower, P_top + upper, P_top], axis=2
    )


def _gaussian_smooth_3d(field, sigma):
    """Separable 3D Gaussian filter with edge-replicate padding, native JAX.

    Three sequential 1D convolutions on the GPU (one per axis); no GPU-host
    round-trip. Numerically equivalent (within float rounding) to
    scipy.ndimage.gaussian_filter(..., mode="nearest", truncate=4.0) and uses
    the same 4*sigma kernel radius. Returns a field of the same shape as the
    input.
    """
    if sigma <= 0:
        return field
    radius = int(4.0 * sigma + 0.5)
    xs = jnp.arange(-radius, radius + 1, dtype=field.dtype)
    k1d = jnp.exp(-0.5 * (xs / sigma) ** 2)
    k1d = k1d / k1d.sum()

    for axis in range(field.ndim):
        pad = [(0, 0)] * field.ndim
        pad[axis] = (radius, radius)
        padded = jnp.pad(field, pad, mode="edge")[None, None]
        kshape = [1, 1, 1]
        kshape[axis] = 2 * radius + 1
        kernel = k1d.reshape(kshape)[None, None]
        field = jax.lax.conv_general_dilated(
            padded, kernel,
            window_strides=(1, 1, 1),
            padding="VALID",
            dimension_numbers=("NCDHW", "OIDHW", "NCDHW"),
        )[0, 0]
    return field


# ---------------------------------------------------------------------------
# Initial magnetic field (CGOLS_MHD=1)
# ---------------------------------------------------------------------------
# Observational motivation (M82; full notes in the cgols-mhd branch history):
#   * Geometry. SOFIA/HAWC+ 53 um polarimetry shows the field perpendicular to
#     the disk along the ~700 pc wide outflow, while at 154 um and in the radio
#     the field away from the nucleus is planar / spiral in the disk (Jones et
#     al. 2019, ApJL 870, L9; Adebahr et al. 2017, A&A 608, A29). Lopez-
#     Rodriguez et al. (2021, ApJ 914, 24) conclude the wind field is "frozen
#     into the ionized outflowing medium": the vertical field is carried by the
#     wind, not primordial. So the IC field is purely TOROIDAL in the disk and
#     the vertical wind field has to emerge - which is the test.
#   * Strength. Radio equipartition gives 98 uG in the core and ~17-25 uG in
#     the halo (Adebahr et al. 2013, A&A 555, A23; 2017); the DCF 0.3-1 mG of
#     Lopez-Rodriguez+21 belongs to a nucleus ~30x denser than the CGOLS disk
#     (Sigma_0 = 155 Msun/pc^2, for which Thompson et al. 2006's hydrostatic
#     equipartition gives ~75 uG). A constant midplane beta = 1 puts ~0.1 mG
#     in the smoothed IC core, the equipartition value, at the beta ~ 0.5-1
#     Lopez-Rodriguez+21 measure. The halo field is wind-carried, so the hot
#     halo starts unmagnetised (an optional uniform B_z, CGOLS_B0_UG, threads
#     it with open field lines instead).
#   * Simulations use the same menu: an azimuthal field at constant beta
#     (TIGRESS, Kim & Ostriker 2017: beta = 10; SILCC, Walch et al. 2015:
#     B ~ sqrt(rho)) or a uniform vertical field (Meliani et al. 2024, M82).

#: Lower bound on the gas pressure that the toroidal field leaves, as a fraction
#: of the HSE total pressure. Binds only for beta << 1 or in interpolation noise.
MIN_GAS_PRESSURE_FRACTION = 0.05

#: Inner taper radius of the toroidal field (kpc). A finite B_phi on the axis is
#: a line current with a 1/R hoop stress; B_phi ~ R inside this radius instead.
#: Small, so the starburst core keeps its field (one cell at CGOLS_DIM=128).
B_AXIS_TAPER_KPC = 0.1

#: The toroidal field is switched off smoothly between these radii (kpc), so the
#: vector potential is exactly flat near the box faces (the discrete curl of
#: the helper wraps around the box) and nothing threads the x/y boundaries.
B_OUTER_TAPER_KPC = (3.5, 4.5)


def _code_field_to_microgauss():
    """Factor from the code magnetic field (P_B = B^2 / 2) to microgauss.

    The solver uses Heaviside-Lorentz units, B_code = B_G / sqrt(4 pi P_code),
    with P_code the code pressure in cgs, so that B_code^2 / 2 = B_G^2 / 8 pi.
    """
    code_pressure_cgs = (1 * code_units.code_pressure).to(u.erg / u.cm**3).value
    return math.sqrt(4.0 * math.pi * code_pressure_cgs) * 1e6


def _magnetic_field_ics(config, x1, y1, P_total, disk_fraction):
    """The initial cell- and face-centred magnetic field (CGOLS_MHD=1).

    Toroidal part (geometry toroidal / mixed): an axisymmetric azimuthal field
    with midplane plasma beta CGOLS_B_BETA in the disk gas,
        B_phi^2 / 2 = f_disk P_tot / (1 + beta),
    where P_tot is the HSE pressure of the hydro IC and f_disk the disk mass
    fraction, so beta = P_gas / P_B wherever the gas is all disk once the
    caller takes P_B out of the gas pressure, and the halo stays field-free.
    It is tapered on the axis and beyond 3.5 kpc (see the constants above).
    A purely toroidal field exerts no vertical force, so with the total
    pressure unchanged the vertical HSE of the hydro IC holds exactly.

    The field comes from the vector potential A = A_z(R, z) z_hat, with
    A_z = -int_0^R B_phi dR', through the solver's own staggered sixth-order
    curl (setup_magnetic_fields_from_vector_potential), so div B vanishes to
    round-off under the discrete divergence that constrained transport
    preserves. The radial profile is read off the y = 0 row of the IC (the IC
    is axisymmetric by construction) and integrated with the trapezoid rule.

    Vertical part (geometry vertical / mixed): a uniform B_z of CGOLS_B0_UG,
    added to the faces directly (a uniform field has no periodic potential).

    Args:
        config: The simulation configuration.
        x1: The 1D x cell-centre axis (box centred, code units).
        y1: The 1D y cell-centre axis (box centred, code units).
        P_total: The HSE total pressure of the smoothed hydro IC.
        disk_fraction: The disk mass fraction of the smoothed gas density.

    Returns:
        (B_x, B_y, B_z, bx_face, by_face, bz_face) in code units.
    """
    num_x, num_y, num_z = config.num_cells.x, config.num_cells.y, config.num_cells.z
    mid_x, mid_y = num_x // 2, num_y // 2
    half_box_x, half_box_y = config.box_size.x / 2, config.box_size.y / 2

    if B_GEOMETRY in ("toroidal", "mixed"):
        # ---- Radial B_phi(R, z) profile from the y = 0 row ----
        radius_row = jnp.sqrt(x1[mid_x:] ** 2 + y1[mid_y] ** 2)
        inner_r, outer_r = B_OUTER_TAPER_KPC
        taper = (1.0 - jnp.exp(-((radius_row / B_AXIS_TAPER_KPC) ** 2))) * jnp.where(
            radius_row < inner_r,
            1.0,
            jnp.where(
                radius_row > outer_r,
                0.0,
                jnp.cos(0.5 * jnp.pi * (radius_row - inner_r) / (outer_r - inner_r)) ** 2,
            ),
        )
        field_row = taper[:, None] * jnp.sqrt(
            2.0
            * disk_fraction[mid_x:, mid_y, :]
            * P_total[mid_x:, mid_y, :]
            / (1.0 + B_BETA)
        )  # (num_x / 2, num_z)

        # ---- A_z(R, z) = -int_0^R B_phi dR', starting at the axis ----
        radius_table = jnp.concatenate([jnp.zeros(1), radius_row])
        field_table = jnp.concatenate([jnp.zeros((1, num_z)), field_row], axis=0)
        potential_table = -jnp.concatenate(
            [
                jnp.zeros((1, num_z)),
                jnp.cumsum(
                    0.5
                    * (field_table[1:] + field_table[:-1])
                    * jnp.diff(radius_table)[:, None],
                    axis=0,
                ),
            ],
            axis=0,
        )  # (num_x / 2 + 1, num_z)

        def vector_potential(X, Y, Z):
            """A = (0, 0, A_z) on the staggered edge grid of the helper.

            The helper's coordinates run over [0, L]; A_z only needs the
            cylindrical radius, and its z argument always sits on the cell
            centres, so each z level is a 1D interpolation of its table column.
            """
            radius = jnp.sqrt((X[:, :, 0] - half_box_x) ** 2 + (Y[:, :, 0] - half_box_y) ** 2)
            potential_z = jax.vmap(
                lambda column: jnp.interp(radius, radius_table, column),
                in_axes=1,
                out_axes=2,
            )(potential_table)
            zero = jnp.zeros_like(potential_z)
            return zero, zero, potential_z

        B_x, B_y, B_z, bx_face, by_face, bz_face = (
            setup_magnetic_fields_from_vector_potential(config, vector_potential)
        )
    else:
        zero = jnp.zeros((num_x, num_y, num_z))
        B_x = B_y = B_z = bx_face = by_face = bz_face = zero

    if B_GEOMETRY in ("vertical", "mixed"):
        uniform_field = B0_UG / _code_field_to_microgauss()
        B_z = B_z + uniform_field
        bz_face = bz_face + uniform_field

    return B_x, B_y, B_z, bx_face, by_face, bz_face


# ---------------------------------------------------------------------------
# Initial-condition build
# ---------------------------------------------------------------------------
def _solver_config_kwargs():
    """The SimulationConfig entries of the hydro solver (CGOLS_SOLVER).

    The scheme settings go into the solver container of the mode
    (``FDSolverConfig`` / ``FVSolverConfig``); the mode, the positivity config
    and the ghost layer stay top-level SimulationConfig fields.
    """
    if SOLVER == "fd":
        rprint(
            f"[fd] positivity-preserving WENO {'on' if PP_WENO else 'off'}"
            + (f" (CGOLS_PP_SHEAR={PP_SHEAR}: shear waves split with "
               f"{'their own speed |v_n|' if PP_SHEAR == 'own' else 'the common speed |v_n| + c'})"
               if PP_WENO and not MHD else "")
            + f", dual energy {'on' if DUAL_ENERGY else 'off'}, WENO-{'Z' if WENO_Z else 'JS'}, "
            f"step retry {'on' if STEP_RETRY and not BENCH_STEPS else 'off'}"
        )
        return dict(
            solver_mode=FINITE_DIFFERENCE,
            solver_config=FDSolverConfig(
                # SSPRK4 would be more robust to the strong wind-driven shocks,
                # but it carries one more full-state register and OOMs at
                # 512x512x1024. Staying on the memory-lean 2N-storage LSRK4
                # (formerly RK4_LSRK; the container's default is SSPRK54, so it
                # must be set); stability at the sharp wind/disk contacts is
                # handled by the positivity backstops below.
                time_integrator=LSRK4,
                # Positivity: positivity-preserving WENO + dual energy (see
                # PP_WENO / DUAL_ENERGY above).
                weno_positivity_preserving=PP_WENO,
                weno_positivity_shear_own_speed=PP_SHEAR == "own",
                dual_energy=DUAL_ENERGY,
                weno_z=WENO_Z,
                # Ideal MHD (CGOLS_MHD=1) only: conditional, so the hydro
                # config keeps the container's default.
                **(dict(ct_upwind_dissipation=CT_UPWIND) if MHD else {}),
            ),
            # PositivityConfig keeps the defaults: no per-step floor, clamped
            # density/pressure in the wave-speed and time-step estimates only.
            positivity_config=PositivityConfig(
                step_retry=STEP_RETRY and not BENCH_STEPS,
            ),
        )
    # VL2 (AthenaPK / Cholla-like 2nd order). HLLC keeps the contact (the
    # wind / disk interface) sharp, as in the paper. Positivity is AthenaPK's:
    # the first-order flux correction falls back to LLF fluxes around any cell
    # whose update would go non-positive, and the hard floor applies the
    # density / pressure floors (params.minimum_*) in every stage. The external
    # potential couples through the cell-centred SIMPLE_SOURCE of the gravity
    # config below (also the fd coupling), which keeps the Pallas stages.
    fv_kwargs = dict(
        solver_mode=FINITE_VOLUME,
        solver_config=FVSolverConfig(
            time_integrator=VL2,
            # AthenaPK's van Leer PLM corrector (CGOLS_FV_RECON=plm) or its PPM
            # corrector (ppm, see FV_RECON). Explicit limiter: the container's
            # default is MINMOD, which finalize_config would replace for VL2
            # (PPM does not read it).
            reconstruction=PIECEWISE_PARABOLIC if FV_RECON == "ppm" else PIECEWISE_LINEAR,
            limiter=VAN_LEER,
            riemann_solver=HLLC if RIEMANN == "hllc" else HLL,
            first_order_flux_correction=True,
        ),
        positivity_config=PositivityConfig(
            per_step_mode=POSITIVITY_HARD_FLOOR,
            step_retry=STEP_RETRY and not BENCH_STEPS,
        ),
    )
    # Only a ghost layer above the scheme's minimum (a split whose
    # ghost-padded extent the minimum does not divide, see _fv_num_ghost_cells).
    if FV_NUM_GHOST_CELLS != FV_MIN_GHOST_CELLS:
        fv_kwargs["num_ghost_cells"] = FV_NUM_GHOST_CELLS
    return fv_kwargs


def build_config():
    """Build the SimulationConfig + registered_variables.

    Cheap: no 3D IC fields are materialised here. Factored out of
    `build_initial_conditions` so post-processing scripts (e.g. cgols_analyse.py)
    can reconstruct the grid/config without re-running the full IC build.
    """
    # ---- Grid / box ----
    bx_size_x = 10 * u.kiloparsec
    bx_size_y = 10 * u.kiloparsec
    bx_size_z = 20 * u.kiloparsec

    L_x = bx_size_x.to(code_units.code_length).value
    L_y = bx_size_y.to(code_units.code_length).value
    L_z = bx_size_z.to(code_units.code_length).value

    dim_x = dim_y = RESOLUTION
    dim_z = dim_x * 2

    rprint(f"Rendering in {dim_x} x {dim_y} x {dim_z} dimensions")

    if KI02:
        rprint(
            f"Radiative cooling ON: ki02gf12 curve (PR #8, n_H^2 Lambda - n_H Gamma), "
            f"floor T/mu = 10 K, disk IC T/mu = {KI02_DISK_T_OVER_MU:g} K, "
            f"{COOLING_SUBCYCLES} sub-cycles, heating "
            + (
                f"FUV point source (Sigma_SFR,0 {FUV_SIGMA_SFR0:g}, r_s {FUV_SOFTENING_PC:g} pc, "
                + (f"SFR fixed {FUV_SFR}" if FUV_SFR is not None else f"SFR floor {FUV_SFR_FLOOR:g}")
                + f", attenuation {FUV_ATTENUATION}"
                + (f", disk SF Kennicutt-Schmidt {FUV_KS_A:g} Sigma^{FUV_KS_N:g})" if FUV_DISK else ")")
                if FUV
                else f"uniform J/J0 = {HEAT_RATIO:g}"
            )
            + f"; outputs tagged {RUN_TAG!r}"
        )
    elif CHEMISTRY:
        _setup = chemistry_setup()
        rprint(
            f"Chemistry ON: {os.path.basename(CHEM_NETWORK)} ({len(_setup.species)} species: "
            f"{' '.join(_setup.species)}), solver {CHEM_SOLVER} (rtol {CHEM_RTOL:g}, atol {CHEM_ATOL:g}), "
            + (f"reacting every {CHEM_STEP_MYR:g} Myr" if CHEM_STEP_MYR > 0 else "reacting every hydro step")
            + (
                f", radiation of every cell: Draine field x {CHEM_DRAINE:g} x J/J_0 of the FUV model "
                f"(attenuation {FUV_ATTENUATION}, disk {'on' if FUV_DISK else 'off'})"
                if CHEM_FUV
                else f", Draine field x {CHEM_DRAINE:g} in every cell"
            )
            + f", cosmic-ray rate {CHEM_CR_RATE:g} /s "
            f"({len(_setup.params.network.cosmic_ray_terms)} cosmic-ray reactions in the file), "
            f"bremsstrahlung {'on' if CHEM_FREE_FREE else 'off'}, "
            + {
                "uniform": "one composition (species scaled onto it every step), ",
                "source": "injected gas with the element abundances of the run, ",
                "cell": "injected gas COPIES the composition of its cell (reproduces the error growth), ",
            }[CHEM_ELEMENTS]
            + f"disk IC T/mu = {CHEM_DISK_T_OVER_MU:g} K, no cooling curve; outputs tagged {RUN_TAG!r}"
        )
    elif COOLING:
        rprint(
            f"Radiative cooling ON (B-series): CIE parabolic curve, n^2 Lambda at "
            f"mu = {mu}, floor {COOLING_FLOOR_K:.3g} K "
            f"(= {_kelvin_to_code_temperature(COOLING_FLOOR_K):.3e} code), "
            f"{COOLING_SUBCYCLES} sub-cycles, "
            + (
                f"dt <= {COOLING_DT_FRACTION:.2g} t_cool; "
                if COOLING_DT_LIMIT
                else "cooling dt limit OFF (pure CFL); "
            )
            + f"outputs tagged {RUN_TAG!r}"
        )
    else:
        rprint("Radiative cooling OFF (adiabatic A-series); set CGOLS_COOLING=1 for the B-series")
    if MHD:
        rprint(
            f"MHD ON: geometry {B_GEOMETRY}, midplane beta {B_BETA:g}, "
            f"uniform B_z {(f'{B0_UG:g} uG' if B_GEOMETRY != 'toroidal' else 'none')}, CT upwind dissipation "
            f"{'on' if CT_UPWIND else 'off'}; 1 code field unit = "
            f"{_code_field_to_microgauss():.4g} uG (diag-line max|B| is in code units)"
        )

    config = SimulationConfig(
        memory_analysis=True,
        # The fork's host_helper_data switch (padded helper data built in host
        # RAM for the file-IC runs) is gone with the upstream API: without a
        # sharding the helper data is built eagerly on the device, with one
        # inside a jit with out_shardings (each process only its own shard),
        # and only the fields the active modules need, `r` from broadcast 1D
        # axes (no (3, N, N, 2N) meshgrid).
        geometry=CARTESIAN,
        backend_config=BackendConfig(
            backend=PALLAS,
            pallas_block_shape=PALLAS_BLOCK_SHAPE,
            pallas_use_triton=True,
            # CGOLS_PALLAS_INTERPRET=1: CPU testing of the Pallas paths
            # (JAX_PLATFORMS=cpu + host devices), never on a GPU run.
            pallas_interpret=PALLAS_INTERPRET,
        ),
        dimensionality=3,
        box_size=StaticFloatVector(L_x, L_y, L_z),
        num_cells=StaticIntVector(dim_x, dim_y, dim_z),
        **_solver_config_kwargs(),
        # Ideal MHD (CGOLS_MHD=1). Conditional kwargs, so the hydro config
        # stays byte-identical (a static argument: any change recompiles).
        # (ct_upwind_dissipation is a field of the FDSolverConfig, see
        # _solver_config_kwargs.)
        **(dict(mhd=True) if MHD else {}),
        # Benchmark mode: run exactly BENCH_STEPS equal-sized steps and print the
        # elapsed (post-compile) time so cgols_scaling.py can derive sec/step.
        # progress_bar / monitor add per-step host syncs, so drop them when timing.
        fixed_timestep=bool(BENCH_STEPS),
        num_timesteps=(BENCH_STEPS if BENCH_STEPS else 1000),
        print_elapsed_time=bool(BENCH_STEPS),
        # NB deliberately NOT `and RANK0`: config is a static argument to the
        # jitted solver, so a rank-dependent flag would compile a *different*
        # program on rank 0 than on the other ranks - invalid under
        # multi-process pjit. The duplicate output is suppressed inside the
        # library instead (time_stepping/_progress_bar.py rank-guards the host
        # side of both callbacks), which keeps every rank's program identical.
        progress_bar=(not BENCH_STEPS),
        monitor_diagnostics=(not BENCH_STEPS),
        # CGOLS_DIAG_EVERY=n: the [diag] line only on every n-th step (default
        # 1 = every step). Conditional kwarg: the default config stays
        # byte-identical.
        **(dict(monitor_diagnostics_interval=DIAG_EVERY) if DIAG_EVERY != 1 else {}),
        # Outflow-only ("diode") boundaries on all six faces, as in the paper:
        # "transmissive boundaries with a 'diode' condition applied to the
        # velocities". A plain OPEN_BOUNDARY lets the static potential pull the
        # ghost-cell gas back into the box (slow artificial accretion off every
        # face, re-entrant recompression where the wind crosses +/-z). The
        # CGOLS_BOUNDARY knob switches back to "open" for A/B experiments.
        boundary_settings=BoundarySettings(
            BoundarySettings1D(left_boundary=_BOUNDARY_TYPE, right_boundary=_BOUNDARY_TYPE),
            BoundarySettings1D(left_boundary=_BOUNDARY_TYPE, right_boundary=_BOUNDARY_TYPE),
            BoundarySettings1D(left_boundary=_BOUNDARY_TYPE, right_boundary=_BOUNDARY_TYPE),
        ),
        gravity_config=GravityConfig(
            self_gravity=False,
            self_gravity_version=SIMPLE_SOURCE,
            external_potential=True,
        ),
        donate_state=True,
        # Model C (CGOLS_FEEDBACK=clusters / smooth) adds its geometry; the
        # central A/B config is built exactly as before. CGOLS_WIND=0 switches
        # the feedback off (static check).
        cgols_wind_config=CGOLSWindConfig(
            cgols_wind=WIND,
            timestep_limit=WIND_DT_LIMIT,
            **(
                dict(
                    injection_geometry=SMOOTH_DISK if SMOOTH else CLUSTER_SPHERES,
                    cluster_overlap=(
                        CLUSTER_OVERLAP_SUM
                        if CLUSTER_OVERLAP == "sum"
                        else CLUSTER_OVERLAP_UNION
                    ),
                    cluster_momentum={
                        "scale": CLUSTER_MOMENTUM_SCALE,
                        "rest": CLUSTER_MOMENTUM_REST,
                        "cluster": CLUSTER_MOMENTUM_CLUSTER,
                    }[CLUSTER_MOMENTUM],
                    # The cube of one cluster, in cells of this grid (the box
                    # is 10 kpc wide); only the local kernel uses it.
                    **(
                        dict(
                            cluster_kernel=CLUSTER_KERNEL_LOCAL_BOX,
                            cluster_box_cells=cluster_box_cells(
                                CLUSTER_RADIUS_PC, 10_000.0 / RESOLUTION
                            ),
                        )
                        if CLUSTERS and CLUSTER_KERNEL == "local"
                        else dict(cluster_kernel=CLUSTER_KERNEL_FULL_GRID)
                    ),
                )
                if CLUSTERS or SMOOTH
                else {}
            ),
        ),
        # Intermediate output for the animation / wind time-series. We use the
        # host-offload callback path (activate_snapshot_callback) rather than the
        # on-device snapshot store (return_snapshots + return_states): the latter
        # would keep num_snapshots full 3D states resident on the GPU (~5 GB each)
        # and OOM. The callback offloads only thin 2D slices + 1D reductions per
        # snapshot (see make_snapshot_callable). num_snapshots sets the cadence:
        # one frame every t_end / num_snapshots.
        activate_snapshot_callback=(not BENCH_STEPS),
        num_snapshots=NUM_SNAPSHOTS,
        # Full-state checkpointing (see the CGOLS_CHECKPOINT_* knobs): Orbax
        # TO_DISK mode writes the loop carry after every snapshot segment,
        # sharded per device. The frame callback above keeps working - the
        # driver invokes it at each segment end. Off in benchmark mode.
        **(
            dict(
                snapshot_storage_mode=TO_DISK,
                snapshot_storage_path=_data(f"cgols_checkpoints{RUN_TAG}"),
            )
            if CHECKPOINT_EVERY and not BENCH_STEPS
            else {}
        ),
        # Radiative cooling (CGOLS_COOLING=1, the paper's B-series). Conditional
        # kwarg so the adiabatic static config stays byte-identical - it is a
        # static_argnames member, so any change forces a recompile.
        #   SUBCYCLED_EXPLICIT_COOLING + COOLING_OPERATOR_SPLIT reproduce
        #   Cholla's scheme: forward Euler, <=1% dT per sub-cycle, applied once
        #   per step to the post-hydro state.
        #   TOTAL_NUMBER_DENSITY selects n^2 Lambda (n = rho / (mu m_p)) over
        #   the module's default n_e n_H - a factor mu_e mu_H / mu^2 ~ 4.30.
        #   COOLING_FLOOR_CLIP clamps to the 10^4 K floor rather than reverting.
        **(
            dict(
                cooling_config=CoolingConfig(
                    cooling=True,
                    cooling_method=(
                        TABULATED_EXACT_COOLING
                        if COOLING_METHOD == "tabulated"
                        else SUBCYCLED_EXPLICIT_COOLING
                    ),
                    cooling_placement=COOLING_OPERATOR_SPLIT,
                    floor_mode=COOLING_FLOOR_CLIP,
                    max_subcycles=COOLING_SUBCYCLES,
                    max_fractional_temperature_change=0.01,
                    cooling_timestep_limit=COOLING_DT_LIMIT,
                    cooling_curve_config=(
                        _ki02_curve_config()
                        if KI02
                        else CoolingCurveConfig(
                            cooling_curve_type=CIE_PARABOLIC,
                            density_convention=TOTAL_NUMBER_DENSITY,
                        )
                    ),
                    fuv_point_source_heating=KI02 and FUV,
                    fuv_attenuation={
                        "none": FUV_ATTENUATION_NONE,
                        "slab": FUV_ATTENUATION_SLAB,
                        "jeans": FUV_ATTENUATION_LOCAL_JEANS,
                        "los": FUV_ATTENUATION_LINE_OF_SIGHT,
                    }[FUV_ATTENUATION],
                    fuv_disk_source=KI02 and FUV and FUV_DISK,
                    # Conditional kwarg: the default config stays byte-identical.
                    **(dict(cache_fuv_geometry=True) if FUV_CACHE else {}),
                    **(dict(pallas_subcycling=True) if COOLING_PALLAS else {}),
                )
            )
            if COOLING
            else {}
        ),
        # Non-equilibrium chemistry (CGOLS_CHEMISTRY=1). Conditional kwarg: the
        # config of every other run stays byte-identical.
        **(dict(chemistry_config=chemistry_setup().config) if CHEMISTRY else {}),
    )
    # Derive the scalar grid spacing HERE. finalize_config does it too, but only
    # once the state shape is known - until then the field still holds the
    # SimulationConfig default (0.0025), which is nothing like this box's
    # 10 kpc / dim. Everything in this file that reads config.grid_spacing (the
    # analytic IC coordinates in _ic_axes, the IC diagnostics) necessarily runs
    # BEFORE finalize_config, and silently building the IC on a 0.0025 grid
    # produces a plausible-looking but completely wrong initial state.
    config = config._replace(grid_spacing=(config.box_size / config.num_cells).x)

    registered_variables = get_registered_variables(config)
    return config, registered_variables


#: SimulationConfig fields that finalize_config derives (from the scheme).
#: Every other field must come out of finalize_config unchanged, the grid
#: (num_cells, box_size, grid_spacing, set by build_config) and the boundary
#: handling included: see finalize_cgols_config. The ghost layer is checked
#: on its own there.
_FINALIZE_DERIVED_FIELDS = ("num_ghost_cells",)


def _expected_num_ghost_cells():
    """The ghost layer of the fork's main for this run (None: not pinned).

    FD hydrodynamics: 4 (the fork's finalize_config set 4 for 3D ghost cells;
    upstream's _required_ghost_cells gives 3, or 4 with the dual energy, and
    rounds it up to a multiple of 4 in 3D: also 4). FV VL2: the count of
    _fv_num_ghost_cells (2 unless a split needs more; upstream: max(2, the
    configured count)). FD MHD is not pinned: the upstream count (12 with the
    positivity-preserving flux) is larger than the fork's 4, which upstream
    found too few for the face-field stencils, and cannot be lowered. Chemistry
    is not pinned either: the species advection takes several sub-steps between
    two boundary fills, so the library may ask for more layers than the fork's
    4 (it decides; the run prints the count it uses).
    """
    if SOLVER == "fv":
        return FV_NUM_GHOST_CELLS
    if MHD or CHEMISTRY:
        return None
    return 4


def finalize_cgols_config(config, state_shape):
    """``finalize_config`` plus the checks this driver relies on.

    1. finalize_config must not change any field (it prints and replaces some
       settings, e.g. the VL2 limiter, Riemann solver or gravity coupling, the
       boundary handling; it takes the grid from the state shape); only the
       ghost layer and the master switch ``gravity_config.gravity`` may change.
       A silent change of the numerics would otherwise only show up in the
       results, and a state of the wrong grid is refused.
    2. The ghost layer must be the fork's (``_expected_num_ghost_cells``): the
       frame callable slices the padded state with it, and the padded shard
       layout (and the results) depend on it.
    3. On a device mesh the ghost-padded extent ``cells + 2 g`` must divide by
       the shard count of every split axis (the padded helper data and the
       sharded Pallas stages are split along it).
    """
    finalized = finalize_config(config, state_shape)
    # The state must carry every registered variable, the dual-energy row g
    # included: the library would insert a missing g row by concatenation,
    # i.e. into a new buffer, and donate_state could not consume the input.
    registry = get_registered_variables(finalized)
    num_vars = registry.num_vars
    if state_shape[0] != num_vars:
        missing_g = registry.internal_energy_active and state_shape[0] == num_vars - 1
        raise SystemExit(
            f"The initial state has {state_shape[0]} variables, the registry of this "
            f"config {num_vars}"
            + (
                ": the dual-energy row g (internal energy, CGOLS_DUAL_ENERGY=1) is missing. "
                "The fork's library inserted it at the start; here the state must carry it "
                "(construct_primitive_state allocates it): rebuild the IC file with "
                "CGOLS_CREATE_IC=1, or run with CGOLS_IC_MODE=insitu."
                if missing_g
                else " (check CGOLS_DUAL_ENERGY, CGOLS_MHD, CGOLS_SOLVER and the IC file)."
            )
        )
    changed = []
    for name in SimulationConfig._fields:
        if name in _FINALIZE_DERIVED_FIELDS:
            continue
        before, after = getattr(config, name), getattr(finalized, name)
        if name == "gravity_config":
            before = before._replace(gravity=after.gravity)
        if before is not after and before != after:
            changed.append(f"  {name}: {before!r}\n    -> {after!r}")
    if changed:
        raise SystemExit(
            "finalize_config changed settings this driver sets (the run would not be "
            "the configured one):\n" + "\n".join(changed)
        )
    g = finalized.num_ghost_cells
    expected = _expected_num_ghost_cells()
    if expected is not None and g != expected:
        raise SystemExit(
            f"finalize_config set {g} ghost cells; this run expects {expected} "
            "(the fork's layout, see _expected_num_ghost_cells). The frames, the shard "
            "layout and the results depend on it: check the change of the library."
        )
    if expected is None:
        rprint(f"[config] {g} ghost cells (finalize_config)")
    for axis, name in enumerate("xyz"):
        shards = SHARD_SPLIT[axis + 1]
        cells = (finalized.num_cells.x, finalized.num_cells.y, finalized.num_cells.z)[axis]
        if shards > 1 and (cells + 2 * g) % shards:
            raise SystemExit(
                f"CGOLS_SHARD_SPLIT={SHARD_SPLIT}: the ghost-padded {name} extent "
                f"{cells} + 2 x {g} = {cells + 2 * g} does not split into {shards} shards "
                "(the padded helper data and the sharded Pallas stages need it)."
            )
    return finalized


def _segment_grid_time(params, k, n, sharding):
    """The start time of segment ``k`` of ``n`` of an uninterrupted TO_DISK run.

    Mirrors ``_time_integration_to_disk`` (astronomix/time_stepping/
    time_integration.py): ``t0 + (t1 - t0) * k / n`` in Python floats, with
    ``t0`` and ``t1`` the run's ``t_start`` (0 on a cold start) and ``t_end`` as
    the driver reads them: as given without a sharding, after
    ``_place_params_on_mesh`` (``jnp.asarray``: float32, or float64 under
    CGOLS_X64) with one. The segment's jit then sees this value in the state's
    precision, as in the uninterrupted run.
    """
    t_end = params.t_end
    t_start = 0.0
    if sharding is not None:
        t_end = jnp.asarray(t_end)
        t_start = jnp.asarray(t_start)
    t0, t1 = float(t_start), float(t_end)
    return t0 + (t1 - t0) * k / n


def _resume_on_frame_grid(config, params, sharding, dtype):
    """``config`` and ``params`` of a restart that continues the run's frame grid.

    ``params.t_start`` is the checkpoint's time, ``dtype`` the precision of the
    state. Exits if the run is already complete.

    What holds: a restart reproduces, bit for bit, the uninterrupted run with
    the SAME end time and number of frames (CGOLS_END_FRACTION,
    CGOLS_NUM_SNAPSHOTS). A run extended to a later end (e.g. 40 Myr / 32 frames
    continued to 75 Myr / 60 frames, run_horeka_ccool1024.sh) is a grid of its
    own: its first legs ended their segments on the shorter run's grid, where
    some ends differ from the longer run's by rounding, so it is not
    bit-identical to a straight run to the later end. That is not reported
    here: a checkpoint holds its time and step, not the end time and number of
    frames of its run.
    """
    _t0 = float(params.t_start)
    _t0_myr = (_t0 * code_units.code_time).to(u.Myr).value
    # The TO_DISK driver splits [t_start, t_end] into num_snapshots
    # segments. Hand it only the frames still due on the run's grid of
    # NUM_SNAPSHOTS over [0, t_end] (checkpoints sit on that grid), so
    # every leg keeps the same cadence instead of re-spreading 60
    # frames over the remaining window.
    _t_end = float(params.t_end)
    # A leg chained after the one that finished the run has nothing to
    # do; without this it would integrate a zero-length segment and
    # write a duplicate final checkpoint and frame. Every rank sees the
    # same restored time, so they all leave here together.
    if _t0 >= _t_end * (1.0 - 1e-6):
        rprint(f"Run already complete (t = {_t0_myr:.2f} Myr = t_end); nothing to do.")
        raise SystemExit(0)
    _remaining = max(1, round(NUM_SNAPSHOTS * (_t_end - _t0) / _t_end))
    config = config._replace(num_snapshots=_remaining)
    rprint(f"  {_remaining} of {NUM_SNAPSHOTS} frames left on the run's grid")
    # Start the clock on the run's frame grid, at exactly the time the
    # uninterrupted run starts this segment (_segment_grid_time), not at
    # the checkpoint's time: the library's compensated float32 clock can
    # end a segment one unit in the last place above the grid time (it
    # then takes one extra tiny step, and that frame's time_myr is one
    # unit above the grid, e.g. 4.5000005 Myr: analysis that matches
    # frame times exactly must allow for it). Without this a restart
    # from such a checkpoint is not bit-identical to the uninterrupted run.
    _t_grid = _segment_grid_time(params, NUM_SNAPSHOTS - _remaining, NUM_SNAPSHOTS, sharding)
    if abs(_t0 - _t_grid) <= 1e-6 * _t_end:
        if np.asarray(_t0, dtype) != np.asarray(_t_grid, dtype):
            rprint(
                f"  checkpoint time {_t0!r} is off the frame grid by rounding; "
                f"restarting at the grid time {_t_grid!r}, as the uninterrupted run"
            )
        params = params._replace(t_start=_t_grid)
        if config.snapshot_storage_mode == TO_DISK:
            # The ends of the remaining segments too: the library would
            # recompute them from t_start (rounded to float32 on a device
            # mesh) and miss those of the uninterrupted run by rounding.
            _segment_ends = [
                _segment_grid_time(params, k, NUM_SNAPSHOTS, sharding)
                for k in range(NUM_SNAPSHOTS - _remaining + 1, NUM_SNAPSHOTS + 1)
            ]
            params = params._replace(snapshot_timepoints=np.array(_segment_ends))
            config = config._replace(use_specific_snapshot_timepoints=True)
    else:
        rprint(
            f"WARNING: the checkpoint time {_t0!r} is not on the frame grid of this run "
            f"({NUM_SNAPSHOTS} frames over [0, {_t_end!r}]; nearest frame time {_t_grid!r}). "
            "Resuming at the checkpoint's own time; the remaining frames are spread over "
            "[t, t_end] and do not land on the run's grid (was CGOLS_NUM_SNAPSHOTS or "
            "CGOLS_END_FRACTION changed?).",
            flush=True,
        )
    return config, params


def _checkpoint_tree_keys(step_dir):
    """The top-level names of the Orbax checkpoint tree in ``step_dir``."""
    import orbax.checkpoint as ocp

    checkpointer = ocp.Checkpointer(ocp.StandardCheckpointHandler())
    try:
        metadata = checkpointer.metadata(step_dir)
    finally:
        checkpointer.close()
    tree = metadata.tree if hasattr(metadata, "tree") else metadata.item_metadata.tree
    return set(tree.keys())


# The switches of every leg, recorded beside its checkpoints and compared at a
# restart: a checkpoint holds the state only, so a leg continued with another
# scheme or other physics would give another result without a word. To change
# them on purpose (a run that branches from another run's checkpoint), set
# CGOLS_RESTART_CHANGE_NUMERICS=1 or CGOLS_RESTART_CHANGE_PHYSICS=1. The record
# <checkpoint directory>.numerics.json is a sibling of the checkpoint directory
# (copy it along), which holds step directories only. It also holds the commit of
# the code of every leg; another commit at a restart is noted in the log only.
# Every CGOLS_* switch belongs in exactly one of the three tables below
# (pytests/port/test_cgols_shear_switch.py compares them with the source).
_NUMERICS_SWITCHES = (
    "X64 SOLVER CFL BOUNDARY STEP_RETRY WIND_DT_LIMIT PP_WENO PP_SHEAR DUAL_ENERGY WENO_Z CT_UPWIND RIEMANN FV_RECON "
    "COOLING_METHOD COOLING_SUBCYCLES COOLING_DT_LIMIT COOLING_DT_FRACTION COOLING_TAB_PSI COOLING_TAB_REFINE "
    "CHEM_SOLVER CHEM_RTOL CHEM_ATOL CHEM_STEP_MYR CHEM_FIRST_STEP CHEM_COOLING_COURANT CHEM_ELEMENTS"
).split()
# KI02_DISK_T_OVER_MU and CHEM_DISK_T_OVER_MU also set the gas column that
# attenuates the starburst's FUV (_ic_gas_density_rz), so they act after t = 0.
_PHYSICS_SWITCHES = (
    "DIM MHD WIND STEP_ONSET FEEDBACK NUM_CLUSTERS CLUSTER_PLACEMENT CLUSTER_RADIUS_PC CLUSTER_RADIAL CLUSTER_RMAX_PC "
    "CLUSTER_KS_INDEX CLUSTER_RSCALE_PC CLUSTER_VERTICAL CLUSTER_ZMAX_PC CLUSTER_ZSCALE_PC CLUSTER_REDRAW "
    "CLUSTER_LIFETIME_MYR CLUSTER_START_MYR CLUSTER_OVERLAP CLUSTER_MOMENTUM CLUSTER_MIN_SEP_PC CLUSTER_COROTATE "
    "CLUSTER_MASS_FUNCTION CLUSTER_SEED COOLING COOLING_CURVE COOLING_FLOOR_K HEAT_RATIO KI02_DISK_T_OVER_MU "
    "FUV FUV_SIGMA_SFR0 FUV_SFR_FLOOR FUV_SFR FUV_SOFTENING_PC FUV_ATTENUATION FUV_SIGMA_DUST FUV_JEANS_TCAP FUV_DISK "
    "FUV_KS_A FUV_KS_N FUV_CLUSTERS CHEMISTRY CHEM_NETWORK CHEM_CR_RATE CHEM_DRAINE CHEM_FREE_FREE CHEM_FUV "
    "CHEM_DUST_HEATING_NEUTRAL CHEM_DISK_T_OVER_MU"
).split()
#: Deliberately not recorded: reason -> switches.
_NOT_RECORDED_SWITCHES = {
    "moves the result by rounding only": (
        "PALLAS_INTERPRET COOLING_PALLAS COOLING_TABLE_LOOKUP FUV_CACHE CLUSTER_KERNEL"
    ),
    "device layout (an extra ghost layer is inert)": "DISTRIBUTED SHARD_SPLIT GPU_LEAST_USED FV_GHOST_CELLS",
    "acts on the state at t = 0 only, which a restart takes from the checkpoint": (
        "CREATE_IC IC_MODE IC_TAG IC_SEED IC_NOISE SMOOTHING_SIGMA B_GEOMETRY B_BETA B0_UG"
    ),
    "output, or how far and in how many legs the run goes": (
        "RUN_TAG END_FRACTION NUM_SNAPSHOTS CHECKPOINT_EVERY CHECKPOINT_KEEP CHECKPOINT_ARCHIVE_EVERY EMISSION_FRAMES "
        "DIAG_EVERY CALLBACK_PARTITIONED CHEM_COUNT_UNFINISHED FIGURE_TITLES RESTART_FROM RESTART_STEP "
        "RESTART_CHANGE_NUMERICS RESTART_CHANGE_PHYSICS"
    ),
    "a benchmark writes no checkpoints": "BENCH_STEPS",
    "recorded through the CLUSTER_* values it stands for": "CLUSTER_PRESET CLUSTER_NUM",
    "only one value is accepted": "FV_FOFC",
    "a path that differs between machines; its files are those of the KROME distribution": "CHEM_KROME_DATA",
}


def _chemistry_network_version():
    """Name and content hash of the network file ("" without chemistry); its folder differs between machines."""
    if not (CHEMISTRY and os.path.isfile(CHEM_NETWORK)):  # build_chemistry reports a missing file
        return ""
    with open(CHEM_NETWORK, "rb") as network:
        return f"{os.path.basename(CHEM_NETWORK)} (sha1 {hashlib.sha1(network.read()).hexdigest()[:12]})"


def _switch_values(names):
    """``{"CGOLS_<name>": value}`` in the parsed form (``globals()[name]`` unless the variable has another name)."""
    renamed = {
        "DIM": RESOLUTION,
        "CLUSTER_RSCALE_PC": "ks" if CLUSTER_RSCALE_PC is None else CLUSTER_RSCALE_PC,
        "CHEM_NETWORK": _chemistry_network_version(),
    }
    return {f"CGOLS_{name}": renamed[name] if name in renamed else globals()[name] for name in names}


NUMERICS = _switch_values(_NUMERICS_SWITCHES)
PHYSICS = _switch_values(_PHYSICS_SWITCHES)


def _code_commit(driver=os.path.realpath(__file__)):
    """The commit of the checkout ``driver`` belongs to, with "-dirty" if a tracked file is changed; "unknown" without
    git or where ``driver`` is not a tracked file (a code copy, also one inside another repository)."""
    git = ["git", "--no-optional-locks", "-C", os.path.dirname(driver)]
    answers = []
    for command in (
        ["ls-files", "--error-unmatch", os.path.basename(driver)],
        ["rev-parse", "--short", "HEAD"],
        ["status", "--porcelain", "--untracked-files=no"],
    ):
        try:
            answer = subprocess.run(git + command, capture_output=True, text=True, timeout=60, check=True)
        except (OSError, subprocess.SubprocessError):
            return "unknown"
        answers.append(answer.stdout.strip())
    return answers[1] + ("-dirty" if answers[2] else "")


def _recorded_switches(ckpt_dir):
    """``(path, legs)`` of the record of ``ckpt_dir``: ``legs`` maps the first step a leg writes to its switches and,
    as ``code_commit``, the commit of its code."""
    path = os.path.normpath(ckpt_dir) + ".numerics.json"
    if not os.path.exists(path):
        return path, {}
    with open(path) as record:
        return path, {int(first): switches for first, switches in json.load(record).items()}


def _record_switches(ckpt_dir):
    """Add this leg to the record of ``ckpt_dir`` (a cold start begins a new one). A collective."""
    first = (latest_checkpoint_step(ckpt_dir) or 0) + 1
    if RANK0:
        path, legs = _recorded_switches(ckpt_dir)
        legs = {leg: switches for leg, switches in legs.items() if leg < first}
        with open(path + ".tmp", "w") as record:
            json.dump({**legs, first: {"code_commit": _code_commit(), **NUMERICS, **PHYSICS}}, record, indent=1)
        os.replace(path + ".tmp", path)


def _check_restart_switches(ckpt_dir, step):
    """Stop if checkpoint ``step`` was written with other switches than this run's; warn if that is not known. Another
    commit of the code is only noted: it changes legitimately between legs."""
    path, legs = _recorded_switches(ckpt_dir)
    written = legs.get(max((first for first in legs if first <= step), default=None))
    if written is None:
        rprint(
            f"WARNING: no record of the numerics and the physics of checkpoint {step} ({path}): "
            "check that this run's are the same"
        )
        return
    if RANK0:
        theirs, ours = written.get("code_commit", "unknown"), _code_commit()
        if theirs != ours:
            print(f"NOTE: checkpoint {step} was written by the code at commit {theirs}, this run's is at {ours}")
    unknown = [name for name in {**NUMERICS, **PHYSICS} if name not in written]
    if unknown:
        rprint(f"WARNING: {path} does not hold {', '.join(unknown)}: check that they are the same as this run's")
    refused, overrides = [], []
    for kind, switches, change in (
        ("numerics", NUMERICS, os.environ.get("CGOLS_RESTART_CHANGE_NUMERICS", "0") == "1"),
        ("physics", PHYSICS, os.environ.get("CGOLS_RESTART_CHANGE_PHYSICS", "0") == "1"),
    ):
        changed = [f"{k} {written[k]!r} -> {v!r}" for k, v in switches.items() if k in written and written[k] != v]
        if changed and change:
            rprint(f"WARNING: continuing checkpoint {step} with other {kind}: {', '.join(changed)}")
        elif changed:
            refused.append(f"other {kind}: {', '.join(changed)}")
            overrides.append(f"CGOLS_RESTART_CHANGE_{kind.upper()}=1")
    if refused:
        raise SystemExit(
            f"Checkpoint {step} of {ckpt_dir} was written with {'; '.join(refused)}. Restart with the same switches, "
            f"or set {' '.join(overrides)} to continue with the new ones."
        )


def _restart_step(ckpt_dir):
    """The checkpoint step a restart resumes from, after checking its format.

    ``CGOLS_RESTART_STEP`` or the newest step (``latest_checkpoint_step`` is a
    collective: every rank calls this). Refuses, with a message, a directory
    without checkpoints and a checkpoint of the fork's old loop-carry format
    (``key_data`` / ``key`` / ``forcing`` leaves): the upstream library writes
    ``time``, ``primitive_state``, ``num_iterations`` and, with turbulence
    driving only, ``turbulence_driving``, and its state layout and numerics are
    not the fork's, so an old checkpoint is not a valid start of a port run.
    """
    step = int(RESTART_STEP) if RESTART_STEP else latest_checkpoint_step(ckpt_dir)
    if step is None:
        raise SystemExit(f"CGOLS_RESTART_FROM={RESTART_FROM}: no checkpoint in {ckpt_dir}")
    step_dir = os.path.join(ckpt_dir, str(step))
    if not os.path.isdir(step_dir):
        raise SystemExit(f"CGOLS_RESTART_STEP={step}: no checkpoint directory {step_dir}")
    keys = _checkpoint_tree_keys(step_dir)
    old_format = keys & {"key_data", "key", "forcing"}
    if old_format or not {"time", "primitive_state", "num_iterations"} <= keys:
        raise SystemExit(
            f"Checkpoint {step_dir} has the loop-carry tree {sorted(keys)}: "
            + (
                "the format of the fork's old astronomix (leaves "
                f"{sorted(old_format)}). "
                if old_format
                else "not the format of this astronomix. "
            )
            + "This astronomix (upstream API) does not restart from it: resume the run "
            "with the code that wrote it, or start a new run (new CGOLS_RUN_TAG)."
        )
    _check_restart_switches(ckpt_dir, step)
    return step


def _replicate(x, sharding):
    """Pin ``x`` to a fully replicated sharding (no-op without a sharding).

    Used on the small 1D/scalar outputs of the jitted IC build: the all-gather
    then happens INSIDE the jit, where it is legal, and the host gets the
    global array rather than one device's shard.
    """
    if sharding is None:
        return x
    return jax.lax.with_sharding_constraint(x, jax.NamedSharding(sharding.mesh, P()))


def _ic_axes(config):
    """The three box-centered 1D cell-center axes, in code units.

    Reproduces the unpadded (``ngc = 0``) 3D-Cartesian branch of astronomix's
    ``_build_helper_data``, so an in-situ IC stays bit-comparable with one built
    from ``get_helper_data(config).geometric_centers``. These arrays are tiny
    (``N``, not ``N^3``) and stay replicated; every diagnostic line below is
    taken from them rather than by indexing a sharded 3D field.
    """
    gs = config.grid_spacing
    nx, ny, nz = config.num_cells.x, config.num_cells.y, config.num_cells.z
    L_x, L_y, L_z = config.box_size.x, config.box_size.y, config.box_size.z
    # Guard against an un-normalised config reaching here: SimulationConfig's
    # grid_spacing default is 0.0025, and a wrong spacing does not fail loudly -
    # it silently builds the disk on the wrong grid. build_config() sets it, and
    # finalize_config re-derives the same value.
    if not math.isclose(gs, L_x / nx, rel_tol=1e-6):
        raise ValueError(
            f"config.grid_spacing={gs} does not match box_size/num_cells="
            f"{L_x / nx} - the config was not normalised (see build_config)."
        )
    return (
        jnp.linspace(gs / 2, L_x + gs / 2, nx, endpoint=False) - L_x / 2,
        jnp.linspace(gs / 2, L_y + gs / 2, ny, endpoint=False) - L_y / 2,
        jnp.linspace(gs / 2, L_z + gs / 2, nz, endpoint=False) - L_z / 2,
    )


def _ic_coordinates(config, sharding):
    """The box-centered ``(X_c, Y_c, Z_c)`` meshgrid, sharded like the state.

    The sharding constraint is applied to the stacked coordinates *immediately*,
    before any field is evaluated, so the global meshgrid is never formed on one
    device and (multi-process) each process only materialises its own shard.
    This is the ``test_setups/hydrodynamics/sound_wave3D.py`` pattern.
    """
    x1, y1, z1 = _ic_axes(config)
    X_c, Y_c, Z_c = jnp.meshgrid(x1, y1, z1, indexing="ij")
    if sharding is not None:
        # Leading stack axis replicated; X/Y/Z onto the same mesh axes as the
        # primitive state (drop its leading vars entry).
        X_c, Y_c, Z_c = jax.lax.with_sharding_constraint(
            jnp.stack([X_c, Y_c, Z_c]),
            jax.NamedSharding(sharding.mesh, P(None, *sharding.spec[1:4])),
        )
    return X_c, Y_c, Z_c


def _external_potential_fields(config, sharding):
    """``Phi_total`` on the full grid — the static Miyamoto-Nagai + NFW potential."""
    X_c, Y_c, Z_c = _ic_coordinates(config, sharding)
    dx = config.grid_spacing
    R_cyl = jnp.maximum(jnp.sqrt(X_c**2 + Y_c**2), 0.25 * dx)
    r_sph = jnp.maximum(jnp.sqrt(X_c**2 + Y_c**2 + Z_c**2), 0.25 * dx)
    return Phi_disk_function(R_cyl, Z_c) + Phi_halo_function(r_sph)


def build_external_potential(config, sharding=None):
    """The external potential alone, built (optionally) straight into its shards.

    This is all a RESTART leg needs: the state comes from the Orbax checkpoint,
    so building the full IC only to throw it away costs ~344 GB of pointless
    work at 2048.
    """
    if sharding is None:
        return _external_potential_fields(config, None)
    spatial = jax.NamedSharding(sharding.mesh, P(*sharding.spec[1:4]))
    return jax.jit(
        lambda: _external_potential_fields(config, sharding), out_shardings=spatial
    )()


def _build_ic_fields(config, registered_variables, Phi_total, sharding, chemistry_table=None):
    """Assemble the initial primitive state and the IC diagnostics.

    ``Phi_total`` is passed in rather than recomputed so that the potential a
    RESTART leg builds (via :func:`build_external_potential` alone) is
    bit-identical to the one a fresh leg used: two different jits computing the
    same expression get fused differently by XLA and agree only to ~1e-7, which
    would silently break "a resumed run reproduces an uninterrupted one".
    Splitting the build in two also keeps either jit's live set smaller.

    ``chemistry_table`` is the equilibrium table of the network of a chemistry
    run (:func:`chemistry_equilibrium_table`). It is computed on the host, so
    the driver builds it before this function is traced.

    Pure and jittable: no prints, no plots, no host syncs — every diagnostic is
    returned as a (replicated) array instead, so this whole function can run
    inside one ``jax.jit`` with ``out_shardings`` and each device builds only
    its own shard of a 344 GB state. See :func:`build_initial_conditions` for
    the driver and :func:`plot_ic_diagnostics` for the eager, rank-0 rendering.

    Memory layout: at any moment only a handful of 3D fields are alive.
    Intermediates (cutoff, Sigma, exp_factor, bracket, Phi_sph, the pressure
    components, the pressure gradients, ...) are deleted as soon as their last
    consumer is done — which matters on the eager path and is a no-op under jit,
    where XLA does its own liveness analysis. The 3D Phi_disk / Phi_halo arrays
    are never materialised.

    Sharding notes for the operations that are not plain elementwise maps:
      * ``vertical_hse_pressure``'s ``jnp.gradient`` / ``jnp.cumsum`` run along
        z, which is why z must stay UNSHARDED (a z-split lowers the cumsum to a
        cross-device scan).
      * ``_gaussian_smooth_3d`` needs a 6-cell halo on the split x/y axes;
        GSPMD inserts it, the same machinery as the solver's WENO halo. It is
        the deepest stencil in the codebase.
      * ``Phi_total[:, :, mid_z]`` indexes only the unsharded z axis - safe.
      * every 1D diagnostic line is built from the replicated axis arrays, not
        by indexing into a sharded 3D field.
    """
    L_x = config.box_size.x
    L_y = config.box_size.y
    L_z = config.box_size.z
    dim_x = config.num_cells.x
    dim_y = config.num_cells.y
    dim_z = config.num_cells.z

    x1, y1, z1 = _ic_axes(config)
    X_c, Y_c, Z_c = _ic_coordinates(config, sharding)

    # The exact fp64 cell size, not an fp32 difference of two coordinates.
    # finalize_config asserts the spacing is equal on all three axes in 3D
    # (simulation_config.py), and reading it here avoids a host sync plus a
    # gather on what is now a sharded axis.
    dx = dy = dz = config.grid_spacing

    # Cylindrical and spherical radii (code units), floored to avoid divide-by-zero.
    R_cyl = jnp.maximum(jnp.sqrt(X_c**2 + Y_c**2), 0.25 * dx)
    r_sph = jnp.maximum(jnp.sqrt(X_c**2 + Y_c**2 + Z_c**2), 0.25 * dx)

    mid_x = dim_x // 2
    mid_y = dim_y // 2
    mid_z = dim_z // 2

    # ---- Constants needed for both gas components ----
    k_B_code = k_B.to(code_units.code_energy / u.K).value
    T_disk_code = _disk_ic_temperature()
    m_p_code = m_p.to(code_units.code_mass).value
    c_s_d = jnp.sqrt(k_B_code * T_disk_code / (mu * m_p_code))  # isothermal disk

    T_halo_code = T_halo.to(u.K).value
    rho_0h_code = rho_0h.to(code_units.code_density).value
    c_s_h = jnp.sqrt(k_B_code * T_halo_code / (mu * m_p_code))
    K_const = c_s_h**2 * rho_0h_code ** (1 - gamma) / gamma  # adiabatic P = K rho^gamma

    # ---- Disk gas: surface density (exponential with smooth truncation) ----
    M_gas_code = M_gas.to(code_units.code_mass).value
    R_gas_code = R_gas.to(code_units.code_length).value
    sigma_0 = M_gas_code / (2 * jnp.pi * R_gas_code**2)
    R_trunc_code = R_trunc.to(code_units.code_length).value
    delta = (0.15 * u.kiloparsec).to(code_units.code_length).value  # ramp width

    cutoff = jnp.where(
        R_cyl < R_trunc_code,
        1.0,
        jnp.exp(-((R_cyl - R_trunc_code) / delta) ** 2),
    )
    Sigma = sigma_0 * jnp.exp(-R_cyl / R_gas_code) * cutoff
    del cutoff

    # ---- Disk gas: vertical density structure (isothermal, Eq. 4) ----
    #   rho(z) = rho_0d * exp[-(Phi(z) - Phi_0d) / c_s_d^2]
    # Note: c_s_d is the *isothermal* sound speed, so P_disk = rho * c_s_d**2 is the
    # true thermal pressure rho * k_B * T / (mu * m_p). The paper writes
    # P = rho c_s^2 / gamma in Eq. 6, but there "c_s" is the adiabatic sound speed;
    # with the isothermal c_s_d defined in Eq. 4 the 1/gamma must be dropped.
    Phi_0d = Phi_total[:, :, mid_z]
    exp_factor = jnp.exp(-(Phi_total - Phi_0d[:, :, None]) / c_s_d**2)
    integral = jnp.sum(exp_factor, axis=2) * dz  # shape (dim_x, dim_y)
    rho_0d = Sigma[:, :, mid_z] / integral
    rho_disk = rho_0d[:, :, None] * exp_factor
    del exp_factor, Sigma, integral, rho_0d, Phi_0d

    # ---- Halo gas: hydrostatic, adiabatic atmosphere ----
    #   rho(r) = rho_0h * [1 - (gamma-1) (Phi - Phi_0h) / c_s_h^2]^(1/(gamma-1))
    # Spherically symmetric potential (disk evaluated on the sphere). We recompute
    # Phi_halo on r_sph here rather than caching the 3D field.
    Phi_sph = Phi_disk_function(0, r_sph) + Phi_halo_function(r_sph)
    r_ref_code = (100 * u.kiloparsec).to(code_units.code_length).value
    Phi_0h = Phi_disk_function(0, r_ref_code) + Phi_halo_function(r_ref_code)

    # Correct hydrostatic-equilibrium solution. Integrating dP/dr = -rho dPhi/dr for
    # an adiabatic gas (P = K rho^gamma) gives rho ~ [1 + (gamma-1)(Phi_0h - Phi)/c_s_h^2],
    # i.e. the bracket below. Inside r = 100 kpc, Phi < Phi_0h so the bracket is > 1
    # and density rises inward (matching the paper's Figure 4). The printed Eq. 7 reads
    # with the opposite sign on (Phi - Phi_0h), but this physical form is the one that
    # reproduces their profiles, so we keep it. Floored at 0 for safety outside the box.
    bracket = 1 - (gamma - 1) * (Phi_sph - Phi_0h) / c_s_h**2
    del Phi_sph
    rho_halo = rho_0h_code * jnp.maximum(bracket, 0.0) ** (1 / (gamma - 1))
    del bracket, r_sph

    # ---- Vertical resolution diagnostic (only needs Phi_total + scalars) ----
    # Recomputed analytically on the central column rather than sliced out of
    # Phi_total: Phi_total[mid_x, mid_y, :] is an integer index into TWO sharded
    # axes. Identical arithmetic on identical inputs, so identical values - the
    # central column sits at (dx/2, dy/2), half a cell off the axis, exactly as
    # the 3D field has it.
    R_cyl_col = jnp.maximum(jnp.sqrt(x1[mid_x] ** 2 + y1[mid_y] ** 2), 0.25 * dx)
    r_sph_col = jnp.maximum(
        jnp.sqrt(x1[mid_x] ** 2 + y1[mid_y] ** 2 + z1**2), 0.25 * dx
    )
    phi_col = Phi_disk_function(R_cyl_col, z1) + Phi_halo_function(r_sph_col)
    d2Phi_dz2_mid = jnp.gradient(jnp.gradient(phi_col, dz), dz)[mid_z]
    H_gas = c_s_d / jnp.sqrt(jnp.maximum(d2Phi_dz2_mid, 1e-30))
    del phi_col, R_cyl_col, r_sph_col

    # ---- Branch on smoothing: build (rho_total, P_total, v_phi, ux, uy, uz) ----
    # Smoothed path: linear smoothing of rho_total (= smooth(rho_disk)+smooth(rho_halo)),
    # then REBUILD the pressure in vertical HSE with the smoothed density. Using the
    # *total* P and rho means the pressure-supported halo gets a_phi ~ 0 automatically,
    # so no disk-fraction weighting is needed.
    # Unsmoothed path: keep P_disk for the pressure-gradient term and weight v_phi by
    # rho_disk / rho_total so the static hot halo is not spun up.
    if SMOOTHING_SIGMA_CELLS > 0:
        # Top-boundary halo pressure for HSE: a (Nx, Ny, 1) slice, not full 3D.
        P_top_2d = K_const * rho_halo[:, :, -1:] ** gamma
        P_bottom_2d = K_const * rho_halo[:, :, :1] ** gamma
        rho_total = rho_disk + rho_halo
        # MHD: the disk mass fraction of the smoothed gas confines the toroidal
        # field to the disk (smoothing is linear, so smoothing the disk part
        # alone gives the disk share of the smoothed total).
        disk_fraction = (
            _gaussian_smooth_3d(rho_disk, SMOOTHING_SIGMA_CELLS) if MHD else None
        )
        del rho_disk, rho_halo

        rho_total = _gaussian_smooth_3d(rho_total, SMOOTHING_SIGMA_CELLS)
        if MHD:
            disk_fraction = jnp.clip(disk_fraction / rho_total, 0.0, 1.0)
        P_total = vertical_hse_pressure(
            rho_total, Phi_total, dz, P_top_2d, P_bottom_2d
        )
        del P_top_2d, P_bottom_2d

        # Rotation from total fields.
        dPhi_dx = jnp.gradient(Phi_total, dx, axis=0)
        dPhi_dy = jnp.gradient(Phi_total, dy, axis=1)
        dPhi_dR = (X_c * dPhi_dx + Y_c * dPhi_dy) / R_cyl
        del dPhi_dx, dPhi_dy

        dP_dx = jnp.gradient(P_total, dx, axis=0)
        dP_dy = jnp.gradient(P_total, dy, axis=1)
        dP_dR = (X_c * dP_dx + Y_c * dP_dy) / R_cyl
        del dP_dx, dP_dy

        a_phi = dPhi_dR + dP_dR / rho_total
        del dPhi_dR, dP_dR
        if MHD:
            # The total (gas + magnetic) pressure keeps the HSE profile built
            # above; the field takes its share out of the gas pressure. The
            # toroidal field's hoop stress B_phi^2 / R pulls inward, which the
            # rotation has to balance on top of gravity and the pressure
            # gradient: v_phi^2 = R a_phi + B_phi^2 / rho.
            magnetic_fields = _magnetic_field_ics(
                config, x1, y1, P_total, disk_fraction
            )
            del disk_fraction
            toroidal_field_squared = magnetic_fields[0] ** 2 + magnetic_fields[1] ** 2
            P_total = jnp.maximum(
                P_total - 0.5 * toroidal_field_squared, MIN_GAS_PRESSURE_FRACTION * P_total
            )
            a_phi = a_phi + toroidal_field_squared / (rho_total * R_cyl)
            del toroidal_field_squared
        v_phi = jnp.sqrt(jnp.maximum(a_phi * R_cyl, 0.0))
        del a_phi
    else:
        if MHD:
            raise SystemExit(
                "CGOLS_MHD=1 needs the smoothed IC path (CGOLS_SMOOTHING_SIGMA > 0)."
            )
        rho_total = rho_disk + rho_halo
        # Build P_total without ever holding both 3D pressure components.
        P_total = rho_disk * c_s_d**2 + K_const * rho_halo**gamma
        del rho_halo

        dPhi_dx = jnp.gradient(Phi_total, dx, axis=0)
        dPhi_dy = jnp.gradient(Phi_total, dy, axis=1)
        dPhi_dR = (X_c * dPhi_dx + Y_c * dPhi_dy) / R_cyl
        del dPhi_dx, dPhi_dy

        # Pressure gradient uses the *disk* pressure only (P_disk = rho_disk * c_s_d**2).
        # We recompute it inside the gradient call rather than caching a 3D P_disk.
        P_disk_for_grad = rho_disk * c_s_d**2
        dP_dx = jnp.gradient(P_disk_for_grad, dx, axis=0)
        dP_dy = jnp.gradient(P_disk_for_grad, dy, axis=1)
        del P_disk_for_grad
        dP_dR = (X_c * dP_dx + Y_c * dP_dy) / R_cyl
        del dP_dx, dP_dy

        # Centripetal acceleration. Gravity (dPhi/dR > 0) drives the rotation; the
        # outward pressure gradient (dP/dR < 0) reduces it. The disk density in the
        # pressure term is floored so the 1/rho term does not blow up where the disk
        # gas vanishes far from the plane.
        safe_rho_disk = jnp.maximum(rho_disk, 1e-12)
        a_phi = dPhi_dR + dP_dR / safe_rho_disk
        del safe_rho_disk, dPhi_dR, dP_dR
        v_phi = jnp.sqrt(jnp.maximum(a_phi * R_cyl, 0.0))
        del a_phi

        # Mass-weight the rotation by the disk fraction so the static hot halo is not
        # spun up: halo-dominated cells smoothly go to v -> 0, while the disk midplane
        # (rho_disk >> rho_halo) keeps the full circular speed.
        v_phi = v_phi * (rho_disk / rho_total)
        del rho_disk

    # ---- Velocity components from v_phi (Eq. 6 chain rule):
    # dPhi/dR = (x/R) dPhi/dx + (y/R) dPhi/dy, v_x = -v_phi y/R, v_y = v_phi x/R.
    ux = -v_phi * Y_c / R_cyl
    uy = v_phi * X_c / R_cyl
    uz = jnp.zeros_like(ux)
    del v_phi, R_cyl, X_c, Y_c, Z_c

    # ---- Diagnostics: 1D profile lines + reduction scalars ----------------
    # Returned instead of printed/plotted, so this function stays jittable.
    # Each is forced to a replicated sharding, i.e. the all-gather happens here,
    # inside the jit, rather than being an illegal gather on the host.
    code_density_cgs = (code_mass / code_length**3).to(u.g / u.cm**3).value
    m_p_cgs = m_p.to(u.g).value
    n_factor = code_density_cgs / (mu * m_p_cgs)

    rho_mid = rho_total[mid_x:, mid_y, mid_z]
    rho_zax = rho_total[mid_x, mid_y, mid_z:]
    P_mid = P_total[mid_x:, mid_y, mid_z]
    P_zax = P_total[mid_x, mid_y, mid_z:]

    diagnostics = {
        "H_gas": H_gas,
        "P_total_min": P_total.min(),
        "P_total_max": P_total.max(),
        "density_min": rho_total.min(),
        "density_max": rho_total.max(),
        "velocity_x_min": ux.min(),
        "velocity_x_max": ux.max(),
        "velocity_y_min": uy.min(),
        "velocity_y_max": uy.max(),
        "velocity_z_min": uz.min(),
        "velocity_z_max": uz.max(),
        "pressure_min": P_total.min(),
        "pressure_max": P_total.max(),
        "n_midplane": rho_mid * n_factor,
        "n_zaxis": rho_zax * n_factor,
        # The mu = 0.6 temperature: this function runs inside a jit on the
        # sharded in-situ path, so the host-side physical_temperature (numpy)
        # is applied where the profiles are plotted instead.
        "T_midplane": P_mid / rho_mid * T_factor,
        "T_zaxis": P_zax / rho_zax * T_factor,
    }
    magnetic_kwargs = {}
    if MHD:
        B_x, B_y, B_z, bx_face, by_face, bz_face = magnetic_fields
        del magnetic_fields
        magnetic_pressure = 0.5 * (B_x**2 + B_y**2 + B_z**2)
        field_to_microgauss = _code_field_to_microgauss()
        diagnostics["B_midplane_uG"] = (
            jnp.sqrt(2.0 * magnetic_pressure[mid_x:, mid_y, mid_z]) * field_to_microgauss
        )
        diagnostics["B_zaxis_uG"] = (
            jnp.sqrt(2.0 * magnetic_pressure[mid_x, mid_y, mid_z:]) * field_to_microgauss
        )
        diagnostics["beta_midplane"] = P_mid / jnp.maximum(
            magnetic_pressure[mid_x:, mid_y, mid_z], 1e-30
        )
        diagnostics["B_max_uG"] = jnp.sqrt(2.0 * magnetic_pressure.max()) * field_to_microgauss
        diagnostics["magnetic_energy"] = magnetic_pressure.sum() * dx * dy * dz
        del magnetic_pressure
        magnetic_kwargs = dict(
            magnetic_field_x=B_x,
            magnetic_field_y=B_y,
            magnetic_field_z=B_z,
            interface_magnetic_field_x=bx_face,
            interface_magnetic_field_y=by_face,
            interface_magnetic_field_z=bz_face,
        )
        del B_x, B_y, B_z, bx_face, by_face, bz_face
    diagnostics = {k: _replicate(v, sharding) for k, v in diagnostics.items()}
    del rho_mid, rho_zax, P_mid, P_zax

    initial_state = construct_primitive_state(
        config=config,
        registered_variables=registered_variables,
        density=rho_total,
        velocity_x=ux,
        velocity_y=uy,
        velocity_z=uz,
        gas_pressure=P_total,
        sharding=sharding,
        **magnetic_kwargs,
    )
    del magnetic_kwargs
    if CHEMISTRY:
        # Every cell starts in ionisation equilibrium at its own density and
        # temperature (cgols_chemistry.equilibrium_species). The temperature
        # profiles of the IC figure are then the ones the chemistry sees.
        import cgols_chemistry

        species, temperature = cgols_chemistry.equilibrium_species(
            rho_total, P_total, chemistry_table, chemistry_setup()
        )
        species_start = registered_variables.chemistry_species_index
        initial_state = initial_state.at[
            species_start : species_start + registered_variables.num_chemical_species
        ].set(species)
        diagnostics["T_midplane"] = _replicate(temperature[mid_x:, mid_y, mid_z], sharding)
        diagnostics["T_zaxis"] = _replicate(temperature[mid_x, mid_y, mid_z:], sharding)
        del species, temperature
    del rho_total, ux, uy, uz, P_total

    return initial_state, diagnostics


def plot_ic_diagnostics(config, diagnostics):
    """Print the IC summary and render the two IC figures. Rank 0, eager.

    Takes the (already gathered, host-resident) diagnostics returned by
    :func:`_build_ic_fields`; the rotation curve is analytic and is simply
    recomputed here rather than carried out of the jit.
    """
    if not RANK0:
        return

    # On the host CPU, not the GPU: everything below is rank-0-only eager jnp,
    # so on the GPU rank 0 would compile programs no other rank compiles. Job
    # 68965 hung for 20 min with every rank inside the XLA compile of the t=0
    # frame right after this, a cross-process wait (see XLA_FLAGS in
    # _site_env.sh); keep the ranks' GPU compile histories identical.
    try:
        host = jax.default_device(jax.local_devices(backend="cpu")[0])
    except RuntimeError:  # JAX_PLATFORMS without cpu
        host = contextlib.nullcontext()
    with host:
        _plot_ic_diagnostics(config, diagnostics)


def _plot_ic_diagnostics(config, diagnostics):
    """Body of :func:`plot_ic_diagnostics` (rank 0, default device = CPU)."""
    x1, _, z1 = _ic_axes(config)
    dx = dz = config.grid_spacing
    mid_x = config.num_cells.x // 2
    mid_z = config.num_cells.z // 2
    pc_per_code = code_length.to(u.pc).value
    H_gas = float(diagnostics["H_gas"])

    rprint(f"Cell size dz               = {dz * pc_per_code:8.1f} pc")
    rprint(f"Central gas scale height H = {H_gas * pc_per_code:8.1f} pc")
    rprint(f"Cells per gas scale height = {H_gas / dz:8.2f}")
    if SMOOTHING_SIGMA_CELLS > 0:
        rprint(
            f"Applied HSE-preserving smoothing: sigma = {SMOOTHING_SIGMA_CELLS} cells"
        )
    rprint(f"P_total min: {float(diagnostics['P_total_min']):.3e} code units")
    rprint(f"P_total max: {float(diagnostics['P_total_max']):.3e} code units")
    for name in ("density", "velocity_x", "velocity_y", "velocity_z", "pressure"):
        rprint(
            f"Initial {name + ' min:':<15} {float(diagnostics[name + '_min']):.3e}"
        )
        rprint(
            f"Initial {name + ' max:':<15} {float(diagnostics[name + '_max']):.3e}"
        )

    if MHD:
        B_mid = np.asarray(diagnostics["B_midplane_uG"])
        beta_mid = np.asarray(diagnostics["beta_midplane"])
        pc_x = np.asarray(x1[mid_x:]) * pc_per_code
        rprint(
            f"MHD IC ({B_GEOMETRY}, beta={B_BETA:g}"
            + (f", B0_z={B0_UG:g} uG" if B_GEOMETRY != "toroidal" else "")
            + "): "
            f"max|B| = {float(diagnostics['B_max_uG']):.1f} uG, "
            f"E_mag = {float(diagnostics['magnetic_energy']):.4e} code"
        )
        for R_pc in (100, 300, 1000, 2000, 3000, 4000):
            i = int(np.argmin(np.abs(pc_x - R_pc)))
            rprint(
                f"  midplane R = {pc_x[i]:6.0f} pc: |B| = {B_mid[i]:7.2f} uG, "
                f"beta = {beta_mid[i]:.3g}"
            )
        B_z_axis = np.asarray(diagnostics["B_zaxis_uG"])
        z_pc = np.asarray(z1[mid_z:]) * pc_per_code
        for z_target in (0, 200, 500, 1000, 3000):
            k = int(np.argmin(np.abs(z_pc - z_target)))
            rprint(f"  z-axis z = {z_pc[k]:6.0f} pc: |B| = {B_z_axis[k]:7.2f} uG")

    # ---- Diagnostic plot: rotation curve (midplane), from 1D potential slices ----
    x_full = x1
    r_line = jnp.maximum(jnp.abs(x_full), 0.25 * dx)
    z_zero = jnp.zeros_like(r_line)
    Phi_disk_line = Phi_disk_function(r_line, z_zero)
    Phi_halo_line = Phi_halo_function(r_line)

    dPhi_disk_dx = jnp.gradient(Phi_disk_line, dx)
    dPhi_halo_dx = jnp.gradient(Phi_halo_line, dx)
    dPhi_total_dx = dPhi_disk_dx + dPhi_halo_dx

    # v_circ = sign(x) * sqrt(|x * dPhi/dx|)
    v_disk_rot = jnp.sign(x_full) * jnp.sqrt(jnp.maximum(jnp.abs(x_full * dPhi_disk_dx), 0))
    v_halo_rot = jnp.sign(x_full) * jnp.sqrt(jnp.maximum(jnp.abs(x_full * dPhi_halo_dx), 0))
    v_total_rot = jnp.sign(x_full) * jnp.sqrt(jnp.maximum(jnp.abs(x_full * dPhi_total_dx), 0))

    v_to_kms = code_velocity.to(u.km / u.s).value

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(x_full, v_total_rot * v_to_kms, "b-", linewidth=1.5, label="combined")
    ax.plot(x_full, v_disk_rot * v_to_kms, color="orange", linestyle="-.", linewidth=1.5, label="disk")
    ax.plot(x_full, v_halo_rot * v_to_kms, "g--", linewidth=1.5, label="halo")
    ax.set_xlim(-5, 5)
    ax.set_ylim(-200, 200)
    ax.set_xlabel("r [kpc]")
    ax.set_ylabel(r"$v_{\rm circ}$ [km s$^{-1}$]")
    ax.legend()
    ax.set_title("Rotation curve (midplane)")
    plt.tight_layout()
    plt.savefig(_run_fig("rotation_curve.png"), dpi=300)
    plt.close(fig)

    # ---- Diagnostic plot: density and temperature profiles ----
    y_mid = _ic_axes(config)[1][config.num_cells.y // 2]
    R_kpc = jnp.sqrt(x1[mid_x:] ** 2 + y_mid**2)
    z_kpc = z1[mid_z:]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6, 10))
    ax1.plot(R_kpc, diagnostics["n_midplane"], "b--", linewidth=2, label="xy-plane")
    ax1.plot(z_kpc, diagnostics["n_zaxis"], "r:", linewidth=2, label="z-axis")
    ax1.set_xscale("log")
    ax1.set_yscale("log")
    ax1.set_xlim(1e-2, 1e1)
    ax1.set_ylim(1e-4, 1e3)
    ax1.set_xlabel("r [kpc]")
    ax1.set_ylabel(r"n [cm$^{-3}$]")
    ax1.legend()
    ax1.set_title("Density profiles")

    ax2.plot(R_kpc, physical_temperature(diagnostics["T_midplane"]), "b--", linewidth=2, label="xy-plane")
    ax2.plot(z_kpc, physical_temperature(diagnostics["T_zaxis"]), "r:", linewidth=2, label="z-axis")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(1e-2, 1e1)
    ax2.set_ylim(1e3, 1e7)
    ax2.set_xlabel("r [kpc]")
    ax2.set_ylabel("T [K]")
    ax2.legend()
    ax2.set_title("Temperature profiles")

    plt.tight_layout()
    plt.savefig(_run_fig("initial_profiles.png"), dpi=300)
    plt.close(fig)


def build_simulation_params(Phi_total):
    """The SimulationParams shared by the in-situ and file IC paths."""
    return SimulationParams(
        t_end=END_TIME.to(code_units.code_time).value,
        C_cfl=CFL,
        gamma=gamma,
        # Floors ~2 orders below the ambient box minimums (min_rho~8e-3,
        # min_P~3e-3), not the dynamically-zero 1e-14 default: a wind-cavity
        # cell floored to 1e-14 next to a 3e-3 neighbour is a ~1e11 pressure
        # ratio, whose flux evacuates the cell in one step -> NaN. These floors
        # cap that gradient while leaving the rarefied cavity room to form.
        minimum_density=1e-4,
        minimum_pressure=1e-5,
        gravitational_potential=Phi_total,
        cgols_wind_params=build_cgols_wind_params(),
        **_cooling_params_kwargs(),
        **(dict(chemistry_params=chemistry_setup().params) if CHEMISTRY else {}),
    )


def build_initial_conditions(sharding=None, save_potential=None):
    """Build the simulation IC and return the four objects time_integration needs.

    With a ``sharding`` the whole field build runs inside ONE jit with
    ``out_shardings``, so every device (and, multi-process, every process) only
    ever materialises its own shard: at 2048^2 x 4096 the state is 344 GB and the
    potential 69 GB, neither of which fits on a device or in a node's RAM.
    Without a sharding this is the original eager single-device build.

    ``save_potential`` defaults to the file-IC mode (CGOLS_IC_MODE=file), where
    the .npy pair is the artefact the solver run later loads.
    """
    config, registered_variables = build_config()
    if save_potential is None:
        save_potential = not INSITU_IC

    # Two jits, not one: see _build_ic_fields on why the potential must come
    # out of its own (identically-compiled) build.
    Phi_total = build_external_potential(config, sharding)

    # Host side, before the build is traced; cached on disk after the first run.
    chemistry_table = chemistry_equilibrium_table() if CHEMISTRY else None

    def _build(Phi):
        return _build_ic_fields(config, registered_variables, Phi, sharding, chemistry_table)

    if sharding is None:
        initial_state, diagnostics = _build(Phi_total)
    else:
        replicated = jax.NamedSharding(sharding.mesh, P())
        struct = jax.eval_shape(_build, Phi_total)
        out_shardings = (sharding, jax.tree.map(lambda _: replicated, struct[1]))
        initial_state, diagnostics = jax.jit(_build, out_shardings=out_shardings)(
            Phi_total
        )

    plot_ic_diagnostics(config, diagnostics)

    params = build_simulation_params(Phi_total)
    if save_potential:
        jnp.save(_ic_potential_path(), Phi_total)
    del Phi_total

    config = finalize_cgols_config(config, initial_state.shape)

    return initial_state, config, params, registered_variables


def load_initial_conditions():
    """Load the initial state and config from disk, for post-processing without re-running the IC build."""
    config, registered_variables = build_config()
    try:
        initial_state = jnp.load(_ic_state_path())
        Phi_total = jnp.load(_ic_potential_path())
    except FileNotFoundError as e:
        raise FileNotFoundError(
            f"No initial conditions for CGOLS_DIM={RESOLUTION} (missing {e.filename}). "
            f"Build them once with: CGOLS_CREATE_IC=1 CGOLS_DIM={RESOLUTION} python cgols.py"
        ) from e
    expected = (RESOLUTION, RESOLUTION, 2 * RESOLUTION)
    if initial_state.shape[1:] != expected:
        raise ValueError(
            f"IC file {_ic_state_path()} has grid {initial_state.shape[1:]} but "
            f"CGOLS_DIM={RESOLUTION} expects {expected} - wrong CGOLS_IC_TAG?"
        )
    if X64 and initial_state.dtype != jnp.float64:
        # A float32 IC file under CGOLS_X64=1 (e.g. CGOLS_IC_TAG=_d<dim>):
        # upcast, so only the solver precision differs from the float32 run.
        rprint(
            f"[precision] upcasting {initial_state.dtype} IC file "
            f"{_ic_state_path()} to float64"
        )
        initial_state = initial_state.astype(jnp.float64)
        Phi_total = Phi_total.astype(jnp.float64)
    config = finalize_cgols_config(config, initial_state.shape)
    return initial_state, config, build_simulation_params(Phi_total), registered_variables


# ---------------------------------------------------------------------------
# Intermediate snapshots (host-offloaded, for the animation / wind time-series)
# ---------------------------------------------------------------------------
SNAPSHOTS_DIR = _here(f"cgols_snapshots{RUN_TAG}")


def make_snapshot_callable(
    config, registered_variables, out_dir=SNAPSHOTS_DIR, sharding=None
):
    """Build the snapshot callable that streams frames to disk during the run.

    Returns the callable; pass it as the 5th argument to ``time_integration``.
    Pass the run's ``sharding`` so the operands handed to the host callback are
    explicitly all-gathered (see ``_replicated``) and only rank 0 writes.
    Each frame is written to ``out_dir/frame_NNNN.npz`` *immediately* inside the
    callback - it is NOT accumulated in host RAM and flushed at the end. Two
    reasons:
      1. Memory: an end-of-run flush would hold all ``num_snapshots`` frames in
         host RAM until the run finishes (~5 MB/frame). Streaming keeps only one
         frame alive at a time.
      2. Crash-robustness: if a run dies (blow-up, OOM, node failure), an
         end-of-run flush would lose every snapshot; streaming means each frame
         already on disk survives, so the evolution up to the crash can still
         be analysed and animated.

    What crosses to the host is only thin 2D planes (edge-on / face-on density and
    temperature) and a 1D vertical mass-flux profile - never the full 3D state
    (~5 GB; keeping ``num_snapshots`` of those on-device via ``return_snapshots`` +
    ``return_states`` would OOM, which is why we use the callback path).

    The state handed to the callable is the *padded* state (the callback path does
    not unpad, unlike ``return_snapshots``); we slice the physical interior out of
    it directly with the ghost offset, which also avoids a full-volume unpad copy.
    """
    out_dir = _here(out_dir)
    g = config.num_ghost_cells
    dim_x, dim_y, dim_z = config.num_cells.x, config.num_cells.y, config.num_cells.z

    # Physical mid-plane indices in *padded* coordinates, and an upper-slice bound
    # that also works when g == 0 (periodic roll).
    my = g + dim_y // 2
    mz = g + dim_z // 2
    hi = -g if g > 0 else None

    code_density_cgs = (code_mass / code_length**3).to(u.g / u.cm**3).value
    m_p_cgs = m_p.to(u.g).value
    n_factor = code_density_cgs / (mu * m_p_cgs)
    code_time_myr = (1 * code_units.code_time).to(u.Myr).value
    dx = config.box_size.x / dim_x
    dy = config.box_size.y / dim_y
    code_mdot_to_msun_per_yr = (code_mass / code_units.code_time).to(u.M_sun / u.yr).value

    # Radial-velocity slice support (the middle panels of Figs 1/2 in
    # arXiv:1803.01005): unit vectors r_hat on the edge-on plane. The y = 0
    # plane sits half a cell off the axis, so the y-contribution to v_r there
    # is O(dy/2r) and is dropped; r is clamped to half a cell so the origin
    # cell stays finite.
    code_velocity_kms = (1 * code_units.code_velocity).to(u.km / u.s).value
    x_c = (jnp.arange(dim_x) + 0.5) * dx - config.box_size.x / 2
    z_c = (jnp.arange(dim_z) + 0.5) * (config.box_size.z / dim_z) - config.box_size.z / 2
    X_plane = x_c[:, None]
    Z_plane = z_c[None, :]
    R_plane = jnp.maximum(jnp.sqrt(X_plane**2 + Z_plane**2), 0.5 * dx)

    # Orbax full-state checkpoints are multi-GB, so they go to the bulk-data
    # dir (scratch), separate from the small frame files.
    ckpt_dir = _data(f"cgols_checkpoints{RUN_TAG}")

    # Fresh output directories: drop any frames from a previous run so they
    # cannot be mixed into this run's animation / forensics. On a cold start
    # also clear old checkpoint step dirs (and legacy npz checkpoints):
    # leftover steps would make the TO_DISK driver continue their numbering and
    # skip the t=0 frame. On a resume (CGOLS_RESTART_FROM) the history must
    # stay - the numbering continues from it.
    #
    # Rank 0 only, with a barrier after: unguarded, rank 5 would rmtree the
    # checkpoint directory rank 0 is already writing into. The barrier is a
    # collective, so it sits OUTSIDE the RANK0 branch - every rank must reach
    # it - and it must happen before the TO_DISK driver's first latest_step()
    # read, which is itself a collective over this directory.
    #
    # A leg resumed into the same run tag keeps the earlier legs' frames and
    # appends to them (see the frame counter below).
    if RANK0:
        os.makedirs(out_dir, exist_ok=True)
        if not RESTART_FROM:
            for f in glob.glob(os.path.join(out_dir, "frame_*.npz")):
                os.remove(f)
        if CHECKPOINT_EVERY:
            os.makedirs(ckpt_dir, exist_ok=True)
            if not RESTART_FROM:
                for entry in glob.glob(os.path.join(ckpt_dir, "*")):
                    if os.path.isdir(entry):
                        shutil.rmtree(entry, ignore_errors=True)
                    else:
                        os.remove(entry)
    barrier("cgols:output-dirs-ready")

    # Host-side frame counter for the filename. The callback may fire unordered, so
    # filenames are not assumed to be time-ordered; each file stores its own time
    # and the loader sorts by it.
    # A resumed leg continues after the highest existing frame number.
    _existing = [
        int(os.path.basename(f)[6:10])
        for f in glob.glob(os.path.join(out_dir, "frame_[0-9][0-9][0-9][0-9].npz"))
    ]
    counter = {"i": max(_existing) + 1 if _existing else 0}

    # Emission maps (CGOLS_EMISSION_FRAMES): the line-of-sight axes of the
    # (x, y, z) interior, 1 -> x-z map, 0 -> y-z map.
    emission_axes = {"0": (), "y": (1,), "xy": (1, 0)}[EMISSION_FRAMES]
    if emission_axes:
        emission_settings = EmissionMapSettings(projection_axes=emission_axes)
        emission_unit_conversions = emission_conversions(code_units, mu)
        xray_table = load_xray_emissivity_table()

    def _save_frame(time, n_xz, T_xz, n_xy, mdot_z, vr_xz, emission, extras):
        # jax.debug.callback fires on every process with the same (explicitly
        # all-gathered, see _replicated below) global planes; one writer only,
        # or 32 ranks race on frame_NNNN.npz.
        if not RANK0:
            return
        i = counter["i"]
        counter["i"] += 1
        # np.savez (uncompressed) keeps the per-frame write cheap; the per-run
        # total is ~300 MB of disk, trivial next to the .npy states.
        np.savez(
            os.path.join(out_dir, f"frame_{i:04d}.npz"),
            time_myr=np.float32(float(time) * code_time_myr),
            n_xz=np.asarray(n_xz, dtype=np.float32),
            T_xz=np.asarray(T_xz, dtype=np.float32),
            n_xy=np.asarray(n_xy, dtype=np.float32),
            mdot_z=np.asarray(mdot_z, dtype=np.float32),
            vr_xz=np.asarray(vr_xz, dtype=np.float32),
            **{
                f"emission_{name}": np.asarray(emission_map, dtype=np.float32)
                for name, emission_map in emission.items()
            },
            # MHD and chemistry products, by name
            **{
                name: np.asarray(value, dtype=np.float32)
                for name, value in extras.items()
            },
        )
        if "element_error" in extras:
            errors = np.asarray(extras["element_error"], dtype=np.float64)
            names = chemistry_setup().config.species_element_names
            worst = int(np.argmax(np.nan_to_num(errors, nan=np.inf)))
            rprint(
                f"[chemistry] frame {i}, {float(time) * code_time_myr:.2f} Myr: atoms per unit mass within "
                f"{errors[worst]:.1e} of the run's composition (worst element: {names[worst]})"
                + ("  <-- the composition of some cells is WRONG" if not errors[worst] < 1.0e-6 else "")
            )

    # Rolling retention for the Orbax checkpoints (CGOLS_CHECKPOINT_EVERY > 0):
    # the TO_DISK driver writes one step dir per frame and never deletes; keep
    # only the newest CHECKPOINT_KEEP steps. Runs as a host callback after each
    # frame - the driver saves the checkpoint synchronously BEFORE invoking the
    # callable, so the newest step is always complete when we prune.
    def _prune_checkpoints():
        # Rank 0 only. NB this prunes *older* steps while the newest one has
        # already been committed by the (collective) Orbax save, so it never
        # races that save. It must stay outside any barrier pairing, since it
        # runs inside a debug callback whose ordering across ranks is not
        # guaranteed.
        if not RANK0:
            return
        steps = sorted(int(d) for d in os.listdir(ckpt_dir) if d.isdigit())
        # steps[:-0] would be empty, so KEEP=0 keeps everything; spell it out.
        old = steps[:-CHECKPOINT_KEEP] if CHECKPOINT_KEEP > 0 else []
        for step in old:
            if CHECKPOINT_ARCHIVE_EVERY and step % CHECKPOINT_ARCHIVE_EVERY == 0:
                continue
            shutil.rmtree(os.path.join(ckpt_dir, str(step)), ignore_errors=True)

    def _replicated(x):
        """Force an all-gather so the host callback sees the GLOBAL array.

        ``jax.debug.callback`` fires once per device, and what the host
        receives for a *sharded* operand is that device's shard, not the global
        array - a frame would silently contain a half-plane of real data next
        to garbage. An explicit replication constraint makes the all-gather
        happen inside the jit, where it is legal. The planes are small (three
        2048x4096 @ 33.5 MB + one 2048x2048 @ 16.8 MB ~ 117 MB per frame,
        ~7 GB over a 61-frame run; the twelve emission maps of
        CGOLS_EMISSION_FRAMES=xy add 403 MB per frame at 2048), so the gather
        is not a cost concern.
        """
        if sharding is None:
            return x
        return jax.lax.with_sharding_constraint(
            x, jax.NamedSharding(sharding.mesh, P())
        )

    field_to_microgauss = _code_field_to_microgauss()
    if CHEMISTRY:
        import cgols_chemistry

    def _magnetic_frame_products(state, registered_variables, P_xz, my, g, hi):
        """The MHD frame entries (see the note in ``snapshot_callable``)."""
        magnetic_index = registered_variables.magnetic_index
        face_index = registered_variables.interface_magnetic_field_index
        B_x = state[magnetic_index.x]
        B_y = state[magnetic_index.y]
        B_z = state[magnetic_index.z]
        B_x_xz = B_x[g:hi, my, g:hi]
        B_y_xz = B_y[g:hi, my, g:hi]
        B_z_xz = B_z[g:hi, my, g:hi]
        magnetic_pressure_xz = 0.5 * (B_x_xz**2 + B_y_xz**2 + B_z_xz**2)

        magnetic_energy_density = 0.5 * (
            B_x[g:hi, g:hi, g:hi] ** 2
            + B_y[g:hi, g:hi, g:hi] ** 2
            + B_z[g:hi, g:hi, g:hi] ** 2
        )
        max_field = jnp.sqrt(2.0 * jnp.max(magnetic_energy_density))

        # Divergence of the face field on the padded grid, then masked: the
        # sixth-order stencil wraps around the padded box, so only cells at
        # least three cells inside the ghost layer are meaningful at all.
        divergence = jnp.abs(
            _interface_field_divergence(
                state[face_index.x], state[face_index.y], state[face_index.z], dx
            )
        )
        physical = jnp.ones(divergence.shape, dtype=bool)
        deep_interior = jnp.ones(divergence.shape, dtype=bool)
        for axis, size in enumerate(divergence.shape):
            index = jax.lax.broadcasted_iota(jnp.int32, divergence.shape, axis)
            physical &= (index >= g) & (index < size - g)
            deep_interior &= (index >= g + 3) & (index < size - g - 3)
        normalisation = dx / jnp.maximum(max_field, 1e-30)

        return {
            "B_xz_uG": jnp.sqrt(2.0 * magnetic_pressure_xz) * field_to_microgauss,
            "beta_xz": P_xz / jnp.maximum(magnetic_pressure_xz, 1e-30),
            "Bx_xz_uG": B_x_xz * field_to_microgauss,
            "By_xz_uG": B_y_xz * field_to_microgauss,
            "Bz_xz_uG": B_z_xz * field_to_microgauss,
            "magnetic_energy": jnp.sum(magnetic_energy_density) * dx**3,
            "max_B_uG": max_field * field_to_microgauss,
            "divB_rel_interior": jnp.max(jnp.where(deep_interior, divergence, 0.0))
            * normalisation,
            "divB_rel_all": jnp.max(jnp.where(physical, divergence, 0.0)) * normalisation,
        }

    def snapshot_callable(time, state, registered_variables):
        rho = state[registered_variables.density_index]
        P_gas = state[registered_variables.pressure_index]
        vx = state[registered_variables.velocity_index.x]
        vz = state[registered_variables.velocity_index.z]

        if CHECKPOINT_EVERY:
            jax.debug.callback(_prune_checkpoints, partitioned=CALLBACK_PARTITIONED)

        # Edge-on (x-z, y=0) and face-on (x-y, z=0) physical slices.
        rho_xz = rho[g:hi, my, g:hi]   # (dim_x, dim_z)
        P_xz = P_gas[g:hi, my, g:hi]
        rho_xy = rho[g:hi, g:hi, mz]   # (dim_x, dim_y)

        n_xz = rho_xz * n_factor
        T_xz = P_xz / rho_xz * T_factor
        n_xy = rho_xy * n_factor

        # Chemistry run: the temperature is the one of the particles the
        # network carries (not the mu = 0.6 one), and the frame also stores the
        # abundance of every species on the edge-on plane.
        chemistry = {}
        if CHEMISTRY:
            species_start = registered_variables.chemistry_species_index
            species_stop = species_start + registered_variables.num_chemical_species
            T_xz, chemistry = cgols_chemistry.frame_products(
                state[species_start:species_stop, g:hi, my, g:hi], P_xz, chemistry_setup()
            )
            # The element content of the worst cell of the whole grid against
            # the composition of the run: round-off unless the coupling is
            # broken (cgols_chemistry.element_errors).
            chemistry["element_error"] = cgols_chemistry.element_errors(
                state[species_start:species_stop, g:hi, g:hi, g:hi],
                rho[g:hi, g:hi, g:hi],
                chemistry_setup(),
            )
            if CHEM_FUV:
                # The radiation field of the cells of the plane, J / J_0, as
                # the reaction is given it (the one-cell-thick slab of the
                # plane has the columns along z that the disk term needs).
                _setup = chemistry_setup()
                _plane = SimpleNamespace(
                    cell_centers_x=x_c + config.box_size.x / 2,
                    cell_centers_y=jnp.asarray([(my - g + 0.5) * dy]),
                    cell_centers_z=z_c + config.box_size.z / 2,
                )
                chemistry["fuv_xz"] = fuv_radiation_field(
                    rho[g:hi, my : my + 1, g:hi],
                    P_gas[g:hi, my : my + 1, g:hi],
                    _setup.params.fuv_source_params,
                    _setup.config.radiation_attenuation,
                    _setup.config.radiation_disk_source,
                    _plane,
                    time,
                    num_ghost_cells=0,  # the plane was cut without them
                )[:, 0, :]
            # the whole grid: column densities of HI, H2 and HII, the face-on plane, and the outflow
            # split by temperature phase and by the form of the hydrogen
            # (cgols_chemistry.frame_products_3d)
            chemistry.update(
                cgols_chemistry.frame_products_3d(
                    state[species_start:species_stop, g:hi, g:hi, g:hi],
                    rho[g:hi, g:hi, g:hi],
                    vz[g:hi, g:hi, g:hi],
                    P_gas[g:hi, g:hi, g:hi],
                    chemistry_setup(),
                    mid_z=dim_z // 2,
                    cell_size_cm=float(dx * (1 * code_length).to(u.cm).value),
                    mass_flux_to_msun_per_yr=float(dx * dy * code_mdot_to_msun_per_yr),
                )
            )

        # Edge-on radial velocity v_r = v . r_hat in km/s (paper Figs 1/2
        # middle panels).
        vr_xz = (
            (vx[g:hi, my, g:hi] * X_plane + vz[g:hi, my, g:hi] * Z_plane)
            / R_plane
            * code_velocity_kms
        )

        # Net vertical mass flux per z-plane, Mdot(z) = sum_xy(rho*v_z)*dx*dy, in
        # Msun/yr. Reduces the interior over (x, y) -> a length-dim_z line; XLA
        # fuses the slice*multiply*reduce so no full 3D temporary is materialised.
        # Already a full reduction over both split axes, but constrained too so
        # every callback operand is explicitly replicated.
        mdot_z = (
            jnp.sum(rho[g:hi, g:hi, g:hi] * vz[g:hi, g:hi, g:hi], axis=(0, 1))
            * (dx * dy)
            * code_mdot_to_msun_per_yr
        )

        # Edge-on emission maps, full line-of-sight sums over the interior in
        # physical units (keys and units: emission.MAP_UNITS). Like mdot_z
        # these are reductions over a (possibly) split axis, so the sharded
        # run lowers them to a partial sum per device plus one all-reduce.
        emission = {}
        if emission_axes:
            emission = emission_maps(
                rho[g:hi, g:hi, g:hi],
                P_gas[g:hi, g:hi, g:hi],
                emission_unit_conversions,
                xray_table,
                dx,
                emission_settings,
                # chemistry: the temperature, electrons and H+ of the network, not the mu = 0.6 gas
                gas=(
                    cgols_chemistry.emission_gas(
                        state[species_start:species_stop, g:hi, g:hi, g:hi],
                        P_gas[g:hi, g:hi, g:hi],
                        chemistry_setup(),
                    )
                    if CHEMISTRY
                    else None
                ),
            )

        # MHD frame products (CGOLS_MHD=1; none otherwise, so the hydro frames
        # are unchanged): edge-on |B| (uG), plasma beta and the three field
        # components (for the field-geometry streamlines), the total magnetic
        # energy, and max |div B| dx / max |B| of the face field over the deep
        # interior and over every physical cell. The divergence is the sixth-
        # order one that constrained transport preserves; the boundary layer
        # is reported separately because the open ghost fill of the face
        # fields is not CT-consistent there.
        magnetic = {}
        if MHD:
            magnetic = _magnetic_frame_products(
                state, registered_variables, P_xz, my, g, hi
            )

        jax.debug.callback(
            _save_frame,
            time,
            _replicated(n_xz),
            _replicated(T_xz),
            _replicated(n_xy),
            _replicated(mdot_z),
            _replicated(vr_xz),
            {name: _replicated(emission_map) for name, emission_map in emission.items()},
            {
                name: _replicated(value)
                for name, value in {**magnetic, **chemistry}.items()
            },
            partitioned=CALLBACK_PARTITIONED,
        )

    return snapshot_callable


def load_snapshots(out_dir=SNAPSHOTS_DIR):
    """Load the streamed per-frame ``.npz`` files into time-sorted stacked arrays.

    Returns a dict with ``time_myr`` and the stacked ``n_xz``/``T_xz``/``n_xy``/
    ``mdot_z`` arrays (snapshot axis first), or ``None`` if no frames exist. Runs
    in the analysis process (no GPU), so stacking all frames in host RAM is fine.
    """
    files = sorted(glob.glob(os.path.join(_here(out_dir), "frame_*.npz")))
    if not files:
        return None
    frames = [np.load(f) for f in files]
    order = np.argsort([float(fr["time_myr"]) for fr in frames])
    frames = [frames[i] for i in order]
    out = {
        "time_myr": np.array([float(fr["time_myr"]) for fr in frames], dtype=np.float32),
        "n_xz": np.stack([fr["n_xz"] for fr in frames]),
        "T_xz": physical_temperature(np.stack([fr["T_xz"] for fr in frames])),
        "n_xy": np.stack([fr["n_xy"] for fr in frames]),
        "mdot_z": np.stack([fr["mdot_z"] for fr in frames]),
    }
    # Frames written since the callable also stores the edge-on radial
    # velocity carry vr_xz; older frame sets simply do not have the key.
    if all("vr_xz" in fr.files for fr in frames):
        out["vr_xz"] = np.stack([fr["vr_xz"] for fr in frames])
    # MHD runs (CGOLS_MHD=1) also store the magnetic slices and scalars.
    for key in (
        "B_xz_uG", "beta_xz", "Bx_xz_uG", "By_xz_uG", "Bz_xz_uG",
        "magnetic_energy", "max_B_uG", "divB_rel_interior", "divB_rel_all",
    ):
        if all(key in fr.files for fr in frames):
            out[key] = np.stack([fr[key] for fr in frames])
    return out


# ---------------------------------------------------------------------------
# Post-simulation analysis
# ---------------------------------------------------------------------------
def analyse_results(final_state, config, registered_variables, initial_state=None):
    """Static-equilibrium check + vertical-velocity diagnostic.

    Wrapped in a function so the recomputed grid and the plot scratch arrays
    are released once the figures are written.

    If `initial_state` is None (e.g. when `time_integration` was called with
    `donate_state=True` and the buffer was donated), the function skips the
    initial-vs-final comparisons and shows final-state-only diagnostics.
    """
    have_initial = initial_state is not None
    
    rprint(jax.devices()[0].memory_stats())
    rprint({k: v.shape for k, v in zip(['rho','P'], (final_state[registered_variables.density_index], 
                                                    final_state[registered_variables.pressure_index]))})

    # ---- Recompute the grid we need for the plots ----
    L_x = config.box_size.x
    L_y = config.box_size.y
    L_z = config.box_size.z

    # Same coordinates get_helper_data would build, without the (N, N, 2N, 3)
    # meshgrid + its moveaxis copy (208 GB each at 2048).
    X_c, Y_c, Z_c = _ic_coordinates(config, None)
    R_cyl = jnp.sqrt(X_c**2 + Y_c**2)

    dim_x, dim_y, dim_z = final_state.shape[1:4]
    mid_x = dim_x // 2
    mid_y = dim_y // 2
    mid_z = dim_z // 2

    code_density_cgs = (code_mass / code_length**3).to(u.g / u.cm**3).value
    m_p_cgs = m_p.to(u.g).value
    v_to_kms = code_velocity.to(u.km / u.s).value

    R_kpc = R_cyl[mid_x:, mid_y, mid_z]
    z_kpc = Z_c[mid_x, mid_y, mid_z:]
    del R_cyl

    # ---- Static-equilibrium check: compare the final state to the initial state ----
    def density_temperature_profiles(state):
        """Return (n_midplane, n_zaxis, T_midplane, T_zaxis) for a primitive state.

        Slice the 1-D midplane / z-axis lines out of rho and P *first*, then derive
        n and T on those lines, so the full-3D T and n arrays are never materialised.
        """
        rho = state[registered_variables.density_index]
        P = state[registered_variables.pressure_index]
        rho_mid, rho_z = rho[mid_x:, mid_y, mid_z], rho[mid_x, mid_y, mid_z:]
        P_mid, P_z = P[mid_x:, mid_y, mid_z], P[mid_x, mid_y, mid_z:]
        n_factor = code_density_cgs / (mu * m_p_cgs)
        return (
            rho_mid * n_factor,
            rho_z * n_factor,
            physical_temperature(P_mid / rho_mid * T_factor),
            physical_temperature(P_z / rho_z * T_factor),
        )

    n_mid_f, n_z_f, T_mid_f, T_z_f = density_temperature_profiles(final_state)
    jax.block_until_ready((n_mid_f, n_z_f, T_mid_f, T_z_f))

    if have_initial:
        n_mid_i, n_z_i, T_mid_i, T_z_i = density_temperature_profiles(initial_state)
        jax.block_until_ready((n_mid_i, n_z_i, T_mid_i, T_z_i))
        rho_i = initial_state[registered_variables.density_index]
        rho_f = final_state[registered_variables.density_index]
        rel_drift = jnp.abs(rho_f - rho_i) / jnp.maximum(jnp.abs(rho_i), 1e-30)
        rprint(f"Density drift over {END_TIME}: max = {rel_drift.max():.3e}, mean = {rel_drift.mean():.3e}")
        del rho_i, rho_f, rel_drift

    def _style_loglog(ax, xlabel, ylabel, ylim, title):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-2, 1e1)
        ax.set_ylim(*ylim)
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend()

    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(12, 10))

    if have_initial:
        ax1.plot(R_kpc, n_mid_i, "b-", linewidth=2, label="initial")
    ax1.plot(R_kpc, n_mid_f, "co", markersize=3, markevery=2, label="final")
    _style_loglog(ax1, "R [kpc]", r"n [cm$^{-3}$]", (1e-4, 1e3), "Density - midplane")

    if have_initial:
        ax2.plot(z_kpc, n_z_i, "r-", linewidth=2, label="initial")
    ax2.plot(z_kpc, n_z_f, "mo", markersize=3, markevery=3, label="final")
    _style_loglog(ax2, "z [kpc]", r"n [cm$^{-3}$]", (1e-4, 1e3), "Density - z-axis")

    if have_initial:
        ax3.plot(R_kpc, T_mid_i, "b-", linewidth=2, label="initial")
    ax3.plot(R_kpc, T_mid_f, "co", markersize=3, markevery=2, label="final")
    _style_loglog(ax3, "R [kpc]", "T [K]", (1e3, 1e7), "Temperature - midplane")

    if have_initial:
        ax4.plot(z_kpc, T_z_i, "r-", linewidth=2, label="initial")
    ax4.plot(z_kpc, T_z_f, "mo", markersize=3, markevery=3, label="final")
    _style_loglog(ax4, "z [kpc]", "T [K]", (1e3, 1e7), "Temperature - z-axis")

    suptitle = (
        f"Static check: initial vs final after t = {END_TIME}"
        if have_initial
        else f"Final state after t = {END_TIME}"
    )
    fig.suptitle(suptitle)
    plt.tight_layout()
    plt.savefig(_run_fig("static_check.png"), dpi=300)
    plt.close(fig)
    del n_mid_f, n_z_f, T_mid_f, T_z_f
    if have_initial:
        del n_mid_i, n_z_i, T_mid_i, T_z_i

    # ---- Diagnostic: vertical velocity (v_z) ----
    #
    # v_z starts at 0 everywhere. If the disk is out of (discrete) vertical
    # equilibrium it bounces/puffs, which shows up directly as growing |v_z|. The
    # left panel is the xy-plane rms of v_z vs height; the right panel is an x-z
    # slice of the final v_z (blue/red = down/up flows) so vertical outflow off the
    # disk is visible.
    vz_f = final_state[registered_variables.velocity_index.z]
    rprint(f"Final   |v_z| max: {float(jnp.abs(vz_f).max()) * v_to_kms:.3e} km/s")
    rprint(f"Final   |v_z| mean: {float(jnp.abs(vz_f).mean()) * v_to_kms:.3e} km/s")

    vz_rms_f = jnp.sqrt(jnp.mean(vz_f**2, axis=(0, 1))) * v_to_kms
    z_line = Z_c[mid_x, mid_y, :]

    if have_initial:
        vz_i = initial_state[registered_variables.velocity_index.z]
        rprint(f"Initial |v_z| max: {float(jnp.abs(vz_i).max()) * v_to_kms:.3e} km/s")
        vz_rms_i = jnp.sqrt(jnp.mean(vz_i**2, axis=(0, 1))) * v_to_kms

    fig, (axa, axb) = plt.subplots(1, 2, figsize=(13, 5))

    if have_initial:
        axa.plot(z_line, vz_rms_i, "k-", linewidth=1.5, label="initial")
    axa.plot(z_line, vz_rms_f, "r-", linewidth=1.5, label="final")
    axa.set_xlabel("z [kpc]")
    axa.set_ylabel(r"rms $v_z$ over xy-plane [km s$^{-1}$]")
    axa.set_title("Vertical velocity growth")
    axa.legend()

    vz_slice = np.asarray(vz_f[:, mid_y, :].T) * v_to_kms  # (dim_z, dim_x)
    extent = [
        float(X_c[0, mid_y, mid_z]),
        float(X_c[-1, mid_y, mid_z]),
        float(Z_c[mid_x, mid_y, 0]),
        float(Z_c[mid_x, mid_y, -1]),
    ]
    vmax = float(np.abs(vz_slice).max()) or 1.0
    im = axb.imshow(
        vz_slice, origin="lower", extent=extent, aspect="auto",
        cmap="RdBu_r", vmin=-vmax, vmax=vmax,
    )
    axb.set_xlabel("x [kpc]")
    axb.set_ylabel("z [kpc]")
    axb.set_title("Final $v_z$ (x-z slice, y=0)")
    plt.colorbar(im, ax=axb, label=r"$v_z$ [km s$^{-1}$]")

    plt.tight_layout()
    plt.savefig(_run_fig("vz_diagnostic.png"), dpi=300)
    plt.close(fig)

    # ---- Final-state morphology, phase diagram, vertical mass flux ----
    #
    # Four panels:
    #   (A) Edge-on (x-z) log density - shows disk puffing, fountains, halo asymmetries.
    #   (B) Face-on (x-y) log density - checks the disk stays axisymmetric (grid-aligned
    #       m=4 patterns would show here).
    #   (C) Mass-weighted log n - log T phase diagram - shows whether the disk and
    #       halo still occupy their two intended loci or have collapsed onto a single
    #       phase.
    #   (D) Net vertical mass flux Mdot(z) = sum_xy(rho * v_z) * dx * dy, in M_sun/yr -
    #       positive = upward mass transport. Quantifies any outflow / fountain.
    from matplotlib.colors import LogNorm

    rho_f = final_state[registered_variables.density_index]
    P_f = final_state[registered_variables.pressure_index]
    T_f = physical_temperature(P_f / rho_f * T_factor)
    n_f = rho_f * code_density_cgs / (mu * m_p_cgs)

    dx = L_x / dim_x
    dy = L_y / dim_y
    dz_cell = L_z / dim_z
    cell_volume = dx * dy * dz_cell  # code length^3
    code_mass_to_msun = code_mass.to(u.M_sun).value
    code_mdot_to_msun_per_yr = (code_mass / code_units.code_time).to(u.M_sun / u.yr).value

    rho_xz = np.asarray(rho_f[:, mid_y, :].T)  # (dim_z, dim_x)
    rho_xy = np.asarray(rho_f[:, :, mid_z].T)  # (dim_y, dim_x)
    extent_xz = [
        float(X_c[0, mid_y, mid_z]),
        float(X_c[-1, mid_y, mid_z]),
        float(Z_c[mid_x, mid_y, 0]),
        float(Z_c[mid_x, mid_y, -1]),
    ]
    extent_xy = [
        float(X_c[0, mid_y, mid_z]),
        float(X_c[-1, mid_y, mid_z]),
        float(Y_c[mid_x, 0, mid_z]),
        float(Y_c[mid_x, -1, mid_z]),
    ]

    # Mass-weighted phase histogram in solar masses per bin. Flattening 512*512*1024
    # cells is ~1 GB per array in float32; bump `stride` to 2 if RAM is tight.
    stride = 1
    sl = (slice(None, None, stride),) * 3
    cell_mass_msun = np.asarray(rho_f[sl]).ravel() * cell_volume * code_mass_to_msun * stride**3
    log_n_arr = np.log10(np.maximum(np.asarray(n_f[sl]).ravel(), 1e-30))
    log_T_arr = np.log10(np.maximum(np.asarray(T_f[sl]).ravel(), 1e-30))
    h, x_edges, y_edges = np.histogram2d(
        log_n_arr, log_T_arr,
        bins=(120, 120),
        range=[[-6, 4], [2, 8]],
        weights=cell_mass_msun,
    )
    del log_n_arr, log_T_arr, cell_mass_msun
    h_plot = np.where(h > 0, h, np.nan)

    mdot_z_f = np.asarray(jnp.sum(rho_f * vz_f, axis=(0, 1))) * float(dx * dy) * code_mdot_to_msun_per_yr
    mdot_z_i = None
    if have_initial:
        rho_i = initial_state[registered_variables.density_index]
        mdot_z_i = np.asarray(jnp.sum(rho_i * vz_i, axis=(0, 1))) * float(dx * dy) * code_mdot_to_msun_per_yr
        del rho_i
    z_full = np.asarray(Z_c[mid_x, mid_y, :])

    rho_max = float(rho_f.max())
    rho_floor = max(float(rho_f.min()), rho_max * 1e-6)
    del rho_f, P_f, T_f, n_f

    fig, ((axA, axB), (axC, axD)) = plt.subplots(2, 2, figsize=(13, 11))

    im_a = axA.imshow(
        rho_xz, origin="lower", extent=extent_xz, aspect="auto",
        cmap="magma", norm=LogNorm(vmin=rho_floor, vmax=rho_max),
    )
    axA.set_xlabel("x [kpc]")
    axA.set_ylabel("z [kpc]")
    axA.set_title(r"Final $\rho$ - edge-on (x-z, y=0)")
    plt.colorbar(im_a, ax=axA, label=r"$\rho$ [code units]")

    im_b = axB.imshow(
        rho_xy, origin="lower", extent=extent_xy, aspect="equal",
        cmap="magma", norm=LogNorm(vmin=rho_floor, vmax=rho_max),
    )
    axB.set_xlabel("x [kpc]")
    axB.set_ylabel("y [kpc]")
    axB.set_title(r"Final $\rho$ - face-on (x-y, z=0)")
    plt.colorbar(im_b, ax=axB, label=r"$\rho$ [code units]")

    im_c = axC.imshow(
        h_plot.T,
        origin="lower",
        extent=[x_edges[0], x_edges[-1], y_edges[0], y_edges[-1]],
        aspect="auto",
        cmap="viridis",
        norm=LogNorm(),
    )
    axC.set_xlabel(r"$\log_{10} n$ [cm$^{-3}$]")
    axC.set_ylabel(r"$\log_{10} T$ [K]")
    axC.set_title("Mass-weighted phase diagram (final)")
    plt.colorbar(im_c, ax=axC, label=r"M [$M_\odot$ / bin]")

    axD.axhline(0, color="0.6", linewidth=0.8)
    if mdot_z_i is not None:
        axD.plot(z_full, mdot_z_i, "k-", linewidth=1.0, label="initial")
    axD.plot(z_full, mdot_z_f, "r-", linewidth=1.5, label="final")
    axD.set_xlabel("z [kpc]")
    axD.set_ylabel(r"net $\dot M(z)$ [$M_\odot$ yr$^{-1}$]")
    axD.set_title("Net vertical mass flux through z-planes")
    axD.legend()

    plt.tight_layout()
    plt.savefig(_run_fig("extras.png"), dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Intermediate-snapshot analysis: animation + wind time-series
#
# These read the host-offloaded cgols_snapshots.npz (written by save_snapshots
# during the run) and need only matplotlib + numpy - no GPU. Call them from
# cgols_analyse.py alongside analyse_results.
# ---------------------------------------------------------------------------
def _snapshot_grid(config):
    """Centered cell-center coordinate lines (kpc) and imshow extents from config.

    code_length is 1 kpc, so code-unit box sizes are already kpc.
    """
    L_x, L_y, L_z = config.box_size.x, config.box_size.y, config.box_size.z
    dim_x, dim_y, dim_z = config.num_cells.x, config.num_cells.y, config.num_cells.z
    x = (np.arange(dim_x) + 0.5) * (L_x / dim_x) - L_x / 2
    y = (np.arange(dim_y) + 0.5) * (L_y / dim_y) - L_y / 2
    z = (np.arange(dim_z) + 0.5) * (L_z / dim_z) - L_z / 2
    extent_xz = [x[0], x[-1], z[0], z[-1]]
    extent_xy = [x[0], x[-1], y[0], y[-1]]
    return x, y, z, extent_xz, extent_xy


def load_run_clusters(snapshots_dir=SNAPSHOTS_DIR):
    """The cluster schedule a run wrote next to its frames, or None (model A/B)."""
    path = os.path.join(_here(snapshots_dir), "clusters.npz")
    if not os.path.exists(path):
        return None
    data = np.load(path)
    return CGOLSClusterParams(
        **{name: data[name] for name in CGOLSClusterParams._fields}
    )


def animate_wind_snapshots(config, snapshots_dir=SNAPSHOTS_DIR, out="wind_animation.gif", fps=12):
    """Animate the intermediate snapshots: edge-on n, edge-on T, face-on n.

    Builds a GIF with matplotlib's FuncAnimation + PillowWriter (the codebase's
    colab tutorial uses imageio, which is not installed here; this produces the
    same result with no extra dependency). Color norms are fixed across frames so
    the animation does not flicker.
    """
    from matplotlib.animation import FuncAnimation, PillowWriter
    from matplotlib.colors import LogNorm

    snapshots_dir, out = _here(snapshots_dir), _run_fig(out)
    data = load_snapshots(snapshots_dir)
    if data is None:
        rprint(f"No frames in {snapshots_dir}/ - run cgols.py first to produce snapshots.")
        return

    t = data["time_myr"]
    n_xz, T_xz, n_xy = data["n_xz"], data["T_xz"], data["n_xy"]
    n_frames = len(t)

    _, _, _, extent_xz, extent_xy = _snapshot_grid(config)
    r_inj = (INJ_RAD * u.pc).to(code_length).value  # injection-region radius, kpc

    # Fixed color ranges (≈6 decades, adapted to the data) so frames are comparable.
    n_max = float(np.nanmax(n_xz))
    n_norm = LogNorm(vmin=max(n_max * 1e-6, 1e-6), vmax=n_max)
    T_max = float(np.nanmax(T_xz))
    T_norm = LogNorm(vmin=max(1e3, T_max * 1e-5), vmax=T_max)

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(15, 5.5))

    im_a = axA.imshow(n_xz[0].T, origin="lower", extent=extent_xz, aspect="auto",
                      cmap="magma", norm=n_norm)
    axA.set_xlabel("x [kpc]"); axA.set_ylabel("z [kpc]")
    axA.set_title(r"$n$ - edge-on (x-z, y=0)")
    plt.colorbar(im_a, ax=axA, label=r"n [cm$^{-3}$]")

    im_b = axB.imshow(T_xz[0].T, origin="lower", extent=extent_xz, aspect="auto",
                      cmap="inferno", norm=T_norm)
    axB.set_xlabel("x [kpc]"); axB.set_ylabel("z [kpc]")
    axB.set_title("T - edge-on (x-z, y=0)")
    plt.colorbar(im_b, ax=axB, label="T [K]")

    im_c = axC.imshow(n_xy[0].T, origin="lower", extent=extent_xy, aspect="equal",
                      cmap="magma", norm=n_norm)
    axC.set_xlabel("x [kpc]"); axC.set_ylabel("y [kpc]")
    axC.set_title(r"$n$ - face-on (x-y, z=0)")
    plt.colorbar(im_c, ax=axC, label=r"n [cm$^{-3}$]")

    # Mark the wind-injection region(s) on the spatial panels: the central
    # sphere, or the clusters alive at each frame's time (model C; the edge-on
    # panel shows their x-z projection, the slice itself is at y = 0).
    cluster_patches = []
    clusters = load_run_clusters(snapshots_dir)

    def _mark_injection(time_myr):
        if clusters is None:
            for ax in (axA, axC):
                ax.add_patch(plt.Circle((0, 0), r_inj, fill=False, color="cyan", lw=0.8, ls="--"))
            return
        for patch in cluster_patches:
            patch.remove()
        cluster_patches.clear()
        t_code = (time_myr * u.Myr).to(code_units.code_time).value
        xyz, _ = cluster_positions(clusters, t_code)
        r_c = float(clusters.cluster_radius)
        for x, y, z in xyz:
            for ax, centre in ((axA, (x, z)), (axC, (x, y))):
                cluster_patches.append(
                    ax.add_patch(plt.Circle(centre, r_c, fill=False, color="cyan", lw=0.6, ls="--"))
                )

    _mark_injection(t[0])
    suptitle = fig.suptitle(f"CGOLS wind - t = {t[0]:6.1f} Myr")
    plt.tight_layout()

    def _update(i):
        im_a.set_data(n_xz[i].T)
        im_b.set_data(T_xz[i].T)
        im_c.set_data(n_xy[i].T)
        if clusters is not None:
            _mark_injection(t[i])
        suptitle.set_text(f"CGOLS wind - t = {t[i]:6.1f} Myr")
        return im_a, im_b, im_c, suptitle

    anim = FuncAnimation(fig, _update, frames=n_frames, blit=False)
    anim.save(out, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    rprint(f"Wrote {out} ({n_frames} frames, t = {t[0]:.1f} -> {t[-1]:.1f} Myr)")


def plot_wind_timeseries(config, snapshots_dir=SNAPSHOTS_DIR, out="wind_timeseries.png"):
    """Quantitative wind diagnostics from the 1D vertical mass-flux snapshots.

    Left: net mass OUTflow rate through z = +/-H planes vs time (outward = +z above
    the disk, -z below, so total = Mdot(+H) - Mdot(-H)), for two fiducial heights.
    This is the quantity that sets the mass-loading factor eta = Mdot_out / SFR.

    Right: a (z, t) kymograph of the net vertical mass flux, which shows the wind
    front propagating away from the disk and the bipolar (anti)symmetry of the flow.
    """
    from matplotlib.colors import TwoSlopeNorm

    snapshots_dir, out = _here(snapshots_dir), _run_fig(out)
    data = load_snapshots(snapshots_dir)
    if data is None:
        rprint(f"No frames in {snapshots_dir}/ - run cgols.py first to produce snapshots.")
        return

    t = data["time_myr"]
    mdot_z = data["mdot_z"]  # (n_frames, dim_z), Msun/yr

    _, _, z, _, _ = _snapshot_grid(config)

    def outflow_through(H):
        """Total outward mass flux through the +/-H planes vs time, Msun/yr."""
        ip = int(np.argmin(np.abs(z - H)))
        im = int(np.argmin(np.abs(z + H)))
        return mdot_z[:, ip] - mdot_z[:, im]

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 5))

    for H, style in ((5.0, "b-"), (8.0, "r--")):
        axL.plot(t, outflow_through(H), style, lw=1.5, label=f"|z| = {H:.0f} kpc")
    axL.axhline(0, color="0.6", lw=0.8)
    axL.set_xlabel("t [Myr]")
    axL.set_ylabel(r"net outflow rate $\dot M_{\rm out}$ [$M_\odot$ yr$^{-1}$]")
    axL.set_title("Mass outflow rate vs time")
    axL.legend()

    vmax = float(np.nanmax(np.abs(mdot_z))) or 1.0
    im = axR.imshow(
        mdot_z.T, origin="lower", aspect="auto",
        extent=[t[0], t[-1], z[0], z[-1]],
        cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0.0, vmin=-vmax, vmax=vmax),
    )
    axR.set_xlabel("t [Myr]")
    axR.set_ylabel("z [kpc]")
    axR.set_title(r"net vertical mass flux $\dot M(z, t)$")
    plt.colorbar(im, ax=axR, label=r"$\dot M$ [$M_\odot$ yr$^{-1}$]")

    plt.tight_layout()
    plt.savefig(out, dpi=200)
    plt.close(fig)
    peak = float(np.nanmax(np.abs(outflow_through(5.0))))
    rprint(f"Wrote {out} (peak |outflow| through |z|=5 kpc: {peak:.2f} Msun/yr)")


def plot_paper_slices(
    config,
    snapshots_dir=SNAPSHOTS_DIR,
    target_times_myr=(10.0, 25.0, 50.0, 60.0),
    out=f"paper_slices_{FIG_RUN_DIR}.png",
    n_range=(1e-4, 1e3),
    T_range=(1e3, 10 ** 7.5),
    dpi=200,
    x_half=5.0,
    z_half=10.0,
    scalebar_kpc=1.0,
):
    """Replicate the paper's x-z density & temperature slices at fixed times.

    Schneider & Robertson 2018 (arXiv:1803.01008) show edge-on (x-z) hydrogen
    number-density and temperature slices of the central wind at a sequence of
    times. This builds the same layout from the streamed snapshots: a 2-row (n_H on
    top, T on bottom) by N-column (one per requested time) grid.

    The snapshots store the number density n = rho/(mu m_p), which is exactly
    the quantity the paper maps: despite the "n_h" colorbar label, Schneider &
    Robertson state "when converting between mass density rho and number density
    n, we take mu = 0.6 throughout" (their quoted rho_0,h = 3e3 Msun/kpc^3 <->
    n ~ 1e-3.5 cm^-3 confirms it). No hydrogen-fraction factor is applied - an
    earlier X_H * mu = 0.44 conversion here made every density panel 0.35 dex
    darker than the paper's. T is already in K.

    Defaults match the paper's colorbars exactly: log10(n_H [cm^-3]) in [-4, 3] and
    log10(T [K]) in [3.0, 7.5]. Pass ``n_range`` / ``T_range`` = (vmin, vmax) in
    linear units to override.

    For each target time the NEAREST available snapshot is used. Because this run is
    capped at END_TIME (~45 Myr), targets beyond the end (50, 60 Myr) fall back to
    the last available frame; that column's title flags the substitution and shows
    the actual frame time, so the comparison stays honest.
    """
    from matplotlib.colors import LogNorm

    snapshots_dir, out = _here(snapshots_dir), _paper_fig(out)
    data = load_snapshots(snapshots_dir)
    if data is None:
        rprint(f"No frames in {snapshots_dir}/ - run cgols.py first to produce snapshots.")
        return

    t = data["time_myr"]
    n_xz = data["n_xz"]  # already n = rho/(mu m_p), the paper's plotted quantity
    T_xz = data["T_xz"]
    _, _, _, extent_xz, _ = _snapshot_grid(config)
    t_max = float(t[-1])

    # Nearest available frame per requested time.
    idxs = [int(np.argmin(np.abs(t - tt))) for tt in target_times_myr]

    # Shared per-row color scales (paper colorbars by default; adapt if None).
    if n_range is None:
        n_max = max(float(np.nanmax(n_xz[i])) for i in idxs)
        n_norm = LogNorm(vmin=max(n_max * 1e-7, 1e-7), vmax=n_max)
    else:
        n_norm = LogNorm(vmin=n_range[0], vmax=n_range[1])
    if T_range is None:
        T_max = max(float(np.nanmax(T_xz[i])) for i in idxs)
        T_norm = LogNorm(vmin=max(1e3, T_max * 1e-5), vmax=T_max)
    else:
        T_norm = LogNorm(vmin=T_range[0], vmax=T_range[1])

    from matplotlib.ticker import MultipleLocator

    ncols = len(target_times_myr)
    # Frame the FULL domain to match Schneider & Robertson 2018: their Fig. 6 panels
    # span the whole 10 x 20 kpc box (x in [-5, 5], z in [-10, 10]), exactly our
    # box_size, so with x_half=5 / z_half=10 the frame is 1:1 with the paper -- no
    # crop. Panels come out 1:2 (x:z), the paper's aspect. Ticks are drawn like the
    # paper: unlabelled inward marks, with a scale bar carrying the physical scale
    # instead of numeric axis labels.
    fig, axes = plt.subplots(2, ncols, figsize=(2.7 * ncols, 9.5), squeeze=False,
                             constrained_layout=True)

    def _annotate(ax, label):
        """Paper-style overlays: time text (top-left) + scale bar (top-right).

        Both are placed in axes-fraction coordinates so they sit consistently
        regardless of the crop, and share one height so they read as a single
        row. The scale-bar length is converted to a fraction from the physical
        x-range (2*x_half kpc across the panel); the "1 kpc" label sits to the
        right of the bar, matched in size to the time label.
        """
        y = 0.95
        ax.text(0.09, y, label, transform=ax.transAxes, color="white",
                fontsize=8.5, ha="left", va="center")
        bar_frac = scalebar_kpc / (2 * x_half)  # 1 kpc as a fraction of panel width
        x0 = 0.695  # scale-bar cluster nudged ~0.75 kpc right of its previous 0.62
        x1 = x0 + bar_frac  # bar sits to the LEFT of its "1 kpc" label
        ax.plot([x0, x1], [y, y], "-", color="white", lw=0.8, transform=ax.transAxes)
        ax.text(x1 + 0.02, y, f"{scalebar_kpc:.0f} kpc", transform=ax.transAxes,
                color="white", fontsize=8.5, ha="left", va="center")

    for col, (tt, i) in enumerate(zip(target_times_myr, idxs)):
        axn, axT = axes[0, col], axes[1, col]
        im_n = axn.imshow(n_xz[i].T, origin="lower", extent=extent_xz, aspect="equal",
                          cmap="viridis", norm=n_norm)
        im_T = axT.imshow(T_xz[i].T, origin="lower", extent=extent_xz, aspect="equal",
                          cmap="inferno", norm=T_norm)

        # Paper-style in-panel time label (actual frame time). If the requested
        # target is past the (capped) run, note it on a smaller second line so the
        # comparison stays honest.
        label = f"{t[i]:.0f} Myr"
        if tt > t_max + 1e-6:
            label += f"\n(req. {tt:.0f})"

        for ax in (axn, axT):
            ax.set_xlim(-x_half, x_half)
            ax.set_ylim(-z_half, z_half)
            # Paper look: unlabelled inward tick marks on all four edges, no titles.
            ax.xaxis.set_major_locator(MultipleLocator(1.0))
            ax.yaxis.set_major_locator(MultipleLocator(1.0))
            ax.tick_params(which="both", direction="in", length=3, color="black",
                           top=True, right=True, labelbottom=False, labelleft=False)
            _annotate(ax, label)

    fig.colorbar(im_n, ax=axes[0, :].tolist(), label=r"$n$ [cm$^{-3}$]", shrink=0.85)
    fig.colorbar(im_T, ax=axes[1, :].tolist(), label="T [K]", shrink=0.85)
    if os.environ.get("CGOLS_FIGURE_TITLES", "1") != "0":  # CGOLS_FIGURE_TITLES=0: no title (paper figures)
        fig.suptitle("CGOLS wind - x-z slices (cf. Schneider & Robertson 2018)")
    plt.savefig(out, dpi=dpi)
    plt.close(fig)
    used = ", ".join(f"{tt:.0f}->{t[i]:.1f}" for tt, i in zip(target_times_myr, idxs))
    rprint(f"Wrote {out} (requested->frame Myr: {used})")


# ---------------------------------------------------------------------------
# Reference implementation: the radiative cooling curve
#
# By default (CGOLS_COOLING=0) the run above reproduces the paper's ADIABATIC
# A-series, which uses no cooling; the paper reports those initial conditions are
# stable for >1 Gyr AT THEIR RESOLUTION (dx ~ 5 pc, i.e. ~30 cells per 0.15 kpc
# disk scale height). At the default 512^2x1024 (dx ~ 19.5 pc) the central gas
# scale height is ~1 cell, which is why the ICs are smoothed
# (CGOLS_SMOOTHING_SIGMA) and the central disk sits slightly warmer/puffier than
# Fig. 4 - a resolution issue, not a missing-cooling one.
#
# Cooling is used in the radiative B/C series (companion paper arXiv:1803.01005),
# which CGOLS_COOLING=1 activates: astronomix's CIE_PARABOLIC curve, applied
# operator-split and sub-cycled after each hydro step with a 10^4 K floor and
# n^2 Lambda(T) at mu = 0.6 (see build_config / _cooling_params_kwargs above).
#
# The function below is the exact analytic rendering of the published fit
# (Appendix A.3, Eq. A4 of CGOLS I) in plain Kelvin/cgs. It is the REFERENCE
# IMPLEMENTATION the wired-in CIE_PARABOLIC curve is validated against - see
# pytests/cooling/cie_cooling.py, which imports it as ground truth - not dead
# code, and not what the run itself calls.
#
# Interactions with the positivity clips, for reading the B-series diagnostics:
#   - Fidelity note: paper-era Cholla caps T at 1e9 K INSIDE its cooling kernel
#     (unmentioned in either paper); there is no temperature ceiling here.
#   - minimum_pressure = 1e-5 is a hard per-step/per-stage floor. The 10^4 K
#     cooling floor is P = 1.4e-2 * rho, so for rho >~ 7e-4 the cooling floor
#     binds first; in the most rarefied cavity cells (rho -> 1e-4) the pressure
#     floor is the hotter of the two and parks them near ~7e4 K. Harmless, but
#     do not mistake it for a cooling bug.
#   - The disk starts at 10^4 K, i.e. already at the floor, so cooling is a no-op
#     there by construction. The B-series signal appears at the wind/shell
#     contact and in the shocked shell.
#   - Expect a smaller dt: the 10% thermal-energy constraint
#     (CGOLS_COOLING_DT_FRACTION) can beat CFL at the dense hot shell.
# ---------------------------------------------------------------------------
def cooling_lambda_cgs(T):
    """CIE cooling function Lambda(T) [erg s^-1 cm^3], Schneider & Robertson 2018 Eq. A4.

    T in Kelvin. Returns 0 below the 10^4 K temperature floor.
    """
    logT = jnp.log10(T)
    lam = jnp.where(
        logT < 5.9,
        10.0 ** (-1.3 * (logT - 5.25) ** 2 - 21.25),
        jnp.where(
            logT < 7.4,
            10.0 ** (0.7 * (logT - 7.1) ** 2 - 22.8),
            10.0 ** (0.45 * logT - 26.065),
        ),
    )
    return jnp.where(T < 1e4, 0.0, lam)


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if __name__ == "__main__":

    # Check the configuration first (finalize_cgols_config needs only the state
    # shape), so a refused one stops before anything is written: the diag log,
    # the IC build and its figures, the cluster tables. The paths below repeat
    # the check with the shape of the state they actually hold.
    with contextlib.redirect_stdout(io.StringIO()):
        _config, _registered_variables = build_config()
    finalize_cgols_config(
        _config, (_registered_variables.num_vars, RESOLUTION, RESOLUTION, 2 * RESOLUTION)
    )
    del _config, _registered_variables

    if CREATE_IC:
        initial_state, config, params, registered_variables = build_initial_conditions(
            save_potential=True
        )

        # Save BEFORE integration: donate_state=True consumes the initial buffer in-place,
        # so this device->host copy must happen while the buffer is still valid.
        if RANK0:
            jnp.save(_ic_state_path(), initial_state)
        barrier("cgols:ic-state-saved")
    else:
        # Per-step diagnostics history (the in-place [diag] status line keeps no
        # scrollback): default to cgols_logs/cgols_diag<RUN_TAG>.log, fresh per
        # run. Set ASTRONOMIX_DIAG_LOG to override the path, or to the empty
        # string to disable logging. The env var is set on every rank (only rank
        # 0 ever writes the file - see _progress_bar), but only rank 0 truncates
        # it, or 32 ranks race to unlink the file the others just opened.
        _default_diag_log = _log(f"cgols_diag{RUN_TAG}.log")
        # A resumed leg (CGOLS_RESTART_FROM) appends to its tag's log instead.
        if os.environ.setdefault("ASTRONOMIX_DIAG_LOG", _default_diag_log) == _default_diag_log:
            if RANK0 and not RESTART_FROM and os.path.exists(_default_diag_log):
                os.remove(_default_diag_log)
        barrier("cgols:diag-log-truncated")

        # ---- Multi-GPU domain decomposition ----
        # When SHARD_SPLIT asks for more than one GPU, distribute the state over a
        # (var, x, y, z) device mesh and hand the sharding to time_integration, which
        # shards its helper data the same way and runs the inter-device halo exchange
        # itself. Only the initial state has to be device_put onto the sharding here.
        # SHARD_SPLIT == (1, 1, 1, 1) keeps the original single-GPU path (sharding=None).
        # Built BEFORE the IC and the restart below so both the in-situ build and a
        # checkpoint restore land directly on the mesh (no single-device staging).
        # jax.make_mesh uses the GLOBAL device list, so this is unchanged
        # multi-process.
        if NUM_GPUS > 1:
            # axis_types=Auto is required: jax.make_mesh defaults to Explicit sharding
            # mode on jax >= 0.10, under which the ghost-cell padding inside the solver
            # (jnp.pad(mode="edge"), see time_stepping/_utils._pad) cannot resolve an
            # output sharding on a sharded axis and raises a ShardingTypeError. Auto mode
            # restores implicit GSPMD (collectives auto-inserted for pad/slice), which is
            # what the solver's with_sharding_constraint / shard_map halo paths assume.
            mesh = jax.make_mesh(
                SHARD_SPLIT, (VARAXIS, XAXIS, YAXIS, ZAXIS),
                axis_types=(AxisType.Auto,) * 4,
            )
            sharding = jax.NamedSharding(mesh, P(VARAXIS, XAXIS, YAXIS, ZAXIS))
        else:
            sharding = None

        # ---- Initial conditions ----
        # CGOLS_IC_MODE=file: load the .npy pair built by a CGOLS_CREATE_IC run.
        # CGOLS_IC_MODE=insitu: build them here, inside one jit with
        #   out_shardings, so no host ever holds the global 344 GB state.
        # A restart leg needs only the external potential - the state comes from
        # the checkpoint - so at 2048 skip the state build entirely rather than
        # constructing 344 GB and immediately discarding it.
        if not INSITU_IC:
            initial_state, config, params, registered_variables = (
                load_initial_conditions()
            )
        elif RESTART_FROM:
            config, registered_variables = build_config()
            params = build_simulation_params(
                build_external_potential(config, sharding)
            )
            _expected_shape = (
                registered_variables.num_vars,
                RESOLUTION,
                RESOLUTION,
                2 * RESOLUTION,
            )
            config = finalize_cgols_config(config, _expected_shape)
            initial_state = None
            rprint(
                "In-situ IC skipped on a restart leg: only the external "
                "potential was built (the state comes from the checkpoint)."
            )
        else:
            initial_state, config, params, registered_variables = (
                build_initial_conditions(sharding=sharding)
            )

        # Resume from an Orbax checkpoint (CGOLS_RESTART_FROM=latest for this
        # run-tag's checkpoint dir, or an explicit dir; CGOLS_RESTART_STEP picks
        # a step, default newest): replace the t=0 initial state with the
        # restored carry and start the clock at its time. The wind schedule and
        # the snapshot grid both use absolute time, so the resumed window
        # continues exactly where the checkpointing run left off - only the
        # external potential and the other params are still taken from the IC
        # files.
        restart_state = None
        if RESTART_FROM:
            _ckpt_dir = (
                _data(f"cgols_checkpoints{RUN_TAG}")
                if RESTART_FROM == "latest"
                else (RESTART_FROM if os.path.isabs(RESTART_FROM) else _here(RESTART_FROM))
            )
            # The sharding is passed on every path: with several processes an
            # unsharded restore raises (it would target a device only process
            # 0 can address).
            _restored, params, restart_state = restart_from_latest_checkpoint(
                _ckpt_dir,
                params,
                step=_restart_step(_ckpt_dir),
                sharding=sharding,
            )
            _want_shape = (
                _expected_shape if initial_state is None else initial_state.shape
            )
            if _restored.shape != tuple(_want_shape):
                raise ValueError(
                    f"checkpoint state {_restored.shape} does not match the "
                    f"configured grid {tuple(_want_shape)} - check CGOLS_DIM / CGOLS_IC_TAG"
                )
            initial_state = _restored
            _t0 = float(params.t_start)
            _t0_myr = (_t0 * code_units.code_time).to(u.Myr).value
            rprint(f"Restarting from {_ckpt_dir} at t = {_t0:.6f} code ({_t0_myr:.2f} Myr)")
            config, params = _resume_on_frame_grid(config, params, sharding, initial_state.dtype)

        if IC_SEED and not RESTART_FROM:
            # Draw the noise inside a jit that writes straight into the state's
            # sharding. An eager jax.random.normal of the whole grid lands
            # unsharded on one device (64 GB at 2048^3) and, in a multi-process
            # run, cannot be combined with the global (non-addressable) state.
            # With jax_threefry_partitionable (the default) the numbers do not
            # depend on the sharding: 1 and 2 CPU processes give identical
            # states, and the old eager draw agrees to 2e-7 (FMA rounding).
            def _perturb(state):
                factor = 1.0 + IC_NOISE * jax.random.normal(
                    jax.random.PRNGKey(int(IC_SEED)), state.shape[1:], dtype=state.dtype
                )
                state = state.at[registered_variables.density_index].multiply(factor)
                return state.at[registered_variables.pressure_index].multiply(factor)

            if sharding is not None:
                initial_state = jax.jit(_perturb, out_shardings=sharding)(jax.device_put(initial_state, sharding))
            else:
                initial_state = jax.jit(_perturb)(initial_state)
            rprint(f"IC perturbed: seed {IC_SEED}, rho and P x (1 + {IC_NOISE:g} N(0,1))")

        if NUM_GPUS > 1:
            # No-op data-movement-wise when the state was already restored onto
            # the sharding above.
            initial_state = jax.device_put(initial_state, sharding)
            # Report the layout without indexing into the array: integer-indexing a
            # sharded axis (e.g. state[0, :, :, 0] when z is split) is a gather that
            # JAX cannot assign an output sharding to, so it raises. Printing the
            # sharding spec + per-device shard shape is safe for any SHARD_SPLIT.
            rprint(f"Sharding {initial_state.shape} state over {NUM_GPUS} GPUs, split {SHARD_SPLIT}")
            rprint(f"  sharding:    {initial_state.sharding}")
            rprint(f"  shard shape: {initial_state.addressable_shards[0].data.shape}")

        # Stream intermediate snapshots (2D slices + 1D vertical-flux profile) to disk
        # during the run, for the animation and the wind time-series. Each frame is
        # written immediately inside the callback (see make_snapshot_callable), so no
        # host RAM accumulates and the frames survive a blow-up. config is already
        # finalized here (build/load both call finalize_config), so num_ghost_cells is
        # set for the in-callback slicing.
        # In benchmark mode the snapshot callback is off (config.activate_snapshot_callback
        # is False), so skip building the callable and skip saving the garbage
        # fixed-dt final state; we only care about the timing/memory printout.
        snapshot_callable = (
            None
            if BENCH_STEPS
            else make_snapshot_callable(
                config, registered_variables, sharding=sharding
            )
        )
        if config.snapshot_storage_mode == TO_DISK:
            _record_switches(config.snapshot_storage_path)

        # Wall-clock timing of the full run (includes JAX compile time). JAX
        # dispatches asynchronously, so block_until_ready forces the device to
        # finish before we stop the timer - otherwise we'd only time dispatch.
        # Pure host-side timing: no extra device memory.
        _t0 = time.perf_counter()
        final_state = time_integration(
            initial_state, config, params, registered_variables, snapshot_callable,
            sharding=sharding, restart_state=restart_state,
        )
        jax.block_until_ready(final_state)
        _elapsed = time.perf_counter() - _t0
        rprint(
            f"time_integration wall time: {_elapsed:.1f} s "
            f"({_elapsed / 60:.1f} min, {_elapsed / 3600:.2f} h) "
            f"on {NUM_GPUS} GPU(s), split {SHARD_SPLIT}"
        )
        # Dumping the final state gathers the WHOLE state to every process's
        # host: 5 GB at 512, 43 GB at 1024, 344 GB at 2048 - times one copy per
        # rank. From 2048 on the Orbax checkpoint (already written sharded, one
        # shard per device) is the final artefact and this dump is skipped.
        if not BENCH_STEPS and RESOLUTION <= 1024:
            # Multi-process, final_state is a global array whose shards live
            # in other processes, so rank 0 cannot convert it to numpy on its
            # own: gather first. process_allgather is a COLLECTIVE - every rank
            # calls it, never behind RANK0.
            if jax.process_count() > 1:
                from jax.experimental import multihost_utils

                final_state = multihost_utils.process_allgather(final_state, tiled=True)
            if RANK0:
                jnp.save(_data_final(f"cgols_final_state{RUN_TAG}.npy"), final_state)
            barrier("cgols:final-state-saved")
        elif not BENCH_STEPS:
            rprint(
                f"Final .npy dump skipped at CGOLS_DIM={RESOLUTION} "
                f"(the state is {final_state.size * 4 / 1024**3:.0f} GB); the "
                "final artefact is the newest Orbax checkpoint in "
                f"{config.snapshot_storage_path or '<checkpointing DISABLED - '
                                                   'set CGOLS_CHECKPOINT_EVERY>'}."
            )

        # Analysis runs in a separate process (cgols_analyse.py) on a fresh, empty GPU.
        # Doing it here would OOM: XLA still holds the sim's ~32 GB pool.
        # print(
        #     "Saved cgols_initial_state.npy / cgols_final_state.npy. "
        #     "Run `python cgols_analyse.py` to produce the figures."
        # )