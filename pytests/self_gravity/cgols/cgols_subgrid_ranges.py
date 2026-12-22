"""
Model-B gas conditions for the sub-grid training ranges (request of the
neural-subgrid-model session): per phase, weighted histograms of

  * thermal pressure P / k_B [K cm^-3],
  * the FUV field J / J_0 actually applied (after the line-of-sight
    attenuation, plus the disk's own star formation) and the photoelectric
    heating per H atom, Gamma = 2e-26 erg/s * J / J_0 * (1 - x_HII(T)),
  * heating / cooling (both per volume, the run's own rates),
  * T_hot: the hottest physical temperature in the cell's 3x3x3 stencil,
  * the velocity contrast: sqrt(sum_i (max - min of v_i over the 3x3x3
    stencil)^2) / c_s of the cell (an upper estimate of the largest |dv|),

with weights mass, radiated power and radiated power of the unresolved cells
(l_cool = c_s T1 / |dT1/dt|_net < dx), accumulated over all checkpoints of the
given windows ((t0, t1], times rounded to 1e-3 Myr). Phases and rates as in
cgols_cooling_length.py.

  PYTHONPATH=gpuq/autocvd_shim python cgols_subgrid_ranges.py --tag _B256 \
      --checkpoint-dir data/cgols_checkpoints_B256 --windows 20-40,60-75
"""

# ruff: noqa: E402
import argparse
import os
import time

_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument("--tag", required=True)
_parser.add_argument("--checkpoint-dir", required=True)
_parser.add_argument("--windows", default="20-40,60-75")
_parser.add_argument("--steps", default=None, help="explicit comma list of steps (overrides the windows' selection)")
_parser.add_argument("--threads", type=int, default=8)
_parser.add_argument("--cache", default=None)
ARGS = _parser.parse_args()

os.environ["JAX_PLATFORMS"] = "cpu"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_variable] = str(ARGS.threads)
os.environ.setdefault("CGOLS_COOLING", "1")
os.environ.setdefault("CGOLS_IC_MODE", "insitu")
os.environ.setdefault("CGOLS_RUN_TAG", "_Bcoollen")
try:
    import psutil

    _allowed = sorted(os.sched_getaffinity(0))
    if len(_allowed) > ARGS.threads:
        _load = psutil.cpu_percent(interval=0.5, percpu=True)
        os.sched_setaffinity(0, sorted(_allowed, key=lambda cpu: _load[cpu])[: ARGS.threads])
except (ImportError, AttributeError, OSError):
    pass

import astropy.constants as const
import cgols as cg
import jax
import jax.numpy as jnp
import numpy as np
import tensorstore
from astropy import units as u

from astronomix import SimulationConfig, SimulationParams, get_registered_variables
from astronomix._modules._cooling import _cooling as cooling
from astronomix._modules._cooling._cooling_tables import TIGRESS_GAMMA_0
from astronomix.analysis_helpers.emission import _interpolate_uniform_grid, ki02_ionisation_table
from astronomix.option_classes.simulation_config import FINITE_DIFFERENCE, FDSolverConfig

assert cg.KI02, "needs the ki02gf12 cooling of model B"

CODE_UNITS = cg.code_units
CODE_TIME_MYR = float((1 * CODE_UNITS.code_time).to(u.Myr).value)
CODE_VELOCITY_KMS = float((1 * CODE_UNITS.code_velocity).to(u.km / u.s).value)
P_OVER_K = float(
    ((1 * CODE_UNITS.code_mass / CODE_UNITS.code_length / CODE_UNITS.code_time**2) / const.k_B).to(u.K / u.cm**3).value
)
BOX_KPC = (10.0, 10.0, 20.0)
PHASES = ("disk", "cool clouds", "mixing", "warm halo", "wind", "hot slow (shell)")
WEIGHTS = ("mass", "power", "unresolved_power")
#: quantity -> (log10 min, log10 max, bin width)
QUANTITIES = {
    "p_over_k": (-2.0, 10.0, 0.05),
    "fuv_field": (-5.0, 6.0, 0.05),
    "gamma_per_h": (-34.0, -20.0, 0.05),
    "heating_over_cooling": (-6.0, 6.0, 0.05),
    "t_hot": (0.0, 10.0, 0.05),
    "dv_over_cs": (-5.0, 4.0, 0.05),
}

PARAMS = SimulationParams(gamma=cg.gamma, **cg._cooling_params_kwargs())
CP = PARAMS.cooling_params
CONFIG, _ = cg.build_config()
COOLING_CONFIG = CONFIG.cooling_config
CURVE_CONFIG = COOLING_CONFIG.cooling_curve_config
GAMMA = float(cg.gamma)
IONISATION = ki02_ionisation_table(CODE_UNITS)


class Centers:
    """Duck-typed helper data: the three 1D cell-centre axes."""

    def __init__(self, x, y, z):
        self.cell_centers_x, self.cell_centers_y, self.cell_centers_z = x, y, z


def _stencil(field, reducer, init):
    """3x3x3 max or min of an edge-padded block (the halo is already in x, y)."""
    padded = jnp.pad(field, ((0, 0), (0, 0), (1, 1)), mode="edge")
    reduced = jax.lax.reduce_window(padded, init, reducer, (3, 3, 3), (1, 1, 1), "VALID")
    return reduced


def cell_fields(density, pressure, vx, vy, vz, x, y, z, time_code, dx):
    """Bin indices per quantity and the three weights of the interior cells.

    The inputs carry a one-cell halo in x and y (edge-padded at the box
    boundary); the outputs are for the interior only.
    """
    X, Z, mmw = CP.hydrogen_mass_fraction, CP.metal_mass_fraction, CP.mean_molecular_weight
    t1_all = cooling.get_temperature_from_pressure(density, pressure, X, Z, mmw)
    log_t_all = _interpolate_uniform_grid(
        jnp.log10(jnp.maximum(pressure / density * IONISATION.t1_per_code_specific_energy, 1.0)),
        IONISATION.log10_t1_start, IONISATION.log10_t1_step, IONISATION.log10_temperature,
    )
    t_hot = _stencil(log_t_all, jax.lax.max, -jnp.inf)
    contrast2 = 0.0
    for v in (vx, vy, vz):
        contrast2 = contrast2 + (_stencil(v, jax.lax.max, -jnp.inf) - _stencil(v, jax.lax.min, jnp.inf)) ** 2

    def inner(a):
        return a[1:-1, 1:-1, :]

    density, pressure, vx, vy, vz = (inner(a) for a in (density, pressure, vx, vy, vz))
    t1 = inner(t1_all)
    log_t = inner(log_t_all)
    x, y = x[1:-1], y[1:-1]
    field = cooling.fuv_radiation_field(
        density, pressure, CP.fuv_source_params, COOLING_CONFIG.fuv_attenuation,
        COOLING_CONFIG.fuv_disk_source, Centers(x, y, z), time_code, num_ghost_cells=0,
    )

    def rate(heating):
        return cooling.dtemperature_dt(
            density, t1, X, Z, GAMMA, CURVE_CONFIG, CP.cooling_curve_params,
            heating_rate=heating, mean_molecular_weight=mmw,
            heating_log10_T_table=CP.heating_log10_T_table, heating_factor_table=CP.heating_factor_table,
        )

    net = rate(CP.heating_rate * field)
    cool = -rate(0.0)  # >= 0
    heat = net + cool  # (gamma - 1) * heating * f(T1) >= 0
    heating_factor = jnp.interp(
        jnp.log10(jnp.maximum(t1, 1e-30)), CP.heating_log10_T_table, CP.heating_factor_table
    )
    gamma_per_h = TIGRESS_GAMMA_0 * field * heating_factor
    sound_speed = jnp.sqrt(GAMMA * pressure / density)
    unresolved = sound_speed * t1 / jnp.maximum(jnp.abs(net), 1e-30) < dx
    power = pressure / t1 / (GAMMA - 1.0) * dx**3 * cool
    mass = density * dx**3

    temperature = 10.0**log_t
    xc = (x - BOX_KPC[0] / 2)[:, None, None]
    yc = (y - BOX_KPC[1] / 2)[None, :, None]
    zc = (z - BOX_KPC[2] / 2)[None, None, :]
    radius = jnp.sqrt(xc**2 + yc**2 + zc**2)
    v_radial_kms = (vx * xc + vy * yc + vz * zc) / jnp.maximum(radius, 1e-6) * CODE_VELOCITY_KMS
    abs_z = jnp.abs(zc) * jnp.ones_like(density)
    phase = jnp.where(
        abs_z < 0.5, 0,
        jnp.where(temperature < 2e4, 1,
                  jnp.where(v_radial_kms > 500.0, 4,
                            jnp.where(temperature > 5e5, 5, jnp.where(v_radial_kms > 100.0, 2, 3)))),
    )
    values = {
        "p_over_k": jnp.log10(jnp.maximum(pressure * P_OVER_K, 1e-30)),
        "fuv_field": jnp.log10(jnp.maximum(field, 1e-30)),
        "gamma_per_h": jnp.log10(jnp.maximum(gamma_per_h, 1e-60)),
        "heating_over_cooling": jnp.log10(jnp.maximum(heat, 1e-60) / jnp.maximum(cool, 1e-60)),
        "t_hot": t_hot,
        "dv_over_cs": jnp.log10(jnp.maximum(jnp.sqrt(contrast2) / sound_speed, 1e-30)),
    }
    indices = {}
    for name, (lo, hi, step) in QUANTITIES.items():
        nbin = int(round((hi - lo) / step))
        b = jnp.clip(jnp.floor((values[name] - lo) / step), 0, nbin - 1).astype(jnp.int32)
        indices[name] = (phase * nbin + b).ravel()
    weights = jnp.stack([mass, power, power * unresolved]).reshape(3, -1)
    return indices, weights


cell_fields_jit = jax.jit(cell_fields)


def _open(step_directory, name, context):
    spec = {
        "driver": "zarr",
        "kvstore": {"driver": "ocdbt", "base": "file://" + os.path.abspath(step_directory) + "/", "path": name},
    }
    return tensorstore.open(spec, context=context, read=True).result()


def process_checkpoint(step_directory, histograms):
    context = tensorstore.Context(
        {
            "cache_pool": {"total_bytes_limit": 0},
            "data_copy_concurrency": {"limit": ARGS.threads},
            "file_io_concurrency": {"limit": ARGS.threads},
        }
    )
    state = _open(step_directory, "primitive_state", context)
    time_code = float(_open(step_directory, "time", context).read().result())
    num_vars, nx, ny, nz = state.shape
    rv = get_registered_variables(
        SimulationConfig(
            dimensionality=3,
            solver_mode=FINITE_DIFFERENCE,
            solver_config=FDSolverConfig(dual_energy=(num_vars == 6)),
        )
    )
    dx = BOX_KPC[0] / nx
    centers = [(np.arange(n) + 0.5) * dx for n in (nx, ny, nz)]
    chunk_x, chunk_y = state.chunk_layout.read_chunk.shape[1:3]
    tiles = [(a, min(a + chunk_x, nx), b, min(b + chunk_y, ny))
             for a in range(0, nx, chunk_x) for b in range(0, ny, chunk_y)]

    def read(tile):
        a, b_, c, d = tile
        return state[:, max(a - 1, 0): min(b_ + 1, nx), max(c - 1, 0): min(d + 1, ny), :].read()

    pending = read(tiles[0])
    for index, tile in enumerate(tiles):
        block = np.asarray(pending.result())
        if index + 1 < len(tiles):
            pending = read(tiles[index + 1])
        a, b_, c, d = tile
        # edge-pad where the halo falls outside the box
        pad_x = (1 if a == 0 else 0, 1 if b_ == nx else 0)
        pad_y = (1 if c == 0 else 0, 1 if d == ny else 0)
        block = np.pad(block, ((0, 0), pad_x, pad_y, (0, 0)), mode="edge")
        xs = np.pad(centers[0][max(a - 1, 0): min(b_ + 1, nx)], pad_x, mode="edge")
        ys = np.pad(centers[1][max(c - 1, 0): min(d + 1, ny)], pad_y, mode="edge")
        v = rv.velocity_index
        indices, weights = cell_fields_jit(
            jnp.asarray(block[rv.density_index]), jnp.asarray(block[rv.pressure_index]),
            jnp.asarray(block[v.x]), jnp.asarray(block[v.y]), jnp.asarray(block[v.z]),
            jnp.asarray(xs), jnp.asarray(ys), jnp.asarray(centers[2]), time_code, dx,
        )
        del block
        weights = np.asarray(weights, np.float64)
        for name, idx in indices.items():
            idx = np.asarray(idx)
            for w in range(len(WEIGHTS)):
                histograms[name][w] += np.bincount(idx, weights=weights[w], minlength=histograms[name].shape[-1])
    return time_code * CODE_TIME_MYR


def main():
    available = sorted(int(s) for s in os.listdir(ARGS.checkpoint_dir) if s.isdigit())
    windows = [tuple(float(v) for v in w.split("-")) for w in ARGS.windows.split(",")]
    cache = ARGS.cache or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "studies",
                                       f"subgrid_ranges{ARGS.tag}.npz")
    # Checkpoint k sits at t = 1.25 k Myr (stored just below nominal); round to 1e-3 Myr.
    times = {s: round(1.25 * s, 3) for s in available}
    out = {}
    for t0, t1 in windows:
        if ARGS.steps:
            steps = [int(s) for s in ARGS.steps.split(",")]
        else:
            steps = [s for s in available if t0 < times[s] <= t1]
        histograms = {
            name: np.zeros((len(WEIGHTS), len(PHASES) * int(round((hi - lo) / st))))
            for name, (lo, hi, st) in QUANTITIES.items()
        }
        measured = []
        for step in steps:
            tic = time.perf_counter()
            t_myr = process_checkpoint(os.path.join(ARGS.checkpoint_dir, str(step)), histograms)
            measured.append(round(t_myr, 3))
            print(f"[{step:3d}] t = {t_myr:6.2f} Myr ({time.perf_counter() - tic:.1f} s)", flush=True)
        key = f"w{t0:g}_{t1:g}"
        out[key + "__times"] = np.array(measured)
        for name, (lo, hi, st) in QUANTITIES.items():
            nbin = int(round((hi - lo) / st))
            out[f"{key}__{name}"] = histograms[name].reshape(len(WEIGHTS), len(PHASES), nbin)
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez(cache, phases=np.array(PHASES), weights=np.array(WEIGHTS),
             quantities=np.array(list(QUANTITIES)), ranges=np.array(list(QUANTITIES.values())), **out)
    print(f"wrote {cache}")


if __name__ == "__main__":
    main()
