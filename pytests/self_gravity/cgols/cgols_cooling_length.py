"""
Cooling length of the model-B (KI02 + GF12) runs, from the Orbax checkpoints.

Per cell, with the run's own cooling parameters (cgols._cooling_params_kwargs:
KI02 + GF12 curve, photoelectric heating by the line-of-sight-attenuated
starburst FUV plus the disk's own star formation):

  t_net  = T1 / |dT1/dt|_net        net rate (cooling minus FUV heating), as the
                                    cooling-resolution limiter of _cooling.py
                                    (off in model B); equilibrium gas -> t -> inf
  t_cool = T1 / |dT1/dt|_cool       cooling only (= cooling_time())
  l_net  = c_s t_net,  l_cool = c_s t_cool,  c_s = sqrt(gamma P / rho)
  l_adv  = |v| t_net                how far the gas moves in one cooling time

T1 is the code temperature the cooling operator works with (T / mu(T)); the
phase cuts use the physical KI02 temperature (emission.ki02_ionisation_table).
Weights: mass, radiated power (cooling only, P / T1 |dT1/dt|_cool / (gamma-1))
and net radiated power (only where net cooling > 0).

Per checkpoint the script stores histograms in (phase, |z| bin, log10(l / dx))
for the three lengths and three weights, and at the map steps an x-z slice
through y = 0 plus power-weighted projections along y.

Phases (T physical, v_r spherical radial velocity): 0 disk |z| < 0.5 kpc; off
the disk: 1 cool (T < 2e4 K); 2 mixing (2e4-5e5 K, 100 < v_r <= 500 km/s);
3 warm halo (2e4-5e5 K, v_r <= 100 km/s); 4 wind (T > 2e4 K, v_r > 500 km/s,
incl. the adiabatically cooled free wind); 5 hot slow (T > 5e5 K, v_r <= 500
km/s: shocked shell / hot bubble).
l_adv is histogrammed for outflowing gas only (v_r > 100 km/s).

Usage (CPU only; the autocvd shim stops cgols.py from claiming a GPU):
  PYTHONPATH=gpuq/autocvd_shim python cgols_cooling_length.py --tag _B256 \
      --checkpoint-dir data/cgols_checkpoints_B256 --threads 8
  ... --figures-only   (re-plot from the cache)
"""

# ruff: noqa: E402
import argparse
import os
import time

_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
_parser.add_argument("--tag", required=True, help="run tag, e.g. _B256 (names the cache)")
_parser.add_argument("--checkpoint-dir", default=None, help="Orbax checkpoint root")
_parser.add_argument("--steps", default="all", help="'all', '20' or '10-30'")
_parser.add_argument("--map-steps", default="20", help="steps whose slices/projections are stored (comma list)")
_parser.add_argument("--threads", type=int, default=8)
_parser.add_argument("--cache", default=None, help="cache path (default data/studies/cooling_length<tag>.npz)")
_parser.add_argument("--no-save-every", type=int, default=5, help="write the cache every N snapshots")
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

import cgols as cg
import jax
import jax.numpy as jnp
import numpy as np
import tensorstore
from astropy import units as u

from astronomix import SimulationConfig, SimulationParams, get_registered_variables
from astronomix._modules._cooling import _cooling as cooling
from astronomix.analysis_helpers.emission import _interpolate_uniform_grid, ki02_ionisation_table
from astronomix.option_classes.simulation_config import FINITE_DIFFERENCE, FDSolverConfig

assert cg.KI02, "needs the ki02gf12 cooling of model B"

CODE_UNITS = cg.code_units
CODE_TIME_MYR = float((1 * CODE_UNITS.code_time).to(u.Myr).value)
CODE_LENGTH_PC = float((1 * CODE_UNITS.code_length).to(u.pc).value)
CODE_POWER_ERG_S = float(
    (1 * CODE_UNITS.code_mass * CODE_UNITS.code_velocity**2 / CODE_UNITS.code_time).to(u.erg / u.s).value
)
CODE_VELOCITY_KMS = float((1 * CODE_UNITS.code_velocity).to(u.km / u.s).value)
BOX_KPC = (10.0, 10.0, 20.0)

PHASES = ("disk", "cool clouds", "mixing", "warm halo", "wind", "hot slow (shell)")
KINDS = ("l_net", "l_cool", "l_adv")
WEIGHTS = ("mass", "power", "net_power")
Z_BIN_KPC = 0.5
NUM_Z = 20
L_MIN, L_STEP, NUM_L = -8.0, 0.1, 160  # log10(l / dx) bins; edge bins take the overflow

PARAMS = SimulationParams(gamma=cg.gamma, **cg._cooling_params_kwargs())
COOLING_PARAMS = PARAMS.cooling_params
CONFIG, _ = cg.build_config()
COOLING_CONFIG = CONFIG.cooling_config
CURVE_CONFIG = COOLING_CONFIG.cooling_curve_config
GAMMA = float(cg.gamma)
IONISATION = ki02_ionisation_table(CODE_UNITS)


class Centers:
    """Duck-typed helper data: the three 1D cell-centre axes."""

    def __init__(self, x, y, z):
        self.cell_centers_x, self.cell_centers_y, self.cell_centers_z = x, y, z


def cell_fields(density, pressure, vx, vy, vz, x, y, z, time_code, dx):
    """Per-cell lengths (in units of dx), weights and phase of one tile."""
    cp = COOLING_PARAMS
    X, Z, mmw = cp.hydrogen_mass_fraction, cp.metal_mass_fraction, cp.mean_molecular_weight
    t1 = cooling.get_temperature_from_pressure(density, pressure, X, Z, mmw)
    field = cooling.fuv_radiation_field(
        density,
        pressure,
        cp.fuv_source_params,
        COOLING_CONFIG.fuv_attenuation,
        COOLING_CONFIG.fuv_disk_source,
        Centers(x, y, z),
        time_code,
        num_ghost_cells=0,
    )

    def rate(heating):
        return cooling.dtemperature_dt(
            density, t1, X, Z, GAMMA, CURVE_CONFIG, cp.cooling_curve_params,
            heating_rate=heating, mean_molecular_weight=mmw,
            heating_log10_T_table=cp.heating_log10_T_table,
            heating_factor_table=cp.heating_factor_table,
        )

    net = rate(cp.heating_rate * field)
    cool = rate(0.0)
    sound_speed = jnp.sqrt(GAMMA * pressure / density)
    speed = jnp.sqrt(vx**2 + vy**2 + vz**2)
    t_net = t1 / jnp.maximum(jnp.abs(net), 1e-30)
    t_cool = t1 / jnp.maximum(jnp.abs(cool), 1e-30)
    log_l = (
        jnp.log10(sound_speed * t_net / dx),
        jnp.log10(sound_speed * t_cool / dx),
        jnp.log10(speed * t_net / dx),
    )
    # power per volume: d(P / (gamma - 1)) / dt with P / T1 fixed by rho
    power_per_t1 = pressure / t1 / (GAMMA - 1.0) * dx**3
    power = power_per_t1 * jnp.abs(cool)
    net_power = power_per_t1 * jnp.maximum(-net, 0.0)
    mass = density * dx**3

    temperature = 10.0 ** _interpolate_uniform_grid(
        jnp.log10(jnp.maximum(pressure / density * IONISATION.t1_per_code_specific_energy, 1.0)),
        IONISATION.log10_t1_start, IONISATION.log10_t1_step, IONISATION.log10_temperature,
    )
    xc = (x - BOX_KPC[0] / 2)[:, None, None]
    yc = (y - BOX_KPC[1] / 2)[None, :, None]
    zc = (z - BOX_KPC[2] / 2)[None, None, :]
    radius = jnp.sqrt(xc**2 + yc**2 + zc**2)
    v_radial = (vx * xc + vy * yc + vz * zc) / jnp.maximum(radius, 1e-6)
    v_radial_kms = v_radial * CODE_VELOCITY_KMS
    abs_z = jnp.abs(zc) * jnp.ones_like(density)
    phase = jnp.where(
        abs_z < 0.5, 0,
        jnp.where(temperature < 2e4, 1,
                  jnp.where(v_radial_kms > 500.0, 4,
                            jnp.where(temperature > 5e5, 5, jnp.where(v_radial_kms > 100.0, 2, 3)))),
    )
    z_bin = jnp.clip(jnp.floor(abs_z / Z_BIN_KPC), 0, NUM_Z - 1).astype(jnp.int32)
    base = (phase * NUM_Z + z_bin) * NUM_L
    indices = [
        (base + jnp.clip(jnp.floor((value - L_MIN) / L_STEP), 0, NUM_L - 1).astype(jnp.int32)).ravel()
        for value in log_l
    ]
    outflow = (v_radial_kms > 100.0).astype(density.dtype)
    weights = jnp.stack([mass, power, net_power]).reshape(3, -1)
    extras = dict(
        log_l_net=log_l[0], log_temperature=jnp.log10(temperature), power=power, mass=mass,
        log_n_h=jnp.log10(density * IONISATION.hydrogen_density_per_code_density),
    )
    return indices, weights, outflow.ravel(), extras


cell_fields_jit = jax.jit(cell_fields)


def _open(step_directory, name, context):
    """Open one array of an Orbax (OCDBT) checkpoint for chunked reading."""
    spec = {
        "driver": "zarr",
        "kvstore": {"driver": "ocdbt", "base": "file://" + os.path.abspath(step_directory) + "/", "path": name},
    }
    return tensorstore.open(spec, context=context, read=True).result()


def process_checkpoint(step_directory, keep_maps):
    """Histograms (and maps) of one checkpoint."""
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
    histogram = np.zeros((len(KINDS), len(WEIGHTS), len(PHASES) * NUM_Z * NUM_L))
    maps = {}
    if keep_maps:
        for name in ("slice_log_l_net", "slice_log_temperature", "slice_log_n_h", "slice_log_power"):
            maps[name] = np.full((nx, nz), np.nan, np.float32)
        for name in ("proj_power", "proj_power_log_l_net", "proj_power_unresolved", "proj_mass"):
            maps[name] = np.zeros((nx, nz))
    chunk_x, chunk_y = state.chunk_layout.read_chunk.shape[1:3]
    tiles = [
        (slice(a, min(a + chunk_x, nx)), slice(b, min(b + chunk_y, ny)))
        for a in range(0, nx, chunk_x)
        for b in range(0, ny, chunk_y)
    ]
    pending = state[:, tiles[0][0], tiles[0][1], :].read()
    for tile_index, (xs, ys) in enumerate(tiles):
        block = pending.result()
        if tile_index + 1 < len(tiles):
            pending = state[:, tiles[tile_index + 1][0], tiles[tile_index + 1][1], :].read()
        v = rv.velocity_index
        indices, weights, outflow, extras = cell_fields_jit(
            jnp.asarray(block[rv.density_index]), jnp.asarray(block[rv.pressure_index]),
            jnp.asarray(block[v.x]), jnp.asarray(block[v.y]), jnp.asarray(block[v.z]),
            jnp.asarray(centers[0][xs]), jnp.asarray(centers[1][ys]), jnp.asarray(centers[2]),
            time_code, dx,
        )
        del block
        weights = np.asarray(weights, np.float64)
        outflow = np.asarray(outflow, np.float64)
        size = histogram.shape[-1]
        for k, index in enumerate(indices):
            index = np.asarray(index)
            for w in range(len(WEIGHTS)):
                values = weights[w] * outflow if KINDS[k] == "l_adv" else weights[w]
                histogram[k, w] += np.bincount(index, weights=values, minlength=size)
        if keep_maps:
            power = np.asarray(extras["power"], np.float64)
            log_l = np.asarray(extras["log_l_net"], np.float64)
            maps["proj_power"][xs] += power.sum(axis=1)
            maps["proj_power_log_l_net"][xs] += (power * np.clip(log_l, L_MIN, -L_MIN)).sum(axis=1)
            maps["proj_power_unresolved"][xs] += (power * (log_l < 0)).sum(axis=1)
            maps["proj_mass"][xs] += np.asarray(extras["mass"], np.float64).sum(axis=1)
            j = ny // 2
            if ys.start <= j < ys.stop:
                maps["slice_log_l_net"][xs] = log_l[:, j - ys.start]
                maps["slice_log_temperature"][xs] = np.asarray(extras["log_temperature"])[:, j - ys.start]
                maps["slice_log_n_h"][xs] = np.asarray(extras["log_n_h"])[:, j - ys.start]
                maps["slice_log_power"][xs] = np.log10(np.maximum(power[:, j - ys.start], 1e-300))
    histogram = histogram.reshape(len(KINDS), len(WEIGHTS), len(PHASES), NUM_Z, NUM_L)
    return time_code * CODE_TIME_MYR, dx, histogram, maps


def checkpoint_steps(root):
    return sorted(int(d) for d in os.listdir(root) if d.isdigit())


def main():
    root = ARGS.checkpoint_dir or os.path.join(cg._here("data"), f"cgols_checkpoints{ARGS.tag}")
    cache = ARGS.cache or os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "studies",
                                       f"cooling_length{ARGS.tag}.npz")
    available = checkpoint_steps(root)
    if ARGS.steps == "all":
        steps = available
    elif "-" in ARGS.steps:
        a, b = (int(s) for s in ARGS.steps.split("-"))
        steps = [s for s in available if a <= s <= b]
    else:
        steps = [int(s) for s in ARGS.steps.split(",")]
    map_steps = {int(s) for s in ARGS.map_steps.split(",") if s}
    records = dict(step=[], time_myr=[], histogram=[])
    all_maps = {}
    dx = None
    for count, step in enumerate(steps, 1):
        tic = time.perf_counter()
        t_myr, dx, histogram, maps = process_checkpoint(os.path.join(root, str(step)), step in map_steps)
        records["step"].append(step)
        records["time_myr"].append(t_myr)
        records["histogram"].append(histogram)
        for name, value in maps.items():
            all_maps[f"map{step}__{name}"] = value
        power = histogram[0, 1].sum()
        unresolved = histogram[0, 1, ..., : int(-L_MIN / L_STEP)].sum()
        print(f"[{step:3d}] t = {t_myr:6.2f} Myr  L_cool = {float(power) * CODE_POWER_ERG_S:.3e} erg/s  "
              f"f(l_net<dx) = {unresolved / max(power, 1e-300):.3f}  ({time.perf_counter() - tic:.1f} s)",
              flush=True)
        if count % ARGS.no_save_every == 0 or count == len(steps):
            os.makedirs(os.path.dirname(cache), exist_ok=True)
            np.savez(
                cache,
                step=np.array(records["step"]), time_myr=np.array(records["time_myr"]),
                histogram=np.stack(records["histogram"]), dx_kpc=dx,
                phases=np.array(PHASES), kinds=np.array(KINDS), weights=np.array(WEIGHTS),
                z_bin_kpc=Z_BIN_KPC, l_min=L_MIN, l_step=L_STEP,
                code_power_erg_s=CODE_POWER_ERG_S, code_length_pc=CODE_LENGTH_PC,
                code_mass_msun=float((1 * CODE_UNITS.code_mass).to(u.M_sun).value),
                **all_maps,
            )
    print(f"wrote {cache}")


if __name__ == "__main__":
    main()
