"""
Resolution convergence of the CGOLS A-series from the full 3D checkpoints.

The frames only carry the total vertical mass flux and a few slices. This
script reads the Orbax checkpoints (the full primitive state, one per frame)
tile by tile, like cgols_emission.py, and measures per snapshot

  fluxes   through the planes |z| = HEIGHTS (both sides, outward positive):
           net and outflow-only mass flux [Msun/yr], outward momentum flux
           rho v_out^2 + P of the outflowing gas [Msun km/s / yr] and energy
           flux (rho v^2 / 2 + gamma P / (gamma - 1)) v_out [erg/s], each in
           the phases cold (T < 3e4 K), warm and hot (T > 5e5 K); the mass
           flux also per cylindrical radius bin (wind core vs cone walls);
  masses   in the disk (|z| < 0.5 kpc) and the halo (|z| > 0.5 kpc) by phase;
  phases   the mass-weighted (log n, log T) histogram of |z| > 1 kpc;
  axis     mass-weighted n, T, v_out against z inside R < 0.3 kpc, for the
           comparison with the Chevalier & Clegg (1985) free wind;
  entropy  the fluxes and masses again split by the entropy K = T / n^(2/3)
           [K cm^2], which adiabatic gas keeps except at shocks and in mixing,
           so it labels the gas by origin: log K < 5.5 entrained disk gas,
           5.5-6.8 mixed (wind-disk mixing layers), 6.8-7.9 wind (injected at
           ~7.1, raised at shocks), > 7.9 unmixed initial halo (8.24);
  geometry per height z the plane area and mass in every entropy bin and in
           every temperature phase, and the area of fast outflowing gas
           (v_out > FAST_WIND_KMS, the free-wind cone; the swept-up halo
           shares the wind's entropy, so entropy cannot outline the cone):
           the cone radius sqrt(A_fast / pi), its opening angle and the
           radial width of the mixed gas A_mixed / (2 pi R_cone) (kpc-wide:
           the disk-halo interface, not a thin layer on the cone wall);

and caches them in data/studies/convergence3d<tag>.npz (resumable). With
--plot it compares cached runs (figures/cgols/comparisons/
<prefix>_convergence3d_*.png, prefix a_series by default).

    python cgols_convergence_3d.py --tag _A512 [--steps 2-60/2] [--workers 8] [--parts 3]
    python cgols_convergence_3d.py --plot A128=_A128 A256=_A256 A512=_A512 A1024=_A1024
    python cgols_convergence_3d.py --suffix _fv --cmap Reds --plot \
        FV128=_A128fv:cgols_snapshots_diagnostics/A128fv FV256=_A256fv:cgols_snapshots_diagnostics/A256fv \
        FV512=_A512fvf32 FV1024=_A1024fv FV2048=_A2048fv
    python cgols_convergence_3d.py --cmap-start 0.5667 --plot A256=_A256 A512=_A512 A1024=_A1024 --fv \
        FV256=_A256fv:cgols_snapshots_diagnostics/A256fv FV512=_A512fvf32 FV1024=_A1024fv FV2048=_A2048fv
        # merged FD (solid) + FV (dashed), 256-1024 in the 128-1024 colours: *_fdfv.png; an FV run beyond the FD
        # list (FV2048=_A2048fv appended to --fv) is drawn unpaired, dash-dotted in a darker colour
    python cgols_convergence_3d.py --suffix _fdfv_hires --colors tab:orange,tab:blue --diff --cross A1024:FV2048 \
        --plot A1024=_A1024 A2048=_A2048 --fv FV1024=_A1024fv FV2048=_A2048fv
        # 1024 + 2048 only, with an FV - FD panel (FV / FD on log panels) under every line panel, per resolution,
        # and FV-2048 - FD-1024 grey dotted: *_fdfv_hires.png (not on the phase/axis figure)

CPU only; it never imports cgols.py (whose autocvd would wait for a GPU).
--parts P splits every checkpoint's tiles into P tasks (all measurements are
sums over cells, so the parts add up); finished parts are cached in
convergence3d_v3<tag>_parts.npz, so a timed-out job loses only running parts.
"""

# ruff: noqa: E402

# general
import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

# CPU only: astronomix imports JAX, which would otherwise grab a (shared) GPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

# numerics
import numpy as np
import tensorstore

# units
from astropy import units as u

# astronomix
from astronomix import CodeUnits, SimulationConfig, get_registered_variables
from astronomix.analysis_helpers.emission import emission_conversions
from astronomix.option_classes.simulation_config import FINITE_DIFFERENCE, FDSolverConfig

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Must match cgols.py (not imported, see above).
CODE_UNITS = CodeUnits(1 * u.kiloparsec, 1e6 * u.M_sun, 100 * u.km / u.s)
BOX_SIZE_KPC = (10.0, 10.0, 20.0)
GAMMA = 5.0 / 3.0
CODE_TIME_MYR = float((1 * CODE_UNITS.code_time).to(u.Myr).value)
MSUN_PER_YR = float((1 * CODE_UNITS.code_mass / CODE_UNITS.code_time).to(u.M_sun / u.yr).value)
MOMENTUM_PER_YR = float(
    (1 * CODE_UNITS.code_mass * CODE_UNITS.code_velocity / CODE_UNITS.code_time).to(u.M_sun * u.km / u.s / u.yr).value
)
ERG_PER_S = float((1 * CODE_UNITS.code_energy / CODE_UNITS.code_time).to(u.erg / u.s).value)
CODE_MASS_MSUN = float((1 * CODE_UNITS.code_mass).to(u.M_sun).value)
CONVERSIONS = emission_conversions(CODE_UNITS)

HEIGHTS_KPC = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0])
ENTROPY_EDGES = (5.5, 6.8, 7.9)  # log10 K [K cm^2]
ENTROPY_BINS = ("entrained", "mixed", "wind", "halo")
FAST_WIND_KMS = 600.0  # ~half the free-wind speed (~1150 km/s)
PHASE_EDGES_K = (3e4, 5e5)  # cold | warm | hot
PHASES = ("cold", "warm", "hot")
RADIUS_EDGES_KPC = (0.5, 1.0, 2.0)  # R < 0.5 | 0.5-1 | 1-2 | > 2
DISK_HALF_HEIGHT_KPC = 0.5
HIST_MIN_HEIGHT_KPC = 1.0
LOG_N_EDGES = np.linspace(-6.0, 3.0, 91)
LOG_T_EDGES = np.linspace(3.0, 9.0, 121)
AXIS_RADIUS_KPC = 0.3

# High state of the feedback schedule (cgols.build_cgols_wind_params).
CC85_MDOT_MSUN_YR, CC85_EDOT_ERG_S, CC85_RADIUS_KPC = 12.0, 5.4e42, 0.3


# -------------------------------------------------------------
# ===================== ↓ Measuring ↓ =========================
# -------------------------------------------------------------


def _open(step_directory, name):
    context = tensorstore.Context({"cache_pool": {"total_bytes_limit": 0}})
    spec = {
        "driver": "zarr",
        "kvstore": {"driver": "ocdbt", "base": "file://" + os.path.abspath(step_directory) + "/", "path": name},
    }
    return tensorstore.open(spec, context=context, read=True).result()


def measure_checkpoint(step_directory, part=0, parts=1):
    """All per-snapshot measurements of one checkpoint (see the module docstring).

    With parts > 1 only every parts-th (x, y) tile from tile `part` on; the
    partial results add up (merge_parts).
    """
    state = _open(step_directory, "primitive_state")
    time_myr = float(_open(step_directory, "time").read().result()) * CODE_TIME_MYR
    num_vars, nx, ny, nz = state.shape
    variables = get_registered_variables(
        SimulationConfig(
            dimensionality=3,
            solver_mode=FINITE_DIFFERENCE,
            solver_config=FDSolverConfig(dual_energy=(num_vars == 6)),
        )
    )
    dx = BOX_SIZE_KPC[0] / nx  # kpc = code length
    x = (np.arange(nx) + 0.5) * dx - BOX_SIZE_KPC[0] / 2
    y = (np.arange(ny) + 0.5) * dx - BOX_SIZE_KPC[1] / 2
    z = (np.arange(nz) + 0.5) * dx - BOX_SIZE_KPC[2] / 2
    planes = [(np.argmin(np.abs(z - h)), np.argmin(np.abs(z + h))) for h in HEIGHTS_KPC]
    num_h, num_p, num_r = len(HEIGHTS_KPC), len(PHASES), len(RADIUS_EDGES_KPC) + 1

    num_k = len(ENTROPY_BINS)
    out = {
        "mdot_net_K": np.zeros((num_h, num_k)),
        "mdot_out_K": np.zeros((num_h, num_k)),
        "pdot_out_K": np.zeros((num_h, num_k)),
        "edot_net_K": np.zeros((num_h, num_k)),
        "mass_disk_K": np.zeros(num_k),
        "mass_halo_K": np.zeros(num_k),
        "zarea_K": np.zeros((num_k, nz)),
        "zmass_K": np.zeros((num_k, nz)),
        "zarea_T": np.zeros((num_p, nz)),
        "zarea_fast": np.zeros(nz),
        "mdot_net": np.zeros((num_h, num_p)),
        "mdot_out": np.zeros((num_h, num_p)),
        "pdot_out": np.zeros((num_h, num_p)),
        "edot_net": np.zeros((num_h, num_p)),
        "mdot_net_radius": np.zeros((num_h, num_r)),
        "mass_disk": np.zeros(num_p),
        "mass_halo": np.zeros(num_p),
        "hist_nT": np.zeros((len(LOG_N_EDGES) - 1, len(LOG_T_EDGES) - 1)),
        "axis_mass": np.zeros(nz),
        "axis_mass_v": np.zeros(nz),
        "axis_mass_logT": np.zeros(nz),
        "axis_mass_logn": np.zeros(nz),
    }
    sign_z = np.sign(z).astype(np.float32)
    in_disk = np.abs(z) < DISK_HALF_HEIGHT_KPC
    in_hist = np.abs(z) > HIST_MIN_HEIGHT_KPC

    chunk_x, chunk_y = state.chunk_layout.read_chunk.shape[1:3]
    tiles = [
        (slice(i, min(i + chunk_x, nx)), slice(j, min(j + chunk_y, ny)))
        for i in range(0, nx, chunk_x)
        for j in range(0, ny, chunk_y)
    ][part::parts]
    start, reported = time.time(), 0
    print(f"    {os.path.basename(step_directory)} part {part + 1}/{parts}: state {state.shape}, "
          f"read chunk {tuple(state.chunk_layout.read_chunk.shape)}, {len(tiles)} tiles", flush=True)
    # (a part can be empty when the checkpoint has fewer tiles than parts)
    pending = state[:, tiles[0][0], tiles[0][1], :].read() if tiles else None
    for index, (xs, ys) in enumerate(tiles):
        if 4 * index >= (reported + 1) * len(tiles):
            reported += 1
            print(f"    {os.path.basename(step_directory)} part {part + 1}/{parts}: tile {index}/{len(tiles)} "
                  f"of {chunk_x}x{chunk_y} after {time.time() - start:.0f} s", flush=True)
        block = pending.result()
        if index + 1 < len(tiles):
            pending = state[:, tiles[index + 1][0], tiles[index + 1][1], :].read()
        rho = block[variables.density_index]
        vx = block[variables.velocity_index.x]
        vy = block[variables.velocity_index.y]
        vz = block[variables.velocity_index.z]
        pressure = block[variables.pressure_index]
        del block
        temperature = pressure / rho * np.float32(CONVERSIONS.kelvin_per_code_specific_energy)
        phase = np.digitize(temperature, PHASE_EDGES_K).astype(np.int8)
        log_entropy = np.log10(
            temperature / (rho * np.float32(CONVERSIONS.total_number_density_per_code_density)) ** np.float32(2 / 3)
        )
        kbin = np.digitize(log_entropy, ENTROPY_EDGES).astype(np.int8)
        del log_entropy
        radius = np.hypot(x[xs][:, None], y[ys][None, :]).astype(np.float32)
        radius_bin = np.digitize(radius, RADIUS_EDGES_KPC)

        # Plane fluxes (code units, per cell area dx^2).
        for h, (k_north, k_south) in enumerate(planes):
            for k, side in ((k_north, 1.0), (k_south, -1.0)):
                r, v_out, p = rho[:, :, k], side * vz[:, :, k], pressure[:, :, k]
                v2 = vx[:, :, k] ** 2 + vy[:, :, k] ** 2 + vz[:, :, k] ** 2
                ph = phase[:, :, k]
                kb = kbin[:, :, k]
                mass_flux = r * v_out * dx**2
                outflowing = v_out > 0
                energy_flux = (0.5 * r * v2 + GAMMA / (GAMMA - 1) * p) * v_out * dx**2
                momentum_flux = np.where(outflowing, r * v_out**2 + p, 0.0) * dx**2
                for q in range(num_p):
                    sel = ph == q
                    out["mdot_net"][h, q] += mass_flux[sel].sum(dtype=np.float64)
                    out["mdot_out"][h, q] += mass_flux[sel & outflowing].sum(dtype=np.float64)
                    out["pdot_out"][h, q] += momentum_flux[sel].sum(dtype=np.float64)
                    out["edot_net"][h, q] += energy_flux[sel].sum(dtype=np.float64)
                for b in range(num_k):
                    sel = kb == b
                    out["mdot_net_K"][h, b] += mass_flux[sel].sum(dtype=np.float64)
                    out["mdot_out_K"][h, b] += mass_flux[sel & outflowing].sum(dtype=np.float64)
                    out["pdot_out_K"][h, b] += momentum_flux[sel].sum(dtype=np.float64)
                    out["edot_net_K"][h, b] += energy_flux[sel].sum(dtype=np.float64)
                out["mdot_net_radius"][h] += np.bincount(
                    radius_bin.ravel(), weights=mass_flux.ravel().astype(np.float64), minlength=num_r
                )

        # Masses by region and phase.
        cell_mass = rho * dx**3
        for q in range(num_p):
            sel = phase == q
            out["mass_disk"][q] += cell_mass[:, :, in_disk][sel[:, :, in_disk]].sum(dtype=np.float64)
            out["mass_halo"][q] += cell_mass[:, :, ~in_disk][sel[:, :, ~in_disk]].sum(dtype=np.float64)

        for b in range(num_k):
            sel = kbin == b
            out["mass_disk_K"][b] += cell_mass[:, :, in_disk][sel[:, :, in_disk]].sum(dtype=np.float64)
            out["mass_halo_K"][b] += cell_mass[:, :, ~in_disk][sel[:, :, ~in_disk]].sum(dtype=np.float64)
            out["zarea_K"][b] += sel.sum(axis=(0, 1)) * dx**2
            out["zmass_K"][b] += np.where(sel, cell_mass, 0).sum(axis=(0, 1), dtype=np.float64)
        for q in range(num_p):
            out["zarea_T"][q] += (phase == q).sum(axis=(0, 1)) * dx**2
        out["zarea_fast"] += (vz * sign_z > np.float32(FAST_WIND_KMS / 100.0)).sum(axis=(0, 1)) * dx**2

        # Mass-weighted (log n, log T) histogram of the outflow region.
        log_n = np.log10(rho[:, :, in_hist] * np.float32(CONVERSIONS.total_number_density_per_code_density))
        log_t = np.log10(temperature[:, :, in_hist])
        i_n = np.clip(np.searchsorted(LOG_N_EDGES, log_n.ravel()) - 1, 0, len(LOG_N_EDGES) - 2)
        i_t = np.clip(np.searchsorted(LOG_T_EDGES, log_t.ravel()) - 1, 0, len(LOG_T_EDGES) - 2)
        out["hist_nT"] += np.bincount(
            i_n * (len(LOG_T_EDGES) - 1) + i_t,
            weights=cell_mass[:, :, in_hist].ravel().astype(np.float64),
            minlength=out["hist_nT"].size,
        ).reshape(out["hist_nT"].shape)
        del log_n, log_t, i_n, i_t

        # Free-wind axis profile, R < AXIS_RADIUS_KPC.
        axis = radius < AXIS_RADIUS_KPC
        if axis.any():
            m = cell_mass[axis]  # (cells, nz)
            out["axis_mass"] += m.sum(axis=0, dtype=np.float64)
            out["axis_mass_v"] += (m * vz[axis] * sign_z).sum(axis=0, dtype=np.float64)
            out["axis_mass_logT"] += (m * np.log10(temperature[axis])).sum(axis=0, dtype=np.float64)
            out["axis_mass_logn"] += (
                m * np.log10(rho[axis] * np.float32(CONVERSIONS.total_number_density_per_code_density))
            ).sum(axis=0, dtype=np.float64)
        del rho, vx, vy, vz, pressure, temperature, phase, kbin, cell_mass

    # Physical units.
    for key in ("mdot_net", "mdot_out", "mdot_net_radius", "mdot_net_K", "mdot_out_K"):
        out[key] *= MSUN_PER_YR
    out["pdot_out"] *= MOMENTUM_PER_YR
    out["pdot_out_K"] *= MOMENTUM_PER_YR
    out["edot_net"] *= ERG_PER_S
    out["edot_net_K"] *= ERG_PER_S
    for key in ("mass_disk", "mass_halo", "hist_nT", "mass_disk_K", "mass_halo_K", "zmass_K"):
        out[key] *= CODE_MASS_MSUN
    out["time_myr"] = time_myr
    out["z_kpc"] = z
    out["dim"] = nx
    return out


def _measure(args):
    step, step_directory, part, parts = args
    start = time.time()
    result = measure_checkpoint(step_directory, part, parts)
    return step, part, result, time.time() - start


# Not sums over cells: identical in every part.
_PER_SNAPSHOT = ("time_myr", "z_kpc", "dim")


def merge_parts(results):
    """Sum the partial measurements of one checkpoint."""
    merged = dict(results[0])
    for result in results[1:]:
        for key, value in result.items():
            if key not in _PER_SNAPSHOT:
                merged[key] = merged[key] + value
    return merged


def parse_steps(spec, available):
    """'all', 'a-b', 'a-b/k' (every k-th) or a comma list, intersected with available."""
    if spec == "all":
        return list(available)
    if "," in spec:
        wanted = {int(s) for s in spec.split(",")}
        return [s for s in available if s in wanted]
    stride = 1
    if "/" in spec:
        spec, stride = spec.split("/")
        stride = int(stride)
    first, last = (int(p) for p in spec.split("-")) if "-" in spec else (int(spec), int(spec))
    return [s for s in available if first <= s <= last and (s - first) % stride == 0]


def cache_path(tag):
    # v3: + entropy bins, per-height geometry and the fast-wind cone area.
    return os.path.join(SCRIPT_DIR, "data", "studies", f"convergence3d_v3{tag}.npz")


def load_cache(tag, suffix=""):
    path = cache_path(tag + suffix)
    if not os.path.exists(path):
        return {}
    data = np.load(path, allow_pickle=True)
    return data["records"].item()


def save_cache(tag, records, suffix=""):
    path = cache_path(tag + suffix)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path + ".tmp.npz", records=np.array(records, dtype=object))
    os.replace(path + ".tmp.npz", path)


def run(tag, checkpoint_dir, steps_spec, workers, parts=1):
    checkpoint_dir = checkpoint_dir or os.path.join(SCRIPT_DIR, "data", f"cgols_checkpoints{tag}")
    available = sorted(int(e) for e in os.listdir(checkpoint_dir) if e.isdigit())
    records = load_cache(tag)
    todo = [s for s in parse_steps(steps_spec, available) if s not in records]
    # Skip step directories still being transferred (no Orbax commit marker yet).
    todo = [s for s in todo if os.path.exists(os.path.join(checkpoint_dir, str(s), "_CHECKPOINT_METADATA"))]
    # Finished parts of earlier (timed-out) jobs, keyed (step, part); only
    # valid for the same number of parts.
    done = {key: value for key, value in load_cache(tag, "_parts").items() if value["parts"] == parts}
    print(f"{tag}: {len(records)} cached, {len(todo)} to measure from {checkpoint_dir}"
          + (f" in {parts} parts each ({sum(key[0] in todo for key in done)} parts cached)" if parts > 1 else ""),
          flush=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [(s, os.path.join(checkpoint_dir, str(s)), p, parts)
                for s in todo for p in range(parts) if (s, p) not in done]
        futures = [pool.submit(_measure, job) for job in jobs]
        for step in todo:  # checkpoints whose parts were all cached already
            if all((step, p) in done for p in range(parts)):
                records[step] = merge_parts([done[(step, p)]["result"] for p in range(parts)])
                save_cache(tag, records)
        for future in as_completed(futures):
            step, part, result, seconds = future.result()
            if parts > 1:
                done[(step, part)] = {"result": result, "parts": parts}
                save_cache(tag, done, "_parts")
                print(f"  [{step:3d}] part {part + 1}/{parts} done ({seconds:.0f} s)", flush=True)
                if not all((step, p) in done for p in range(parts)):
                    continue
                result = merge_parts([done[(step, p)]["result"] for p in range(parts)])
            records[step] = result
            save_cache(tag, records)
            print(
                f"  [{step:3d}] t = {result['time_myr']:6.2f} Myr  "
                f"Mdot(5 kpc) = {result['mdot_net'][5].sum():6.2f} Msun/yr  ({seconds:.0f} s)",
                flush=True,
            )


# -------------------------------------------------------------
# ===================== ↓ CC85 reference ↓ ====================
# -------------------------------------------------------------


def cc85_profile(radius_kpc, mdot=CC85_MDOT_MSUN_YR, edot=CC85_EDOT_ERG_S, r_inj=CC85_RADIUS_KPC, gamma=GAMMA):
    """Chevalier & Clegg (1985) n [cm^-3], T [K], v [km/s] at the given radii."""
    from scipy.optimize import brentq

    def inside(mach, x):
        return (
            ((3 * gamma + 1 / mach**2) / (1 + 3 * gamma)) ** (-(3 * gamma + 1) / (5 * gamma + 1))
            * (((gamma - 1) + 2 / mach**2) / (1 + gamma)) ** ((gamma + 1) / (2 * (5 * gamma + 1)))
            - x
        )

    def outside(mach, x):
        return mach ** (2 / (gamma - 1)) * (((gamma - 1) + 2 / mach**2) / (1 + gamma)) ** (
            (gamma + 1) / (2 * (gamma - 1))
        ) - x**2

    mdot_cgs = (mdot * u.M_sun / u.yr).to(u.g / u.s).value
    r_cgs = (r_inj * u.kpc).to(u.cm).value
    v_inf = np.sqrt(2 * edot / mdot_cgs)
    mu_mp = 0.6 * 1.6726e-24
    n, temperature, velocity = [], [], []
    for r in np.atleast_1d(radius_kpc):
        x = max(r / r_inj, 1e-4)
        if x < 1:
            mach = brentq(inside, 1e-6, 1.0, args=(x,))
        else:
            mach = brentq(outside, 1.0, 1e4, args=(x,))
        # v from Bernoulli: v^2/2 + c^2/(gamma-1) = v_inf^2/2, c = v/M.
        v = v_inf / np.sqrt(1 + 2 / ((gamma - 1) * mach**2))
        c = v / mach
        if x < 1:
            # Uniform mass source q = Mdot / V: rho v = q r / 3.
            rho = (mdot_cgs / (4 / 3 * np.pi * r_cgs**3)) * (x * r_cgs) / (3 * v)
        else:
            rho = mdot_cgs / (4 * np.pi * (x * r_cgs) ** 2 * v)
        n.append(rho / mu_mp)
        temperature.append(c**2 * mu_mp / (gamma * 1.380649e-16))
        velocity.append(v / 1e5)
    return np.array(n), np.array(temperature), np.array(velocity)


# -------------------------------------------------------------
# ===================== ↓ Plotting ↓ ==========================
# -------------------------------------------------------------


RIM_DENSITY_CM3 = 3.0  # between the cavity (~0.1) and the disk (~25-75 cm^-3)
RIM_SEARCH_KPC = (0.4, 3.0)


def rim_metrics(frame_dir, num_angles=720):
    """Cavity-rim roughness in the midplane slice n_xy of every frame.

    Along num_angles rays from the centre, the rim radius is the first radius
    in RIM_SEARCH_KPC where n exceeds RIM_DENSITY_CM3. Returns times [Myr],
    the mean rim radius [kpc], its relative scatter sigma_R / <R>, and the
    dominant azimuthal mode number m of R(phi) - mean.
    """
    files = sorted(f for f in os.listdir(frame_dir) if f.startswith("frame_") and f.endswith(".npz"))
    radii = np.linspace(*RIM_SEARCH_KPC, 600)
    angles = np.linspace(0, 2 * np.pi, num_angles, endpoint=False)
    times, mean_r, scatter, mode = [], [], [], []
    for name in files:
        frame = np.load(os.path.join(frame_dir, name))
        density = frame["n_xy"]
        cells = density.shape[0]
        dx = BOX_SIZE_KPC[0] / cells
        ix = np.clip(((radii[None, :] * np.cos(angles)[:, None] + BOX_SIZE_KPC[0] / 2) / dx).astype(int), 0, cells - 1)
        iy = np.clip(((radii[None, :] * np.sin(angles)[:, None] + BOX_SIZE_KPC[1] / 2) / dx).astype(int), 0, cells - 1)
        above = density[ix, iy] > RIM_DENSITY_CM3
        first = np.where(above.any(axis=1), above.argmax(axis=1), len(radii) - 1)
        rim = radii[first]
        times.append(float(frame["time_myr"]))
        mean_r.append(rim.mean())
        scatter.append(rim.std() / rim.mean())
        power = np.abs(np.fft.rfft(rim - rim.mean())) ** 2
        mode.append(int(np.argmax(power[1:]) + 1))
    order = np.argsort(times)
    return tuple(np.array(a)[order] for a in (times, mean_r, scatter, mode))


def _series(records, key, reducer):
    steps = sorted(records)
    t = np.array([records[s]["time_myr"] for s in steps])
    return t, np.array([reducer(records[s][key]) for s in steps])


#: A run with fewer cached snapshots than this is drawn as markers, not a line
#: (e.g. a run whose checkpoints were pruned to a few kept states).
SPARSE_SNAPSHOTS = 8
#: Scheme names of the merged FD + FV figures (--fv).
FD_NAME, FV_NAME = "FD WENO5", "FV VL2"


def plot(runs, suffix="", cmap="Blues", fv_runs=None, cmap_start=0.35, name_prefix="a_series", color_list=None,
         diff=False, cross=()):
    """Compare cached runs; with fv_runs, FD (solid) and FV (dashed) in one figure set.

    fv_runs pairs with runs by position (same resolution, same colour); FV runs beyond the FD list are drawn
    unpaired (dash-dotted, a darker colour, e.g. FV-2048). color_list overrides the colormap (one colour per FD
    run). diff (merged only) adds a panel under every line panel with FV - FD per resolution (FV / FD on a log
    panel); cross adds (FD label, FV label) pairs across resolutions to it, grey dotted (e.g. FD-1024 vs FV-2048).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D

    merged = bool(fv_runs)
    fv_runs = list(fv_runs or [])
    # A run is LABEL=TAG, or LABEL=TAG:FRAMES_DIR when its frames are not in
    # cgols_snapshots<TAG> (e.g. the FV runs under cgols_snapshots_diagnostics/).
    frame_dirs = {}
    for label, tag in runs + fv_runs:
        tag, _, frames = tag.partition(":")
        frame_dirs[label] = frames or f"cgols_snapshots{tag}"
    runs = [(label, tag.partition(":")[0]) for label, tag in runs]
    fv_runs = [(label, tag.partition(":")[0]) for label, tag in fv_runs]
    all_runs = runs + fv_runs
    data = {label: load_cache(tag) for label, tag in all_runs}
    data = {label: rec for label, rec in data.items() if rec}
    # One colour per run (per resolution when merged: the FV run takes its FD
    # partner's), also for runs without a 3D cache (frame/emission panels only).
    labels = [label for label, _ in runs]
    colors = dict(zip(labels, plt.get_cmap(cmap)(np.linspace(cmap_start, 1.0, len(labels)))))
    if color_list:
        colors.update(zip(labels, color_list))
    for (fd_label, _), (fv_label, _) in zip(runs, fv_runs):
        colors[fv_label] = colors[fd_label]
    # FV runs beyond the FD list (e.g. FV-2048, no FD-2048) are unpaired: dash-dotted, in the ladder's darkest
    # colour darkened once more per extra run.
    unpaired = [label for label, _ in fv_runs[len(runs):]]
    for k, label in enumerate(unpaired, start=1):
        colors[label] = np.array(plt.get_cmap(cmap)(1.0)) * np.array([0.55**k] * 3 + [1.0])
    fv_labels = {label for label, _ in fv_runs}
    sparse = {label: len(rec) for label, rec in data.items() if len(rec) < SPARSE_SNAPSHOTS}
    fig_dir = os.path.join(SCRIPT_DIR, "figures", "cgols", "comparisons")
    os.makedirs(fig_dir, exist_ok=True)
    series = f"{name_prefix.split('_')[0].upper()}-series"  # a_series -> "A-series"
    h1, h5 = int(np.argmin(np.abs(HEIGHTS_KPC - 1))), int(np.argmin(np.abs(HEIGHTS_KPC - 5)))

    diff = diff and merged
    pairs = list(zip([label for label, _ in runs], [label for label, _ in fv_runs]))
    #: per axes: run label -> (x, y) of its curve, for the difference panels
    traces = {}

    def draw(ax, x, y, label, series=True, method="plot", legend_label=None, **kwargs):
        """One run's curve: colour by run, dashed for FV when merged, markers if sparse."""
        if diff:
            traces.setdefault(ax, {})[label] = (np.asarray(x, float), np.asarray(y, float))
        style = {"color": colors[label], "label": label if legend_label is None else legend_label}
        if merged:
            style["ls"] = "-." if label in unpaired else "--" if label in fv_labels else "-"
        if series and label in sparse:
            style.update(ls="none", marker="o", ms=5)
            if legend_label is None:
                style["label"] = f"{label} ({sparse[label]} snapshots)"
        style.update(kwargs)
        getattr(ax, method)(x, y, **style)

    def legend(ax, notes=(), **kwargs):
        """Per-run legend, or (merged) resolution colours + scheme line styles."""
        kwargs.setdefault("fontsize", 8)
        if not merged:
            ax.legend(**kwargs)
            return
        handles = [Line2D([], [], color=colors[label], lw=2.5, label=label) for label, _ in runs]
        handles += [Line2D([], [], color=colors[label], lw=2.0, ls="-.", label=f"{label} (no FD partner, dash-dot)")
                    for label in unpaired]
        handles += [
            Line2D([], [], color="0.25", ls="-", label=f"{FD_NAME} (solid)"),
            Line2D([], [], color="0.25", ls="--", label=f"{FV_NAME} (dashed)"),
        ]
        handles += [
            Line2D([], [], color=colors[label], ls="none", marker="o", ms=5, label=f"{label}: {count} snapshots only")
            for label, count in sparse.items()
        ]
        handles += [Line2D([], [], ls="none", label=note) for note in list(notes) + diff_notes()]
        ax.legend(handles=handles, **kwargs)

    def add_diffs(fig, height=0.42):
        """Under every axes with an FD/FV pair: FV - FD (FV / FD if log) per pair, on the FD run's x."""
        if not diff:
            return
        from mpl_toolkits.axes_grid1 import make_axes_locatable

        for ax, curves in traces.items():
            todo = [(fd, fv, False) for fd, fv in pairs] + [(fd, fv, True) for fd, fv in cross]
            todo = [p for p in todo if p[0] in curves and p[1] in curves]
            if not todo:
                continue
            log = ax.get_yscale() == "log"
            ratios = []
            dax = make_axes_locatable(ax).append_axes("bottom", size=f"{height * 100:.0f}%", pad=0.06, sharex=ax)
            for fd, fv, is_cross in todo:
                (xd, yd), (xv, yv) = curves[fd], curves[fv]
                order = np.argsort(xv)
                inside = (xd >= xv.min()) & (xd <= xv.max())
                yi = np.interp(xd[inside], xv[order], yv[order])
                with np.errstate(divide="ignore", invalid="ignore"):
                    d = yi / yd[inside] if log else yi - yd[inside]
                style = ({"color": "0.45", "ls": ":", "lw": 1.6} if is_cross else {"color": colors[fd], "lw": 1.3})
                dax.plot(xd[inside], d, **style)
                ratios.append(d[np.isfinite(d) & (d > 0)])
            dax.axhline(1.0 if log else 0.0, color="k", lw=0.7)
            ratios = np.concatenate(ratios) if ratios else np.array([1.0])
            if log and ratios.size and (ratios.max() > 3 or ratios.min() < 1 / 3):  # a wide ratio: log axis
                from matplotlib.ticker import FuncFormatter

                dax.set_yscale("log")
                dax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            dax.set_ylabel("FV / FD" if log else "FV $-$ FD", fontsize=8)
            dax.tick_params(labelsize=8)
            dax.grid(alpha=0.3)
            if ax.get_xlabel():
                dax.set_xlabel(ax.get_xlabel())
                ax.set_xlabel("")
            ax.tick_params(labelbottom=False)
            if any(patch.get_zorder() == 0 for patch in ax.patches):  # the 15-40 Myr band of the time panels
                dax.axvspan(15, 40, color="0.93", zorder=0)
        traces.clear()  # the next figure starts afresh

    def diff_notes():
        if not diff or not traces:
            return []
        notes = ["lower panels: FV $-$ FD at equal N (FV / FD on log panels)"]
        notes += [f"grey dotted: {fv} $-$ {fd}" for fd, fv in cross]
        return notes

    def window_label(label, steps):
        return f"{label} (1 snapshot)" if len(steps) == 1 else label

    title_tail = f" -- {FD_NAME} solid, {FV_NAME} dashed" if merged else ""

    # 1) Phase-resolved fluxes against time at 1 and 5 kpc.
    tall = 1.45 if diff else 1.0  # room for the difference panels
    fig, axes = plt.subplots(3, 4, figsize=(22, 12 * tall), sharex=True)
    for label, rec in data.items():
        for col, (h, name) in enumerate(((h1, "1 kpc"), (h5, "5 kpc"))):
            for row, q in enumerate(range(3)):
                t, v = _series(rec, "mdot_out", lambda a, h=h, q=q: a[h, q])
                draw(axes[row, col], t, v, label)
                axes[row, col].set_title(f"outflowing mass flux, {PHASES[q]}, |z| = {name}")
            t, v = _series(rec, "edot_net", lambda a, h=h: a[h].sum())
            draw(axes[0, 2 + col], t, v / 1e42, label)
            axes[0, 2 + col].set_title(f"net energy flux |z| = {name} [1e42 erg/s]")
            t, v = _series(rec, "pdot_out", lambda a, h=h: a[h].sum())
            draw(axes[1, 2 + col], t, v / 1e3, label)
            axes[1, 2 + col].set_title(f"outward momentum flux |z| = {name} [1e3 Msun km/s/yr]")
            t, v = _series(rec, "mass_disk", lambda a: a.sum())
            draw(axes[2, 2], t, v / 1e9, label)
            t, v = _series(rec, "mass_halo", lambda a: a[0] + a[1])
            draw(axes[2, 3], t, v / 1e8, label)
    axes[2, 2].set_title("disk mass |z| < 0.5 kpc [1e9 Msun]")
    axes[2, 3].set_title("cold+warm halo mass |z| > 0.5 kpc [1e8 Msun]")
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.axvspan(15, 40, color="0.93", zorder=0)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$M_\odot$/yr")
    for ax in axes[-1]:
        ax.set_xlabel("t [Myr]")
    legend(axes[0, 0])
    fig.suptitle(f"{series}, full 3D states: phase-resolved fluxes (cold < 3e4 K < warm < 5e5 K < hot)" + title_tail)
    add_diffs(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.985) if merged else None)  # merged: longer suptitle
    fig.savefig(os.path.join(fig_dir, f"{name_prefix}_convergence3d_fluxes_T{suffix}.png"), dpi=130)

    # 1b) The same by entropy (origin): entrained / mixed / wind / halo.
    fig, axes = plt.subplots(4, 4, figsize=(22, 15 * tall), sharex=True)
    for label, rec in data.items():
        for col, (h, name) in enumerate(((h1, "1 kpc"), (h5, "5 kpc"))):
            for b, bin_name in enumerate(ENTROPY_BINS):
                t, v = _series(rec, "mdot_out_K", lambda a, h=h, b=b: a[h, b])
                draw(axes[b, col], t, v, label)
                axes[b, col].set_title(f"outflowing mass flux, {bin_name}, |z| = {name}")
        for row, (key, h, scale, title) in enumerate((
            ("edot_net_K", h1, 1e42, "net energy flux |z| = 1 kpc [1e42 erg/s]"),
            ("edot_net_K", h5, 1e42, "net energy flux |z| = 5 kpc [1e42 erg/s]"),
            ("pdot_out_K", h1, 1e3, "outward momentum flux |z| = 1 kpc [1e3 Msun km/s/yr]"),
            ("pdot_out_K", h5, 1e3, "outward momentum flux |z| = 5 kpc [1e3 Msun km/s/yr]"),
        )):
            t, v = _series(rec, key, lambda a, h=h: a[h].sum())
            draw(axes[row, 2], t, v / scale, label)
            axes[row, 2].set_title(title)
        for row, (key, reducer, scale, title) in enumerate((
            ("mass_disk_K", lambda a: a.sum(), 1e9, "disk mass |z| < 0.5 kpc [1e9 Msun]"),
            ("mass_halo_K", lambda a: a[0], 1e8, "entrained (log K < 5.5) mass |z| > 0.5 kpc [1e8 Msun]"),
            ("mass_halo_K", lambda a: a[1], 1e8, "mixed (5.5-6.8) mass |z| > 0.5 kpc [1e8 Msun]"),
            ("mass_halo_K", lambda a: a[2], 1e8, "wind-entropy (6.8-7.9) mass |z| > 0.5 kpc [1e8 Msun]"),
        )):
            t, v = _series(rec, key, reducer)
            draw(axes[row, 3], t, v / scale, label)
            axes[row, 3].set_title(title)
    for ax in axes.flat:
        ax.grid(alpha=0.3)
        ax.axvspan(15, 40, color="0.93", zorder=0)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$M_\odot$/yr")
    for ax in axes[-1]:
        ax.set_xlabel("t [Myr]")
    legend(axes[0, 0])
    fig.suptitle(f"{series}, " "full 3D states: fluxes by entropy K = T/n$^{2/3}$ [K cm$^2$]: entrained < 10$^{5.5}$ "
                 "< mixed < 10$^{6.8}$ < wind < 10$^{7.9}$ < unmixed halo" + title_tail)
    add_diffs(fig)
    fig.tight_layout(rect=(0, 0, 1, 0.985) if merged else None)  # merged: longer suptitle
    fig.savefig(os.path.join(fig_dir, f"{name_prefix}_convergence3d_fluxes{suffix}.png"), dpi=130)

    # 2) Time-averaged flux profiles against height, two windows, by entropy bin.
    fig, axes = plt.subplots(2, 5, figsize=(26, 9 * tall))
    for row, window in enumerate(((15, 30), (30, 45))):
        notes, single = [], False
        for label, rec in data.items():
            steps = [s for s in sorted(rec) if window[0] <= rec[s]["time_myr"] <= window[1]]
            if not steps:
                notes.append(f"{label}: no snapshot in {window[0]}-{window[1]} Myr")
                continue
            if len(steps) == 1:
                single = True
                notes.append(f"{label}: 1 snapshot ({rec[steps[0]]['time_myr']:.1f} Myr)")
            mean = lambda key: np.mean([rec[s][key] for s in steps], axis=0)
            for b, bin_name in enumerate(ENTROPY_BINS):
                draw(axes[row, b], HEIGHTS_KPC, mean("mdot_out_K")[:, b], label, series=False, marker="o",
                     legend_label=window_label(label, steps))
                axes[row, b].set_title(f"{bin_name} outflow, {window[0]}-{window[1]} Myr")
            draw(axes[row, 4], HEIGHTS_KPC, mean("mdot_net").sum(axis=1), label, series=False, marker="o",
                 legend_label=window_label(label, steps))
            axes[row, 4].set_title(f"net total, {window[0]}-{window[1]} Myr")
        if merged:
            legend(axes[row, 0], notes=notes)
        elif row == 0 or single:
            axes[row, 0].legend(fontsize=8)
    for ax in axes.flat:
        ax.set(xlabel="|z| [kpc]", ylabel=r"$\dot M$ [$M_\odot$/yr]")
        ax.grid(alpha=0.3)
    if merged:
        fig.suptitle(f"{series}, window-mean outflow by entropy bin against height" + title_tail)
    add_diffs(fig)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{name_prefix}_convergence3d_profiles{suffix}.png"), dpi=130)

    # 3) Phase diagrams at ~35 Myr, one per resolution, and the free-wind axis vs CC85.
    def phase_panel(ax, label, norm):
        rec = data[label]
        step = min(rec, key=lambda s: abs(rec[s]["time_myr"] - 35))
        r = rec[step]
        mesh = ax.pcolormesh(LOG_N_EDGES, LOG_T_EDGES, r["hist_nT"].T, norm=norm, cmap="viridis")
        ax.set(title=f"{label}: mass in |z| > 1 kpc, {r['time_myr']:.1f} Myr", xlabel="log n", ylabel="log T")
        log_n_line = np.array([LOG_N_EDGES[0], LOG_N_EDGES[-1]])
        for edge in ENTROPY_EDGES:  # constant entropy: log T = log K + 2/3 log n
            ax.plot(log_n_line, edge + 2 / 3 * log_n_line, "w--", lw=0.8)
        ax.set(xlim=(LOG_N_EDGES[0], LOG_N_EDGES[-1]), ylim=(LOG_T_EDGES[0], LOG_T_EDGES[-1]))
        return mesh

    if merged:
        num_cols = max(len(runs), len(fv_runs), 3)
        fig, axes = plt.subplots(3, num_cols, figsize=(5.0 * num_cols + 1.5, 14), squeeze=False, layout="constrained")
        vmax = max(data[label][s]["hist_nT"].max() for label in data for s in data[label])
        norm = LogNorm(1e3, vmax)
        for row, scheme_runs in enumerate((runs, fv_runs)):
            for col, (label, _) in enumerate(scheme_runs):
                if label in data:
                    mesh = phase_panel(axes[row, col], label, norm)
                else:
                    axes[row, col].axis("off")
            for ax in axes[row, len(scheme_runs):]:
                ax.axis("off")
        fig.colorbar(mesh, ax=axes[:2, :], label=r"mass per bin [$M_\odot$]", shrink=0.8)
        axis_row = axes[2]
    else:
        fig, axes = plt.subplots(2, max(len(data), 3), figsize=(5.5 * max(len(data), 3), 10), squeeze=False)
        for col, label in enumerate(data):
            phase_panel(axes[0, col], label, LogNorm(1e3, None))
        axis_row = axes[1]
    zs = np.linspace(0.05, 9.5, 200)
    n_cc, t_cc, v_cc = cc85_profile(zs)
    for label, rec in data.items():
        steps = [s for s in sorted(rec) if 20 <= rec[s]["time_myr"] <= 40]
        if not steps:
            continue
        z = rec[steps[0]]["z_kpc"]
        m = np.mean([rec[s]["axis_mass"] for s in steps], axis=0)
        north = z > 0
        for ax, key, conv in (
            (axis_row[0], "axis_mass_logn", lambda a: 10**a),
            (axis_row[1], "axis_mass_logT", lambda a: 10**a),
            (axis_row[2], "axis_mass_v", lambda a: a * 100),
        ):
            value = np.mean([rec[s][key] for s in steps], axis=0) / np.maximum(m, 1e-300)
            draw(ax, z[north], conv(value[north]), label, series=False, legend_label=window_label(label, steps))
    for ax, ref, name in ((axis_row[0], n_cc, "n [cm^-3]"), (axis_row[1], t_cc, "T [K]"), (axis_row[2], v_cc, "v_z [km/s]")):
        ax.plot(zs, ref, "k--" if not merged else "k:", lw=1, label="CC85 (high state)")
        ax.set(xlabel="z [kpc]", ylabel=name, title=f"free-wind axis R < {AXIS_RADIUS_KPC} kpc, 20-40 Myr")
        if name != "v_z [km/s]":
            ax.set_yscale("log")
        ax.grid(alpha=0.3)
    if merged:
        notes = []
        for label, rec in data.items():
            steps = [s for s in sorted(rec) if 20 <= rec[s]["time_myr"] <= 40]
            if len(steps) == 1:
                notes.append(f"{label}: 1 snapshot ({rec[steps[0]]['time_myr']:.1f} Myr)")
        traces.clear()  # no difference panels here (the constrained layout does not place divider axes)
        legend(axis_row[0], notes=notes + ["CC85 (high state): black dotted"])
    else:
        axis_row[0].legend(fontsize=8)
    for ax in axis_row[3:]:
        ax.axis("off")
    if merged:
        fig.suptitle(f"Phase diagrams at ~35 Myr ({FD_NAME} top row, {FV_NAME} middle row, same colour scale) "
                     "and the free-wind axis" + title_tail)
    else:
        fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{name_prefix}_convergence3d_phases_axis{suffix}.png"), dpi=130)

    # 4) Instability onset at the cavity rim, from the frames' midplane slices.
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5 * tall))
    for label, tag in all_runs:
        frame_dir = os.path.join(SCRIPT_DIR, frame_dirs[label])
        if not os.path.isdir(frame_dir):
            continue
        t, mean_r, scatter, _ = rim_metrics(frame_dir)
        draw(axes[0], t, scatter, label, series=False)
        draw(axes[1], t, mean_r, label, series=False)
    axes[0].set(xlabel="t [Myr]", ylabel=r"$\sigma_R / \langle R \rangle$",
                title=f"midplane cavity rim roughness (n = {RIM_DENSITY_CM3:g} cm$^{{-3}}$)", yscale="log")
    axes[1].set(xlabel="t [Myr]", ylabel=r"$\langle R_\mathrm{rim} \rangle$ [kpc]", title="mean cavity rim radius")
    for ax in axes:
        ax.grid(alpha=0.3)
        if not merged:
            ax.legend(fontsize=8)
    if merged:
        sparse_backup = dict(sparse)
        sparse.clear()  # the rim comes from every frame
        legend(axes[0], loc="lower right")
        sparse.update(sparse_backup)
    add_diffs(fig)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{name_prefix}_convergence_rim{suffix}.png"), dpi=130)

    # 5) Morphology from the 3D states: wind radius / opening angle, hot area,
    #    mixed gas and the mixing-layer thickness, per height (N/S averaged).
    def per_side(rec, step, key, b=None):
        z = rec[step]["z_kpc"]
        values = rec[step][key] if b is None else rec[step][key][b]
        north = z > 0
        return z[north], 0.5 * (values[north] + values[~north][::-1])

    def wind_radius(rec, step):
        z, area = per_side(rec, step, "zarea_fast")
        return z, np.sqrt(area / np.pi)

    def morphology(axes, block_labels, prefix=""):
        for label in block_labels:
            rec = data[label]
            c = colors[label]
            plotted = set()
            for T, ls in ((25, "-"), (37.5, "--")):
                step = min(rec, key=lambda s: abs(rec[s]["time_myr"] - T))
                if step in plotted:  # a sparse run: both targets map to one snapshot
                    continue
                plotted.add(step)
                z, radius = wind_radius(rec, step)
                axes[0, 0].plot(z, radius, ls, color=c, label=f"{label} {rec[step]['time_myr']:.1f} Myr")
            steps = sorted(rec)
            t = np.array([rec[s]["time_myr"] for s in steps])
            # The cone reaches the box edge (|x| = 5 kpc) by z ~ 3 kpc, and the
            # mixed gas lives below ~1.5 kpc: measure at z = 1 and 2 kpc.
            note = f" ({sparse[label]} snapshots)" if label in sparse else ""

            def line(ls, marker="o", label=label):
                """A line style, or markers only (o: z = 1, s: z = 2) for a sparse run."""
                return {"ls": "none", "marker": marker, "ms": 5} if label in sparse else {"ls": ls}
            for height, ls in ((1.0, "-"), (2.0, "--")):
                angle, thickness = [], []
                for s in steps:
                    z, radius = wind_radius(rec, s)
                    k = int(np.argmin(np.abs(z - height)))
                    angle.append(np.degrees(np.arctan(radius[k] / z[k])))
                    _, mixed_area = per_side(rec, s, "zarea_K", 1)
                    # Undefined before the wind has opened a cone at this height.
                    thickness.append(mixed_area[k] / (2 * np.pi * radius[k]) * 1e3 if radius[k] > 0.2 else np.nan)
                marker = "o" if height == 1.0 else "s"
                axes[0, 1].plot(t, angle, color=c, label=f"{label} z = {height:g}{note}", **line(ls, marker))
                if height == 1.0:
                    axes[1, 1].plot(t, thickness, color=c, label=label + note, **line(ls))
            for h, ls in ((h1, "-"), (int(np.argmin(np.abs(HEIGHTS_KPC - 2))), "--")):
                t, v = _series(rec, "mdot_out_K", lambda a, h=h: (a[h, 0] + a[h, 1]) / max(a[h].sum(), 1e-30))
                marker = "o" if ls == "-" else "s"
                axes[0, 2].plot(t, v, color=c, label=f"{label} z = {HEIGHTS_KPC[h]:g}{note}", **line(ls, marker))
            t, v = _series(rec, "mass_halo_K", lambda a: a[1])
            axes[1, 0].plot(t, v / 1e8, color=c, label=label + note, **line("-"))
            window = [s for s in steps if 30 <= rec[s]["time_myr"] <= 45]
            if window:
                z = rec[window[0]]["z_kpc"]
                profile = np.mean([per_side(rec, s, "zmass_K", 1)[1] for s in window], axis=0)
                dz = z[1] - z[0]
                axes[1, 2].plot(z[z > 0], profile / dz / 1e6, color=c, label=window_label(label, window))
        axes[0, 0].axhline(np.sqrt(BOX_SIZE_KPC[0] * BOX_SIZE_KPC[1] / np.pi), color="0.5", ls=":", lw=0.8)
        axes[0, 0].set(xlabel="z [kpc]", ylabel=r"$R_\mathrm{cone} = \sqrt{A(v_\mathrm{out} > 600\,\mathrm{km/s})/\pi}$ [kpc]",
                       title=prefix + "free-wind cone radius")
        axes[0, 1].set(xlabel="t [Myr]", ylabel="half-opening angle [deg]",
                       title=prefix + "atan(R_cone / z) at z = 1 (solid), 2 kpc (dashed)")
        axes[0, 2].set(xlabel="t [Myr]", ylabel="fraction",
                       title=prefix + ("entrained+mixed share of the outflowing mass flux" if not prefix else
                                       "entrained+mixed share")
                       + ", z = 1 (solid), 2 kpc (dashed)")
        axes[1, 0].set(xlabel="t [Myr]", ylabel=r"[$10^8 M_\odot$]", title=prefix + "mixed gas (5.5 < log K < 6.8) in |z| > 0.5 kpc")
        axes[1, 1].set(xlabel="t [Myr]", ylabel="[pc]", title=prefix + "radial width of mixed gas at z = 1 kpc: A_mixed / (2 pi R_cone)")
        axes[1, 2].set(xlabel="z [kpc]", ylabel=r"dM/dz [$10^6 M_\odot$/kpc]", title=prefix + "mixed gas against height, 30-45 Myr")
        for ax in axes.flat:
            ax.grid(alpha=0.3)
            ax.legend(fontsize=7)

    if merged:
        fig, axes = plt.subplots(4, 3, figsize=(20, 20))
        for row in (2, 3):
            for col in range(3):
                axes[row, col].sharex(axes[row - 2, col])
                axes[row, col].sharey(axes[row - 2, col])
        morphology(axes[:2], [label for label, _ in runs if label in data], f"{FD_NAME}: ")
        morphology(axes[2:], [label for label, _ in fv_runs if label in data], f"{FV_NAME}: ")
    else:
        fig, axes = plt.subplots(2, 3, figsize=(20, 10))
        morphology(axes, list(data))
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{name_prefix}_convergence3d_morphology{suffix}.png"), dpi=130)

    # 6) Emission convergence from the cgols_emission.py caches.
    fig, axes = plt.subplots(1, 4, figsize=(24, 5 * tall))
    for label, tag in all_runs:
        path = os.path.join(SCRIPT_DIR, "data", "studies", f"emission{tag}.npz")
        if not os.path.exists(path):
            continue
        cache = np.load(path, allow_pickle=True)
        t = cache["per_snapshot__time_myr"]
        for ax, key in zip(axes[:3], ("L_xray_cgols_xz", "L_xray_atomdb_xz", "L_halpha_xz")):
            draw(ax, t, cache[f"per_snapshot__{key}"], label, series=False, method="semilogy")
        i = int(np.argmin(np.abs(t - 60)))
        z = cache["per_snapshot__profile_z_kpc"][i]
        profile = 0.5 * (cache["per_snapshot__profile_xray_cgols_xz_north"][i] + cache["per_snapshot__profile_xray_cgols_xz_south"][i])
        draw(axes[3], z, profile, label, series=False, method="semilogy", legend_label=f"{label} ({t[i]:.0f} Myr)")
    for ax, title in zip(axes, ("L_X1 (CGOLS Eq. 17) [erg/s]", "L_X2 (AtomDB 0.3-2 keV) [erg/s]", "L_Halpha [erg/s]",
                                "S_X1(|z|) at 60 Myr, N/S mean [erg/s/cm^2/arcmin^2]")):
        ax.set_title(title)
        ax.set_xlabel("t [Myr]" if "S_X" not in title else "|z| [kpc]")
        ax.grid(alpha=0.3)
        if not merged:
            ax.legend(fontsize=8)
    if merged:
        sparse_backup = dict(sparse)
        sparse.clear()  # emission comes from every frame
        legend(axes[0], loc="lower right")
        sparse.update(sparse_backup)
    add_diffs(fig)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, f"{name_prefix}_convergence_emission{suffix}.png"), dpi=130)

    # Tables: window means by entropy bin, then by temperature phase.
    for window in ((15, 30), (30, 45), (45, 75)):
        print(f"\n{window[0]}-{window[1]} Myr  outflowing Mdot [Msun/yr] entrained/mixed/wind/halo at 1 kpc | 5 kpc ; "
              "Edot(1|5) [1e42]")
        for label, rec in data.items():
            steps = [s for s in sorted(rec) if window[0] <= rec[s]["time_myr"] <= window[1]]
            if not steps:
                continue
            mo = np.mean([rec[s]["mdot_out_K"] for s in steps], axis=0)
            ed = np.mean([rec[s]["edot_net_K"] for s in steps], axis=0)
            print(
                f"  {label:7s} " + " ".join(f"{v:6.2f}" for v in mo[h1]) + " | " + " ".join(f"{v:6.2f}" for v in mo[h5])
                + f" ; {ed[h1].sum() / 1e42:5.2f} {ed[h5].sum() / 1e42:5.2f}  ({len(steps)} snaps)"
            )

    # Table: window means at 1/5 kpc.
    for window in ((15, 30), (30, 45), (45, 75)):
        print(f"\n{window[0]}-{window[1]} Myr  outflowing Mdot [Msun/yr] cold/warm/hot at 1 kpc | 5 kpc ; Edot(5) [1e42]")
        for label, rec in data.items():
            steps = [s for s in sorted(rec) if window[0] <= rec[s]["time_myr"] <= window[1]]
            if not steps:
                continue
            mo = np.mean([rec[s]["mdot_out"] for s in steps], axis=0)
            ed = np.mean([rec[s]["edot_net"] for s in steps], axis=0)
            print(
                f"  {label:7s} {mo[h1, 0]:6.2f} {mo[h1, 1]:6.2f} {mo[h1, 2]:6.2f} | "
                f"{mo[h5, 0]:6.2f} {mo[h5, 1]:6.2f} {mo[h5, 2]:6.2f} ; {ed[h5].sum() / 1e42:5.2f}  ({len(steps)} snaps)"
            )
    print(f"wrote {name_prefix}_convergence3d_{{fluxes,fluxes_T,profiles,phases_axis,morphology}}{suffix}.png, "
          f"{name_prefix}_convergence_{{rim,emission}}{suffix}.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--tag")
    parser.add_argument("--checkpoint-dir")
    parser.add_argument("--steps", default="all", help="'all', 'a-b', 'a-b/k' or a comma list")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--parts", type=int, default=1, help="split every checkpoint into this many tile groups")
    parser.add_argument("--plot", nargs="*", help="LABEL=TAG[:FRAMES_DIR] pairs of cached runs to compare")
    parser.add_argument("--suffix", default="", help="figure-name suffix, e.g. _fv (default: the FD A-series names)")
    parser.add_argument("--cmap", default="Blues", help="colormap of the resolution ladder")
    parser.add_argument("--cmap-start", type=float, default=0.35,
                        help="colormap value of the first run (0.5667 keeps the 128-1024 colours for a 256-1024 ladder)")
    parser.add_argument("--fv", nargs="*", help="merged FD+FV figures: FV LABEL=TAG[:FRAMES_DIR] runs, paired with --plot by position")
    parser.add_argument("--colors", help="comma list of matplotlib colours, one per --plot run (overrides --cmap)")
    parser.add_argument("--diff", action="store_true", help="merged figures: FV - FD panel under every line panel")
    parser.add_argument("--cross", nargs="*", help="extra FD_LABEL:FV_LABEL pairs for the difference panels")
    parser.add_argument("--prefix", default="a_series", help="figure-name prefix, e.g. c_series for the model-C ladder")
    args = parser.parse_args()
    if args.plot:
        split = lambda specs: [tuple(spec.split("=", 1)) for spec in specs or ()]
        plot(split(args.plot), args.suffix or ("_fdfv" if args.fv else ""), args.cmap, split(args.fv), args.cmap_start,
             args.prefix, args.colors.split(",") if args.colors else None, args.diff,
             [tuple(pair.split(":")) for pair in args.cross or []])
    else:
        run(args.tag, args.checkpoint_dir, args.steps, args.workers, args.parts)


if __name__ == "__main__":
    main()
