"""Wind measurement of a CGOLS chemistry run from its checkpoints: the model-B measurement (b_wind.py) with the
temperature of the network.

Same quantities and phase cuts as ~/asgard_work/b1024_wind/b_wind.py, so the output npz compares directly with
wind_measure_B256/B512/B1024.npz: outflow through |z| = 2, 5 kpc split by temperature (cold < 3e4 K,
warm < 5e5 K, hot), mass above |z| > 1 kpc by phase, the outflowing mass flux below 1e3 ... 3e4 K and the
coldest outflowing cell. Model B's temperature comes from P / rho through the KI02 mu(T); here it is the gas
temperature of the network,

    T = (P / rho) (m_p / k) mu,      mu = rho / (m_p n_tot) = M_H n_H / n_tot,

with n_H and n_tot (all species, electrons included) from the species of the state and M_H the mass per hydrogen
nucleus of the run's one composition (the species units cancel). State of the FD chemistry run: rho, v_x, v_y,
v_z, P, the dual-energy variable, then the 16 species in the order of the network.

Usage: python chem_wind.py <ckpt_dir> <out_npz> <workers> [frames_dir]
With frames_dir the temperature of the slice y = 0 at the last checkpoint is checked against the run's own
frame (T_xz), which the run wrote with the network's temperature.
"""
import glob
import os
import sys
from multiprocessing import Pool

import numpy as np
import tensorstore

CODE_TIME_MYR, MDOT = 9.7779, 1e6 / 9.7779e6
T_OVER_MU = 1.67262e-24 / 1.380649e-16 * 1e14          # P / rho [code] -> T / mu [K]
SPECIES = ("H", "E", "H+", "He", "He+", "He++", "H-", "H2", "H2+", "O+", "O", "Si+", "Si", "C+", "C", "Si++")
FIRST_SPECIES = 6
HYDROGEN = {"H": 1, "H+": 1, "H-": 1, "H2": 2, "H2+": 2}
MASS_PER_HYDROGEN = 1.0 + 4 * 0.085 + 16 * 3.2e-4 + 12 * 1.4e-4 + 28 * 1.8e-6
EDGES, HEIGHTS = (3e4, 5e5), (2.0, 5.0)
T_CUTS = (1e3, 5e3, 1e4, 2e4, 3e4)


def _open(step, name):
    ctx = tensorstore.Context({"cache_pool": {"total_bytes_limit": 0},
                               "data_copy_concurrency": {"limit": 2},
                               "file_io_concurrency": {"limit": 4}})
    spec = {"driver": "zarr", "kvstore": {"driver": "ocdbt", "base": "file://" + step + "/", "path": name}}
    return tensorstore.open(spec, context=ctx, read=True).result()


def temperature(a, rho, P):
    """The network's temperature [K], reading the species one at a time (low memory)."""
    n_h = np.zeros(rho.shape)
    n_tot = np.zeros(rho.shape)
    for i, name in enumerate(SPECIES):
        n = np.asarray(a[FIRST_SPECIES + i].read().result(), np.float64)
        n_tot += n
        if name in HYDROGEN:
            n_h += HYDROGEN[name] * n
        del n
    return P / rho * T_OVER_MU * MASS_PER_HYDROGEN * n_h / n_tot


def measure(step):
    a = _open(step, "primitive_state")
    rho = np.asarray(a[0].read().result(), np.float64)
    P = np.asarray(a[4].read().result(), np.float64)
    T = temperature(a, rho, P)
    del P
    vz_all = np.asarray(a[3].read().result(), np.float64)
    t = float(_open(step, "time").read().result()) * CODE_TIME_MYR
    nx, nz = rho.shape[0], rho.shape[2]
    dx = 10.0 / nx
    z = (np.arange(nz) + 0.5) * dx - 10.0
    mdot = np.zeros((2, 3))
    below = np.zeros((2, len(T_CUTS)))
    total = np.zeros(2)
    coldest = np.full(2, np.inf)
    for i, h in enumerate(HEIGHTS):
        for sign in (1, -1):
            k = int(np.argmin(np.abs(z - sign * h)))
            vz = vz_all[:, :, k] * sign
            flux = np.where(vz > 0, rho[:, :, k] * vz, 0.0) * dx**2 * MDOT
            ph = np.digitize(T[:, :, k], EDGES)
            for p in range(3):
                mdot[i, p] += flux[ph == p].sum()
            total[i] += flux.sum()
            for c, cut in enumerate(T_CUTS):
                below[i, c] += flux[T[:, :, k] < cut].sum()
            out = flux > 0
            if out.any():
                coldest[i] = min(coldest[i], T[:, :, k][out].min())
    hi = np.abs(z) > 1.0
    ph = np.digitize(T[:, :, hi], EDGES)
    m_hi = np.array([rho[:, :, hi][ph == p].sum() * dx**3 for p in range(3)])
    slice_T = T[:, nx // 2, :].copy()
    return t, mdot, m_hi, below, total, coldest, slice_T


if __name__ == "__main__":
    CKPT, OUT, WORKERS = sys.argv[1], sys.argv[2], int(sys.argv[3])
    FRAMES = sys.argv[4] if len(sys.argv) > 4 else None
    steps = sorted((os.path.realpath(p) for p in glob.glob(CKPT + "/[0-9]*") if os.path.basename(p).isdigit()),
                   key=lambda p: int(os.path.basename(p)))
    print(f"{len(steps)} checkpoints, {WORKERS} workers", flush=True)
    with Pool(WORKERS) as pool:
        rows = []
        for i, r in enumerate(pool.imap(measure, steps)):
            rows.append(r)
            print(f"  {i + 1}/{len(steps)} t = {r[0]:.2f} Myr  5 kpc [cold warm hot] {np.round(r[1][1], 3)}", flush=True)
    keys = ("t", "mdot", "m_hi", "below", "total", "coldest")
    out = {k: np.array([r[j] for r in rows]) for j, k in enumerate(keys)}
    out["checkpoint"] = np.array([int(os.path.basename(p)) for p in steps])
    np.savez(OUT, **out)
    print("wrote", OUT)
    if FRAMES:
        k = out["checkpoint"][-1]
        frame = np.load(os.path.join(FRAMES, f"frame_{k:04d}.npz"))
        mine, theirs = rows[-1][6], np.asarray(frame["T_xz"], np.float64)
        rel = np.abs(mine - theirs) / theirs
        print(f"check at checkpoint {k} (t = {float(frame['time_myr']):.2f} Myr) against the frame's T_xz: "
              f"median rel. difference {np.median(rel):.1e}, 99 % {np.quantile(rel, 0.99):.1e}, max {rel.max():.1e}")
