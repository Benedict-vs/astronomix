"""Model-B wind by phase from the Orbax checkpoints, tile by tile (any resolution, incl. 2048).

Same measurement as diagnostics/b1024_wind/b_wind.py (B256/B512/B1024 caches):
outflow through |z| = 2 and 5 kpc split by physical KI02 temperature (cold
< 3e4 K, warm < 5e5 K, hot), mass above |z| > 1 kpc by phase, the outflowing
mass flux below 1e3 ... 3e4 K and the coldest outflowing cell. b_wind.py read
whole fields (3 x 64 GiB per checkpoint at 2048); this version reads one
(x, y) chunk column at a time (all variables, all z; the Orbax chunks are such
columns), so memory is ~2 chunks per worker. Every quantity is a sum over
cells (the coldest cell a minimum), so tiles and parts add up exactly.

Checkpoints may be spread over several roots (B2048: steps 1-4 in
cgols_checkpoints_B2048e, 5-38 in _archive, 35-60 in the run dir); the first
root that has a step wins.

Usage (CPU only, pure numpy + tensorstore):
  python cgols_b_wind.py --tag B2048 --roots <dir1> <dir2> ... --out <dir> --workers 32 --parts 8
"""
import argparse
import glob
import os
import time
import multiprocessing

import numpy as np
import tensorstore

from astronomix._modules._cooling._cooling_tables import _KI02GF12Model

CODE_TIME_MYR, MDOT = 9.7779, 1e6 / 9.7779e6
T_FACTOR = 0.6 * 1.67262e-24 / 1.380649e-16 * 1e14
EDGES, HEIGHTS = (3e4, 5e5), (2.0, 5.0)
T_CUTS = (1e3, 5e3, 1e4, 2e4, 3e4)
RHO, VZ, P = 0, 3, 4
KI = _KI02GF12Model(zprime=1.0)
_LT1 = np.linspace(0.0, 11.0, 20001)
_LT = np.log10(KI.temperature_from_T1(10**_LT1))


# Phase edges as P / rho thresholds (T(T1) is monotonic), so the 3D mass sum
# needs no per-cell temperature: T >= edge  <=>  P / rho >= RATIO_EDGE.
RATIO_EDGES = tuple(0.6 * 10 ** float(np.interp(np.log10(e), _LT, _LT1)) / T_FACTOR for e in EDGES)
assert np.all(np.diff(_LT) > 0), "T(T1) not monotonic"


def phys_T(p_over_rho):
    t1 = np.asarray(p_over_rho * T_FACTOR, np.float64) / 0.6
    return 10 ** np.interp(np.log10(np.maximum(t1, 1.0)), _LT1, _LT)


def _open(step, name, threads=2):
    ctx = tensorstore.Context({"cache_pool": {"total_bytes_limit": 0},
                               "data_copy_concurrency": {"limit": threads},
                               "file_io_concurrency": {"limit": threads}})
    spec = {"driver": "zarr", "kvstore": {"driver": "ocdbt", "base": "file://" + step + "/", "path": name}}
    return tensorstore.open(spec, context=ctx, read=True).result()


def measure(args):
    """Sums over the tiles tiles[part::parts] of one checkpoint."""
    step, part, parts = args
    a = _open(step, "primitive_state")
    nv, nx, ny, nz = a.shape
    if nv not in (5, 6):
        raise ValueError(f"{step}: {nv} variables")
    dx = 10.0 / nx
    z = (np.arange(nz) + 0.5) * dx - 10.0
    planes = [(i, sign, int(np.argmin(np.abs(z - sign * h)))) for i, h in enumerate(HEIGHTS) for sign in (1, -1)]
    hi = np.abs(z) > 1.0
    cx, cy = a.chunk_layout.read_chunk.shape[1:3]
    tiles = [(slice(i, min(i + cx, nx)), slice(j, min(j + cy, ny)))
             for i in range(0, nx, cx) for j in range(0, ny, cy)][part::parts]
    mdot = np.zeros((2, 3))
    below = np.zeros((2, len(T_CUTS)))
    total = np.zeros(2)
    coldest = np.full(2, np.inf)
    m_hi = np.zeros(3)
    if not tiles:
        return mdot, m_hi, below, total, coldest
    pending = a[:, tiles[0][0], tiles[0][1], :].read()
    for n, _ in enumerate(tiles):
        block = pending.result()
        if n + 1 < len(tiles):
            pending = a[:, tiles[n + 1][0], tiles[n + 1][1], :].read()
        for i, sign, k in planes:
            rho = np.asarray(block[RHO, :, :, k], np.float64)
            vz = np.asarray(block[VZ, :, :, k], np.float64) * sign
            T = phys_T(np.asarray(block[P, :, :, k], np.float64) / rho)
            ph = np.digitize(T, EDGES)
            flux = np.where(vz > 0, rho * vz, 0.0) * dx**2 * MDOT
            for p in range(3):
                mdot[i, p] += flux[ph == p].sum()
            total[i] += flux.sum()
            for c, cut in enumerate(T_CUTS):
                below[i, c] += flux[T < cut].sum()
            out = flux > 0
            if out.any():
                coldest[i] = min(coldest[i], T[out].min())
        rho = block[RHO][:, :, hi]
        ratio = block[P][:, :, hi] / rho
        warm_up, hot = ratio >= RATIO_EDGES[0], ratio >= RATIO_EDGES[1]
        total_m = rho.sum(dtype=np.float64)
        m_warm_up = rho.sum(where=warm_up, dtype=np.float64)
        m_hot = rho.sum(where=hot, dtype=np.float64)
        m_hi += np.array([total_m - m_warm_up, m_warm_up - m_hot, m_hot]) * dx**3
        del block, rho, ratio, warm_up, hot
    return mdot, m_hi, below, total, coldest


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True, help="e.g. B2048 (names wind_measure_<tag>.npz)")
    ap.add_argument("--roots", nargs="+", required=True, help="checkpoint roots, first match per step wins")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--parts", type=int, default=1, help="tasks per checkpoint (tile groups)")
    ap.add_argument("--steps", default=None, help="'a-b' subset (default all)")
    a = ap.parse_args()

    steps = {}
    for root in a.roots:
        for p in glob.glob(os.path.join(root, "[0-9]*")):
            p, s = os.path.abspath(p), os.path.basename(p)
            if s.isdigit() and os.path.exists(os.path.join(p, "_CHECKPOINT_METADATA")) and int(s) not in steps:
                steps[int(s)] = p
    if a.steps:
        lo, hi_ = (int(v) for v in a.steps.split("-"))
        steps = {s: p for s, p in steps.items() if lo <= s <= hi_}
    order = sorted(steps)
    print(f"{a.tag}: {len(order)} checkpoints {order[0]}..{order[-1]}, {a.workers} workers, {a.parts} parts",
          flush=True)
    for s in order:
        print(f"  step {s}: {steps[s]}", flush=True)
    jobs = [(steps[s], p, a.parts) for s in order for p in range(a.parts)]
    t0 = time.time()
    acc = {s: [] for s in order}
    # spawn, not fork: the astronomix import starts JAX threads
    with multiprocessing.get_context("spawn").Pool(a.workers) as pool:
        for (path, part, _), r in zip(jobs, pool.imap(measure, jobs)):
            s = int(os.path.basename(path))
            acc[s].append(r)
            if len(acc[s]) == a.parts:
                print(f"  step {s} done after {time.time() - t0:.0f} s", flush=True)
    rows = []
    for s in order:
        rs = acc[s]
        t = float(_open(steps[s], "time").read().result()) * CODE_TIME_MYR
        rows.append((t, sum(r[0] for r in rs), sum(r[1] for r in rs), sum(r[2] for r in rs),
                     sum(r[3] for r in rs), np.min([r[4] for r in rs], axis=0)))
    keys = ("t", "mdot", "m_hi", "below", "total", "coldest")
    new = {k: np.array([r[j] for r in rows]) for j, k in enumerate(keys)}
    new["step"] = np.array(order)
    out = os.path.join(a.out, f"wind_measure_{a.tag}.npz")
    np.savez(out, **new)
    print("wrote", out, f"after {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
