"""Sensitivity maps of model A from the time-averaged runs: FV tangent check and WENO-Z maps (asgard-papers #16).

Reads the time-averaged maps of cgols_sensitivity_avg.py (1 Myr window before 30 Myr, float64) and computes, for
the edge-on column density Sigma and the AtomDB 0.3-1.0 keV absorbed photon map S_X, in both directions
(d/dln Mdot = "M", d/dln Edot = "E"):

* the forward-mode FV (VL2 + PLM + HLLC) tangent against the FV central differences [S(1 + eps) - S(1 - eps)] / 2 eps
  at every eps: relative L2 ||t - fd|| / ||fd|| over all plotted halo pixels, and the median of
  |t - fd| / max(|t|, |fd|) over the 300 halo pixels with the largest |t|;
* the linearity of the finite differences alone: the same relative L2 of the secant at eps against the one at the
  smallest eps;
* the ring share after the average: share of the radial power at 5-10 cells (cgols_sensitivity_rings.py) in the
  log-derivative maps of the FV tangent, the FV and the FD (WENO-Z) central differences;
* the halo statistics: fraction of halo pixels with dln S/dln p > 0 and the median dln S/dln p, for the whole halo
  and in the |z| bands 1-2, 2-4 and 4-10 kpc (BANDS_KPC);
* the box response d ln L_X / d ln p = sum(dS_X) / sum(S_X);
* the relative L2 difference of the FV and FD (WENO-Z) maps over the FV halo pixels;
* where the tangent fails: the same L2 inside the wind cone and outside it, the norm ratio ||t|| / ||fd||, and the
  mid-plane density log-derivative at points in the smooth wind (CC85: +1.5 and -0.5) and at the cavity walls;
* the tangent growth logs (max and rms |d ln rho / d ln Edot| of the 3D state per 1 Myr segment, growth()).

"Plotted halo pixels" are the definition of the 128^3 table of the 25 Nov comment, reproduced here to rounding:
pixels brighter than the median of the emitting pixels of the unperturbed time-averaged map (the blanking of the
maps), at |z| > 1 kpc. Errors use the absolute maps (dS), statistics the log-derivative dS / S.

Variants of the FV runs (VARIANTS): "" = production FV (astronomix 44cc4f3), "nofofc" = the same without the
first-order flux correction (branch sens-nofofc, 2c6a5589). The FD (WENO-Z) runs are the same for both.

The stripes at |z| ~ 7-9 kpc of the WENO-JS tangent (sensitivity_A256) are not in the FV tangent, the FV central
differences or the WENO-Z central differences, so nothing is blanked in z (Z_MAX_KPC = None); the plotted region
ends at |z| ~ 6-6.5 kpc anyway through the median blanking.

Paper I uses plan (a) of #16 (21 Dec): the WENO-Z central-difference maps at 256^3 (draw_fd_maps) and the FV
tangent against its central differences at 128^3 (draw_check), where it passes; at 256^3 the FV tangent fails.

CPU only, a few seconds; the paper figures are drawn by paper_exports/paper1_numbers.py through draw_fd_maps and
draw_check:

    python cgols_sensitivity_fv.py   # prints the tables for 128^3 and 256^3 (with and without the correction)
"""

# ruff: noqa: C408 (keyword dicts for plot styles)

# general
import os

# plotting
import matplotlib

# numerics
import numpy as np
from cgols_sensitivity_rings import band_share, radial_spectrum

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
STUDIES = os.path.join(SCRIPT_DIR, "data", "studies")

#: The runs (cgols_sensitivity_avg.py): FV jvp, FV central differences, FD (WENO-Z) central differences.
RUNS = {
    256: dict(tag="_d256_t30myr_w1n16", fv_eps=(0.01, 0.002, 0.001), fd_eps=(0.01, 0.002)),
    128: dict(tag="_d128_t30myr_w1n8", fv_eps=(0.01, 0.002, 0.001), fd_eps=(0.01, 0.002, 0.001)),
}
MAPS = ("sigma", "sx_atomdb")
DIRECTIONS = ("M", "E")
HALO_Z_KPC = 1.0
Z_MAX_KPC = None  # no blanking in z: the |z| ~ 7-9 kpc stripes of the WENO-JS tangent are absent (module docstring)
TOP_K = 300
FD_MAP_EPS = 0.002  # step of the FD (WENO-Z) maps and of the FV-FD comparison (0.01 is the linearity check)
#: Wind cone for the localisation check: |x| < 1 + 0.58 |z| kpc (the cavity walls of the time-averaged maps),
#: less a 0.3 kpc margin; "outside" is the walls and the disc gas beyond them.
CONE = (1.0, 0.58, 0.3)
#: Mid-plane points (x, z) [kpc] in the smooth wind for the CC85 check, and two at the cavity walls.
WIND_POINTS = ((0.0, 3.0), (0.0, 6.0), (0.5, 8.0))
WALL_POINTS = ((2.5, 2.5), (3.0, 1.5))
#: Box of the |z| ~ 7-9 kpc stripes of the WENO-JS tangent (|x| from, to, |z| from, to) [kpc] (#16, 21 Nov).
STRIPE_BOX = (0.2, 1.0, 6.5, 9.0)
DENSITY_FLOOR_CODE = 1e-4  # cgols.build_simulation_params minimum_density (code units, 1e6 Msun / kpc^3)
CODE_DENSITY_TO_N = 6.77e-26 / (0.6 * 1.6726e-24)  # 1e6 Msun kpc^-3 in g cm^-3 over mu m_p (cgols N_FACTOR)

LABEL = {"sigma": r"\Sigma", "sx_atomdb": "S_X", "M": r"\dot M", "E": r"\dot E"}


#: FV run variants: suffix of the npz files; "nofofc" (no first-order flux correction) exists at 256^3 only.
VARIANTS = {"": "_fv", "nofofc": "_fv_nofofc"}
#: |z| bands [kpc] of the halo statistics (lower edge exclusive, upper inclusive), on top of the halo mask.
BANDS_KPC = ((1.0, 2.0), (2.0, 4.0), (4.0, 10.0))


def paths(res, variant=""):
    """FV jvp, FV central-difference and FD (WENO-Z) central-difference npz of a resolution (and FV variant)."""
    tag, fv = RUNS[res]["tag"], VARIANTS[variant]
    return [os.path.join(STUDIES, f"cgols_sensitivity_avg{tag}{s}.npz") for s in (f"{fv}_x64", f"{fv}_x64_fd", "_wenoz_x64_fd")]


def load(res, variant=""):
    """(FV jvp, FV central differences, FD WENO-Z central differences) of a resolution (and FV variant)."""
    return tuple(np.load(path) for path in paths(res, variant))


#: Tangent growth logs (cgols_sensitivity_avg.py, CGOLS_SENS_MODE=growth, direction Edot).
GROWTH = {
    "fv256": "cgols_sensitivity_growth_d256_t30myr_w1n16_fv_x64_dE.npz",
    "fv256_nofofc": "cgols_sensitivity_growth_d256_t30myr_w1n16_fv_nofofc_x64_dE.npz",
    "fv128": "cgols_sensitivity_growth_d128_t30myr_w1n8_fv_x64_dE.npz",
    "wenoz128": "cgols_sensitivity_growth_d128_t30myr_w1n8_wenoz_x64_dE.npz",
}


def growth_path(name):
    return os.path.join(STUDIES, GROWTH[name])


def growth(name):
    """{t [Myr]: (max, rms) of |d ln rho / d ln Edot|} of a growth log; non-finite segments are NaN."""
    g = np.load(growth_path(name))
    return {round(float(t), 3): (float(mx), float(rms)) for t, mx, rms in zip(g["t_myr"], g["max_dlnrho"], g["rms_dlnrho"], strict=True)}


def central(fd, name, k, eps, kind="avg"):
    """Central difference [S(1 + eps) - S(1 - eps)] / 2 eps of map ``name`` in direction ``k``."""
    return (fd[f"fd__{name}_{kind}__{k}__plus_{eps:g}"] - fd[f"fd__{name}_{kind}__{k}__minus_{eps:g}"]) / (2 * eps)


def plotted(s0):
    """Pixels brighter than the median emitting pixel (the blanking of the maps)."""
    return s0 > np.nanpercentile(s0[s0 > 0], 50)


def halo(s0, z):
    """Plotted halo pixels: plotted and |z| > HALO_Z_KPC (and |z| < Z_MAX_KPC if set)."""
    zz = np.broadcast_to(np.abs(z)[None, :], s0.shape)
    mask = plotted(s0) & (zz > HALO_Z_KPC)
    return mask & (zz < Z_MAX_KPC) if Z_MAX_KPC else mask


def rel_l2(a, b, mask):
    """||a - b|| / ||b|| over the mask."""
    return float(np.linalg.norm(a[mask] - b[mask]) / np.linalg.norm(b[mask]))


def top_median(tangent, fd, mask, k=TOP_K):
    """Median of |t - fd| / max(|t|, |fd|) over the k mask pixels with the largest |t|."""
    t, d = tangent[mask], fd[mask]
    idx = np.argsort(np.abs(t))[-k:]
    return float(np.median(np.abs(t[idx] - d[idx]) / np.maximum(np.abs(t[idx]), np.abs(d[idx]))))


def stripe_roughness(field, in_box):
    """rms of the second difference along x over the rms of the field, in the box (grid-scale x texture)."""
    d2 = field[2:, :] - 2 * field[1:-1, :] + field[:-2, :]
    sel = in_box[1:-1, :]
    return float(np.sqrt(np.mean(d2[sel] ** 2)) / np.sqrt(np.mean(field[1:-1, :][sel] ** 2)))


def log_derivative(tangent, s0, mask):
    with np.errstate(all="ignore"):
        return np.where(mask, tangent / s0, 0.0)


def ring_share(tangent, s0, x, z):
    """Share of the radial power at 5-10 cells of the log-derivative map (cgols_sensitivity_rings.py)."""
    mask = plotted(s0)
    lam, power, _ = radial_spectrum(log_derivative(tangent, s0, mask), x, z, mask)
    return band_share(lam, power, x[1] - x[0])


def metrics(res, variant=""):
    """Flat dict of every number of the module docstring for one resolution (and FV variant)."""
    jv, fv, fd = load(res, variant)
    x, z = jv["x"], jv["z"]
    eps_fv, eps_fd = RUNS[res]["fv_eps"], RUNS[res]["fd_eps"]
    X, Z = np.meshgrid(x, z, indexing="ij")
    wall = CONE[0] + CONE[1] * np.abs(Z)
    regions = {"cone": np.abs(X) < wall - CONE[2], "outside": np.abs(X) >= wall - CONE[2]}
    out = {}
    for name in MAPS:
        s0, s0_fd = jv[f"{name}_avg0"], fd[f"{name}_avg0"]
        m, m_fd = halo(s0, z), halo(s0_fd, z)
        for k in DIRECTIONS:
            key = f"{name}__{k}"
            t = jv[f"d{name}_avg_d{k}"]
            t_inst, s0_inst = jv[f"d{name}_inst_d{k}"], jv[f"{name}_inst0"]
            m_inst = halo(s0_inst, z)
            small = central(fv, name, k, eps_fv[-1])
            for eps in eps_fv:
                c = central(fv, name, k, eps)
                out[f"l2__{key}__{eps:g}"] = rel_l2(t, c, m)
                out[f"top__{key}__{eps:g}"] = top_median(t, c, m)
                out[f"l2_inst__{key}__{eps:g}"] = rel_l2(t_inst, central(fv, name, k, eps, "inst"), m_inst)
                out[f"fvlin__{key}__{eps:g}"] = rel_l2(c, small, m)
                for region, sel in regions.items():
                    out[f"l2_{region}__{key}__{eps:g}"] = rel_l2(t, c, m & sel)
            out[f"norm_ratio__{key}"] = float(np.linalg.norm(t[m]) / np.linalg.norm(small[m]))
            for region, sel in regions.items():
                out[f"norm_ratio_{region}__{key}"] = float(np.linalg.norm(t[m & sel]) / np.linalg.norm(small[m & sel]))
            for eps in eps_fd:
                out[f"fdlin__{key}__{eps:g}"] = rel_l2(central(fd, name, k, eps), central(fd, name, k, eps_fd[-1]), m_fd)
            # ring share, halo statistics, box response: FV tangent, FV and FD central differences
            sources = {"tangent": (t, s0, m), "fv": (central(fv, name, k, FD_MAP_EPS), s0, m),
                       "fd": (central(fd, name, k, FD_MAP_EPS), s0_fd, m_fd)}  # fmt: skip
            sources.update({f"fv{eps:g}": (central(fv, name, k, eps), s0, m) for eps in eps_fv})
            sources.update({f"fd{eps:g}": (central(fd, name, k, eps), s0_fd, m_fd) for eps in eps_fd})
            zabs = np.broadcast_to(np.abs(z)[None, :], m.shape)
            for src, (d, base, sel) in sources.items():
                rel = d[sel] / base[sel]
                out[f"pos__{src}__{key}"] = float((rel > 0).mean())
                out[f"median__{src}__{key}"] = float(np.median(rel))
                for lo, hi in BANDS_KPC:
                    band = sel & (zabs > lo) & (zabs <= hi)
                    rel = d[band] / base[band]
                    out[f"pos_band{lo:g}-{hi:g}__{src}__{key}"] = float((rel > 0).mean())
                    out[f"median_band{lo:g}-{hi:g}__{src}__{key}"] = float(np.median(rel))
                    out[f"npix_band{lo:g}-{hi:g}__{src}__{key}"] = int(band.sum())
                out[f"box__{src}__{key}"] = float(d.sum() / base.sum())
                if src in ("tangent", "fv", "fd"):
                    out[f"ring__{src}__{key}"] = ring_share(d, base, x, z)
            out[f"ring_inst__tangent__{key}"] = ring_share(t_inst, s0_inst, x, z)
            out[f"ring_inst__fv__{key}"] = ring_share(central(fv, name, k, FD_MAP_EPS, "inst"), s0_inst, x, z)
            out[f"ring_inst__fd__{key}"] = ring_share(central(fd, name, k, FD_MAP_EPS, "inst"), fd[f"{name}_inst0"], x, z)
            # FV against FD (WENO-Z) over the FV halo pixels: like for like (both central differences at
            # FD_MAP_EPS), and the FV tangent against the FD map
            fd_map = central(fd, name, k, FD_MAP_EPS)
            out[f"diff_fdfd__{key}"] = rel_l2(central(fv, name, k, FD_MAP_EPS), fd_map, m)
            out[f"diff_tangent__{key}"] = rel_l2(t, fd_map, m)
    # pointwise: mid-plane density log-derivative in the wind and at the walls, and the density floor
    n0 = jv["n_mid_avg0"]
    for label, points in (("wind", WIND_POINTS), ("wall", WALL_POINTS)):
        for xp, zp in points:
            i, j = int(np.argmin(np.abs(x - xp))), int(np.argmin(np.abs(z - zp)))
            box = (slice(i - 2, i + 3), slice(j - 2, j + 3))
            for k in DIRECTIONS:
                key = f"point_{label}__{xp:g}_{zp:g}__{k}"
                out[f"{key}__tangent"] = float(np.median(jv[f"dn_mid_avg_d{k}"][box] / n0[box]))
                for eps in eps_fv:
                    out[f"{key}__fv{eps:g}"] = float(np.median(central(fv, "n_mid", k, eps)[box] / n0[box]))
    # stripes of the WENO-JS tangent: grid-scale roughness of dln Sigma/dln p in the box where they were
    in_box = (np.abs(X) > STRIPE_BOX[0]) & (np.abs(X) < STRIPE_BOX[1]) & (np.abs(Z) > STRIPE_BOX[2]) & (np.abs(Z) < STRIPE_BOX[3])
    out["stripe_box_plotted"] = float(plotted(jv["sigma_avg0"])[in_box].mean())
    js = os.path.join(STUDIES, f"cgols_sensitivity_d{res}_t30myr_x64.npz")
    for k in DIRECTIONS:
        fields = {"tangent": jv[f"dsigma_avg_d{k}"] / jv["sigma_avg0"],
                  "fv": central(fv, "sigma", k, eps_fv[-1]) / jv["sigma_avg0"],
                  "fd": central(fd, "sigma", k, FD_MAP_EPS) / fd["sigma_avg0"],
                  "fd_inst": central(fd, "sigma", k, FD_MAP_EPS, "inst") / fd["sigma_inst0"]}  # fmt: skip
        if os.path.isfile(js):
            old = np.load(js)
            fields["wenojs_inst"] = old[f"dsig_d{k}"] / old["sigma0"]
        for src, field in fields.items():
            out[f"stripe__{src}__{k}"] = stripe_roughness(field, in_box)
    out["n_mid_min_avg"] = float(n0.min())
    out["n_mid_min_inst"] = float(jv["n_mid_inst0"].min())
    out["n_floor"] = DENSITY_FLOOR_CODE * CODE_DENSITY_TO_N
    out["halo_pixels"] = int(halo(jv["sx_atomdb_avg0"], z).sum())
    return out


def _panel(ax, image, extent, ylabel, xlabel, **kw):
    handle = ax.imshow(image.T, origin="lower", extent=extent, aspect="equal", interpolation="nearest", **kw)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.tick_params(direction="in", top=True, right=True)
    return handle


def _symmetric_limit(images, masks, percentile):
    """Percentile of |image| over the masked pixels of all images (one symmetric colour scale)."""
    return float(np.percentile(np.concatenate([np.abs(im[m]) for im, m in zip(images, masks, strict=True)]), percentile))


def draw_fd_maps(out_path, res=256, eps=FD_MAP_EPS, zlim=7.0, percentile=99.0, dpi=200):
    """FD (WENO-Z) central-difference log-derivative maps, 2 x 2; no titles.

    Rows dln Sigma and dln S_X, columns d/dln Mdot and d/dln Edot, from [S(1 + eps) - S(1 - eps)] / 2 eps over the
    unperturbed time-averaged map. Pixels fainter than the median emitting pixel of the unperturbed map are blanked
    (the pixels of the metrics); one symmetric colour scale per row (the percentile of |dln S/dln p| over both
    panels of the row); |z| < zlim shown (the blanking ends at |z| ~ 6-6.5 kpc).
    """
    _, _, fd = load(res)
    extent = tuple(fd["extent_xz"])
    fig, axes = plt.subplots(2, 2, figsize=(6.6, 11.0), constrained_layout=True, sharex=True, sharey=True)
    for row, name in enumerate(MAPS):
        s0 = fd[f"{name}_avg0"]
        mask = plotted(s0)
        images = [log_derivative(central(fd, name, k, eps), s0, mask) for k in DIRECTIONS]
        lim = _symmetric_limit(images, (mask, mask), percentile)
        for col, (k, image) in enumerate(zip(DIRECTIONS, images, strict=True)):
            handle = _panel(axes[row, col], np.where(mask, image, np.nan), extent, "z [kpc]" if col == 0 else None,
                            "x [kpc]" if row == 1 else None, cmap="RdBu_r", vmin=-lim, vmax=lim)  # fmt: skip
            axes[row, col].set_ylim(-zlim, zlim)
            fig.colorbar(handle, ax=axes[row, col], location="bottom", shrink=0.9,
                         label=rf"$\partial\ln {LABEL[name]}/\partial\ln {LABEL[k]}$")  # fmt: skip
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def draw_check(out_path, res=128, fv_eps=0.001, zlim=7.0, percentile=99.0, dpi=200):
    """FV forward-mode tangent (top) against the FV central difference at fv_eps (bottom); no titles.

    Columns dln Sigma/dln Mdot, dln Sigma/dln Edot, dln S_X/dln Mdot, dln S_X/dln Edot (log-derivatives over the
    unperturbed time-averaged map); one symmetric colour scale per column, set by the central difference. Pixels
    fainter than the median emitting pixel of the unperturbed map are blanked; |z| < zlim shown.
    """
    jv, fv, _ = load(res)
    extent = tuple(jv["extent_xz"])
    columns = [(name, k) for name in MAPS for k in DIRECTIONS]
    fig, axes = plt.subplots(2, 4, figsize=(11.5, 9.4), constrained_layout=True, sharex=True, sharey=True)
    rows = ("FV tangent", rf"FV central difference, $\epsilon$ = {fv_eps:g}")
    for col, (name, k) in enumerate(columns):
        s0 = jv[f"{name}_avg0"]
        m = plotted(s0)
        images = [log_derivative(jv[f"d{name}_avg_d{k}"], s0, m), log_derivative(central(fv, name, k, fv_eps), s0, m)]
        lim = _symmetric_limit(images[1:], (m,), percentile)
        for row, image in enumerate(images):
            handle = _panel(axes[row, col], np.where(m, image, np.nan), extent,
                            f"{rows[row]}\nz [kpc]" if col == 0 else None, "x [kpc]" if row == 1 else None,
                            cmap="RdBu_r", vmin=-lim, vmax=lim)  # fmt: skip
            axes[row, col].set_ylim(-zlim, zlim)
        fig.colorbar(handle, ax=axes[:, col], location="bottom", shrink=0.9,
                     label=rf"$\partial\ln {LABEL[name]}/\partial\ln {LABEL[k]}$")  # fmt: skip
    fig.savefig(out_path, dpi=dpi)
    plt.close(fig)


def table(res, variant=""):
    """Print the 25 Nov table and the checks for one resolution (and FV variant); return the metrics."""
    r = metrics(res, variant)
    eps_fv, eps_fd = RUNS[res]["fv_eps"], RUNS[res]["fd_eps"]
    rows = [(name, k) for name in ("sx_atomdb", "sigma") for k in ("E", "M")]
    print(f"\n{res}^3{' ' + variant if variant else ''} ({r['halo_pixels']} plotted halo pixels of S_X). FV tangent vs FV central difference at eps = "
          f"{', '.join(f'{e:g}' for e in eps_fv)}: rel. L2 / top-300 median; ring share; halo > 0 / median")  # fmt: skip
    for name, k in rows:
        key = f"{name}__{k}"
        errs = " | ".join(f"{100 * r[f'l2__{key}__{e:g}']:.1f} / {100 * r[f'top__{key}__{e:g}']:.1f}" for e in eps_fv)
        print(f"  {name:9s} d/dln {k}: {errs} | ring {r[f'ring__tangent__{key}']:.2f} | "
              f"{100 * r[f'pos__tangent__{key}']:.0f} % / {r[f'median__tangent__{key}']:+.2f}")  # fmt: skip
    print("  where: L2 in the cone / outside at the smallest eps; ||t|| / ||fd||; inst L2; FV-secant and FD-secant "
          "linearity (L2 against the smallest eps)")  # fmt: skip
    for name, k in rows:
        key, e = f"{name}__{k}", f"{eps_fv[-1]:g}"
        print(f"  {name:9s} d/dln {k}: cone {100 * r[f'l2_cone__{key}__{e}']:.0f} %, outside "
              f"{100 * r[f'l2_outside__{key}__{e}']:.0f} %; ratio {r[f'norm_ratio__{key}']:.2f} (cone "
              f"{r[f'norm_ratio_cone__{key}']:.2f}, outside {r[f'norm_ratio_outside__{key}']:.2f}); inst "
              + "/".join(f"{100 * r[f'l2_inst__{key}__{x:g}']:.0f}" for x in eps_fv) + " %; FV lin "
              + "/".join(f"{100 * r[f'fvlin__{key}__{x:g}']:.0f}" for x in eps_fv[:-1]) + " %; FD lin "
              + "/".join(f"{100 * r[f'fdlin__{key}__{x:g}']:.0f}" for x in eps_fd[:-1]) + " %")  # fmt: skip
    print(f"  ring share tangent / FV / FD (inst tangent); halo > 0 / median of FV and FD at eps {FD_MAP_EPS:g}; "
          "FV-FD map difference (FD vs FD, tangent vs FD)")  # fmt: skip
    for name, k in rows:
        key = f"{name}__{k}"
        print(f"  {name:9s} d/dln {k}: {r[f'ring__tangent__{key}']:.2f} / {r[f'ring__fv__{key}']:.2f} / "
              f"{r[f'ring__fd__{key}']:.2f} ({r[f'ring_inst__tangent__{key}']:.2f}); FV "
              f"{100 * r[f'pos__fv__{key}']:.0f} % / {r[f'median__fv__{key}']:+.2f}, FD "
              f"{100 * r[f'pos__fd__{key}']:.0f} % / {r[f'median__fd__{key}']:+.2f}; diff "
              f"{100 * r[f'diff_fdfd__{key}']:.0f} %, {100 * r[f'diff_tangent__{key}']:.0f} %")  # fmt: skip
    print("  box d ln L_X: tangent | FV " + " ".join(f"{e:g}" for e in eps_fv) + " | FD " + " ".join(f"{e:g}" for e in eps_fd))
    for k in ("M", "E"):
        key = f"sx_atomdb__{k}"
        print(f"  d/dln {k}: {r[f'box__tangent__{key}']:+.3f} | "
              + " ".join(f"{r[f'box__fv{e:g}__{key}']:+.3f}" for e in eps_fv) + " | "
              + " ".join(f"{r[f'box__fd{e:g}__{key}']:+.3f}" for e in eps_fd))  # fmt: skip
    print("  ring share of the instantaneous maps: " + "; ".join(
        f"{name} {k}: tangent {r[f'ring_inst__tangent__{name}__{k}']:.2f}, FV {r[f'ring_inst__fv__{name}__{k}']:.2f}, "
        f"FD {r[f'ring_inst__fd__{name}__{k}']:.2f}" for name, k in rows))  # fmt: skip
    print(f"  stripe box (plotted fraction {r['stripe_box_plotted']:.2f}), x roughness of dln Sigma: " + "; ".join(
        f"{k}: " + ", ".join(f"{src} {v:.4f}" for src, v in ((key.split('__')[1], val) for key, val in r.items()
                              if key.startswith('stripe__') and key.endswith(f'__{k}'))) for k in DIRECTIONS))  # fmt: skip
    print(f"  mid-plane n min {r['n_mid_min_avg']:.2e} (avg) / {r['n_mid_min_inst']:.2e} (inst) cm^-3; density "
          f"floor {r['n_floor']:.2e} cm^-3")  # fmt: skip
    for label, points in (("wind", WIND_POINTS), ("wall", WALL_POINTS)):
        for xp, zp in points:
            for k in DIRECTIONS:
                key = f"point_{label}__{xp:g}_{zp:g}__{k}"
                print(f"  dln n/dln {k} at ({xp:g}, {zp:g}) kpc: tangent {r[f'{key}__tangent']:+.3f}, FV "
                      + " ".join(f"{r[f'{key}__fv{e:g}']:+.3f}" for e in eps_fv))  # fmt: skip
    print("  dln S_X/dln Mdot > 0 (median) in the |z| bands " + ", ".join(f"{lo:g}-{hi:g}" for lo, hi in BANDS_KPC) + " kpc:")
    for src in ["tangent"] + [f"fv{e:g}" for e in eps_fv] + [f"fd{e:g}" for e in eps_fd]:
        print(f"    {src:8s}: " + ", ".join(
            f"{100 * r[f'pos_band{lo:g}-{hi:g}__{src}__sx_atomdb__M']:.0f} % ({r[f'median_band{lo:g}-{hi:g}__{src}__sx_atomdb__M']:+.2f})"
            for lo, hi in BANDS_KPC))  # fmt: skip
    return r


if __name__ == "__main__":
    for resolution, fv_variant in ((128, ""), (256, ""), (256, "nofofc")):
        table(resolution, fv_variant)
    for log in GROWTH:
        print(f"growth {log}: " + ", ".join(f"{t:g}: {mx:.3g}/{rms:.3g}" for t, (mx, rms) in growth(log).items()))
