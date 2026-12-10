"""Model B with the KROME network in place of the KI02 cooling curve, against model B, at 256^3 and 512^3.

usage: python cgols_chemistry_assessment.py <config.json>   (CPU, a few minutes; run on JARVIS)

The chemistry runs are model B (the same set-up and FUV field of every cell) with the KI02 + GF12 cooling curve
replaced by the 16-species KROME network, whose reactions set the heating and cooling. Two questions per
quantity: does the chemistry run change with resolution (256 -> 512, the accuracy question), and does it differ
from model B at the same resolution by more than model B changes with resolution (the need question)?

Inputs (paths in the json config, see the end of this docstring):
  wind     outflow by phase through |z| = 2, 5 kpc and mass above |z| = 1 kpc by phase, from the checkpoints
           (b_wind.py for model B, chem_wind.py for the chemistry runs; cold < 3e4 K, warm < 5e5 K, hot)
  emission caches of cgols_emission.py: soft X-ray (AtomDB, 0.3-2 keV), the CGOLS I X-ray recipe, H-alpha with
           the disk |z| < 0.5 kpc masked
  frames   disk gas from the edge-on plane y = 0 (|z| < 0.5 kpc, rho > 0.135 m_p cm^-3, R < 4.5 kpc, weighted
           with |x| for an axisymmetric estimate)
Means are over (t0, t1] with times rounded to 1e-3 Myr. The chemistry runs have checkpoints only every 5 Myr
(and 71.25-75 Myr); their wind means use those, model B's means use the same times.

Writes <out>/assessment_{wind,emission,disk}.png and <out>/assessment_numbers.json, and prints the table.

config.json: {"out": dir, "runs": {name: {"label", "colour", "ls", "wind", "emission", "emission_mask", "frames",
"chemistry": bool}}}
"""
import glob
import json
import os
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

CONFIG = json.load(open(sys.argv[1]))
OUT = CONFIG["out"]
os.makedirs(OUT, exist_ok=True)
RUNS = CONFIG["runs"]
WINDOWS = ((20.0, 40.0), (40.0, 60.0), (60.0, 75.0))
PAIRS = CONFIG.get("pairs", [["chem256", "B256"], ["chem512", "B512"]])
LADDERS = CONFIG.get("ladders", [["B256", "B512"], ["chem256", "chem512"]])
MASS_PER_HYDROGEN = 1.0 + 4 * 0.085 + 16 * 3.2e-4 + 12 * 1.4e-4 + 28 * 1.8e-6
SURFACE, MUTED, GRID = "#fcfcfb", "#52514e", "#e4e3df"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "savefig.facecolor": SURFACE, "figure.facecolor": SURFACE})
numbers = {}


def window(t, lo, hi):
    t = np.round(np.asarray(t, float), 3)
    return (t > lo) & (t <= hi)


def style(name):
    r = RUNS[name]
    return dict(color=r["colour"], ls=r.get("ls", "-"), lw=1.8, label=r["label"])


# ----------------------------------------------------------------------------------------------- wind
wind = {n: dict(np.load(r["wind"])) for n, r in RUNS.items() if r.get("wind") and os.path.exists(r["wind"])}
chem_times = None
for n, r in RUNS.items():
    if r.get("chemistry") and n in wind:
        chem_times = np.round(wind[n]["t"], 3) if chem_times is None else np.intersect1d(chem_times, np.round(wind[n]["t"], 3))


def wind_means(name):
    d = wind[name]
    t = np.round(d["t"], 3)
    keep = np.isin(t, chem_times) if chem_times is not None else np.ones(len(t), bool)
    out = {}
    for lo, hi in WINDOWS:
        w = window(t, lo, hi) & keep
        out[f"{lo:g}-{hi:g}"] = {
            "n": int(w.sum()),
            "mdot5_cold_warm_hot": d["mdot"][w, 1].mean(0).round(4).tolist(),
            "mdot5_total": float(d["mdot"][w, 1].sum(1).mean().round(4)),
            "mdot2_total": float(d["mdot"][w, 0].sum(1).mean().round(4)),
            "mass_above_1kpc_cold_warm_hot_1e6": d["m_hi"][w].mean(0).round(3).tolist(),
            "outflow5_below_1e4K_percent": (float((100 * d["below"][w, 1, 2].sum() / max(d["total"][w, 1].sum(), 1e-30)).round(3))
                                            if "below" in d else None),
        }
    return out


if wind:
    numbers["wind"] = {n: wind_means(n) for n in wind}
    figure, axes = plt.subplots(1, 4, figsize=(19, 4.4), gridspec_kw=dict(wspace=0.3))
    for n, d in wind.items():
        s = style(n)
        axes[0].plot(d["t"], d["mdot"][:, 1].sum(1), **s)
        axes[1].plot(d["t"], d["mdot"][:, 1, 1], **s)
        axes[2].plot(d["t"], d["mdot"][:, 1, 2], **s)
        axes[3].semilogy(d["t"], np.maximum(d["m_hi"][:, 0], 1e-3), **s)
    for axis, title in zip(axes, ("total outflow through |z| = 5 kpc [M$_\\odot$/yr]", "warm (3e4-5e5 K), 5 kpc [M$_\\odot$/yr]",
                                  "hot (> 5e5 K), 5 kpc [M$_\\odot$/yr]", "cold (< 3e4 K) mass above |z| = 1 kpc [10$^6$ M$_\\odot$]")):
        axis.set_title(title, fontsize=9.5, loc="left")
        axis.set_xlabel("time [Myr]")
        axis.set_xlim(0, 75)
        axis.grid(color=GRID, lw=0.6)
    axes[0].legend(fontsize=7.5, frameon=False)
    figure.suptitle("Outflow by phase from the checkpoints: model B with the KROME network vs the KI02 cooling curve", y=1.02, fontsize=11)
    figure.savefig(os.path.join(OUT, "assessment_wind.png"), dpi=130, bbox_inches="tight")
    plt.close(figure)

# ----------------------------------------------------------------------------------------------- emission
QUANTITIES = (("xray_atomdb", "emission", "soft X-ray 0.3-2 keV (AtomDB) [erg/s]"),
              ("xray_cgols", "emission", "X-ray, CGOLS I recipe [erg/s]"),
              ("halpha", "emission_mask", "H$\\alpha$, |z| > 0.5 kpc [erg/s]"))
emission = {}
for n, r in RUNS.items():
    for kind in ("emission", "emission_mask"):
        if r.get(kind) and os.path.exists(r[kind]):
            emission[n, kind] = np.load(r[kind], allow_pickle=True)
figure, axes = plt.subplots(2, 3, figsize=(17, 8.2), gridspec_kw=dict(hspace=0.32, wspace=0.28))
numbers["emission"] = {}
for column, (key, kind, title) in enumerate(QUANTITIES):
    for n in RUNS:
        if (n, kind) not in emission:
            continue
        d = emission[n, kind]
        t = d["per_snapshot__time_myr"]
        lum = 0.5 * (d[f"per_snapshot__L_{key}_xz"] + d[f"per_snapshot__L_{key}_yz"])
        axes[0, column].plot(t, lum, **style(n))
        z = d["per_snapshot__profile_z_kpc"]
        z = z[0] if z.ndim > 1 else z
        w = window(t, 50.0, 70.0)
        prof = np.mean([d[f"per_snapshot__profile_{key}_{p}_{s}"][w] for p in ("xz", "yz") for s in ("north", "south")], axis=(0, 1))
        axes[1, column].plot(z, prof, **style(n))
        numbers["emission"].setdefault(n, {})[key] = {f"{lo:g}-{hi:g}": float(f"{lum[window(t, lo, hi)].mean():.4g}") for lo, hi in WINDOWS}
    axes[0, column].set_title(title, fontsize=10, loc="left")
    axes[0, column].set_yscale("log")
    axes[0, column].set_xlabel("time [Myr]")
    axes[0, column].set_xlim(0, 75)
    axes[1, column].set_yscale("log")
    axes[1, column].set_xlabel("height |z| [kpc]")
    axes[1, column].set_ylabel("surface brightness, mean 50-70 Myr", fontsize=9)
for axis in axes.flat:
    axis.grid(color=GRID, lw=0.6)
axes[0, 0].legend(fontsize=7.5, frameon=False)
figure.suptitle("Emission: model B with the KROME network vs the KI02 cooling curve (minor-axis profiles below)", y=0.95, fontsize=11)
figure.savefig(os.path.join(OUT, "assessment_emission.png"), dpi=130, bbox_inches="tight")
plt.close(figure)


# ----------------------------------------------------------------------------------------------- disk (frames)
def disk_history(name):
    r = RUNS[name]
    files = sorted(glob.glob(os.path.join(r["frames"], "frame_*.npz")))
    out = {k: [] for k in ("time", "t_over_mu", "cold", "h2", "hplus")}
    for f in files:
        d = np.load(f)
        if r.get("chemistry"):
            particles = sum(np.asarray(d[k], float) for k in d.files if k.startswith("x_") and k.endswith("_xz"))
            rho = np.asarray(d["n_H_xz"], float) * MASS_PER_HYDROGEN
            t_over_mu = np.asarray(d["T_xz"], float) * particles / MASS_PER_HYDROGEN
        else:
            rho = np.asarray(d["n_xz"], float) * 0.6
            t_over_mu = np.asarray(d["T_xz"], float) / 0.6
        nx, nz = rho.shape
        x = (np.arange(nx) + 0.5 - nx / 2) * 10.0 / nx
        z = (np.arange(nz) + 0.5 - nz / 2) * 20.0 / nz
        radius = np.abs(x)[:, None] * np.ones((1, nz))
        mask = (np.abs(z)[None, :] < 0.5) & (rho > 0.135) & (radius < 4.5)
        weight = (rho * radius)[mask]
        out["time"].append(float(d["time_myr"]))
        out["t_over_mu"].append(float(np.exp((np.log(t_over_mu[mask]) * weight).sum() / weight.sum())))
        out["cold"].append(float(100 * weight[t_over_mu[mask] < 1e3].sum() / weight.sum()))
        if r.get("chemistry"):
            out["h2"].append(float(100 * (2 * np.asarray(d["x_H2_xz"], float)[mask] * weight).sum() / weight.sum()))
            out["hplus"].append(float(100 * (np.asarray(d["x_Hp_xz"], float)[mask] * weight).sum() / weight.sum()))
    return {k: np.array(v) for k, v in out.items()}


disk = {n: disk_history(n) for n, r in RUNS.items() if r.get("frames") and os.path.isdir(r["frames"])}
numbers["disk"] = {}
figure, axes = plt.subplots(1, 4, figsize=(19, 4.2), gridspec_kw=dict(wspace=0.3))
for n, d in disk.items():
    s = style(n)
    axes[0].plot(d["time"], d["t_over_mu"], **s)
    axes[1].plot(d["time"], d["cold"], **s)
    if len(d["h2"]):
        axes[2].plot(d["time"], d["h2"], **s)
        axes[3].plot(d["time"], d["hplus"], **s)
    numbers["disk"][n] = {f"{lo:g}-{hi:g}": {k: float(np.round(np.mean(d[k][window(d["time"], lo, hi)]), 3))
                                             for k in ("t_over_mu", "cold", "h2", "hplus") if len(d[k])} for lo, hi in WINDOWS}
for axis, (title, scale) in zip(axes, (("mass-weighted T / $\\mu$ [K]", "log"), ("disk mass below T / $\\mu$ = 1000 K [%]", "linear"),
                                       ("hydrogen in H$_2$ [%] (chemistry only)", "log"), ("hydrogen ionised [%] (chemistry only)", "log"))):
    axis.set_title(title, fontsize=9.5, loc="left")
    axis.set_yscale(scale)
    axis.set_xlabel("time [Myr]")
    axis.set_xlim(0, 75)
    axis.grid(color=GRID, lw=0.6)
axes[0].legend(fontsize=7.5, frameon=False)
figure.suptitle("Disk gas (|z| < 0.5 kpc, R < 4.5 kpc), edge-on plane y = 0 weighted with |x|", y=1.02, fontsize=11)
figure.savefig(os.path.join(OUT, "assessment_disk.png"), dpi=130, bbox_inches="tight")
plt.close(figure)


# ----------------------------------------------------------------------------------------------- table
def get(section, name, win, key, index=None):
    try:
        v = numbers[section][name][win][key] if section != "emission" else numbers[section][name][key][win]
    except KeyError:
        return np.nan
    return v[index] if index is not None else v


ROWS = (("wind", "mdot5_total", None, "outflow |z| = 5 kpc [Msun/yr]"),
        ("wind", "mdot5_cold_warm_hot", 1, "  warm part [Msun/yr]"),
        ("wind", "mdot5_cold_warm_hot", 2, "  hot part [Msun/yr]"),
        ("wind", "mdot2_total", None, "outflow |z| = 2 kpc [Msun/yr]"),
        ("wind", "mass_above_1kpc_cold_warm_hot_1e6", 0, "cold mass above 1 kpc [1e6 Msun]"),
        ("emission", "xray_atomdb", None, "soft X-ray [erg/s]"),
        ("emission", "xray_cgols", None, "X-ray CGOLS recipe [erg/s]"),
        ("emission", "halpha", None, "H-alpha |z| > 0.5 kpc [erg/s]"),
        ("disk", "t_over_mu", None, "disk T/mu [K]"),
        ("disk", "cold", None, "disk mass T/mu < 1000 K [%]"))
lines = []
for lo, hi in WINDOWS:
    win = f"{lo:g}-{hi:g}"
    lines.append(f"\n({lo:g}, {hi:g}] Myr" + "".join(f"{n:>12s}" for n in RUNS)
                 + "".join(f"{a + '/' + b:>18s}" for a, b in PAIRS + LADDERS))
    for section, key, index, label in ROWS:
        values = {n: get(section, n, win, key, index) for n in RUNS}
        ratios = [values[a] / values[b] if values[b] else np.nan for a, b in PAIRS + LADDERS]
        lines.append(f"  {label:34s}" + "".join(f"{values[n]:12.3g}" for n in RUNS) + "".join(f"{r:18.2f}" for r in ratios))
print("\n".join(lines))
open(os.path.join(OUT, "assessment_table.txt"), "w").write("\n".join(lines) + "\n")
json.dump(numbers, open(os.path.join(OUT, "assessment_numbers.json"), "w"), indent=1)
print("written", OUT)
