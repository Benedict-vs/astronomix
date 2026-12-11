"""Model-B wind by phase across the resolution ladder (B256 ... B2048), from the wind_measure caches.

Caches (cgols_b_wind.py / b_wind.py): outflow through |z| = 2, 5 kpc by phase
(cold < 3e4 K, warm < 5e5 K, hot), mass above |z| > 1 kpc by phase, one row per
checkpoint (every 1.25 Myr). Window means use (t0, t1] with times rounded to
1e-3 Myr (the ASGARD window rule). Writes
figures/cgols/comparisons/ki02_B_wind_ladder_256_2048.png and prints the numbers.

  python cgols_b_wind_ladder.py [--runs B256=<npz> B512=<npz> ...]
"""
import argparse
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = "/export/scratch/bschuber/diagnostics"
DEFAULT = [f"B256={D}/ki02_keep/wind_measure_B256.npz", f"B512={D}/ki02_keep/wind_measure_B512.npz",
           f"B1024={D}/b1024_wind/wind_measure_B1024.npz", f"B2048={HERE}/data/studies/wind_measure_B2048.npz"]
WINDOWS = ((20, 40), (40, 50), (60, 75))
PHASES = ("cold", "warm", "hot")


def window(d, t0, t1):
    t = np.round(d["t"], 3)
    return (t > t0) & (t <= t1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=DEFAULT)
    ap.add_argument("--out", default=os.path.join(HERE, "figures", "cgols", "comparisons",
                                                  "ki02_B_wind_ladder_256_2048.png"))
    a = ap.parse_args()
    runs = {}
    for spec in a.runs:
        name, path = spec.split("=", 1)
        if os.path.exists(path):
            runs[name] = dict(np.load(path))
        else:
            print(f"skip {name}: {path} missing")

    print("window means (t0, t1]: outflow [cold warm hot] Msun/yr at |z| = 5 kpc | total 5 kpc | total 2 kpc | "
          "mass > 1 kpc [cold warm hot] 1e6 Msun")
    for t0, t1 in WINDOWS:
        for name, d in runs.items():
            w = window(d, t0, t1)
            m = d["mdot"][w].mean(0)
            print(f"  ({t0},{t1}] {name:6s} 5 kpc {np.round(m[1], 2)} total {m[1].sum():.2f} | 2 kpc {m[0].sum():.2f} | "
                  f"m>1kpc {np.round(d['m_hi'][w].mean(0), 1)}  (n={w.sum()})")
    for name, d in runs.items():
        tot = d["mdot"][:, 1].sum(1)
        cum = np.trapezoid(d["mdot"][:, 1], d["t"] * 1e6, axis=0) / 1e6
        cum2 = np.trapezoid(d["mdot"][:, 0].sum(1), d["t"] * 1e6) / 1e6
        line = (f"{name:6s} peak 5 kpc {tot.max():.2f} Msun/yr at {d['t'][tot.argmax()]:.1f} Myr; through 5 kpc "
                f"[cold warm hot] {np.round(cum, 1)} (sum {cum.sum():.1f}) 1e6 Msun; through 2 kpc {cum2:.1f}")
        if "below" in d:
            share = d["below"][:, 1].sum(0) / d["total"][:, 1].sum()
            line += f"; 5 kpc share < 3e4 K {100 * share[-1]:.3f} %, coldest outflowing cell {d['coldest'][:, 1].min():.0f} K"
        print(line)

    colours = {"B256": "C0", "B512": "C1", "B1024": "C3", "B2048": "C4"}
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.3), constrained_layout=True)
    for name, d in runs.items():
        c = colours.get(name)
        axs[0].plot(d["t"], d["mdot"][:, 1].sum(1), color=c, label=name)
        axs[0].plot(d["t"], d["mdot"][:, 1, 2], color=c, ls=":", lw=1)
        axs[1].plot(d["t"], d["mdot"][:, 0].sum(1), color=c, label=name)
        axs[2].semilogy(d["t"], np.maximum(d["m_hi"][:, 1], 1e-3), color=c, label=f"{name} warm")
        axs[2].semilogy(d["t"], np.maximum(d["m_hi"][:, 2], 1e-3), color=c, ls=":", lw=1)
    axs[0].set(title=r"outflow through $|z|$ = 5 kpc [M$_\odot$/yr] (dotted: hot $>5\times10^5$ K)", xlabel="t [Myr]")
    axs[1].set(title=r"outflow through $|z|$ = 2 kpc [M$_\odot$/yr]", xlabel="t [Myr]")
    axs[2].set(title=r"mass above $|z|$ > 1 kpc [$10^6$ M$_\odot$] (solid warm, dotted hot)", xlabel="t [Myr]")
    for ax in axs:
        ax.legend(fontsize=8)
    fig.suptitle("Model B (KI02 + GF12 cooling): wind by phase vs resolution")
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
