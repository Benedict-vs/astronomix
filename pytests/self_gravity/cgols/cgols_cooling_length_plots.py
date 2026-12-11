"""
Figures and window numbers of the model-B cooling length (cgols_cooling_length.py caches).

  python cgols_cooling_length_plots.py --tags _B256 _B512 _B1024 --map-tag _B1024 --map-step 20

Windows follow the (t0, t1] rule with times rounded to 1e-3 Myr.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
parser = argparse.ArgumentParser()
parser.add_argument("--tags", nargs="+", default=["_B256", "_B512", "_B1024", "_B2048"])
parser.add_argument("--map-tag", default="_B1024")
parser.add_argument("--map-step", type=int, default=20)
parser.add_argument("--windows", default="20-40,60-75")
parser.add_argument("--figure-dir", default=os.path.join(HERE, "figures", "cgols", "cooling_length"))
ARGS = parser.parse_args()
WINDOWS = [tuple(float(v) for v in w.split("-")) for w in ARGS.windows.split(",")]
COLOURS = {"_B256": "C0", "_B512": "C1", "_B1024": "C3", "_B2048": "C4"}


def load(tag):
    z = np.load(os.path.join(HERE, "data", "studies", f"cooling_length{tag}.npz"))
    return {k: z[k] for k in z.files}


def window_mean(data, t0, t1):
    t = np.round(data["time_myr"], 3)
    m = (t > t0) & (t <= t1)
    return data["histogram"][m].mean(0), int(m.sum())


def axes_l(data):
    edges = data["l_min"] + data["l_step"] * np.arange(data["histogram"].shape[-1] + 1)
    return edges, 0.5 * (edges[1:] + edges[:-1]), int(round(-float(data["l_min"]) / float(data["l_step"])))


def quantiles(weights, centres, qs=(0.1, 0.5, 0.9)):
    if weights.sum() <= 0:
        return [np.nan] * len(qs)
    cw = np.cumsum(weights) / weights.sum()
    return [centres[min(np.searchsorted(cw, q), len(centres) - 1)] for q in qs]


def main():
    os.makedirs(ARGS.figure_dir, exist_ok=True)
    runs = {tag: load(tag) for tag in ARGS.tags if os.path.exists(os.path.join(HERE, "data", "studies", f"cooling_length{tag}.npz"))}
    first = next(iter(runs.values()))
    phases = list(first["phases"])
    kinds = list(first["kinds"])
    k_net, k_adv = kinds.index("l_net"), kinds.index("l_adv")

    # ---- numbers ----
    lines = []
    for t0, t1 in WINDOWS:
        lines.append(f"### window ({t0:g}, {t1:g}] Myr")
        for tag, d in runs.items():
            H, n = window_mean(d, t0, t1)
            _, c, i0 = axes_l(d)
            C, Ms, dxpc = float(d["code_power_erg_s"]), float(d["code_mass_msun"]), float(d["dx_kpc"]) * 1e3
            lines.append(f"{tag} dx = {dxpc:.1f} pc, n = {n}")
            off_p = H[k_net, 1, 1:].sum((0, 1))
            off_n = H[k_net, 2, 1:].sum((0, 1))
            lines.append(
                f"  off-disk: L = {off_p.sum() * C:.3e} erg/s, f_unres(power) = {off_p[:i0].sum() / off_p.sum():.3f}, "
                f"f_unres(net power) = {off_n[:i0].sum() / off_n.sum():.3f}"
            )
            for p, name in enumerate(phases):
                mm, pw, npw = (H[k_net, w, p].sum(0) for w in range(3))
                if mm.sum() == 0:
                    continue
                qm, qp = quantiles(mm, c), quantiles(pw, c)
                adv = H[k_adv, 1, p].sum(0)
                qa = quantiles(adv, c)
                lines.append(
                    f"  {name:17s} M = {mm.sum() * Ms:.2e} Msun, L = {pw.sum() * C:.2e}, Lnet = {npw.sum() * C:.2e} erg/s | "
                    f"f(l<dx) mass {mm[:i0].sum() / mm.sum():.3f} power {pw[:i0].sum() / max(pw.sum(), 1e-300):.3f} "
                    f"net {npw[:i0].sum() / max(npw.sum(), 1e-300):.3f} | log10 l/dx q10/50/90 mass "
                    f"{np.round(qm, 1)} power {np.round(qp, 1)} | l_adv power median {10 ** qa[1] * dxpc / 1e3:.3g} kpc"
                )
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(ARGS.figure_dir, "cooling_length_numbers.txt"), "w") as handle:
        handle.write(text + "\n")

    # ---- 1. distributions per phase, window 1 ----
    t0, t1 = WINDOWS[0]
    fig, axes = plt.subplots(2, len(phases), figsize=(3.0 * len(phases), 5.6), sharex=True)
    for tag, d in runs.items():
        H, _ = window_mean(d, t0, t1)
        edges, c, _ = axes_l(d)
        for p, name in enumerate(phases):
            for row, w in enumerate((0, 1)):
                h = H[k_net, w, p].sum(0)
                if h.sum() > 0:
                    axes[row, p].step(c, h / h.sum() / float(d["l_step"]), where="mid", color=COLOURS.get(tag),
                                      label=f"{tag.lstrip('_')} ($\\Delta x$ = {float(d['dx_kpc']) * 1e3:.1f} pc)")
    for p, name in enumerate(phases):
        axes[0, p].set_title(name, fontsize=10)
        for row in range(2):
            axes[row, p].axvline(0, color="k", lw=0.8, ls=":")
            axes[row, p].set_xlim(-5, 6)
        axes[1, p].set_xlabel(r"$\log_{10}\, \ell_\mathrm{cool} / \Delta x$")
    axes[0, 0].set_ylabel("mass-weighted PDF")
    axes[1, 0].set_ylabel("power-weighted PDF")
    axes[0, 0].legend(fontsize=7)
    fig.suptitle(
        rf"Model B: $\ell_\mathrm{{cool}} = c_s\, T/|\dot T_\mathrm{{net}}|$ per phase, mean over ({t0:g}, {t1:g}] Myr;"
        " left of the dotted line = unresolved", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(ARGS.figure_dir, "cooling_length_pdfs.png"), dpi=130)
    plt.close(fig)

    # ---- 2. unresolved fraction of the radiated power against time ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for tag, d in runs.items():
        _, _, i0 = axes_l(d)
        H = d["histogram"][:, k_net]
        t = d["time_myr"]
        series = (
            ("all gas, radiated power", H[:, 1].sum((1, 2))),
            ("all gas, net cooling power", H[:, 2].sum((1, 2))),
            ("off the disk (|z| > 0.5 kpc), radiated power", H[:, 1, 1:].sum((1, 2))),
        )
        for ax, (title, h) in zip(axes, series):
            frac = h[:, :i0].sum(-1) / np.maximum(h.sum(-1), 1e-300)
            ax.plot(t, frac, "o-", ms=2.5, color=COLOURS.get(tag), label=tag.lstrip("_"))
            ax.set_title(title, fontsize=10)
    for ax in axes:
        ax.set_xlabel("t [Myr]")
        ax.set_ylim(0, 1)
    axes[0].set_ylabel(r"fraction from cells with $\ell_\mathrm{cool} < \Delta x$")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(ARGS.figure_dir, "cooling_length_unresolved_vs_time.png"), dpi=130)
    plt.close(fig)

    # ---- 3. against height ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    for tag, d in runs.items():
        H, _ = window_mean(d, t0, t1)
        _, c, i0 = axes_l(d)
        dxpc = float(d["dx_kpc"]) * 1e3
        zc = (np.arange(H.shape[-2]) + 0.5) * float(d["z_bin_kpc"])
        pw = H[k_net, 1].sum(0)  # (z, l), all phases
        med = [quantiles(pw[j], c)[1] for j in range(len(zc))]
        axes[0].plot(zc, 10 ** np.array(med) * dxpc, "o-", ms=3, color=COLOURS.get(tag), label=tag.lstrip("_"))
        axes[0].axhline(dxpc, color=COLOURS.get(tag), ls=":", lw=0.8)
        axes[1].plot(zc, pw[:, :i0].sum(1) / np.maximum(pw.sum(1), 1e-300), "o-", ms=3, color=COLOURS.get(tag))
        adv = H[k_adv, 1, 1:].sum(0)  # outflowing off-disk gas
        med_adv = [quantiles(adv[j], c)[1] for j in range(len(zc))]
        axes[2].plot(zc, 10 ** np.array(med_adv) * dxpc / 1e3, "o-", ms=3, color=COLOURS.get(tag))
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"power-weighted median $\ell_\mathrm{cool}$ [pc] (dotted: $\Delta x$)")
    axes[1].set_ylabel(r"power fraction with $\ell_\mathrm{cool} < \Delta x$")
    axes[1].set_ylim(0, 1)
    axes[2].set_yscale("log")
    axes[2].set_ylabel(r"power-weighted median $|v|\, t_\mathrm{cool}$ [kpc], $v_r > 100$ km/s")
    for ax in axes:
        ax.set_xlabel("|z| [kpc]")
    axes[0].legend()
    fig.suptitle(f"Model B cooling length against height, mean over ({t0:g}, {t1:g}] Myr", fontsize=11)
    fig.tight_layout()
    fig.savefig(os.path.join(ARGS.figure_dir, "cooling_length_vs_height.png"), dpi=130)
    plt.close(fig)

    # ---- 4. map ----
    if ARGS.map_tag in runs and f"map{ARGS.map_step}__slice_log_l_net" in runs[ARGS.map_tag]:
        d = runs[ARGS.map_tag]
        key = f"map{ARGS.map_step}__"
        t_map = float(d["time_myr"][list(d["step"]).index(ARGS.map_step)])
        extent = (-5, 5, -10, 10)
        proj_l = d[key + "proj_power_log_l_net"] / np.maximum(d[key + "proj_power"], 1e-300)
        proj_unres = d[key + "proj_power_unresolved"] / np.maximum(d[key + "proj_power"], 1e-300)
        panels = (
            (d[key + "slice_log_temperature"], "slice: log10 T [K]", "inferno", (3.5, 7.5)),
            (d[key + "slice_log_l_net"], r"slice: log10 $\ell_\mathrm{cool}/\Delta x$", "RdBu", (-3, 3)),
            (np.where(d[key + "proj_power"] > 0, proj_l, np.nan), r"proj.: power-weighted log10 $\ell/\Delta x$", "RdBu", (-3, 3)),
            (np.where(d[key + "proj_power"] > 0, proj_unres, np.nan), r"proj.: power fraction with $\ell<\Delta x$", "viridis", (0, 1)),
        )
        fig, axes = plt.subplots(1, 4, figsize=(15, 7.5))
        for ax, (img, title, cmap, lim) in zip(axes, panels):
            im = ax.imshow(np.asarray(img, float).T, origin="lower", extent=extent, cmap=cmap, vmin=lim[0], vmax=lim[1])
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("x [kpc]")
            fig.colorbar(im, ax=ax, shrink=0.8)
        axes[0].set_ylabel("z [kpc]")
        fig.suptitle(f"{ARGS.map_tag.lstrip('_')}, t = {t_map:.2f} Myr: cooling length (net rate), $\\Delta x$ = "
                     f"{float(d['dx_kpc']) * 1e3:.1f} pc; blue = resolved, red = unresolved", fontsize=11)
        fig.tight_layout()
        fig.savefig(os.path.join(ARGS.figure_dir, f"cooling_length_map{ARGS.map_tag}_t{t_map:.0f}.png"), dpi=130)
        plt.close(fig)
    print("figures in", ARGS.figure_dir)


if __name__ == "__main__":
    main()
