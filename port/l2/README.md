# L2: the full comparison runs, our main against the port

`compare_runs.py` writes the table that PORT_SPEC section 5 asks for: each full run to 75 Myr on our main (reference)
next to the same run on the port. It reads frames, logs and checkpoints; it runs no simulation and uses no GPU.

## How to run

```bash
cd /export/scratch/bschuber/worktrees/port_l2cmp
JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= PYTHONPATH=$PWD nice -n 10 taskset -c 80-95,160-191 \
    python port/l2/compare_runs.py --out /export/scratch/bschuber/port_tools/l2cmp/l2 \
    --ref-frames B512=<fetched frames> --ref-diag B512=<cgols_diag_B512.log> --ref-console B512=<console log>
```

Without the `B512` options B512 is listed as pending. The call can be repeated while the runs are going: a run without
port frames is "pending", an unfinished one "partial".

| option | meaning |
|---|---|
| `--runs NAME ...` | default all: A256 B256 C256 A512 B512 A512fv chem256fuv |
| `--ref-root`, `--port-root` | CGOLS folders; default the main checkout and `worktrees/port_l2` |
| `--ref-frames`, `--ref-diag`, `--ref-console`, `--ref-checkpoints NAME=PATH ...`, and `--port-...` | files of a run stored elsewhere |
| `--ref-cache`, `--port-cache NAME:KIND=FILE ...` | output of an analysis script, KIND `planes` (`cgols_convergence_3d.py`), `shells` (`cgols_shell_fluxes.py`) or `wind` (`cgols_b_wind.py`) |
| `--workers N` | processes that read checkpoints, default 4. Measured on a synthetic 512 x 512 x 1024 checkpoint: 13.6 GB peak per process (54 GB for four) and about 3 minutes, so 60 checkpoints take about 50 minutes |
| `--no-checkpoints` | skip the checkpoints: quick, but no energy outflow of the port |
| `--stand-in NAME=OTHER` | test: reference run OTHER in place of the port run NAME (`A256=A256`: every difference is 0) |

Output in `--out`: `RESULTS.md`, `results.json` (every number at full precision, outflow series, paths),
`figures/<run>_{outflow,profiles,slices}.png`, `cache/` (checkpoint measurements; an entry is used again only if the
checkpoint has the same path and time of writing).

Port files, below `--port-root`: `cgols_snapshots_port_<name>/`, `cgols_logs/cgols_diag_port_<name>.log`,
`cgols_logs/run_port_<name>_console.log` (chemistry: `run_port_chem256fuv.out`),
`data/cgols_checkpoints_port_<name>/<step>/`. **The energy outflow and the mass budget error need the checkpoints**
(the frames hold only the mass flux): keep them until this script has run.

## Definitions

Units: code length 1 kpc, mass 10^6 M_sun, velocity 100 km/s, so the code time is 9.7779222 Myr. The frames already
hold n in cm^-3, T in K, mass fluxes in M_sun/yr and velocities in km/s.

**Time window.** Means are over (40, 75] Myr, 28 frames (0.2 Myr margin for runs without checkpoints, whose frames come
one step late). If a run is not finished, everything is taken up to the last common time T: means over (40, T], or
(0, T] if T < 45 Myr. "Complete" means at least 61 frames that reach 75 Myr.

| number | definition | from |
|---|---|---|
| Mass outflow rate | frame array `mdot_z` (sum of rho v_z dx dy per plane), value at z = +5 kpc minus value at z = -5 kpc (nearest cell centres): net, both sides | `cgols_fv_riemann.net_outflow` (imported); window `cgols_seed_scatter.window` |
| Peak | largest value over the frames (1.25 Myr apart) and its time | same |
| Energy outflow rate | sum over the same two planes of (rho v^2 / 2 + 5/2 P) v_out dx^2, net, all temperatures; mean and peak over the snapshots both runs have | `cgols_convergence_3d.measure_checkpoint`, `edot_net` |
| Gas mass in the box | `mass=` of the last line of the diag log up to 75 Myr; "start" is the first line (after step 1) | diag log |
| Injected mass | time integral of the schedule (0 until 5 Myr, 1.5 to 12 M_sun/yr until 10, 12 until 40, down to 1.5 at 45): 473 x 10^6 M_sun | `paper1_numbers.injected_total_mass` (copied) |
| Mass that left | start + injected - end. It includes any mass the density floor added | |
| ... through top and bottom | time integral (trapezoid) of `mdot_z` in the last minus the first plane | frames |
| ... summed over six faces | time integral (trapezoid, 0 at t = 0) of the flux through the outermost cells of all faces, on the common snapshots | `cgols_shell_fluxes.measure_checkpoint` |
| Mass budget error | (mass that left - sum over six faces) / injected mass, in %. With snapshots 5 Myr apart it is dominated by the time integral | |
| Cool-gas outflow, model B | gas moving outward through the 5 kpc planes with T < 3e4 K, T the physical KI02 temperature. 3e4 K is the cut of the model-B analysis; the 2e4 K row is given where the cache has it | `cgols_b_wind.measure` |
| Cool-gas outflow, chemistry | net flux of gas with T < 2e4 K (frame array `mdot_cool_z`; in and out cancel, unlike in model B) | frames |
| z-axis profiles | the x-z plane at y = 0, the central columns \|x\| < 78 pc: mean n, and T and v_z weighted with n. v_z = sign(z) v_r (`vr_xz`), which holds on the axis; \|z\| < 0.25 kpc is left out of its difference | strip of `cgols_fv_riemann.pinch` |
| Profile difference | \|port - ref\| / ref for n and T, \|port - ref\| / max \|v_z,ref\| for v_z; largest and median over z | |
| Plane difference | median and mean of \|log10(port / ref)\| over the x-z plane | `cgols_fv_vs_fd.slice_metrics` (copied; that script is only on main) |
| T of model B | the frames hold P / rho at mu = 0.6; converted with `ki02_gf12_temperature` | `cgols.physical_temperature` |
| Steps | lines of the diag log; steps a restart took again count once | diag log |
| Wall time, s/step | "time_integration wall time" of the console log, summed over the legs, whole run; includes compilation, frames and checkpoints, as in `cost/COST_TABLE.md` | console log |
| Lowest density, pressure | smallest `min_rho`, `min_P` over the steps, code units | diag log |
| Steps at the floor | steps whose lowest density is <= 1e-4 (pressure <= 1e-5), the floors in `cgols.py`. The dual-energy finite-difference runs go below them | diag log |
| Step retries | logged by neither side; our main has no step retry. Instead: isolated steps shorter than 0.55 of both neighbours that do not end on a frame time, the trace a retry would leave | diag log |
| Element error | largest frame value of `element_error` over the run; the driver warns above 1e-6 | frames |
| H I, H II, H2 mass | column density `N_*_xz` summed over the x-z plane x cell area x hydrogen mass (x 2 for H2) at 75 Myr | frames |
| C+ | only in the frames on the plane y = 0: abundance per H nucleus weighted with n_H. No box mass. CO is not in the network | frames |
| Cluster tables | every array of `clusters.npz`; "the same" up to a relative 1e-5 | frames folder |

**Verdict.** LOOK if a main number (mass and energy outflow: mean and peak; mass in the box; mass that left; cool-gas
outflow; H I, H II, H2) differs by more than 10 %, if the port logged a NaN, if the cluster tables differ, or if the
element error is above 1e-6. A main number that one side lacks is listed as "not compared", so "within 10 %" speaks only
for the numbers that were compared. Profiles and planes do not enter: they have no meaningful 10 % limit (a shock moved
by a few cells gives several 100 % at one point; the reference seeds differ by up to 720 % there).

**Run-to-run scatter.** (largest - smallest) / mean over the reference and its repeats (`paper1_numbers.seed_range`), or
largest - smallest for times and counts:

| run | repeats |
|---|---|
| A256 | `A256s1`-`s3` (0.1 % noise in the initial conditions) |
| A512 | `A512s1` (the same) |
| A512fv | `A512fvf64` (float64), `diagnostics/A512fv` (float32, no checkpoints) |
| C256 | `C256s2`, `C256s3`: other random cluster positions. The port uses the same positions, so this is an upper bound |
| B256 | `_B256cost`, log only: mass and steps |
| B512, chem256fuv | none |

No repeat has checkpoints or a cache, so the scatter of the energy outflow is not measured for any run.

## Missing on the reference side

The reference checkpoints are no longer on compgpu12; where an analysis cache exists it is used.

| run | missing |
|---|---|
| B256 | energy outflow, six-face budget, outflow below 2e4 K |
| C256 | six-face budget; console log (wall time) |
| A512fv | six-face budget. Its energy outflow has a snapshot every 5 Myr only (7 in the window) |
| B512 | frames, logs, energy outflow, six-face budget; the cool-gas outflow is there |
| chem256fuv | energy outflow, six-face budget |
| all but chem256fuv | GPU type in the log |

Where the checkpoints are, `cgols_convergence_3d.py --tag <TAG>` and `cgols_shell_fluxes.py --tag <TAG>` write
`data/studies/convergence3d_v3<TAG>.npz` and `shells_v2<TAG>.npz`; pass them as `--ref-cache B256:planes=FILE` etc.

## Format on main and on the port

The frame writer, `cgols_chemistry.py` and the `[diag]` line are identical on both sides. Checkpoints: the port's loop
carry has other entries, `time` and `primitive_state` are the same. Differences found in the frames of a pair (arrays on
one side only, other shapes or types) are printed below its table.

Tests: `pytests/port/test_l2_compare.py`.
