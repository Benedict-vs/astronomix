# E1 results: main vs port, end-to-end through the production driver (CPU, 2026-12-22)

How to rerun: `README.md`. Raw data (every run: states, steps.json, diag log, driver log):
`/export/scratch/bschuber/port_tools/e1/{prep,runs,bisect}` (scratch; not backed up).

## 1. Setup

- **main** = our fork's main `3f5b3df4` (library = `e876fe23`), as a `git archive` copy in
  `/export/scratch/bschuber/port_tools/e1/main_src`. **port** = `port/e1` = `port-upstream` `68b778bb` (this branch).
  Every child process prints and checks the astronomix it imported (`[e1] astronomix imported from ...`).
- Driver: each side's own `pytests/self_gravity/cgols/cgols.py`, unmodified, its switches as in production
  (run_series_local.sh / run_fv1024_local.sh): A = default; B = `CGOLS_COOLING=1 CGOLS_COOLING_DT_LIMIT=0
  CGOLS_COOLING_SUBCYCLES=32` (KI02 + FUV point-source heating with LOS attenuation, operator split); C =
  `CGOLS_FEEDBACK=clusters` (full-grid kernel); Clocal = `+ CGOLS_CLUSTER_KERNEL=local CGOLS_CLUSTER_OVERLAP=sum`;
  FV = `CGOLS_SOLVER=fv` (VL2 + HLLC + PLM + FOFC, SIMPLE_SOURCE external gravity, hard floor). In-situ IC,
  `CGOLS_IC_MODE=insitu`, no checkpoints, no frames, no emission.
- CPU only (`JAX_PLATFORMS=cpu`, jax 0.10.1), cores 224-239 in slots of 2-4, `nice 10`. **Backend: the driver's
  PALLAS backend in interpret mode** (`CGOLS_PALLAS_INTERPRET=1`) in every run; the native backend was not needed
  for the bisection (every difference had its cause without it) and was not run.
- Grid D=32 (32x32x64 cells): N = 50 steps, states compared after steps 1, 10, 50. D=64: N = 20 steps, steps 1, 10,
  20 (wind-on adaptive, float32 only; CPU time: ~3 min per step per run in interpret mode).
- Starts: **cold** = the driver's t=0 IC (equal bit for bit on both sides in every run: `state_0000`, `driver_ic`);
  the cold adaptive runs cross the wind onset at 5 Myr near step 11 (onset dt limit active), the cold fixed runs stay
  in the quiet phase. **wind** = main's driver run to 6 Myr (t = 0.6136 code units, wind on since 5 Myr; for B the
  disc is cold and dense: 8168 cells with P/rho < 0.01, rho up to 207), injected as the same array on both sides.
- Modes: **adaptive** (the library's own dt chain: CFL, wind onset limit, step retry); **fixed** (the driver's bench
  switch, `fixed_timestep`, no step retry; dt = half the smallest dt of main's adaptive run of the same case).
- Variants of the FD cases: **pp1** = driver default (`CGOLS_PP_WENO=1`); **pp0** = `CGOLS_PP_WENO=0`; **pp1m** =
  pp1 with our main's `mass_free_modes` patched into the port process (lead's request; tracer
  `port_tools/pp_trace/REPORT.md`); **pp1r** = every named upstream change below reverted in the port process
  (main's `mass_free_modes`, main's limiter inflow state without the neighbour shift, the plain clock `t + dt` of
  main's loop). Main's side of pp1m / pp1r is main's pp1 run.
- Metric per variable: `max |a - b| / max |a|` (a = main) and the median cell-wise relative difference; "0" =
  bit-identical. Retries = evolve attempts - 1 (harness hook); floor cells = cells under the density floor before
  the FV per-step hard floor (harness hook). The diag log has no retry or floor field; its [diag] line counts were
  equal in every run.

## 2. The named upstream changes (every difference found has one of these causes)

| id | upstream change | what it does | effect here |
|---|---|---|---|
| U1 | `4d597c6f` (2026-11-11, "Carry over the uncommitted working tree of main"): `mass_free_modes(config)` in `_finite_difference/_interface_fluxes/_weno_positivity.py` | PP-WENO, ideal-gas hydro: the shear characteristic fields are split with the common speed max(abs(v_n)+c) instead of their own max(abs(v_n)) (more shear dissipation; closes a positivity hole) | every FD case with the driver default: 2e-3 to 1e-1 of a variable's maximum after one step (median cell-wise 1e-7 to 1e-2; most cells differ), 1e-1 to 5e-1 after 50 steps, dt from step 2 (4e-4 to 6e-3); same size in float64 and at D=64 |
| U2 | `4d597c6f`, same file: `face_scaling(..., neighbour_shift)`, inflow state `owner - neighbour_shift` (native) / `inflow_base` (Pallas `positivity_preserving_flux_local`) | the PP limiter's inflow state carries the neighbour's shift | inert on the port as it is (all shifts are zero under U1). Active only in the pp1m variant, where the limiter acts: B (cold disc, 1e-3 after step 1), C and Clocal (from step ~13-17, after the clusters steepen the flow): up to 1e-1 at step 50 |
| U3 | `d35d087f` + `0d16ecac` ("Single precision: ... a compensated clock"): `_time_loop.integrate` | float32 runs carry a Kahan-compensated clock; main's clock is the plain sum `t + dt` | float32 only: the clock differs by 1 ulp after a few steps; the time-dependent sources (wind schedule, cluster schedule, FUV SFR) then differ at rounding: 1e-7 to 4e-6 after 50 steps in stable runs. Amplified where the flow is sensitive: B fixed pp0 6e-3 (cooling of dense disc cells), PP-off adaptive runs (retry counts differ, O(1) at step 50). float64: no effect (plain sum on both) |

Inherited upstream numerics that showed **no** effect in these runs: ghost-layer counts (4 FD, 2 FV on both sides),
FV wave speeds / HLLC (FV float64 bit-identical), the SSPRK difference form (LSRK4 is used), the masked ghost fills
(`0c434c18`), the upstream FD estimator. Not exercised: TO_DISK segments and their 1-ulp segment-end clock (the
harness runs one segment, no frames), so it does not shift the step counts here.

## 3. Classification

Class (a) = bit-identical; (b) = rounding (float32: at most 4e-6 after 50 steps unless the run is unstable);
(c) = larger, cause named.

| case | pp1 (driver default) | pp0 | pp1m | pp1r | FV |
|---|---|---|---|---|---|
| A (FD, central wind) | (c) U1 | f64 (a); f32 (a) to step 10, then (b) U3 (unstable PP-off runs amplify it) | (b) U3 | (a) | |
| B (FD + cooling + FUV) | (c) U1 | f64 (a); f32 (b)/(amplified) U3 | (c) U2 (+U3) | (a) | |
| C (clusters, full kernel) | (c) U1 | f64 (a); f32 (b)/(amplified) U3 | (c) U2 (+U3) | (a) | |
| Clocal (local-box kernel) | (c) U1 | f64 (a); f32 (b)/(amplified) U3 | (c) U2 (+U3) | (a) | |
| FV-A (VL2, SIMPLE_SOURCE) | | | | | f64 (a); f32 (b) U3, (a) with the plain clock |

**OPEN differences: none.** With U1, U2 and U3 reverted in the port process (pp1r), every case that was run is
bit-identical to main over 50 steps at D=32 (A cold/wind x adaptive/fixed; B, C, Clocal wind adaptive; B cold
adaptive) and over 20 steps at D=64 (section 5), including the wind onset limit, the cluster schedule of both
kernels, the operator-split cooling with FUV heating, and the step retries.

**Suspected port mistakes: none.** In particular: the wind is injected with the step-start time in every stage, the
onset limit acts at the same steps, the cooling runs after the evolve at mid-step with the same FUV time, the local
box kernel equals main's, the VL2 stage keeps SIMPLE_SOURCE gravity, the step retry halves at the same steps
(PP-off float64 runs with 6 to 258 retries are bit-identical, as are the float32 plain-clock pairs with 1 and 17
retries), and the driver's config survives `finalize_cgols_config` unchanged.

## 4. Bisection runs (D=32, float32, `bisect/`)

| run | result |
|---|---|
| A wind adaptive, pp1m + plain clock (both sides) | (a) 50 steps |
| B wind adaptive, pp1m + plain clock | 7e-4 after step 1, 9e-2 at 50: localized (304 cells > 1e-4 relative, dense disc cells, symmetric about the midplane) |
| B wind adaptive, pp1m + main's limiter (no neighbour shift) + plain clock | (a) 50 steps: the B residual is U2 |
| C wind adaptive, pp1m + plain clock | (a) to step 10, dt from step 17 (8.6e-3), 7e-3 at 50 |
| C wind adaptive, pp1m + no neighbour shift + plain clock | (a) 50 steps: the C residual is U2 |
| Clocal wind adaptive, pp1m + plain clock | as C (U2) |
| FV wind adaptive, plain clock | (a) 50 steps: the FV float32 difference is U3 |
| A wind adaptive, pp0 + plain clock | (a) 50 steps, retries 1/1 |
| B wind adaptive, pp0 + plain clock | (a) 50 steps, retries 17/17 |
| B wind fixed, pp0 + plain clock | (a) 50 steps: the 6e-3 of the float32 pp0 fixed run is U3 alone |
| B wind adaptive, port only: model A (no cooling) from B's start vs port B | pressure differs by 3e2 x after one step: cooling and heating act strongly in the compared steps |

## 5. Tables

Cells: worst variable's `max |a-b| / max |a|` after step 1 / 10 / N; dt: `=` identical, else the first step that
differs and its relative difference; retries main/port when non-zero. "not run": see section 6.

Generated by `python port/e2e/summary.py --dims 32 64` (D=32: N = 50; D=64: N = 20).

| case | PP on (driver default) | PP off | PP on, main's shear rule | all named changes reverted |
|---|---|---|---|---|
| A d32 f32 cold adaptive | 2e-02 / 1e-01 / 5e-02; dt s2 5e-04 | 0 / 0 / nan; dt s18 7e-08; retries 6/6; NaN both | 0 / 0 / 1e-06; dt s21 1e-07 | 0 / 0 / 0; dt = |
| A d32 f32 cold fixed | 5e-03 / 2e-02 / 6e-02; dt = | 0 / 0 / 0; dt = | 0 / 0 / 0; dt = | 0 / 0 / 0; dt = |
| A d32 f32 wind adaptive | 6e-02 / 1e-01 / 2e-01; dt s2 6e-03 | 0 / 8e-07 / 7e-01; dt s6 8e-08; retries 1/0 | 0 / 4e-07 / 9e-07; dt s16 9e-08 | 0 / 0 / 0; dt = |
| A d32 f32 wind fixed | 2e-02 / 7e-02 / 1e-01; dt = | 0 / 2e-07 / 2e-06; dt = | 0 / 5e-07 / 4e-06; dt = | 0 / 0 / 0; dt = |
| A d32 f64 cold adaptive | 2e-02 / 1e-01 / 5e-02; dt s2 5e-04 | 0 / 0 / 0; dt =; retries 6/6 | 0 / 0 / 0; dt = | not run |
| A d32 f64 cold fixed | 5e-03 / 2e-02 / 6e-02; dt = | 0 / 0 / 0; dt = | 0 / 0 / 0; dt = | not run |
| A d32 f64 wind adaptive | 6e-02 / 1e-01 / 2e-01; dt s2 6e-03 | 0 / 0 / 0; dt = | 0 / 0 / 0; dt = | not run |
| A d32 f64 wind fixed | 2e-02 / 7e-02 / 1e-01; dt = | 0 / 0 / 0; dt = | 0 / 0 / 0; dt = | not run |
| B d32 f32 cold adaptive | 2e-02 / 9e-02 / 4e-01; dt s2 4e-03 | 0 / 0 / 0; dt =; retries 258/258; NaN both | 0 / 7e-03 / 7e-02; dt s6 7e-08 | 0 / 0 / 0; dt = |
| B d32 f32 cold fixed | 9e-03 / 5e-02 / 1e-01; dt = | not run | 0 / 2e-03 / 1e-02; dt = | not run |
| B d32 f32 wind adaptive | 3e-02 / 2e-01 / 5e-01; dt s2 4e-03 | 0 / 0 / 7e-01; dt s15 5e-06; retries 17/33 | 1e-03 / 6e-03 / 9e-02; dt s3 8e-08 | 0 / 0 / 0; dt = |
| B d32 f32 wind fixed | 1e-02 / 6e-02 / 1e-01; dt = | 0 / 2e-04 / 6e-03; dt = | 2e-03 / 2e-03 / 9e-02; dt = | not run |
| B d32 f64 cold adaptive | not run | 0 / 0 / 0; dt =; retries 258/258; NaN both | not run | not run |
| B d32 f64 cold fixed | not run | 0 / 0 / 0; dt = | not run | not run |
| B d32 f64 wind adaptive | not run | 0 / 0 / 0; dt =; retries 78/78; NaN both | not run | not run |
| B d32 f64 wind fixed | not run | 0 / 0 / 0; dt = | not run | not run |
| C d32 f32 cold adaptive | 2e-02 / 1e-01 / 2e-01; dt s2 5e-04 | 0 / 0 / 1e+00; dt s22 4e-07; retries 9/14 | 0 / 0 / 3e-02; dt s13 3e-07 | 0 / 0 / 0; dt = |
| C d32 f32 cold fixed | 4e-03 / 2e-02 / 6e-02; dt = | 0 / 0 / 0; dt = | 0 / 0 / 0; dt = | not run |
| C d32 f32 wind adaptive | 1e-01 / 2e-01 / 3e-01; dt s2 2e-03 | 0 / 5e-07 / 5e+00; dt s10 2e-07; retries 152/6 | 0 / 8e-07 / 2e-02; dt s4 2e-07 | 0 / 0 / 0; dt = |
| C d32 f32 wind fixed | 2e-02 / 1e-01 / 2e-01; dt = | 0 / 0 / 0; dt = | 0 / 6e-07 / 3e-06; dt = | not run |
| C d32 f64 cold adaptive | not run | 0 / 0 / 0; dt =; retries 70/70 | not run | not run |
| C d32 f64 cold fixed | not run | 0 / 0 / 0; dt = | not run | not run |
| C d32 f64 wind adaptive | not run | 0 / 0 / 0; dt =; retries 11/11 | not run | not run |
| C d32 f64 wind fixed | not run | 0 / 0 / 0; dt = | not run | not run |
| Clocal d32 f32 cold adaptive | 2e-02 / 1e-01 / 2e-01; dt s2 5e-04 | 0 / 0 / 1e+00; dt s22 9e-08; retries 6/15 | 0 / 0 / 3e-02; dt s13 3e-07 | not run |
| Clocal d32 f32 cold fixed | 4e-03 / 2e-02 / 6e-02; dt = | 0 / 0 / 0; dt = | 0 / 0 / 0; dt = | not run |
| Clocal d32 f32 wind adaptive | 1e-01 / 2e-01 / 3e-01; dt s2 2e-03 | 0 / 9e-07 / 6e+00; dt s11 5e-07; retries 4/7 | 0 / 9e-07 / 2e-02; dt s7 3e-07 | 0 / 0 / 0; dt = |
| Clocal d32 f32 wind fixed | 2e-02 / 1e-01 / 2e-01; dt = | 0 / 2e-07 / 1e-06; dt = | 0 / 6e-07 / 3e-06; dt = | not run |
| Clocal d32 f64 cold adaptive | not run | 0 / 0 / 0; dt =; retries 70/70 | not run | not run |
| Clocal d32 f64 cold fixed | not run | 0 / 0 / 0; dt = | not run | not run |
| Clocal d32 f64 wind adaptive | not run | 0 / 0 / 0; dt =; retries 11/11 | not run | not run |
| Clocal d32 f64 wind fixed | not run | 0 / 0 / 0; dt = | not run | not run |
| FV d32 f32 cold adaptive | 0 / 0 / 8e-07; dt s13 8e-08 | (no PP-WENO) |  |  |
| FV d32 f32 cold fixed | 0 / 0 / 0; dt = | (no PP-WENO) |  |  |
| FV d32 f32 wind adaptive | 0 / 5e-07 / 7e-07; dt s8 1e-07 | (no PP-WENO) |  |  |
| FV d32 f32 wind fixed | 0 / 6e-07 / 2e-06; dt = | (no PP-WENO) |  |  |
| FV d32 f64 cold adaptive | 0 / 0 / 0; dt = | (no PP-WENO) |  |  |
| FV d32 f64 cold fixed | 0 / 0 / 0; dt = | (no PP-WENO) |  |  |
| FV d32 f64 wind adaptive | 0 / 0 / 0; dt = | (no PP-WENO) |  |  |
| FV d32 f64 wind fixed | 0 / 0 / 0; dt = | (no PP-WENO) |  |  |
| A d64 f32 wind adaptive | 3e-02 / 9e-02 / 2e-01; dt s2 4e-04 | not run | not run | 0 / 0 / 0; dt = |
| B d64 f32 wind adaptive | 2e-02 / 1e-01 / 2e-01; dt s2 1e-03 | not run | 1e-03 / 1e-02 / 9e-03; dt s5 2e-06 | 0 / 0 / 0; dt = |
| C d64 f32 wind adaptive | 5e-02 / 2e-01 / 2e-01; dt s2 6e-03 | not run | 0 / 1e-06 / 1e-02; dt s10 9e-08 | 0 / 0 / 0; dt = |
| Clocal d64 f32 wind adaptive | 5e-02 / 2e-01 / 2e-01; dt s2 6e-03 | not run | 0 / 1e-06 / 2e-02; dt s10 9e-08 | 0 / 0 / 0; dt = |
| FV d64 f32 wind adaptive | 0 / 4e-07 / 8e-07; dt s10 1e-07 | (no PP-WENO) |  |  |

## 6. Not run, and caveats

- Native backend: not run (Pallas interpret mode everywhere; the bisection needed no native run).
- float64: A ran pp1, pp0 and pp1m (pp1m bit-identical: U2 does not act in A, U3 does not exist in float64); B, C,
  Clocal ran pp0 only, FV all four (CPU time: ~10 min per FD run). float32 pp1r fixed: A only; B, C, Clocal pp1r
  ran adaptive (wind; B and C also cold).
- D=64 ran wind-on adaptive float32 only: pp1 for all, pp1m for B, C, Clocal, pp1r for A, B, C, Clocal; no pp0.
- Retry and floor counts come from harness hooks; no FV run hit the hard floor (0 cells on both sides) and no
  production-setting (pp1) run retried a step.
- B pp0 cold fixed: no fixed dt (main's adaptive run collapsed to dt = 0 after its NaN). The PP-off cold fixed runs
  of A, C, Clocal use the tiny dt of a collapsing adaptive run and advance only ~1e-5 code units.
- PP off is not a production setting: the cold runs reach NaN (A f32, B f32 and f64) or many retries on both sides;
  equal NaN cells count as equal.
- The harness stops each run after N steps, so the library prints its "stopped before t_end" warning: expected.
