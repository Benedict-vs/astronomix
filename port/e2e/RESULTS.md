# E1 results: main vs port, end-to-end through the production driver (CPU, 2026-12-22)

How to rerun: `README.md`. This version replaces the first one after the independent review
(`/export/scratch/bschuber/port_tools/review_e1/REVIEW.md`): the tables come from the same raw data, compared strictly
(section 2), the text is corrected, and the gaps the review named were closed with new runs where the CPU allows it.

**Result in one paragraph.** With three named upstream changes (U1, U2, U3, section 3) reverted in the port process,
the port is bit-identical to main in every one-device pair that was run, for models A, B, C (both cluster kernels), C
with cooling and FV-A, on the paths listed in section 4.3. That includes the wind onset limit in a case where it
binds, and the driver's own loop with frames, TO_DISK segments and checkpoints. On four CPU devices main and port
agree to rounding (float64). Two processes of the same source are bit-identical on the CPU, so bit-identity is the
right yardstick here. What this does not show is in section 8; most important, main and the port have not been
compared with compiled GPU kernels.

Since `b0e979ec` the port has a fourth named difference, U4, which is ours and not upstream's: the FUV gas columns
count the cells of the box only. It acts in B and Ccool. The runs of B and Ccool in sections 5.1 to 7 were made before
it, with main's column in the port; section 5.5 has the pairs with it. There, "pp1r" is U1-U4 reverted.

Raw data (scratch, not backed up), each run with its states, `steps.json`, diag log, driver log and `meta.json`:

| folder below `/export/scratch/bschuber/port_tools/` | what | port commit |
|---|---|---|
| `e1/{prep,runs,bisect}` | the first matrix (sections 6 and 7) | `68b778bb` |
| `review_e1/{runs,neg,prodloop,prodshard,onset}` | the reviewer's runs; commands in `jobs_e1.py`, `prep_jobs.py`, `shard_jobs.py`, `onset_jobs.py` | `6c0c5f0b` (and `68b778bb`) |
| `e1b/{prep,runs,onset,limits,loop,loop_control}` | the runs of sections 5.1 to 5.4; commands in `q_*.sh` | `21b19ea2` |
| `bcol/{e2e,e2e2}/runs` | the runs of section 5.5 | `2972f6cc`, `8d40918c` |

`astronomix/` is the same in `6c0c5f0b` and `21b19ea2`; `cgols.py` differs in the restart record only. The reviewer
found the default and pp1m runs of `68b778bb` and `6c0c5f0b` bit-identical for A, B, C and Clocal, so the first matrix
holds for the current head. The later runs of `e1b` record `3ba3fad2` or `f2aa291b`: harness commits on top of
`21b19ea2`, with the same `astronomix/` and `cgols.py`.

## 1. Setup

- **main** = our fork's main `3f5b3df4` (library = `e876fe23`), a `git archive` copy in
  `/export/scratch/bschuber/port_tools/e1/main_src`. Every child process checks the astronomix it imported.
- Driver: each side's own `pytests/self_gravity/cgols/cgols.py`, unmodified, its switches as in production
  (run_series_local.sh, run_fv1024_local.sh, run_horeka_ccool.sh): A = default; B = `CGOLS_COOLING=1
  CGOLS_COOLING_DT_LIMIT=0 CGOLS_COOLING_SUBCYCLES=32` (KI02 + FUV point-source heating with LOS attenuation, operator
  split); C = `CGOLS_FEEDBACK=clusters` (full-grid kernel); Clocal = `+ CGOLS_CLUSTER_KERNEL=local
  CGOLS_CLUSTER_OVERLAP=sum`; Ccool = Clocal + B's cooling with `CGOLS_COOLING_PALLAS=1 CGOLS_FUV_CLUSTERS=central
  CGOLS_FUV_KS_A=2.5e-4`; FV = `CGOLS_SOLVER=fv` (VL2 + HLLC + PLM + FOFC, SIMPLE_SOURCE external gravity, hard
  floor). In-situ IC. No checkpoints, frames or emission maps except in section 5.4.
- CPU only (`JAX_PLATFORMS=cpu`, jax 0.10.1). **Backend: the driver's PALLAS backend in interpret mode**
  (`CGOLS_PALLAS_INTERPRET=1`), except the two native cases of section 5.2.
- Grid D=32 (32x32x64 cells): 50 steps, states compared after steps 1, 10, 50. D=64: 20 steps, steps 1, 10, 20
  (wind-on adaptive, float32 only).
- Starts: **cold** = the driver's t=0 IC (equal bit for bit on both sides in every run); the cold adaptive runs cross
  the wind onset at 5 Myr near step 11, the cold fixed runs stay in the quiet phase. The onset time-step limit is
  computed in all of them but **binds in none of the FD runs** of the matrix; it binds in the FV cold adaptive runs at
  D=32 (step 10, dt 0.0449 instead of 0.0629). FD: section 5.2. **wind** = main's driver run to 6 Myr (t = 0.6136 code
  units, wind on since 5 Myr; for B the disc is cold and dense: 8168 cells with P/rho < 0.01, rho up to 207), injected
  as the same array on both sides.
- Modes: **adaptive** (the library's own dt chain); **fixed** (the driver's bench switch, no step retry; dt = half the
  smallest dt of main's adaptive run of the same case, which is tiny where that run collapses, see section 7).
- Variants: **pp1** = driver default (`CGOLS_PP_WENO=1`); **pp0** = `CGOLS_PP_WENO=0`; **pp1m** = pp1 with our main's
  `mass_free_modes` patched into the port process; **own** = the same rule through the port's switch
  `CGOLS_PP_SHEAR=own`; **pp1r** = U1, U2 and U3 reverted in the port process; **pp0plain** = pp0 with main's clock on
  the port. FV has no PP-WENO; its pp1r is main's clock alone.
- The harness replaces the driver's loop by exactly N steps (and in pp1r / pp0plain the library's loop by a plain `t +
  dt` loop), so the adaptive while loop, the end-time clamp, snapshots and TO_DISK are tested by section 5.4 only.
- Retries = evolve attempts - 1, floor cells = cells under the density floor before the FV per-step hard floor
  (harness hooks).

## 2. How pairs are compared

`compare.py` calls a pair **bit-identical** only if every variable of every dumped state is equal byte for byte, the
dumps and the number of steps are the same (and the requested one), and clock, dt, attempts and floor cells are equal
at every step. NaN cells on one side, different NaN cells, short runs, missing variables, another dtype or shape and
empty (all-NaN, all-zero) states are named; `pytests/port/test_e2e_compare.py` has a case for each. Numbers are `max
|a - b| / max |a|` of the worst variable (a = main) over the cells that are finite on both sides, after step 1 / 10 /
N.

What the strict comparison changed in the table of the first version (same raw data):

- **A f32 pp0 cold adaptive**: the NaN cells at step 50 differ (1214 on main, 603 on the port, 670 on one side only).
  The first version said "NaN both".
- **Three B pp0 rows end in states that are NaN in every cell on both sides** and are no agreement at step 50: f32
  cold and f64 cold (NaN from step 11, before the wind onset) and f64 wind (NaN from step 44). What they show is steps
  1 and 10 and the equal dt chain up to there.
- **Float32 rows that were "0; dt ="** without the plain clock have equal fields and equal dt, but the clock differs
  in the last place (U3) from step 3 to 9 on: the cold fixed runs of A, C, Clocal (pp0, pp1m) and FV, and C pp0 wind
  fixed. They are not bit-identical runs.
- Rows whose run advances less than 0.1 Myr are marked "tiny steps".
- Every other entry is unchanged, and no entry that was called identical in a pp1r, float64 or plain-clock pair
  changed, apart from the two float64 B rows above.

## 3. The named upstream changes (every difference found is attributed to one of them)

| id | upstream change | what it does | effect here |
|---|---|---|---|
| U1 | `4d597c6f` (2026-11-11, "Carry over the uncommitted working tree of main"): `mass_free_modes(config)` in `_finite_difference/_interface_fluxes/_weno_positivity.py` | PP-WENO, ideal-gas hydro: the shear characteristic fields are split with the common speed max(abs(v_n)+c) instead of their own max(abs(v_n)) (more shear dissipation; closes a positivity hole) | every FD case with the driver default: 4e-3 to 1e-1 of a variable's maximum after one step, 5e-2 to 5e-1 after 50 steps, dt from step 2 (4e-4 to 6e-3); same size in float64 and at D=64. The port's switch `CGOLS_PP_SHEAR=own` turns it off |
| U2 | `4d597c6f`, same file: `face_scaling(..., neighbour_shift)`, inflow state `owner - neighbour_shift` (native) / `inflow_base` (Pallas `positivity_preserving_flux_local`) | the PP limiter's inflow state carries the neighbour's shift | inert on the port as it is (all shifts are zero under U1). Active with main's shear rule (pp1m, own), where the limiter acts: B and Ccool (cold disc, 1e-3 after step 1), C and Clocal (from step ~13-17, after the clusters steepen the flow): up to 9e-2 at step 50 |
| U3 | `d35d087f` + `0d16ecac` ("Single precision: ... a compensated clock"): `_time_loop.integrate` | float32 runs carry a Kahan-compensated clock; main's clock is the plain sum `t + dt` | float32 only: the clock differs by 1 ulp after a few steps; the time-dependent sources then differ at rounding: 1e-7 to 4e-6 after 50 steps in stable runs. Amplified where the flow is sensitive: B fixed pp0 6e-3, PP-off adaptive runs (retry counts differ, O(1) at step 50). float64: no effect (plain sum on both) |

One more difference is our own (`port/PORT_SPEC.md` D4; reverted by `run_short.py --fuv-column main`):

| id | our change | what it does | effect here |
|---|---|---|---|
| U4 | `b0e979ec`: `gas_column_ghost_cells`, `_gas_column` in `_modules/_cooling/_cooling.py` | the gas columns of the FUV field (disk term, slab attenuation) hold the cells of the box only; main summed the ghost cells of the padded grid too | B and Ccool only: section 5.5 |

Inherited upstream numerics that showed **no** effect in these runs: ghost-layer counts (4 FD, 2 FV on both sides), FV
wave speeds / HLLC (FV float64 bit-identical), the SSPRK difference form (LSRK4 is used), the masked ghost fills
(`0c434c18`), the upstream FD estimator.

## 4. Classification

(a) = bit-identical; (b) = rounding (float32: at most 4e-6 after 50 steps unless the run is unstable); (c) = larger,
cause named. A cause is **measured** if reverting it gives bit-identity in that very case, and **inferred** if it
rests on the other cases.

### 4.1 By model

| case | pp1 (driver default) | pp0 | pp1m, own | pp1r | FV |
|---|---|---|---|---|---|
| A (FD, central wind) | (c) U1 | f64 (a). f32: cold fixed (a) but for the clock; cold adaptive (a) at step 10, then dies (NaN cells differ); wind (b) already at step 10 (8e-7 adaptive, 2e-7 fixed), O(1) at step 50 adaptive | f64 (a); f32 (b) U3 | (a) | |
| B (FD + cooling + FUV) | (c) U1 | f64 (a) at steps 1 and 10; at 50 only the fixed runs count (adaptive: all NaN on both sides). f32 (b), amplified | (c) U2 (+U3) | (a) | |
| C (clusters, full kernel) | (c) U1 | f64 (a). f32 (b), O(1) at step 50 adaptive | (c) U2 (+U3) | (a) | |
| Clocal (local-box kernel) | (c) U1 | f64 (a). f32 (b), O(1) at step 50 adaptive | (c) U2 (+U3) | (a) | |
| Ccool (C with cooling, as in production) | (c) U1 | not run | (c) U2 (+U3) | (a) | |
| FV-A (VL2, SIMPLE_SOURCE) | | | | | f64 (a); f32 (b) U3 |

### 4.2 Where the cause U3 is measured and where it is inferred

Pairs of float32 runs with a residual after U1 and U2 are out of the way:

| case (float32) | cause U3 | evidence |
|---|---|---|
| pp0 adaptive: A, C, Clocal cold and wind, B wind | **measured** | with main's clock on the port bit-identical over 50 steps, equal retries (A 6 and 1, C 9 and 152, Clocal 6 and 4, B 17), in A cold also the same NaN cells (section 5.1; A and B wind first in `e1/bisect`) |
| pp0 fixed: B wind | **measured** | the same (`e1/bisect`) |
| pp0 fixed: A, C, Clocal | inferred | not run with the plain clock |
| pp0 adaptive: B cold | measured to step 10 only | with the plain clock the clock difference at step 9 is gone and the whole step record is equal, but the final state is NaN in every cell on both sides |
| pp1m: A (all four), B, C and Ccool wind, B and C cold, Clocal wind, adaptive | **measured** (U3 for A, U2 + U3 for the others) | their pp1r runs are bit-identical (Ccool cold: pp1 and pp1r only) |
| pp1m: B, C, Clocal fixed, Clocal cold adaptive | inferred | no pp1r run |
| FV adaptive, cold and wind, D=32 | **measured** | bit-identical with the plain clock |
| FV fixed, and FV at D=64 | inferred | not run with the plain clock |

### 4.3 What the evidence covers

**No open difference and no sign of a port mistake in the paths these runs exercise.** Those paths are:

- the FD step (Pallas kernels interpreted on the CPU; native in two runs) and the VL2 step, adaptive and with a fixed
  dt, at D=32 and D=64 on one device (two steps at D=256);
- the central wind with its step-start time, the cluster schedule with both kernels, the wind onset limit (section
  5.2);
- the operator-split cooling with FUV heating and LOS attenuation in B and in C with cooling (Pallas cooling, central
  FUV source);
- the step retry, with PP off only: the port halves the same steps in A float64 (6 retries), C and Clocal float64 (70
  cold, 11 wind) and in the float32 plain-clock pairs (A 6 and 1, B 17, C 9 and 152, Clocal 6 and 4). The larger
  counts of B float64 (258, 78) are not evidence: most of them are attempts at a state that is already NaN. No run
  with PP on retried a step;
- the driver's own loop, frames with emission maps, TO_DISK segments, checkpoints and the final state file (section
  5.4), at D=32 in float64, also on four CPU devices (there equal to rounding, not to the bit).

Only the bit-identical variants (pp1r, float64, plain clock) carry this. A "(b)" entry alone does not exclude an error
of its own size: the reviewer's test with the wind energy multiplied by 1 + 1e-6 gave differences of 4e-7 to 1e-6.

**The comparison detects mistakes** (deliberate errors in a copy of the port, otherwise pp1r; after step 1 / 10 / 50
unless noted; first four: reviewer, `review_e1/neg`):

| mistake | run | result |
|---|---|---|
| wind schedule read at t + dt | A wind | 3e-2 / 2e-2 / 1e-2 |
| wind energy x (1 + 1e-6) | A wind; FV wind | 4e-7 / 1e-6 / 1e-6; 5e-7 / 7e-7 / 1e-6 |
| cooling and FUV time at the start of the step instead of its middle | B wind | 1e-2 / 1e-2 / 7e-2 |
| onset limit removed | A wind, A cold at D=32 | **not detected**: the limit does not bind there |
| onset limit removed (switch `CGOLS_WIND_DT_LIMIT=0` on the port) | the FD cases of section 5.2; FV cold at D=32 | detected at the onset step (4e+0, 2e-1, 5e+0; FV 1e+0 after step 10) |

## 5. New runs after the review (port `21b19ea2`, D=32 and 50 steps unless noted)

### 5.1 Controls and the switch CGOLS_PP_SHEAR=own

| case | pp1 (driver default) | pp0, plain clock | pp1m (main's shear rule) | own (CGOLS_PP_SHEAR=own) | pp1r (U1-U3 reverted; FV: plain clock) | pp1r, onset limit off on the port (negative control) | main against main (control) | port against port (control) |
|---|---|---|---|---|---|---|---|---|
| A d32 f32 cold adaptive | - | bit-identical (50 steps); retries 6/6; the same 1214 cells NaN | - | - | - | - | - | - |
| A d32 f32 wind adaptive | 6e-02 / 1e-01 / 2e-01; 50 steps, dt s2 6e-03 | bit-identical (50 steps); retries 1/1 | 0 / 4e-07 / 9e-07; 50 steps, dt s16 9e-08 | 0 / 4e-07 / 9e-07; 50 steps, dt s16 9e-08 | bit-identical (50 steps) | - | bit-identical (50 steps) | bit-identical (50 steps) |
| B d32 f32 cold adaptive | - | EMPTY: 0 / 0 / all cells NaN on both sides; 50 steps, dt =; retries 258/258 (30/30 before dt fails) | - | - | - | - | - | - |
| B d32 f32 wind adaptive | 3e-02 / 2e-01 / 5e-01; 50 steps, dt s2 4e-03 | - | 1e-03 / 6e-03 / 9e-02; 50 steps, dt s3 8e-08 | 1e-03 / 6e-03 / 9e-02; 50 steps, dt s3 8e-08 | bit-identical (50 steps) | - | bit-identical (50 steps) | bit-identical (50 steps) |
| C d32 f32 cold adaptive | - | bit-identical (50 steps); retries 9/9 | - | - | - | - | - | - |
| C d32 f32 wind adaptive | 1e-01 / 2e-01 / 3e-01; 50 steps, dt s2 2e-03 | bit-identical (50 steps); retries 152/152 | 0 / 8e-07 / 2e-02; 50 steps, dt s4 2e-07 | 0 / 8e-07 / 2e-02; 50 steps, dt s4 2e-07 | bit-identical (50 steps) | - | bit-identical (50 steps) | bit-identical (50 steps) |
| Clocal d32 f32 cold adaptive | - | bit-identical (50 steps); retries 6/6 | - | - | - | - | - | - |
| Clocal d32 f32 wind adaptive | 1e-01 / 2e-01 / 3e-01; 50 steps, dt s2 2e-03 | bit-identical (50 steps); retries 4/4 | 0 / 9e-07 / 2e-02; 50 steps, dt s7 3e-07 | 0 / 9e-07 / 2e-02; 50 steps, dt s7 3e-07 | bit-identical (50 steps) | - | bit-identical (50 steps) | bit-identical (50 steps) |
| Ccool d32 f32 cold adaptive | 2e-02 / 9e-02 / 4e-01; 50 steps, dt s2 4e-03 | - | - | - | bit-identical (50 steps) | - | - | - |
| Ccool d32 f32 wind adaptive | 2e-02 / 3e-01 / 5e-01; 50 steps, dt s2 4e-03 | - | 2e-03 / 2e-02 / 9e-02; 50 steps, dt s3 9e-04 | 2e-03 / 2e-02 / 9e-02; 50 steps, dt s3 9e-04 | bit-identical (50 steps) | - | bit-identical (50 steps) | bit-identical (50 steps) |
| FV d32 f32 cold adaptive | 0 / 0 / 8e-07; 50 steps, dt s13 8e-08 | - | - | - | bit-identical (50 steps) | 0 / 1e+00 / 8e-02; 50 steps, dt s10 4e-01 | - | - |
| FV d32 f32 wind adaptive | 0 / 5e-07 / 7e-07; 50 steps, dt s8 1e-07 | - | - | - | bit-identical (50 steps) | - | bit-identical (50 steps) | bit-identical (50 steps) |

- **Controls:** two processes of main, and two of the port, are bit-identical in all six models. Main's 6 Myr start
  states and main's runs of this section also equal those of the first matrix, made hours earlier in other processes.
  So on this CPU any difference between main and port is a difference of the code. On a GPU this must be measured
  again (`README.md`).
- **own = pp1m:** the port's switch and the monkeypatch give bit-identical runs for A, B, C, Clocal and Ccool
  (compared with each other, all dumps and the whole step record; the reviewer found the same for the first four).
- **The first matrix holds for the current head:** the 20 runs of main and of the port that exist in both sets (pp1,
  pp1m, pp1r, FV) are bit-identical between `e1/runs` (port `68b778bb`) and `e1b/runs` (port `21b19ea2`).

Main's side of the pp0 rows is the run of the first matrix.

### 5.2 The wind onset limit in the FD scheme

The limit (`CGOLSWindConfig.timestep_limit`) must bind on production grids (B512 went NaN without it) but binds in
none of the FD runs of the matrix. Main's two limits on the driver's IC just after the onset (`run_short.py --mode
limits`; ratio = onset limit / CFL step, below 1 = binds):

| D | A | B | C (16 clusters) | FV-A |
|---|---|---|---|---|
| 32 | 1.77 | 1.76 | 2.03 | 0.79 |
| 64 | 2.49 | 2.44 | 2.15 | 1.11 |
| 128 | 2.21 | 2.15 | 2.85 | 0.99 |
| 192 | 0.92 | | | |
| 256 | **0.27** | **0.26** | 1.58 | 0.12 |

Below D of about 190 the injection sphere holds only dense disk gas; from there on it reaches the thin gas above the
disk. The IC is only a guide, because the quiet phase changes the density in the sphere. In main's production run A256
the onset step was 2.9e-3 against a CFL step of 5.0e-3 before it (`cgols_logs/cgols_diag_A256.log`), so the limit very
likely acts there, for one step. In the wind-on runs of section 5.1 it stays at least 1.5 times above the CFL step (B,
Ccool). Three cheaper configurations bind on the CPU, through driver switches only:

| pair | result | onset limit binds at steps (main; port) |
|---|---|---|
| A256_onset_native_nolimit | 4e+00 / 2e+00; 2 steps, dt s1 3e+00; tiny steps: 2e-03 in all | 1; none |
| A256_onset_native_pp1 | 3e-02 / 5e-02; 2 steps, dt s2 4e-04; tiny steps: 2e-03 in all | 1; 1 |
| A256_onset_native_pp1r | bit-identical (2 steps); tiny steps: 2e-03 in all | 1; 1 |
| A64sharp_native_cold_pp1r | bit-identical (45 steps) | none; none |
| A64sharp_onset_nolimit | 5e+00 / 4e-01; 5 steps, dt s1 6e+00 | 1; none |
| A64sharp_onset_pp1 | 9e-03 / 8e-02; 5 steps, dt s2 6e-04 | 1; 1 |
| A64sharp_onset_pp1r | bit-identical (5 steps) | 1; 1 |
| A64sharp_pp1r | bit-identical (8 steps) | none; none |
| C32halo_cold_nolimit | 0 / 2e-01; 40 steps, dt s12 1e+00; retries 0/1 | 12; none |
| C32halo_cold_pp1 | 2e-02 / 3e-01; 40 steps, dt s2 5e-04 | 12; 12 |
| C32halo_cold_pp1r | bit-identical (40 steps) | 12; 12 |

- `C32halo_cold`: clusters up to 2 kpc above the disk (`CGOLS_CLUSTER_VERTICAL=uniform CGOLS_CLUSTER_ZMAX_PC=2000`),
  D=32 from t=0. The limit binds at step 12, the onset step: dt 0.0105 instead of 0.0497. This is the cluster branch
  of the limit.
- `A64sharp_onset`: the central sphere at D=64 without the smoothing of the IC (`CGOLS_SMOOTHING_SIGMA=0`), started
  from the IC just after the onset. It binds at step 1: dt 0.0031 instead of 0.0201. Started before the onset instead,
  the sphere fills up within a step and the limit no longer binds (`A64sharp`, 8 steps, and `A64sharp_native_cold`, 45
  steps from t=0 with the native backend: both bit-identical, neither binds).
- `A256_onset_native`: the production IC at D=256, started just after the onset, two steps, native backend (Pallas
  interpret mode is too slow at this size). The limit binds at step 1: dt 0.00132 instead of 0.00482.
- (i) In all three the limit binds at the same steps on both sides and pp1r is bit-identical; the recorded CFL
  estimates and onset limits are equal at every step, too. (ii) The negative control, the port with the limit off,
  **is detected** at the onset step in all three. In `C32halo_cold` it also needs a step retry that main does not
  need.

Not covered on the CPU: the onset at D=256 from t=0 (106 quiet steps first). It is step 3 of the GPU list in
`README.md`.

### 5.3 C with cooling

Ccool is now a regular model of `matrix.py`. Wind adaptive: section 5.1. Cold adaptive (through the onset): the same
table. The reviewer's float32 run from model C's start state agrees (`review_e1/runs/Ccool_*`). All C runs here have
16 clusters; the production runs with 1000 and 8000 are not covered (section 8).

### 5.4 The driver's own loop

Cold start to 6 Myr, D=32, float64 (the clock is the plain sum on both sides), U1 and U2 reverted for FD, no loop
hooks: the adaptive while loop with the end-time clamp, 4 TO_DISK segments, a checkpoint per segment, 5 frames with
emission maps. Every array of every `.npz` / `.npy` file and every [diag] line is compared (`matrix.py loop`,
`compare.py --tree`). First run by the reviewer (`review_e1/prodloop`, `prodshard`; the strict tree comparison
confirms it), repeated here with the same result.

| model | steps | one device | four CPU devices, split (1, 2, 2, 1), final state |
|---|---|---|---|
| A | 16 | bit-identical (107 arrays) | 3.0e-15 |
| B | 16 | bit-identical (107 arrays) | 2.7e-11 |
| Ccool | 16 | bit-identical (115 arrays, cluster schedule included) | 3.5e-11 |
| FV | 13 | bit-identical (105 arrays) | 6.4e-15 |

- Four devices: the difference is reproducible, not noise between processes. Two processes of main, and two of the
  port, are bit-identical there, too (A and B, `loop_control/`). It is smaller than what main itself changes between
  one and four devices (A 8.5e-13, B 6.1e-11). The cause was not bisected.
- The checkpoints themselves are not compared (the two formats differ); the port's restarts are tested against its own
  uninterrupted runs only.
- At 6 Myr, D=32, the X-ray maps of the `cgols` band are zero everywhere in B and Ccool (no gas hot enough yet), so
  for these two the X-ray agreement rests on the faint AtomDB bands; A and FV have non-zero maps in every band.

### 5.5 U4: the FUV gas column

What it is: main's column counts the edge cell of every (x, y) column once more per ghost layer and side, so its FUV
field is too high outside the disk. Size at t = 0 with four layers (review of the chemistry's column; table in
PORT_SPEC D4): the field up to 11.5 % (D=32), 5.6 % (D=64), 1.4 % (D=256) in a quarter of the box area; within 4 kpc of
the axis the disk term at most 1.0e-3, 4.9e-4, 1.2e-4; the heating of the box 7.9e-4, 4.3e-4, 5.3e-5.

Pairs at D=32, 50 steps, float32, wind-on start, adaptive (port `2972f6cc`; start states of `e1b/prep`):

| case | pp1 (driver default) | pp1r (U1-U4 reverted) | u4 (U1-U3 reverted, U4 not) |
|---|---|---|---|
| B d32 f32 wind adaptive | 3e-02 / 2e-01 / 5e-01; 50 steps, dt s2 4e-03 | bit-identical (50 steps) | 6e-04 / 1e-03 / 8e-02; 50 steps, dt s3 8e-08 |
| Ccool d32 f32 wind adaptive | 2e-02 / 3e-01 / 5e-01; 50 steps, dt s2 4e-03 | bit-identical (50 steps) | 6e-04 / 3e-04 / 1e-03; 50 steps, dt s3 7e-06 |

- With U4 reverted as well the port is still main, bit for bit.
- U4 alone changes only the pressure in the first step, by up to 6e-4 of its maximum (at R = 2.7 kpc in the disk plane
  in B). In B the largest difference at step 50 (29 Myr) is 8e-2, in one velocity component beside the disk at R = 1.5
  kpc; the density differs by up to 2e-2, by more than 1e-3 in 178 of 65536 cells, all within R = 2.1 kpc, and by
  6e-12 in the median cell. The gas mass of the box agrees to 6e-7 and its thermal energy to 3e-5. The error of main's
  field is smallest there (at most 1e-3), so this is the flow amplifying a small change, as it does with U2 (9e-2 in the
  same case).
- **Run again with the sums in a fixed order** (port `8d40918c`, `bcol/e2e2/runs`; PORT_SPEC D14: the gas columns and
  the optical-depth table no longer use `jnp.sum`; `revert_fuv_column.py` puts main's sums back as well). pp1r: B and
  Ccool bit-identical to main over 50 steps, as before. u4: B 6e-04 / 4e-03 / 8e-02, dt from s3 8e-08; Ccool 6e-04 /
  3e-04 / 1e-03, dt from s3 7e-06. In the table only B at step 10 moved (it was 1e-03); the numbers of the
  bullet above are from `2972f6cc` (B at step 50 now: density 2.6e-2, 159 cells above 1e-3, box mass 7e-6). The two u4
  runs of B, which differ in the order of the sums only (rounding), are 1.4e-2 of the largest velocity and 9.9e-3 of
  the largest density apart at step 50; those of Ccool 2.1e-3 and 1.9e-5. So this flow amplifies rounding to that size.
- Tested with a perturbed run of main (review of the late changes, 3(g):
  `/export/scratch/bschuber/port_tools/review_late/REVIEW.md`):
  main's own B run (D=32, float32, 50 steps) with the start pressure times (1 + 1e-6 noise) differs from the unperturbed
  one by 8.3e-2 in v, in the same cell, and by 2.4e-2 in rho, with 147 cells above 1e-3; U4 gives 8.5e-2, and 2.2e-2 with
  178 cells. To 73 Myr at D=32 the mass and energy fluxes through the 5 and 8 kpc planes, the box mass and the thermal
  energy shift by at most 6e-4 with U4 and 8e-4 with the noise. So the effect of U4 is that of any small perturbation.
  Not tested: a strong cool outflow at production resolution.

## 6. Bisection runs of the first matrix (D=32, float32, `e1/bisect/`)

| run | result |
|---|---|
| A wind adaptive, pp1m + plain clock (both sides) | (a) 50 steps |
| B wind adaptive, pp1m + plain clock | 1e-3 / 5e-3 / 9e-2: localized (304 cells > 1e-4 relative in density, dense disc cells, symmetric about the midplane) |
| B wind adaptive, pp1m + main's limiter (no neighbour shift) + plain clock | (a) 50 steps: the B residual is U2 |
| C wind adaptive, pp1m + plain clock | (a) to step 10, dt from step 17 (8.6e-3), 2e-2 at 50 |
| C wind adaptive, pp1m + no neighbour shift + plain clock | (a) 50 steps: the C residual is U2 |
| Clocal wind adaptive, pp1m + plain clock | as C (U2) |
| FV wind adaptive, plain clock | (a) 50 steps: the FV float32 difference is U3 (the only FV case run with the plain clock in this matrix) |
| A wind adaptive, pp0 + plain clock | (a) 50 steps, retries 1/1 (the only pp0 case of A with the plain clock in this matrix) |
| B wind adaptive, pp0 + plain clock | (a) 50 steps, retries 17/17 |
| B wind fixed, pp0 + plain clock | (a) 50 steps: the 6e-3 of the float32 pp0 fixed run is U3 alone |
| B wind adaptive, port only: model A (no cooling) from B's start vs port B | pressure differs by 3e2 x after one step: cooling and heating act strongly in the compared steps |

## 7. The first matrix, compared strictly

Generated by `python port/e2e/summary.py --root /export/scratch/bschuber/port_tools/e1 --dims 32 64`. How to read a
cell: section 2 and the docstring of `summary.py`. "clock differs, fields 0": every field is equal byte for byte, the
float32 clock is not (U3). "-": not run.

| case | pp1 (driver default) | pp0 (PP off) | pp1m (main's shear rule) | pp1r (U1-U3 reverted; FV: plain clock) |
|---|---|---|---|---|
| A d32 f32 cold adaptive | 2e-02 / 1e-01 / 5e-02; 50 steps, dt s2 5e-04 | 0 / 0 / 3e+13 (NaN CELLS DIFFER: 1214 main, 603 port, 670 on one side only); 50 steps, dt s18 7e-08; retries 6/6 | 0 / 0 / 1e-06; 50 steps, dt s21 1e-07 | bit-identical (50 steps) |
| A d32 f32 cold fixed | 5e-03 / 2e-02 / 6e-02; 50 steps, dt = but t from s7 | 0 / 0 / clock differs, fields 0; 50 steps, dt = but t from s7; tiny steps: 8e-07 in all | 0 / 0 / clock differs, fields 0; 50 steps, dt = but t from s7 | bit-identical (50 steps) |
| A d32 f32 wind adaptive | 6e-02 / 1e-01 / 2e-01; 50 steps, dt s2 6e-03 | 0 / 8e-07 / 7e-01; 50 steps, dt s6 8e-08; retries 1/0 | 0 / 4e-07 / 9e-07; 50 steps, dt s16 9e-08 | bit-identical (50 steps) |
| A d32 f32 wind fixed | 2e-02 / 7e-02 / 1e-01; 50 steps, dt = but t from s3 | 0 / 2e-07 / 2e-06; 50 steps, dt = but t from s3 | 0 / 5e-07 / 4e-06; 50 steps, dt = but t from s3 | bit-identical (50 steps) |
| A d32 f64 cold adaptive | 2e-02 / 1e-01 / 5e-02; 50 steps, dt s2 5e-04 | bit-identical (50 steps); retries 6/6 | bit-identical (50 steps) | - |
| A d32 f64 cold fixed | 5e-03 / 2e-02 / 6e-02; 50 steps, dt = | bit-identical (50 steps); tiny steps: 8e-07 in all | bit-identical (50 steps) | - |
| A d32 f64 wind adaptive | 6e-02 / 1e-01 / 2e-01; 50 steps, dt s2 6e-03 | bit-identical (50 steps) | bit-identical (50 steps) | - |
| A d32 f64 wind fixed | 2e-02 / 7e-02 / 1e-01; 50 steps, dt = | bit-identical (50 steps) | bit-identical (50 steps) | - |
| B d32 f32 cold adaptive | 2e-02 / 9e-02 / 4e-01; 50 steps, dt s2 4e-03 | 0 / clock differs, fields 0 / all cells NaN on both sides; 50 steps, dt = but t from s9; retries 258/258 (30/30 before dt fails) | 0 / 7e-03 / 7e-02; 50 steps, dt s6 7e-08 | bit-identical (50 steps) |
| B d32 f32 cold fixed | 9e-03 / 5e-02 / 1e-01; 50 steps, dt = but t from s7 | FAILED: main: no steps.json (run failed? see e1/runs/B_d32_f32_pp0_cold_fixed/main/run.log) | 0 / 2e-03 / 1e-02; 50 steps, dt = but t from s7 | - |
| B d32 f32 wind adaptive | 3e-02 / 2e-01 / 5e-01; 50 steps, dt s2 4e-03 | 0 / 0 / 7e-01; 50 steps, dt s15 5e-06; retries 17/33 | 1e-03 / 6e-03 / 9e-02; 50 steps, dt s3 8e-08 | bit-identical (50 steps) |
| B d32 f32 wind fixed | 1e-02 / 6e-02 / 1e-01; 50 steps, dt = but t from s18 | 0 / 2e-04 / 6e-03; 50 steps, dt = but t from s3 | 2e-03 / 2e-03 / 9e-02; 50 steps, dt = but t from s18 | - |
| B d32 f64 cold adaptive | - | EMPTY: 0 / 0 / all cells NaN on both sides; 50 steps, dt =; retries 258/258 (24/24 before dt fails) | - | - |
| B d32 f64 cold fixed | - | bit-identical (50 steps); tiny steps: 2e-04 in all | - | - |
| B d32 f64 wind adaptive | - | EMPTY: 0 / 0 / all cells NaN on both sides; 50 steps, dt =; retries 78/78 (42/42 before dt fails) | - | - |
| B d32 f64 wind fixed | - | bit-identical (50 steps); tiny steps: 1e-03 in all | - | - |
| C d32 f32 cold adaptive | 2e-02 / 1e-01 / 2e-01; 50 steps, dt s2 5e-04 | 0 / clock differs, fields 0 / 1e+00; 50 steps, dt s22 4e-07; retries 9/14 | 0 / 0 / 3e-02; 50 steps, dt s13 3e-07 | bit-identical (50 steps) |
| C d32 f32 cold fixed | 4e-03 / 2e-02 / 6e-02; 50 steps, dt = but t from s7 | 0 / 0 / clock differs, fields 0; 50 steps, dt = but t from s7; tiny steps: 5e-03 in all | 0 / 0 / clock differs, fields 0; 50 steps, dt = but t from s7 | - |
| C d32 f32 wind adaptive | 1e-01 / 2e-01 / 3e-01; 50 steps, dt s2 2e-03 | 0 / 5e-07 / 5e+00; 50 steps, dt s10 2e-07; retries 152/6 | 0 / 8e-07 / 2e-02; 50 steps, dt s4 2e-07 | bit-identical (50 steps) |
| C d32 f32 wind fixed | 2e-02 / 1e-01 / 2e-01; 50 steps, dt = but t from s4 | 0 / clock differs, fields 0 / clock differs, fields 0; 50 steps, dt = but t from s3; tiny steps: 1e-05 in all | 0 / 6e-07 / 3e-06; 50 steps, dt = but t from s4 | - |
| C d32 f64 cold adaptive | - | bit-identical (50 steps); retries 70/70 | - | - |
| C d32 f64 cold fixed | - | bit-identical (50 steps); tiny steps: 1e-05 in all | - | - |
| C d32 f64 wind adaptive | - | bit-identical (50 steps); retries 11/11 | - | - |
| C d32 f64 wind fixed | - | bit-identical (50 steps); tiny steps: 5e-03 in all | - | - |
| Clocal d32 f32 cold adaptive | 2e-02 / 1e-01 / 2e-01; 50 steps, dt s2 5e-04 | 0 / clock differs, fields 0 / 1e+00; 50 steps, dt s22 9e-08; retries 6/15 | 0 / 0 / 3e-02; 50 steps, dt s13 3e-07 | - |
| Clocal d32 f32 cold fixed | 4e-03 / 2e-02 / 6e-02; 50 steps, dt = but t from s7 | 0 / clock differs, fields 0 / clock differs, fields 0; 50 steps, dt = but t from s7; tiny steps: 1e-02 in all | 0 / 0 / clock differs, fields 0; 50 steps, dt = but t from s7 | - |
| Clocal d32 f32 wind adaptive | 1e-01 / 2e-01 / 3e-01; 50 steps, dt s2 2e-03 | 0 / 9e-07 / 6e+00; 50 steps, dt s11 5e-07; retries 4/7 | 0 / 9e-07 / 2e-02; 50 steps, dt s7 3e-07 | bit-identical (50 steps) |
| Clocal d32 f32 wind fixed | 2e-02 / 1e-01 / 2e-01; 50 steps, dt = but t from s3 | 0 / 2e-07 / 1e-06; 50 steps, dt = but t from s3 | 0 / 6e-07 / 3e-06; 50 steps, dt = but t from s3 | - |
| Clocal d32 f64 cold adaptive | - | bit-identical (50 steps); retries 70/70 | - | - |
| Clocal d32 f64 cold fixed | - | bit-identical (50 steps); tiny steps: 1e-05 in all | - | - |
| Clocal d32 f64 wind adaptive | - | bit-identical (50 steps); retries 11/11 | - | - |
| Clocal d32 f64 wind fixed | - | bit-identical (50 steps); tiny steps: 5e-03 in all | - | - |
| FV d32 f32 cold adaptive | 0 / 0 / 8e-07; 50 steps, dt s13 8e-08 | - | - | - |
| FV d32 f32 cold fixed | 0 / 0 / clock differs, fields 0; 50 steps, dt = but t from s7 | - | - | - |
| FV d32 f32 wind adaptive | 0 / 5e-07 / 7e-07; 50 steps, dt s8 1e-07 | - | - | - |
| FV d32 f32 wind fixed | 0 / 6e-07 / 2e-06; 50 steps, dt = but t from s3 | - | - | - |
| FV d32 f64 cold adaptive | bit-identical (50 steps) | - | - | - |
| FV d32 f64 cold fixed | bit-identical (50 steps) | - | - | - |
| FV d32 f64 wind adaptive | bit-identical (50 steps) | - | - | - |
| FV d32 f64 wind fixed | bit-identical (50 steps) | - | - | - |
| A d64 f32 wind adaptive | 3e-02 / 9e-02 / 2e-01; 20 steps, dt s2 4e-04 | - | - | bit-identical (20 steps) |
| B d64 f32 wind adaptive | 2e-02 / 1e-01 / 2e-01; 20 steps, dt s2 1e-03 | - | 1e-03 / 1e-02 / 9e-03; 20 steps, dt s5 2e-06 | bit-identical (20 steps) |
| C d64 f32 wind adaptive | 5e-02 / 2e-01 / 2e-01; 20 steps, dt s2 6e-03 | - | 0 / 1e-06 / 1e-02; 20 steps, dt s10 9e-08 | bit-identical (20 steps) |
| Clocal d64 f32 wind adaptive | 5e-02 / 2e-01 / 2e-01; 20 steps, dt s2 6e-03 | - | 0 / 1e-06 / 2e-02; 20 steps, dt s10 9e-08 | bit-identical (20 steps) |
| FV d64 f32 wind adaptive | 0 / 4e-07 / 8e-07; 20 steps, dt s10 1e-07 | - | - | - |

Notes on this table:

- **Tiny steps.** The fixed dt is half the smallest dt of main's adaptive run, and with PP off that run collapses. The
  pp0 fixed runs of A cold, B cold and wind (float64), C (all four) and Clocal (all but float32 wind) therefore
  advance only 8e-7 to 1e-2 code units in 50 steps and say little about the evolution.
- **B f32 pp0 cold fixed: FAILED** is the harness: main's adaptive run gave no usable dt, so the run was never made.
- float64 with PP on was run for A and FV only in this matrix (cost: about 10 min per run); for B and Ccool see
  section 5.4.
- D=64 ran wind-on adaptive float32 only.
- No FV run hit the hard floor (0 cells on both sides).
- PP off is not a production setting.

## 8. What this test does not show

| not shown here | what else on the branch covers it |
|---|---|
| main against port with **compiled GPU kernels** | nothing yet: the GPU list of `README.md` is this test and has not been run. The port alone runs compiled (`port_smoke.sh` on one H200, gpu-marked tests, the golden comparisons on a GPU of `port/gpu_diag`), which shows that it works and matches single golden steps, not that whole runs equal main's |
| **D > 64** | two native steps of A at D=256 (section 5.2); otherwise nothing yet. GPU list (D=128, 256), then the full runs of PORT_SPEC L2 |
| the **40-45 Myr ramp-down** of the wind, and any time after about 11 Myr (A, C) or 28 Myr (B) | nothing yet end to end. `test_cgols_wind_golden.py` checks the source at four times of a schedule without a ramp-down. The full runs of PORT_SPEC L2 (75 Myr) pass through it |
| **N = 1000 and 8000 clusters** | nothing yet end to end (all C runs here have 16). The cluster kernels have golden and mesh tests with a few clusters (`test_cgols_wind_golden.py`, `test_cgols_wind.py`). On HoreKa `run_horeka_c2048_pretest.sh` has a benchmark step with N=1000 |
| **multi-process C and FV** | nothing yet: the smoke `mp2*` runs two processes of model A only. Planned on HoreKa: `run_horeka_c2048_pretest.sh` (C) and `run_horeka_fv_multinode_smoke.sh` (FV) |
| four devices with compiled kernels | nothing yet against main; on the CPU section 5.4. The smoke `sharded4*`, `FV_sharded4` compare the port with itself |
| restarts against main | impossible across the two checkpoint formats. Port against itself: smoke `*_restart*`, `test_sharded_restart.py`; planned: `run_horeka_restart_determinism.sh` |
| the native backend in general | A only (section 5.2). Production runs Pallas; native = Pallas has unit tests, with a known exception where the dual-energy switch is active (`port/NATIVE_PALLAS_DUAL_ENERGY.md`) |
| the cooling time-step limit (`CGOLS_COOLING_DT_LIMIT=1`), the CIE curve | golden unit tests (`test_cooling_port.py`) |
| chemistry, PPM | `test_chemistry_port.py`, smoke `chem*`; `test_vl2_ppm.py`, smoke `FV_ppm*` |
| step retries with PP on | never triggered in any run |

The harness stops each run after N steps, so the library prints its "stopped before t_end" warning: expected.
