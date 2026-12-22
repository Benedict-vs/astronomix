# PORT_SPEC: our astronomix fork on Leonard's upstream API

Lead: session "upstream-port". Written 2026-12-13; v3 the same day after Benedict's answers (section 7). Status of the work: `PORT_STATUS.md` in the main checkout.

- Target base: upstream `f5639bd4` since task UP1 (merged into the port branch; before that upstream `4e18d3a`,
  branch `port-upstream`, worktree `/export/scratch/bschuber/worktrees/port_upstream`). Upstream's `0c434c18` (masked
  ghost-cell fills) and `69038f62` (TO_DISK frames, donation per segment) replace the port's F11 and F19; the golden
  default runs are stored from `f5639bd4`.
- Source ("ours"): main `7e6f28aa` in `/export/home/bschuber/astronomix` (library identical to `e876fe23`), plus
  branch `shard-block-align` (`a76cd6e2`). Merge base of the two histories: `0b40b327`.
- Inputs: `port/inventory_upstream_api.md` (S1), `port/inventory_fork_core.md` (S2, features F1-F26),
  `port/inventory_fork_physics.md` (S3), `port/inventory_cgols_usage.md` (S4). The inventories hold the line
  references; this file holds the decisions. Where they disagree, this file wins.

## 1. Principles

1. **Upstream's code stays upstream's.** We add our features in new files where possible and touch upstream files
   only at small, marked insertion points (comment `# fork:` on each). The later move to Leonard's final main must
   stay a small step.
2. **Default configurations are unchanged.** With none of our options set, the port traces the same program as
   upstream. The upstream pytest suite must keep passing after every task (483 passed, 46 skipped on CPU at the first base
   4e18d3a; the base is f5639bd4 since task UP1).
   Known exception (M2 review): the cooling rate formula is ours (the cooling term with the precomputed
   density-convention prefactor; model B and the Pallas cooling kernel depend on it), a few ulp from upstream's form.
   Runs with upstream's own cooling options (cooling on, our options at their defaults) are therefore reproduced to
   solver tolerance, not cell by cell. Single updates: explicit float64 <= 7e-13, float32 up to 3.9e-4 in single
   cells where `T + dt * rate` nearly cancels (a few ulp of the old pressure); implicit simple power law <= 7.5e-6
   (float32) / 1.6e-5 (float64); implicit piecewise curve: factors up to ~900 in 0.1-0.8 % of the cells, because
   upstream's backward Euler has several roots there (upstream alone, with the density moved by one ulp, changes as
   many cells). Whole smooth runs: float32 <= 7e-6, float64 explicit <= 1e-14, float64 implicit up to 2e-6 (of a
   variable's maximum). Tested in `pytests/port/test_cooling_port.py::test_upstream_options_keep_upstream_results`.
3. **Our production numerics are kept** where a CGOLS production run depends on them (section 2). Where upstream
   changed numerics of code we do not own (float32 clock, SSPRK difference form, ghost-layer counts, FV wave
   speeds), we take upstream's and record the effect in the comparison runs.
4. **No dead code is ported** (section 3).
5. Native JAX functions are the source of truth. `_pallas` files are not edited by hand: they are copied as
   generated or regenerated with the `pallasify` skill by the lead.
6. Old checkpoints are not expected to restart on the port. Checkpoint format = upstream's.

## 2. Decisions: where each feature lands

### D1. Integrator
`RK4_LSRK` was renamed upstream, not removed: `FDSolverConfig(time_integrator=LSRK4)`. Nothing to port in the
library. `cgols.py` sets it explicitly (the default is SSPRK54, one more register, out of memory at 512x512x1024).

### D2. Simulation time for in-stage sources
New runtime field `SimulationParams.step_start_time` (default 0.0). `_step` in `time_integration.py` sets it once at
its top (`params = prepared_params._replace(step_start_time=time)`), so the estimators, the source time-step limit,
the per-step updates, the evolve, the post-step updates and the end-of-step floor all see it. Sources that need the time (CGOLS
wind schedule, FUV heating in in-stage cooling, `_density_added_by_sources`) read it from `params`. No time
argument is threaded through the evolve functions or the 14 `explicit_sources` call sites. Every stage sees the
start-of-step time, as in ours. A step retry keeps the same start time.

### D3. Hook points in `_step` / `advance()` (the only edits to the step logic)
Order of one step after the port (new pieces marked +):
1. dt = upstream estimator.
2. + `dt = min(dt, hold(source_time_step_limit(...)))`: new file `_modules/_source_time_step_limits.py`,
   `source_time_step_limit(primitive_state, time, config, params, helper_data, registered_variables)`; contains the
   CGOLS wind limit, then the cooling-time limit; static gate `has_source_time_step_limit(config)`; not applied
   with `fixed_timestep`. `hold` is upstream's stop-gradient idiom.
3. upstream: driving limit, snapshot and end-time clamps.
4. `advance(step_size)` (inside the step retry):
   a. upstream `per_step_updates(..., current_time = time + step_size)`; + chemistry reaction as a built-in branch
      before `config.per_step_update` (D9).
   b. upstream evolve with `params.step_start_time = time`.
   c. + `post_step_updates(primitive_state, step_size, config, params, helper_data_pad, registered_variables,
      time + 0.5 * step_size)`: new file `_modules/_post_step_updates.py`; operator-split cooling, then the
      dual-energy resync `g = p / (gamma - 1)`; static gate `has_post_step_updates(config)`.
5. + chemistry clock update with the step actually taken (D9).
6. upstream end-of-step hard floor (+ species scaling, D9).

Before the loop, in `_integrate_core`: + `prepare_step_params(params, config, helper_data_pad,
registered_variables, state_shape)` (new file `time_stepping/_step_params.py`): pads the external potential once
(F5) and fills the FUV line-of-sight cache (F6). The step uses the prepared params; snapshot diagnostics keep the
unpadded ones.

### D4. Cooling
- Files: `_modules/_cooling/` = ours (`_cooling.py` without the six dead Townsend functions, keep
  `_uniform_log_bin`; `_cooling_tables.py`, `cooling_options.py`, `_cooling_tabulated.py`, `data/`); upstream's
  `_simple_mixing_cooling.py` kept. `_cooling_pallas.py`: copied as generated, then regenerated by the lead.
- `COOLING_OPERATOR_SPLIT` (production, model B): in `post_step_updates` (D3 4c), mid-step time, inside the retry.
- `COOLING_IN_RK_STAGES`: upstream's cooling branch in `explicit_sources`, gated on the placement, passing
  `helper_data`, `time=params.step_start_time`; keep upstream's reference-state subtraction. For FV this means
  in-stage cooling (upstream's behaviour; ours cooled once per step before the hydro; no production run used it).
- Cooling-time dt limit: D3 step 2. Heating tables in the explicit-cooling limit of the FD estimator (F25).
- Helper data: `cell_centers_x/y/z` when `fuv_point_source_heating`.
- Upstream's own cooling options are reproduced to solver tolerance, not cell by cell (our rate formula; see the
  known exception under principle 2).
- **Deliberate deviation from main: the FUV gas columns hold the cells of the box only** (lead's decision, 12-22; review
  of the chemistry's column, O1). The field J / J_0 that scales the heating of model B sums the gas along z twice: for
  the disk's star formation (`fuv_disk_field`, the CGOLS default) and for the slab attenuation
  (`fuv_attenuation_factor`). Main summed the ghost cells of the padded grid too; on open boundaries they repeat the edge
  cell, so the column was too large, and more so with more layers. The port has upstream's 12 layers in MHD where main
  has 4, which would have tripled the error. Now every caller of the field (operator-split cooling, cooling in the
  stages, the reaction of the chemistry) hands on `gas_column_ghost_cells(config)`, and `_gas_column` leaves these cells
  out: the field does not depend on the number of layers, and it is the one of the frames and the analysis scripts,
  which use unpadded columns. The count has no default where a column is needed: a caller that leaves it out gets a
  `ValueError` (0 for a state without ghost cells). Unaffected: the point source and its line of sight, cached or not
  (they read the geometry and a table of the analytic initial gas), the Jeans factor (local), and every run without
  ghost cells or without FUV heating (the traced program is the same).
  Size, main's rule against the port's on the initial state of model B (t = 0; `heating`: of the whole box; D = 32, 64,
  256 with 4 layers from the review, the first and the MHD row at D = 32 pinned by `test_fuv_gas_column.py`):

  | D | layers | disk term, max | total field, max | area with the disk term > 1 % too high | disk term at R < 4 kpc | heating |
  |---|---|---|---|---|---|---|
  | 32 | 4 | +15.6 % | +11.5 % | 21 % | <= 1.0e-3 | +7.9e-4 |
  | 64 | 4 | +7.7 % | +5.6 % | 24 % | <= 4.9e-4 | +4.3e-4 |
  | 256 | 4 | +1.9 % | +1.4 % | 26 % | <= 1.2e-4 | +5.3e-5 |
  | 32 | 12 (MHD) | +49 % | +36 % | 33 % | <= 3.1e-3 | +6.2e-4 |
  | 64 | 12 (MHD) | +23.7 % | +17.3 % | | | +5.7e-4 |

  Main's field is never lower, and the excess lies in the columns outside the disk (R > 4.5 to 5 kpc, a quarter of the
  box area). Main's rule is put back by `port/e2e/revert_fuv_column.py` only, a function that the tests and the
  old-vs-new harness (U4) call in their own process; no option and no driver switch leads to it. With it the cooling
  gives main's golden pressures and whole runs of B and of C with cooling main's states, bit for bit.
  The columns are added with `fixed_order_sum`, not `jnp.sum`: with a reduction the column differed from process to
  process on a GPU, and with it the cooling (D14).

### D5. CGOLS wind and clusters
- Files: `_modules/_cgols_wind/` = ours (drop the stale notes string at the end of `_cgols_wind.py`).
- Source: one branch in `explicit_sources` after the stellar wind, and in `has_explicit_sources`. This covers FD and
  every FV integrator; our "VL2 only" check goes. Time from `params.step_start_time`.
- dt limit: D3 step 2. Helper data: `r` (central sphere), `cell_centers_x/y/z` (clusters, smooth disk).
- `CLUSTER_KERNEL_LOCAL_BOX` keeps its `shard_map` over the Pallas mesh.

### D6. VL2 with a static external potential (FV-A)
Upstream forces `ATHENA_SECOND_ORDER` for VL2 and then runs the stages natively. We keep our coupling as an
explicit choice: `finalize_config` leaves `self_gravity_version=SIMPLE_SOURCE` alone for VL2 when
`external_potential and not self_gravity`. In that case the stages stay on the fused Pallas path and the source is
added after each stage as in ours: `-grad(phi)` by the second-order centred difference, once per step
(`_external_gravitational_acceleration`, into `_finite_volume/_gravity_coupling.py`), `rho a` and `rho v.a` at the
stage's initial state, added in `_finite_volume/_integrators.py` next to `_add_explicit_sources`. Every other VL2
gravity configuration behaves as upstream.
Consequence (FV1 review): with `SIMPLE_SOURCE` kept, `time_centred_energy_source=True` raises for this combination;
upstream switched it silently to `ATHENA_SECOND_ORDER`.

### D7. Boundaries
`OPEN_BOUNDARY_DIODE = 6` (F10) in `_geometry/boundaries.py`, on upstream's masked-select helpers
(`_geometry/_ghost_cells.py`); the passive-scalar ghost fill treats the diode as open.
F11 (masked-select ghost fills) is upstream's own since `0c434c18` (all boundary types, not only open), merged in
task UP1. The former known exception to principle 2 (C2 review: the port's masked open fill changed XLA's fusion, so
some default open-boundary runs differed from upstream `4e18d3a` at rounding level) is gone: the fills are now
upstream's code, and the four golden default runs are bit-identical to upstream `f5639bd4` on the CPU.

### D8. Multi-device and multi-process
- F3: cherry-pick `a76cd6e2` (written against upstream). `dc99fae5` is not applied.
- F4: `_sharded_roll_any_axis` into `_pallas_helpers.py`.
- F7: `_place_params_on_mesh` (replicate every leaf after `jnp.asarray`, shard a populated potential), used by the
  one-shot path and per TO_DISK segment.
- F8: with a sharding, helper data is built inside `jax.jit(out_shardings=...)`, `r` from broadcast 1-D axes.
  `host_helper_data` is not brought back (upstream removed it); without a sharding the upstream eager build stays.
- F9: helper-data requirements of our modules.
- F17: `parallel/rank.py` (+ exports); progress output on rank 0 only.
- F18: multi-process `latest_step` (barrier, rank-0 scan, broadcast).
- F19: TO_DISK driver: donation per segment, snapshot callable after each save and at `t_start` on a cold start
  (jitted frame function, `effects_barrier`), carry rebound after `device_put`, `gc.collect()` after each save.
  Upstream's own since `69038f62` (merged in task UP1); the port keeps only F7 per segment and the multi-axis roll
  context around the segment and the frame.
  Added by task F5: with `use_specific_snapshot_timepoints` the segments end at `params.snapshot_timepoints`. Upstream
  does not read the points in TO_DISK mode, and the flag also switches off the exact end of a segment, so that segments
  overshoot and checkpoints sit at wrong times; such a configuration now uses the points, or stops with an error unless
  there are `num_snapshots` of them, increasing strictly from `t_start` to `t_end`. `cgols.py` hands the uninterrupted
  run's segment ends to a restart: recomputed from `t_start` they are off by rounding in some segments, and the restart
  is then not bit-identical. An extended run (another `t_end` or number of snapshots) is a grid of its own.
- F20 is not needed if `import astronomix` works without Orbax (upstream guards the import in `_orbax_storage.py`);
  the C4a task checks this.
- Checkpoint tree and `LoopState` = upstream's (`driving_state`). `chemistry_clock` is added to `LoopState` only
  (not saved; every segment end is a reaction time).

### D9. Chemistry (FD only; FV waits for Lorenzo)
- Files: `_modules/_chemistry/` = ours; `setup_helpers/chemistry_setup.py` (the CO-table default path becomes a
  required argument or an env var, not another user's scratch).
- Registry: `chemistry_species_index`, `num_chemical_species`, `chemistry_species_active`; the block is the last
  one, behind the passive scalars.
- Transport (FD): split the species off first and reattach them last in `_finite_difference/_evolve_state.py`,
  using `_species_transport.py` on upstream's `advect_passive_scalars` (`passive_scalar_config.bounds`);
  `_density_added_by_sources` with `params.step_start_time`.
- Reaction: built-in branch in `per_step_updates` (before the user callable), mid-step time `current_time - 0.5 dt`
  for the radiation field, `shard_map` over the Pallas mesh on several devices, g resync. Sub-cycling:
  `LoopState.chemistry_clock`, `chemistry_dt` passed into `per_step_updates` as a keyword.
- Hard floor scales the FD species.
- Ghost layers (review of M3, F4): the species count like passive scalars in `_required_ghost_cells`, because they are
  advected by the same SSPRK3 sub-step without a boundary fill inside: 9 layers, 12 in 3D, where main has 4. With 4
  the last right-hand sides read the opposite edge of the padded array. On ghost cells the port therefore differs from
  main in the species next to the boundaries (2.5e-6 of the abundances per unit mass after three steps with inflow);
  with 4 layers forced it is main bit for bit. In the CGOLS chemistry driver (D=32, 20 Myr) this error of main stays at
  2e-10 of the hydrogen in the cells at the box faces and does not grow (without reactions; the gas is the same).
  The larger error of main on ghost cells is the radiation field per cell: its gas columns along z (disk field, slab
  attenuation) summed the ghost cells too, so the field the reaction was given was up to 11.4 % (D=32) and 5.6 % (D=64)
  too high (the disk term alone 15.6 % and 7.7 %, at D=256 1.9 %), in all columns beyond R of about 4.5 to 5 kpc, a
  quarter of the box area. The columns hold the cells of the box only, by the same function as for model B (D4),
  added in a fixed order (D14).
- FV: not our job (Benedict 12-13). `chemistry` with `FINITE_VOLUME` raises in `finalize_config`. Whether and how
  chemistry is attached to upstream's new FV schemes is decided after Lorenzo answers (possible route M3b: the same
  species block and transport in `_finite_volume/_evolve_state.py`). The species reconstruction inside the old FV
  fluxes is not ported (section 3).

### D10. Diagnostics monitor (F16)
`SimulationConfig.monitor_diagnostics`, `monitor_diagnostics_interval`; `integrate(monitor=, monitor_interval=)` in
`_time_loop.py`; the traced reductions and the host printer in a new file `time_stepping/_diagnostics_monitor.py`;
env `ASTRONOMIX_DIAG_LOG`, `ASTRONOMIX_STATUS_EVERY_PCT`. Line format unchanged (analysis scripts and watchdogs
parse it).

### D11. Analysis helpers
`analysis_helpers/emission.py` + data, copied. No solver hook.

### D12. Options
- `SimulationConfig`: `cgols_wind_config`, `chemistry_config`, `monitor_diagnostics`,
  `monitor_diagnostics_interval`. `SimulationParams`: `cgols_wind_params`, `chemistry_params`, `step_start_time`.
- Constant `OPEN_BOUNDARY_DIODE`; cooling, wind and chemistry constants live in their option modules.
- Dependencies: `jax >=0.9.2,<0.11`, `orbax-checkpoint >=0.12.0,<0.13` (done).

### D13. Known limitations inherited from our main (documented, not fixed)
- **PPM keeps the finite flux of an unphysical face state** (FV3 review, finding F1). The parabolic face state can have
  a negative density or pressure, and the first-order flux correction tests only the updated cells. A finite flux is
  returned by HLLC where density and pressure are both negative, by HLL with one of them negative and by HLLD with a
  negative pressure alone; by upstream's `HLLC_EINFELDT` never (natively, see the next entry). PLM has no such face
  state up to rounding: a face can go negative when three neighbouring cells span more than 14.7 decades in float32 (32
  in float64); see the PLM item of the next entry.
  - Smallest example (HLLC, flux correction on, dx = 1/16, dt = 6.455e-3): gas at rest in a periodic row with
    rho = p = [0.01, 0.1, 0.01, 0.01, 0.1, 1, 0.01, 0.1]. At the face between cells 2 and 3 (both 0.01, counted from 0)
    the right state is rho = p = -0.005, the mass flux is +0.0083 and no cell is flagged. The new density of cell 3 is
    0.0109, with donor cell 0.0141.
  - Kept faces with a negative pressure in 6 steps of 6144 faces on the strong states of `pytests/port/_ppm_cases.py`
    (float64): HLLC cold 15, vacuum 392; HLL cold 393, jumps 114, vacuum 164, rarefaction 88; HLLD cold 273, jumps 115,
    rarefaction 80; HLLC_EINFELDT 0; PLM 0.
  - Main's HLLC and HLL return the same fluxes for these face states. The fix (flag a face whose reconstructed density
    or pressure is not positive, natively and through `pallasify` in the kernel) changes PPM results relative to main:
    the vacuum state by 0.7 % after one step and 29 % after two (largest difference over largest value). It is left to
    the project lead. Production uses PLM (`CGOLS_FV_RECON=plm`, the default).
  - Pinned by `pytests/port/test_vl2_ppm.py::test_known_limitation_negative_ppm_face_state_keeps_its_flux`; a fix has
    to change that test.
- **PPM takes the fused Pallas kernel with HLLC only** (lead's decision, FV3 review 3). Pallas lowers `max` / `min` to
  Triton's `maxnumf` / `minnumf`, which return the operand that is a number; natively and in the interpreted kernel NaN
  propagates. At unphysical face states two places are affected: (1) the floors of the conversion to primitives turn a
  NaN density or pressure into the floor, after the failure code of the cell is computed: harmless, the cell is flagged
  on both sides; (2) the wave speeds `min(v_roe - c_roe, v - c)` of HLL, HLLD and HLLC_EINFELDT, so the compiled kernel
  would use a flux that the native stage does not have. HLLC (production) has no such difference: its contact speed
  carries the NaN of either sound speed. Main's HLL and HLLD hold the same expression (`_athena_riemann_solvers.py`),
  read, not run.
  - Decision: `_fv_stage_pallas_supported` refuses PPM with any solver but HLLC, with a warning; those stages run
    natively. PLM and donor cell keep the kernel with every solver. `cgols.py` refuses `CGOLS_FV_RECON=ppm` with
    `CGOLS_RIEMANN=hlle` at import (no runner sets it).
  - PLM is safe in practice, not by construction (review of the late changes, 2(c)). Rounding makes a face negative by
    about 6e-8 of the cell value in float32 only beyond the span above (0 of 1.6e7 random faces with 7 decades per
    side, 4613 with 8). On such a row, with Triton's rule emulated on the CPU: with HLLC both sides flag the same cells;
    with HLL as well, the flux stays finite and equal; with HLLC_EINFELDT the NaN is swallowed at stage level (256 cells
    flagged natively, none in the kernel), though a full step showed no difference above 1e-7. With the floors of the
    driver (1e-5 in p, 1e-4 in rho) it needs p > 5e9 or rho > 5e10 in code units; the sampled states (D = 32 and 64)
    have p < 6e2 and rho < 3e3. Open: a GPU check of the compiled kernel with PLM and HLL / HLLC_EINFELDT on
    production-like states (expected equal to native).
  - Measured on one H200 (`port/gpu_diag/ppm_nan_cells.py` at `9056b356`, before the fallback): the full VL2 step with
    the compiled kernel against the native step, largest difference over largest value (cells above 1e-4). "Silent":
    faces whose native flux is NaN and whose finite kernel flux enters unflagged cells.

    | state | HLLC | HLL | HLLC_EINFELDT | silent faces in cells (HLLC_EINFELDT) |
    |---|---|---|---|---|
    | test state, float64 | 5e-16 (0) | 7.8e-3 (43) | 5.6e-3 (224) | 33 in 64 |
    | smallest example, float64 | 1e-16 (0) | 5.5e-2 (128) | 5.2e-2 (256) | 64 in 128 |
    | strong cold, float64 | 2.8e-9 (0) | 0.42 (669) | 0.85 (821) | 87 in 155 |
    | strong vacuum, float64 | 5e-15 (0) | 1e-16 (0) | 0.15 (248) | 16 in 32 |
    | test state, float32 | 3e-7 (0) | 7.8e-3 (43) | 5.6e-3 (220) | 33 in 64 |
    | smallest example, float32 | 3e-8 (0) | 5.5e-2 (128) | 5.2e-2 (256) | 64 in 128 |
    | strong cold, float32 | 0.29 (64) | 0.42 (667) | 0.85 (814) | 85 in 151 |
    | strong vacuum, float32 | 0.32 (309) | 0 (0) | 0.15 (524) | 16 in 32 |

  - HLLC: no silent face and equal failure codes in every case. Rounding alone is enough to explain its two large
    float32 numbers: the native step against itself moves as far (`port/gpu_diag/ppm_float32_rounding.py`, CPU,
    float32). The runs do not show that the kernel adds nothing of its own on these two states.
    Evaluated op by op instead of compiled: 0.29 on the cold state (137 cells) and 0.29 on the vacuum (99 cells). With
    every input value moved by 1 ulp: 0.63 and 0.53. PLM does the same (0.31 and 0.20 op by op). The causes differ:
    - cold state: the Mach numbers are 4e4 (median) to 4e7, and in 1871 of 2048 cells the internal energy is below the
      float32 epsilon of the total energy, so the pressure from the total energy has no correct digit. In float64 the 1
      ulp response is 1e-8;
    - vacuum: the Mach numbers are 400 to 600 and the pressure keeps two digits, so this is not the energy. The state
      sits on switching points, and the 1 ulp response is as large in float64 (0.6), where the kernel happens to round
      alike. HLLC with the PVRS wave speeds is discontinuous between exactly mirror-symmetric colliding hypersonic
      streams: with clamped outer speeds the flux of the contact becomes the full flux of one side as soon as the
      contact speed is not exactly zero (mass flux 0 against 4.7e-7 = rho v for 1 ulp in one velocity). With HLL or
      HLLC_EINFELDT and PLM the response is 1e-5 in float32 and 3e-14 in float64; PPM's limiter at plateaus adds 0.06.
      The HLLC formula is upstream's (transcribed from AthenaPK), so this holds for PLM as well.
  - Smallest fix, open for the project lead: a face whose reconstructed density or pressure is not positive gets a NaN
    flux by a comparison (`where`) before the Riemann solver, natively and through `pallasify` in the kernel. Both
    sides then flag its cells. It is the fix of the entry above as well, would lift the restriction to HLLC, and
    changes PPM results relative to main.
- **Derivatives in float32.** The gradient through a PPM step is tested in float64. In float32 extreme states still give
  derivatives that are not finite, with PLM and on upstream as well (`_finite_volume/_discarded_faces.py`).
- Not inherited, but decided with the above: `finalize_config` rejects PPM for a barotropic gas (new combination of the
  port, not on main, NaN states on strong problems, no run needs it).

### D14. The same result in every process on a GPU
**Finding** (12-22, one H200): with the box-only column written as slice, then `jnp.sum`, a restarted model-B run was not
bit-identical to the uninterrupted one in 2 of 3 repeats of the driver smoke (3.7e-9 to 0.13 at 6 Myr; the smaller
differences grow with the flow). Cause: XLA times two code generators for every fusion that holds a reduction and keeps
the faster one, anew in every process, and the two add in a different order (known from HoreKa job 134433).
`port/gpu_diag/gas_column_determinism.py`, 10 fresh processes with XLA's default options:

| quantity | written with | results (processes) | largest difference |
|---|---|---|---|
| gas column, float32 | slice + `jnp.sum` | 2 (9 + 1) | 2.0e-7 |
| pressure after one cooling update | the same | 2 (6 + 4) | 3.2e-8 |
| a short driver run | the same | 2 (7 + 3) | 2.0e-10 |
| gas column | main's sum over the whole axis | 2 (9 + 1) | 2.0e-7 |
| cooling, short driver run | the same | 1 (10) | 0 |
| gas column | mask, whole minus ghosts, matrix product | 2 | 2.0e-7 |
| all of these | halves added elementwise, a loop over z, `jnp.cumsum` | 1 (10) | 0 |
| optical-depth table of the driver | `jnp.mean` | 2 (9 + 1) | not recorded |
| everything | any form, `--xla_gpu_autotune_level=0` | 1 (3) | 0 |

Main's column is no exception: its cooling only came out the same in this sample.

**Fix.** `_cooling.fixed_order_sum` adds the two halves of the axis elementwise until one element is left; the program
holds no reduction, so nothing is chosen. It serves the gas column (disk term, slab factor, chemistry) and the two sums
of `build_fuv_los_tau_table`, which a restarted leg builds again. Chosen over the loop (one small kernel per z layer) and
`jnp.cumsum` (writes the whole field) for its cost, a temporary of half a scalar field. On a mesh split along z (no run
does that) it gathers nothing. On the CPU the column moves by 2e-7, the golden pressures by up to 4.0e-7 (float32) and
5e-16 (float64), exp(-tau) by 1.1e-7. Checked by `test_fuv_gas_column.py` (no reduction in the compiled cooling; on a GPU
two fresh processes).

**The setting.** `_xla_reproducible.sh` sets `--xla_gpu_autotune_level=0` unless the caller sets a level; `_site_env.sh`
(every cluster runner, as before) and the local runners `run_series_local.sh`, `run_bseries_local.sh`,
`run_chemistry_local.sh` and `port_smoke.sh` on a GPU source it. Cost: at most 1 % per step (512^3, 4 x H100, HoreKa job
134545). It is not XLA's optimisation level, whose level 0 faults on a GPU (`port/gpu_diag/xla_level0_fault.py`).

**The other sums that feed back** (from the traced programs of A, B, B with MHD, C with both kernels, the smooth
limit, C with cooling, FV and the chemistry). With XLA's default options each of them can differ between processes;
all are covered by the setting. None of them is rewritten.

| where | what | measured with default options | proposal |
|---|---|---|---|
| `_cgols_wind.py:134`, `:890` | volume of the central sphere (source, onset limit): A, B, FV, chemistry | the same: model A in 6 of 6 launches (H100, job 134545), model B with main's column in 6 of 6 (H200 smoke) | leave: a sum over the whole grid, split over the devices |
| `_cgols_wind.py:383` | volume per cluster, full-grid kernel | differs: 5 states in 8 launches (H100, job 134433) | leave: production runs use the local box |
| `_cgols_wind.py:518` | volume per cluster, local box | the same in 6 of 6 launches (job 134545) | `fixed_order_sum` over the small cubes would be cheap |
| `_cgols_wind.py:320` | sum of the rates of the clusters | as `:518` with it | `fixed_order_sum` would be cheap |
| `_cgols_wind.py:412`; `:212`, `:216`, `:227` | union overlap; smooth limit | not measured | leave: no production run |
| `_species_transport.py:165`, `:169`, `:208`, `:223`, `:238` | atoms and charge per cell, over 16 species (float64) | three restarts bit-identical in one smoke (H200) | leave: halves would cost 8 fields of memory |
| `_chemistry.py:613`, `:637` | particles per cell, over the species | the same smoke | leave, as above. The reaction itself is a Warp kernel, not compiled by XLA |
| `cgols.py` `_build_ic_fields` (`integral`), `_gaussian_smooth_3d` (kernel sum, convolution) | initial state | differs: 4.4e-7 at t = 0 in 1 of 6 launches of model A (H200, D=64), the same in 10 of 10 others | leave: a restart does not build it |

Not fed back: the total mass of the [diag] line (`_diagnostics_monitor.py:159`), which differs between launches, and the
sums of frames and emission maps. Maxima and minima (time step, limits) do not depend on the order. Upstream's code adds
no sum to the step of these models.

## 3. Not ported

| Item | Reason | Consequence |
|---|---|---|
| `_finite_volume/_sharding.py` and its hooks (F26) | never activated | none |
| Old FV solver pieces: split-FV fixes (F23, F24), FV NaN backstop, species reconstruction inside the FV fluxes | Leonard replaced the old FV solver upstream (new: RK2_SSP, MUSCL_HANCOCK, VL2); Lorenzo's branch `lorenzo/feature/multi-gpu-sharding` still builds on the old one | chemistry with FV raises on the port until Lorenzo decides; the old FV stays in the tagged old main and in his fork |
| `HLLC_EINFELDT`, step-start flux correction (branch `fv-cooling-hllce`) | never on main; no FV + cooling run planned | branch kept; port on demand |
| `host_helper_data` | removed upstream | file-IC runs build helper data as upstream |
| Townsend functions, `per_step_specific_floor`, cosmic rays, old forcing, `ASTRONOMIX_STEP_DEBUG`, emulator-only FV paths | dead or removed upstream and unused by CGOLS | none |
| Optional Orbax import in `__init__` (F20) | upstream already guards the import | check in C4a |

## 4. Tasks

Rules for every implementer (also in each brief):
- Work only in your worktree `/export/scratch/bschuber/worktrees/port_<task>` (branch `port/<task>`). Read ours from
  `/export/home/bschuber/astronomix` (never edit it). Run with `PYTHONPATH=<your worktree>:/export/scratch/bschuber/port_tools/pytest_site`.
- CPU only: `JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=`, `nice -n 10 taskset -c <your core range>`. No GPU jobs, no
  ssh, no HoreKa, no installs into the `astro` environment. Never `pkill -f`, never `rm -rf`.
- Do not edit `_pallas` files by hand. Mark every edit to an upstream file with a `# fork:` comment.
- End with one commit on your branch (trailer: the model you run as). Do not push.
- Report: what changed (files), test commands and their results, anything that differs from this spec, open points.
- Full upstream suite: `python -m pytest -p no:cacheprovider -q` (17 min on 32 cores); run it before the commit.

Phase 2, core. Tasks in one batch touch disjoint files.

| Task | Scope (decision) | Main files | Acceptance |
|---|---|---|---|
| C0 | Two-process Orbax round trip on upstream's API (pin test) | new `pytests/parallel/` script + test | 2 CPU processes (gloo): TO_DISK run vs restart from the middle checkpoint give the same final state bit for bit; single-process sharded variant in the suite |
| C1 | Skeleton: D2, D3 (hook files with empty bodies), D12 options (copy the three option modules), `LoopState.chemistry_clock` | `time_integration.py`, `simulation_config.py`, `simulation_params.py`, new hook files | upstream suite passes; golden test: 3 small default runs (FD hydro, FD MHD, VL2) bit-identical to `4e18d3a`; a probe sees `step_start_time` = loop time, also after a step retry |
| C2 | D7 boundaries | `boundaries.py`, `_passive_scalars.py`, constant + export | diode clamps the normal velocity only; masked fills bit-identical to the old fills on all boundary types; HLO of a sharded open fill has no all-gather (`sharded-collectives-hlo-audit` recipe) |
| C3 | D8 F3 + F4 | `_pallas_helpers.py`, `pytests/hydrodynamics/test_untiled_shards.py` | cherry-pick clean; its test passes; roll over two split axes equals `jnp.roll` bit for bit on 4 CPU devices |
| C4a | D8 F17, F18, F20 check | `parallel/rank.py`, `_progress_bar.py`, `_orbax_storage.py` | 2-process test: both ranks get the same `latest_step`; output only on rank 0; `import astronomix` with Orbax hidden |
| C4b | D8 F7, F19; D3 `prepare_step_params` with F5 | `time_integration.py`, new `_step_params.py` | potential keeps its sharding (no replicated copy); TO_DISK calls the callable once per segment + once at a cold start, in the order save -> callable; C0 still bit-identical; donated state not reused |
| C4c | D8 F8, F9 structure | `simulation_helper_data.py` | sharded build equals the eager build to 8 ulp; no `(N,N,N,3)` meshgrid when only `r` is needed |
| C5 | D10 monitor | `_time_loop.py`, new `_diagnostics_monitor.py`, `time_integration.py` (pass-through) | `pytests/hydrodynamics/diagnostics_interval.py` ported and passing; line format equals ours on a Sod run; no `argmax` in the HLO |
| UP1 | Merge of upstream f5639bd4 (12-21): upstream's masked ghost fills and TO_DISK driver replace the port's F11 and F19; HLLC_EINFELDT comes with it | `boundaries.py`, `_passive_scalars.py`, `time_integration.py` | port bit-identical to f5639bd4 on the golden default runs (CPU); the port's TO_DISK and diode tests pass on upstream's code |
| FV1 | D6 | `_integrators.py`, `_gravity_coupling.py`, `finalize_config` | one VL2 step with `SIMPLE_SOURCE` equals ours to rounding (golden state from main); Pallas stage is used (interpret mode) |
| FV2 | F15: fused VL2 Pallas stage on a device mesh with ghost cells (upstream falls back to native there). In scope by Benedict's decision of 12-13: no run may fall back to the slow native stages. Kernel changes go through the `pallasify` workflow, not hand edits | `_stage_pallas.py`, `_pallas_helpers.py` | interpret mode on 4 CPU devices: sharded equals one device to rounding for splits (1,2,2,1) and (1,4,1,1), also with `first_order_flux_correction`; global ghost cells never flagged; then `run_horeka_fv_validate.sh` and the FV two-node smoke on HoreKa |
| FV3 | F12: PPM reconstruction for the VL2 corrector (after FV2; small) | `_reconstruction.py`, `_stage.py`, `_stage_pallas.py`, `finalize_config` | PPM face values equal ours on a fixed state; native equals Pallas interpret; 3 ghost cells enforced; known limitation: D13 |

The late changes (`82456d3b`..`27c9d3cf`: native energy flux, PPM with HLLC only, box-only FUV columns, backend rule of
the tests, restart record) were reviewed on 12-22: no must-fix finding, the optional ones applied. Report:
`/export/scratch/bschuber/port_tools/review_late/REVIEW.md`.

Order: batch 2A = C0, C1, C2, C3. Batch 2B = C4a, C4b, C4c. Batch 2C = C5, FV1. FV2 runs in phase 3 (after FV1
and C3), FV3 after FV2.

Phase 3, physics.

| Task | Scope | Acceptance |
|---|---|---|
| M1 | D5 wind | `cgols_model_c_check.py` passes on the port; new pytest: central sphere injects `Mdot dt`, `Edot dt` in one FD step and one VL2 step; golden: `_cgols_wind_source` equals main's output on a fixed state |
| M2 | D4 cooling | `test_ki02_gf12_cooling.py`, `test_fuv_point_source_heating.py`, `test_cooling_solver.py`, `pytests/cooling/cie_cooling.py`; `cgols_cooling_operator_check.py` (native vs Pallas interpret vs tabulated); golden: `update_pressure_by_cooling` equals main's output; operator-split order test (cooling after the evolve, g resynced) |
| M2b (lead) | regenerate `_cooling_pallas.py` with `pallasify` | regenerated kernel equals the copied one in the operator check |
| M3 | D9 chemistry (after M1, M2) | `pytests/chemistry/` tests that need no GPU; `chemistry_multidevice.py --solver fd` on 4 CPU devices; clock test (retry-safe, flushed at segment end) |
| M3b (ON HOLD, waits for Lorenzo) | D9 chemistry on upstream's FV schemes | the FD-vs-FV two-body network test of `test_fd_species_transport.py`; `chemistry_multidevice.py --solver fv`; element totals conserved to rounding in a VL2 advection test |
| M4 | D11 emission + chemistry setup helpers (after M2) | `pytests/emission/test_emission_kernels.py` |

Phase 4, driver.

| Task | Scope | Acceptance |
|---|---|---|
| G1 | `cgols.py`, `cgols_chemistry.py` on the new API (S4 sections 2, 3, 10) | CPU smoke at D=32 with `CGOLS_PALLAS_INTERPRET=1` for A, B, C, FV; frames and checkpoints written; restart resumes |
| E1 | End-to-end short comparison harness `port/e2e/run_short.py`: same script on main and on the port, N fixed steps from 6 Myr at D=32/64 for A, B, C, FV-A; dumps the state | port vs main relative difference at rounding level (target 1e-5 in float32); every larger difference traced to a named upstream change |
| G2 | other scripts that run the solver or use private names (S4 section 7), runner scripts, cost tools that store enum integers | each script imports and its `--help` or dry path runs |

## 5. Comparison runs (phase 5)

Purpose (Benedict, 12-13): the port takes Leonard's solver, which may differ from ours for good reasons. The runs
do not have to reproduce the old numbers. They have to show that our physics is attached correctly and that the
headline numbers of each model are still the same physical picture. Agreed by Benedict 12-13. No full run starts
before everything is ported and merged (phases 2-4 done, L0 and L1 passed).

Hard rule: a port run never uses an existing run tag. Tags are `_port<name>` (frames, checkpoints, logs). A run with
`CGOLS_PP_SHEAR=own` gets a tag of its own next to the default one: `_port<name>own`.

- L0, CPU and one GPU: all module acceptance tests above, upstream suite, gpu-marked tests, and the driver smoke. Its
  chemistry cases on one free GPU (`CHEM_PYTHON` as in `run_chemistry_local.sh`; the `chem_sharded4*` cases need four):
  `CUDA_VISIBLE_DEVICES=<gpu> SMOKE_DEVICE=gpu DIM=64 SMOKE_ONLY="chem chem_restart chem_restart2 chem_step
  chem_step_restart chem_refused" pytests/self_gravity/cgols/port_smoke.sh <fresh directory>`.
  The chemistry tests are part of the gate only when they run with the chemistry environment (diffrax, gradsolve,
  warp-lang): the default python skips most of them (the skip reason names the missing packages), so a green suite
  there says nothing about the reactions. From the repository root, slow tests included:

      JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= WARP_CACHE_PATH=<scratch>/warp_cache \
          PYTHONPATH=$PWD:/export/scratch/bschuber/port_tools/pytest_site nice -n 10 taskset -c <32 free cores> \
          /export/scratch/bschuber/envs/chemenv/bin/python -m pytest -p no:cacheprovider -q -m "" \
          --basetemp=<scratch>/<fresh name> pytests/chemistry pytests/port/test_chemistry_port.py \
          pytests/port/test_chemistry_ghost_cells.py

  No test may be skipped for a missing package; the only skips left are those of a full KROME network and of the
  carbox network, which need data files (see the skip reasons).
- L1, wiring test: E1 (same short run on main and on the port, N fixed steps with the wind on). For the FD path
  Leonard changed almost nothing, so agreement at rounding level is expected; every larger difference is traced to a
  named upstream change and listed. This is the test that finds mistakes of the port.
- L2, full runs to 75 Myr on one GPU each, same switches as the reference (S4 section 8): A256, B256, C256, A512,
  B512, A512fv, chem256fuv. Run costs: take them from `pytests/self_gravity/cgols/cost/COST_TABLE.md` (Benedict:
  B256 16 min, B512 5.7 GPU-h on one H200; the 16.4 h in the old B256 console log is not the current cost).
  The B512 reference is on JARVIS only: fetch its numbers or frames before the comparison.
  Reported side by side with the reference, with the seed-to-seed scatter as the yardstick where it is measured:
  mass and energy outflow rate through the 5 kpc planes (mean over 40-75 Myr, peak); mass budget (in the box vs
  injected); axis profiles of n, T, v at 75 Myr; step count and seconds per step; floor and step-retry activity from
  the diag log; for B the cool-gas outflow rate, for chemistry the element conservation error.
  No fixed pass threshold: a difference above about 10 % or a qualitatively different flow is investigated before
  the switch; Benedict decides on the table.
- L3, HoreKa (the lead submits): `run_horeka_restart_determinism.sh` (restart bit-identical),
  `run_horeka_launch_determinism.sh`, `run_dist_sanity.sh`, two-node `run_horeka_c2048_pretest.sh` (FD model C) and
  `run_horeka_fv_multinode_smoke.sh` (FV, after FV2), `run_dev.sh`, and for the chemistry `run_horeka_chemistry.sh`:
  its 256^3 test over 2.5 Myr on 4 GPUs of the dev queue (81 s on main), which also checks the chemistry packages of
  the node (tag `_port_chem256b200x4t1`):

  ```bash
  sbatch --partition=dev-gpu-b200 --export=ALL,CGOLS_TAG_PREFIX=_port,CGOLS_DIM=256,SPLIT=1-2-2-1,CGOLS_END_FRACTION=0.03333333333333333,CGOLS_NUM_SNAPSHOTS=2,CGOLS_CHECKPOINT_EVERY=0,CGOLS_RUN_TAG=_chem256b200x4t1 run_horeka_chemistry.sh
  ```

## 6. Switch (phase 6)

After L0-L3 pass and Benedict agrees: tag the old main, merge `port-upstream` into main with the library and
upstream tests from the port and everything else (figures, cost data, analysis scripts) from main; update CLAUDE.md
(tests are a pytest suite; new config layout). Running jobs finish on their code copies.
A merge, never a rewrite of main's history: the tags `paper1-results-v*` are pinned by the paper repository and
must stay reachable. Tell session ASGARD before the switch (its export scripts need a check against the new API).

Merge procedure (from the G2 review; trial merge of the port `c9c36da4` into origin/main `16ee5301`: 85 conflicts, 33 in
`astronomix/` and 52 outside; 56 add/add, 22 content, 7 modify/delete; 17 are chemistry files). A plain merge does not
implement the rule above by itself:
- Library: after the merge, check out the port's `astronomix/` wholesale and require `git diff <port head> --
  astronomix` to be empty. A plain merge would keep main-only library files (`_finite_volume/_sharding.py`, the old
  chemistry modules, main's `setup_helpers/__init__.py`).
- Conflicting tests (3 add/add: `test_emission_kernels.py`, `test_fuv_point_source_heating.py`,
  `test_ki02_gf12_cooling.py`), `cgols.py` and the G2-adapted scripts: the port's version.
- Chemistry files: the port's version of all of them (add/add conflicts; main's are written for the old API and mostly
  set `FINITE_VOLUME`, which the port rejects with chemistry). Outside the library: `examples/chemistry_cells.py`,
  `examples/chemistry_krome_network.py`; in `pytests/chemistry/`: `chemistry_multidevice.py`,
  `krome_cgols_conditions.py` and the six `test_*.py`; in `pytests/self_gravity/cgols/`:
  `cgols_chemistry_cooling_vs_model_b.py`, `run_chemistry_local.sh`, `run_horeka_chemistry.sh`;
  `CHEMISTRY_SETUP_INSTRUCTIONS.txt`, `requirements-chemistry.txt`. The two in the library
  (`_chemistry/_species_transport.py`, `setup_helpers/chemistry_setup.py`) come with the first rule.
  `.gitmodules` and `external/carbox` stay main's (the port does not have them; the merge keeps them by itself).
- Remove with `git rm` in the merge commit: `pytests/cooling/cie_cooling.py` and
  `pytests/hydrodynamics/diagnostics_interval.py` (fork-added standalone scripts, replaced by pytest files on the
  port; the first imports `RK4_LSRK`). The other 34 superseded scripts are deleted by the merge itself.
- `.gitignore`: the port's file (it holds main's cgols block); decide on main's global `*.npy` line
  (`cgols_render.py` writes `*_hdr.npy` into the tracked figures folder).
- `README.md` auto-merges to upstream's text plus the fork's chemistry section, which describes FV chemistry the
  port lacks: read and correct it. `CLAUDE.md`: apply `port/CLAUDE_MD_CHANGES.md`.
- 398 upstream example/test figures that main still tracks are deleted by the merge (nothing of ours references
  them). The 924 cgols figures and the cost data stay.
- Untracked scripts in the main checkout that use the registry or `load_loop_checkpoint` (`cgols_mock_ifu.py`,
  `cgols_setup_render.py`, `cgols_setup_rotate.py`) need the same API check if they are committed before the switch.
- Checkpoints of the port have a sibling file `<checkpoint directory>.numerics.json`: the numerics and physics
  switches of every leg, which cgols.py compares at a restart, and the commit of its code, of which a change is only
  noted in the log. It belongs to the checkpoint directory: copy, move and archive it along (without it a restart only
  warns); `run_ckpt_archiver.sh` and `chemistry_analysis/to_jarvis.sh` do. The checkpoints of main have none.
- Re-run the trial merge against the then-current origin/main first: main may have moved.

## 7. Questions and answers (Benedict, 12-13)

- Push `port-upstream` to origin: not answered; nothing is pushed.
- FV extras: FV2 (sharded VL2 Pallas stage with ghost cells) in scope; PPM as a small follow-up (FV3);
  HLLC-Einfeldt + step-start correction stay on their branch.
- FV chemistry: wait for Lorenzo, not our job. M3b on hold.
- Model B: B256 and B512 (B512 costs 5.7 GPU-h).
- Comparison runs: section 5 as written; port and finish everything first.
