# Inventory: fork changes to the CORE / INFRASTRUCTURE of astronomix

Scope: `git diff 0b40b327 e876fe23 -- astronomix/` minus the physics modules
(`_cgols_wind/`, `_chemistry/`, `_cooling/`, `analysis_helpers/`, `setup_helpers/chemistry_setup.py`),
plus branches `fv-cooling-hllce` (71a13c89) and `shard-block-align` (a76cd6e2).
Line refs `path:line` are into our main at e876fe23 (identical to the working tree for `astronomix/`).
Upstream status refers to `/export/scratch/bschuber/worktrees/port_upstream` at 4e18d3a.
Paths are relative to `astronomix/` unless they start with `pytests/`.

## 0. Facts to keep in mind before reading the tables

* **`RK4_LSRK` is not ours.** It and the RK4_LSRK dispatch in `_finite_difference/_state_evolution/_evolve_state.py:320,382`
  are already in the ancestor 0b40b327 (`simulation_config.py:142` there). d59fa9e8 ("honor flux blending in the
  LSRK4 integrators") has no net diff left against the ancestor. The only fork delta in `_ssprk.py` is the
  `current_time` argument (F14). Upstream renamed it `LSRK4 = 12` in `FDSolverConfig.time_integrator`.
* **The fork's own finite-volume shard_map is inert.** `_finite_volume/_sharding.py` (e24f5e84, Lorenzo) needs
  `fv_sharding_context()` / `shard_axis_context()`, and nothing ever enters either one (grep over `astronomix/` and `pytests/`).
  The merge f395a5d4 says so: "The fork's finite-volume shard_map (fv_sharding_context, distributed_roll,
  all-gather Poisson solve) is not activated; its hooks that merged without conflict stay in the tree and are
  inert." The multi-GPU path we actually use is the ancestor/upstream `pallas_mesh_context` + `sharded_roll`
  (`_stencil_operations.custom_roll` -> `_pallas_helpers.sharded_roll`), and the fork extends that path (F3, F4).
* **Upstream restructured heavily.** It deleted `_iteration_level_updates.py`, `_time_integrator_sources.py`,
  `_cosmic_rays/`, `_frame_tracking/`, `_neural_net_force/`, `_cnn_mhd_corrector/`, `_turbulent_forcing/` (now
  `_turbulence_driving/`), `shock_finder/` and the split-FV eigen-iteration MHD (`_finite_volume/_magnetic_update/`). The FV
  solver is now `_finite_volume/{_integrators,_stage,_stage_pallas,_reconstruction,_timestep,...}.py`.
  Solver knobs moved into `FVSolverConfig` / `FDSolverConfig`: `time_integrator`, `reconstruction`
  (`DONOR_CELL` replaces `first_order_fallback`), `limiter`, `riemann_solver`, `first_order_flux_correction`.
  The new hooks are `_modules/_explicit_sources.explicit_sources` (in stage, **no time argument**) and
  `_modules/_per_step_updates.per_step_updates` (once per step, **before** the hydro only), which calls
  `config.per_step_update(primitive_state, dt, current_time, config, params, helper_data, registered_variables)`
  with `current_time = time + dt`.

## 1. Feature table

Hot path: FD = finite-difference step, FV = finite-volume step (VL2 or classic), loop = time-loop driver.
N/P = native / Pallas variants.

| # | Feature: what it does and why | Where (main e876fe23) | New config / params / helper / registry | Switch | Hot path | N/P | Commits | Upstream 4e18d3a |
|---|---|---|---|---|---|---|---|---|
| F1 | **Operator-split post-hydro cooling.** `_post_step_updates` applies cooling once per step, AFTER the evolve (Lie splitting as in Cholla/CGOLS), and then re-syncs the dual-energy `g = p/(γ-1)`. FD in-stage cooling and FV pre-step cooling are skipped when it is on. `_apply_cooling` dispatches `SIMPLE_MIXING_LAYER_COOLING` to its own driver. | `_modules/_iteration_level_updates.py:73-110` (`_apply_cooling`), `:113-166` (`_post_step_updates`); call `time_stepping/time_integration.py:1131-1138` (inside `advance`, so a step retry redoes it); gating `_time_integrator_sources.py:213-217`, `_iteration_level_updates.py:348-356` | `CoolingConfig.cooling_placement` (int, `COOLING_IN_RK_STAGES=0` default, `COOLING_OPERATOR_SPLIT=1`) | `cooling_config.cooling and cooling_placement==COOLING_OPERATOR_SPLIT` (CGOLS model B: `pytests/self_gravity/cgols/cgols.py:2701`) | both (loop level) | N; the cooling kernel itself has a Pallas variant (physics agent) | 60070130, 5332441a (g resync), 339c20bf (helper_data/time) | ABSENT. Upstream has no post-hydro hook: `per_step_updates` runs before the evolve and `explicit_sources` adds cooling in stage for every scheme. Needs a new post-step hook or a documented change of splitting order. |
| F2 | **Cooling and wind time-step limits.** After the CFL estimate (and after the choice of `source_term_aware_timestep`), `dt = min(dt, cgols_wind_time_step_limit(...))` and `dt = min(dt, cooling_time_step_limit(...))`, both wrapped in `stop_gradient`. They sit outside the estimators so that the native and Pallas estimators cannot give different dt. | `time_integration.py:948-984` (FV), `:1013-1051` (FD) | `CGOLSWindConfig.timestep_limit`, `CoolingConfig.cooling_timestep_limit` (bool, False) | config flags | loop | N | 5332441a, 60070130 | ABSENT. Upstream `_step` (`time_integration.py:803-865`) has only the CFL estimate and the turbulence-driving limit; it uses `hold` (identity under `differentiate_time_step`) instead of `stop_gradient`. |
| F3 | **Pallas shard block alignment (main's fix).** A shard whose ghost-padded extent is not a block multiple left its last cells unprocessed ("frozen shard edges", e.g. 1024+8 over 4 shards = 258). Each sharded axis is now padded on the right, beyond the halo, to a block multiple (`jnp.pad(mode="edge")`, unconditionally when `extent % block != 0`) and `strip_halo` cuts it off again. | `_pallas_helpers.py:1035-1057` (padding), `:1065-1083` (strip) | none | always on (multi-device mesh) | FD+FV Pallas | P | dc99fae5 | ABSENT at 4e18d3a (`_tiling_grid` raises "does not tile"). Branch `shard-block-align` a76cd6e2 implements it on the upstream API (see §7). |
| F4 | **Sharded roll over several split axes.** `sharded_roll` handled only one split axis and fell back to GSPMD (an all-to-all of the whole block per RK stage) when the spec names several mesh axes (CGOLS 2048 split (1,8,4,1)). `_sharded_roll_any_axis` does a local roll plus a ppermute of `\|shift\|` planes along the rolled axis inside a shard_map. Bitwise identical. | `_pallas_helpers.py:313-381`, call `:426` | none | automatic under `pallas_mesh_context` with >1 named axis | FD+FV (every `custom_roll`, incl. the 6th-order gravity stencil) | N (pure data movement) | f456c39e (UNVERIFIED exact commit: `-S` search finds no commit in the range, so it probably came in through a merge) | ABSENT (`sharded_roll` returns None when `len(split_positions) != 1`, upstream `_pallas_helpers.py:434`). |
| F5 | **External potential padded once before the loop.** `_integrate_core` builds `step_params` with the potential padded to the ghost-cell grid. XLA on GPU does not hoist the per-stage pad, and on a sharded grid it is an all-to-all. `_step` then uses `params = step_params`. Snapshot diagnostics keep the unpadded `params`. | `time_integration.py:858-878`, `:919` | none | `gravity_config.external_potential` | loop/FD/FV | N | f456c39e | ABSENT (upstream still pads in `_gravity` on every call). |
| F6 | **Cached FUV line-of-sight factor.** `fuv_line_of_sight_factor` is evaluated once before the loop and stored in `cooling_params.fuv_source_params.los_factor_cache`. | `time_integration.py:880-901` | `CoolingConfig.cache_fuv_geometry` (bool, False), `FUVSourceParams.los_factor_cache` (array, `zeros((0,))`) | `cooling and fuv_point_source_heating and cache_fuv_geometry and fuv_attenuation==FUV_ATTENUATION_LINE_OF_SIGHT` | loop | N | 9394f1b3 | ABSENT (no FUV upstream). |
| F7 | **Params placement on the mesh.** `_place_params_on_mesh` replicates every params leaf (`jnp.asarray` first, see §8) EXCEPT a populated `gravitational_potential` (`ndim == dimensionality and size > 1`), which gets the state's spatial sharding (68.7 GB per device at 2048²×4096 if replicated). Used both by the one-shot path and per TO_DISK segment. | `time_integration.py:235-304`, calls `:387`, `:1828` | none | `sharding is not None` | setup | N | afb24fb3 | PARTLY: upstream replicates every leaf (`time_integration.py:348-358`, `:1327-1335`) and does not shard the potential. |
| F8 | **Sharded helper-data build.** With a sharding and `host_helper_data=False` the build runs in `jax.jit(out_shardings=...)` (each device/process builds its shard). `r` from broadcast 1-D axes, no (N,N,N,3) meshgrid (~208 GB at 2048). `_field_sharding` drops the vars spec entry; `volumetric_centers` re-aliased; host path places `r` explicitly, transfers aliased fields once. Jit build ≠ eager by ~5 ulp on `r`. | `data_classes/simulation_helper_data.py:292-378` (`get_helper_data`), `:474-482`, `:511-532`, `:537-557` (`_radius_from_axes`), `:560-588` (`_field_sharding`), `:591-609`, `:612-644` (`_move_helper_data_to_device`) | none | `sharding` given; ancestor `SimulationConfig.host_helper_data` | setup | N | 7df2b911, afb24fb3 | ABSENT. Upstream deleted `host_helper_data` and `_move_helper_data_to_device`; it keeps the old `_apply_sharding` (`with_sharding_constraint` on `geometric_centers` only) and builds `r` from the meshgrid. |
| F9 | **Helper-data requirements of the fork modules**: `needs_r` for the CGOLS `CENTRAL_SPHERE` wind; `needs_cell_centers_{x,y,z}` for `CLUSTER_SPHERES` / `SMOOTH_DISK`, for `fuv_point_source_heating` and for `chemistry_config.radiation_field_per_cell`. | `simulation_helper_data.py:155-202` | (reads `cgols_wind_config.injection_geometry`, `cooling_config.fuv_point_source_heating`, `chemistry_config.radiation_field_per_cell`) | module flags | setup | - | d0ef433d, b3eb0722, 23afc36e, 339c20bf, 03bb73f1 | ABSENT (`_helper_data_requirements` exists upstream; add the branches). |
| F10 | **Diode boundary `OPEN_BOUNDARY_DIODE = 6`.** Open copy, then the boundary-normal velocity in the ghost cells is clamped against inflow (left ≤ 0, right ≥ 0), as in Schneider & Robertson 2018. Magnetic fields get the plain open copy. For `VELOCITY_ONLY` stacks the normal index is `axis-1`; an out-of-range index (the scalar-potential dummy) leaves the open copy. The 1-D variant uses `normal_index=1`. Passive scalars (and FD chemistry abundances) treat the diode like open. | `_geometry/boundaries.py:109-153` (`_diode_*`), `:299-331` (dispatch), `:415-425` (1-D); `_fluid_equations/_passive_scalars.py:991,1000`; constant `option_classes/simulation_config.py:179`; export `__init__.py` | `OPEN_BOUNDARY_DIODE` constant | `BoundarySettings1D(left/right_boundary=OPEN_BOUNDARY_DIODE)` (CGOLS z-faces) | FD+FV (every boundary fill) | N | 1339e340, 68925245, c18443e5 (scalars) | ABSENT. |
| F11 | **Open/diode ghost fills as masked selects.** `jnp.where(index_mask, edge_slab, state)` replaces `.at[ghosts].set(...)`, because GSPMD lowers that scatter on a sharded axis to an all-gather of the whole state every RK stage. Bit-identical. | `boundaries.py:66-106` (`_axis_range_mask`, `_open_left/right_boundary`) | none | always | FD+FV | N | 68925245 | ABSENT (upstream `boundaries.py:73,84` still `.at[dst].set`). |
| F12 | **PPM reconstruction for the VL2 corrector** (AthenaPK `ppm_simple.hpp`, Colella-Woodward + Colella-Sekora limiter, C2=1.25, roundoff thresholds 1e-12). Predictor stays donor cell. The stencil reaches 3 cells, so 3 ghost cells. Elementwise, so the Pallas kernel calls the same function. | `_finite_volume/_state_evolution/_van_leer_integrator.py:135-146` (constants `DONOR_CELL/PIECEWISE_LINEAR/PIECEWISE_PARABOLIC`, `STENCIL_REACH`, `PPM_SECOND_DERIVATIVE_LIMIT`), `:454-631` (`_athena_sign`, `_same_sign`, `_ppm_limited_interface_value`, `_ppm_face_values`), `:633-668`, `:1406-1417` (`_corrector_reconstruction`), `:1508-1517` (ghost check); Pallas `_van_leer_pallas.py:423-452`, `:729`; config `simulation_config.py:128`, finalize `:1567-1580`, `:1602-1607` | `PPM = 7` (limiter value) | `limiter=PPM` with `time_integrator=VL2` (CGOLS `CGOLS_FV_RECON=ppm`, default plm) | FV VL2 | N+P | b834d0f1 | ABSENT (upstream `FVSolverConfig.reconstruction` has only `DONOR_CELL`/`PIECEWISE_LINEAR`). |
| F13 | **VL2 stage sources: cell-centred external gravity (`SIMPLE_SOURCE`) + CGOLS wind.** After each stage's flux update (native or Pallas) `_add_stage_sources` adds `ρa`, `ρv·a` and `_cgols_wind_source`, evaluated at the stage's INITIAL state (predictor: W^n, dt/2; corrector: W^{n+½}, dt), wind schedule at the start-of-step time. `-∇φ` (2nd-order centred) once per step. Keeps the Pallas stages usable (Athena++ coupling needs face mass fluxes). finalize keeps `SIMPLE_SOURCE` for VL2 only without self-gravity; rejects the CGOLS wind for non-VL2 FV. | `_van_leer_integrator.py:993-1019` (`_uses_*`), `:1021-1056`, `:1059-1145` (`_add_stage_sources`), `:1530-1556`, `:1560`, `:1579-1583`, `:1602-1606`, `:1646-1650`, `:1684-1688`; `simulation_config.py:1503-1510`, `:1611-1612` | none (uses `gravity_config.self_gravity_version=SIMPLE_SOURCE`, `cgols_wind_config`) | CGOLS `CGOLS_SOLVER=fv` | FV VL2 | N+P (sources native after the kernel) | 2bedf225 | PARTLY / CONFLICTS. The hook exists: upstream `_finite_volume/_integrators.py:142-182` `_add_explicit_sources` after each VL2 stage, evaluated at the stage's initial state, the same structure. But: (a) `explicit_sources` takes no time, so the wind schedule cannot be passed; (b) `gravity_source_active` excludes VL2, and finalize forces `ATHENA_SECOND_ORDER` for VL2 (upstream `simulation_config.py:1640-1648`), so SIMPLE_SOURCE for VL2 conflicts; (c) upstream also adds cooling in stage for VL2, which ours does not. |
| F14 | **`current_time` threaded into the evolve and the sources.** `_evolve_state_fd/_fv/_vl2(..., current_time)` gets the start-of-step `time`. All FD integrators (`_ssprk4_with_ct`, `_hydro_step_rhs`, `_ssprk4_hydro`, `_lsrk4_hydro`, `_lsrk4_with_ct`) pass it to `_time_integrator_sources` at every stage (so every stage sees the start-of-step time). | `_finite_difference/_state_evolution/_evolve_state.py:96,338,397`; `_finite_difference/_time_integrators/_ssprk.py:240,501,591,826,847,900,928,1058,1076,1108,1555,1570`; `_finite_volume/_state_evolution/evolve_state.py:593,608`; `time_integration.py:1115,1126` | none | always | FD+FV | N (+FD Pallas stages call the same source) | d0ef433d, 6ea9db11 | ABSENT (no time in `explicit_sources` or `_evolve_state_*`). Needed by the CGOLS wind schedule and FUV heating (in-stage cooling `time=current_time`). |
| F15 | **Sharded VL2 Pallas with ghost cells.** Was refused on a mesh with `GHOST_CELLS`. `_pallas_call_sharded(pass_shard_layout=True)` passes per split axis `(origin, global_extent)`; the kernel updates the whole padded local block along split axes (periodic indexing), passes GLOBAL ghost cells through and never flags them in FOFC codes. Needs one mesh axis per array axis and `(N+2g) % shards == 0` (else warning + native). finalize keeps a larger user `num_ghost_cells` (2048+2·4 = 8·257). | `_van_leer_pallas.py:103-124` (`_ghost_cell_split_supported`), `:149`, `:167-...` (`shard_layout`, `cell_offsets`, `wraps`, `masks_global_ghost_cells` `:269`, `is_global_interior` `:372-384`, `:515`, `:572`, `:752-792`); `_pallas_helpers.py:885`, `:930-960`, `:1001-1016`, `:1063`; `simulation_config.py:1576-1580` | none | GHOST_CELLS + mesh; CGOLS `_fv_num_ghost_cells` (`cgols.py:1474`) | FV VL2 | P | b834d0f1, 2ce69fa0 | ABSENT (upstream `_finite_volume/_stage_pallas.py:150-155` still refuses GHOST_CELLS on a mesh). Keeping a larger ghost layer is EQUIVALENT upstream (`simulation_config.py:1965`, `max(num_ghost_cells, _required_ghost_cells)`). |
| F16 | **Diagnostics monitor.** Traced per-step hook `integrate(monitor=, monitor_interval=n)` (`lax.cond` when n>1): on-device reductions min/max ρ (+location, no argmax), min p, max p/ρ, max\|v\|, NaN flag, interior mass (dM), FD-MHD max\|B\|, min β, CT divB. `_show_diagnostics`: rank 0, in place on a TTY, throttled by `ASTRONOMIX_STATUS_EVERY_PCT` otherwise, appends to `$ASTRONOMIX_DIAG_LOG`, NaN lines always kept; replaces the progress bar (% on the diag line). | `time_integration.py:1382-1510` (`_diagnostic_monitor`), `:1525-1531`; `time_stepping/_time_loop.py:117-118,188-198`; `time_stepping/_progress_bar.py:15-180` | `SimulationConfig.monitor_diagnostics: bool = False`, `monitor_diagnostics_interval: int = 1` (`simulation_config.py:624,632`); env `ASTRONOMIX_DIAG_LOG`, `ASTRONOMIX_STATUS_EVERY_PCT` | config | loop | N | 6ea9db11, a8f5c72e, 39930f13, bd0f77a8, afb24fb3, d560fc23, c3db39d1, 935346d8 | ABSENT (upstream `integrate` has no monitor; its progress bar has no diagnostics). |
| F17 | **Rank helpers and rank-guarded host I/O.** `parallel/rank.py`: `process_index`, `process_count`, `is_primary`, `barrier(name)` (`sync_global_devices`, no-op single-process), `broadcast_from_primary` (`broadcast_one_to_all`). JAX is imported lazily (no backend before `jax.distributed.initialize`). The progress bar and diag line print on rank 0 only (`_is_primary` cached on first use, not at import). | `parallel/rank.py:1-86`, `parallel/__init__.py`; `_progress_bar.py:33-40,113,250` | new public API `astronomix.parallel.{barrier,broadcast_from_primary,is_primary,process_count,process_index}` | always | host | - | afb24fb3 | ABSENT (upstream `parallel/__init__.py` exports only `DistInfo, init_distributed`). CGOLS imports `barrier` (`cgols.py:413`). |
| F18 | **Multi-process `latest_step`.** A barrier keyed by the directory, then a scan on rank 0 only, then `broadcast_from_primary`. This makes every rank restore and number the same step. Plus a docstring "Multi-process contract": save/restore/latest_step are collectives, never rank-guard them. | `_snapshotting/_orbax_storage.py:28-42`, `:166-195` | none | always | host | - | afb24fb3 | ABSENT (upstream `_orbax_storage.py:149-159` scans on every rank). |
| F19 | **TO_DISK driver upgrades.** (a) `donate_argnums=(0,)` per segment when `donate_state`; (b) `activate_snapshot_callback` honoured: a jitted `_frame_jit` re-pads the carry and calls the user callable at t_start (cold start only) and after each segment, then `jax.effects_barrier()`; (c) the carry is rebound (not aliased) after `device_put`, so donation never leaves a dangling reference; (d) `gc.collect()` after each save to release Orbax staging buffers; (e) per-segment params go through F7; (f) `_initial_chemistry_clock` per segment. | `time_integration.py:1758-1765` (a), `:1777-1807` and `:1879-1880` (b), `:1845-1874` (c), `:1882-1886` (d), `:1828` (e), `:1670` (f) | none (docstring of `snapshot_storage_mode` updated) | `snapshot_storage_mode=TO_DISK` | host | - | 7d757ee1, 0fc2cb15, afb24fb3, f13e0d53 | ABSENT (upstream `_time_integration_to_disk` `:1238-1375` has none of (a)-(d), and its carry is `driving_state`). |
| F20 | **Optional Orbax import in `astronomix/__init__.py`.** `restart_from_latest_checkpoint` is imported in a try/except; on ImportError/AttributeError (orbax missing or incompatible with JAX 0.10) a stub raises at the point of use. | `__init__.py` (block after `time_integration` import) | none | always | import | - | 39930f13 (PPM/diode exports: b834d0f1, 1339e340) | ABSENT (upstream `__init__.py:93` imports directly). |
| F21 | **Chemistry hooks in the core.** Registry block `chemistry_species_index/num_chemical_species/chemistry_species_active`: FV registers it after the gas/MHD/tracer rows, FD as the LAST block behind the passive scalars. FD `_evolve_state_fd` splits species off FIRST, advects them as abundances per mass, optionally mixes in the source composition (`_density_added_by_sources`), fills ghosts and reattaches them. Classic FV reconstructs `n_i/ρ` and multiplies by the interface ρ. The per-step reaction (`update_chemistry`) runs in `_iteration_level_updates` with sub-cycling (`chemistry_dt`, `LoopState.chemistry_clock`), a density gate, a per-cell FUV field, an unfinished-cell count and a g resync. The density floor scales the FD species. A NaN backstop resets cells (FV thermochemistry). | registry `variable_registry/registered_variables.py:177-188,301-321,421-431`; FD `_evolve_state.py:121-174,481-511`; FV `_finite_volume/_state_evolution/reconstruction.py:66-81,160-176`; `_iteration_level_updates.py:243-257,358-547`; `time_integration.py:136-146,795-804,1067-1088,1093,1174-1255`; `_time_integrator_sources.py:66-122` | `SimulationConfig.chemistry_config: ChemistryConfig`, `SimulationParams.chemistry_params: ChemistryParams`; `LoopState.chemistry_clock: Any = None` | `chemistry_config.chemistry` | FD+FV+loop | N (reaction: diffrax / Warp kernel) | a2808305, e24f5e84, f13e0d53, 4b0c876a, f395a5d4, 0cece1d8, c18443e5, 9643ad31, 324c9be3, 03bb73f1, a0585908 | ABSENT (no chemistry upstream). Internals: physics agent. |
| F22 | **CGOLS wind hooks in the core**: FD in-stage source (`_time_integrator_sources.py:196-205`), VL2 stage source (F13), dt limit (F2), helper data (F9), the config/params structs. | see F2/F9/F13 | `SimulationConfig.cgols_wind_config: CGOLSWindConfig` (`:1165`), `SimulationParams.cgols_wind_params: CGOLSWindParams` (`simulation_params.py:150`) | `cgols_wind_config.cgols_wind` | FD+FV | N | d0ef433d, 6ea9db11, 5332441a, b3eb0722, 23afc36e, 2bedf225 | ABSENT. |
| F23 | **Classic-FV robustness (Lorenzo).** (a) `_gravity_source_presolve` sanitises non-finite cells to a floored rest cell before the Poisson FFT, so one bad cell cannot poison every cell. (b) Split-FV CFL: the wave speed is bounded by the fast speed `sqrt(c²+B²/ρ)` for MHD; NaN wave speeds are dropped from the max; the `[:-1]/[1:]` neighbour slices are removed (the state is passed as both arguments: same max, shards cleanly); final guard `dt = where(finite & >0, dt, dt_max)`. These touch the SPLIT branch only (not VL2, not UNSPLIT). | (a) `_finite_volume/_state_evolution/evolve_state.py:70-103`; (b) `_finite_volume/_timestep_estimation/_timestep_estimator.py:102-140`, `:264-302`, `:310-313` | none | (a) gravity on, classic FV; (b) `split != UNSPLIT`, non-VL2 | FV classic | N | 0355474f, e24f5e84, c7501aff | ABSENT. Upstream `_finite_volume/_timestep.py:365-410` still slices and has no NaN guard; the fast speed is in the VL2 path only (`:126-190`). `_gravity_source_presolve` is gone (gravity via `explicit_sources`). |
| F24 | **Split-FV MHD fixes.** (a) The magnetic rows are taken out of the MIDDLE (`magnetic_index.x .. +3`), not `[:-3]`, because tracers sit behind them; trailing tracer indices are shifted by -3 in the gas registry and the field is reinserted in its slot. (b) Eigen-iteration convergence measure reduced with `distributed_max` (deadlock fix under shard_map; identity otherwise), carried in the loop state so the collective is in the body, not the condition; `MHDITER` debug print. (c) `jnp.roll` -> `custom_roll` in `divergence2D/3D`, `curl2D/3D` (live under `pallas_mesh_context` via `sharded_roll`). | (a) `evolve_state.py:612-716`; (b) `_finite_volume/_magnetic_update/_magnetic_field_update.py:146-227`; (c) `_finite_volume/_magnetic_update/_vector_maths.py:41-117` | none | FV classic MHD (dimensionality > 1) | FV classic | N | e24f5e84, 2c8fd0f8, 0355474f | Target code DELETED upstream (eigen-iteration replaced by `divergence_control=INDUCTION_SOURCE`). Port only if classic-FV MHD + tracers is needed. |
| F25 | **FD timestep: T-dependent heating tables in the cooling-rate limit.** `heating_log10_T_table`, `heating_factor_table` are passed to the cooling rate inside `_apply_parabolic_and_source_limits`. | `_finite_difference/_timestep_estimation/_timestep_estimator.py:175-176` | `CoolingParams.heating_log10_T_table`, `.heating_factor_table` | cooling on | FD | N | c9e00b3d | ABSENT (cooling params upstream lack them). |
| F26 | **Inert FV shard_map module** (see §0 and §5). `distributed_roll`, `run_in_shard_map`, `all_gather/scatter_sharded_axis`, `distributed_max`, `fv_sharding_context`. Hooks: Poisson `_modules/_gravity/_poisson_solver.py:44-48,252-256,322-325,394-397`; MHD (F24b); chemistry `_iteration_level_updates.py:383,479-506`. | `_finite_volume/_sharding.py:1-267` | none | never activated | - | N | e24f5e84, 2c8fd0f8, f395a5d4 | EQUIVALENT EXISTS for the Poisson part: upstream `parallel/distributed_fft.py` + `_poisson_solver._periodic_poisson_3d_sharded`. Do not port the rest. |

## 2. Wiring map (the most important section)

### 2.1 Call graph from the loop (main e876fe23)

```
_time_loop.integrate.body                                       time_stepping/_time_loop.py:~157-203
  [snapshot due at t? -> record BEFORE the step]
  dt, state = step(t, state, snapshot_index)  == _integrate_core._step   time_integration.py:912
  t += dt; num_iterations += 1
  progress callback (only if progress_bar and not monitor_diagnostics)     :1525-1529
  monitor(t, state) every monitor_interval-th step (lax.cond)              _time_loop.py:188-198

_integrate_core (once, before the loop)                         time_integration.py:807
  step_params = params with padded external potential (F5)               :858-878
  step_params.cooling_params.fuv_source_params.los_factor_cache (F6)     :880-901

_step(time, state, snapshot_index)                              :912-1284
  params = step_params                                                   :919
  1. dt = CFL estimate (FV: source_term_aware or _cfl_time_step; FD: _cfl_time_step_fd[_hydro])
  2. dt = min(dt, cgols_wind_time_step_limit(cgols_wind_params, W, time, C_cfl, gamma, ...))   if cgols_wind and timestep_limit
  3. dt = min(dt, cooling_time_step_limit(W, config, params, rv))        if cooling and cooling_timestep_limit
  4. dt = min(dt, snapshot_timepoints[idx]-time) / min(dt, t_end-time)
  5. advance(step_size)  [inside the step_retry while_loop if PositivityConfig.step_retry; retry halves step_size]
       chemistry_dt,_ = chemistry_schedule(step_size)                    :1093
       key, forcing, W = _iteration_level_updates(W, key, forcing, step_size, ..., current_time=time+step_size,
                                                  chemistry_dt=chemistry_dt)                       :1094-1105
       W = _evolve_state_fv(W, step_size, gamma, ..., time)  |  _evolve_state_fd(..., time)       :1106-1127
       W = _post_step_updates(W, step_size, ..., time=time+0.5*step_size)  if COOLING_OPERATOR_SPLIT  :1131-1138
  6. chemistry_dt, chemistry_clock = chemistry_schedule(dt)  (dt = the step actually taken)       :1175
  7. NaN backstop (FV + chemistry + thermochemistry only): NANREPAIR print; non-finite cells -> rho_min, p_min,
     v=0, species=0, B=0 (MHD)                                                                    :1177-1255
  8. _apply_density_floor (per_step_mode == HARD_FLOOR)                                           :1258-1266
  9. STEPDBG print if $ASTRONOMIX_STEP_DEBUG                                                      :1268-1284
  return dt, LoopState(W, key, forcing, chemistry_clock)
```

### 2.2 `_iteration_level_updates` (once per step, BEFORE the evolve, inside `advance`): exact order

`_modules/_iteration_level_updates.py:261-659`. Here `current_time = time + dt` (end of step).

| order | module | condition | args / notes | ours or ancestor |
|---|---|---|---|---|
| 1 | `_wind_injection` (stellar wind) | `wind_config.stellar_wind and FINITE_VOLUME` | dt | ancestor |
| 2 | CR injection (`shock_criteria`, `inject_crs_at_strongest_shock`) | `cosmic_ray_config.diffusive_shock_acceleration` | `current_time >= start_time` | ancestor (upstream deleted) |
| 3 | `_apply_cooling` (pre-hydro, operator split) | `cooling and FINITE_VOLUME and cooling_placement == COOLING_IN_RK_STAGES` (`:348-356`) | `time = current_time - 0.5*dt` (= step midpoint), `helper_data` | OURS: gate + time; ancestor FV cooling was here already |
| 4 | chemistry reaction `update_chemistry` | `chemistry_config.chemistry` (`:362-547`) | see below | OURS |
| 4a | per-cell radiation `fuv_radiation_field(rho, p, chemistry_params.fuv_source_params, radiation_attenuation, radiation_disk_source, helper_data, current_time-0.5*dt)` | `radiation_field_per_cell`; requires a 3-D state with matching `cell_centers_x` | `:392-410` | OURS |
| 4b | dispatch | `chemistry_dt is None` -> react(dt); `chemistry_subcycle_density_threshold_cgs > 0` -> react(dt, accumulated=chemistry_dt) (dense cells take dt, the rest the clock, 0 = skip); else `lax.cond(chemistry_dt > 0, react(chemistry_dt), identity)` | `:518-530` | OURS |
| 4c | multi-device: shard_map over the `_current_pallas_mesh()` with the state spec; replicated `(dt, gamma, chemistry_params, [accumulated])`; radiation travels as an extra state row; the body rebuilds `SimulationParams(gamma, chemistry_params)` and runs with `pallas_mesh_context(None)` | `active_mesh.devices.size > 1` | `:428-478` | OURS |
| 4d | unfinished-cell print (`lax.cond(unfinished>0, debug.print)`) | `count_unfinished_cells` | `:412-426` | OURS |
| 4e | g resync `g = p/(γ-1)` | `thermochemistry and internal_energy_active` | `:532-547` | OURS |
| 5 | `_neural_net_force` | flag | `current_time` | ancestor (upstream deleted) |
| 6 | `_cnn_mhd_corrector` | flag | | ancestor (upstream deleted) |
| 7 | `fv_viscosity_update` | `config.diffusion and FINITE_VOLUME` | | ancestor |
| 8 | turbulent forcing (`_apply_ou_forcing` with (key, forcing) / `_apply_forcing` with key) | `turbulent_forcing` | key and forcing carried in LoopState | ancestor (upstream -> `_turbulence_driving`, kick after the evolve) |
| 9 | `_frame_tracking` | `frame_tracking` | | ancestor (upstream deleted) |
| 10 | HARD_FLOOR: `_apply_density_floor` (ours: also `species *= floored/rho` for FD chemistry, `:243-257`), then the pressure floor `max(p, p_min[, rho*min_specific_pressure])` | `per_step_mode == POSITIVITY_HARD_FLOOR` | `per_step_specific_floor` is ancestor (upstream deleted it; CGOLS does not use it) | mixed |

### 2.3 Inside the evolve: FD (`_evolve_state_fd`, `_finite_difference/_state_evolution/_evolve_state.py`)

1. **Chemistry species split off FIRST** (`:121-174`): `species = W[chem_idx:]`, registry trimmed;
   `advect_chemical_species(species, W, dt, config, rv, reference_abundances=chemistry_params.source_abundances)`;
   if `source_composition == SOURCE_COMPOSITION_FIXED and not uniform_composition`:
   `source_density = _density_added_by_sources(W, dt, ..., current_time)` (stellar wind + CGOLS wind density
   increment over the whole step at the start-of-step time; FD only; raises if `source_abundances is None`).
2. Passive scalars split off and advected (ancestor, `:186-232`).
3. Dual-energy g split off and advected (ancestor, `:248-288`).
4. RK integrator (`RK4_LSRK` -> `_lsrk4_*`, else `_ssprk4_*`, ancestor dispatch `:320,382`) with `current_time`. **Per RK
   stage**, `_time_integrator_sources(conserved, density_fluxes, drho, stage_dt, gamma, ..., current_time)` returns
   (`_modules/_time_integrator_sources.py:126-...`), in this order:
   a. FD primitive conversion (MHD or hydro) of the stage's conserved state;
   b. `+= _wind_ei3D_source(...)` if `stellar_wind` (ancestor);
   c. `+= _cgols_wind_source(cgols_wind_params, conserved, dt, current_time, ...)` if `cgols_wind` (OURS, `:196-205`);
   d. cooling: `primitive = update_pressure_by_cooling(primitive, ..., dt, grid_spacing, helper_data, time=current_time)`,
      `+= U(cooled) - U` if `cooling and cooling_placement == COOLING_IN_RK_STAGES` (OURS: gate + helper_data/time);
   e. `+= _fd_gravity_source(primitive_after_cooling, density_fluxes, drho, dt, ...)` if gravity (ancestor; it reads
      the COOLED primitive);
   f. viscosity / conduction / ... (ancestor).
   Call sites: `_ssprk.py:491` (`_ssprk4_with_ct`), `:816` (`_hydro_step_rhs`), `:1048` (`_lsrk4_hydro`), `:1545,1560` (`_lsrk4_with_ct`).
   The time is the start-of-step `time` in every stage (not the stage time).
5. Boundary fill (GHOST_CELLS), g resync and reattach, shock history, scalar ghost fill and reattach (ancestor).
6. **Species reattach LAST** (`:481-511`): `mix_source_composition(abundances, rho_new, source_density, source_abundances, chemistry_config)`
   if `source_density` is set; `_fill_scalar_ghost_cells(abundances)` (GHOST_CELLS; diode = open);
   `species_from_abundances(abundances, rho_new)` appended at the end.

### 2.4 Inside the evolve: FV

* **VL2** (`_van_leer_integrator._evolve_state_vl2`, `:1475-...`; dispatched from `evolve_state.py:600-609` with `current_time`):
  ghost-count check -> ghost update -> cleaning speed and damping -> `acceleration = -∇φ_ext` once (SIMPLE_SOURCE) ->
  predictor (Pallas or native, donor cell, dt/2) -> `add_stage_sources(W½, W^n, 0.5dt)` -> ghost update ->
  corrector (PLM/PPM/donor, dt, base U^n) -> `add_stage_sources(W^{n+1}, W½, dt)` -> (ancestor) end-of-step handling.
  `_add_stage_sources` order: U(new) `+= dt_s·ρ_stage·a` per axis, `E += dt_s·Σ ρ_stage v_stage·a`, then
  `+= _cgols_wind_source(cgols_wind_params, U(W_stage), dt_s, current_time, ...)`, then back to primitives.
  Athena++ gravity (`ATHENA_SECOND_ORDER`) still runs in-stage, natively only.
* **Classic FV** (split/unsplit): `_gravity_source_presolve` (sanitised, F23a) computes the gravity source from the
  pre-hydro state through `_time_integrator_sources` FV branch, and adds it after the hydro (ancestor scheme);
  call sites `evolve_state.py:273,296,341,531`. MHD gas/field separation F24a. No CGOLS wind (finalize rejects it).
* FV cooling: pre-hydro in `_iteration_level_updates` (IN_RK_STAGES) or post-hydro (`_post_step_updates`), never in stage.

### 2.5 After the evolve (inside `advance`)

`_post_step_updates` (`_iteration_level_updates.py:113-166`): `_apply_cooling(W, step_size, ..., time=time+0.5*step_size)`,
then `g = p/(γ-1)` if dual energy. Solver-agnostic (FD and FV identical). Jitted with static config/rv.

### 2.6 dt limits from sources

Only F2 (wind onset limit, cooling-time limit), applied after the estimator in `_step`. The FD estimator's
cooling-rate limit (ancestor `_apply_parabolic_and_source_limits`) additionally sees the heating tables (F25).
Chemistry has no dt limit in the core (the sub-cycling clock is separate).

### 2.7 State carried between steps

| carried | where | notes |
|---|---|---|
| `LoopState.key` | PRNG key for the turbulent forcing | ancestor; upstream -> `driving_state` |
| `LoopState.forcing` | OU forcing field | ancestor; upstream deleted |
| `LoopState.chemistry_clock` | hydro time since the last reaction (scalar) or `None` | OURS; reset to 0 at every `time_integration` call and TO_DISK segment, flushed on the last step (`time+dt >= t_end*(1-1e-12)`); NOT checkpointed (segment boundaries are reaction times) |
| CGOLS cluster schedule | none in the carry: the wind source is a pure function of `(params.cgols_wind_params, time)` | physics agent to confirm |
| padded potential, LOS cache | `step_params` closure constants | rebuilt per `_integrate_core` call |

### 2.8 Port mapping onto the upstream hooks

| our piece | upstream hook | gap |
|---|---|---|
| FD in-stage CGOLS wind (2.3 4c) | `explicit_sources` | needs `current_time` (start of step) |
| FD in-stage cooling (4d) | `explicit_sources` (already has cooling) | needs helper_data/time (FUV), `cooling_placement` gate; upstream `update_pressure_by_cooling` lacks those args |
| VL2 stage sources (F13) | `_integrators._add_explicit_sources` | time; SIMPLE_SOURCE for VL2 is blocked by `gravity_source_active` and finalize; cooling must stay OUT of the stages for FV to match ours |
| pre-hydro per-step modules (2.2: FV cooling, chemistry) | `per_step_updates` -> `config.per_step_update` | `current_time = time+dt` there too (good, midpoint = `current_time-0.5dt`); no RNG/clock carry: the chemistry clock and `chemistry_dt` need a LoopState slot and a way into the hook |
| post-hydro cooling (F1) | none | new hook needed |
| NaN backstop, density-floor species scaling | none | `_step` / `_apply_density_floor` changes |
| FD species split/reattach | upstream passive-scalar split (`split_off_passive_scalars`) has the same structure | separate block, must be split before the scalars |

## 3. Config / params delta vs 0b40b327

| struct | field / constant | type, default | note |
|---|---|---|---|
| module constants | `PPM = 7` | int | limiter value (`simulation_config.py:128`), `limiter_to_string` -> "PPM" |
| module constants | `OPEN_BOUNDARY_DIODE = 6` | int | `:179`; exported in `astronomix/__init__.py` with `PPM` |
| SimulationConfig | `monitor_diagnostics` | bool, False | `:624` |
| SimulationConfig | `monitor_diagnostics_interval` | int, 1 | `:632` |
| SimulationConfig | `cgols_wind_config` | `CGOLSWindConfig()` | `:1165` (core reads `cgols_wind`, `injection_geometry`, `timestep_limit`) |
| SimulationConfig | `chemistry_config` | `ChemistryConfig()` | `:1174` (core reads `chemistry`, `number_of_chemical_species`, `chemistry_step_target`, `chemistry_subcycle_density_threshold_cgs`, `radiation_field_per_cell`, `radiation_attenuation`, `radiation_disk_source`, `count_unfinished_cells`, `thermochemistry`, `source_composition`, `uniform_composition`) |
| SimulationConfig | `limiter` | unchanged default | semantics: VL2 now reads it (PPM) |
| SimulationConfig | `num_ghost_cells` | unchanged default | semantics: VL2 keeps a larger user value (`max(g, 3 if PPM else 2)`) |
| finalize_config | VL2 gravity | | keep `SIMPLE_SOURCE` when `not self_gravity` (`:1503-1510`); otherwise forced `ATHENA_SECOND_ORDER` |
| finalize_config | VL2 limiter | | `limiter not in (VAN_LEER, PPM)` -> VAN_LEER |
| finalize_config | new errors | | PPM without VL2 (`:1602-1607`); CGOLS wind with non-VL2 FV (`:1611-1612`) |
| SimulationParams | `cgols_wind_params` | `CGOLSWindParams()` | `simulation_params.py:150` |
| SimulationParams | `chemistry_params` | `ChemistryParams()` | `:159` (core reads `source_abundances`, `fuv_source_params`) |
| CoolingConfig (physics) | `cooling_placement` (0), `cooling_timestep_limit` (False), `fuv_point_source_heating` (False), `fuv_attenuation` (0), `cache_fuv_geometry` (False), `pallas_subcycling` (False), ... | | read by the core: placement, timestep limit, fuv flags, cache |
| CoolingParams (physics) | `heating_log10_T_table`, `heating_factor_table`, `fuv_source_params: FUVSourceParams` (incl. `los_factor_cache`) | | read by the core (F6, F25) |
| RegisteredVariables | `chemistry_species_index: int = -1`, `num_chemical_species: int = 0`, `chemistry_species_active: bool = False` | | `registered_variables.py:186-188` |
| HelperData | no new fields | | new requirement branches only (F9) |
| LoopState | `chemistry_clock: Any = None` | | `time_integration.py:146` |
| removed | none | | the earlier `positivity_velocity_clip` (4eddbfd9) and the temperature ceiling (25fdd231) were added and later removed, with no net diff |
| env vars | `ASTRONOMIX_DIAG_LOG`, `ASTRONOMIX_STATUS_EVERY_PCT`, `ASTRONOMIX_STEP_DEBUG` | | |
| branch fv-cooling-hllce | `HLLC_EINFELDT = 7` (riemann), `SimulationConfig.flux_correction_from_step_start: bool = False` | | §7 |

## 4. Checkpoint / restart and multi-process behaviour

* **Saved per segment** (`_orbax_storage._LoopCheckpointWriter.save`, `:105-122`): `time`, unpadded `primitive_state`
  (sharded, one shard per device via the synchronous `StandardCheckpointer`), `key_data = jax.random.key_data(key)`,
  `num_iterations` (cumulative), `forcing` only when present. Directory `<snapshot_storage_path>/<step>`, `force=True`.
  The chemistry clock is not saved (the segment flush makes this unnecessary). Upstream saves `turbulence_driving`
  instead of key/forcing: **the two checkpoint formats are incompatible.**
* **Restore**: `setup_helpers/restart.py:25-71` `restart_from_latest_checkpoint(directory, params, step=None, sharding=None)`
  -> `load_loop_checkpoint` (abstract target from metadata with the requested sharding; `replicated_keys=("forcing",)`
  for the coarse spectral OU) -> `params.t_start = time`, `LoopState(primitive_state, key, forcing)`. The caller passes
  `restart_state=` to `time_integration`. `start_step = latest_step(path) or 0` continues the numbering.
* **Determinism**: the carry is `device_put` onto the explicit sharding at every segment boundary, so a restart and an
  uninterrupted run use the same layout (bit-for-bit, ancestor comment `time_integration.py:1812-1819`). The ghost
  cells are re-padded deterministically. Segment ends land exactly on the snapshot grid. Per-segment chemistry clock.
  The jitted helper build differs from the eager one by ~5 ulp on `r` (F8), so toggling `host_helper_data`
  changes bits.
* **Multi-process (one process per GPU, `jax.distributed` via the ancestor `parallel.init_distributed`)**:
  `latest_step` is a barrier + rank-0 scan + broadcast (F18). Orbax save/restore are collectives and must never be
  rank-guarded; host-side bookkeeping is rank-guarded and followed by a named `barrier` (the CGOLS pattern
  `cgols.py:3480-3501`). Params leaves go through `jnp.asarray` before the replicated `device_put` (a raw fp64 Python
  scalar fails the cross-process equality check). The potential is sharded, not replicated (F7). The helper data
  is built per process into shards (F8); `r` must be placed explicitly (a single-device commit cannot be consumed by
  a multi-process pjit). TO_DISK callback frames use a jitted `_frame_jit` because an eager `jax.debug.callback`
  cannot `device_put` a non-fully-addressable global array. Output (progress, diag, log) is rank 0 only (F17).
* **Gotchas recorded in comments**: barrier names must be unique per wait site (include the step);
  `_is_primary`/rank imports are lazy so the JAX backend is not created before `jax.distributed.initialize`;
  the Orbax async checkpointer deadlocks single-process multi-device (ancestor note); jax 0.10 needs STRING
  mesh-axis names and `AxisType.Auto` meshes (e24f5e84 message); `gc.collect()` after a save, or staging buffers
  accumulate; `jax.effects_barrier()` before donating the state a frame was read from.

## 5. Dead or experimental code (can be skipped)

| item | where | why it is dead / experimental |
|---|---|---|
| FV shard_map module | `_finite_volume/_sharding.py` whole; Poisson hooks `_poisson_solver.py:44-48,252-256,322-325,394-397`; `distributed_max` in `_magnetic_field_update.py:173` (identity without context); chemistry `fv_sharding` branches `_iteration_level_updates.py:383,394-397,479-506` | `fv_sharding_context` / `shard_axis_context` are never entered (f395a5d4) |
| second non-TTY branch in `_show_progress` | `_progress_bar.py:314-320` | unreachable: the ancestor's non-TTY branch (`:265-295`) returns first. `ASTRONOMIX_STATUS_EVERY_PCT` therefore only throttles `_show_diagnostics` |
| `ASTRONOMIX_STEP_DEBUG` prints | `time_integration.py:1268-1284`, `_magnetic_field_update.py:217-223` (MHDITER) | debug only |
| NaN backstop | `time_integration.py:1177-1255` | only FV + chemistry + thermochemistry (Lorenzo's coupled runs) |
| split-FV MHD fixes (F24) and split-FV CFL fixes (F23b) | see table | target scheme gone upstream; used only by classic-FV MHD/chemistry |
| `_density_added_by_sources` stellar-wind branch | `_time_integrator_sources.py:103-112` | FD + stellar wind + chemistry with fixed source composition: no known run |
| PPM (F12) | | opt-in (`CGOLS_FV_RECON=ppm`, default plm); no production run known (UNVERIFIED) |
| chemistry + VL2 | | f395a5d4: "the VL2 scheme fails on the extra state rows" (UNVERIFIED whether still true) |
| `first_order_fallback` donor-cell corrector | ancestor | upstream `reconstruction=DONOR_CELL` |

Live in production (do NOT skip): F1, F2, F3, F4, F5, F7, F8, F10, F11, F13, F14, F16, F17, F18, F19, F22 (CGOLS FD
and FV runs up to 2048, model B cooling); F15 (FV-2048, A2048fv); F6 (opt-in, model B FUV); F21 (chemistry runs).

## 6. Dependencies on code that upstream deleted or reshaped

| our feature | depends on | upstream |
|---|---|---|
| `_iteration_level_updates` wiring (2.2) | cosmic rays (`inject_crs_at_strongest_shock`, `shock_criteria`), `_neural_net_force`, `_cnn_mhd_corrector`, `_frame_tracking`, `_apply_ou_forcing`/`_apply_forcing` | all deleted; turbulence -> `_turbulence_driving` (kick after the evolve, `driving_state`) |
| F24a magnetic-row shift | `registered_variables.cosmic_ray_n_index`, `wind_density_index` | `cosmic_ray_n_index` deleted |
| F19, checkpoint format, TO_DISK forcing sharding | `LoopState.key/forcing`, `_seed_key_and_forcing`, `turbulent_forcing_config.synthesis_resolution` | replaced by `driving_state` / `turbulence_driving_config` |
| F8 host path | `SimulationConfig.host_helper_data`, `_move_helper_data_to_device` | deleted (CGOLS sets `host_helper_data=not INSITU_IC`, `cgols.py:2574`) |
| F23a | `_gravity_source_presolve` + FV branch of `_time_integrator_sources` (`_gravitational_source_term_along_axis`) | deleted; gravity via `explicit_sources` / `_gravity_coupling.py` |
| F24 | `_finite_volume/_magnetic_update/*` eigen-iteration | deleted |
| chemistry FV reconstruction | `_finite_volume/_state_evolution/reconstruction._reconstruct_at_interface_split` | restructured into `_finite_volume/_reconstruction.py` |
| config fields used by our code | `config.time_integrator`, `config.limiter`, `config.first_order_fallback`, `config.riemann_solver`, `config.split`, `config.first_order_flux_correction`, `config.diffusion` | moved to `FVSolverConfig`/`FDSolverConfig`/`DiffusionConfig` (`RK4_LSRK`->`LSRK4=12`, `first_order_fallback`->`reconstruction=DONOR_CELL`, `split`->`MUSCL_HANCOCK`/`RK2_SSP`) |
| `_iteration_level_updates` HARD_FLOOR | `PositivityConfig.per_step_specific_floor`, `params.minimum_specific_pressure` | deleted upstream (not used by CGOLS) |
| FD in-stage cooling (2.3 4d), `_apply_cooling` | `update_pressure_by_cooling(..., helper_data=, time=, backend_config=)` | upstream signature `(state, rv, cooling_config, params, dt, grid_spacing)` only (physics agent) |
| F13 | `_add_athena_gravity_source`, `_compute_total_potential`, `_stencil_add`, `_pad_external_potential` | all still exist (`_finite_volume/_gravity_coupling.py`, `_modules/_gravity/`, `_stencil_operations`) |
| F16 | `_spatial_operators._differencing._interface_field_divergence` | exists |
| chemistry multi-device | `_pallas_helpers.{_current_pallas_mesh, _resolve_state_pspec, pallas_mesh_context, shard_map, _spatial_sharded_axes}` | all exist |
| FV stellar wind per-step (2.2 #1), FV viscosity per-step (#7) | ancestor placement | upstream moved the 3-D wind and viscosity into the stages (`explicit_sources`): a behaviour change if ported naively |
| Townsend / power-law cooling, shock finder | not called by the core files in scope (shock finder only via CR injection, row 1) | physics agent |

## 7. The two unmerged branches

### fv-cooling-hllce (71a13c89, one commit on merge-base 96fae2b4; library diff 4 files)
* `HLLC_EINFELDT = 7`: HLLC with Roe-averaged Einfeldt outer speeds `S_L=min(v_L-c_L, v_roe-c_roe)`,
  `S_R=max(v_R+c_R, v_roe+c_roe)` (`_athena_riemann_solvers.py`: new `_roe_velocity_and_sound_speed`,
  `hllc_hydro_flux(..., einfeldt_speeds=False)`); dispatched in `_interface_flux_from_states`, so the **Pallas
  kernels get it too**. Hydro and VL2 only; finalize rejects it for non-VL2, keeps it in the VL2 hydro solver list,
  `riemann_solver_to_string`. cgols: `CGOLS_RIEMANN=hllce`.
* `SimulationConfig.flux_correction_from_step_start: bool = False`: the FOFC of the corrector uses donor-cell fluxes of
  **W^n** with the run's solver (Lemaster & Stone 2009) instead of LLF of W^{n+½}; the predictor is then not corrected
  (`flux_correction=False`); native stages only (`_uses_step_start_flux_correction` forces native). cgols:
  `CGOLS_FV_FOFC=stepstart`.
* Cause (commit message): AthenaPK PVRS speeds wrong by orders of magnitude at hot/cold contacts (contrast ~1e5).
  The resulting FOFC-LLF flood and the density floor that keeps the momentum let dt collapse below the fp32
  resolution of t (FV-B crash at 45-47 Myr). Tested: FV-B128/256 reach 75 Myr; the default path is unchanged step for step.
* Status: deliberately not on main (no planned FV+cooling run). Upstream 4e18d3a: ABSENT. Its new
  `_finite_volume/_riemann/_hllc.py` has the same PVRS issue (commit message), and `_flux_correction.py` has no step-start
  option. Einfeldt speeds exist upstream only in `_riemann/_hlle.py`.

### shard-block-align (a76cd6e2, on upstream/main = 4e18d3a) vs main's dc99fae5
| | main dc99fae5 (F3) | branch a76cd6e2 |
|---|---|---|
| base API | our `_pallas_call_sharded` (no `local_output`/`separate_halos`) | upstream's (`local_output`, `separate_halos`, `_tiling_grid`) |
| when it pads | whenever `local_extent % block != 0` per sharded axis | only when the block, **resolved on the shard as the kernels do** (`_as_3tuple_block_shape(..., spatial_shape=tiled_extents)`), does not tile the shard (`_shard_alignment`), so layouts that ran before trace to the identical program |
| how | a separate `jnp.pad(mode="edge")` after the halo pad | `aligning_cells` appended in the same concatenate as the halo (`_pad_axis_with_halo`); a separate pad only for inputs without a halo on that axis |
| outputs | `strip_halo` cuts `stripped_width + alignment` on the right | the same, plus `local_output` kernels write the extended shard (`aligned_shard_shape`) |
| exclusions | none | not with `separate_halos` (the reference FV kernels, periodic only on the mesh) |
| validation | 8 CPU devices, FD RK4_LSRK blast, splits (1,4,1,1)...(1,8,1,1) -> rounding level | CPU Pallas interpret, splits 2x2/4x1/1x4/4x2/2x4 bit-identical for PP-WENO (SSPRK, LSRK4) and Riemann-flux; NaN-filled extension stays finite; StableHLO unchanged for old layouts; new test `pytests/hydrodynamics/test_untiled_shards.py` |
Relation: the same bug (shard extent `N+2g` not a block multiple -> frozen last cells, or a `_tiling_grid` refusal
upstream), two implementations on two code bases. **For the port, take a76cd6e2** (it is written against the
upstream API). dc99fae5 is superseded and must not be re-applied on top. Not yet merged into upstream 4e18d3a.

## 8. Easy to lose in a port (one-liners; details in the tables above)

1. Params placement: `jnp.asarray(leaf)` before the replicated `device_put` (fails only at `process_count > 1`, `time_integration.py:293-295`); narrow potential gate `ndim == dimensionality and size > 1` (1-D wind schedule arrays are (6,)); the same helper per TO_DISK segment.
2. TO_DISK: rebind the carry after `device_put` (donation); `gc.collect()` after each save; `jax.effects_barrier()` after a frame; `_frame_jit` jitted, never eager; cold-start frame only if `restart_state is None and start_step == 0`.
3. Monitor: no `argmax` (all-gather + int32 overflow past 2^31 cells); interior masks via `broadcasted_iota`, never slices; divB only ≥ g+3 inside; `max_density_index - num_ghost_cells`.
4. Boundaries: `jnp.where` masks, not `.at[].set`, on sharded axes; diode: out-of-range `normal_index` = open copy, `VELOCITY_ONLY` -> `axis-1`, magnetic = open; diode = open in `_fill_scalar_ghost_cells`.
5. `g = p/(γ-1)` resync after op-split cooling and after thermochemistry.
6. Times: FD/VL2 stage sources and the wind dt limit use the START-of-step `time`; pre-step FV cooling and the chemistry radiation use `current_time - 0.5 dt` (`current_time = time+dt`); post-step cooling `time + 0.5 step_size`.
7. Cooling/wind dt limits after the estimator choice, outside the estimators, under `stop_gradient` (upstream idiom `hold`).
8. Chemistry clock is a function of the step size (retry-safe); `last_step` tolerance `t_end*(1-1e-12)`; recomputed with the final dt.
9. FD species split before the passive scalars, reattached after them; abundances ghost-filled before conversion; floor scales species (FD only).
10. Classic FV: species reconstructed as `n_i/ρ`, multiplied by the INTERFACE ρ; `custom_roll` instead of `jnp.roll` in `reconstruction.py:153` and `_vector_maths`.
11. FV MHD: field rows from the middle, trailing tracer indices -3 (keep -1), reinsert in place. Eigen-iteration: convergence measure in the carry (collective in the body); `change_criterion` hoisted.
12. Gravity presolve: non-finite cells -> (ρ_min, v=0, p_min) before the FFT only; split-FV CFL: drop NaN wave speeds, guard `dt -> dt_max`, fast speed `v_A² = |B|²/ρ`.
13. PPM: `_athena_sign` from `ones_like` (Triton typing); keep the operation grouping (mirror symmetry); guarded divisions; known round-off drift between backends/shardings.
14. VL2: raise if `num_ghost_cells < STENCIL_REACH`; finalize keeps larger ghost layers (2048+2·4 = 8·257 for 8-way).
15. Sharded VL2 Pallas: FOFC codes zeroed and stage values passed through at GLOBAL ghost cells; origin negative on shard 0; `block_extents` resolved on the global grid.
16. `_sharded_roll_any_axis`: spec rank `x.ndim` or `x.ndim+1`; None for tuple axis names, non-divisible lengths, `|shift| > local_length`.
17. Helper data: `need_meshgrid` excludes `need_r`; `broadcast_arrays` before `stack`; re-alias `volumetric_centers`; `_field_sharding` drops the vars entry; place `r` explicitly.
18. `latest_step`: barrier name includes the directory; -1 sentinel through the broadcast.
19. `__init__` Orbax guard catches `AttributeError` too (JAX 0.10 removed `DeviceLocalLayout`).
20. Rank-0-only output; `_is_primary` resolved lazily (no backend at import).
21. FD dt cooling limit gets `heating_log10_T_table`/`heating_factor_table`.
22. `_post_step_updates` sits INSIDE `advance` (a retry redoes it).
23. NaN backstop also zeroes B (a NaN Alfven speed gives a NaN dt).
24. Multi-device chemistry: only `gamma`/`chemistry_params` replicated into the shard_map (other leaves may be sharded); body under `pallas_mesh_context(None)`.
25. fv-cooling-hllce: predictor not corrected with step-start FOFC; HLLC_EINFELDT also reaches the Pallas kernels.
