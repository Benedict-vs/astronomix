# Inventory: how the CGOLS driver uses `astronomix` (input for the port spec)

Read-only survey, 2026-12-13. Fork `/export/home/bschuber/astronomix`, `main`, HEAD `7e6f28aa` (= `e876fe23` + one
commit that touches only `_site_env.sh`, `run_ckpt_archiver.sh`, `run_horeka_b200_2048.sh`; `cgols.py` identical, clean).
Upstream `/export/scratch/bschuber/worktrees/port_upstream` HEAD `4e18d3ad`.

Conventions: `cgols.py:N` = `pytests/self_gravity/cgols/cgols.py` line N; bare `run_*.sh` / `cgols_*.py` are in
`pytests/self_gravity/cgols/`. `lib:` = fork `astronomix/`; `UP:` = upstream `astronomix/`; `UPtool:` = upstream
`tools/migrate_config.py` (it lives in `tools/`, not `astronomix/tools/`). `=` = same name upstream.
UNVERIFIED = inferred, not checked line by line.

---------------------------------------------------------------------------------------------------------------------

## 1. Structure of `cgols.py` (4715 lines)

| lines | section |
|---|---|
| 1-63 | docstring: A default, B/C/smooth/MHD variants, 4 deliberate deviations, numerics (WENO5 + RK4_LSRK, CFL 0.9, fp32, PALLAS) |
| 68-103 | env before any jax import: `XLA_PYTHON_CLIENT_MEM_FRACTION` 0.95 (85), `CGOLS_X64` -> `JAX_ENABLE_X64` (100-102) |
| 105-270 | GPU selection: `PALLAS_BLOCK_SHAPE=(4,4,8)` (153), `DISTRIBUTED` (162-165), `_auto_shard_split` (170-186), raw-jax `jax.distributed.initialize` (189-234) else `autocvd` + `import jax` (235-249), Shardy off (261-262), device-count check (264-270) |
| 272-301 | `RANK0` (276), faulthandler (285-287), `rprint` (290) |
| 303-438 | imports; all `astronomix` imports 320-420; `jax_enable_x64` update (422) |
| 441-482 | `_validate_shard_split` |
| 485-576 | output path helpers (script-dir anchored) |
| 578-1531 | **env parsing**: smoothing/end time (599-610), feedback + cluster presets (712-887), snapshots/IC/res (895-933), bench (940), onset/wind/boundary (946-966), cooling (975-1167), chemistry (1169-1261), positivity/WENO/diag/retry (1263-1295), MHD (1297-1325), run tag + guards (1327-1361), checkpoints (1363-1396), emission frames (1413), restart (1419-1420), solver/CFL/Riemann/IC seed/FV recon/ghosts (1422-1531) |
| 1544-1615 | **units** `CodeUnits(1 kpc, 1e6 Msun, 100 km/s)` (1548-1551), constants, model parameters, `T_factor` (1588), temperature helpers |
| 1618-1684 | **chemistry setup** (`cgols_chemistry.build_chemistry`, equilibrium table) |
| 1686-1842 | **cooling setup**: CIE (1689), ki02gf12 tables (1693-1712), `build_fuv_source_params` (1715-1770), curve config (1773), tabulated (1782), `_cooling_params_kwargs` (1804-1842) |
| 1845-2082 | **wind / feedback**: disk IC T (1858), `circular_angular_velocity` (1872), `build_cgols_cluster_params` (1905-1996), smooth disk (1999-2043), `build_cgols_wind_params` (2046-2082) |
| 2085-2268 | potentials (MN + NFW), IC density, FUV LOS tau table (2158, `@jax.jit`), HSE pressure (2208), smoothing (2239) |
| 2271-2422 | **MHD setup** `_magnetic_field_ics` |
| 2428-2474 | `_solver_config_kwargs` (FD / FV) |
| 2477-2744 | **`build_config`**: `SimulationConfig(...)` 2558-2733, `grid_spacing` 2741, registry 2743 |
| 2747-2828 | IC sharding helpers; `build_external_potential` (own jit, out_shardings) |
| 2831-3167 | **IC** `_build_ic_fields` (pure/jittable; MHD 3007-3022, 3107-3133; `construct_primitive_state` 3137; species 3149-3164) |
| 3170-3304 | IC plots (rank 0) |
| 3307-3324 | **`build_simulation_params`** |
| 3327-3402 | `build_initial_conditions` (`finalize_config` 3370), `load_initial_conditions` (`finalize_config` 3401) |
| 3405-3830 | **frames**: `SNAPSHOTS_DIR` (3408), `make_snapshot_callable` (3411-3796), `load_snapshots` |
| 3833-4426 | post-processing figures (used by `cgols_analyse.py`) |
| 4464-4479 | reference CIE curve `cooling_lambda_cgs` (ground truth of `pytests/cooling/cie_cooling.py`) |
| 4485-4715 | **`__main__`**: CREATE_IC (4487-4496); diag log (4504-4509); mesh (4521-4534); IC / restart potential (4543-4567); Orbax restart (4577-4617); IC seed (4619-4638); device_put (4640); callable (4661); `time_integration` (4673-4677); final dump (4689-4708) |

No leg loop or segment loop in the driver: segments are the library's TO_DISK driver (one per frame), legs are separate
processes relaunched with `CGOLS_RESTART_FROM=latest`. No CLI arguments (no argv/argparse); all switches are env vars.
Exit codes: `SystemExit(0)` when a restart finds the run complete (4612-4614); `SystemExit(msg)` (rc 1) for bad
split/IC mode/chemistry/MHD combos (264-270, 456-482, 924, 1249-1259, 1320, 1500-1507, 3027); `ValueError`/
`NotImplementedError` for invalid knob values. `run_cgols_multinode.sh:236-238` passes srun's rc through.

---------------------------------------------------------------------------------------------------------------------

## 2. `astronomix` imports in `cgols.py`

| symbols | module | use | line | upstream |
|---|---|---|---|---|
| `CARTESIAN, CodeUnits, SimulationConfig, SimulationParams, construct_primitive_state, get_registered_variables, setup_magnetic_fields_from_vector_potential, time_integration` | `astronomix` | core API | 320-330 | = (`construct_primitive_state` keeps `sharding=`, `interface_magnetic_field_*`; `time_integration` same signature incl. `sharding, restart_state`) |
| `restart_from_latest_checkpoint` | `astronomix` (lib:`setup_helpers/restart.py:25`) | resume | 327, 4584 | = name, different `LoopState` (Sec. 5) |
| `OPEN_BOUNDARY, FINITE_DIFFERENCE, FINITE_VOLUME, HLL, HLLC, PALLAS, POSITIVITY_HARD_FLOOR, VL2, SIMPLE_SOURCE, TO_DISK, VARAXIS..ZAXIS, BackendConfig, BoundarySettings(1D), GravityConfig, PositivityConfig, StaticFloatVector, StaticIntVector, finalize_config` | `option_classes.simulation_config` | config | 331-357 | = |
| `RK4_LSRK` | same | FD integrator | 341, 2438 | renamed `LSRK4` (`UPtool:58`) |
| `OPEN_BOUNDARY_DIODE` | same | default BC | 337, 966 | **NO UPSTREAM EQUIVALENT** |
| `PPM` | same | FV-PPM | 340, 2469 | **NO UPSTREAM EQUIVALENT** |
| `CLUSTER_KERNEL_*, CLUSTER_MOMENTUM_*, CLUSTER_OVERLAP_*, CLUSTER_SPHERES, SMOOTH_DISK, CGOLSClusterParams, CGOLSSmoothDiskParams, CGOLSWindConfig, CGOLSWindParams, cluster_box_cells` | **private** `_modules._cgols_wind.cgols_wind_options` | wind config/params | 358-373 | module absent upstream |
| `MASS_EQUAL, MASS_POWER_LAW, ClusterPlacementSettings, cholla_cluster_schedule, cluster_positions, cluster_table, draw_cluster_schedule` | **private** `_modules._cgols_wind.cluster_placement` | model-C draws | 374-382 | absent (`CGOLSClusterParams`, `cluster_positions` imported but unused - grep) |
| `TIGRESS_MU_H, TIGRESS_X_PART, cie_parabolic_cooling, ki02_gf12_cooling, ki02_gf12_temperature` | **private** `_modules._cooling._cooling_tables` | cooling tables | 383-389 | file exists, symbols absent |
| `CIE_PARABOLIC, COOLING_FLOOR_CLIP, COOLING_OPERATOR_SPLIT, ELECTRON_HYDROGEN_DENSITY, FUV_ATTENUATION_*, PIECEWISE_POWER_LAW, SUBCYCLED_EXPLICIT_COOLING, TABULATED_EXACT_COOLING, TOTAL_NUMBER_DENSITY, CoolingConfig, CoolingCurveConfig, CoolingParams, FUVSourceParams` | **private** `_modules._cooling.cooling_options` | cooling | 390-407 | only `PIECEWISE_POWER_LAW` and the three containers (reduced fields) |
| `fuv_radiation_field, get_effective_molecular_weights, tabulated_cooling_from_curve` | **private** `_modules._cooling._cooling` | FUV in frames, tabulated cooling | 408-412 | only `get_effective_molecular_weights` |
| `barrier` | `astronomix.parallel` (lib:`parallel/rank.py:58`) | multi-process barriers | 413 | absent (`UP:parallel/` = `distributed.py`, `distributed_fft.py`) |
| `_interface_field_divergence` | **private** `_spatial_operators._differencing` | div B in MHD frames | 414, 3626 | = |
| `EmissionMapSettings, emission_conversions, emission_maps, load_xray_emissivity_table` | `analysis_helpers.emission` | X-ray/H-alpha/EM maps per frame | 415-420 | absent |

Indirect: `cgols_chemistry` (lazy imports 1632, 1677, 3153, 3601) uses `_modules._chemistry.*` and
`setup_helpers.{attach_per_cell_kernel, build_chemistry_from_network_file, equilibrium_abundances}`
(`cgols_chemistry.py:37-44`); no `_chemistry` upstream.

---------------------------------------------------------------------------------------------------------------------

## 3. Config and params fields set by `cgols.py`

FD scheme fields go into `solver_config=FDSolverConfig(...)`, FV into `FVSolverConfig(...)` (`UPtool:72-79`). No
upstream preset equals the cgols FD scheme (`FD_PAPER` = SSPRK54, `UP:option_classes/presets.py`);
`ATHENAPK_VL2._replace(riemann_solver=HLLC)` equals the FV scheme except gravity coupling (Sec. 10, item 17).

### 3a. `SimulationConfig` (2558-2733; solver part 2428-2474)

| field | value | line | upstream |
|---|---|---|---|
| `memory_analysis` | True | 2559 | = |
| `host_helper_data` | `not INSITU_IC` (True only for file IC: D <= 1024, single process, fp32) | 2574 | **NO UPSTREAM EQUIVALENT** |
| `geometry`, `dimensionality` | CARTESIAN, 3 | 2575, 2584 | = |
| `backend_config` | `BackendConfig(backend=PALLAS, pallas_block_shape=(4,4,8), pallas_use_triton=True, pallas_interpret=CGOLS_PALLAS_INTERPRET)` | 2576-2583 | = ; upstream block default `None` -> (1,1,128), keep explicit |
| `box_size`, `num_cells` | (10,10,20) kpc; (D,D,2D) | 2585-2586 | = |
| `solver_mode` | FD: FINITE_DIFFERENCE; FV: FINITE_VOLUME | 2432, 2458 | = |
| `time_integrator` | FD: **RK4_LSRK**; FV: VL2 | 2438, 2459 | `FDSolverConfig.time_integrator=LSRK4`; `FVSolverConfig.time_integrator=VL2` |
| `weno_positivity_preserving`, `dual_energy`, `weno_z` | FD: `CGOLS_PP_WENO`, `CGOLS_DUAL_ENERGY`, `CGOLS_WENO_Z` (all default 1) | 2443-2445 | `FDSolverConfig.*` |
| `positivity_config` | FD: `PositivityConfig(step_retry=STEP_RETRY and not BENCH)`; FV: `+ per_step_mode=POSITIVITY_HARD_FLOOR` | 2446-2448, 2462-2465 | = |
| `riemann_solver` | FV: HLLC (default) / HLL (`CGOLS_RIEMANN=hlle`) | 2460 | `FVSolverConfig.riemann_solver` |
| `first_order_flux_correction` | FV: True | 2461 | `FVSolverConfig.first_order_flux_correction` |
| `limiter` | FV-PPM only: PPM; PLM: unset (finalize -> VAN_LEER, lib:`simulation_config.py:1540-1542`) | 2468-2469 | PLM -> `FVSolverConfig(reconstruction=PIECEWISE_LINEAR, limiter=VAN_LEER)`; PPM: **NO UPSTREAM EQUIVALENT** |
| `num_ghost_cells` | FV only, only above the scheme minimum (e.g. 4 at 2048 split (1,8,4,1)) | 2472-2473, 1474-1525 | = (upstream finalize takes `max(num_ghost_cells, required)`, `UP:simulation_config.py:1965`; sharded-padding need UNVERIFIED upstream) |
| `mhd`, `ct_upwind_dissipation` | only with `CGOLS_MHD=1`: True, `CGOLS_CT_UPWIND` | 2590 | `mhd` =; `FDSolverConfig.ct_upwind_dissipation` |
| `fixed_timestep`, `num_timesteps`, `print_elapsed_time` | bench: True, BENCH_STEPS, True; else False, 1000, False | 2594-2596 | = |
| `progress_bar` | `not BENCH` (same on all ranks) | 2603 | = field; upstream progress bar not rank-guarded |
| `monitor_diagnostics` | `not BENCH` ([diag] line) | 2604 | **NO UPSTREAM EQUIVALENT** |
| `monitor_diagnostics_interval` | `CGOLS_DIAG_EVERY` if != 1 | 2608 | **NO UPSTREAM EQUIVALENT** |
| `boundary_settings` | 3 x `BoundarySettings1D(OPEN_BOUNDARY_DIODE, OPEN_BOUNDARY_DIODE)`; `open` -> OPEN_BOUNDARY | 2615-2619 | container =; diode: **NO UPSTREAM EQUIVALENT** |
| `gravity_config` | `GravityConfig(self_gravity=False, self_gravity_version=SIMPLE_SOURCE, external_potential=True)` | 2620-2624 | = fields; VL2 coupling differs (Sec. 10) |
| `donate_state` | True | 2625 | = |
| `cgols_wind_config` | `CGOLSWindConfig(cgols_wind=CGOLS_WIND, timestep_limit=CGOLS_WIND_DT_LIMIT` + for C/smooth `injection_geometry, cluster_overlap, cluster_momentum, cluster_kernel[, cluster_box_cells]`) | 2629-2661 | **NO UPSTREAM EQUIVALENT** (upstream `wind_config` = stellar wind) |
| `activate_snapshot_callback` | `not BENCH` | 2669 | = field, but upstream TO_DISK never calls the callable |
| `num_snapshots` | `CGOLS_NUM_SNAPSHOTS` (60); restart: frames left (4616, after finalize) | 2670 | = |
| `snapshot_storage_mode`, `snapshot_storage_path` | TO_DISK, `data/cgols_checkpoints<TAG>` if `CGOLS_CHECKPOINT_EVERY` and not bench | 2675-2682 | = |
| `cooling_config` | only `CGOLS_COOLING=1`: `CoolingConfig(cooling=True, cooling_method=SUBCYCLED_EXPLICIT_COOLING` or `TABULATED_EXACT_COOLING, cooling_placement=COOLING_OPERATOR_SPLIT, floor_mode=COOLING_FLOOR_CLIP, max_subcycles=32, max_fractional_temperature_change=0.01, cooling_timestep_limit=CGOLS_COOLING_DT_LIMIT(0), cooling_curve_config=` ki02: `(PIECEWISE_POWER_LAW, ELECTRON_HYDROGEN_DENSITY, uniform_log_tables)` / cie: `(CIE_PARABOLIC, TOTAL_NUMBER_DENSITY)`, `fuv_point_source_heating, fuv_attenuation, fuv_disk_source[, cache_fuv_geometry][, pallas_subcycling])` | 2692-2729 | only `cooling`, `cooling_method` (EXPLICIT/IMPLICIT), `cooling_curve_config.cooling_curve_type` exist; everything else **NO UPSTREAM EQUIVALENT** |
| `chemistry_config` | `chemistry_setup().config` if `CGOLS_CHEMISTRY=1` | 2732 | **NO UPSTREAM EQUIVALENT** |
| `grid_spacing` | `(box_size/num_cells).x`, set BEFORE finalize | 2741 | = |

**`RK4_LSRK`, exactly** (2433-2438): the FD branch of `_solver_config_kwargs()` passes `time_integrator=RK4_LSRK`,
because "SSPRK4 (RK4_SSP) would be more robust to the strong wind-driven shocks, but it carries one more full-state
register and OOMs at 512x512x1024. Staying on the memory-lean 2N-storage RK4_LSRK". The fork finalize keeps it, else
forces RK4_SSP (lib:`option_classes/simulation_config.py:1685-1693`); dispatch at
lib:`_finite_difference/_state_evolution/_evolve_state.py:320`, Carpenter-Kennedy 5-stage 2N integrator at
lib:`_finite_difference/_time_integrators/_ssprk.py:1126`. Upstream: `FDSolverConfig(time_integrator=LSRK4)` (`LSRK4 = 12`,
only with `scheme=WENO_FLUX_SPLITTING`, the default); `migrate_config` maps RK4_LSRK -> LSRK4 and every other FD
integrator to SSPRK54 (`UPtool:12-14, 376-385`).

Sub-containers built elsewhere: `FUVSourceParams` (1743-1770: box-centre source, softening 300 pc, schedule SFR
floored at 5, background 0.0024, dust opacity, Jeans cap, G, disk KS law, LOS tau table); `CoolingCurveConfig` ki02
(1773-1779).

### 3b. `SimulationParams` (3309-3324)

| field | value | upstream |
|---|---|---|
| `t_end` | 75 Myr x `CGOLS_END_FRACTION` | = |
| `C_cfl` | `CGOLS_CFL`: 0.9 FD (dt from sum over axes) / 0.4 FV (max over axes) (1449) | = |
| `gamma` | 5/3 | = |
| `minimum_density`, `minimum_pressure` | 1e-4, 1e-5 (upstream default 1e-14) | = |
| `gravitational_potential` | `Phi_total`, sharded on the spatial mesh axes | = field; upstream replicates params (Sec. 5f) |
| `cgols_wind_params` | `CGOLSWindParams(injection_radius=300 pc, schedule_times=[0,5,5 (6 with STEP_ONSET=0),10,40,45] Myr, mass rates [0,0,1.5,12,12,1.5] Msun/yr, energy rates [0,0,1.5e42,5.4e42,5.4e42,1.5e42] erg/s` + `clusters=` or `smooth_disk=`) (2046-2082) | **NO UPSTREAM EQUIVALENT** |
| `cooling_params` | ki02: `CoolingParams(X=0.76, Z=0.02, floor_temperature, max_thermal_energy_fraction=0.1, heating_rate, heating_log10_T_table, heating_factor_table, fuv_source_params, cooling_curve_params[, tabulated_cooling])`; cie: `(X, Z, mean_molecular_weight=0.6, floor_temperature=code(1e4 K), max_thermal_energy_fraction, cooling_curve_params)` (1804-1842) | container =; heating/FUV/tabulated/`mean_molecular_weight` fields not found upstream (UNVERIFIED in detail) |
| `chemistry_params` | `chemistry_setup().params` | **NO UPSTREAM EQUIVALENT** |
| `t_start` | from `restart_from_latest_checkpoint` | = |

Positivity summary: FD has no state floor (PP-WENO + dual energy + clamp in estimates + step retry); FV has the hard
floor at 1e-4 / 1e-5 plus FOFC. Loop: adaptive (FORWARDS), segment-wise via TO_DISK; fixed steps only in bench mode.
dt limits: CFL, wind-onset `timestep_limit`, optional cooling 10 % rule (off), step retry (halving, up to 6).

---------------------------------------------------------------------------------------------------------------------

## 4. Switch table (env vars only)

Used in production: A = A series, B = model B (ki02gf12), C = model C, Cc = cooled C, FV, Ch = chemistry, 2k = 2048
multi-node (H200 + B200); T = tests/bench only; - = not in production runners.

| switch | default | values | effect / library feature | line | used |
|---|---|---|---|---|---|
| `CGOLS_X64` | 0 | 0/1 | fp64; IC insitu; `_x64` tags; Pallas fp64 paths | 100 | Ch, fvf64 |
| `CGOLS_PALLAS_INTERPRET` | 0 | 0/1 | `pallas_interpret` (CPU tests) | 158 | T |
| `CGOLS_DISTRIBUTED` / `SLURM_NTASKS>1` | auto | 1 | one process per GPU, `jax.distributed.initialize` | 162-165 | 2k |
| `SLURM_LOCALID`, `OMPI_COMM_WORLD_{SIZE,LOCAL_RANK}`, `CUDA_VISIBLE_DEVICES` | - | - | local device pick | 209-224 | 2k |
| `CGOLS_SHARD_SPLIT` | (1,1,1,1) / auto near-square | powers of 2, var/z = 1 | device mesh | 167, 230-236 | multi-GPU |
| `CGOLS_GPU_LEAST_USED` | 0 | 0/1 | autocvd mode | 247 | - |
| `CGOLS_SMOOTHING_SIGMA` | 1.5 | >= 0 | IC smoothing (MHD needs > 0) | 599 | - |
| `CGOLS_END_FRACTION` | 1 | float | t_end fraction | 609 | T; Cc1024 0.533 |
| `CGOLS_FEEDBACK` | central | central/clusters/smooth | `_cgols_wind` geometry | 712 | C, Cc, C2048 |
| `CGOLS_CLUSTER_PRESET` | default | default, physical, m82, cholla, paper_text | all cluster knobs | 776 | C variants |
| `CGOLS_CLUSTER_{PLACEMENT,NUM,RADIUS_PC,RADIAL,RMAX_PC,KS_INDEX,RSCALE_PC,VERTICAL,ZMAX_PC,ZSCALE_PC,REDRAW,LIFETIME_MYR,START_MYR,OVERLAP,MOMENTUM,MIN_SEP_PC,COROTATE,MASS_FUNCTION,SEED}` | preset | 876-887 | cluster schedule / overlap / momentum | 783-853 | C (START_MYR=0 in benches) |
| `CGOLS_NUM_CLUSTERS` | preset | int | cluster count | 797 | C1024n1000, C2048 n1000/n8000 |
| `CGOLS_CLUSTER_KERNEL` | full | full/local (local needs overlap sum) | `CLUSTER_KERNEL_LOCAL_BOX` | 861 | Cc, C n1000, C2048 |
| `CGOLS_NUM_SNAPSHOTS` | 60 | int | frames = TO_DISK segments | 895 | all |
| `CGOLS_CREATE_IC` | 0 | 0/1 | build + save IC .npy only | 897 | legacy 1024 |
| `CGOLS_DIM` | 512 | power of 2 | grid D,D,2D | 901 | all |
| `CGOLS_IC_MODE` | file (insitu if D>=2048, distributed, x64) | file/insitu | IC source; `host_helper_data` | 919 | series: insitu |
| `CGOLS_IC_TAG` | `_d<D>`[`_x64`][`_ki6000`][`_chem6000`] | str | IC filenames | 933, 1166, 1260 | - |
| `CGOLS_BENCH_STEPS` | 0 | int | fixed-step bench, no I/O | 940 | T |
| `CGOLS_STEP_ONSET` | 1 | 0/1 | 5 Myr step vs ramp | 946 | - |
| `CGOLS_WIND_DT_LIMIT` | 1 | 0/1 | `CGOLSWindConfig.timestep_limit` | 953 | default |
| `CGOLS_WIND` | 1 | 0/1 | wind off = static check | 957 | MHD static |
| `CGOLS_BOUNDARY` | diode | diode/open | `OPEN_BOUNDARY_DIODE` | 963 | default |
| `CGOLS_COOLING` | 0 | 0/1 | cooling module | 975 | B, Cc, B2048 |
| `CGOLS_COOLING_FLOOR_K`, `_SUBCYCLES`, `_DT_FRACTION`, `_DT_LIMIT` | 1e4, 32, 0.1, 0 | | CIE floor, `max_subcycles`, `max_thermal_energy_fraction`, `cooling_timestep_limit` | 978-1041 | B/Cc set SUBCYCLES=32, DT_LIMIT=0 |
| `CGOLS_COOLING_CURVE` | ki02gf12 | cie/ki02gf12 | curve, density convention, tags | 1058 | B; `*_CIE` legacy |
| `CGOLS_FUV`, `_FUV_SIGMA_SFR0`, `_FUV_SFR_FLOOR`, `_FUV_SFR`, `_FUV_SOFTENING_PC`, `CGOLS_HEAT_RATIO` | 1, 2.5e-3, 5, unset, 300, 1 | | FUV point-source heating, `FUVSourceParams` | 1080-1085 | B default |
| `CGOLS_FUV_ATTENUATION` | los | none/slab/jeans/los | `fuv_attenuation` | 1095 | B default |
| `CGOLS_FUV_SIGMA_DUST`, `_FUV_JEANS_TCAP`, `_FUV_DISK`, `_FUV_CACHE`, `_FUV_KS_A`, `_FUV_KS_N` | 1e-21, 40, 1, 0, 2.5e-4, 1.4 | | dust, disk SF term, `cache_fuv_geometry` | 1098-1129 | Cc sets KS_A |
| `CGOLS_COOLING_METHOD`, `_TAB_PSI`, `_TAB_REFINE` | subcycled, 720, 2 | subcycled/tabulated | `TABULATED_EXACT_COOLING` | 1117-1123 | - |
| `CGOLS_COOLING_PALLAS` | 0 | 0/1 | `pallas_subcycling` | 1127 | Cc, B256cost, B2048 (UNVERIFIED) |
| `CGOLS_COOLING_TABLE_LOOKUP` | direct | search/direct | `uniform_log_tables` | 1134 | default |
| `CGOLS_FUV_CLUSTERS` | unset | unset/central | ki02 FUV with clusters | 1149 | Cc |
| `CGOLS_KI02_DISK_T_OVER_MU` | 6000 | K | disk IC support | 1165 | default |
| `CGOLS_CHEMISTRY` | 0 | 0/1 (needs X64, fd, no cooling, 1 process) | `_chemistry`, `chemistry_config/params` | 1223 | Ch |
| `CGOLS_CHEM_{NETWORK,KROME_DATA,SOLVER,RTOL,ATOL,STEP_MYR,CR_RATE,DRAINE,FREE_FREE,FUV,ELEMENTS,FIRST_STEP,COUNT_UNFINISHED,DUST_HEATING_NEUTRAL,COOLING_COURANT,DISK_T_OVER_MU}` | "", "", kernel, 1e-4, 1e-12, 0, 3e-17, 1, 1, 1, uniform, 1, 1, 1, 0, 6000 | see 1182-1247 | network options | 1224-1247 | Ch (CHEM_FUV=0 for chem256_v2) |
| `CGOLS_PP_WENO`, `CGOLS_DUAL_ENERGY`, `CGOLS_WENO_Z` | 1, 1, 1 | 0/1 | FD scheme flags (dual energy adds a state variable) | 1278-1286 | default (A128fdnode: dual energy off) |
| `CGOLS_DIAG_EVERY` | 1 | int | `monitor_diagnostics_interval` | 1289 | - |
| `CGOLS_STEP_RETRY` | 1 | 0/1 | `PositivityConfig.step_retry` | 1295 | default |
| `CGOLS_MHD`, `_B_GEOMETRY`, `_B_BETA`, `_B0_UG`, `_CT_UPWIND` | 0, toroidal, 1, 1, 1 | | HOW-MHD + CT, vector-potential IC | 1317-1325 | experimental |
| `CGOLS_RUN_TAG` | `""`/`_B`/`_B_CIE`/`_C`/`_Ccool`/`_Csmooth*` (+`_x64`, `_chem`) | str (guards 1351-1360) | all output names | 1347 | all |
| `CGOLS_CHECKPOINT_EVERY` | 3 (on/off only) | 0/>0 | TO_DISK on/off | 1378 | tests 0 |
| `CGOLS_CHECKPOINT_KEEP` | 4 | 0 = all | rolling prune | 1379 | series 0 |
| `CGOLS_CHECKPOINT_ARCHIVE_EVERY` | 0 | int | keep every k-th | 1386 | chem 4, FV2048 2 |
| `CGOLS_CALLBACK_PARTITIONED` | 0 | 0/1 | `jax.debug.callback(partitioned=)` | 1393 | T |
| `CGOLS_EMISSION_FRAMES` | xy | 0/y/xy | emission maps in frames | 1413 | default; tests 0 |
| `CGOLS_RESTART_FROM`, `CGOLS_RESTART_STEP` | "", newest | latest/path, int | Orbax resume | 1419-1420 | all legs; STEP in tests |
| `CGOLS_SOLVER` | fd | fd/fv | FD WENO vs FV VL2 | 1428 | FV |
| `CGOLS_CFL` | 0.9 / 0.4 | float | `C_cfl` | 1449 | - |
| `CGOLS_RIEMANN` | hllc | hllc/hlle | FV Riemann | 1453 | FV ablation |
| `CGOLS_IC_SEED`, `CGOLS_IC_NOISE` | unset, 1e-3 | | seeded rho, P perturbation | 1460-1461 | seed runs s1-s3 |
| `CGOLS_FV_RECON` | plm | plm/ppm | VL2 reconstruction | 1467 | FV ablation |
| `CGOLS_FV_GHOST_CELLS` | auto | auto/int | `num_ghost_cells` | 1521 | FV2048 |
| `CGOLS_FIGURE_TITLES` | 1 | 0/1 | figures only | 4420 | - |
| `XLA_PYTHON_CLIENT_MEM_FRACTION` | 0.95 (setdefault) | | XLA pool | 85 | runners: 0.98 |
| `ASTRONOMIX_DIAG_LOG` | `cgols_logs/cgols_diag<TAG>.log` (setdefault) | path/"" | per-step diag file (fork lib:`time_stepping/_progress_bar.py:164`) | 4504-4509 | all |

Runner environment the driver depends on (`_site_env.sh:147-199`): `XLA_PYTHON_CLIENT_PREALLOCATE=false`,
`ALLOCATOR=cuda_async`, `MEM_FRACTION=0.98`, `JAX_USE_SHARDY_PARTITIONER=false`, `XLA_FLAGS=--xla_gpu_shard_autotuning=false
--xla_gpu_autotune_level=0` (launch determinism), `PYTHONUNBUFFERED=1`, `PYTHONPATH=$REPO` (code copies shadow the install).

---------------------------------------------------------------------------------------------------------------------

## 5. Run-time use of the library

### 5a. Initialisation order (68-422)
1. Env: mem fraction (85), `JAX_ENABLE_X64` (100-102).
2. Distributed: raw `import jax` + `jax.distributed.initialize(local_device_ids=[SLURM_LOCALID or 0])` **before importing
   astronomix**, which creates the backend at import (jnp.array defaults in option NamedTuples) (189-226); auto split from
   `jax.device_count()` (230-234). Single process: `autocvd(...)`, then `import jax` (243-249).
3. Shardy off for > 1 GPU, after the init (261-262); device-count check; `RANK0`; faulthandler after init.
4. `import astronomix...` (320-420); `jax.config.update("jax_enable_x64", X64)` (422).
5. Module level: `_validate_shard_split` (905), `cie_parabolic_cooling` (1689), `_ki02_setup` (1712), FV ghosts (1516).

### 5b. Main path (4485-4708)
| step | what | line |
|---|---|---|
| diag log | `setdefault ASTRONOMIX_DIAG_LOG`; rank 0 deletes on cold start; `barrier` | 4504-4509 |
| mesh | `jax.make_mesh(SHARD_SPLIT, (VARAXIS,XAXIS,YAXIS,ZAXIS), axis_types=(AxisType.Auto,)*4)`; `NamedSharding(mesh, P(VARAXIS,XAXIS,YAXIS,ZAXIS))`; None on 1 GPU | 4521-4534 |
| IC file | `load_initial_conditions`: `build_config`, `jnp.load` x2, fp64 upcast, `finalize_config(config, shape)`, params | 4543, 3375-3402 |
| IC restart (insitu) | `build_config`; params from `build_external_potential(config, sharding)`; `finalize_config(config, (num_vars, D, D, 2D))`; state None | 4547-4563 |
| IC insitu | `build_initial_conditions(sharding)`: potential jit; `jax.eval_shape` + `jax.jit(_build, out_shardings=...)`; plots; params; `finalize_config` | 4564, 3327-3372 |
| restart | `restart_from_latest_checkpoint(dir, params, step=, sharding=)` -> `(state, params.t_start, restart_state)`; shape check; exit 0 if done; `config._replace(num_snapshots=remaining)` | 4577-4617 |
| IC seed | `jax.jit(_perturb, out_shardings=sharding)` on `density_index`, `pressure_index` (not on restart) | 4619-4638 |
| placement | `jax.device_put(initial_state, sharding)` | 4640-4650 |
| run | `final_state = time_integration(initial_state, config, params, registered_variables, snapshot_callable, sharding=sharding, restart_state=restart_state)`; `block_until_ready`; wall time | 4673-4684 |
| output | D <= 1024: `multihost_utils.process_allgather(final_state, tiled=True)` on all ranks, rank-0 `jnp.save(data/final/cgols_final_state<TAG>.npy)`, barrier; D >= 2048: newest checkpoint is the artefact | 4689-4708 |

`time_integration` returns the final unpadded state; it is only dumped. Analysis runs in other processes.

### 5c. Segments, frames, checkpoints (fork library)
- TO_DISK -> `_time_integration_to_disk` (lib:`time_stepping/time_integration.py:393-409, 1693-1890`): `num_snapshots`
  segments over `[t_start, t_end]`; per segment a donated jitted `_run_segment`, then a synchronous sharded Orbax
  `save_loop_checkpoint(step=start_step+i+1, time, primitive_state, key, forcing, num_iterations)`, then `_emit_frame` =
  jitted re-pad + user callable + `jax.effects_barrier()`. Frame at t_start only on a cold start. Step numbers continue
  from `latest_step` (fork: barrier + rank-0 scan + broadcast).
- Callable (3651-3794): receives the **padded** state, slices with `config.num_ghost_cells` (3440-3447); reads registry
  indices `density_index, pressure_index, velocity_index.x/.z, magnetic_index, interface_magnetic_field_index,
  chemistry_species_index, num_chemical_species`; gathers with `with_sharding_constraint(P())`; rank 0 writes
  `cgols_snapshots<TAG>/frame_NNNN.npz` via `jax.debug.callback(_save_frame, ..., partitioned=...)`. Keys: `time_myr,
  n_xz, T_xz, n_xy, mdot_z, vr_xz, emission_*`, MHD (`B_xz_uG, beta_xz, B{x,y,z}_xz_uG, magnetic_energy, max_B_uG,
  divB_rel_*`), chemistry (`element_error, fuv_xz`, species, columns).
- Pruning: `jax.debug.callback(_prune_checkpoints)` at each callable call (3657); rank 0 removes steps older than KEEP
  unless `step % ARCHIVE_EVERY == 0` (3564-3578). Relies on "checkpoint saved before the callable".
- Cold start: rank 0 wipes frames and checkpoint dirs, then `barrier` before the driver's first `latest_step`
  (3488-3501); a resumed leg appends frames after the highest number (3507-3511).

### 5d. Restart and bit identity
State: `CGOLS_RESTART_FROM=latest` -> `data/cgols_checkpoints<TAG>`, or a path; `CGOLS_RESTART_STEP` or newest.
Guarantees: (1) the potential always comes from its own identically compiled jit, fresh or restart (2834-2839, 3343-3345,
4549-4551); (2) `t_start` from the checkpoint, wind schedule and frame grid in absolute time; (3) `num_snapshots` cut to
the frames left on the original grid, so segment ends (step clamps, `exact_end_time` default True) stay at the same times
(4602-4617); (4) `restart_state` carries PRNG key + forcing; (5) no IC noise on restart (4619); (6)
`--xla_gpu_autotune_level=0` for launch-to-launch identity (`_site_env.sh:186-199`; result of job 134305 in
`run_horeka_restart_determinism.sh:23-31`: restarts exact, launches differed until autotune was off).

### 5e. Multi-process
`RANK0`/`rprint` for host side effects; collectives (`barrier`, Orbax, `process_allgather`) on every rank (272-275).
Config identical on all ranks (2597-2602). Fork library pieces needed (`HANDOVER_2048.md:66-74`): sharded analytic
helper `r`, `_place_params_on_mesh` (shards `params.gravitational_potential`, 68.7 GB/device at 2048 if replicated),
`parallel/rank.py`, rank-guarded `_progress_bar.py`, multi-process `latest_step`.

### 5f. Library internals touched, and what upstream does differently (checked in code)
- Internals: registry indices (above, plus `num_vars` 4553, `density/pressure_index` 4631-4632); `config.num_ghost_cells`
  (3440); hand-set `config.grid_spacing` (2741); private `_interface_field_divergence` (3626); private
  `fuv_radiation_field` on a fake helper `SimpleNamespace(cell_centers_x/y/z)` (3692-3705); `cluster_box_cells` (1967,
  2650); `LoopState` via `restart_state`. No jitted private functions or Pallas helpers in cgols.py itself.
- **Upstream TO_DISK driver never calls `snapshot_callable`** (`UP:time_stepping/time_integration.py`
  `_time_integration_to_disk` ~1238-1385, segment config sets `activate_snapshot_callback=False`, no frame emission):
  frames and checkpoint pruning would stop silently.
- Upstream checkpoint tree `(time, primitive_state, driving_state, num_iterations)` vs fork `(..., key, forcing, ...)`;
  `LoopState(driving_state)`. Old fork checkpoints likely not restorable by the upstream loader (UNVERIFIED by test).
  Analysis reads `primitive_state`/`time` by name via tensorstore (`cgols_emission.py:264-275, 326`), unaffected if
  names stay.
- Upstream `latest_step` = plain directory scan (`UP:_snapshotting/_orbax_storage.py:149-159`), no barrier/broadcast.
- Upstream replicates every params leaf (`UP:time_stepping/time_integration.py:346, 1327`): potential replicated.
- Upstream `_progress_bar.py` (153 lines): no `ASTRONOMIX_DIAG_LOG`, no [diag] monitor, no rank guard.

---------------------------------------------------------------------------------------------------------------------

## 6. Runner scripts

| script | machine, GPUs | switches | purpose |
|---|---|---|---|
| `run_series_local.sh` | compgpu12, 1 GPU | `CGOLS_SERIES` A/B/C/Ccool (B: COOLING=1 DT_LIMIT=0 SUBCYCLES=32; C: FEEDBACK=clusters); tag `_<S><D>`; insitu, KEEP=0, split 1 (35-54) | **A256/A512, B256, C256/C512** |
| `run_chemistry_local.sh` | local 1 GPU, chemenv | X64=1 CHEMISTRY=1, DIM/END/NSNAP/TAG args, ARCHIVE_EVERY=4, CHEM_NETWORK/KROME_DATA | **chem256_v2, chem256fuv_v3** |
| `run_fv1024_local.sh` | local | SOLVER/DIM/IC_SEED/TAG, insitu, EVERY=0 (27-30); A1024fv: fv hllc D=1024 (1,2,2,1) EVERY=1 KEEP=2 ARCHIVE=24 (62-66) | FV seed runs, A1024fv |
| `run_bseries_local.sh`, `run_aseries_timing.sh` | local 2 GPU | old B-512 / A timing, split (1,2,1,1) | legacy |
| `run_horeka_1024.sh`, `run_ic_horeka.sh` | HoreKa accelerated-h200 1x4 / h100 | D=1024, CREATE_IC on CPU | legacy A1024 (do not modify) |
| `run_cgols_multinode.sh` | gpu-h200 8x4 default | DIM=2048, DISTRIBUTED=1, auto split, RESTART_FROM, TAG; stall watchdog relaunches with RESTART_FROM=latest; passes srun rc | multi-node launcher |
| `run_horeka_2048.sh` | gpu-h200 8x4 | D=2048 split (1,8,4,1), SITE=horeka2, exec multinode | **A2048, C2048** (model switches via `--export`) |
| `run_horeka_b200_2048.sh` | gpu-b200 (Jade, aarch64) 8x4 | as above, SITE=horeka2arm | **B2048** (jobs 144754, 146535) |
| `run_horeka_fv2048.sh` | gpu-h200 8x4 | fv hllc plm, FV_GHOST_CELLS=auto, insitu, `_A2048fv`, EVERY=1 KEEP=2 ARCHIVE=2 | **A2048fv** |
| `run_horeka_ccool.sh` / `_ccool1024.sh` | 1 GPU / 1x4 (1,2,2,1) | fd insitu, clusters local sum, COOLING=1 FUV_CLUSTERS=central DT_LIMIT=0 SUBCYCLES=32 COOLING_PALLAS=1 FUV_KS_A, KEEP=0 (1024: END 0.533, 32 frames) | **C256cool, C512cool, C512n128cool, Ccool1024** |
| `run_horeka_chemistry.sh` | gpu-b200 1x4 | fd X64 CHEMISTRY, DIM/TAG required, insitu, EVERY=1 KEEP=4 ARCHIVE=4 | chem512 |
| `run_horeka_b512_smoke.sh` | gpu-h200 2 GPU | fd D=512 COOLING=1 ..., resume from a source checkpoint; default vs COOLING_PALLAS=1 | Pallas cooling smoke |
| `run_horeka_fv_ablation.sh` | h100/h200 1 GPU | SOLVER, DIM, TAG, RIEMANN, insitu, EVERY=1 | FV ablations |
| `run_horeka_fv_validate.sh` | gpu-h200 1x4 | via `cgols_vl2_probe.py cgols.py`; v128 plm/ppm split 1 vs (1,2,2,1); 10-step benches | **FV Pallas path, sharded == unsharded** |
| `run_horeka_fv_multinode_smoke.sh` | gpu-h200 **2x4** | FV v128 s1 vs s8 / s421; bench 1024 | **two-node test (FV)** |
| `run_horeka_c2048_pretest.sh` | gpu-h200 **2x4** | clusters insitu, EMISSION_FRAMES=0; v256 full/local s1/s8, s8 restart at step 3, bench 1024 (local n1000) | **two-node test (model C + restart)** |
| `run_horeka_cluster_kernel_smoke.sh` | dev-gpu-h100 1x4 | full vs local kernel, v256 + bench 512 | kernel equivalence |
| `run_horeka_restart_determinism.sh` | dev-gpu-h100 1x4 | D=256 END=0.107 4 frames EVERY=1 KEEP=0; models C/L/A, 1 and 4 procs, restart at step 2/3; bit-by-bit compare | **restart determinism** |
| `run_horeka_launch_determinism.sh` | dev-gpu-h100 1x4 | same V256 with XLA autotune variants; bench 512 n1000 | **launch determinism** |
| `run_dist_sanity.sh` | dev-gpu-h100 1x4 | `pytests/_dist_sanity.py` | **dist sanity** |
| `run_dist_probe.sh` | dev-gpu-h100 1x4 | `pytests/_dist_callback_probe.py` + cgols D=128 DISTRIBUTED=1 END=0.01, CALLBACK_PARTITIONED 0/1 | **dist callback probe** |
| `run_cgols_bench.sh` | gpu-h200 8x4 | BENCH_STEPS=20 D=2048 auto split, `_bench`, no restart; exec multinode | **benchmark** |
| `run_dev.sh` | dev_accelerated-h100 1x4 | D=512, CREATE_IC if missing, then BENCH_STEPS=5 sharded | **dev smoke** |
| `ckpt1024_test.sh` | local | D=1024 (1,4,1,1) END=0.01 KEEP=2; then RESTART_FROM=latest STEP=3 | local restart test |
| `run_horeka_b_analysis.sh`, `run_horeka_convergence3d.sh`, `run_horeka_render_extract.sh` | HoreKa cpu, JAX_PLATFORMS=cpu | run `cgols_emission.py`, `cgols_cooling_length.py`, `cgols_b_wind.py`, `cgols_convergence_3d.py`, `cgols_render_extract.py` | checkpoint analysis |
| `run_with_watchdog.sh`, `run_ckpt_archiver.sh`, `_site_env.sh`, `horeka2_setup.sh` | | | infrastructure |

Port regression set: `run_dev.sh`; `run_horeka_restart_determinism.sh`; `run_horeka_launch_determinism.sh`;
`run_dist_sanity.sh` + `run_dist_probe.sh`; the two-node `run_horeka_fv_multinode_smoke.sh` /
`run_horeka_c2048_pretest.sh`; `run_horeka_fv_validate.sh`; `run_horeka_cluster_kernel_smoke.sh`; `run_cgols_bench.sh`;
`ckpt1024_test.sh`. Comparators: `cgols_fv_validate_compare.py` (frames + final states), the `compare.py` the determinism
scripts write into `cgols_logs/det_<job>/`.

---------------------------------------------------------------------------------------------------------------------

## 7. Other scripts that import the library

Every `import cgols` runs the module top (autocvd or distributed init, env parsing, `_ki02_setup`, split validation).

| script | astronomix / cgols symbols | class |
|---|---|---|
| `cgols_sensitivity.py` | `time_integration`, `ON_DEVICE`, `cgols.load_initial_conditions`; `config._replace(donate_state=False, progress_bar=False, monitor_diagnostics=False, activate_snapshot_callback=False, memory_analysis=False, snapshot_storage_mode=ON_DEVICE, weno_z=False)` (173-189); `jax.jvp`; emission (204) | **runs solver (forward AD)** |
| `cgols_sensitivity_avg.py` | as above + `weno_ad_frozen_weights` (93-96), emission maps; chained segments | **runs solver (jvp)** |
| `cgols_fv_fofc_census.py` | `restart_from_latest_checkpoint, time_integration, NATIVE_JAX, ON_DEVICE, finalize_config`; `cgols.build_config/build_external_potential/build_simulation_params`; patches private `_van_leer_integrator` (58) | **runs solver (FV native)** |
| `cgols_vl2_probe.py` | `runpy` of cgols.py, probe on private `_van_leer_pallas` (29) | **runs solver** |
| `cgols_analyse.py`, `cgols_mhd_static.py`, `cgols_mhd_initial_field.py` | `cgols.build_initial_conditions`, `build_config`, plot helpers | IC build |
| `cgols_mhd_field_evolution.py`, `cgols_paper_slices.py`, `cgols_mhd_compare.py`, `cgols_column_study.py` | `cgols.build_config` + helpers | config only |
| `cgols_model_c_check.py` | `cgols.build_config`, `finalize_config`, `simulation_helper_data`, private `_cgols_wind._cgols_wind`, `cluster_placement` (137-174, 348) | config + private wind kernels |
| `cgols_chemistry.py` | `_chemistry._krome_photo`, `_species_transport.restore_conserved_totals`, `chemistry_options.{KVAERNO5, SOURCE_COMPOSITION_FIXED}`, `setup_helpers.{attach_per_cell_kernel, build_chemistry_from_network_file, equilibrium_abundances}`, `emission.EmissionGas` (37-44, 645) | used inside the solver run |
| `cgols_chemistry_cooling_vs_model_b.py` | `SimulationConfig, SimulationParams, construct_primitive_state, finalize_config, get_registered_variables`, `_chemistry._chemistry.update_chemistry`, `_KI02GF12Model, TIGRESS_GAMMA_0`, `NATIVE_JAX, BackendConfig` (41-44) | runs chemistry operator |
| `cgols_cooling_operator_check.py` | `SimulationParams`, private `_cooling._cooling`, `cooling_options`, `NATIVE_JAX`, `load_loop_checkpoint`; `import cgols` (31-72) | runs cooling operator on checkpoints |
| `cgols_chemistry_steps.py` | `load_loop_checkpoint`, `get_helper_data`, `fuv_radiation_field`, `cgols.build_config` (123-208) | helpers on checkpoints |
| `cgols_cooling_length.py`, `cgols_subgrid_ranges.py` | `SimulationConfig, SimulationParams, get_registered_variables`, `_cooling._cooling`, `emission._interpolate_uniform_grid, ki02_ionisation_table`, `FINITE_DIFFERENCE`; `import cgols` | helpers on checkpoints |
| `cgols_emission.py`, `cgols_convergence_3d.py`, `cgols_render_extract.py`, `cgols_xray_recipe_variants.py` | `CodeUnits, SimulationConfig, get_registered_variables, FINITE_DIFFERENCE`, emission helpers (+ `cooling_rate_cie_parabolic, CIEParabolicParams`); tensorstore on checkpoints | config + helpers |
| `cgols_structure_3d.py`, `cgols_shell_fluxes.py` | `SimulationConfig, get_registered_variables, FINITE_DIFFERENCE` | config only (registry) |
| `cgols_setup_rotate.py`, `cgols_setup_render.py`, `cgols_mock_ifu.py` | `SimulationConfig, get_registered_variables, load_loop_checkpoint` | config + checkpoint loader |
| `cgols_cholla_compare.py`, `cgols_b_wind.py`, `cgols_density_floor.py`, `cgols_render.py` | CIE rate, `_KI02GF12Model`, `emission.cgols_xray_emissivity`, `CodeUnits` + emission | helpers |
| `cgols_ckpt_io_bench.py` | private `_snapshotting._orbax_storage`, `parallel.rank.barrier` (42-47) | Orbax multi-process I/O bench |
| `hlo_collectives.py`, `cgols_fv_precision.py`, `cgols_fv_riemann.py`, `cgols_sensitivity_rings.py`, `cgols_sensitivity_slide.py`, `cgols_outflow_rates.py`, `cgols_fv_vs_fd.py`, `cgols_fvfd_synthesis.py`, `cgols_cost_accuracy*.py`, `cgols_seed_scatter.py`, `cgols_scheme_convergence.py`, `cgols_diag_analyse.py` | none | frames / diag logs / caches / HLO text only |

---------------------------------------------------------------------------------------------------------------------

## 8. Reference results

Frames: `pytests/self_gravity/cgols/cgols_snapshots_<TAG>/frame_NNNN.npz` (61 frames; model C also `clusters.npz/.txt`),
some symlinked to `/export/scratch/bschuber/frames/`. Checkpoints: `/export/scratch/bschuber/cgols_checkpoints_<TAG>/<step>/`
(Orbax OCDBT; `data` -> `/export/scratch/bschuber/`). Final states: `/export/scratch/bschuber/final/cgols_final_state_<TAG>.npy`.
Logs: `cgols_logs/run_<TAG>_console.log`, `cgols_logs/cgols_diag_<TAG>.log` (per step: `t min_rho min_P max|v| max_T(code)
max_rho@(i,j,k) mass dM`).

| tag | frames | ckpt steps | final | logs | reproduce |
|---|---|---|---|---|---|
| A256 | local dir | 1-60 | yes | console (1 GPU, 1401 s), diag | `CGOLS_DIM=256 CGOLS_RUN_TAG=_A256 CGOLS_IC_MODE=insitu CGOLS_CHECKPOINT_KEEP=0 CGOLS_SHARD_SPLIT="(1, 1, 1, 1)" python cgols.py` (`run_series_local.sh` A) |
| A512 | scratch symlink | 1-60 | yes | console (1 GPU, 5.81 h, 20,831 steps), diag | same, `CGOLS_DIM=512`, tag `_A512` |
| B256 | local dir | 1-60 | yes | console (16.43 h), diag, `series_local_B256.log` | + `CGOLS_COOLING=1 CGOLS_COOLING_DT_LIMIT=0 CGOLS_COOLING_SUBCYCLES=32`, tag `_B256` |
| B512 (ki02) | **not on compgpu12** | - | - | - | analysed on JARVIS `~/asgard_work/emission_B` (memory `cgols-b-emission.md`); frames location UNVERIFIED. Old CIE run: `cgols_snapshots_legacy/B512_CIE`, `cgols_logs/legacy/` |
| C256 | local dir | 1-60 | yes | diag only | `CGOLS_FEEDBACK=clusters` + series defaults, tag `_C256` |
| C512 | scratch symlink | 4,8,...,60 | yes | console (6.14 h), diag | as C256, D=512; ckpt pattern implies KEEP=1 ARCHIVE_EVERY=4, not the series runner (UNVERIFIED) |
| A128fvf32 | local dir | none | none of that tag (`A128fv*.npy` exist) | diag | JUPITER: `CGOLS_SOLVER=fv CGOLS_DIM=128 CGOLS_RUN_TAG=_A128fvf32` (UNVERIFIED) |
| A512fvf32 | scratch symlink | 4,8,...,60 | yes | console (0.99 h, 16,281 steps), diag, `fofc_census_A512fvf32.log` | gpuq job 020, 2026-10-23: `CGOLS_SOLVER=fv CGOLS_DIM=512 CGOLS_RUN_TAG=_A512fvf32` + every-4th-frame ckpts (UNVERIFIED exact env) |
| chem256_v2 | scratch symlink | 57-60 | no | `run_chem256_v2.out/.start` (HEAD 324c9be; extra `CGOLS_CHEM_FUV=0`; network `react_galaxy_ism_plus_cr`) | `CGOLS_CHEM_FUV=0 ./run_chemistry_local.sh <gpu> 256 1 60 _chem256_v2` |
| chem256fuv_v3 | scratch symlink | 4,...,56, 57-60 | no | `run_chem256fuv_v3.out/.start` (HEAD 6bbf78f), diag | `CGOLS_CHEM_NETWORK=/export/scratch/bschuber/krome_networks/react_galaxy_ism_plus_cr_fuv_savin ./run_chemistry_local.sh <gpu> 256 1 60 _chem256fuv_v3` (`cgols_logs/start_chem256fuv_v3_when_free.sh:36-37`) |

Cost records (steps, s/step, sources): `cost/cgols_cost_table.json` cells `FD|A|256`, `FD|A|512`, `FD|B|256`, `FD|C|256`,
`FD|C|512`, `FV|A|128`, `FV|A|512`, `FD|Bchem|256`; `cost/COST_TABLE.md`; raw `cost/incoming/ingested/*.json`.

Comparison-number scripts (no solver): `cgols_outflow_rates.py` (outflow through +-Z_CUT from `mdot_z`);
`cgols_fv_vs_fd.py --fd-frames --fv-frames --fd-log --fv-log` (5/8 kpc outflow peak and 40-75 Myr mean, steps, mass
budget, slice differences); `cgols_fv_validate_compare.py [--pair REF TEST]` (frame + final-state relative differences);
`cgols_model_c_compare.py`; `cgols_analyse.py` (profiles, animation, time series from the final .npy);
`cgols_convergence_3d.py`, `cgols_structure_3d.py`, `cgols_shell_fluxes.py` (3D from checkpoints); `cgols_emission.py`
(L_X, H-alpha); `cgols_fvfd_synthesis.py`, `cgols_cost_accuracy.py`, `cgols_seed_scatter.py` (FD/FV tables);
`cgols_fv_precision.py` (parses diag logs).

---------------------------------------------------------------------------------------------------------------------

## 9. Tests outside `cgols/` added since `0b40b327` (15 files, all new, +6857 lines)

| file | covers |
|---|---|
| `pytests/_dist_callback_probe.py` | multi-process TO_DISK frame-callback hang probe (job 67285); `run_dist_probe.sh` |
| `pytests/chemistry/chemistry_multidevice.py` | carbox thermochemistry in a sharded periodic box |
| `pytests/chemistry/krome_cgols_conditions.py` | KROME network at CGOLS conditions |
| `pytests/chemistry/test_dust_heating.py` | photoelectric heating only in neutral gas |
| `pytests/chemistry/test_fd_species_transport.py` | FD species transport + reaction step |
| `pytests/chemistry/test_krome_network.py` | KROME-format reader |
| `pytests/chemistry/test_radiation_field.py` | per-cell radiation field |
| `pytests/chemistry/test_unfinished_cells.py` | `count_unfinished_cells` |
| `pytests/chemistry/test_warp_stiff_solver.py` | Warp Rosenbrock23 chemistry solver |
| `pytests/cooling/cie_cooling.py` | `CIE_PARABOLIC`, `TOTAL_NUMBER_DENSITY`, subcycling; imports `cgols.cooling_lambda_cgs` |
| `pytests/emission/test_emission_kernels.py` | `analysis_helpers/emission.py` |
| `pytests/hydrodynamics/diagnostics_interval.py` | `monitor_diagnostics_interval` (Sod) |
| `pytests/hydrodynamics/test_fuv_point_source_heating.py` | `fuv_point_source_heating`, `FUVSourceParams` |
| `pytests/hydrodynamics/test_ki02_gf12_cooling.py` | `ki02_gf12_cooling`, heating factor |

(`pytests/_dist_sanity.py`, used by `run_dist_sanity.sh`, predates `0b40b327`.)

---------------------------------------------------------------------------------------------------------------------

## 10. Easy to lose in a port

Ordering
1. Env before jax: mem fraction (85), `JAX_ENABLE_X64` (100-102); `jax_enable_x64` update after imports (422).
2. `jax.distributed.initialize` with raw jax before `import astronomix` (189-226). Check upstream import side effects
   (`UP:option_classes/simulation_params.py:26-58` still has module-level `jnp.array([])` defaults).
3. Shardy off (261-262) + runner `JAX_USE_SHARDY_PARTITIONER=false` (integer mesh axis names).
4. `jax.make_mesh(..., axis_types=(AxisType.Auto,)*4)` (4528-4531): Explicit mode breaks the solver's `jnp.pad`.
5. Mesh before IC build and restore (4517-4518).
6. Rank-0 wipe, then collective `barrier` before the driver's `latest_step` (3488-3501); never a collective behind RANK0.
7. IC `jnp.save` before `time_integration` (`donate_state=True` consumes it) (4492-4496).
8. `process_allgather` on all ranks before the rank-0 save (4694-4700).

Config handling
9. `grid_spacing` set by hand pre-finalize (2741), because the IC is built before `finalize_config`; guarded in `_ic_axes` (2771-2779).
10. `finalize_config` once per path (3370, 3401, 4558); afterwards only `_replace(num_snapshots=remaining)` (4616). The
    restart path finalizes with a hand-built shape `(num_vars, D, D, 2D)` (4552-4558); `num_vars` includes the dual-energy
    variable (upstream: from `solver_config.dual_energy`, `UP:variable_registry/registered_variables.py:364`). FV states
    have one variable fewer than FD (`cgols_sensitivity_avg.py:90`).
11. Conditional kwargs keep default configs byte-identical (2590, 2608, 2692, 2723-2724, 2732, 2467-2473): config is a
    static jit argument.
12. `progress_bar`/`monitor_diagnostics` not rank-dependent (2597-2602).
13. `pallas_block_shape=(4,4,8)` explicit (upstream default differs); `_validate_shard_split` uses it.
14. FV ghost layer above minimum only when the split needs it (1474-1531): needed by the sharded VL2 Pallas stage.

Old-API defaults relied on
15. FD 3D non-periodic: finalize sets `GHOST_CELLS, num_ghost_cells=4` (lib:`option_classes/simulation_config.py:1663-1664`); the callable slices with it.
16. FD: RK4_LSRK must be set explicitly as `LSRK4`, else SSPRK54 (one more register; OOM at 512^2x1024 per 2433-2437).
17. FV VL2 + external potential: fork keeps `SIMPLE_SOURCE` (cell-centred source after each stage; keeps the fused Pallas
    stages; lib:`simulation_config.py:1503-1517`). **Upstream forces ATHENA_SECOND_ORDER for any gravity with VL2**
    (`UP:option_classes/simulation_config.py:1640-1650`): different FV numerics, Pallas path UNVERIFIED.
18. FV PLM: limiter VAN_LEER and HLLC are finalize defaults in the fork (lib:1540-1548); set them explicitly upstream.
19. `gravity_config.gravity` derived from `external_potential` in finalize (lib:1461-1464).
20. `PositivityConfig`: `per_step_mode=NONE` (FD), `clamp_in_estimates=True` (same upstream).
21. `weno_epsilon=1e-7`, `dual_energy_eta=1e-3`: module constants upstream, same values (`UPtool:94`).
22. `exact_end_time=True` (restart identity); `use_max_adaptive_timestep=True` (fork-only, meaning UNVERIFIED);
    `random_seed=42` (fork top-level, upstream in `TurbulenceDrivingConfig`); `halo_exchange` fork string
    `"pair_all_to_all"` vs upstream int `PAIR_ALL_TO_ALL` (same default); `numerical_precision` set by finalize from x64
    (lib:1382-1385).
23. Params floors 1e-4 / 1e-5 explicit (upstream default 1e-14).

Float32 guards
24. `T_factor` as one constant (k_B, m_p in code units underflow in fp32) (1583-1588); `_kelvin_to_code_temperature`
    (1603-1615; a literal 1e4 floor would disable cooling).
25. `dx = config.grid_spacing` (Python float) instead of coordinate differences (2879-2883); `_ic_axes` reproduces
    `get_helper_data` cell centres (2759-2784).
26. fp64 upcast of fp32 IC files (3392-3400); frames always fp32; chemistry requires x64 (1249).

Library behaviour assumed (missing or different upstream, Sec. 5f)
27. TO_DISK calls the callable after each checkpoint save and once at t_start on a cold start; pruning relies on the order (3559-3563).
28. Callable gets the padded state (3435-3447).
29. Checkpoint numbering from a multi-process-safe `latest_step`; frame numbering from files (3507-3511).
30. `restart_from_latest_checkpoint` -> `LoopState(key, forcing)`; upstream `driving_state`.
31. `params.gravitational_potential` sharded (fork `_place_params_on_mesh`); upstream replicated (2048 blocker).
32. [diag] line + `ASTRONOMIX_DIAG_LOG` (4498-4509): parsed by `cgols_fv_vs_fd.py`, `cgols_fv_precision.py`,
    `cgols_fvfd_synthesis.py`, `cgols_diag_analyse.py`; runner watchdogs watch output age.
33. Fork-only modules/fields the driver needs: `_cgols_wind` (+ cluster placement), extended `_cooling` (operator split,
    subcycling, FUV, ki02gf12, tabulated, Pallas subcycling), `_chemistry`, `analysis_helpers/emission.py`,
    `parallel/rank.py`, `OPEN_BOUNDARY_DIODE`, `PPM`, `host_helper_data`, `monitor_diagnostics(_interval)`.
34. `host_helper_data=True` for file-IC runs <= 1024 (bit-identical eager geometry) vs False insitu (2560-2574).
