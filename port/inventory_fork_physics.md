# Inventory: fork physics modules to re-attach to upstream

Read-only survey, 2026-12-13. Fork = `/export/home/bschuber/astronomix` at e876fe23 (`main` HEAD is 7e6f28aa; it only
touches `pytests/self_gravity/cgols/*.sh` and one runner, so every `astronomix/` line number below is the same at e876fe23).
Base = 0b40b327. Upstream target = `/export/scratch/bschuber/worktrees/port_upstream` at 4e18d3a.
Paths without a prefix are relative to `astronomix/` of the fork. `UP:` marks a path/line in upstream.
UNVERIFIED = read from code, not run or traced to the end.

---

## 0. The upstream attachment points (what a module can hook into)

| Mechanism | Where (upstream) | Limits that matter for our modules |
|---|---|---|
| In-stage source `explicit_sources(conserved_state, dt, gamma, config, params, helper_data, registered_variables, density_fluxes=None, density_increment=None, primitive_state=None)` | `UP:_modules/_explicit_sources.py:111-217`; called in every FD stage (`UP:_finite_difference/_time_integrators/_ssprk.py:252,529,676,799,1035,1495,1509`) and every FV integrator incl. VL2 and after the fused Pallas stage (`UP:_finite_volume/_integrators.py:142-182 _add_explicit_sources`, used at 310,332,374,410,481,641,643); returns dU over dt | **no time argument**; gate `has_explicit_sources` :73-82; order wind → cooling → gravity → viscosity → conduction → resistivity, cooled primitive feeds the later terms (:190-191) |
| Per-step `per_step_updates(primitive_state, dt, config, params, helper_data, registered_variables, current_time)` | `UP:_modules/_per_step_updates.py:120-195`; called in `advance()` `UP:time_stepping/time_integration.py:907-915`, `current_time = time + step_size` (END of step), BEFORE `_evolve_state_fv/fd`, inside step retry | order 1D wind → `config.per_step_update` → HARD_FLOOR. No PRNG key, no carry, no post-hydro slot |
| User callable `per_step_update(primitive_state, dt, current_time, config, params, helper_data, registered_variables)` | `UP:option_classes/simulation_config.py:976`; params `UP:option_classes/simulation_params.py:146 per_step_update_params` | one callable (modules must be composed); helper_data has only what built-in modules request |
| dt limits | `UP:_finite_difference/_timestep.py:90 _apply_parabolic_and_source_limits(dt_cfl, primitive_state, grid_spacing, gamma, config, params, registered_variables, C_CFL)` (also FV, `UP:_finite_volume/_timestep.py:242-270`); dispatch `UP:time_stepping/time_integration.py:805-856` | no helper_data/time there; explicit-cooling limit :150-180 lacks the heating tables |
| Loop carry | `UP:time_stepping/time_integration.py:119-132 LoopState(primitive_state, driving_state=None)` | our `key`, `forcing`, `chemistry_clock` gone |
| Helper data | `UP:data_classes/simulation_helper_data.py:85-170` | same field names (`cell_centers_x/y/z`, `r`); add our requirements |
| Passive scalars | `UP:variable_registry/registered_variables.py:136-145,376-386` (block behind everything, every scheme); `UP:_fluid_equations/_passive_scalars.py:359 advect_passive_scalars`, `:532 split_off…`, `:580 reattach…`, bounds `config.passive_scalar_config.bounds` (:679-711) | no element restoration, no source-composition mixing |
| Pallas helpers | `UP:_pallas_helpers.py`: `_pallas_call_sharded` :893, `diffable_pallas_call_n` :1269, `_as_3tuple_block_shape` :164, `_pallas_compiler_params` :209, `pallas_mesh_context` :337, `_current_pallas_mesh/_spec` :380/:385, `_spatial_sharded_axes` :553, `_default_state_pspec` :585, `_resolve_state_pspec` :604, `_with_string_axis_names` :795, `shard_map` :42-44 — all present with the kwargs we use | untiled shard extents raise (:285-307) where our dc99fae5 pads (dc99fae5 not in upstream) |

Common to all modules: our two hook files `_modules/_iteration_level_updates.py` and `_modules/_time_integrator_sources.py` are
deleted upstream; `time_stepping/time_integration.py` is rewritten. Our per-step order (both solvers) is in §6.

---

## 1. CGOLS wind + cluster injection (`_modules/_cgols_wind/`, NEW, native only)

Commits: d0ef433d (central sphere), 5332441a (onset dt limit), b3eb0722 (clusters, model C), 35b9f05a / 36bd8971 (presets,
momentum modes, co-rotation), 23afc36e (smooth disk), 12ccef53 (per-cluster volumes via `lax.map`, memory), 13df1135
(local-box kernel for ~1000 clusters), 2bedf225 (VL2 FV call site).

### 1.1 Purpose and entry points
Chevalier & Clegg starburst feedback as in CGOLS (Schneider & Robertson 2018): mass and thermal energy at uniform volumetric
rates `Mdot/V`, `Edot/V` into a 300 pc sphere with a one-cell linear edge taper normalised so the total is exact; rates from a
piecewise-linear time schedule. Model C: the same totals shared over cluster spheres (slots × occupants, re-drawn, optionally
orbiting), with three momentum conventions; `SMOOTH_DISK` is the N→∞ limit `Sigma(R) h(z)`. No momentum injected (central):
momentum scaled by `sqrt(rho_new/rho_old)` so exactly Edot becomes heat.

Verbatim signatures:
- `_cgols_wind.py:75-84` `@partial(jax.jit, static_argnames=["config", "registered_variables"]) def _cgols_wind_source(cgols_wind_params: CGOLSWindParams, conserved_state: STATE_TYPE, dt: Float[Array, ""], current_time: Union[float, Float[Array, ""]], config: SimulationConfig, helper_data: HelperData, registered_variables: RegisteredVariables) -> STATE_TYPE`
- `_cgols_wind.py:848-858` `@partial(jax.jit, static_argnames=["config", "registered_variables"]) def cgols_wind_time_step_limit(cgols_wind_params: CGOLSWindParams, primitive_state: STATE_TYPE, current_time, C_cfl, gamma, config: SimulationConfig, helper_data: HelperData, registered_variables: RegisteredVariables) -> Float[Array, ""]`
- host side `_cgols_wind/cluster_placement.py:180` `def draw_cluster_schedule(settings: ClusterPlacementSettings, angular_velocity: Optional[Callable[[float], float]] = None) -> CGOLSClusterParams`; `:289` `def cholla_cluster_schedule(settings, angular_velocity=None) -> Optional[CGOLSClusterParams]` (replays Cholla's glibc `srand/rand`, `_glibc_rand` :276 via ctypes, returns None off glibc); `:356 cluster_table`, `:374 cluster_positions` (host mirror of the selection); `cgols_wind_options.py:68 cluster_box_cells(cluster_radius, grid_spacing) -> int` = `ceil(2R/dx)+3`.
- internals: `_smooth_disk_profile` :169, `_cluster_injection_profile` :243, `_local_box_fields` :434, `_cluster_profile_local_boxes` :583, `_cgols_cluster_source` :706, `_cgols_cluster_source_comoving` :810.

### 1.2 Options (`cgols_wind_options.py`)
Static `CGOLSWindConfig` (`SimulationConfig.cgols_wind_config`, `option_classes/simulation_config.py:1165`):

| Field (line) | Type, default | Meaning |
|---|---|---|
| `cgols_wind` :98 | bool, False | switch |
| `timestep_limit` :105 | bool, False | add `cgols_wind_time_step_limit` to dt (cgols.py default on, `CGOLS_WIND_DT_LIMIT=1`) |
| `injection_geometry` :111 | int, `CENTRAL_SPHERE`=0 | `CLUSTER_SPHERES`=1, `SMOOTH_DISK`=2 (3D Cartesian only) |
| `cluster_overlap` :115 | int, `CLUSTER_OVERLAP_SUM`=0 | `CLUSTER_OVERLAP_UNION`=1 |
| `cluster_momentum` :121 | int, `CLUSTER_MOMENTUM_SCALE`=0 | `_REST`=1 (Cholla), `_CLUSTER`=2 (ejecta move with the cluster; smooth disk uses `circular_velocity`) |
| `cluster_kernel` :125 | int, `CLUSTER_KERNEL_FULL_GRID`=0 | `CLUSTER_KERNEL_LOCAL_BOX`=1 (SUM only) |
| `cluster_box_cells` :131 | int, 0 | cube size of the local kernel; static (array shape); too small ⇒ NaN source (deliberate) |

Runtime `CGOLSWindParams` (`SimulationParams.cgols_wind_params`, `option_classes/simulation_params.py:150`), all code units:
`injection_radius` :234 (0.3), `schedule_times` / `schedule_mass_rates` / `schedule_energy_rates` :237-243 (knots, `jnp.interp`,
clamped outside), `clusters: CGOLSClusterParams` :246, `smooth_disk: CGOLSSmoothDiskParams` :249.
`CGOLSClusterParams` :134-182: `cluster_radius` (0.15), `birth_times`, `radii`, `azimuths`, `heights`, `angular_velocities`,
`rate_fractions`, all `(num_occupants, num_slots)`; `num_slots` is a shape ⇒ effectively static (unrolled loop).
`CGOLSSmoothDiskParams` :185-219: `radii`, `surface_density`, `circular_velocity`, `heights`, `vertical_profile` tables.
Also reads `SimulationParams.C_cfl`, `.gamma` (dt limit). Host settings `ClusterPlacementSettings` `cluster_placement.py:49-103`
(num_clusters 8, radius 0.15, start/lifetime/end, redraw, radial/vertical profiles, min_separation, mass function, seed).

### 1.3 State it needs
- Registry: reads/writes `density_index`, `momentum_index.x/y/z`, `energy_index` of the conserved state; builds the source by
  `jnp.stack` over `conserved_state.shape[0]` rows (cluster path :788-807, :834-845) so rows without a source (dual-energy,
  scalars, B) stay zero. Central path uses `.at[].set` (:138-164).
- Helper data: `r` (central sphere; `data_classes/simulation_helper_data.py:156-161`); `cell_centers_x/y/z` (clusters and smooth
  disk; :180-190). All on the padded grid (`helper_data_pad`).
- Persistent state: none in the loop; the cluster schedule is a fixed table in params built once on the host with a seeded numpy
  RNG (reproducible). Box centre = `config.box_size/2` is the cylinder origin (:199-201, :324-326).
- Units: everything in code units; conversion to code units happens in `pytests/self_gravity/cgols/cgols.py`
  (`build_cgols_wind_params`, presets).

### 1.4 Call sites in our fork
| Solver | Where | When | Form |
|---|---|---|---|
| FD | `_modules/_time_integrator_sources.py:196-205` inside `_time_integrator_sources` (every RK stage, via `_ssprk.py:491,816,1048,1545,1560`) | gated `cgols_wind and solver_mode == FINITE_DIFFERENCE`; after the stellar wind, before cooling/gravity/viscosity/conduction | dU·dt (`dt` = stage-effective), evaluated on the stage conserved state; schedule at **start-of-step** time `current_time` threaded `time_integration.py:1118-1127 → _finite_difference/_state_evolution/_evolve_state.py:96,338,397 → _ssprk.py` |
| FV (VL2 only) | `_finite_volume/_state_evolution/_van_leer_integrator.py:1059-1146 _add_stage_sources`, wired at :1542-1560 for both VL2 stages (0.5 dt then dt), also after the fused Pallas stage | `_uses_stage_sources` :1016-1018; evaluated on `W_stage` converted to conserved, added to `U_new` | same dU; start-of-step time in both stages |
| FV non-VL2 | refused: `option_classes/simulation_config.py:1609-1612` raises | | |
| dt limit FV | `time_stepping/time_integration.py:948-967` | after `_cfl_time_step` / `_source_term_aware_time_step`, before the cooling limit, `stop_gradient` | `min(dt, limit)` |
| dt limit FD | `time_stepping/time_integration.py:1013-1033` | after `_cfl_time_step_fd(_hydro)`, before cooling limit | same |
| species composition | `_modules/_time_integrator_sources.py:66-122 _density_added_by_sources` (FD only), used by `_evolve_state.py:163-171` | once per step, start-of-step time | density row only |

dt limit formula (`:893`): `dt <= (C_cfl dx)^(2/3) / (gamma(gamma-1) q_max)^(1/3)`, `q = Edot*S/rho`; `+inf` while Edot = 0.

### 1.5 Backend / sharding
Native JAX only, no Pallas kernel. Profile is elementwise from replicated 1D axes plus one global reduction per cluster ⇒ shards
under GSPMD without gathers (:266-268). `CLUSTER_KERNEL_LOCAL_BOX` explicitly runs in a `shard_map` over the active Pallas mesh
(`_current_pallas_mesh/_current_pallas_spec/_default_state_pspec/_with_string_axis_names/_spatial_sharded_axes`, :628-703),
needs one mesh axis per array axis, even splits, block ≥ cube (:642-659), uint32 sort keys (:658). Bit-reproducible by design:
stable sort + segmented `associative_scan` + one scatter, no scatter-add of unsorted cubes (:449-462, :549-580).

### 1.6 Dependencies on code upstream deleted/changed
- Hook files `_time_integrator_sources.py`, `_iteration_level_updates.py` (gone).
- VL2 `_add_stage_sources` (our `_van_leer_integrator.py`) — upstream FV is rewritten; equivalent slot is `UP:_finite_volume/_integrators.py:_add_explicit_sources` (same "evaluate at stage state, add to new conserved state" semantics).
- `current_time` plumbing through `_evolve_state_fd/_fv` and all integrators — upstream evolve functions take no time
  (`UP:_finite_difference/_evolve_state.py:78-87`).
- `config.time_integrator` (our VL2 check) → upstream `config.solver_config.time_integrator`.
- No dependency on deleted cooling code.

### 1.7 Proposed attachment upstream
| Piece | Upstream mechanism | Notes |
|---|---|---|
| `_cgols_wind_source` | add a branch to `explicit_sources` (`UP:_modules/_explicit_sources.py:155-164`, next to the 3D stellar wind) and to `has_explicit_sources` (:73-82) | gives FD **and every FV integrator** (drop our VL2-only check). Does NOT fit cleanly: needs the simulation time, which `explicit_sources` does not get. Two options: (a) add `current_time` to `explicit_sources` and thread it through `_evolve_state_fd/_fv` and the 14 call sites listed in §0; (b) recommended: in `advance()` (`UP:time_stepping/time_integration.py:894`) pass `params._replace(cgols_wind_params=...._replace(current_time=time))` (new runtime field), since our schedule is sampled at start-of-step time in every stage anyway. (b) also allows precomputing the time-only cluster profile once per step instead of once per stage (perf; one extra field of memory). |
| `_density_added_by_sources` | wherever the species transport ends up (see §3.7) | needs the same time |
| `cgols_wind_time_step_limit` | insert after the estimator block in `_step` (`UP:time_stepping/time_integration.py:805-856`) | `_apply_parabolic_and_source_limits` has no helper_data/time, so it does not fit there |
| helper-data requirements | `UP:data_classes/simulation_helper_data.py:106` | `r` for central sphere; `cell_centers_x/y/z` for clusters/smooth |
| config/params | `cgols_wind_config` in `SimulationConfig`, `cgols_wind_params` in `SimulationParams` | |

### 1.8 Tests / reference checks
- `pytests/self_gravity/cgols/cgols_model_c_check.py` (CPU, seconds): every `CGOLS_CLUSTER_*` option incl. local kernel and smooth
  disk; injected mass/energy = `Mdot dt`/`Edot dt` to float32 rounding, kinetic energy / momentum conventions. Best acceptance test.
- `pytests/self_gravity/cgols/cgols_cluster_n1000_compare.py`, `cgols_cluster_number_scaling.py` (analysis of runs; UNVERIFIED as tests).
- Central sphere: no dedicated test script in the repo (the conservation test described in the stale notes `_cgols_wind.py:897-952` is not committed). A 32³ `cgols.py` smoke with `CGOLS_WIND=1` is the practical check.

---

## 2. Cooling (`_modules/_cooling/`, MODIFIED + NEW)

Commits: 60070130 (CIE curve, sub-cycled integrator, operator split), c9e00b3d / 656c21a9 (KI02 + GF12, PR #8, T-dependent heating),
339c20bf (heating in the sub-cycled update + FUV point sources), 9fd97af5 (`uniform_log_tables`), 950ebd8c (slab / Jeans
attenuation), 35d94f3d (disk SF FUV + line of sight), cd1be44e (fixed-trip E1), 9394f1b3 (FUV geometry cache), 5c0d55a6
(Pallas kernel), c56c6dd4 (`TABULATED_EXACT_COOLING`), 03bb73f1 (`fuv_radiation_field` factored out for chemistry), 5332441a
(dual-energy g follows operator-split cooling).

### 2.1 Purpose and entry points
`dE/dt = n Gamma(T) f(T) J/J0 - n_a n_b Lambda(T)` on the rescaled temperature `T~ = P/n`. New curves: CGOLS piecewise-parabolic
CIE (Eq. A4, Cholla `CIE_cool`), KI02 + Gnat & Ferland 2012 in TIGRESS conventions with `1 - x_HII(T)` heating factor and exact
`mu(T)` mapping. New integrators: sub-cycled forward Euler (Cholla 1 % rule, with heating and equilibrium root-finding),
tabulated exact (Townsend-like with heating, fixed cost), fused Pallas kernel of the sub-cycled one. New: n² vs n_e n_H
density convention, per-cell FUV heating (point sources, dust attenuation, disk Kennicutt–Schmidt), cooling-time dt limit,
`COOLING_OPERATOR_SPLIT` placement, `COOLING_FLOOR_CLIP`.

Verbatim signatures (`_modules/_cooling/_cooling.py`):
- `:1549-1568` `@partial(jax.jit, static_argnames=("cooling_config", "registered_variables", "grid_spacing", "backend_config")) def update_pressure_by_cooling(primitive_state: STATE_TYPE, registered_variables: RegisteredVariables, cooling_config: CoolingConfig, simulation_params: SimulationParams, time_step: float, grid_spacing: float = 0.0, helper_data=None, time: float = 0.0, backend_config=None) -> STATE_TYPE` — superset of the upstream signature (`UP:_modules/_cooling/_cooling.py:550-557`), compatible positionally.
- `:1867-1873` `@partial(jax.jit, static_argnames=("config", "registered_variables")) def cooling_time_step_limit(primitive_state: STATE_TYPE, config: SimulationConfig, simulation_params: SimulationParams, registered_variables: RegisteredVariables) -> Float[Array, ""]` = `max_thermal_energy_fraction * min(t_cool)` over cells above the floor.
- `:1473-1481` `def fuv_radiation_field(density, pressure, fuv_source_params: FUVSourceParams, attenuation: int, disk_source: bool, helper_data, time: float) -> FIELD_TYPE` (shared with chemistry); pieces `fuv_heating_factor` :1266, `_exponential_integral_e1` :1322, `_slab_factor` :1361, `fuv_line_of_sight_factor(fuv_source_params, cell_centers_x, cell_centers_y, cell_centers_z)` :1369, `fuv_disk_field` :1403, `fuv_attenuation_factor` :1427.
- `:876-897` `update_temperature_subcycled(density, temperature, time_step, hydrogen_mass_fraction, metal_mass_fraction, gamma, cooling_curve_config, cooling_curve_params, floor_temperature, max_subcycles=16, max_fractional_temperature_change=0.01, mean_molecular_weight=0.0, with_heating=False, heating_rate=0.0, heating_log10_T_table=None, heating_factor_table=None)`; `cooling_time` :292; host `tabulated_cooling_from_curve(cooling_curve_config, cooling_params, psi_minimum, psi_maximum, num_psi=512, refinement=2)` :1933.
- `_cooling_tabulated.py`: `build_tabulated_cooling(temperature_nodes, cooling_rate_nodes, heating_factor_nodes, psi_minimum, psi_maximum, num_psi=512, dtype=np.float32)` :68 (host, float64); `update_temperature_tabulated(density, temperature, time_step, gamma, prefactor, heating_rate, tables)` :258.
- `_cooling_pallas.py`: `update_temperature_subcycled_pallas(...)` :93-110 (args of the native one + `backend_config`); `_subcycled_cooling_pallas_supported(density, cooling_config, backend_config, with_heating, heating_factor_table)` :42.
- `_cooling_tables.py`: `cie_parabolic_cooling(code_units) -> CIEParabolicParams` :86; `ki02_gf12_cooling(code_units, hydrogen_mass_fraction, metal_mass_fraction, zprime=1.0, heat_ratio=1.0, log10_T1_min=0.9, log10_T1_max=9.0, dlog10_T1=0.01, log10_T_blend=4.2, dlog10_T_blend=0.05) -> KI02GF12Cooling` :550 (struct :380: `cooling_curve_params, heating_rate, heating_log10_T_table, heating_factor_table, floor_temperature, T1_to_code`); `ki02_gf12_temperature(T1, zprime=1.0)` :532; data `_modules/_cooling/data/gf12_cie_asplund09.npz` (:377).
- Changed: `get_effective_molecular_weights` :86 (+`mean_molecular_weight=0.0` override, :114), `get/pressure/temperature` converters pass it; new `_volumetric_cooling_prefactor` :262, `_uniform_log_bin` :393; `_evaluate_piecewise_power_law` :411 branch-free; `_cooling_rate` :590 (+CIE :631); `dtemperature_dt` :743 (+heating factor table :797-815).

### 2.2 Options
Static `CoolingConfig` (`cooling_options.py:202-269`), fields added by us marked +:

| Field | Type, default | Meaning |
|---|---|---|
| `cooling` | bool, False | switch (base) |
| `cooling_method` | int, `IMPLICIT_COOLING`=2 | +`SUBCYCLED_EXPLICIT_COOLING`=3, +`TABULATED_EXACT_COOLING`=4 (:34-38) |
| `cooling_curve_config` | `CoolingCurveConfig` | see below |
| +`cooling_placement` :219 | int, `COOLING_IN_RK_STAGES`=0 | `COOLING_OPERATOR_SPLIT`=1 (production) |
| +`floor_mode` :222 | int, `COOLING_FLOOR_REVERT`=0 | `COOLING_FLOOR_CLIP`=1 (production; hard floor, also lifts cells that started below) |
| +`max_subcycles` :227 | int, 16 | fixed `fori_loop` trips (cgols uses 32) |
| +`max_fractional_temperature_change` :231 | float, 0.01 | per sub-cycle (static because it sits in the config) |
| +`cooling_timestep_limit` :235 | bool, False | `cooling_time_step_limit` in dt |
| +`fuv_point_source_heating` :241 | bool, False | per-cell heating × J/J0 |
| +`fuv_attenuation` :247 | int, 0 | `FUV_ATTENUATION_NONE/SLAB/LOCAL_JEANS/LINE_OF_SIGHT` = 0..3 (:273-283) |
| +`fuv_disk_source` :252 | bool, False | add KS disk field |
| +`cache_fuv_geometry` :261 | bool, False | LOS factor computed once per integration call |
| +`pallas_subcycling` :269 | bool, False | opt-in Pallas kernel |

`CoolingCurveConfig` :177-199: `cooling_curve_type` (+`CIE_PARABOLIC`=6 :29), `cooling_net_config`, +`density_convention`
(`ELECTRON_HYDROGEN_DENSITY`=0 default / `TOTAL_NUMBER_DENSITY`=1, :41-42; factor ~4.30), +`uniform_log_tables` (bool).

Runtime `CoolingParams` (`SimulationParams.cooling_params`) :352-461: base fields `hydrogen_mass_fraction`, `metal_mass_fraction`,
`floor_temperature` (rescaled T~, NOT Kelvin, :365-372), `resolution_limiter_alpha`, `clamp_to_floor`, `max_cooling_fraction`,
`heating_rate`, `cooling_curve_params`; added: `mean_molecular_weight` :377 (0 = derived), `max_thermal_energy_fraction` :381
(0.1), `heating_log10_T_table` / `heating_factor_table` :446-449 (empty = f≡1; table shape is a trace-time switch),
`fuv_source_params: FUVSourceParams` :453, `tabulated_cooling: TabulatedCoolingParams` :461.
`FUVSourceParams` :286-349: `source_positions (n,3)`, `source_weights`, `softening_length`, `luminosity_times/values`
(A(t)=L/(4πJ0)), `background` 0.0024, `dust_opacity`, `jeans_sound_speed_squared_cap`, `gravitational_constant`, `los_tau_table`,
`los_r_spacing`, `los_z_min`, `los_z_spacing`, `disk_sfr_coefficient`, `disk_sfr_index` 1.4, `los_factor_cache` (empty = off;
filled by the time integrator). `CIEParabolicParams` :106-149 (two log10 unit shifts + published coefficients).
`TabulatedCoolingParams` `_cooling_tabulated.py:42-65`. Also reads `SimulationParams.gamma`, `.minimum_density`,
`.minimum_pressure` (dt limit with `positivity_config.clamp_in_estimates`, `_cooling.py:1901-1903`).

### 2.3 State it needs
- Registry: `density_index`, `pressure_index` (writes pressure only, `:1856`). With dual energy the caller must reset
  `internal_energy_index` row to `p/(gamma-1)` (done in `_iteration_level_updates.py:157-163`).
- Helper data: `cell_centers_x/y/z` when `fuv_point_source_heating` (`simulation_helper_data.py:192-197`); padded grid.
- Persistent: `los_factor_cache` filled once per integration call in `time_integration.py:879-901` (`step_params`); tabulated
  tables, KI02 tables, LOS tau table built on host at setup (cgols.py). No loop carry.
- Units: all rescaled code units; conversions in `cie_parabolic_cooling` (log shifts inside the exponent, float32-safe),
  `ki02_gf12_cooling` (T1 = T/mu rows, Lambda pre-scaled for the n_e n_H kernel form, `floor_temperature = T1_to_code*10`).

### 2.4 Call sites in our fork
| Placement | Solver | Where | When / form |
|---|---|---|---|
| `COOLING_IN_RK_STAGES` | FD | `_time_integrator_sources.py:213-252` | every RK stage; on primitive from the stage conserved state; dU = conserved(cooled) − conserved_state; `time=current_time` (**start of step**) for FUV; `backend_config` NOT passed ⇒ Pallas kernel never used here |
| `COOLING_IN_RK_STAGES` | FV | `_iteration_level_updates.py:348-356` via `_apply_cooling` :73-109 | **once per step, before the hydro** (not in stages despite the name), after CR injection, before chemistry; `time = current_time - 0.5 dt` = mid-step; passes `backend_config` |
| `COOLING_OPERATOR_SPLIT` | both | `_iteration_level_updates.py:112-165 _post_step_updates`, called from `time_integration.py:1129-1138` inside `advance()` | **after** `_evolve_state_fv/fd`, Lie splitting, mid-step time `time + 0.5 step_size`; then g sync; inside step retry; before the FV NaN backstop and the end-of-step density floor |
| dt limit | FV | `time_integration.py:970-985` | after the wind limit; `stop_gradient` |
| dt limit | FD | `time_integration.py:1037-1052` | after the wind limit |
| explicit-cooling dt limit (base) | FD | `_finite_difference/_timestep_estimation/_timestep_estimator.py:144-182` | only `EXPLICIT_COOLING`; we added the heating tables (:175-176); does not pass `mean_molecular_weight` (inconsistency, harmless when it is 0) |
| FUV cache | both | `time_integration.py:879-901` | once per `_integrate_core` call, only LOS + cache flag |

### 2.5 Backend
- Native = source of truth: `update_temperature_subcycled(..., with_heating=True)` (`_cooling.py:951-1066`).
- Pallas: `_cooling_pallas.py` (header says generated by `pallasify`; do not hand-edit). Dispatched from
  `update_pressure_by_cooling` :1734-1759 when `_subcycled_cooling_pallas_supported` (:42-90): `pl` importable, backend
  `PALLAS`, `pallas_subcycling`, `PIECEWISE_POWER_LAW` + `uniform_log_tables`, `with_heating`, heating table ≥2 entries, 3D,
  not x64 unless `pallas_interpret`, padded shape divisible by the block. AD goes through the native branch
  (`diffable_pallas_call_n`, :241-245); all traced values are primals (custom-JVP must not close over tracers, :129-131). Sharding
  via `_pallas_call_sharded(..., halo=(0,0,0), block_shape=...)` (:197-209); kernel early-exits per block with `while_loop`
  (:416, :467) — skipped iterations are exact no-ops of the native loop.
- Upstream deltas that matter: shard extents must tile the block (raise, `UP:_pallas_helpers.py:285-307`) where our fork pads
  (dc99fae5); upstream guide §4.4 says the x64/Triton problem is fixed with typed literals — our x64 gate (:80-83) may be
  relaxable after checking the kernel for bare-literal `jnp.where` arms (UNVERIFIED).
- Global reductions: `cooling_time_step_limit` (min), implicit Newton convergence test `jnp.max` (`:1243`, base code),
  slab/disk column sum along z (`:1418`, `:1459`) — the column includes the z ghost cells of the padded state (UNVERIFIED whether
  intended). All run under GSPMD on the global array.

### 2.6 Dependencies on code upstream deleted; three-way view
- **Townsend functions**: upstream (commit 8b691170, the only upstream change to `_modules/_cooling/` since base) deleted
  `power_law_temporal_evolution_function[_inverse]`, `_piecewise_power_law_temporal_evolution_function[_inverse]`,
  `_temporal_evolution_function[_inverse]` (258 lines). In our fork they are still defined (`_cooling.py:339-391, 462-588,
  657-740`) but **called by nothing** (grep over `astronomix/` and `pytests/`); our hunks do not touch them. `TABULATED_EXACT_COOLING`
  is a separate implementation (`_cooling_tabulated.py`) and does not use them.
- `_townsend_y_coefficients` (fills `PiecewisePowerLawParams.Y_table`) is still in upstream (`UP:_cooling_tables.py:36`); our
  callers `_cooling_tables.py:217, 351, 656`; test `pytests/hydrodynamics/test_ki02_gf12_cooling.py:271`.
- Three-way per file:

| File | base→upstream | base→ours | Port action |
|---|---|---|---|
| `_cooling.py` | −258 (Townsend only) | +1015 additive; Townsend untouched | take ours, delete the dead Townsend blocks listed above but keep `_uniform_log_bin` (:393-409, sits between them); refresh module docstring :19-24 |
| `_cooling_tables.py` | none | +382 additive (CIE builder, KI02/GF12) | take ours |
| `cooling_options.py` | none | +254 additive | take ours |
| `_simple_mixing_cooling.py` | none | none | keep |
| `_cooling_tabulated.py`, `_cooling_pallas.py`, `data/gf12_cie_asplund09.npz` | absent | new | add |

  Nothing upstream changed in these files that we must keep. Upstream callers of the cooling API (`UP:_explicit_sources.py:170-185`,
  `UP:_finite_difference/_timestep.py:150-180`, `UP:_simple_mixing_cooling.py`) are compatible with our extended signatures (new
  args have defaults).
- Hook-side dependencies: `_apply_cooling` / `_post_step_updates` (gone with `_iteration_level_updates.py`); `COOLING_IN_RK_STAGES`
  FV path (gone); upstream FD explicit-cooling dt limit lacks the heating-table args.

### 2.7 Proposed attachment upstream
| Piece | Mechanism | Fit |
|---|---|---|
| `COOLING_IN_RK_STAGES` FD | upstream `explicit_sources` cooling branch (`UP:_explicit_sources.py:168-191`) | fits; must pass `helper_data`, `time` and `backend_config=config.backend_config` (time: same issue as the wind, §1.7). Upstream also subtracts a reference conserved state built from primitives (:149-152) so untouched cells get exactly 0 — keep that. |
| `COOLING_IN_RK_STAGES` FV | upstream puts it in every FV stage | behaviour change vs ours (ours is once per step before hydro); accept upstream's, no production run uses it |
| `COOLING_OPERATOR_SPLIT` (production) | **does not fit** `per_step_update`: that runs BEFORE the hydro (`UP:time_integration.py:907-915`) with the end-of-step time. Moving it there changes the splitting order: dt_{n+1} estimated on the uncooled state, snapshots/final state uncooled, the first step cools the IC, `cooling_time_step_limit` sees a different state. Recommend a new post-evolve hook in `advance()` right after `_evolve_state_fv/fd` (`UP:time_integration.py:916-937`), inside the step-retry body, time `time + 0.5 step_size`, followed by the g sync |
| `cooling_time_step_limit` | in `_step` after the estimator block (`UP:time_integration.py:805-856`), after the wind limit; or inside `_apply_parabolic_and_source_limits` (fits: needs only state/config/params) | both fine; keep "applied outside the estimators so native and Pallas estimators agree" |
| FUV cache | before the loop in `_integrate_core` (near `UP:time_integration.py:763-769`, where `params._replace` already happens) | fits |
| helper-data | `UP:simulation_helper_data.py:106` | `cell_centers_x/y/z` for FUV |
| dual energy | in the new post-step hook | `g = p/(gamma-1)` after cooling |

### 2.8 Tests
- `pytests/self_gravity/cgols/cgols_cooling_operator_check.py` (CPU with `CGOLS_PALLAS_INTERPRET=1`): native sub-cycled vs Pallas
  kernel vs cached FUV geometry vs tabulated exact (against converged sub-cycling), on synthetic or checkpoint states. Primary
  acceptance test for the Pallas kernel and the tabulated integrator.
- `pytests/cooling/cie_cooling.py`: CIE curve identity vs Eq. A4, prefactor 4.30, single cell vs `solve_ivp`, sub-cycling,
  dt limit, differentiability, smoke runs, mixing-layer regression.
- `pytests/hydrodynamics/test_ki02_gf12_cooling.py` (pytest): KI02/GF12 normalisation, heating factor, equilibrium, isochoric
  cooling, Townsend Y finite.
- `pytests/hydrodynamics/test_fuv_point_source_heating.py` (pytest): FUV sum, sub-cycled heating settles on equilibrium,
  3D point-source heating, slab/Jeans/LOS/disk factors, background not attenuated.
- `pytests/hydrodynamics/test_cooling_solver.py` (pytest, base + ours): implicit monotonicity, floor revert/clamp, per-step cap.
- `pytests/self_gravity/cgols/cgols_cooling_compare.py` (untracked), `cgols_cooling_length.py` — analysis, not tests.

---

## 3. Chemistry (`_modules/_chemistry/`, NEW, ~5.5k lines; Lorenzo's KROME/carbox chemistry + our FD transport)

Commits: a2808305 (WIP carbox + KROME-derived thermochemistry), e24f5e84 (multi-GPU), a3c2e0a4 / 5d76be55 / f13e0d53 / 4b0c876a /
9a7a1c87 / 2bd7369a / 885b2430 / 85ecaa61 / 10599469 / d17dc37b (emulator, sub-cycling, gates, stiff-core hybrid),
21edd318 (no raise at max_steps), 3c7b683e / 4c9e9185 (Warp Rosenbrock23 kernel), b297839f / f4c0a7b8 / 42217990 (KROME networks,
heating/cooling, photo bins), 811a83dd (H2 cooling coefficient fix), c18443e5 (FD species transport + reaction), 0cece1d8 (mesh
context), 3f1b9872 (kernel cell ordering), 03bb73f1 (radiation per cell), 9643ad31 (source composition; no NaN from empty
cells), 324c9be3 (uniform composition), a0585908 (count unfinished), 5ec8602e / 0d3df081 (free-free), 6bbf78f6 (dust heating in
neutral gas only).

### 3.1 Purpose and entry points
Per-cell non-equilibrium network (carbox `JNetwork` or a KROME-format network parsed in JAX) integrated operator-split once per
hydro step at frozen density; optional thermochemistry evolves T with the species and writes the pressure. Solvers: vmapped
Diffrax Kvaerno5 (lazy import), fused per-cell Rosenbrock23 NVIDIA-Warp kernel (gradsolve), or a neural emulator (+ stiff-core
hybrid). Species are moved by the solver: FV with its own flux (X_i reconstruction), FD operator-split as abundances per unit mass
with element/charge restoration. Radiation: uniform, or per cell from the cooling module's `fuv_radiation_field`.

Verbatim signatures:
- `_chemistry.py:685-694` `@partial(jax.jit, static_argnames=("chemistry_config", "registered_variables")) def update_chemistry(primitive_state: STATE_TYPE, registered_variables: RegisteredVariables, chemistry_config: ChemistryConfig, simulation_params: SimulationParams, time_step: float, accumulated_time_step=None, radiation_scale=None) -> STATE_TYPE` (returns `(state, unfinished_int32)` with `count_unfinished_cells`).
- `_chemistry.py`: `make_vector_field(...)` :58 (network, rate modifiers, CR/FUV/Av, thermochemistry flags, species-role indices, CO table); `_advance_single_cell(...)` :140 (Diffrax Kvaerno5, `throw=False`, `radiation_scale=None, return_success=False`); `chemistry_code_temperature(primitive_state, registered_variables, chemistry_config, chemistry_params)` :645; `chemistry_temperature_kelvin` :671; emulator `_emulate_single_cell[_with]` :438/:555.
- `_species_transport.py`: `advect_chemical_species(species, primitive_state, dt, config, registered_variables, reference_abundances=None)` :273; `mix_source_composition(abundances, density, added_density, source_abundances, chemistry_config)` :356; `species_from_abundances(abundances, density)` :428; `conserved_totals` :133, `restore_conserved_totals` :161, `restore_uniform_composition` :229.
- `_thermochemistry.py`: `temperature_derivative(abundances, temperature_kelvin, adiabatic_index, ...)` :808, `heating_rate` :188, `cooling_rate` :710 (Glover & Abel H2, [CII], [OI], CO table) — carbox networks.
- `_krome_network.py`: `build_krome_network(path, photo_rates=None, user_variables=None, dust_to_gas_relative=1.0, h2_formation_on_dust=False, data_folder=None, metal_table=True, metallicity=None, ortho_para_ratio=3.0, single_precision_literals=False, photo_bins=None, xsec_folder=None, shielding=None, shield_habing_dust=False, column_density_method="DEFAULT", floor_temperature=MINIMUM_TEMPERATURE_KELVIN, free_free_cooling=False, radiation_user_variables=(), photoelectric_neutral_only=False)` :785; `KromeNetwork(eqx.Module)` :432 (takes `radiation_scale` per call); `_krome_photo.py` (NumPy photo rates from binned spectra, set-up time) and `_krome_thermochemistry.py` (KROME heating/cooling; read `coolZ.dat`, `coolZ_CIE2012NOUV.dat` from a KROME install).
- `_warp_stiff.py`: `build_fused_core_solver(vector_field, dim, *, rtol=1e-6, atol=1e-15, max_steps=2048, cache_key=None, ...)` :325 → `fn(y0[n,dim] f64, dt[n])` (+`.with_steps`).
- `_sharding_compat.py`: `ensure_lineax_sharding_compatibility()` :33 (patches `lineax._misc.structure_equal` to ignore `.sharding`; jax ≥ 0.10).

### 3.2 Options
Static `ChemistryConfig` (`chemistry_options.py:87-259`; `SimulationConfig.chemistry_config` `simulation_config.py:1174`), defaults in brackets:

| Group | Fields |
|---|---|
| core | `chemistry` (False), `number_of_chemical_species` (0; registry block), `species_names` (()), `number_of_reactions` (0), `solver` (`KVAERNO5`=1; `DOPRI5`=2/`TSIT5`=3 unwired; `EMULATOR`=4), `max_steps` (4096), `reaction_chunk_size` (0 = one vmap; >0 = `lax.map` batches) |
| thermochemistry | `thermochemistry` (False); role indices `hydrogen_index`, `molecular_hydrogen_index`, `electron_index`, `atomic_oxygen_index`, `ionized_hydrogen_index`, `helium_index`, `ionized_carbon_index`, `carbon_monoxide_index` (−1); `co_cooling` (False) |
| sub-cycling | `chemistry_step_target` (0.0 code time), `chemistry_subcycle_density_threshold_cgs` (0), `chemistry_subcycle_temperature_threshold_kelvin` (0), `chemistry_call_splits` (1) |
| emulator / hybrid | :136-187 architecture, activation, residual, projection, clips, domain margin, dense emulator; `stiff_core_capacity` (0), `stiff_outside_domain` (False), `stiff_core_solver` ("diffrax") |
| kernel | **`stiff_core_fn: Any = None`** (the Warp kernel, a static config member built at set-up), `order_cells_for_kernel` (True), `count_unfinished_cells` (False) |
| composition / transport | `species_element_names`, `species_element_matrix`, `species_charges` (static, trace-time), `conserve_elements_in_transport` (True), `source_composition` (`SOURCE_COMPOSITION_OF_THE_CELL`=0 / `_FIXED`=1), `uniform_composition` (False), `temperature_from_species` (False) |
| radiation | `radiation_field_per_cell` (False), `radiation_attenuation` (`FUV_ATTENUATION_NONE`), `radiation_disk_source` (False) |

Runtime `ChemistryParams` (:305-391; `SimulationParams.chemistry_params` `simulation_params.py:159`): `network` (pytree),
`hydrogen_mass_fraction` 0.76, `metal_mass_fraction` 0.02, unit factors `number_density_unit_cgs`, `temperature_unit_kelvin`,
`time_unit_seconds`, `cosmic_ray_rate` 1e-17, `fuv_field` 1, `visual_extinction` 2, `fuv_source_params: FUVSourceParams`
(the cooling struct), `source_abundances` (per unit mass), `dust_to_gas_ratio` 1e-2, `floor_temperature` 10 K,
`hydrogen_molecule_formation_rate_coefficient` 3e-17, `cooling_courant` 0.3, `atol` 1e-18, `rtol` 1e-10, `rate_modifier_a/b`,
`co_cooling_table/bounds`, emulator leaves (:359-391). Also reads `SimulationParams.gamma`.

### 3.3 State it needs
- Registry (`variable_registry/registered_variables.py:176-188`): `chemistry_species_index`, `num_chemical_species`,
  `chemistry_species_active`. FV: block registered after the FV variables (:308-321, only in the non-VL2-MHD FV branch :229; VL2
  MHD :211 registers none). FD: **last block, behind passive scalars and shock history** (:421-431). Reads `density_index`,
  `pressure_index`, writes species and (thermochemistry) pressure; `internal_energy_index` re-synced by the caller.
- Species stored as number densities in code units (`n_i / number_density_unit_cgs`), not mass fractions.
- Helper data: `cell_centers_x/y/z` with `radiation_field_per_cell` (`simulation_helper_data.py:199-203`).
- Persistent per-run state: **`LoopState.chemistry_clock`** (`time_integration.py:126-146`, init `_initial_chemistry_clock`
  :795-804, schedule `chemistry_schedule` :1067-1087, final clock :1175; reset to 0 at every integration call, flushed on the last
  step so checkpoints hold no pending chemistry); the Warp kernel (closes over concrete params; rebuild after any parameter change);
  carbox/KROME network object in params; KROME data files read at set-up.
- Units: CGS inside the network (cm⁻³, K, s); code temperature `P/n` with `n = rho/mu(X,Z)` or, with
  `temperature_from_species`, `n = Σ n_i` (`:645-668`); T clamped to `[floor_temperature, 1e9 K]` (`:807-810`).

### 3.4 Call sites in our fork
| Piece | Where | When / form |
|---|---|---|
| reaction | `_iteration_level_updates.py:362-547` | once per step, **before the hydro**, after stellar wind, CR injection and FV in-stage cooling, before NN force / CNN / viscosity(FV) / forcing / frame tracking / HARD_FLOOR; in-place on the primitive state (padded) |
| radiation field | `_iteration_level_updates.py:391-410` | whole grid, `current_time - 0.5 dt` (mid-step), refuses the FV shard_map path and non-3D |
| multi-device | `_iteration_level_updates.py:428-478` | if the Pallas mesh has >1 device: `shard_map` over that mesh, replicated `dt, gamma, chemistry_params` (+accumulated), radiation travels as an extra state row (:434-437), new `SimulationParams(gamma=, chemistry_params=)` inside (:442-444), `pallas_mesh_context(None)` inside the block (:453) |
| FV shard_map (Lorenzo) | `_iteration_level_updates.py:479-507` | via our `_finite_volume/_sharding.py` (`run_in_shard_map`, `get_active_fv_sharding`) — not upstream |
| sub-cycling dispatch | `_iteration_level_updates.py:518-530` | `chemistry_dt is None` → react every step; density gate → per-cell `dt` vs accumulated; else `lax.cond(chemistry_dt > 0)` |
| g sync | `_iteration_level_updates.py:538-547` | thermochemistry + dual energy |
| FD transport | `_finite_difference/_state_evolution/_evolve_state.py:121-174` (split off FIRST, advect X_i with the start-of-step flow, `_density_added_by_sources` for `SOURCE_COMPOSITION_FIXED`) and `:482-512` (mix source composition, fill ghost cells, `n = X·rho_new`, reattach LAST) | per step, around the RK update |
| FV transport | `_finite_volume/_state_evolution/reconstruction.py:65-80, 158-176` (reconstruct X_i = n_i/ρ, back to n_i with face ρ); `evolve_state.py:641-643` index shift after the B block | flux form, per stage |
| density floor | `_iteration_level_updates.py:249-257` (FD only: scale species by `rho_new/rho`) | per step and at end of step (`time_integration.py:1255-1265`) |
| NaN backstop | `time_integration.py:1177-1253` | FV + chemistry + thermochemistry only: non-finite cells reset to floored rest state, species 0, B 0; prints `NANREPAIR` |
| dt | none (chemistry does not limit dt) | |

### 3.5 Backend / sharding
Native (Diffrax / emulator) + Warp kernel (opaque `warp.jax_kernel` primitive, float64, needs `gradsolve`, `warp-lang`; loaded on
every local device at build time to avoid a first-call load inside CUDA graph capture, `_warp_stiff.py:466-480`). No Pallas.
Sharding requires running the per-cell reaction inside a `shard_map` (an opaque Warp call cannot be partitioned; the Diffrax vmap
would all-gather). Diffrax under any sharding needs the Lineax patch (`_chemistry.py:767-769`). `count_unfinished` prints per
device. Optional deps (diffrax, optimistix, lineax, carbox, warp, gradsolve) are imported lazily.

### 3.6 Dependencies on code upstream deleted/changed
- Hook `_iteration_level_updates.py` and the `chemistry_dt` argument; `LoopState.chemistry_clock` (upstream LoopState has no slot).
- `_finite_volume/_sharding.py` (ours, absent upstream) for the FV shard_map path.
- `config.passive_scalar_bounds` and `config.track_shock_history` used by `_species_transport.py:333-336` → upstream uses
  `config.passive_scalar_config.bounds`; `track_shock_history` no longer exists.
- `_fill_scalar_ghost_cells` (`UP:_passive_scalars.py:713`) exists; our diode-boundary addition to it (`OPEN_BOUNDARY_DIODE`,
  `_fluid_equations/_passive_scalars.py:988-1000`) must be checked against upstream boundaries (UNVERIFIED that upstream has the diode).
- FV classic-reconstruction X_i path (`reconstruction.py`) — upstream FV is rewritten (`UP:_finite_volume/_reconstruction.py`), no species path.
- `_apply_density_floor` species scaling (ours) — upstream `UP:_per_step_updates.py:44-117` has none.
- Uses cooling `get_pressure_from_temperature/get_temperature_from_pressure` and `fuv_radiation_field` (ours, §2).

### 3.7 Proposed attachment upstream
| Piece | Mechanism | Fit |
|---|---|---|
| reaction | built-in branch in `per_step_updates` (before `config.per_step_update`), not the user callable | order matches ours (before hydro). Does not fit cleanly: (1) sub-cycling needs a loop carry → add `chemistry_clock` to `UP:LoopState` (:119-132) and pass `chemistry_dt` into `per_step_updates`; the clock must be advanced with the step size actually taken (step retry); (2) the radiation field needs mid-step time `current_time - 0.5 dt` (upstream passes end-of-step `time + step_size`, same as ours) and helper-data cell centres; (3) multi-device `shard_map` over `_current_pallas_mesh()`; (4) thermochemistry + dual energy g sync. Drop the `fv_sharding` branch. |
| FD species transport | split/reattach in `UP:_finite_difference/_evolve_state.py:78-` around the passive-scalar split | does not reduce to plain passive scalars: needs element/charge restoration, source-composition mixing (needs `_density_added_by_sources`, i.e. the wind/stellar-wind mass rates with the time), uniform composition, ghost fill. Keep `_species_transport.py`, call `advect_passive_scalars` with `passive_scalar_config.bounds`. Block must stay last (behind upstream passive scalars). |
| FV species transport | upstream passive scalars run "in every scheme"; reuse the FD operator-split transport for FV too | changes FV chemistry numerics (flux form → operator-split, non-conservative to round-off); our X_i reconstruction has no upstream home. UNVERIFIED that the cloud-collision FV runs can accept this. |
| registry | `chemistry_species_*` fields + registration behind passive scalars in all schemes | |
| density floor | add species scaling to `UP:_per_step_updates._apply_density_floor` (also used by the time loop's end-of-step floor) | needed while species are densities; not needed if stored as X_i |
| NaN backstop | FV-only; reattach in `_step` after the evolve or drop | experimental |
| helper data | `cell_centers_x/y/z` for `radiation_field_per_cell` | |

### 3.8 Tests
`pytests/chemistry/test_fd_species_transport.py` (registry layout, transport invariants, restoration, linear network vs exact,
FD vs FV two-body network, open boundaries, temperature read/write, dual-energy sync — main acceptance test);
`test_krome_network.py` (reader, RHS conservation, `update_chemistry` vs SciPy Radau, KROME heating/cooling, finite Jacobian);
`test_warp_stiff_solver.py` (kernel vs Kvaerno5, needs warp/gradsolve + GPU UNVERIFIED); `test_radiation_field.py` (per-cell
radiation = run with that factor; same field as the cooling module); `test_unfinished_cells.py`; `test_dust_heating.py`;
`chemistry_multidevice.py` (one device vs N devices, `--solver fv|fd`); `krome_cgols_conditions.py` (network vs model-B cooling,
analysis). Run-level: `pytests/self_gravity/cgols/cgols_chemistry*.py`.

---

## 4. Emission analysis helpers (`analysis_helpers/emission.py`, NEW, 943 lines + data)

Commits 6b2048eb, 9bb2f76a, 83204294, 7d5e6c5f, 6bbf78f6.

- Purpose: post-processing (and in-situ in a snapshot callback, jit-traceable, shardable) soft X-ray (CGOLS Eq. 17 recipe with
  the A4 curve in the 0.3–2 keV window; AtomDB APEC band emissivity with free abundance pattern, A09 solar default, Lopez+20 M82
  pattern) and H-alpha (Knoell+26 Eq. 3) + emission measure; LOS projection, minor-axis profiles, luminosities (host float64).
- Main entry: `emission_maps(density, pressure, conversions: EmissionConversions, table: XrayEmissivityTable, cell_size_code: float, settings: Optional[EmissionMapSettings] = None, vertical_coordinate=None, ionisation: Optional[IonisationTable] = None, gas: Optional[EmissionGas] = None)` :712. Others: `emission_conversions(code_units, mean_molecular_weight=0.6)` :283, `cgols_xray_emissivity` :331, `load_xray_emissivity_table(path=DEFAULT_XRAY_TABLE_PATH, photons=False, absorbing_column_cm2=0.0)` :390, `atomdb_xray_emissivity` :568, `halpha_emissivity` :615, `emission_measure_integrand` :647, `ki02_ionisation_table(code_units, zprime=1.0, log10_t1_range=(0.0, 11.0), num_points=11001)` :201, `luminosity_from_map` :865, `minor_axis_profile` :890.
- Options: `EmissionMapSettings` :690, `EmissionGas` :247 (network n, n_e, n_H, n_HII, T), `IonisationTable` :178, constants
  :84-157. No config/params fields, no registry or helper-data needs.
- Dependencies: `_cooling.cooling_rate_cie_parabolic`, `cooling_options.CIEParabolicParams` (:73-76), lazily
  `_cooling_tables` KI02 model (:224). Data: `analysis_helpers/data/xray_emissivity_0p3_2keV_atomdb.npz`,
  `..._0p3_1keV_atomdb.npz`, generator `generate_xray_emissivity_table.py` (needs pyatomdb/soxs, not a runtime dep).
- Attachment upstream: copy file + data as-is; no solver hook. Upstream `analysis_helpers/` has no `emission.py` (it has a new
  `sharded_spectra.py`). Package data is included by Poetry's `packages = [{include = "astronomix"}]` in both trees.
- Tests: `pytests/emission/test_emission_kernels.py` (pytest, CPU: window edges, Eq. A4 value, table interpolation, H-alpha case B,
  uniform-box luminosity, float32 vs float64, network gas).

---

## 5. Chemistry setup helpers (`setup_helpers/chemistry_setup.py` NEW 687, `setup_helpers/__init__.py` +12)

- `build_chemistry_from_network_file(network_csv_path, network_format, number_density_unit_cgs, temperature_unit_kelvin, time_unit_seconds, cosmic_ray_rate=1e-17, fuv_field=1.0, visual_extinction=2.0, absolute_tolerance=1e-18, relative_tolerance=1e-10, solver=KVAERNO5, max_steps=4096, reaction_chunk_size=0, thermochemistry=False, dust_to_gas_ratio=1e-2, floor_temperature=1e1, hydrogen_molecule_formation_rate_coefficient=3e-17, cooling_courant=0.1, co_cooling=False, co_cooling_table_path=DEFAULT_CO_COOLING_TABLE_PATH, krome_photo_rates=None, krome_user_variables=None, krome_h2_formation_on_dust=False, krome_data_folder=None, krome_metal_table=True, krome_metallicity=None, krome_photo_bins=None, krome_xsec_folder=None, krome_shielding=None, krome_shield_habing_dust=False, krome_column_density_method="DEFAULT", krome_floor_temperature=2.73, krome_free_free_cooling=False, krome_radiation_user_variables=(), krome_photoelectric_neutral_only=False, temperature_from_species=False, conserve_elements_in_transport=True) -> Tuple[ChemistryConfig, ChemistryParams, Tuple[str, ...]]` :86 (carbox CSV or `network_format="krome"`; fills species-role indices and the element matrix from names).
- `attach_per_cell_kernel(chemistry_config, chemistry_params, adiabatic_index, cache_key=None, first_step_fraction=0.01)` :340 → config with `stiff_core_fn` (needs thermochemistry + x64 + warp/gradsolve; must be rebuilt after any parameter change).
- `equilibrium_abundances(chemistry_config, chemistry_params, hydrogen_nuclei_cgs, temperature_kelvin, start_abundances, total_time_seconds=3.15576e17, return_last_change=False)` :407 (IC helper, Kvaerno5 at fixed T).
- `species_composition(species_names)` :522; `attach_emulator(chemistry_config, chemistry_params, emulator_npz_path, project_conservation=True, dense_emulator_npz_path=None, dense_threshold_cgs=0.0) -> Tuple[ChemistryConfig, ChemistryParams]` :547.
- `__init__.py` exports the five above plus base `restart_from_latest_checkpoint`, `latest_checkpoint_step` (base `restart.py`).
- Hard-coded `DEFAULT_CO_COOLING_TABLE_PATH = "/export/scratch/lbranca/krome/data/coolCO.dat"` (:38) — another user's scratch.
- The CGOLS orchestration (`cgols_chemistry.build_chemistry`) lives in `pytests/self_gravity/cgols/cgols_chemistry.py`, not in the package.
- Attachment: copy as-is (host-side only); exercised by every test in `pytests/chemistry/`.

---

## 6. Our per-step order (what the port has to reproduce), `time_stepping/time_integration.py:_step` :911-1285

1. dt: FV `_source_term_aware_time_step` or `_cfl_time_step` (:923-945) / FD `_cfl_time_step_fd[_hydro]` (:986-1011, incl. the
   explicit-cooling limit in the estimator); then CGOLS wind limit (:948 / :1013); then cooling-time limit (:970 / :1037); all
   `stop_gradient`; then snapshot / end-time clamps (:1055-1065).
2. `advance(step_size)` (:1090-1139), inside step retry (:1141-1172):
   a. `_iteration_level_updates(..., current_time=time+step_size, chemistry_dt)` (:1094): stellar wind (FV only) → CR injection →
      cooling (FV, `IN_RK_STAGES`, mid-step time) → **chemistry** (+radiation at mid-step, + g sync) → NN force → CNN corrector →
      FV viscosity → turbulent forcing (key/forcing carry) → frame tracking → HARD_FLOOR (FD species scaled; optional specific floor).
   b. `_evolve_state_fv/fd(..., time)` (start-of-step time): FD splits species first, then scalars/g; RK stages call
      `_time_integrator_sources` = stellar wind → **CGOLS wind** → **cooling (FD, IN_RK_STAGES)** → gravity → viscosity → conduction;
      FV VL2 adds **CGOLS wind** (+ cell-centred gravity) after each stage flux update.
   c. `_post_step_updates` (**cooling, OPERATOR_SPLIT**, mid-step time, g sync).
3. chemistry clock update (:1175); FV thermochemistry NaN backstop (:1177-1253); end-of-step HARD_FLOOR density floor (:1255-1265);
   `ASTRONOMIX_STEP_DEBUG` print (:1268-1282); return `LoopState(primitive_state, key, forcing, chemistry_clock)`.

---

## 7. Dead or experimental (not reachable from a default or documented switch, or research-only)

| Item | Where | Status |
|---|---|---|
| Townsend Y functions (6) | `_cooling.py:339-391, 462-588, 657-740` | dead (no caller); upstream deleted them |
| Module docstrings claiming Townsend "not wired" / "explicit or implicit only" | `_cooling.py:19-24`, `_cooling_tables.py:16-18` | stale |
| `DOPRI5`, `TSIT5` solver tags | `chemistry_options.py:25-26` | unwired; `update_chemistry` raises (:778-781) |
| Emulator path, dense emulator, stiff-core hybrid, `stiff_outside_domain`, temperature gate, `chemistry_call_splits` | `_chemistry.py:369-601, 983-1056`; options :130-187 | experimental (cloud-collision project); not used by cgols (`CGOLS_CHEM_SOLVER` ∈ {kernel, kvaerno5}) |
| FV `fv_sharding` shard_map branch | `_iteration_level_updates.py:479-507` | Lorenzo's FV multi-GPU path; superseded by the mesh path |
| FV NaN backstop | `time_integration.py:1177-1253` | FV + thermochemistry only |
| `ASTRONOMIX_STEP_DEBUG` | `time_integration.py:1268` | env-var debug |
| `COOLING_IN_RK_STAGES` with FV | `_iteration_level_updates.py:348-356` | default value but misnamed (per-step before hydro); no production run |
| `CLUSTER_OVERLAP_UNION`, `CLUSTER_MOMENTUM_SCALE/REST`, `FUV_ATTENUATION_SLAB/LOCAL_JEANS`, `cholla_cluster_schedule` | wind/cooling options | reachable via `CGOLS_*` env, non-default variants |
| `TABULATED_EXACT_COOLING`, `pallas_subcycling`, `cache_fuv_geometry` | cooling | opt-in (`CGOLS_COOLING_METHOD=tabulated`, `CGOLS_COOLING_PALLAS=1`, `CGOLS_FUV_CACHE=1`) |
| Stale "Claude notes" string at end of module | `_cgols_wind.py:897-952` | dead text (has typos) |
| `CGOLSWindConfig` docstring "Finite-difference solver mode only" | `cgols_wind_options.py:95` | stale (VL2 FV supported) |
| Hard-coded CO table path | `chemistry_setup.py:38` | another user's scratch |
| `per_step_specific_floor` / `minimum_specific_pressure` (base feature) | `_iteration_level_updates.py:640-657` | upstream removed it; not used by cgols |

---

## 8. Easy to lose in a port

1. **Time sampling**: wind schedule and FD in-stage FUV use START-of-step time in every stage; FV per-step cooling, operator-split
   cooling and chemistry radiation use MID-step time. Upstream's per-step hook passes END-of-step time.
2. **Operator-split cooling runs AFTER the hydro**, inside the step-retry body; next dt and snapshots see the cooled state.
3. **Dual-energy g = p/(gamma-1)** after operator-split cooling (`_iteration_level_updates.py:157-163`, 5332441a) and after
   thermochemistry (:538-547).
4. **`floor_temperature` is rescaled T~ in code units, not Kelvin** (`cooling_options.py:365-372`); KI02 floor = `T1_to_code*10`.
5. **Density convention**: CIE uses `TOTAL_NUMBER_DENSITY`; KI02/GF12 tables are pre-scaled for `ELECTRON_HYDROGEN_DENSITY` (×4.3).
6. CIE: unit shifts inside the exponent (float32-safe, `_cooling.py:238-259`); exact 0 below 1e4 K, `cooling_time` = inf there.
7. Floors: CLIP also lifts cells that start below; REVERT discards the update; floor cells do not constrain the dt limit
   (:1924-1928); explicit-cooling estimator clamps T to the floor (`_timestep_estimator.py:160-165`).
8. Sub-cycling: fixed-trip `fori_loop`; safe stand-in rate −1.0 in inactive cells (:990, :1089); residual time in one clipped step;
   with heating, secant pull-back at equilibrium + 12 log-T bisections (mirrored in the Pallas kernel).
9. `_exponential_integral_e1` with fixed trip counts replaces `jax.scipy.special.exp1` (data-dependent while-loops, s/step; cd1be44e).
10. FUV: background not attenuated (:1543); slab tau ≥ 1e-6, factor ≤ 1 (:1363-1366); LOS cache used only if its ndim matches (:1522);
    FUV not in the dt limits.
11. Resolution limiter turns `time_step` into a per-cell field (all integrators accept it); gated by static `grid_spacing > 0`.
12. Tabulated exact: Y as float32 hi/lo of a float64 value; out-of-table T unchanged; psi clamped to the edge rows.
13. Clusters: volumes via `lax.map` (12ccef53, memory); too-small `cluster_box_cells` ⇒ NaN on purpose (:523); local kernel needs
    `OVERLAP_SUM`; rate fractions renormalised with `max(sum,1e-30)`; wind momentum factor only where weight > 0 (:146-149).
14. Wind dt limit = +inf while Edot = 0.
15. Chemistry: T clamped to `[floor, 1e9 K]` before the solve; `cooling_courant` = 0 FREEZES T (cgols maps 0 → 1e3,
    `cgols_chemistry.py:256`); defaults differ (params 0.3, `build_chemistry_from_network_file` 0.1).
16. `temperature_from_species`: >1e9 K keeps its excess factor (:1160-1164); empty or non-finite cells keep the old pressure
    (:1171-1175, 9643ad31).
17. Warp kernel: non-finite result keeps the pre-step state (:973-974); cells sorted by phase and restored (:949-982); loaded on every
    device at build (d6fa7804); `stiff_core_fn` static ⇒ rebuild = recompile.
18. Multi-device reaction passes only `gamma` + `chemistry_params` into the `shard_map` and builds a fresh `SimulationParams`
    inside; `pallas_mesh_context(None)` inside; Lineax patch after the Diffrax import.
19. FD species: split off first, reattached last; `max(rho, tiny)`; ghost fill; `ELEMENT_SWEEPS = 4`; electrons take the charge;
    `SOURCE_COMPOSITION_FIXED` needs the mass the sources added in the step.
20. HARD_FLOOR in FD scales species by `rho_floor/rho`, in the per-step hook and at end of step.
21. Chemistry clock: reset per integration call, flushed on the last step (`t_end*(1-1e-12)`), uses the step actually taken.
22. FV species: reconstruct X_i not n_i (`reconstruction.py:65-72`); index shift after the B block (`evolve_state.py:641-643`).
23. Emission: emissivities in explicit units (1e-30/1e-40), multiplied back after the LOS sum; luminosities in host float64.
