# Upstream astronomix API map (Leonard's main @ 4e18d3a)

Survey of `/export/scratch/bschuber/worktrees/port_upstream` (branch `port-upstream`, HEAD `4e18d3ad`), compared with
the common ancestor `0b40b327` (2026-10-20, "readme changes"). All paths are relative to the worktree root; `path:N`
is a line number at HEAD unless marked `@0b40b327`. Read-only survey: no code was run.

> **Correction to the brief, read first.** Upstream did **not** remove the Carpenter–Kennedy 2N-storage integrator.
> `RK4_LSRK` (`= 3`, `astronomix/option_classes/simulation_config.py:142 @0b40b327`) was **renamed** to `LSRK4`
> (`= 12`, `astronomix/option_classes/simulation_config.py:100`) in commit `7de4c260` ("S3: solver settings move into
> solver_config"; `tools/migrate_config.py:57` maps `RK4_LSRK -> LSRK4`). Its drivers `_lsrk4_hydro`
> (`astronomix/_finite_difference/_time_integrators/_ssprk.py:906`) and `_lsrk4_with_ct` (`…/_ssprk.py:1079`) and the
> generic scheme `lsrk4` (`astronomix/_integrators/_explicit_rk.py:421`) are still there and are dispatched from
> `astronomix/_finite_difference/_evolve_state.py:214,275`. Diffing old vs new driver bodies shows only renames plus
> the removal of the cold-crush flux blend (§3.6). What a port must do is therefore a rename, not a re-implementation.

---

## 1. Config surface

### 1.1 Integer constants (`astronomix/option_classes/simulation_config.py`)

| Group | Constants (value) | Lines |
|---|---|---|
| backend | `NATIVE_JAX=0`, `PALLAS=1`, `OPTIMAL_BACKEND=2` (resolved in `finalize_config`) | 35-43 |
| positivity | `POSITIVITY_NONE=0`, `POSITIVITY_HARD_FLOOR=1`, `MAXIMUM_STEP_RETRIES=6` | 51-56 |
| solver mode | `FINITE_VOLUME=0`, `FINITE_DIFFERENCE=1` | 59-60 |
| AD mode | `FORWARDS=0`, `BACKWARDS=1` | 63-64 |
| FV integrators | `RK2_SSP=0`, `MUSCL_HANCOCK=1`, `VL2=2` | 69-85 |
| FD integrators | `SSPRK54=10`, `SSPRK33=11` (RIEMANN_FLUX only), `LSRK4=12` (WENO_FLUX_SPLITTING only) | 93-100 |
| FD scheme | `WENO_FLUX_SPLITTING=0`, `RIEMANN_FLUX=1` | 105-110 |
| FD Riemann solvers | `RIEMANN_BY_EOS=-1`, `HLLEM_T=5`, `HLLD_BOUNDED=6` (plus `HLL`, `HLLC`) | 116-121 |
| FV reconstruction | `DONOR_CELL=0`, `PIECEWISE_LINEAR=1` | 124-125 |
| limiters | `MINMOD=0`, `VAN_LEER=1`, `SUPERBEE=2`, `DOUBLE_MINMOD=3` | 129-137 |
| FV Riemann solvers | `HLL=0`, `HLLC=1`, `LAX_FRIEDRICHS=2`, `HLLD=3`, `HLL5R=4` | 140-151 |
| FV div-B control | `GLM=0`, `CONSTRAINED_TRANSPORT=1`, `INDUCTION_SOURCE=2` | 156-163 |
| halo exchange | `PPERMUTE=0`, `PAIR_ALL_TO_ALL=1` | 168-170 |
| boundaries | `OPEN_BOUNDARY=0`, `REFLECTIVE_BOUNDARY=1`, `PERIODIC_BOUNDARY=2`, `FIXED_BOUNDARY=3`, `MHD_JET_BOUNDARY=4`, `FIXED_BOUNDARY_OPEN_MOMENTUM=5` | 174-179 |
| BC type handled | `PRIMITIVE_GAS_STATE=0`, `CONSERVATIVE_GAS_STATE=1`, `VELOCITY_ONLY=2`, `MAGNETIC_FIELD_ONLY=3` | 181-184 |
| geometry | `CARTESIAN=0`, `SPHERICAL=2` (`CYLINDRICAL=1` removed) | 187-188 |
| axes | `VARAXIS=0`, `XAXIS=1`, `YAXIS=2`, `ZAXIS=3` | 191-194 |
| boundary handling | `GHOST_CELLS=0`, `PERIODIC_ROLL=1` | 197-198 |
| gravity coupling | `SIMPLE_SOURCE=0`, `SECOND_ORDER_CONSERVATIVE=1`, `FOURTH_ORDER_CONSERVATIVE=2`, `ATHENA_SECOND_ORDER=3` | 210-213 |
| viscosity type | `KINEMATIC_VISCOSITY=0`, `DYNAMIC_VISCOSITY=1` | 216-217 |
| EOS | `IDEAL_GAS=0`, `ISOTHERMAL=1`, `POLYTROPIC=2` (new) | 220-223 |
| snapshot storage | `ON_DEVICE=0`, `TO_DISK=1` | 226-227 |

Tuples: `FV_TIME_INTEGRATORS=(RK2_SSP, MUSCL_HANCOCK, VL2)`, `FD_TIME_INTEGRATORS=(SSPRK54, SSPRK33, LSRK4)`
(`simulation_config.py:1100-1101`). Cooling/wind/driving constants: §5.3, §6.

**Values that changed since 0b40b327** (matters for anything that stored integers, e.g. run metadata, cost JSON):
`VL2 4→2`, `LAX_FRIEDRICHS 3→2`, `HLLD 6→3`, `VAN_LEER 6→1`, `SUPERBEE 3→2`, `DOUBLE_MINMOD 2→3`,
`RK4_SSP=2 → SSPRK54=10`, `RK4_LSRK=3 → LSRK4=12`, `MUSCL=1 → MUSCL_HANCOCK=1`; `halo_exchange` was a string
(`"pair_all_to_all"`), now an int. Removed: `UNSPLIT/SPLIT`, `OSHER`, `VAN_ALBADA(_PP)`, `HLLC_LM`, `HYBRID_HLLC`,
`AM_HLLC`, `CYLINDRICAL`, `SUBSTEPS_*`, `AD_REMAT_*`, `IMPLICIT_MIDPOINT/EULER`, `SINGLE/DOUBLE_PRECISION`
(old values: `git show 0b40b327:astronomix/option_classes/simulation_config.py`, lines 43-218).

### 1.2 `SimulationConfig` (NamedTuple, `simulation_config.py:889-1096`)

| Field | Type / default | Meaning |
|---|---|---|
| `dimensionality` | `int = 1` | 1/2/3 |
| `geometry` | `int = CARTESIAN` | or `SPHERICAL` (1D only) |
| `box_size` | `float \| StaticFloatVector = 1.0` | → `StaticFloatVector` in finalize |
| `num_cells` | `int \| StaticIntVector = 400` | overwritten from state shape in finalize |
| `boundary_settings` | `None \| BoundarySettings1D \| BoundarySettings = None` | default filled in finalize |
| `equation_of_state` | `int = IDEAL_GAS` | `ISOTHERMAL`/`POLYTROPIC` have **no pressure slot** |
| `mhd` | `bool = False` | |
| `solver_mode` | `int = FINITE_DIFFERENCE` | |
| `solver_config` | `None \| FVSolverConfig \| FDSolverConfig = None` | `None` → default container (`get_solver_config`, 1104) |
| `positivity_config` | `PositivityConfig()` | §1.5 |
| `backend_config` | `BackendConfig()` | §1.6 |
| `gravity_config` | `GravityConfig()` | §1.7 |
| `diffusion_config` | `DiffusionConfig()` | §1.8 |
| `passive_scalar_config` | `PassiveScalarConfig()` | §1.9 |
| `wind_config` | `WindConfig()` | §5.3 |
| `cooling_config` | `CoolingConfig()` | §6 |
| `turbulence_driving_config` | `TurbulenceDrivingConfig()` | TurbGen port, §5.3 |
| `per_step_update` | `Callable \| None = None` | user hook, §5.2 (new since 0b40b327) |
| `fixed_timestep` | `bool = False` | `dt = params.t_end / num_timesteps` |
| `exact_end_time` | `bool = True` | clamp last step to `t_end` |
| `num_timesteps` | `int = 1000` | |
| `differentiation_mode` | `int = FORWARDS` | BACKWARDS → checkpointed while loop |
| `rematerialize_stages` | `bool = False` | `jax.checkpoint` per RK stage (was `ad_remat="stage"`) |
| `num_checkpoints` | `int = 100` | for BACKWARDS adaptive loop |
| `differentiate_time_step` | `bool = False` | new: dt not `stop_gradient`-ed |
| `return_snapshots` | `bool = False` | |
| `snapshot_settings` | `SnapshotSettings()` | §11 |
| `snapshot_storage_mode` | `int = ON_DEVICE` | `TO_DISK` = Orbax segments |
| `snapshot_storage_path` | `str \| None = None` | required for TO_DISK |
| `activate_snapshot_callback` | `bool = False` | |
| `use_specific_snapshot_timepoints` | `bool = False` | uses `params.snapshot_timepoints` |
| `num_snapshots` | `int = 10` | also = number of TO_DISK segments |
| `memory_analysis` | `bool = False` | |
| `print_elapsed_time` | `bool = False` | |
| `progress_bar` | `bool = False` | |
| `runtime_debugging` | `bool = False` | checkify |
| `donate_state` | `bool = False` | |
| `num_ghost_cells` | `int = 2` | *derived*: `max(user, _required_ghost_cells)` |
| `grid_spacing` | `float = box_size/num_cells` | *derived* (scalar, x-axis) |
| `boundary_handling` | `int = GHOST_CELLS` | *derived* (PERIODIC_ROLL when fully periodic) |
| `source_term_aware_timestep` | `bool = False` | *derived*; set True by wind; **read by FV only** |

### 1.3 `FVSolverConfig` (`simulation_config.py:547-601`)

`time_integrator=RK2_SSP`, `reconstruction=PIECEWISE_LINEAR`, `limiter=MINMOD`, `riemann_solver=HLL`,
`divergence_control=GLM`, `parabolic_cleaning=False` (INDUCTION_SOURCE only), `glm_extended_source=False` (VL2),
`first_order_flux_correction=False` (Cartesian only).

### 1.4 `FDSolverConfig` (`simulation_config.py:604-795`)

| Field | Default | Note |
|---|---|---|
| `scheme` | `WENO_FLUX_SPLITTING` | or `RIEMANN_FLUX` (R5-FD) |
| `time_integrator` | `SSPRK54` | `SSPRK33` needs RIEMANN_FLUX, `LSRK4` needs WENO_FLUX_SPLITTING (`finalize_config` 1879, 1894) |
| `weno_z` | `False` | WENO-Z weights |
| `weno_admissible_face_state` | `True` | basis at admissible interface state |
| `weno_positivity_preserving` | `False` | Zhang–Shu PP; implies admissible face state |
| `weno_ad_frozen_weights` | `False` | stop_gradient on weights/eigvecs/alpha |
| `ct_upwind_dissipation` | `False` | Londrillo–Del Zanna EMF upwinding (MHD) |
| `ct_upwind_strength` | `0.03` | kappa |
| `dual_energy` | `False` | Bryan+95 `g` row; `DUAL_ENERGY_ETA=1e-3` now a module constant (`_fluid_equations/_dual_energy_switch.py:29`) |
| `riemann_solver` | `RIEMANN_BY_EOS` | RIEMANN_FLUX only |
| `correction_ramp` | `True` | RIEMANN_FLUX only |
| `basis_blend` | `False` | RIEMANN_FLUX only |
| `smooth_limiters` | `False` | RIEMANN_FLUX, NATIVE_JAX only |
| `ad_smooth_sibling` | `False` | RIEMANN_FLUX straight-through derivative |

Options of the other scheme must keep their defaults or `finalize_config` raises (1885-1914). `WENO_EPSILON=1e-7` is
a module constant (`_finite_difference/_interface_fluxes/_weno_weights.py:19`).

### 1.5 `PositivityConfig` (`simulation_config.py:425-456`)
`per_step_mode=POSITIVITY_NONE`, `clamp_in_estimates=True`, `step_retry=False` (adaptive + FORWARDS only, 1808).
Removed since 0b40b327: `per_step_specific_floor`, `coldcrush_blend`, `coldcrush_blend_factor`.

### 1.6 `BackendConfig` (`simulation_config.py:459-544`)
`backend=OPTIMAL_BACKEND`, `pallas_block_shape=None` (default `(1,1,128)` 3D / `(1,128)` 2D), `pallas_use_triton=True`,
`pallas_interpret=False`, `pallas_num_warps=4`, `pallas_ct=False` (forced to `backend==PALLAS` under RIEMANN_FLUX,
1955), `use_approximate_rsqrt=False`, `halo_exchange=PAIR_ALL_TO_ALL` (int now), `pallas_adjoint=False`.

### 1.7 `GravityConfig` (`simulation_config.py:355-422`)
`self_gravity=False`, `self_gravity_version=FOURTH_ORDER_CONSERVATIVE`, `external_potential=False`,
`poisson_manual_open_boundaries=False`, `work_flux_correction=False`, `poisson_discrete_laplacian=False`,
`time_centred_energy_source=False`, `gravity=False` (derived = self_gravity or external_potential, 1512).

### 1.8 `DiffusionConfig` (`simulation_config.py:842-886`)
`viscosity=False` (was top-level `diffusion`), `viscosity_type=DYNAMIC_VISCOSITY`, `resistivity=False`,
`thermal_conduction=False`, `conduction_density_weighted=False`, `conduction_order=2` (2 or 4 else ValueError, 1398).
Docstring of `resistivity` still says "3D FD CT MHD isothermal only", but `finalize_config` only requires `mhd`
(1784) and commit `c67fa51e` added ohmic heating / 1D-2D (docstring stale; behaviour UNVERIFIED beyond the code read).

### 1.9 `PassiveScalarConfig` (`simulation_config.py:798-839`)
`num_scalars=0`, `bounds=()` (per scalar `(lo,hi)` or `None`), `cfl=0.4`, `max_substeps=8` (>=1 checked, 1393).
Docstring says "finite-difference solver only" but the FV step also splits/advects them (§8).

### 1.10 Other containers
`SnapshotSettings` (287-337): `return_states, return_final_state, return_total_mass, return_total_energy,
return_internal_energy, return_kinetic_energy, return_gravitational_energy, return_radial_momentum,
return_kinetic_energy_spectrum, return_magnetic_energy_spectrum, return_helicity_spectrum,
return_magnetic_divergence` (FD MHD), `return_temperature_pdf, num_temperature_bins=100, temperature_pdf_min=1e-10,
temperature_pdf_max=1e10` — unchanged since 0b40b327. `BoundarySettings1D(left_boundary, right_boundary)` (340),
`BoundarySettings(x, y, z)` (347). `StaticIntVector`/`StaticFloatVector` (238/246, defaults -1).

### 1.11 `SimulationParams` (`option_classes/simulation_params.py:39-146`)

`C_cfl=0.4`, `gravitational_constant=1.0`, `gravitational_potential=jnp.array([])` (unpadded grid),
`viscosity=0.0`, `resistivity=0.0`, `thermal_conductivity=0.0`, `isothermal_sound_speed=1.0`,
`polytropic_constant=1.0` (new), `polytropic_exponent=1.0` (new), `gamma=5/3`, `minimum_density=1e-14`,
`minimum_pressure=1e-14`, `maximum_alfven_speed=inf`, `glm_alpha=0.1`, `dt_max=inf`, `t_start=0.0`, `t_end=0.2`,
`snapshot_timepoints=jnp.array([0.0])`, `fixed_boundary_state=FixedBoundaryState()` (per-axis left/right state
vectors, 22-36), `turbulence_driving_params=TurbulenceDrivingParams()`, `wind_params=WindParams()`,
`cooling_params=CoolingParams()`, `per_step_update_params: Any = None` (new).
Removed: `minimum_specific_pressure`, `turbulent_forcing_params`, `cosmic_ray_params`, `neural_net_force_params`,
`cnn_mhd_corrector_params`.

### 1.12 Presets (`option_classes/presets.py`)

| Name | Container | Lines |
|---|---|---|
| `ATHENAPK_VL2` | `FVSolverConfig(VL2, PIECEWISE_LINEAR, VAN_LEER, HLLD, GLM, first_order_flux_correction=True)` | 39-46 |
| `BEATTIE_REFERENCE` | `FVSolverConfig(MUSCL_HANCOCK, PIECEWISE_LINEAR, DOUBLE_MINMOD, HLL5R, INDUCTION_SOURCE, parabolic_cleaning=True)` | 53-60 |
| `FD_PAPER` | `FDSolverConfig(SSPRK54, weno_z=True, ct_upwind_dissipation=True, ct_upwind_strength=0.03)` | 66-71 |
| `FD_RIEMANN_ISOTHERMAL` | `FDSolverConfig(scheme=RIEMANN_FLUX, time_integrator=SSPRK33)` | 81 |
| `FD_RIEMANN_IDEAL_GAS` | `FDSolverConfig(scheme=RIEMANN_FLUX, time_integrator=SSPRK54)` | 91 |

### 1.13 `finalize_config(config, state_shape) -> SimulationConfig` (`simulation_config.py:1334-2010`)

In order: fill `solver_config` via `get_solver_config` (raises for wrong container/integrator, 1104-1141) → PP WENO
forces admissible face state (1365) → resolve `OPTIMAL_BACKEND` via `gpu_compute_capability_at_least_80()` (1378;
reads `jax.devices()`, `nvidia-smi` fallback 1190) → validate `max_substeps`, `conduction_order` → set `num_cells`
from `state_shape`, `box_size` → vector, `grid_spacing` (raises on anisotropic spacing, 1417-1461) → driving box
(1464) → SPHERICAL: FV forces HLL + MUSCL_HANCOCK, FD forces SSPRK54 (1474-1508) → `gravity` master switch (1512)
→ FV rules: FOFC Cartesian only, INDUCTION_SOURCE ⇔ HLL5R, FV MHD only with VL2 or INDUCTION_SOURCE (1578),
gravity forces MINMOD (non-VL2, 1584) and SIMPLE_SOURCE (RK2_SSP/MUSCL, 1608), ATHENA_SECOND_ORDER only with VL2,
VL2 forces VAN_LEER, HLLD (MHD)/HLLC (hydro), periodic → PERIODIC_ROLL (1632-1739) → barotropic gas rejects
cooling, conduction, wind, time-centred energy, internal-energy/T-PDF diagnostics (1748-1781) → module rules:
resistivity needs MHD, diffusion/scalars Cartesian only, wind only 3D or spherical-1D FV (1784-1804) → step_retry
rules (1808) → FD: PERIODIC_ROLL for fully periodic 1D/2D/3D else GHOST_CELLS, scheme/option consistency
(1817-1961) → **ghost layers** `num_ghost_cells = max(user, _required_ghost_cells(config))` (1964; table §9) →
default boundaries if `None`: Cartesian OPEN, spherical 1D REFLECTIVE/OPEN (1968-1988) → wind sets
`source_term_aware_timestep=True` (1990) → TO_DISK needs path and FORWARDS (1997-2008).
`time_integration` also calls `get_solver_config` itself (`time_stepping/time_integration.py:316`), but not the rest.

### 1.14 `tools/migrate_config.py` — old→new table (`tools/migrate_config.py:56-120`, logic 310-430)

| Old keyword / name | New |
|---|---|
| `time_integrator` (FV) | `FVSolverConfig.time_integrator`; `MUSCL→MUSCL_HANCOCK`; `VL2` wins over `split`; `split=UNSPLIT`+`RK2_SSP`→`RK2_SSP`; `split=SPLIT`+`first_order_fallback=True`→`MUSCL_HANCOCK` (330-365) |
| `time_integrator` (FD) | `RK4_LSRK→LSRK4`, `RK4_SSP→SSPRK54`; any other old constant dropped (FD ran SSPRK54) (389-399) |
| `split` | removed (fixed by integrator) |
| `first_order_fallback=True` | `FVSolverConfig(reconstruction=DONOR_CELL)`; FD: dropped |
| `vl2_constrained_transport=True` | `FVSolverConfig(divergence_control=CONSTRAINED_TRANSPORT)` |
| `limiter`, `riemann_solver`, `glm_extended_source`, `first_order_flux_correction` | `FVSolverConfig` same name (dropped in FD configs) |
| `weno_z`, `weno_admissible_face_state`, `weno_positivity_preserving`, `weno_ad_frozen_weights`, `ct_upwind_dissipation`, `ct_upwind_strength`, `dual_energy` | `FDSolverConfig` same name (dropped in FV configs) |
| `num_passive_scalars`, `passive_scalar_bounds`, `passive_scalar_cfl`, `max_passive_scalar_substeps` | `PassiveScalarConfig(num_scalars, bounds, cfl, max_substeps)` (80-85) |
| `diffusion` | `DiffusionConfig(viscosity=…)`; `viscosity_type`, `resistivity`, `thermal_conduction`, `conduction_density_weighted`, `conduction_order` → `DiffusionConfig` same name (86-93) |
| `weno_epsilon` (1e-7), `dual_energy_eta` (1e-3) | module constants; only the default value can be dropped (95) |
| `halo_exchange="ppermute"/"pair_all_to_all"` | `PPERMUTE`/`PAIR_ALL_TO_ALL` (120) |
| `turbulent_forcing_config`, `TurbulentForcingConfig`, `turbulent_forcing_params`, `TurbulentForcingParams` | no translation: TurbGen `TurbulenceDrivingConfig/Params` (97-103) |
| `random_seed` | `TurbulenceDrivingConfig(random_seed=…)` (105) |
| `solver_mode_to_string` | `config_to_string` |

Not covered by the tool (removed by later commits, listed in `docs/source/migration.md`): `ad_remat`→`rematerialize_stages`
(only `"stage"`), `ad_remat_chunks`, `ad_scalar_lean`, `ad_tangent_llf_cold_factor`, all `ad_shock_*`/`ad_smooth_shock_latch`,
`track_shock_history`, `shock_entropy_jump`, `passive_scalar_substep_loop`, `minimum_specific_pressure`,
`coldcrush_blend(_factor)`, `per_step_specific_floor`, `numerical_precision`, `fv_magnetic_integrator`,
`reconstruction_order`, `state_struct`, `host_helper_data`, `weno_epsilon_relative`, `use_max_adaptive_timestep`,
`frame_tracking`, `neural_net_force_config`, `cnn_mhd_corrector_config`, `cosmic_ray_config`. An old keyword raises
`TypeError` at construction (no compatibility layer; `docs/source/migration.md`).

---

## 2. Time-integration call graph

### 2.1 Public entry
```python
def time_integration(primitive_state: STATE_TYPE, config: SimulationConfig, params: SimulationParams,
    registered_variables: RegisteredVariables, snapshot_callable = None,
    sharding: Union[NoneType, jax.NamedSharding] = None,
    restart_state: Union[NoneType, "LoopState"] = None) -> Union[STATE_TYPE, SnapshotData]
```
(`time_stepping/time_integration.py:253-261`). Returns the **unpadded** final primitive state, or `SnapshotData`
when `return_snapshots` (`final_state` filled only with `return_final_state`).

Wrapper steps (253-577): `get_solver_config` (316) → reset progress log (319) → `helper_data_pad =
get_helper_data(config, sharding, padded=boundary_handling!=PERIODIC_ROLL, requirements=_helper_data_requirements(config))`
(329) → with `sharding`: every `params` leaf `device_put` replicated (348-358) → **TO_DISK** branch:
`_time_integration_to_disk` (364) → `_compiler_options` (disables XLA multi_output_fusion for RIEMANN_FLUX f64 GPU
array form, 135-164) → `jax.jit(_time_integration, static_argnames=[config, registered_variables,
snapshot_callable], donate_argnames=["state"] if donate_state)` (381-401) → `runtime_debugging`:
`checkify.checkify(_time_integration, user|index|float|nan|div)` un-jitted, **no mesh/pallas context** (403-426) →
else: optional `memory_analysis` (`.lower().compile().memory_analysis()`, 445-483), optional pre-compile + timer
(485-503), run inside `with sharding.mesh, pallas_mesh_context(mesh, spec, halo_exchange)` (506-518),
`block_until_ready`, OOM/NaN hint printer `_raise_with_time_integration_hint` (167-250), repair of
`UnspecifiedValue` shardings via `jax._src.sharding_impls` (536-549), store runtime/memory into SnapshotData.

### 2.2 `_time_integration` (1111-1190)
`_seed_internal_energy` (dual energy `g=p/(γ-1)`, accepts state with or without the `g` row, 580-626) →
`original_shape` → `_prepare_padded_state` (`_pad`, then `_boundary_handler`; FD MHD fills gas rows and passive
rows separately, 629-693) → `LoopState(primitive_state, driving_state)` (119-132; `_initial_driving_state`, 723) →
`_integrate_core` (732-1108) → unpad / pack SnapshotData. `initial_loop_state` is **not** reachable from the public
wrapper in ON_DEVICE mode (`restart_state` is only used by TO_DISK, see §11).

### 2.3 `_integrate_core` and one step
Before the loop: with `return_snapshots`, `params.dt_max = min(dt_max, (t_end-t_start)/num_snapshots)` (764-770);
`build_snapshot_store` (773). Loop backend: `fixed_timestep` → `FIXED_STEP`; else BACKWARDS →
`ADAPTIVE_CHECKPOINTED` (equinox `checkpointed_while_loop`, `num_checkpoints`); else `ADAPTIVE_WHILE` (1070-1083).

`_step(time, state, snapshot_index, step_index)` (792-987), per step in this order:
1. **dt**: FV `_source_term_aware_time_step` (if flag) or `_cfl_time_step`; FD MHD `_cfl_time_step_fd`, FD hydro
   `_cfl_time_step_fd_hydro`; wrapped in `stop_gradient` unless `differentiate_time_step` (803-853). Fixed:
   `dt = params.t_end / config.num_timesteps` (855; ignores `t_start`).
2. driving: `dt = min(dt, 0.5*update_interval)` (859-865).
3. clamp to `params.snapshot_timepoints[snapshot_index]` (868) or to `t_end` (876).
4. driving amplitude auto-adjust measurement (882-892).
5. `advance(step_size)` (894-939): `advance_turbulence_driving` (state at **end** of step) →
   `per_step_updates(primitive_state, dt, config, params, helper_data_pad, registered_variables, time+dt)` →
   `_evolve_state_fv(…, step_index, new_driving_state)` or `_evolve_state_fd(…, new_driving_state)`.
6. `step_retry`: `lax.while_loop` re-running `advance` at halved dt up to 6 times while the state has a non-finite
   value or non-positive density/pressure (941-970).
7. `POSITIVITY_HARD_FLOOR`: `_apply_density_floor` again after the evolve (977-985).
Returns `(dt, LoopState)`.

### 2.4 `time_stepping/_time_loop.py`
`integrate(state, step, t_end, *, backend, t_start=0.0, num_steps=None, num_checkpoints=None, snapshots=None,
progress=None) -> (t, state, store, num_iterations)` (108-260). Body (154-212): record due snapshot **before** the
step (`should_record(t, idx)` → `record`), call `step`, advance clock: float64 plain `t+dt`; any other dtype a
compensated (Kahan) sum with `advanced = (t_new>t) | (dt > ulp(t)/1024)` (191-203); progress callback. Adaptive
predicate `(t < t_end) & advanced` (220-223) — a collapsed dt stops the loop early and `_warn_if_clock_stalled`
warns (1101-1102). After the loop the final state is recorded into slot `num_snapshots-1` (243-258).
`SnapshotSpec(store, record, should_record, record_final=True, final_index=None)` (87-105); `times_close` (74).
Checkpoints to disk are **not** inside the loop: TO_DISK runs one jitted segment per snapshot interval (§11).

---

## 3. Finite-difference scheme (`astronomix/_finite_difference/`)

### 3.1 Entry point
```python
@partial(jax.jit, static_argnames=["config", "registered_variables"], donate_argnames=["primitive_state"])
def _evolve_state_fd(primitive_state, dt, gamma, config, params, helper_data, registered_variables,
                     driving_state=None) -> STATE_TYPE
```
(`_finite_difference/_evolve_state.py:73-87`). Order: split off + advect passive scalars with the pre-step flow
(`split_off_passive_scalars`, 121-125) → split off dual-energy `g`, advect it (`advect_internal_energy`), floor at
`minimum_pressure/(γ-1)` (141-181) → MHD: conserved from cell-centred rows, interface fields `bx,by,bz` from the
last three rows, `_lsrk4_with_ct` if `LSRK4` else `_ssprk_with_ct` (191-232), back to primitive with `clamp=False`,
append interface fields → hydro: `_lsrk4_hydro` or `_ssprk_hydro` (267-298) → `apply_turbulence_driving` (301) →
`_boundary_handler` if GHOST_CELLS (308) → re-sync `g = max(p, p_min)/(γ-1)` (326) → reattach scalars (345).

### 3.2 Generic RK schemes (`astronomix/_integrators/_explicit_rk.py`)
Contract (12-38): `pre_stage(u)->u` (boundary fill), `rhs(u, dt_stage)->du` (= `dt_stage*L(u)`),
`post_stage(u)->u`, `finalize(u)->u`, optional `lsrk_increment(u, du, a, dt)->du`.

| Scheme | Signature | Registers (full-state copies in the loop carry) |
|---|---|---|
| `ssprk4` (Spiteri–Ruuth SSPRK(5,4), 3-register Shu–Osher form, 86-188) | `ssprk4(u0, dt, *, rhs, pre_stage=_identity, post_stage=_identity, finalize=_identity)` (191) | `u0` (closure) + `(u_curr, u_final)` carry = 3, plus transient `du` (and `u_formed` with a post_stage hook) |
| `ssprk33` (Shu–Osher, 307-311, via `_two_register_ssprk` 314) | `ssprk33(u0, dt, *, rhs, pre_stage=…, post_stage=…, finalize=…)` (375) | `u0` + `u_curr` = 2, plus `du` |
| `lsrk4` (Carpenter–Kennedy 2N, coefficients 405-418) | `lsrk4(u0, dt, *, pre_stage=_identity, finalize=_identity, rhs=None, lsrk_increment=None)` (421) | carry `(u, du)` = 2; **no `post_stage`** |

SSPRK weights are summed to one exactly; non-float64 states use the difference form `u0 + kcurr(u_curr-u0) + du`
(`_weights_exact_in`, 64-77; commit `d35d087f`). `ssprk4` now applies `pre_stage` before the 5th RHS too (283;
commit `4746ed40`). For MHD the "state" is the tuple `(q, bx, by, bz)`, so every register is 1 conserved + 3 face
arrays. `lsrk4` hands **every stage the full `dt`** (stage weights live in `a`,`b`), so `explicit_sources` sees
`dt` (not `b_i dt`) inside LSRK4 stages.

### 3.3 Drivers (`_time_integrators/_ssprk.py`)

| Driver | Signature (all `@jax.jit(static=[registered_variables, config], donate=state args)`) | Notes |
|---|---|---|
| `_ssprk_with_ct` (276-605) | `(conserved_state, bx_interface, by_interface, bz_interface, gamma, grid_spacing, dt, params, helper_data, config, registered_variables, internal_energy_density=None)` | `rhs` (334-541): `update_cell_center_fields` → PP inflow reference → per-axis WENO flux `_weno_flux(axis)` (or `_riemann_flux_increment`) → divergence (Pallas `_hydro_flux_div_axis_pallas` or `-dt/dx(F-shift F)`) → CT (`_constrained_transport_rhs_from_slices` or `flux_form_ct_rhs[_with_energy]`) → `ct_upwind_dissipation_rhs` → `resistive_face_increment` → `explicit_sources(…, density_fluxes, density_increment)`. `pre_stage` = BC fill of q and stacked B (551); `post_stage` = cell-centre rebuild, only for PP or RIEMANN_FLUX with ideal gas (576-597); `ssprk33` if `SSPRK33` else `ssprk4` (598). On a mesh with RIEMANN_FLUX: `_riemann_flux_rhs_on_padded_shards` (202, 544). |
| `_hydro_step_rhs` (627-811) | `(current_q, dt_tilde, *, params, config, registered_variables, gamma, grid_spacing, helper_data, density_fluxes_needed: bool, internal_energy_density=None)` | shared RHS of SSPRK and LSRK4 fallback; fused Pallas path unless density fluxes are needed (conservative gravity, 608-624) |
| `_ssprk_hydro` (814-898) | `(conserved_state, gamma, grid_spacing, dt, params, helper_data, config, registered_variables, internal_energy_density=None)` | `pre_stage` BC fill; no post_stage |
| `_lsrk4_hydro` (901-1071) | same as `_ssprk_hydro` | `lsrk_increment` (962) folds `a*dq` into the Pallas divergence kernel (`scale_in=a_coef`, `rhs_accumulator=dq`) then adds `explicit_sources(q, dt_step, …, density_increment=dq[ρ])`; fallback `a*dq + _hydro_step_rhs(q, dt)` |
| `_lsrk4_with_ct` (1074-1588) | same as `_ssprk_with_ct` | `stage_rhs` (1163) incl. kept-x-halo multi-GPU fast path (1137-1161, not with PP/dual energy); B registers `db = a*db + rhs_b` (1558-1571); `finalize` rebuilds cell-centred B **without `params`** (1575-1580) |

`_stage_remat(fn, config)` wraps RHS/hooks in `jax.checkpoint` when `rematerialize_stages` (105-127).

### 3.4 Stage ingredients
- WENO flux splitting: `_weno_flux(conserved_state, params, config, registered_variables, axis, internal_energy_density=None, inflow_reference=None)`
  (`_interface_fluxes/_weno.py:1219`) → `_weno_flux_axis_dispatch` (900): Pallas hydro (`_hydro_pallas_flux_supported`,
  `_weno_pallas.py:418`), Pallas ideal MHD (3D only, `_mhd_pallas_flux_supported`, 1666), Pallas isothermal MHD
  (3818), else native `_weno_flux_x_native` (`_weno.py:186`) / `_weno_flux_transverse_native` (767). Every Pallas
  path is `diffable_pallas_call` (native tangent) or, with BACKWARDS+`pallas_adjoint`, `pallas_vjp_call`. Weights:
  JS (`_weno_weights.py:22`), AD-safe (70), WENO-Z (129). Positivity: `_weno_positivity.py`
  (`positivity_preserving_interface_flux` 605, `mhd_inflow_reference` 479) + Pallas twin.
- R5-FD (`scheme=RIEMANN_FLUX`, `_interface_fluxes/_riemann_flux.py`, docstring 1-60): cell primitives → interface
  basis → WENO5-Z characteristic face states with MP bounds → HLLEM_T / HLLD_BOUNDED / HLLC / HLL → cell-flux
  correction with ramp → H-correction → guard towards LLF. Entry `interface_flux` (1887); services
  `maximum_signal_speed` (1712), `transverse_compression` (1737), `velocity_fall` (1794). Straight-through sibling:
  `_straight_through.py:43,58`.
- CT (HOW-MHD): `_magnetic_update/_constrained_transport.py` — `_constrained_transport_rhs_from_slices` (154),
  `update_cell_center_fields(conserved_state, bx, by, bz, config, registered_variables, params=None)` (337; holds
  pressure under WENO_FLUX_SPLITTING, energy under RIEMANN_FLUX), `ct_upwind_dissipation_rhs` (493),
  `initialize_interface_fields` (667, exported). Flux-form CT of R5-FD: `_flux_form_ct.py`, `_energy_flux.py`,
  `_rebuild_energy.py`.
- Explicit sources enter **inside every RHS** after the flux divergence (`_ssprk.py:529`, `799`, `1035`, `1495`).
- Positivity: PP WENO inside the reconstruction; `post_stage` rebuild (SSPRK only); `clamp_in_estimates` in
  fluxes/eigenvalues; per-step HARD_FLOOR and `step_retry` outside (§2.3). No pointwise in-stage floor.
- Timestep (`_finite_difference/_timestep.py`): `_cfl_time_step_fd(primitive_state, grid_spacing, dt_max, gamma,
  config, params, registered_variables, C_CFL=0.8)` (405, MHD) and `_cfl_time_step_fd_hydro` (764, same
  signature), both `dt = C_CFL*dx/(λx+λy+λz)` (sum over axes, 388/522/645/746), tightened by
  `_apply_parabolic_and_source_limits` (90: viscous, resistive, explicit-cooling, conductive limits). Pallas-backed
  "fast" estimators `_cfl_time_step_fd_mhd_fast` (291), `_cfl_time_step_fd_hydro_fast` (680). Unchanged formula.

### 3.5 Pallas kernels and selection
Kernel files: `_weno_pallas.py`, `_weno_positivity_pallas.py`, `_riemann_flux_pallas.py`,
`_constrained_transport_pallas.py`, `_flux_form_ct_pallas.py`, `_energy_flux_pallas.py`, `_ssprk_pallas.py` (per-axis
divergence with `input_output_aliases`, `scale_in` for LSRK4, 127). Selection is by plain-Python predicates at trace
time (`_backend_is_pallas(config)` in `_pallas_helpers.py:72` + `*_supported(state, config)`: block shape must divide
every extent, else silent native fallback). `pallas_ct` gates the HOW-MHD CT kernels. `GHOST_CELLS` vs
`PERIODIC_ROLL`: roll layout has `num_ghost_cells=0`, stencils use `_shift`/`sharded_roll`; ghost layout pads by
`num_ghost_cells` and refills before **every** RHS via `pre_stage`.

### 3.6 LSRK4 (former `RK4_LSRK`) — then vs now
At 0b40b327: constant `RK4_LSRK = 3` (`simulation_config.py:142 @0b40b327`), dispatch
`if config.time_integrator == RK4_LSRK` (`_finite_difference/_state_evolution/_evolve_state.py:254,315 @0b40b327`),
drivers `_lsrk4_hydro` (`_ssprk.py:912 @0b40b327`) and `_lsrk4_with_ct` (1086), same generic `lsrk4`, plus an OOM
hint in `time_integration.py:170 @0b40b327`. At HEAD: `LSRK4 = 12`, `config.solver_config.time_integrator == LSRK4`.
Body diff (old 912-1640 vs new 906-1588): `_weno_flux_x/y/z` → `_weno_flux(axis=…)`;
`_time_integrator_sources(q, density_fluxes, drho, dt, …)` → `explicit_sources(q, dt, gamma, config, params,
helper_data, registered_variables, density_fluxes=…, density_increment=…)`; `fd_ohmic_interface_rhs(…, config)` →
`resistive_face_increment(bx, by, bz, eta, dt, dx, dimensionality)`; `config.weno_positivity_preserving` →
`config.solver_config.…`; cold-crush blend branches removed. Restrictions now enforced: LSRK4 only with
`WENO_FLUX_SPLITTING` (1894); no post-stage rebuild (so PP-WENO ideal MHD loses the stage resync); no SSP property.

**To add any further integrator** (e.g. a fork-specific variant): constant with a value disjoint from the FV group
(`simulation_config.py:93-100`) and in `FD_TIME_INTEGRATORS` (1101) and the message in `get_solver_config` (1136);
scheme rules in `finalize_config` (1879/1894); a generic scheme in `_integrators/_explicit_rk.py` following the
`(u0, dt, *, rhs, pre_stage, post_stage, finalize)` contract; drivers in `_ssprk.py` that reuse `_hydro_step_rhs`
(hydro) or the `rhs` closure of `_ssprk_with_ct` (MHD; it already threads CT, upwind EMF, resistivity, PP inflow
reference and `explicit_sources`); BC fill in `pre_stage`; cell-centre rebuild in `post_stage`/`finalize`;
dispatch in `_evolve_state.py:214,275`; optionally the OOM hint (`time_integration.py:208`), the export in
`astronomix/__init__.py`, `tools/migrate_config.py` and `pytests/hydrodynamics/test_ghost_cell_count.py`.

---

## 4. Finite-volume scheme (`astronomix/_finite_volume/`)

- Entry: `_evolve_state_fv(primitive_state, dt, gamma, config, params, helper_data, registered_variables,
  step_index=0, driving_state=None)` (`_evolve_state.py:44-100`): split scalars → `vl2_step` / `rk2_ssp_step` /
  `muscl_hancock_step` → driving kick → reattach scalars.
- Integrators (`_integrators.py`): `vl2_step` (227-419: BC fill, GLM `c_h`/damping, predictor `0.5dt` DONOR_CELL,
  sources, BC fill, corrector `dt` with configured reconstruction, sources, BC fill; Pallas stages unless gravity;
  CT layout converted in/out); `rk2_ssp_step` (487-531: two `_forward_euler_stage` (431) + conserved average);
  `muscl_hancock_step` (598-670: sources half step before/after the sweeps by explicit midpoint, Strang sweeps
  `_strang_sequence` (543); INDUCTION_SOURCE: full sweeps x,y,z alternating with `step_index` parity, parabolic
  cleaning). `_add_explicit_sources(new_W, stage_W, stage_dt, gamma, config, params, helper_data, rv)` (142) adds
  `explicit_sources` in array form after every stage (also after fused kernels).
- Stage: `fv_stage(stage_primitive_state, base_conserved_state, stage_time_step, reconstruction, cleaning_speed,
  damping_factor, gamma, config, params, registered_variables, stage_potential=None, initial_potential=None,
  axes=None, predictor_half_step=None, helper_data=None)` (`_stage.py:816`) = `_flux_update` (590: reconstruction,
  Riemann fluxes, FOFC, divergence) + `_sources_and_conversion` (718: Athena gravity, Dedner/CT, primitive
  recovery with floors). `_update_ghost_cells` (1026).
- Riemann (`_riemann/`, dispatch `_interface_frame._interface_flux_from_states`, 225-281): hydro `HLLC` =
  `hllc_hydro_flux` with **PVRS wave speeds (Toro 10.5.2, AthenaPK `hydro_hllc.hpp`)** (`_hllc.py:21-24`); `HLL` =
  `hlle_hydro_flux` / `hlle_mhd_flux` with **Roe/Einfeldt** speeds (`_hlle.py:292`, 29); `LAX_FRIEDRICHS` = local LF
  (`_llf.py`); `HLLD` Miyoshi–Kusano GLM (`_hlld.py:43`, VL2 only); `HLL5R` (`_hll5r.py:280`, INDUCTION_SOURCE).
  Barotropic gas: HLL/LF only.
- Divergence control: `_divergence/_glm.py` (`_cleaning_speed_and_damping` 193, `_dedner_source` 128),
  `_constrained_transport.py` (VL2+CT, periodic only, `_ct_field_update` 501), `_induction_source.py`
  (`_parabolic_cleaning` 154).
- Reconstruction/limiters: `_reconstruction.py` (`_limited_slopes` 212, van Leer with tie JVP 105-168,
  `_hancock_predictor` 423, `_reconstructed_face_states` 495).
- FOFC: `_flux_correction._first_order_flux_correction` (251), up to `NUM_FLUX_CORRECTION_ATTEMPTS=4` (59), LLF
  donor-cell fluxes for flagged cells.
- Pallas: `_stage_pallas._fv_stage_pallas` (982; supported 125: Cartesian, no CT, ghost cells only on one device,
  block tiles grid/shards), adjoint `_stage_adjoint_pallas.py`, split-scheme kernels `_reference_pallas.py`.
- Timestep (`_timestep.py`): `_cfl_time_step(primitive_state, config, params, registered_variables)` (243) =
  `_advective_time_step` (273) + the FD parabolic/cooling limits; `_source_term_aware_time_step(…, helper_data, rv,
  current_time)` (429); VL2 signal speed (126), HLL5R speed (194).

---

## 5. Physics-source plumbing

### 5.1 Hook 1 — in-stage (`_modules/_explicit_sources.py`)
```python
@partial(jax.jit, static_argnames=["config", "registered_variables"])
def explicit_sources(conserved_state, dt, gamma, config, params, helper_data, registered_variables,
                     density_fluxes=None, density_increment=None, primitive_state=None) -> STATE_TYPE
```
(111-123). Returns the **increment** of the conserved state over `dt` (zeros if nothing active). Order inside: 3D
wind `_wind_ei3D_source` → cooling (difference of conserved states before/after `update_pressure_by_cooling` over
`dt`; later modules read the cooled state) → gravity `_fd_gravity_source` (every scheme but VL2; Poisson solve in
**every stage**) → viscosity → conduction → resistive energy/curl term (154-217). Static gates
`wind_source_active` (60), `gravity_source_active` (66), `has_explicit_sources` (73). Called: FD from each RK RHS
with `dt_stage` (SSPRK: `krhs_i*dt`; LSRK4: `dt`); FV after each stage (`_integrators.py:142`); MUSCL around the
sweeps. With the Pallas backend the sources are always array form added after the kernel; the fused FD hydro
WENO+div path is skipped only when a conservative gravity coupling needs `density_fluxes`
(`_ssprk.py:608-624,693`); VL2 with gravity runs native.

### 5.2 Hook 2 — once per step (`_modules/_per_step_updates.py`)
```python
def per_step_updates(primitive_state, dt, config, params, helper_data, registered_variables, current_time) -> STATE_TYPE
```
(120-195), called before the evolve with `current_time = time + dt` (end of step). Order: spherical-1D wind
`_wind_injection` (non-3D wind only, 147) → **user `config.per_step_update(primitive_state, dt, current_time,
config, params, helper_data, registered_variables) -> primitive_state`** (158-167; padded state, ghost cells and
all trailing rows (interface B, `g`, scalars) included; `helper_data` holds only what built-ins request, §12;
differentiable inputs in `params.per_step_update_params`) → HARD_FLOOR `_apply_density_floor` (43-117) + pressure
floor. Operator-split updates inside the step: passive scalars (start of step), turbulence kick (end of step).
A user source is thus either operator-split via `per_step_update` (once per step, primitive state) or must be
added to `explicit_sources` (in-stage; no user hook exists there).

### 5.3 Built-in modules

| Module | Options | Wired at |
|---|---|---|
| `_gravity/` | `GravityConfig`, params `gravitational_constant`, `gravitational_potential` | hook 1 (`_fd_gravity_source`); VL2: `_finite_volume/_gravity_coupling.py:38,67` |
| `_cooling/` | `cooling_options.py` (`CoolingConfig`, `CoolingParams`) | hook 1 |
| `_viscosity/_viscosity.py` | `DiffusionConfig.viscosity`, `params.viscosity` | hook 1 (`viscosity_source` 111) |
| `_conduction/_conduction.py` | `DiffusionConfig.thermal_conduction`, `params.thermal_conductivity` | hook 1 (`conduction_source` 183) |
| `_resistivity/_resistivity.py` | `DiffusionConfig.resistivity`, `params.resistivity` | CT RHS (`resistive_face_increment` 100) + hook 1 (`resistive_source` 169) |
| `_stellar_wind/` | `WindConfig(stellar_wind, num_injection_cells=10, wind_injection_scheme=EI, trace_wind_density)`, `WindParams(wind_mass_loss_rate, wind_final_velocity, pressure_floor=1e5)` (`stellar_wind_options.py:19-33`) | 3D: hook 1 (`_wind_ei3D_source` 337); 1D spherical: hook 2 (`_wind_injection` 47) |
| `_turbulence_driving/` (TurbGen) | `TurbulenceDrivingConfig(turbulence_driving, dimensionality, box_size, spectral_form=PARABOLA, k_min=1, k_max=3, power_law_exponent=-2, angles_exponent=1, num_steps_per_turnover=10, random_seed=42, amplitude_auto_adjust)`, `TurbulenceDrivingParams(velocity, k_driving, solenoidal_weight, amplitude_factor)`, state `TurbulenceDrivingState(ou_phases, step, key, amplitude_adjustment)` | loop carry + `apply_turbulence_driving` at end of each evolve (`_turbulence_driving.py:358`) |
| passive scalars | `PassiveScalarConfig` | evolve start/end (§8) |
| user hook | `per_step_update` | hook 2 |

Removed modules: cosmic rays, shock finder, neural-net force, CNN corrector, frame tracking (now examples via
`per_step_update`), old `_turbulent_forcing`.

---

## 6. Cooling (`_modules/_cooling/`)
Constants (`cooling_options.py:21-29`): curves `SIMPLE_POWER_LAW=1`, `PIECEWISE_POWER_LAW=2`,
`NEURAL_NET_COOLING=3`, `NEURAL_NET_COOLING_WITH_DENSITY=4`, `SIMPLE_MIXING_LAYER_COOLING=5`; methods
`EXPLICIT_COOLING=1`, `IMPLICIT_COOLING=2`. Containers: `SimplePowerLawParams(factor, exponent,
reference_temperature)`, `PiecewisePowerLawParams(log10_T_table, log10_Lambda_table, alpha_table, Y_table,
reference_temperature)`, `CoolingNetConfig/Params`, `MixingCoolingParams(xi, mach_number, density_contrast)`,
`CoolingCurveConfig(cooling_curve_type, cooling_net_config)`, `CoolingConfig(cooling=False,
cooling_method=IMPLICIT_COOLING, cooling_curve_config)`, `CoolingParams(hydrogen_mass_fraction=0.76,
metal_mass_fraction=0.02, floor_temperature=1e4, resolution_limiter_alpha=0, clamp_to_floor=False,
max_cooling_fraction=0, heating_rate=0, cooling_curve_params)` (121-211).
Entry `update_pressure_by_cooling(primitive_state, registered_variables, cooling_config, simulation_params,
time_step, grid_spacing=0.0)` (`_cooling.py:542-557`, static `grid_spacing`); explicit (359) / implicit safeguarded
Newton (406); rate `_cooling_rate` (235). Tables: `schure_cooling` (`_cooling_tables.py:73`), `athenak_ism_cooling`
(175). Mixing model `update_pressure_by_cooling_mixing` (`_simple_mixing_cooling.py:201`). The Townsend
temporal-evolution functions were deleted (dead code, −258 lines); no new method. FD unchanged (in-stage); **FV
cooling moved from once-per-step to in-stage** (commit `c67fa51e`). Explicit cooling adds a dt limit
(`_finite_difference/_timestep.py:149-185`). No chemistry/species network upstream.

## 7. Gravity (`_modules/_gravity/`)
`_compute_total_potential(gas_density, grid_spacing, config, params, registered_variables, G=1.0)`
(`_gravity.py:54`) = FFT self-gravity `_compute_gravitational_potential(gas_density, grid_spacing, config, G)`
(`_poisson_solver.py:155`; periodic spectral or discrete-Laplacian kernel, else Hockney–Eastwood open; mixed
boundaries treated as open) + external potential padded by `_pad_external_potential` (`_utils.py:25`). **New:**
on a ghost-cell field the solve uses the interior only (periodic: wrap-pad; open: ghost density zeroed),
`_poisson_solver.py:219-226`. X-sharded 3D periodic solve via `parallel.distributed_fft` (97). Couplings
`_fd_gravity_source(primitive_state, density_fluxes, drho, dt, config, params, registered_variables)` (213),
work-flux correction (393). VL2: Athena++ coupling, two (three with time-centred source) Poisson solves per step.

## 8. Variable registry and passive scalars
`RegisteredVariables` fields (`variable_registry/registered_variables.py:71-145`): `num_vars, density_index,
velocity_index, momentum_index, magnetic_index, interface_magnetic_field_index, magnetic_psi_index,
magnetic_psi_active, pressure_index, energy_index, wind_density_index, wind_density_active, internal_energy_index,
internal_energy_active, passive_scalar_index, num_passive_scalars, passive_scalars_active` (removed:
`cosmic_ray_n_*`, `shock_history_*`). `get_registered_variables(config)` (179-398) layouts:

| Config | Rows |
|---|---|
| FD hydro 1D/2D/3D | `ρ, v…, p` (3/4/5) |
| FD MHD ideal | `ρ, vx, vy, vz, p, Bx, By, Bz, bx, by, bz` (11; face rows store `i+1/2`) |
| FD MHD barotropic | `ρ, v(3), B(3), b(3)` (10, `pressure_index=-1`) |
| + dual energy | `g` appended (FD ideal gas only) |
| FV VL2/INDUCTION MHD | `ρ, v(3), p, B(3), ψ` (9) / CT `…, B(3), b(3)` (11) / INDUCTION `…, B(3)` (8) |
| FV hydro | as FD + optional `wind_density` (MUSCL only) |
| barotropic FV | pressure slot removed (`_without_pressure_slot`, 150) |
| passive scalars | contiguous block **last**, every layout (380-386) |

Scalars (`_fluid_equations/_passive_scalars.py`): stored as primitive ratios `C`; split off and advected at the
start of every step in both solver families (`split_off_passive_scalars`, 532; `reattach_passive_scalars`, 580) with
WENO5 + SSP-RK3 on a companion density and the consistent mass flux `F_s = F_ρ C_face` (`advect_passive_scalars`,
358); sub-steps from CFL and `h|div v|<=0.5` (`_substep_count`, 315; masked static loop under BACKWARDS); only
physical bounds from `PassiveScalarConfig.bounds` (clip with derivative 1 on the bound, 129; `_scalar_bounds`,
679); **no renormalisation (no sum-to-one)**; ghost fill `_fill_scalar_ghost_cells` (712: periodic/open/reflective).
Scalars require Cartesian geometry and add 9 ghost layers (12 in 3D).

## 9. Boundaries (`_geometry/boundaries.py`)
`_boundary_handler(primitive_state, config, registered_variables, params, type_handled=PRIMITIVE_GAS_STATE)`
(373-412): 1D `_apply_axis_bcs_1d` (320), 2D/3D `_apply_axis_bcs` per axis (229): open (copy), reflective (mirror +
negate row index == array axis, 116/138), periodic (91), fixed / fixed-open-momentum from
`params.fixed_boundary_state` (conservative form not for MHD/barotropic), 2D MHD jet (158). Per-face types via
`BoundarySettings`. PERIODIC_ROLL: no ghost cells, no handler call. Ghost layers required by `finalize_config`
(`_required_ghost_cells`, 1257; rounded to multiples of 4 in 3D / 2D hydro, 1215): FD hydro 3 in 1D / 4 in 2D-3D, +4th-order
gravity/conduction 4, viscosity 6 (8 after rounding), dual energy ≥4, MHD 9 in 1D-2D / 12 in 3D, PP ideal MHD 10-11
(12 in 3D), scalars 9 (12 in 3D); RIEMANN_FLUX with the default ramp: hydro 5 in 1D / 8 in 2D-3D, MHD 8 (smooth
limiters / `ad_smooth_sibling`: hydro 8, MHD 11→12); FV `max(2, _module_reach)` (scalars → 9). Sharded arrays: no explicit halo exchange in
the handler — the global padded array is partitioned by XLA; Pallas kernels exchange halos on a periodic ring in
`_pallas_call_sharded` (global ghost layers absorb the wrap; UNVERIFIED for every kernel). Known open issue:
reflective walls on `MAGNETIC_FIELD_ONLY`/`VELOCITY_ONLY` stacks negate the wrong component and mirror face values
like cell values (`ROADMAP.md`, "Known open issues").

## 10. Multi-device / multi-process
- User side: `mesh = jax.make_mesh((1, px, py, 1), (VARAXIS, XAXIS, YAXIS, ZAXIS))`; `sharding =
  NamedSharding(mesh, PartitionSpec(VARAXIS, XAXIS, YAXIS, ZAXIS))`; `state = jax.device_put(state, sharding)` or
  `jax.jit(build, out_shardings=sharding)()`; `time_integration(…, sharding=sharding)` (README 209-229;
  `pytests/_benchmark_utils.py:124-134`; `examples/scripts/multi_gpu/multi_node.py:170-220`). Differentiating a
  sharded run requires holding `pallas_mesh_context` around the outer trace (`_pallas_helpers.py:337-360`).
- `parallel.init_distributed(verbose=True) -> DistInfo` (`parallel/distributed.py:61`; `DistInfo` 28):
  `jax.distributed.initialize(local_device_ids=…)` under Slurm/Open-MPI, tolerant of double init; must run
  before importing astronomix (73-77).
- `_pallas_helpers.py`: `pallas_mesh_context(mesh, spec=None, halo_exchange=PAIR_ALL_TO_ALL)` (337, contextvars);
  `_pallas_call_sharded(kernel_build_fn, state_inputs, other_args=(), *, halo, block_shape, num_state_outputs=1,
  input_halos=None, output_halo=None, local_output=False, separate_halos=False)` (893: shard_map + ppermute or
  pairwise all_to_all); `sharded_roll` (390); `shard_map_on_padded_shards` (1148); `_resolve_state_pspec` (604).
  R5-FD on a mesh: `_time_integrators/_padded_stage.py` (`padded_stage_supported` 142; periodic only, halo 5/8).
  FV Pallas stage refuses GHOST_CELLS on a >1-device mesh (`_stage_pallas.py:146-152`) → native.
- Distributed FFT (`parallel/distributed_fft.py`): `spectral_mesh` (55), `fft_block`/`ifft_block` (115/136),
  `distributed_fft(field, mesh=None, communicate=True)` (185), `distributed_ifft` (202); `communicate=False` warm-up
  to avoid the multi-device-per-process cuFFT-plan deadlock (docstring 21-28). Sharded spectra:
  `analysis_helpers/sharded_spectra.py:125`.

## 11. Snapshots, checkpoints, restart
- ON_DEVICE: `build_snapshot_store(config, number_of_snapshots, state_shape)` / `record_snapshot(…)`
  (`_snapshotting/_snapshot_diagnostics.py:318,335`); `SnapshotData` fields (`data_classes/simulation_snapshot_data.py`):
  `time_points, states, final_state, total_mass, total_energy, internal_energy, kinetic_energy, gravitational_energy,
  radial_momentum, magnetic_divergence, kinetic/magnetic_energy_spectrum, helicity_spectrum, k_spectra,
  temperature_pdf, runtime, num_iterations, temporary/argument/total_memory_bytes, current_checkpoint`.
- Callback: `snapshot_callable(time, state, registered_variables)` gets the **padded** loop state
  (`time_integration.py:1020-1030`), evenly spaced only (ignores `use_specific_snapshot_timepoints`, 1032); user
  must use `jax.debug.callback`. Ignored under TO_DISK.
- TO_DISK (`time_integration.py:1238-1376`): `num_snapshots` equal segments over `[t_start, t_end]`; each segment
  jitted `_run_segment` (1197: seed `g`, pad+BC, `_integrate_core`, unpad); after each segment
  `save_loop_checkpoint(writer, step=start_step+i+1, time, primitive_state, driving_state, num_iterations)`.
  `_orbax_storage.py`: synchronous `ocp.Checkpointer(ocp.StandardCheckpointHandler())`, one dir per step
  `<root>/<step>`, tree `{time, primitive_state (unpadded, sharded per device), num_iterations,
  turbulence_driving (key as key_data, replicated)}` (85-107); `loop_checkpointer(directory)` (110),
  `latest_step` (149), `load_loop_checkpoint(directory, step=None, *, sharding=None) -> LoopCheckpoint(time,
  primitive_state, driving_state, num_iterations, step)` (202; restores full-rank leaves onto `sharding`).
- Restart: `restart_from_latest_checkpoint(directory, params, *, step=None, sharding=None) -> (primitive_state,
  params(t_start=time), LoopState)` (`setup_helpers/restart.py:25`), then `time_integration(state, config, params,
  rv, sharding=…, restart_state=restart)` with TO_DISK. Stored beyond the fluid array: time, cumulative iteration
  count of that call, driving state (OU phases, step, RNG key, amplitude). Not stored: `step_index` (split-MHD
  sweep parity restarts per segment), per-step-update state (none exists), CFL history. Restart is bit-exact
  (`pytests/turbulence_driving/test_driving_in_the_time_loop.py:290`).

## 12. Helper data (`data_classes/simulation_helper_data.py`)
`HelperData` (42-82): `geometric_centers` (`(Nx,Ny,Nz,dim)` meshgrid in Cartesian >1D), `volumetric_centers`,
`cell_centers_x/y/z` (1D, `N+2ngc`), `r` (distance to box centre, dim>1), `r_hat_alpha`, `cell_volumes`,
`inner/outer_cell_boundaries`. `_helper_data_requirements(config)` (106-175) turns on only: spherical FV geometry
terms; wind (volumes, boundaries, centres, r); 1D volume diagnostics; radial momentum. `get_helper_data(config,
sharding=None, padded=False, requirements=None)` (233; `None` → all fields, for IC building); `_apply_sharding`
constrains only 3D `geometric_centers` (423); `_unpad_helper_data` (456). Inside `time_integration` a run with no
wind gets **all-None helper data**, including in `per_step_update`.

## 13. Progress bar / logging / runtime checks
`_show_progress(iteration, total, …)` (`time_stepping/_progress_bar.py:61`) via `jax.debug.callback` every step;
non-TTY: throttled plain-text log (0.5 % buckets, 60 s heartbeat, prints dt) (`_PlainTextProgressLog`, 22);
disabled inside TO_DISK segments. `print_elapsed_time` compiles first, then times; `runtime_debugging` →
checkify (§2.1); `_warn_if_clock_stalled` RuntimeWarning (696). `finalize_config` prints its overrides.

## 14. Tests (`pytests/`, a real pytest suite now)
`pyproject.toml:30-40`: `testpaths=["pytests"]`, `addopts="-m 'not slow'"`, markers `x64`, `slow`, `gpu`,
`devices(n)`. `pytests/conftest.py`: `JAX_PLATFORMS=cpu` → 4 host devices via
`--xla_force_host_platform_device_count=4` (52-56); else `autocvd(num_gpus=1)` if no `CUDA_VISIBLE_DEVICES` (57-62);
`x64` modules run under `jax.enable_x64(True)` (65-72); `gpu`/`devices` skips (75-81); `--reproduce-paper` option.
Directories: `differentiability/`, `hydrodynamics/`, `mhd/`, `modules/` (one cross-scheme test per module),
`parallel/`, `self_gravity/`, `turbulence_driving/`, `viscosity/`, `runners/` (Slurm shell scripts), top-level
`test_time_integration_precision.py`, `test_reproduce_paper.py`. Coverage pointers: Pallas vs native —
`mhd/test_riemann_flux_kernels.py`, `hydrodynamics/test_riemann_flux_hydro_kernels.py`,
`test_barotropic_weno_kernels.py`, `test_barotropic_stage_kernel.py`, `test_fv_stage_kernel_explicit_sources.py`,
`mhd/test_reference_kernel.py`, `mhd/test_alfven_wave_3d.py`, `turbulence_driving/…:417`; interpreter-mode Pallas on
CPU (`pallas_interpret=True`) in `test_fv_stage_kernel_on_a_mesh.py`, `mhd/test_padded_stage_halo.py`,
`mhd/test_straight_through.py`, `differentiability/test_pallas_weno_adjoint*.py`; sharded —
`parallel/test_distributed_fft.py`, `mhd/test_padded_stage_halo.py`, `hydrodynamics/test_fv_stage_kernel_on_a_mesh.py`,
`differentiability/test_pallas_weno_adjoint_sharded.py`, `turbulence_driving/…:405` (4 devices = 1 device); Orbax
round trip + restart — only `turbulence_driving/test_driving_in_the_time_loop.py:243-318`. Ghost-cell counts pinned
in `hydrodynamics/test_ghost_cell_count.py`. Probes `_sharded_correctness_probe.py`, `_dist_sanity.py` are scripts.

## 15. JAX-version sensitivity
- Pins (`pyproject.toml`): `jax >=0.9.2,<0.10` (was `>=0.4.0` at 0b40b327; commit `ea21c05b`: Triton lowering
  deprecated in 0.11), `orbax-checkpoint >=0.11.0,<0.11.11` (comment still cites JAX 0.6.2), `equinox >=0.10.10`.
- Pallas/Triton: `from jax.experimental import pallas as pl` and `from jax.experimental.pallas import triton as
  pltriton` guarded (`_pallas_helpers.py:61-70`); `pltriton.CompilerParams(num_warps=…)` (216); `pltriton.load` with
  masks in `_finite_volume/_reference_pallas.py:262`. Kernel modules using `pl.*`/`pltriton.*`: `_weno_pallas.py`
  (56 hits), `_constrained_transport_pallas.py` (47), `_weno_positivity_pallas.py`, `_ssprk_pallas.py`,
  `_riemann_flux_pallas.py`, `_flux_form_ct_pallas.py`, `_energy_flux_pallas.py`, `_stage_pallas.py`,
  `_stage_adjoint_pallas.py`, `_reference_pallas.py`. Comment "compile-at-parity on jax >= 0.10" for in-kernel
  `jax.vjp` (`_weno_pallas.py:2562`).
- `shard_map`: `from jax.shard_map import shard_map` (≥0.8) with `jax.experimental.shard_map` fallback
  (`_pallas_helpers.py:41-44`); `from jax import shard_map` with fallback (`parallel/distributed_fft.py:38-41`,
  `_modules/_gravity/_poisson_solver.py:25-28`).
- Private/unstable APIs: `jax._src.sharding_impls.UnspecifiedValue` (`time_integration.py:537`);
  `equinox.internal._loop.checkpointed.checkpointed_while_loop` (`_time_loop.py:56`);
  `jax.custom_derivatives.SymbolicZero, custom_vjp_primal_tree_values` (`_pallas_helpers.py:34`); `jax.core.Tracer`
  checks; trace-time reads of `jax.config.jax_enable_x64` (`_eigen_mhd.py:40,372,465,550`, `_eigen_mhd_baro.py`,
  `_weno_pallas.py:2069`, `_riemann_flux_pallas.py:2431`); tests use `jax.enable_x64` as a context manager and
  `jax.make_mesh(..., axis_types=(AxisType.Auto,)*4)`.
- `parallel/distributed.py:102-120`: version-dependent `jax.distributed.initialize` error texts (0.9 "once", 0.10
  "before any").
- Orbax: guarded `import orbax.checkpoint as ocp` catching any exception (old Orbax touches
  `jax.experimental.layout.DeviceLocalLayout`, removed in JAX 0.10; `_orbax_storage.py:44-67`); metadata API
  difference `metadata.tree` vs `metadata.item_metadata.tree` (`load_loop_checkpoint`); synchronous checkpointer
  chosen because async deadlocks single-process multi-device (module docstring); arrays `device_put` onto concrete
  sharding before save to avoid abstract-mesh shardings (`time_integration.py:1354-1365`).
- XLA bug workaround: `xla_disable_hlo_passes=multi_output_fusion` for RIEMANN_FLUX f64 GPU array form
  (jaxlib 0.9.2, `time_integration.py:135-164`).

## 16. Removed since 0b40b327 (library)

| Removed | Replaced by |
|---|---|
| `_finite_difference/_state_evolution/_evolve_state.py` | renamed `_finite_difference/_evolve_state.py` |
| `_finite_difference/_interface_fluxes/_flux_blending.py` (cold-crush blend) | nothing |
| `_finite_difference/_timestep_estimation/_timestep_estimator.py` | `_finite_difference/_timestep.py` |
| `_finite_volume/_state_evolution/` (`evolve_state.py`, `_pallas_evolve.py`, `_van_leer_integrator.py`, `_van_leer_pallas.py`, `limited_gradients.py`, `limiters.py`, `reconstruction.py`) | `_finite_volume/_evolve_state.py`, `_integrators.py`, `_stage.py`, `_stage_pallas.py`, `_reconstruction.py` |
| `_finite_volume/_riemann_solver/` (`hll.py`, `_athena_riemann_solvers.py`, `_lax_friedrichs.py`, `_riemann_solver.py`) | `_finite_volume/_riemann/` (+ `_interface_frame.py`) |
| `_finite_volume/_magnetic_update/_magnetic_field_update.py` (implicit FV MHD) | none (FV MHD = VL2 or INDUCTION_SOURCE) |
| `_finite_volume/_magnetic_update/_glm_divergence_cleaning.py`, `_vector_maths.py` | `_finite_volume/_divergence/_glm.py`, `_spatial_operators/_vector_maths.py` |
| `_finite_volume/_timestep_estimation/_timestep_estimator.py` | `_finite_volume/_timestep.py` |
| `_fluid_equations/_eigen_hydro_iso.py`, `_eigen_mhd_iso.py` | `_eigen_hydro_baro.py`, `_eigen_mhd_baro.py` |
| `_geometry/boundaries_legacy.py` | `_geometry/boundaries.py` |
| `_modules/_time_integrator_sources.py` (`_time_integrator_sources`) | `_modules/_explicit_sources.py` (`explicit_sources`, keyword args) |
| `_modules/_iteration_level_updates.py` (`_iteration_level_updates`, returned `(key, forcing, state)`) | `_modules/_per_step_updates.py` (`per_step_updates`, returns state) |
| `_modules/_turbulent_forcing/` | `_modules/_turbulence_driving/` (TurbGen; different model) |
| `_modules/_cosmic_rays/`, `shock_finder/`, `test_setups/reference_solutions/cr_*` | none |
| `_modules/_neural_net_force/`, `_modules/_cnn_mhd_corrector/`, `_modules/_frame_tracking/` | `per_step_update` + `examples/scripts/differentiability/network_updates.py`, `examples/gallery/mixing_layers/frame_tracking.py` |
| `data_classes/simulation_state_struct.py` | none |
| functions `_weno_flux_x/_y/_z`, `_ssprk4_with_ct`, `_ssprk4_hydro`, `_remat_axis_call`, `fd_ohmic_interface_rhs`, Townsend `*_temporal_evolution_function*` | `_weno_flux(axis)`, `_ssprk_with_ct`, `_ssprk_hydro`, none, `resistive_face_increment`, none |

---

## Surprises / traps for a port

1. **FD ghost layers grew** (`4746ed40`): 3D open-boundary MHD now pads 12 layers (was 4), passive scalars force 12
   in 3D, PP ideal MHD 12; and SSPRK54 refills the boundary before its 5th RHS. Open/reflective results change by
   design; memory and step time grow (MHD +40 % at 128³ per the commit). A user-set larger value is kept.
2. **FV HLL is now HLLE with Roe/Einfeldt speeds** (old: Davis `max(u+c)`), **HLLC uses PVRS speeds** (old: Einfeldt);
   HLLC_LM/AM_HLLC/HYBRID_HLLC are gone. Any FV-vs-FD result built on the old FV solvers changes.
3. Integer constants renumbered (VL2, LAX_FRIEDRICHS, HLLD, limiters, FD integrators, halo_exchange); stored ints
   in metadata/JSON mean something else now.
4. `RK4_LSRK` → `LSRK4` (rename, not removal); LSRK4 rejected with RIEMANN_FLUX; no post-stage resync.
5. FV cooling, FV viscosity, FV 3D wind and FV gravity (RK2_SSP/MUSCL) moved from once-per-step into the stages
   (`c67fa51e`); FV+gravity forces SIMPLE_SOURCE and MINMOD.
6. Self-gravity Poisson solve on ghost-cell grids now uses the interior only (open: ghost density zero).
7. `per_step_update` sees the padded state incl. ghost cells and trailing rows, and `helper_data` is usually all
   `None` (only wind/spherical/diagnostic fields are built). Compute coordinates yourself.
8. No user in-stage source hook: anything that must be in the RK stages (e.g. CGOLS injection as a source) has to
   be added to `_modules/_explicit_sources.py` (and to `has_explicit_sources`, which gates FV).
9. `restart_state` is honoured only with `snapshot_storage_mode=TO_DISK`; TO_DISK re-splits `[t_start, t_end]` into
   `num_snapshots` new segments on resume; checkpoint `num_iterations` restarts at 0 per call; snapshot callback is
   ignored under TO_DISK and receives the padded state otherwise.
10. Float32 runs: SSPRK stages use the difference form and the clock is a Kahan sum (`d35d087f`, `0d16ecac`); float32
   trajectories differ slightly from October (mass drift of +3e-8/step removed). Float64 is bit-identical.
11. `fixed_timestep` uses `t_end/num_timesteps` regardless of `t_start`.
12. `source_term_aware_timestep` is read only by FV; FD wind is in-stage with plain CFL.
13. Removed knobs with no replacement: `coldcrush_blend`, `per_step_specific_floor`, `minimum_specific_pressure`,
   `weno_epsilon` (now fixed 1e-7), `dual_energy_eta` (fixed 1e-3), `ad_remat="axis"`, `numerical_precision`
   (precision now = state dtype / x64), `random_seed` (driving only), `CYLINDRICAL`.
14. `OPTIMAL_BACKEND` is the default and asks `jax.devices()`: a CPU-only process (e.g. `JAX_PLATFORMS=cpu`) silently
   runs NATIVE_JAX; `finalize_config` must run before `time_integration` for the backend to be resolved.
15. Passive scalars: no sum-to-one renormalisation, only declared physical bounds; they now work in FV too.
16. JAX is pinned to 0.9.x (Triton lowering); Orbax to 0.11.0-0.11.10; private JAX/equinox imports listed in §15.
