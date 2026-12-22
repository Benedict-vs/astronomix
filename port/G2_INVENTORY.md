# G2 inventory: the files of main that are not on the port branch (task G2)

Source: `origin/main` = `16ee5301` of the fork, every tracked file outside `astronomix/` that the port branch
(`port/g2` = `port-upstream` `68b778bb`) does not have: 1513 files, of them 189 scripts / docs / data and 1324
figures, frames and npz. The list is `comm -23` of the two `git ls-tree` listings (LC_ALL=C).

Classes:
- **a**: runs the library or cgols.py (imports `astronomix` or `cgols`, runs `cgols.py`, calls private names, or
  writes/reads checkpoints for a run). Brought onto the port in commit "Port G2: scripts from main 16ee5301,
  unmodified" and adapted in the next commit where the port needs it. 82 files: 62 from the first G2 commits, plus
  (review M1, commit "Port G2 review") 20 files an (a) file or runner names or imports, copied unmodified:
  `cgols_fv_validate_compare.py` and `merge_b_analysis.py` (named by the HoreKa runners); for
  `paper_exports/paper1_numbers.py` the modules it imports (`cgols_cost_accuracy`, `_extra`, `cgols_fv_riemann`,
  `cgols_fvfd_statistics`, `cgols_fvfd_synthesis`, `cgols_scheme_convergence`, `cgols_structure_3d_plots`,
  `paper_exports/export.py`), the scripts it names (`cgols_sensitivity_rings`, `cgols_model_c_compare`,
  `cgols_outflow_per_radius`, `cgols_cluster_number_scaling`, `cgols_fv_precision`) and its data
  (`paper1_software.yaml`, `paper1/manifest.yaml`, `paper_exports/.gitignore`); for `cgols_scaling.py plot` its
  results JSON and table.
  `port/g2/check_runner_env.py` now asserts that every file a runner or cgols script names or imports is on the
  branch (`cgols_chemistry.py` included since task G1b).
- **b**: no run-time use of the library (frames, diag logs, caches, npz, plots, paper exports, cost tools, docs,
  figures, data), or only through an (a) module. Not copied: they arrive with the merge at the switch (PORT_SPEC 6).
  48 scripts/docs/data + 1324 figure-type files.
- **c**: superseded by the port or removed upstream. 36 files. The upstream-removed ones are unchanged on main
  since the merge base `0b40b327`, so the merge deletes them without a conflict. Two are fork-added and superseded
  (`pytests/cooling/cie_cooling.py`, `pytests/hydrodynamics/diagnostics_interval.py`): main added them, so the
  merge keeps them unless the merge commit removes them with `git rm`.
- **chem**: chemistry, 23 files; ported in task G1b (section below).

## Results in short

- Untracked in the main checkout (not on `origin/main`, so not in this list): `cgols_mock_ifu.py`,
  `cgols_setup_render.py`, `cgols_setup_rotate.py`. If they get committed to main before the switch, they need
  the same check (library use, files they name: `check_runner_env.py`) and a class here.
- Library use that changed: the solver switches moved into `config.solver_config` (`FDSolverConfig` /
  `FVSolverConfig`): `SimulationConfig(dual_energy=...)` (9 analysis scripts) and `config._replace(weno_z=...,
  weno_ad_frozen_weights=...)` (2 sensitivity scripts) fail on the port; the old FV modules
  (`_state_evolution._van_leer_integrator`, `_van_leer_pallas`) are gone (FOFC census, VL2 probe); the loop
  checkpoint has no PRNG key (`save_loop_checkpoint(..., driving_state=)`, IO bench).
- State layout: the registry of the port gives the same indices as main for FD (5 or 6 variables with dual energy)
  and FV (checked with both libraries), so the analysis scripts read main's and the port's checkpoints alike.
- Checkpoint format: the port writes `time`, `primitive_state`, `num_iterations` (+ `turbulence_driving` for driven
  runs). The tensorstore readers (`primitive_state`, `time`) are unaffected; `load_loop_checkpoint` of the port
  also restores main's checkpoints (it ignores `key_data`); only cgols.py's restart refuses them (G1).
  `cgols_final_to_checkpoint.py` already wrote the port's tree; the round trip is bit for bit.
- Enum integers: no script or cost record stores raw integers of the time integrator, limiter or Riemann solver
  (the cost tools store the `CGOLS_*` env strings). Nothing to map.
- Runner switches: `port/g2/check_runner_env.py` (all 38 shell files of the cgols folder incl. gpuq/, 31 with
  assignments): 400 literal assignments accepted by the driver, 92 dynamic (name checked), no UNKNOWN switch;
  REJECTED only in comment lines (rerun after FV3: the PPM line of `run_horeka_fv_validate.sh` is accepted) and, in
  `port_smoke.sh`, on the run that must be refused (`# port-note`). The same run asserts that every file the runners and the 87 cgols Python
  scripts name or import is on the branch, and (`--tag-dry-run _port`) that with `CGOLS_TAG_PREFIX=_port` every
  run tag, resume folder and compared tag of `run_series_local.sh` and the L3 runners carries the prefix (the
  runners run against stub python/srun/nvidia-smi on a scratch copy; their compare.py heredocs run for real).
  Negative controls: the runners of `21f131d5` fail it (161 problems), hiding the added files fails the file check.
- gpuq race: `port/g2/test_gpuq_race.sh` (fake nvidia-smi and python): 25 checks pass on the new gpuq.sh, 15 fail
  on the old one (it ran the job on a card taken during the holder start).

## Class (b) files that read a format the port changes

Only checkpoints changed format; frames, the diag log line and the console lines the tools parse
(`time_integration wall time`, `Total size`, `Time elapsed`, `Rendering in`, `Radiative cooling ON`,
`Model-C clusters`, `Restarting from`) are unchanged (checked on a port run). Class (b) files that read
checkpoints: `chemistry_analysis/chem_wind.py` (tensorstore `primitive_state`: unaffected). None else; the
checkpoint readers are all class (a) and checked above.

## Chemistry (task G1b)

The 23 chemistry files, left out by G2, are on the branch since task G1b (copies from main `16ee5301` in a commit of
their own, then the port), with these exceptions:

- the six `pytests/chemistry/test_*.py` came with task M3 as pytest files (port's version at the merge);
- `.gitmodules` and `external/carbox` are not added to the port branch. They exist only on main's side (fork-added
  after the merge base), so the merge into main keeps them unchanged; adding them here would only create a second
  copy to keep in step. Until the merge the carbox examples need `--network` and carbox on `PYTHONPATH`.

Solver: every chemistry run of the fork so far used the FD solver (cost records and run logs: `_chem256_v2`,
`_chem256fuv_v2`, `_chem256fuv_v3`, `_chem512`, `_chem256hyb` and the HoreKa tests), and both runners set or default
to it; the FD-only chemistry of the port (PORT_SPEC D9) touches none of them. `_chem256hyb` used the emulator/hybrid
reaction solver of the branch `chem-hybrid-emulator`, which was never on main: `CGOLS_CHEM_SOLVER=hybrid|emulator`
stops with a message, as `CGOLS_SOLVER=fv` with chemistry does.

Checks (CPU, D=32, float64, 6 Myr, 4 ghost layers, chem environment): with `CGOLS_PP_WENO=0` main and port are
bit-identical on one device (every checkpoint row and frame array, also with `CGOLS_CHEM_STEP_MYR=1`); with it on, they
are bit-identical once main's shear rule AND main's limiter are patched into the port. The shear rule alone
(`CGOLS_PP_SHEAR=own`, which keeps upstream's corrected limiter) leaves 1.5e-3 (hydro) and 3.4e-3 (species) of a
variable's largest value at D=32 (review of G1b). On 4 devices they differ by rounding that the stiff
kernel amplifies (species 3e-5, hydro 2e-8): the port builds the 1D cell centres outside the jit, main inside (4 ulp),
and the radiation field of the cells reads them; with `CGOLS_CHEM_FUV=0` one step is bit-identical there too. The
driver leaves the ghost layer of a chemistry run to `finalize_config` and prints it (run with 4 and with 12 layers).

At the merge every chemistry file main also has is an add/add conflict: the port's version (listed in PORT_SPEC 6).

README.md of main has a chemistry section that the merge brings back; to correct there: "adds the chemistry module to
the finite-volume solver" (FD only on the port), and the CO cooling table path (argument or
`ASTRONOMIX_CO_COOLING_TABLE`, no default).

The pure chemistry plots (`cgols_chemistry_assessment/emission_vs_model_b/figures/soft_xray/vs_model_b.py`) are
class (b).

## Table
| file | class | note |
|---|---|---|
| `.claude/skills/cgols-cost-record/SKILL.md` | b | data / docs / config |
| `.gitmodules` | chem | not on the port branch: main's comes with the merge |
| `CHEMISTRY_SETUP_INSTRUCTIONS.txt` | chem | section 9: what differs on the port (FD only, CO table variable) |
| `CLAUDE.md` | b | the lead updates it at the switch (port/CLAUDE_MD_CHANGES.md) |
| `docs/source/apidocs/astronomix/astronomix._fluid_equations._eigen_hydro_iso.rst` | c | API doc page of a module upstream removed |
| `docs/source/apidocs/astronomix/astronomix._fluid_equations._eigen_mhd_iso.rst` | c | API doc page of a module upstream removed |
| `docs/source/apidocs/astronomix/astronomix._geometry.boundaries_legacy.rst` | c | API doc page of a module upstream removed |
| `docs/source/apidocs/astronomix/astronomix._modules._cosmic_rays.cosmic_ray_options.rst` | c | API doc page of a module upstream removed |
| `docs/source/apidocs/astronomix/astronomix._modules._cosmic_rays.cr_fluid_equations.rst` | c | API doc page of a module upstream removed |
| `docs/source/apidocs/astronomix/astronomix._modules._cosmic_rays.cr_injection.rst` | c | API doc page of a module upstream removed |
| `docs/source/apidocs/astronomix/astronomix._modules._cosmic_rays.rst` | c | API doc page of a module upstream removed |
| `docs/source/apidocs/astronomix/astronomix._modules._iteration_level_updates.rst` | c | API doc page of a module upstream removed |
| `docs/source/apidocs/astronomix/astronomix._modules._time_integrator_sources.rst` | c | API doc page of a module upstream removed |
| `docs/source/apidocs/astronomix/astronomix.data_classes.simulation_state_struct.rst` | c | API doc page of a module upstream removed |
| `docs/source/apidocs/astronomix/astronomix.shock_finder.rst` | c | API doc page of a module upstream removed |
| `docs/source/apidocs/astronomix/astronomix.shock_finder.shock_finder.rst` | c | API doc page of a module upstream removed |
| `docs/source/source/astronomix.data_classes.simulation_state_struct.rst` | c | API doc page of a module upstream removed |
| `docs/source/source/astronomix.shock_finder.rst` | c | API doc page of a module upstream removed |
| `docs/source/source/astronomix.shock_finder.shock_finder.rst` | c | API doc page of a module upstream removed |
| `examples/chemistry_cells.py` | chem | FINITE_DIFFERENCE instead of FINITE_VOLUME (cells without hydro); numbers of the instructions reproduced |
| `examples/chemistry_krome_network.py` | chem | FINITE_DIFFERENCE instead of FINITE_VOLUME; run on the CPU |
| `external/carbox` | chem | not on the port branch: main's comes with the merge |
| `pytests/_dist_callback_probe.py` | a | unchanged: 2 CPU processes (gloo): cb_rep and todisk PASS (7 frames) |
| `pytests/_spectral_forcing_probe.py` | c | upstream removed the old forcing module (d657d37d, S9); unchanged on main |
| `pytests/chemistry/chemistry_multidevice.py` | chem | FD only (`--solver fv` refused), no numerical_precision; run on 2 and 4 CPU devices |
| `pytests/chemistry/krome_cgols_conditions.py` | chem | FINITE_DIFFERENCE instead of FINITE_VOLUME; run on the CPU |
| `pytests/chemistry/test_dust_heating.py` | chem | ported as a pytest file by task M3 (port's version at the merge) |
| `pytests/chemistry/test_fd_species_transport.py` | chem | ported as a pytest file by task M3 (port's version at the merge) |
| `pytests/chemistry/test_krome_network.py` | chem | ported as a pytest file by task M3 (port's version at the merge) |
| `pytests/chemistry/test_radiation_field.py` | chem | ported as a pytest file by task M3 (port's version at the merge) |
| `pytests/chemistry/test_unfinished_cells.py` | chem | ported as a pytest file by task M3 (port's version at the merge) |
| `pytests/chemistry/test_warp_stiff_solver.py` | chem | ported as a pytest file by task M3 (port's version at the merge) |
| `pytests/cooling/cie_cooling.py` | c | fork-added, superseded (by the port's pytests/cooling/test_cie_cooling.py, M2): must be removed with `git rm` in the merge commit (main added it, so the merge keeps it otherwise) |
| `pytests/cosmic_rays/test_cr_ad.py` | c | cosmic rays removed upstream (0527950c), not ported (PORT_SPEC 3) |
| `pytests/cosmic_rays/test_cr_sedov.py` | c | cosmic rays removed upstream (0527950c), not ported (PORT_SPEC 3) |
| `pytests/cosmic_rays/test_cr_shock_finder.py` | c | cosmic rays removed upstream (0527950c), not ported (PORT_SPEC 3) |
| `pytests/cosmic_rays/test_cr_shock_tube.py` | c | cosmic rays removed upstream (0527950c), not ported (PORT_SPEC 3) |
| `pytests/differentiability/sensitivity.py` | c | upstream turned it into its pytest suite (8b691170, S10: test_*.py); unchanged on main since 0b40b327, so the merge deletes it |
| `pytests/differentiability/test_cold_tangent.py` | c | upstream removed the Cas A machinery (7c6e1d84); unchanged on main |
| `pytests/differentiability/test_entropy_label_sanitize.py` | c | upstream removed the Cas A machinery (7c6e1d84); unchanged on main |
| `pytests/hydrodynamics/diagnostics_interval.py` | c | fork-added, superseded (by pytests/hydrodynamics/test_diagnostics_interval.py, C5): must be removed with `git rm` in the merge commit (main added it, so the merge keeps it otherwise) |
| `pytests/hydrodynamics/positivity_preserving_weno.py` | c | upstream turned it into its pytest suite (8b691170, S10: test_*.py); unchanged on main since 0b40b327, so the merge deletes it |
| `pytests/hydrodynamics/shock_tube1D.py` | c | upstream turned it into its pytest suite (8b691170, S10: test_*.py); unchanged on main since 0b40b327, so the merge deletes it |
| `pytests/hydrodynamics/sound_wave3D.py` | c | upstream turned it into its pytest suite (8b691170, S10: test_*.py); unchanged on main since 0b40b327, so the merge deletes it |
| `pytests/hydrodynamics/test_turbulent_forcing_layouts.py` | c | upstream removed the old forcing module (d657d37d, S9); unchanged on main |
| `pytests/mhd/alfven_wave3D.py` | c | upstream turned it into its pytest suite (8b691170, S10: test_*.py); unchanged on main since 0b40b327, so the merge deletes it |
| `pytests/mhd/positivity_preserving_mhd.py` | c | upstream turned it into its pytest suite (8b691170, S10: test_*.py); unchanged on main since 0b40b327, so the merge deletes it |
| `pytests/mhd/test_coldcrush_blend_mhd.py` | c | upstream removed the Cas A machinery (7c6e1d84); unchanged on main |
| `pytests/mhd/vl2_athenapk_regression.py` | c | upstream turned it into its pytest suite (8b691170, S10: test_*.py); unchanged on main since 0b40b327, so the merge deletes it |
| `pytests/self_gravity/cgols/HANDOVER_2048.md` | b | data / docs / config |
| `pytests/self_gravity/cgols/_site_env.sh` | a | unchanged: env per site; horeka2/horeka2arm envs = jax 0.10.1 + orbax 0.12.1, inside the port's pins |
| `pytests/self_gravity/cgols/cgols_analyse.py` | a | unchanged: run on port final state + frames (D=32) OK |
| `pytests/self_gravity/cgols/cgols_archive_cleanup_plan.py` | a | unchanged: tensorstore `primitive_state`; comparator OK on port-written and converted checkpoints |
| `pytests/self_gravity/cgols/cgols_b_wind.py` | a | unchanged: run on port model-B checkpoints OK |
| `pytests/self_gravity/cgols/cgols_b_wind_ladder.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_chemistry.py` | chem | unchanged: runs on the port's library as it is |
| `pytests/self_gravity/cgols/cgols_chemistry_assessment.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_chemistry_cooling_vs_model_b.py` | chem | FINITE_DIFFERENCE instead of FINITE_VOLUME; run on the CPU |
| `pytests/self_gravity/cgols/cgols_chemistry_emission_vs_model_b.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_chemistry_figures.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_chemistry_soft_xray.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_chemistry_steps.py` | chem | unchanged: run on a port checkpoint with the field of the run |
| `pytests/self_gravity/cgols/cgols_chemistry_vs_model_b.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_cholla_compare.py` | a | adapted: as convergence_3d (`ce.FDSolverConfig`); measure on a port checkpoint OK |
| `pytests/self_gravity/cgols/cgols_ckpt_io_bench.py` | a | adapted: `save_loop_checkpoint(..., driving_state=None)`, no PRNG key leaf; 4 CPU devices OK |
| `pytests/self_gravity/cgols/cgols_cluster_n1000_compare.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_cluster_number_scaling.py` | a | unchanged, needed by an (a) file: named by paper1_numbers; argv-driven (no --help), frames only |
| `pytests/self_gravity/cgols/cgols_column_study.py` | a | unchanged: run OK |
| `pytests/self_gravity/cgols/cgols_convergence_3d.py` | a | adapted: registry config `solver_config=FDSolverConfig(dual_energy=...)`; run on port checkpoints OK |
| `pytests/self_gravity/cgols/cgols_cooling_length.py` | a | adapted: as convergence_3d; run OK |
| `pytests/self_gravity/cgols/cgols_cooling_length_plots.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_cooling_operator_check.py` | a | unchanged: synthetic + port B checkpoint OK (8x8x16 synthetic: NaN gradient, same on main) |
| `pytests/self_gravity/cgols/cgols_cost_accuracy.py` | a | unchanged, needed by an (a) file: imported by paper_exports/paper1_numbers.py; --help OK on a branch-only copy |
| `pytests/self_gravity/cgols/cgols_cost_accuracy_extra.py` | a | unchanged, needed by an (a) file: imported by cgols_cost_accuracy; import OK |
| `pytests/self_gravity/cgols/cgols_density_floor.py` | a | unchanged: --help; needs the production A-series data |
| `pytests/self_gravity/cgols/cgols_diag_analyse.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_emission.py` | a | adapted: as convergence_3d; run OK (maps, L_X) |
| `pytests/self_gravity/cgols/cgols_fig12_recreation.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_final_to_checkpoint.py` | a | adapted: docstring + note text: writes the port's checkpoint tree; round trip bit for bit (fp32, fp64) + driver resume equal |
| `pytests/self_gravity/cgols/cgols_fv_fofc_census.py` | a | adapted: counter wraps `_finite_volume._stage._first_order_flux_correction` (new signature, `_flux_correction` helpers); finalize through `cgols.finalize_cgols_config`; run on port FV checkpoints OK |
| `pytests/self_gravity/cgols/cgols_fv_precision.py` | a | unchanged, needed by an (a) file: named by paper1_numbers; --help OK |
| `pytests/self_gravity/cgols/cgols_fv_riemann.py` | a | unchanged, needed by an (a) file: imported by cgols_fvfd_synthesis; import OK |
| `pytests/self_gravity/cgols/cgols_fv_validate_compare.py` | a | unchanged, needed by an (a) file: named by run_horeka_fv_validate / fv_multinode_smoke / c2048_pretest / cluster_kernel_smoke (review M1); --pair on the G1 FV smoke frames (1 vs 4 devices, restart) OK |
| `pytests/self_gravity/cgols/cgols_fv_vs_fd.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_fvfd_statistics.py` | a | unchanged, needed by an (a) file: imported by paper1_numbers; --help OK |
| `pytests/self_gravity/cgols/cgols_fvfd_synthesis.py` | a | unchanged, needed by an (a) file: imported by paper1_numbers / cgols_cost_accuracy; --help OK |
| `pytests/self_gravity/cgols/cgols_mhd_compare.py` | a | unchanged: import OK (frames only) |
| `pytests/self_gravity/cgols/cgols_mhd_field_evolution.py` | a | unchanged: --help OK; needs MHD frames |
| `pytests/self_gravity/cgols/cgols_mhd_initial_field.py` | a | unchanged: CGOLS_MHD=1 D=32 IC + figure OK |
| `pytests/self_gravity/cgols/cgols_mhd_static.py` | a | unchanged: import OK |
| `pytests/self_gravity/cgols/cgols_model_c_compare.py` | a | unchanged, needed by an (a) file: named by paper1_numbers; runs up to 'no frames' without production frames, as on main |
| `pytests/self_gravity/cgols/cgols_outflow_per_radius.py` | a | unchanged, needed by an (a) file: named by paper1_numbers; --help OK |
| `pytests/self_gravity/cgols/cgols_outflow_rates.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_paper_slices.py` | a | unchanged: run on port frames OK |
| `pytests/self_gravity/cgols/cgols_render.py` | a | unchanged: render of a port render_extract volume OK |
| `pytests/self_gravity/cgols/cgols_render_extract.py` | a | adapted: as convergence_3d; run OK |
| `pytests/self_gravity/cgols/cgols_render_timeorbit.py` | b | imports cgols_render; import OK |
| `pytests/self_gravity/cgols/cgols_scaling/cgols_scaling.py` | a | unchanged: --help; parses `Time elapsed` / `Total size`, both printed by the port (2-step bench) |
| `pytests/self_gravity/cgols/cgols_scaling/cgols_scaling_estimates.csv` | a | unchanged, needed by an (a) file: written by cgols_scaling.py plot (shipped on main) |
| `pytests/self_gravity/cgols/cgols_scaling/cgols_scaling_results.json` | a | unchanged, needed by an (a) file: read by cgols_scaling.py plot; `plot` OK on a branch-only copy |
| `pytests/self_gravity/cgols/cgols_scheme_convergence.py` | a | unchanged, needed by an (a) file: imported by paper1_numbers; --help OK |
| `pytests/self_gravity/cgols/cgols_seed_scatter.py` | b | no library / cgols import (frames, diag logs, caches, npz, plotting) |
| `pytests/self_gravity/cgols/cgols_sensitivity.py` | a | adapted: WENO-Z switch via `config.solver_config` (FDSolverConfig); jvp run D=32 to 6 Myr on CPU OK |
| `pytests/self_gravity/cgols/cgols_sensitivity_avg.py` | a | adapted: weno_z / weno_ad_frozen_weights via `solver_config`, FD only (FVSolverConfig has none); jvp run D=32 (frozen) OK |
| `pytests/self_gravity/cgols/cgols_sensitivity_rings.py` | a | unchanged, needed by an (a) file: named by paper1_numbers (provenance + hint); runs up to its input (data/studies sensitivity npz), as on main |
| `pytests/self_gravity/cgols/cgols_shell_fluxes.py` | a | adapted: as convergence_3d; run OK |
| `pytests/self_gravity/cgols/cgols_structure_3d.py` | a | adapted: as convergence_3d; run OK |
| `pytests/self_gravity/cgols/cgols_structure_3d_plots.py` | a | unchanged, needed by an (a) file: imported by cgols_cost_accuracy; import OK |
| `pytests/self_gravity/cgols/cgols_subgrid_ranges.py` | a | adapted: as convergence_3d; run OK |
| `pytests/self_gravity/cgols/cgols_vl2_probe.py` | a | adapted: probes `_finite_volume._integrators._fv_stage_pallas` / `_stage_pallas._fv_stage_pallas_local`; 4 CPU devices FV (1,2,2,1): 4 on-shard builds |
| `pytests/self_gravity/cgols/cgols_xray_recipe_variants.py` | a | adapted: as convergence_3d; run OK |
| `pytests/self_gravity/cgols/chemistry_analysis/assessment_jarvis.json` | chem | unchanged (JARVIS paths) |
| `pytests/self_gravity/cgols/chemistry_analysis/chem_wind.py` | chem | unchanged: run on port checkpoints (same state layout) |
| `pytests/self_gravity/cgols/chemistry_analysis/run_wind.sh` | chem | unchanged (JARVIS job) |
| `pytests/self_gravity/cgols/chemistry_analysis/to_jarvis.sh` | chem | unchanged (copy job) |
| `pytests/self_gravity/cgols/ckpt1024_test.sh` | a | adapted: PYTHONPATH=repo |
| `pytests/self_gravity/cgols/cost/COST_TABLE.md` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/cgols_cost_artifact.html` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/cgols_cost_calc.py` | b | stores env strings, no enum integers; parses console lines the port still prints |
| `pytests/self_gravity/cgols/cost/cgols_cost_calculator.html` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/cgols_cost_table.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/2026-12-06_C512n128cool_CIE.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/2026-12-07_B2048e_job146546.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/2026-12-10_chem256b200x4t2_job144016.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/2026-12-10_chem512b200x4t1_job144019.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/2026-12-10_chem512b200x4t3_job144040.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/2026-12-14_C1024n1000cool_job159985.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/2026-12-14_hyb_E56_job164490.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/2026-12-14_hyb_H56_job164490.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/2026-12-14_hyb_K56_job164490.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/README.md` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-05_B256b200t1_job143854.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-05_chem256fuv_v3.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-06_C512n128cool.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-09_B2048_job144754.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-10_chem512_job144775.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-11_C256cool_job157864.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-11_C512cool_job157865.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-11_C512n128cool_ks10_job157866.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-11_nbench_n1000a_job154662.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-11_nbench_n1000b_job154662.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-11_nbench_n8000a_job154662.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-11_nbench_n8000b_job154662.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-12_C2048_job134238.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-14_C2048n1000_job148225.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/cost/incoming/ingested/2026-12-15_chem256hyb_job164491.json` | b | data / docs / config |
| `pytests/self_gravity/cgols/hlo_collectives.py` | b | HLO text only |
| `pytests/self_gravity/cgols/horeka2_setup.sh` | a | adapted: comment on the pyproject pins updated |
| `pytests/self_gravity/cgols/merge_b_analysis.py` | a | unchanged, needed by an (a) file: named by run_horeka_b_analysis.sh (review M1); emission + coollen merge of 2 parts made by cgols_emission / cgols_cooling_length on the port's model-B checkpoints OK |
| `pytests/self_gravity/cgols/paper_exports/.gitignore` | a | unchanged, needed by an (a) file: keeps the export lock files out of git (with export.py) |
| `pytests/self_gravity/cgols/paper_exports/export.py` | a | unchanged, needed by an (a) file: imported by paper1_numbers; paper1_numbers --help OK on a branch-only copy |
| `pytests/self_gravity/cgols/paper_exports/paper1/manifest.yaml` | a | unchanged, needed by an (a) file: the export paper1_numbers reads and rewrites |
| `pytests/self_gravity/cgols/paper_exports/paper1_numbers.py` | a | unchanged: --help OK (ASGARD export; lazy emission import, D11 unchanged) |
| `pytests/self_gravity/cgols/paper_exports/paper1_software.yaml` | a | unchanged, needed by an (a) file: read by paper1_numbers (software_versions block) |
| `pytests/self_gravity/cgols/run_aseries_timing.sh` | a | unchanged: legacy local timing runner; switches OK, not adapted |
| `pytests/self_gravity/cgols/run_bseries_local.sh` | a | unchanged: legacy local B runner; switches OK, not adapted |
| `pytests/self_gravity/cgols/run_cgols_bench.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_cgols_multinode.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_chemistry_local.sh` | chem | CGOLS_TAG_PREFIX |
| `pytests/self_gravity/cgols/run_ckpt_archiver.sh` | a | unchanged: hardlinks numeric step dirs; checkpoint-format agnostic (5 min poll of Slurm jobs, not a GPU waiter) |
| `pytests/self_gravity/cgols/run_dev.sh` | a | adapted: HoreKa 2: `_site_env.sh`, dev-gpu-h100, PYTHONPATH=$REPO, workspace check (legacy queue/module gone) |
| `pytests/self_gravity/cgols/run_dist_probe.sh` | a | adapted: PYTHONPATH=$REPO (imports astronomix); probe itself unchanged, 2 CPU processes PASS |
| `pytests/self_gravity/cgols/run_dist_sanity.sh` | a | adapted: PYTHONPATH=$REPO (consistency) |
| `pytests/self_gravity/cgols/run_fv1024_local.sh` | a | adapted: repo added to PYTHONPATH |
| `pytests/self_gravity/cgols/run_horeka_1024.sh` | a | unchanged: legacy HoreKa (retired 12/2026, 'do not modify'); switches OK, no PYTHONPATH |
| `pytests/self_gravity/cgols/run_horeka_2048.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_b200_2048.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_b512_smoke.sh` | a | adapted: SOURCE_CKPT/STEP required: the old B512 checkpoint is refused by the port driver |
| `pytests/self_gravity/cgols/run_horeka_b_analysis.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_c2048_pretest.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_ccool.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_ccool1024.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_chemistry.sh` | chem | CGOLS_TAG_PREFIX |
| `pytests/self_gravity/cgols/run_horeka_cluster_kernel_smoke.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_convergence3d.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_fv2048.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_fv_ablation.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_fv_multinode_smoke.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_fv_validate.sh` | a | adapted: `FVVAL_RECONS` selects the reconstructions (default "plm ppm", as on main), compare mode follows |
| `pytests/self_gravity/cgols/run_horeka_launch_determinism.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_render_extract.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_horeka_restart_determinism.sh` | a | unchanged: bash -n + switch check OK |
| `pytests/self_gravity/cgols/run_ic_horeka.sh` | a | unchanged: legacy HoreKa (retired), not adapted |
| `pytests/self_gravity/cgols/run_series_local.sh` | a | adapted: Ccool: + `CGOLS_FUV_CLUSTERS=central` (refused on main too since 11-07); PYTHONPATH=repo |
| `pytests/self_gravity/cgols/run_with_watchdog.sh` | a | unchanged: stall watchdog (log mtime, 60 s), not a GPU waiter |
| `pytests/self_gravity/jeans_waves.py` | c | upstream turned it into its pytest suite (8b691170, S10: test_*.py); unchanged on main since 0b40b327, so the merge deletes it |
| `pytests/self_gravity/slab_advection.py` | c | upstream turned it into its pytest suite (8b691170, S10: test_*.py); unchanged on main since 0b40b327, so the merge deletes it |
| `pytests/self_gravity/vl2_athenapp_regression.py` | c | upstream turned it into its pytest suite (8b691170, S10: test_*.py); unchanged on main since 0b40b327, so the merge deletes it |
| `requirements-chemistry.txt` | chem | pins fit the port; note on jax / orbax |

| folder (figures, frames, npz) | files | class |
|---|---|---|
| `examples/gallery/mixing_layers/figures/` | 1 | b |
| `examples/gallery/stellar_wind/figures/` | 205 | b |
| `examples/scripts/differentiability/data/` | 1 | b |
| `examples/scripts/differentiability/figures/` | 11 | b |
| `examples/scripts/forward/hydro/figures/` | 11 | b |
| `examples/scripts/forward/hydro/turbulence/figures/` | 3 | b |
| `examples/scripts/forward/mhd/data/` | 2 | b |
| `examples/scripts/forward/mhd/figures/` | 28 | b |
| `examples/scripts/forward/mhd/turbulence/figures/` | 54 | b |
| `examples/scripts/forward/self_gravity/figures/` | 14 | b |
| `examples/scripts/output_options/figures/` | 3 | b |
| `examples/scripts/scaling/figures/` | 19 | b |
| `examples/scripts/validation/athenapk_vl2/figures/` | 1 | b |
| `examples/scripts/validation/force_free_layer/figures/` | 2 | b |
| `pytests/cooling/figures/` | 1 | b |
| `pytests/cosmic_rays/figures/` | 2 | b |
| `pytests/differentiability/figures/` | 2 | b |
| `pytests/hydrodynamics/figures/` | 5 | b |
| `pytests/mhd/figures/` | 27 | b |
| `pytests/self_gravity/cgols/cgols_scaling/` | 1 | b |
| `pytests/self_gravity/cgols/figures/` | 924 | b |
| `pytests/self_gravity/figures/` | 5 | b |
| `pytests/viscosity/figures/` | 2 | b |
