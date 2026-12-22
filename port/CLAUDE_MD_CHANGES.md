# CLAUDE.md after the switch: statements that become wrong (task G2)

For the lead, who edits `CLAUDE.md` at the switch (PORT_SPEC 6). Base: `CLAUDE.md` of main `16ee5301`; the facts are
from the port branch (`port-upstream` `68b778bb` + G2). Each item: the statement on main, why it is wrong on the
port, and the text to put in. Sections not listed (Overview, JARVIS, the backend/pallasify rule, the conventions on
traceability, typed containers, test setups, the docs site) stay valid.

## Commands

1. "Tests are standalone scripts, **not** a `pytest` suite despite the directory name — most do GPU selection at
   import time and write figures/data as a side effect. Run an individual test directly:" with the examples
   `python pytests/hydrodynamics/shock_tube1D.py` and `python pytests/mhd/alfven_wave3D.py --convergence --scaling`.
   Wrong: upstream's tests are a pytest suite (`[tool.pytest.ini_options]` in `pyproject.toml`, `testpaths =
   ["pytests"]`, markers in `pytests/conftest.py`); both example scripts are gone (now
   `test_shock_tube_1d.py`, `test_alfven_wave_3d.py`). New text:

   > `pytest` from the repository root runs the test suite (`pytests/`) in one process; the default deselects the
   > tests marked `slow` (`pytest -m ""` runs everything). Markers: `slow`, `gpu` (compiled Pallas kernels; skipped
   > without a GPU), `devices(n)` (skipped with fewer devices), `x64` (module runs with 64-bit floats); see
   > `pytests/conftest.py`, which also picks one free GPU through `autocvd` when one is visible. Run on the CPU
   > with `JAX_PLATFORMS=cpu python -m pytest -p no:cacheprovider -q` (or one file / `-k` expression). A few
   > scripts are still standalone (no `test_` prefix: `pytests/_dist_sanity.py`, `pytests/_dist_callback_probe.py`,
   > `pytests/parallel/_*.py` helpers driven by their `run_*.sh`, and everything in `pytests/self_gravity/cgols/`).
   >
   > The chemistry tests need diffrax, gradsolve and warp-lang, which the default environment does not have: there most
   > of them skip, and a green suite does not cover the reactions. After a change to `_modules/_chemistry/`, the
   > species transport or the per-step updates, run them with the chemistry environment:
   >
   > ```bash
   > JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= WARP_CACHE_PATH=<scratch>/warp_cache \
   >     PYTHONPATH=$PWD:/export/scratch/bschuber/port_tools/pytest_site \
   >     /export/scratch/bschuber/envs/chemenv/bin/python -m pytest -p no:cacheprovider -q -m "" \
   >     pytests/chemistry pytests/port/test_chemistry_port.py pytests/port/test_chemistry_ghost_cells.py
   > ```

2. "Everything test-related lives under `pytests/`, organized by physics (`hydrodynamics/`, `mhd/`, `self_gravity/`,
   `viscosity/`, `differentiability/`)". Incomplete: the port adds `cooling/`, `emission/`, `parallel/`,
   `modules/`, `turbulence_driving/`, `runners/` and the port's own acceptance tests in `port/` (golden data in
   `pytests/port/golden/`). New text: "... organized by physics (`hydrodynamics/`, `mhd/`, `self_gravity/`,
   `viscosity/`, `differentiability/`, `cooling/`, `emission/`, `turbulence_driving/`, `modules/`), multi-device
   and multi-process tests in `parallel/`, batch and probe scripts for the GPU and cluster runs in `runners/`, the
   port's acceptance tests in `port/`".

3. "with committed reference data under `pytests/*/data/` and figures under `pytests/*/figures/`". Figures: the
   port's `.gitignore` ignores `pytests/**/figures/*` (upstream: test figures are outputs, not tracked); only
   `pytests/self_gravity/cgols/figures/` is re-included by the fork's block (G2). New text: "reference data under
   `pytests/*/data/`; test figures are outputs and not tracked, except the CGOLS figures under
   `pytests/self_gravity/cgols/figures/`".

4. "Performance probe: `python _bench_perf.py <config_name> <out_json>`". `_bench_perf.py` is on neither main
   (16ee5301) nor the port. Drop the line (CGOLS benchmarks: `CGOLS_BENCH_STEPS` of cgols.py, `run_cgols_bench.sh`,
   `cgols_scaling/cgols_scaling.py`).

5. "Lint: `ruff check` ... ignores E402 because GPU selection via `autocvd` must run before imports." Still true
   (`[tool.ruff]` in `pyproject.toml`, `.ruff.toml`). Add: upstream's house style is in `agent_guides/STYLE_GUIDE.md`
   and `agent_guides/CLAUDE.md` (module docstrings, labelled import groups, `Args:`/`Returns:`, spelled-out names);
   new library code follows it.

6. "`pallas_backend_implementation_guide.md`" (twice, in "Two compute backends"): the file moved to
   `agent_guides/pallas_backend_implementation_guide.md`.

## Core architecture

7. "`SimulationConfig` ... the central control surface: backend, solver mode, geometry, dimensionality, boundaries,
   which physics modules and snapshot outputs are active." Missing the new layout: the scheme settings are no longer
   top-level fields. New text, after the sentence:

   > The scheme lives in `config.solver_config`: an `FDSolverConfig` (time integrator `SSPRK54` default / `SSPRK33`
   > / `LSRK4`, `weno_z`, `weno_positivity_preserving`, `weno_admissible_face_state`, `weno_ad_frozen_weights`,
   > `dual_energy`, `riemann_solver`, `ct_upwind_dissipation`, ...) or an `FVSolverConfig` (`time_integrator`
   > `RK2_SSP` / `MUSCL_HANCOCK` / `VL2`, `reconstruction`, `limiter`, `riemann_solver`,
   > `first_order_flux_correction`, ...). Change one with `config._replace(solver_config=
   > config.solver_config._replace(...))`. Other sub-structs: `BackendConfig`, `PositivityConfig`, `GravityConfig`,
   > `PassiveScalarConfig`, `DiffusionConfig`, the turbulence-driving config, and the fork's `cooling_config`,
   > `cgols_wind_config`, `chemistry_config`. `tools/migrate_config.py` maps an old flat config to the new layout.

   Also: the integer values of several constants changed (e.g. the time integrators are `RK2_SSP = 0`,
   `MUSCL_HANCOCK = 1`, `VL2 = 2`, `SSPRK54 = 10`, `SSPRK33 = 11`, `LSRK4 = 12`; the fork's `RK4_LSRK` is
   `LSRK4`): never store or compare raw integers, use the names.

8. "The set of variables depends on config (MHD adds B-fields, cosmic rays add a component, ...)". Cosmic rays are
   removed upstream (not ported). New text: "(MHD adds B-fields, the FD dual energy adds the internal energy,
   passive scalars and the chemistry species are appended, ...)".

9. "`time_integration` ... calls the jitted `_time_integration`." Still true for the in-memory path
   (`time_integration.py`, the `jax.jit(_time_integration, ...)` near line 421-432); new: `_time_integration` runs
   the loop through the shared `_integrate_core`, and the TO_DISK (checkpointing) path instead jits `_run_segment`
   once per segment (`_time_integration_to_disk`), which calls the same `_integrate_core`. Before the loop
   `prepare_step_params` (`time_stepping/_step_params.py`) pads the external potential and fills the FUV
   line-of-sight cache. New text: "... calls the jitted `_time_integration` (the TO_DISK checkpoint mode jits
   `_run_segment` per segment instead); both drive the loop through `_integrate_core`." Add: "Restart: `restart_from_latest_checkpoint(directory,
   params, sharding=...)` returns `(state, params, LoopState)` to pass as `restart_state=`; the checkpoint holds
   `time`, `primitive_state`, `num_iterations` (+ `turbulence_driving`), no PRNG key. The fork's old checkpoints
   (`key_data` leaf) are readable by `load_loop_checkpoint` and tensorstore, but cgols.py does not resume from them."

## Two solver schemes

10. "`FINITE_VOLUME` (`_finite_volume/`) — Riemann-solver based (LF, HLL, HLLC, HLLC-LM, hybrid/AM-HLLC). Entry point
    `_evolve_state_fv`." Wrong list: upstream replaced the old FV solver. New text:

    > **`FINITE_VOLUME`** (`_finite_volume/`) — integrators `RK2_SSP`, `MUSCL_HANCOCK` and the AthenaPK-equivalent
    > `VL2` (`_integrators.py`, stage `_stage.py` with the fused Pallas stage `_stage_pallas.py`), reconstruction
    > `DONOR_CELL` / `PIECEWISE_LINEAR` (limiters `MINMOD`, `VAN_LEER`, `SUPERBEE`, `DOUBLE_MINMOD`) /
    > `PIECEWISE_PARABOLIC` (AthenaPK's PPM, `VL2` corrector only, `_reconstruction_ppm.py`), Riemann solvers
    > in `_riemann/` (`HLL`, `HLLC`, `LAX_FRIEDRICHS`, `HLLD`, `HLL5R`, `HLLEM_T`, `HLLD_BOUNDED`, `HLLC_EINFELDT`),
    > first-order flux correction (`_flux_correction.py`), GLM divergence cleaning or CT (`_divergence/`). Entry point
    > `_evolve_state_fv` (`_evolve_state.py`).

11. "`FINITE_DIFFERENCE` (`_finite_difference/`) — 5th-order WENO with constrained transport for MHD (HOW-MHD). Entry
    point `_evolve_state_fd`." Still true; the entry is in `_finite_difference/_evolve_state.py`, time integrators in
    `_finite_difference/_time_integrators/`.

12. "Each scheme directory mirrors the same substructure: `_state_evolution`, `_timestep_estimation`,
    `_magnetic_update`, and (FD) `_interface_fluxes` / (FV) `_riemann_solver`." Wrong on the port. New text: "FD:
    `_evolve_state.py`, `_timestep.py`, `_interface_fluxes/`, `_magnetic_update/`, `_time_integrators/`; FV:
    `_evolve_state.py`, `_timestep.py`, `_integrators.py`, `_stage*.py`, `_reconstruction.py`, `_riemann/`,
    `_divergence/`, `_flux_correction.py`, `_gravity_coupling.py`."

## Physics modules

13. "`_gravity` ..., `_stellar_wind`, `_cooling`, `_cosmic_rays`, `_turbulent_forcing`, `_viscosity`, plus neural
    correctors (`_cnn_mhd_corrector`, `_neural_net_force`). `_time_integrator_sources.py` and
    `_iteration_level_updates.py` wire these into the step." Wrong: cosmic rays, the old forcing and the neural
    correctors are removed upstream; the wiring files are new. New text:

    > Optional subsystems gated by config: `_gravity` (self-gravity / external potential; the "conservative" scheme),
    > `_stellar_wind`, `_cooling`, `_turbulence_driving` (TurbGen), `_viscosity`, `_conduction`, `_resistivity`, and
    > the fork's `_cgols_wind` (CGOLS wind and clusters) and `_chemistry`. The step wiring: `_explicit_sources.py`
    > (sources inside the stages), `_per_step_updates.py`, and the fork's hooks `_source_time_step_limits.py`
    > (wind and cooling time-step limits) and `_post_step_updates.py` (operator-split cooling + dual-energy resync);
    > in-stage sources read the step's start time from `params.step_start_time`. Each module carries its own
    > `*_options.py` sub-struct.

## Snapshotting

14. "Two mechanisms ...: on-device snapshots ..., or a user `snapshot_callable` that offloads to host via
    `jax.debug.callback`." Add the third: "`snapshot_storage_mode=TO_DISK` (Orbax checkpoints in
    `snapshot_storage_path`, one per segment, the callable after each save; the CGOLS driver's mode)". And the
    fork's diagnostics monitor: `monitor_diagnostics(_interval)`, env `ASTRONOMIX_DIAG_LOG`
    (`time_stepping/_diagnostics_monitor.py`).

## Conventions (fork)

15. Add: "Running a worktree or code copy: an editable install of astronomix points at the main checkout; put the
    checkout first on `PYTHONPATH` (the cgols runners do: `export PYTHONPATH=$REPO`)."

16. Add: "Changes to upstream files are small and marked with a `# fork:` comment at each insertion point (port
    principle 1), so the next move to Leonard's main stays small."

17. Add (CGOLS checkpoints): "cgols.py writes `<checkpoint directory>.numerics.json` beside
    `data/cgols_checkpoints<TAG>/`: the numerics and physics switches of every leg and the commit of its code (another commit
    at a restart is a NOTE in the log). A restart with other switches stops
    and lists them; `CGOLS_RESTART_CHANGE_NUMERICS=1` / `CGOLS_RESTART_CHANGE_PHYSICS=1` continue on purpose (a run
    that branches from another run's checkpoint). The file belongs to the checkpoints: whoever copies, moves or archives
    a checkpoint directory (HoreKa workspace, compgpu12, JARVIS) takes it along, under the directory's new name;
    without it a restart only warns. A new `CGOLS_*` switch goes into one of the three tables at `_NUMERICS_SWITCHES`."
