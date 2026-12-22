"""End-to-end wiring test of the port (PORT_SPEC section 5, L1, task E1): one short run of the CGOLS driver.

Runs ``pytests/self_gravity/cgols/cgols.py`` of one side (our fork's main, or the port) in a fresh process, in its own
scratch run directory (a symlink to the driver, so every output of the driver lands there), for a fixed number of
steps, and dumps per step the clock, the step taken, the number of evolve attempts (step retries) and the cells the
per-step hard floor raised, and the full interior state after the requested steps. Run the same command with
``--side main`` and ``--side port`` and compare the two directories with ``compare.py``.

    python port/e2e/run_short.py --side port --repo PORT_SOURCE --model A --dim 32 --mode adaptive --steps 50 \
        --out $E1_ROOT/runs/A32_adaptive_cold/port

PORT_SOURCE is the worktree or archive under test, main's source a ``git archive`` of our main. Both must be named
(``--repo``, or ``E1_PORT_SRC`` / ``E1_MAIN_SRC``); the commit of the source is printed, and stored in ``meta.json``.

The driver runs unmodified, with its own switches (env vars; ``--env KEY=VALUE`` adds more). The harness hooks in
at two places only, in this process and never in the library or the driver files:

1. ``astronomix.time_integration`` (the name ``cgols.py`` imports) is wrapped. The wrapper
   - saves the state the driver built (its cold-start IC, to check that both sides start equal),
   - with ``--start FILE.npz`` replaces it by that state (variables matched by registry name, cast to the run's
     dtype) and sets ``params.t_start`` to the file's time (the same input array on both sides; the checkpoint
     formats of main and the port differ, so the driver's restart switch cannot be used across the two), or to
     ``--start-time`` (e.g. the driver's own IC, ``driver_ic.npz``, started just before the wind onset),
   - switches the frame callable and the TO_DISK segments off, the [diag] monitor on (the driver's diag log),
   - fixed mode (the driver's bench switch CGOLS_BENCH_STEPS: fixed_timestep, no step retry): sets
     ``num_timesteps = M`` and ``params.t_end = M * dt`` so that the library's fixed step ``t_end / num_timesteps``
     is ``--dt`` on both sides and the end-time clamp never acts.
2. ``integrate`` in the library's ``time_stepping.time_integration`` module (the generic loop) is wrapped: it runs
   exactly ``--steps`` steps (``FIXED_STEP`` fori loop) whatever the backend; the step closure of the library is
   unchanged, so an adaptive run still estimates every dt (CFL, wind onset limit, cooling limit, step retry). The
   wrapper counts the steps, reports ``(t, dt)`` and dumps the state at the requested steps through
   ``jax.debug.callback``. ``_evolve_state_fd`` / ``_evolve_state_fv`` and ``_apply_density_floor`` of the same
   module get a counting callback (step retries; cells under the floor before the per-step hard floor), and the CFL
   estimators and the wind's onset limit report their values (``cfl_dt``, ``wind_dt`` of the step record, so that a
   run shows at which steps the onset limit binds).

``--mode prep`` runs the driver as it is (adaptive, to its ``t_end``) and saves the final state as a start file.
Neither hook 2 nor the switching-off of frames, TO_DISK and checkpoints applies there: this mode runs the driver's own
loop (``matrix.py loop`` uses it with frames and checkpoints on).
``--mode limits`` takes no step: it evaluates the CFL estimate and the onset limit on the start state at the times
``--times-myr`` and writes ``limits.json`` (which configurations can make the onset limit bind).

Output directory (must not exist): ``run/`` (the driver's directory: cgols.py symlink, cgols_logs/, figures/),
``meta.json``, ``steps.json`` (per step: t, dt, attempts, floor cells, cfl_dt, wind_dt), ``state_0000.npz`` (start
state of the loop), ``state_<k>.npz`` (after step k), ``driver_ic.npz`` (the driver's own IC), ``run.log``.
"""

import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.abspath(os.path.join(HERE, "..", ".."))
#: Every run writes below this directory (output safety, task brief).
SAFE_ROOT = os.environ.get("E1_ROOT", "/export/scratch/bschuber/port_tools/e1")
#: The two sides: the root that holds the astronomix package and the driver. main_src is a `git archive` of our
#: fork's main (commit in main_src/MAIN_COMMIT), so the runs never touch the main checkout.
#: The port has no default: a harness that silently ran its own worktree tested an old commit once.
SIDES = {
    "main": os.environ.get("E1_MAIN_SRC", "/export/scratch/bschuber/port_tools/e1/main_src"),
    "port": os.environ.get("E1_PORT_SRC"),
}
DRIVER = os.path.join("pytests", "self_gravity", "cgols", "cgols.py")
SHIM = os.path.join(WORKTREE, "pytests", "self_gravity", "cgols", "gpuq", "autocvd_shim")

#: Driver switches of each model (production: run_series_local.sh, run_fv1024_local.sh, run_horeka_ccool.sh).
MODELS = {
    "A": {},
    "B": {"CGOLS_COOLING": "1", "CGOLS_COOLING_DT_LIMIT": "0", "CGOLS_COOLING_SUBCYCLES": "32"},
    "C": {"CGOLS_FEEDBACK": "clusters"},
    "Clocal": {"CGOLS_FEEDBACK": "clusters", "CGOLS_CLUSTER_KERNEL": "local", "CGOLS_CLUSTER_OVERLAP": "sum"},
    # model C with cooling as in production (run_horeka_ccool.sh): local box, central FUV source, Pallas cooling
    "Ccool": {"CGOLS_FEEDBACK": "clusters", "CGOLS_CLUSTER_KERNEL": "local", "CGOLS_CLUSTER_OVERLAP": "sum",
              "CGOLS_COOLING": "1", "CGOLS_COOLING_DT_LIMIT": "0", "CGOLS_COOLING_SUBCYCLES": "32",
              "CGOLS_COOLING_PALLAS": "1", "CGOLS_FUV_CLUSTERS": "central", "CGOLS_FUV_KS_A": "2.5e-4"},
    "FV": {"CGOLS_SOLVER": "fv"},
}

VARIABLE_FIELDS = ("density_index", "pressure_index", "internal_energy_index")


# ----------------------------------------------------------------------------------------------------------------
# launcher
# ----------------------------------------------------------------------------------------------------------------


def source_commit(repo):
    """The commit of a source tree: its COMMIT / MAIN_COMMIT file (an archive), else its git HEAD, "+changes" if the
    library or the driver has uncommitted changes."""
    for name in ("COMMIT", "MAIN_COMMIT"):
        path = os.path.join(repo, name)
        if os.path.isfile(path):
            return open(path).read().strip()
    if not os.path.exists(os.path.join(repo, ".git")):
        return "unknown (no COMMIT file, not a git worktree)"
    git = ["git", "--no-optional-locks", "-C", repo]
    head = subprocess.run([*git, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    changed = subprocess.run([*git, "status", "--porcelain", "--", "astronomix", DRIVER],
                             capture_output=True, text=True).stdout.strip()
    return (head or "unknown (git failed)") + ("+changes" if changed else "")


def _launch(args):
    out = os.path.abspath(args.out)
    if not out.startswith(SAFE_ROOT + os.sep):
        raise SystemExit(f"--out {out} is not below {SAFE_ROOT}")
    if os.path.exists(out):
        raise SystemExit(f"--out {out} exists (this harness never overwrites or deletes)")
    tag = args.tag or f"_porte1_{args.side}"
    if not tag.startswith("_port"):
        raise SystemExit(f"run tag {tag!r} must start with _port")
    if not (args.repo or SIDES[args.side]):
        raise SystemExit(f"--side {args.side}: say which source to run (--repo DIR or E1_{args.side.upper()}_SRC)")
    repo = os.path.abspath(args.repo or SIDES[args.side])
    driver = os.path.join(repo, DRIVER)
    if not os.path.isfile(driver):
        raise SystemExit(f"no driver {driver}")
    if os.path.realpath(repo) == os.path.realpath("/export/home/bschuber/astronomix"):
        raise SystemExit("never run the driver from the main checkout (use the main_src snapshot)")
    rundir = os.path.join(out, "run")
    os.makedirs(rundir)
    os.symlink(driver, os.path.join(rundir, "cgols.py"))

    env = dict(os.environ)
    if args.device == "cpu":
        env.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    elif not env.get("CUDA_VISIBLE_DEVICES"):
        raise SystemExit("--device gpu: set CUDA_VISIBLE_DEVICES to the one free GPU to use (gpuq)")
    env.update(
        PYTHONPATH=os.pathsep.join([repo, SHIM]),
        PYTHONUNBUFFERED="1",
        PYTHONDONTWRITEBYTECODE="1",
        CGOLS_DIM=str(args.dim),
        CGOLS_IC_MODE="insitu",
        CGOLS_RUN_TAG=tag,
        CGOLS_CHECKPOINT_EVERY="0",
        CGOLS_EMISSION_FRAMES="0",
        CGOLS_NUM_SNAPSHOTS="1",
        CGOLS_PALLAS_INTERPRET="1" if args.device == "cpu" else "0",
        CGOLS_X64="1" if args.x64 else "0",
        CGOLS_PP_WENO=str(args.pp),
    )
    # The driver's own diag-log default (cgols_logs/cgols_diag<TAG>.log in the run directory).
    env.pop("ASTRONOMIX_DIAG_LOG", None)
    env.update(MODELS[args.model])
    if args.mode == "fixed":
        env["CGOLS_BENCH_STEPS"] = str(args.steps)
    if args.mode == "prep":
        env["CGOLS_END_FRACTION"] = str(args.end_fraction)
    for item in args.env:
        key, _, value = item.partition("=")
        env[key] = value
    # Never let a stray restart switch point at a production checkpoint.
    for key in ("CGOLS_RESTART_FROM", "CGOLS_RESTART_STEP", "CGOLS_CREATE_IC"):
        if env.get(key):
            raise SystemExit(f"{key} is set; this harness does not restart")

    cgols_env = {k: v for k, v in sorted(env.items()) if k.startswith(("CGOLS_", "JAX_", "XLA_"))}
    commit = source_commit(repo)
    print(f"[e1] {args.side}: {repo} at {commit}", flush=True)
    meta = dict(vars(args), out=out, repo=repo, commit=commit, driver=driver, tag=tag, env=cgols_env)
    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    command = [sys.executable, os.path.abspath(__file__), "--child", json.dumps(meta)]
    if args.cores:
        command = ["taskset", "-c", args.cores] + command
    command = ["nice", "-n", "10"] + command
    with open(os.path.join(out, "run.log"), "w") as log:
        code = subprocess.call(command, cwd=rundir, env=env, stdout=log, stderr=subprocess.STDOUT)
    print(f"{out}: exit {code}")
    return code


# ----------------------------------------------------------------------------------------------------------------
# child (runs the driver)
# ----------------------------------------------------------------------------------------------------------------


def _child(meta):
    out = meta["out"]
    if meta["x64"]:
        os.environ["JAX_ENABLE_X64"] = "1"
    import runpy

    import numpy as np

    import jax
    import jax.numpy as jnp

    import astronomix

    ti = sys.modules["astronomix.time_stepping.time_integration"]
    imported = os.path.dirname(os.path.abspath(astronomix.__file__))
    expected = os.path.join(meta["repo"], "astronomix")
    print(f"[e1] astronomix imported from {imported}", flush=True)
    if os.path.realpath(imported) != os.path.realpath(expected):
        raise SystemExit(f"[e1] wrong astronomix: {imported}, expected {expected}")

    steps = int(meta["steps"])
    dumps = sorted({int(k) for k in meta["dumps"].split(",") if k} | {steps})
    host = {"steps": [], "attempts": 0, "floor": 0, "names": None, "g": None, "t0": None, "cfl": None, "wind": None}

    def names_of(registered_variables, num_vars):
        names = {}
        for field in VARIABLE_FIELDS:
            index = getattr(registered_variables, field, -1)
            if isinstance(index, int) and 0 <= index < num_vars:
                names[field.replace("_index", "")] = index
        velocity = registered_variables.velocity_index
        for axis in "xyz":
            names[f"v{axis}"] = getattr(velocity, axis)
        return names

    def save_state(path, state, time, interior=True):
        state = np.asarray(state)
        g = host["g"]
        if interior and g:
            state = state[:, g:-g, g:-g, g:-g]
        arrays = {name: state[index] for name, index in host["names"].items()}
        np.savez(path, time=np.asarray(time, np.float64), dtype=str(state.dtype), **arrays)

    # ---- hook 2: the generic loop ----
    original_integrate = ti.integrate

    def on_step(k, t, dt):
        k = int(k)
        host["steps"].append(
            dict(step=k, t=float(t), dt=float(dt), attempts=host["attempts"], floor_cells=host["floor"],
                 cfl_dt=host["cfl"], wind_dt=host["wind"])
        )
        host.update(attempts=0, floor=0, cfl=None, wind=None)

    def on_dump(k, t, state):
        save_state(os.path.join(out, f"state_{int(k):04d}.npz"), state, t)

    def integrate(state, step, t_end, *, backend, t_start=0.0, num_steps=None, num_checkpoints=None,
                  snapshots=None, progress=None, monitor=None, monitor_interval=1):
        dump_steps = jnp.asarray(dumps, jnp.int32)

        def counted_step(t, carry, snapshot_index, *rest):
            inner, k = carry
            dt, new = step(t, inner, snapshot_index, *rest)
            k = k + 1
            jax.debug.callback(on_step, k, t, dt, ordered=True)
            jax.lax.cond(
                jnp.any(k == dump_steps),
                lambda operands: jax.debug.callback(on_dump, *operands, ordered=True),
                lambda operands: None,
                (k, t + dt, new.primitive_state),
            )
            return dt, (new, k)

        def counted_monitor(t, carry):
            return monitor(t, carry[0])

        if snapshots is not None:
            raise RuntimeError("[e1] snapshots must be off")
        if meta.get("clock") == "plain":
            # Bisection: the harness's own loop with the plain clock t + dt on both sides (main's clock; the port's
            # library loop carries a compensated float32 clock, upstream d35d087f / 0d16ecac).
            import inspect

            takes_index = len(inspect.signature(step).parameters) >= 4

            def body(_, carry):
                t, inner, k = carry
                rest = (k,) if takes_index else ()
                dt, (new, k) = counted_step(t, (inner, k), 0, *rest)
                t = t + dt
                if monitor is not None:
                    monitor(t, new)
                return t, new, k

            t, final, n = jax.lax.fori_loop(
                0, steps, body, (jnp.asarray(t_start, jnp.result_type(t_start, float)), state,
                                 jnp.asarray(0, jnp.int32))
            )
            jax.debug.callback(lambda t: host.__setitem__("t_final", float(t)), t, ordered=True)
            return t, final, None, n
        t, (final, _), store, n = original_integrate(
            (state, jnp.asarray(0, jnp.int32)),
            counted_step,
            t_end,
            backend=ti.FIXED_STEP,
            t_start=t_start,
            num_steps=steps,
            snapshots=None,
            progress=None,
            monitor=counted_monitor if monitor is not None else None,
            monitor_interval=monitor_interval,
        )
        jax.debug.callback(lambda t: host.__setitem__("t_final", float(t)), t, ordered=True)
        return t, final, store, n

    def limits_integrate(state, step, t_end, *, backend, t_start=0.0, **unused):
        # --mode limits: the two time-step limits on the start state, no step (the compiler drops the unused evolve)
        import inspect

        rest = (0,) if len(inspect.signature(step).parameters) >= 4 else ()
        myr = host["code_per_myr"]
        for time_myr in [float(x) for x in meta["times_myr"].split(",")]:
            step(jnp.asarray(time_myr * myr, jnp.result_type(t_start, float)), state, 0, *rest)
            jax.debug.callback(
                lambda time_myr=time_myr: host["steps"].append(
                    dict(time_myr=time_myr, cfl_dt=host["cfl"], wind_dt=host["wind"])
                ), ordered=True)
        return t_start, state, None, 0

    def reporting(function, key):
        def wrapped(*args, **kwargs):
            value = function(*args, **kwargs)
            jax.debug.callback(lambda v: host.__setitem__(key, float(v)), value, ordered=True)
            return value

        return wrapped

    def count_attempt(*args, **kwargs):
        jax.debug.callback(lambda: host.__setitem__("attempts", host["attempts"] + 1), ordered=True)

    def counted(evolve):
        def wrapped(*args, **kwargs):
            count_attempt()
            return evolve(*args, **kwargs)

        return wrapped

    original_floor = ti._apply_density_floor

    def floor(primitive_state, minimum_density, *args, **kwargs):
        g = host["g"] or 0
        rho = primitive_state[host["names"]["density"]]
        if g:
            rho = rho[g:-g, g:-g, g:-g]
        below = jnp.sum(rho < minimum_density)

        def add(n):
            host["floor"] = host["floor"] + int(n)

        jax.debug.callback(add, below, ordered=True)
        return original_floor(primitive_state, minimum_density, *args, **kwargs)

    # ---- hook 1: the driver's call of time_integration ----
    original_time_integration = astronomix.time_integration

    def time_integration(initial_state, config, params, registered_variables, snapshot_callable=None, **kwargs):
        host["names"] = names_of(registered_variables, initial_state.shape[0])
        host["g"] = 0
        save_state(os.path.join(out, "driver_ic.npz"), initial_state, params.t_start, interior=False)
        info = dict(
            num_ghost_cells=int(config.num_ghost_cells),
            names=host["names"],
            dtype=str(initial_state.dtype),
            shape=list(initial_state.shape),
            astronomix=imported,
            jax=jax.__version__,
            backend=str(config.backend_config.backend),
            positivity=repr(config.positivity_config),
        )
        if meta["mode"] == "prep":
            final = original_time_integration(
                initial_state, config, params, registered_variables, snapshot_callable, **kwargs
            )
            save_state(os.path.join(out, "prep_final.npz"), final, params.t_end, interior=False)
            info["t_end"] = float(params.t_end)
            with open(os.path.join(out, "info.json"), "w") as f:
                json.dump(info, f, indent=1)
            return final

        if meta["start"] != "cold":
            start = np.load(meta["start"])
            state = np.asarray(initial_state).copy()
            for name, index in host["names"].items():
                state[index] = start[name].astype(state.dtype)
            missing = set(start.files) - set(host["names"]) - {"time", "dtype"}
            info["start_unused_variables"] = sorted(missing)
            initial_state = jnp.asarray(state)
            start_time = float(start["time"]) if meta.get("start_time") is None else meta["start_time"]
            params = params._replace(t_start=jnp.asarray(start_time, initial_state.dtype))
        host["t0"] = float(params.t_start)
        if meta["mode"] == "limits":
            # the wind schedule's second knot is the onset at 5 Myr
            host["code_per_myr"] = float(params.cgols_wind_params.schedule_times[1]) / 5.0
        if meta["backend"] == "native":
            from astronomix.option_classes.simulation_config import NATIVE_JAX

            config = config._replace(backend_config=config.backend_config._replace(backend=NATIVE_JAX))
        config = config._replace(
            activate_snapshot_callback=False,
            return_snapshots=False,
            monitor_diagnostics=True,
            progress_bar=False,
            print_elapsed_time=False,
        )
        if meta["mode"] == "fixed":
            dt = float(meta["dt"])
            m = int(np.ceil(float(params.t_start) / dt)) + steps + 16
            config = config._replace(fixed_timestep=True, num_timesteps=m)
            params = params._replace(t_end=jnp.asarray(m * dt, initial_state.dtype))
        info.update(
            t_start=float(params.t_start),
            t_end=float(params.t_end),
            fixed_timestep=bool(config.fixed_timestep),
            num_timesteps=int(config.num_timesteps),
            step_retry=bool(config.positivity_config.step_retry),
        )
        host["g"] = int(config.num_ghost_cells)
        save_state(os.path.join(out, "state_0000.npz"), initial_state, params.t_start, interior=False)
        host["g"] = int(config.num_ghost_cells) if config.boundary_handling != ti.PERIODIC_ROLL else 0
        final = original_time_integration(
            initial_state, config, params, registered_variables, None, **kwargs
        )
        jax.block_until_ready(final)
        jax.effects_barrier()
        if meta["mode"] == "limits":
            with open(os.path.join(out, "limits.json"), "w") as f:
                json.dump(dict(info, limits=host["steps"]), f, indent=1)
            raise SystemExit(0)
        info["t_final"] = host.get("t_final")
        with open(os.path.join(out, "info.json"), "w") as f:
            json.dump(info, f, indent=1)
        with open(os.path.join(out, "steps.json"), "w") as f:
            json.dump(host["steps"], f, indent=0)
        print(f"[e1] {len(host['steps'])} steps, t {host['t0']} -> {host.get('t_final')}", flush=True)
        return final

    if meta.get("shear_rule") in ("main", "main-noshift"):
        # Variant "PP on, main's shear rule" (lead, 12-22; port_tools/pp_trace/REPORT.md): the port with the
        # mass_free_modes rule of our main (ideal-gas hydro: the shear fields keep their own splitting speed) in
        # place of upstream 4d597c6f's common speed, patched in this process only.
        import astronomix._finite_difference._interface_fluxes._weno as weno
        import astronomix._finite_difference._interface_fluxes._weno_pallas as weno_pallas
        import astronomix._finite_difference._interface_fluxes._weno_positivity as weno_positivity
        import astronomix.option_classes.simulation_config as simulation_config

        def main_mass_free_modes(config):
            isothermal = config.equation_of_state == simulation_config.ISOTHERMAL
            if config.mhd:
                return (1, 4) if isothermal else ()
            if isothermal:
                return tuple(range(1, config.dimensionality))
            return tuple(range(2, config.dimensionality + 1))

        for module in (weno, weno_pallas, weno_positivity):
            module.mass_free_modes = main_mass_free_modes
        print("[e1] mass_free_modes -> the rule of our main (shear fields at their own speed)", flush=True)
    if meta.get("shear_rule") == "main-noshift":
        # And the limiter of our main: the inflow state of the face scaling without the neighbour's shift (upstream
        # 4d597c6f added "- neighbour_shift"). The port's module source with the two lines changed, executed into
        # a copy of the module's namespace; its two flux functions replace the library's where they are imported.
        import astronomix._finite_difference._interface_fluxes._weno as weno
        import astronomix._finite_difference._interface_fluxes._weno_pallas as weno_pallas
        import astronomix._finite_difference._interface_fluxes._weno_positivity as weno_positivity

        source = open(weno_positivity.__file__).read()
        for before, after in (
            ("_admissible_fraction(owner - neighbour_shift, step,", "_admissible_fraction(owner, step,"),
            ("inflow_base = tuple(o - z for o, z in zip(owner, neighbour_shift))", "inflow_base = owner"),
        ):
            if source.count(before) != 1:
                raise SystemExit(f"[e1] main-noshift: {before!r} not found once")
            source = source.replace(before, after)
        namespace = dict(vars(weno_positivity))
        exec(compile(source, weno_positivity.__file__ + " (e1 main-noshift)", "exec"), namespace)
        namespace["mass_free_modes"] = main_mass_free_modes
        for name in ("positivity_preserving_interface_flux", "positivity_preserving_flux_local"):
            for module in (weno, weno_pallas, weno_positivity):
                if hasattr(module, name):
                    setattr(module, name, namespace[name])
        print("[e1] PP limiter -> inflow state without the neighbour shift (our main's)", flush=True)
    if meta.get("fuv_column") == "main":
        # U4, ours: the FUV gas columns of the port count the cells of the box only, main's the ghost cells too.
        from revert_fuv_column import revert_fuv_column

        revert_fuv_column()
        print("[e1] FUV gas column -> our main's (ghost cells included)", flush=True)
    if meta["mode"] != "prep":
        for name in ("_cfl_time_step", "_source_term_aware_time_step", "_cfl_time_step_fd", "_cfl_time_step_fd_hydro"):
            setattr(ti, name, reporting(getattr(ti, name), "cfl"))
        # the onset limit is called from the time loop on main, from the module of the source limits on the port
        for module in (ti, sys.modules.get("astronomix._modules._source_time_step_limits")):
            if hasattr(module, "cgols_wind_time_step_limit"):
                module.cgols_wind_time_step_limit = reporting(module.cgols_wind_time_step_limit, "wind")
    if meta["mode"] == "limits":
        ti.integrate = limits_integrate
    elif meta["mode"] != "prep":
        ti.integrate = integrate
        ti._evolve_state_fd = counted(ti._evolve_state_fd)
        ti._evolve_state_fv = counted(ti._evolve_state_fv)
        ti._apply_density_floor = floor
    astronomix.time_integration = time_integration
    sys.argv = [os.path.join(os.getcwd(), "cgols.py")]
    runpy.run_path(sys.argv[0], run_name="__main__")


def main():
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        _child(json.loads(sys.argv[2]))
        return 0
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--side", choices=sorted(SIDES), required=True)
    parser.add_argument("--repo", help="root holding the astronomix package and the driver (default: E1_MAIN_SRC or "
                                       "E1_PORT_SRC by side; the port has no other default)")
    parser.add_argument("--model", choices=sorted(MODELS), required=True)
    parser.add_argument("--dim", type=int, default=32)
    parser.add_argument("--x64", action="store_true", help="CGOLS_X64=1")
    parser.add_argument("--pp", type=int, default=1, choices=(0, 1), help="CGOLS_PP_WENO (FD)")
    parser.add_argument("--backend", choices=("pallas", "native"), default="pallas",
                        help="pallas: the driver's backend (interpret mode on the CPU); native: NATIVE_JAX, set "
                             "by the harness on the finalized config (bisection only)")
    parser.add_argument("--device", choices=("cpu", "gpu"), default="cpu",
                        help="cpu: JAX_PLATFORMS=cpu, Pallas interpret mode; gpu: compiled kernels on the GPU in "
                             "CUDA_VISIBLE_DEVICES")
    parser.add_argument("--mode", choices=("fixed", "adaptive", "prep", "limits"), required=True)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--dumps", default="1,10", help="steps after which the state is saved (and --steps)")
    parser.add_argument("--shear-rule", choices=("library", "main", "main-noshift"), default="library",
                        help="main: patch the PP-WENO mass_free_modes of the library to our main's rule (port); "
                             "main-noshift: also the limiter's inflow state of our main (no neighbour shift)")
    parser.add_argument("--fuv-column", choices=("library", "main"), default="library",
                        help="main: the FUV gas columns count the ghost cells, as on our main (port; "
                             "revert_fuv_column.py)")
    parser.add_argument("--clock", choices=("library", "plain"), default="library",
                        help="plain: the harness's own loop with the plain clock t + dt (bisection)")
    parser.add_argument("--dt", type=float, help="fixed mode: the step, code units")
    parser.add_argument("--start", default="cold", help="cold, or a start file (.npz with time and variables)")
    parser.add_argument("--start-time", type=float, help="time of the start state, code units (default: the file's)")
    parser.add_argument("--times-myr", default="5.0001", help="limits mode: the times to evaluate at")
    parser.add_argument("--end-fraction", type=float, default=0.08, help="prep mode: CGOLS_END_FRACTION")
    parser.add_argument("--env", action="append", default=[], help="extra driver switch KEY=VALUE")
    parser.add_argument("--tag", help="run tag (must start with _port)")
    parser.add_argument("--cores", help="taskset core list")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.mode == "fixed" and args.dt is None:
        parser.error("--mode fixed needs --dt")
    return _launch(args)


if __name__ == "__main__":
    sys.exit(main())
