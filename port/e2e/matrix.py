"""The E1 case matrix: start states, main/port pairs of run_short.py, comparison tables.

    python port/e2e/matrix.py prep  --port-src PORT --dims 32 [64]           # main's driver to 6 Myr: wind-on starts
    python port/e2e/matrix.py run   --port-src PORT --dims 32 [--filter S]   # every case: adaptive, then fixed step
    python port/e2e/matrix.py onset --port-src PORT [--filter S]             # cases in which the onset limit binds (FD)
    python port/e2e/matrix.py loop  --port-src PORT [--filter S]             # the driver's own loop, frames, TO_DISK
    python port/e2e/matrix.py table --dims 32 [--filter S] [--json OUT]      # compare.py over every finished pair

PORT is the worktree or archive under test; there is no default. Main is ``--main-src`` (default E1_MAIN_SRC or the
archive of 3f5b3df4). Every action that runs something first prints the source and the commit of both sides;
``--expect-port COMMIT`` / ``--expect-main COMMIT`` stop it if the source is at another commit or has uncommitted
changes in the library or the driver. The summary tables of RESULTS.md come from summary.py.

Cases of ``run``: model (A, B, C, Clocal, Ccool = model C with cooling as in production, FV) x variant x precision
(f32, f64 = CGOLS_X64) x start (cold: the driver's t=0 IC; wind: main's state at 6 Myr, injected on both sides) x mode
(adaptive; fixed: dt = half the smallest dt of main's adaptive run of the same case). Each case is a directory
ROOT/runs/<case>/{main,port}. Existing directories are skipped (nothing is overwritten); a run is done when its
steps.json exists. The variants (VARIANTS below) change the port's side only, so main runs once per case and the
other variants link to that run; ``main-main`` and ``port-port`` are controls, two processes of one source.

Environment: E1_ROOT (default /export/scratch/bschuber/port_tools/e1), E1_SLOTS (taskset core lists separated by
spaces; default "224-227 228-231 232-235 236-239"; one slot, e.g. E1_SLOTS=gpu, runs one job after the other),
E1_DEVICE (cpu or gpu), E1_STEPS_<D> (steps at grid D), E1_MODELS (default "A B C Clocal Ccool FV"), E1_VARIANTS
(default "pp1 pp0 pp1m own pp1r"), E1_PRECISIONS (default "f32 f64"), E1_STARTS ("cold wind"), E1_MODES
("adaptive fixed").
"""

import argparse
import json
import math
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare as compare_module  # noqa: E402
import run_short  # noqa: E402

ROOT = os.environ.get("E1_ROOT", "/export/scratch/bschuber/port_tools/e1")
SLOTS = os.environ.get("E1_SLOTS", "224-227 228-231 232-235 236-239").split()
DEVICE = os.environ.get("E1_DEVICE", "cpu")
RUN_SHORT = os.path.join(HERE, "run_short.py")
DEFAULT_STEPS = {32: 50, 64: 20, 128: 30, 256: 20}
MODELS = os.environ.get("E1_MODELS", "A B C Clocal Ccool FV").split()
#: the start state of each model at 6 Myr (the local-box kernel starts from model C's state)
PREP_MODEL = {"A": "A", "B": "B", "C": "C", "Clocal": "C", "Ccool": "Ccool", "FV": "FV"}
#: U4, our own change: main's FUV gas column (ghost cells included) in the port process. Acts in B and Ccool only.
MAIN_COLUMN = ["--fuv-column", "main"]
#: every named upstream change (U1-U3) reverted in the port process: main's shear rule and limiter, the plain clock
UPSTREAM_REVERTED = ["--shear-rule", "main-noshift", "--clock", "plain"]
#: every named change reverted (U1-U4)
REVERTED = UPSTREAM_REVERTED + MAIN_COLUMN
#: variant -> (arguments of both sides, arguments of the port side). Every variant that isolates an upstream change
#: runs with main's FUV column. FV has no PP-WENO and no cooling here: only the variants in FV_VARIANTS, and its pp1r is
#: the plain clock alone.
VARIANTS = {
    "pp1": ([], []),  # the driver default
    "pp0": (["--pp", "0"], MAIN_COLUMN),
    "pp0plain": (["--pp", "0"], ["--clock", "plain"] + MAIN_COLUMN),
    "pp1m": ([], ["--shear-rule", "main"] + MAIN_COLUMN),  # main's shear rule, patched into the port process
    "own": ([], ["--env", "CGOLS_PP_SHEAR=own"] + MAIN_COLUMN),  # the same rule through the port's own switch
    "pp1r": ([], REVERTED),
    "u4": ([], UPSTREAM_REVERTED),  # U1-U3 reverted, the FUV column as the port has it: the size of U4 alone
    "nolimit": ([], REVERTED + ["--env", "CGOLS_WIND_DT_LIMIT=0"]),  # negative control: must be detected
    "main-main": ([], []),
    "port-port": ([], []),
}
FV_VARIANTS = ("pp1", "pp1r", "nolimit", "main-main", "port-port")

#: Cases whose wind onset limit binds in the finite-difference scheme (it never does in the cases of ``run`` at D = 32
#: and 64; RESULTS.md section 5.2). ``start_time``: from the driver's own IC, just after the onset (t = 0.511356 code
#: units), so that the first step is the onset step; else from t = 0.
ONSET_CASES = {
    # clusters up to 2 kpc above the disk, in the halo gas: binds from t = 0 on the smallest grid
    "C32halo_cold": dict(model="C", dim=32, env=["CGOLS_CLUSTER_VERTICAL=uniform", "CGOLS_CLUSTER_ZMAX_PC=2000"],
                         steps=40),
    # the central sphere on a small grid: without the smoothing of the IC it reaches into the halo gas
    "A64sharp_onset": dict(model="A", dim=64, env=["CGOLS_SMOOTHING_SIGMA=0"], start_time=0.5114, steps=5),
    # the production IC on the smallest production grid
    "A256_onset_native": dict(model="A", dim=256, env=[], start_time=0.5114, steps=2, backend="native"),
    # the production run itself (GPU): the onset is step 106 or so
    "A256_cold": dict(model="A", dim=256, env=[], steps=140),
    "B256_cold": dict(model="B", dim=256, env=[], steps=140),
}
ONSET_DEFAULT = {"cpu": "C32halo_cold A64sharp_onset", "gpu": "A256_cold B256_cold"}
ONSET_VARIANTS = ("pp1r", "pp1", "nolimit")

#: The driver's own loop (adaptive while loop, end-time clamp, 4 TO_DISK segments, checkpoints, frames with emission
#: maps), cold start to 6 Myr, float64 (where the clock U3 does not differ).
LOOP_ENV = ["CGOLS_CHECKPOINT_EVERY=1", "CGOLS_NUM_SNAPSHOTS=4", "CGOLS_EMISSION_FRAMES=xy"]
SHARD_ENV = ["XLA_FLAGS=--xla_force_host_platform_device_count=4", "CGOLS_SHARD_SPLIT=(1, 2, 2, 1)"]
LOOP_MODELS = ("A", "B", "Ccool", "FV")

_slot_lock = threading.Lock()
_free_slots = list(SLOTS)


def steps_for(dim):
    return int(os.environ.get(f"E1_STEPS_{dim}", DEFAULT_STEPS.get(dim, 20)))


def prep_file(model, dim):
    return os.path.join(ROOT, "prep", f"{PREP_MODEL[model]}{dim}", "prep_final.npz")


def announce(expected):
    """Print the source and the commit of both sides; stop if one is missing or not at the expected commit."""
    for side in ("main", "port"):
        source = run_short.SIDES[side]
        if not source:
            raise SystemExit(f"which {side}? give --{side}-src DIR (or E1_{side.upper()}_SRC)")
        source = run_short.SIDES[side] = os.path.abspath(source)
        os.environ[f"E1_{side.upper()}_SRC"] = source
        commit = run_short.source_commit(source)
        print(f"[e1] {side}: {source} at {commit}", flush=True)
        if expected[side] and not (commit.startswith(expected[side]) and "+" not in commit):
            raise SystemExit(f"[e1] {side} is at {commit}, expected {expected[side]}")
    if os.path.realpath(run_short.SIDES["main"]) == os.path.realpath(run_short.SIDES["port"]):
        raise SystemExit("[e1] both sides are the same source (use the variants main-main and port-port for that)")


def case_name(model, dim, precision, variant, start, mode):
    token = "" if model == "FV" and variant == "pp1" else f"_{variant}"
    return f"{model}_d{dim}_{precision}{token}_{start}_{mode}"


def cases(dims):
    for dim in dims:
        for model in MODELS:
            for variant in os.environ.get("E1_VARIANTS", "pp1 pp0 pp1m own pp1r").split():
                if variant not in VARIANTS:
                    raise SystemExit(f"unknown variant {variant!r}, one of {', '.join(VARIANTS)}")
                if model == "FV" and variant not in FV_VARIANTS:
                    continue
                for precision in os.environ.get("E1_PRECISIONS", "f32 f64").split():
                    for start in os.environ.get("E1_STARTS", "cold wind").split():
                        for mode in os.environ.get("E1_MODES", "adaptive fixed").split():
                            yield dict(name=case_name(model, dim, precision, variant, start, mode), model=model,
                                       dim=dim, variant=variant, precision=precision, start=start, mode=mode)


def _run(arguments, out):
    if os.path.lexists(out):
        return 0
    with _slot_lock:
        slot = _free_slots.pop()
    try:
        command = [sys.executable, RUN_SHORT, *arguments, "--out", out, "--device", DEVICE]
        if DEVICE == "cpu":
            command += ["--cores", slot]
        return subprocess.call(command)
    finally:
        with _slot_lock:
            _free_slots.append(slot)


def _run_all(jobs):
    """``jobs``: out -> arguments; one job per slot at a time."""
    with ThreadPoolExecutor(len(SLOTS)) as pool:
        codes = list(pool.map(lambda item: _run(item[1], item[0]), jobs.items()))
    if any(codes):
        print(f"[e1] {sum(map(bool, codes))} of {len(codes)} runs FAILED (see their run.log)", flush=True)


def _link(target, name):
    """The side ``name`` of a pair is the run ``target`` of another pair."""
    if not os.path.lexists(name) and os.path.isdir(target):
        os.makedirs(os.path.dirname(name), exist_ok=True)
        os.symlink(target, name)


def prep(dims):
    jobs = {}
    for dim in dims:
        for model in dict.fromkeys(PREP_MODEL[m] for m in MODELS):
            jobs[os.path.dirname(prep_file(model, dim))] = [
                "--side", "main", "--model", model, "--dim", str(dim), "--mode", "prep",
                "--tag", f"_porte1prep_{model}{dim}"]
    _run_all(jobs)


def _pair_jobs(folder, name, base_name, variant, model, common):
    """The runs of one pair and its links: ``(jobs, links)``. Main runs in the pair ``base_name`` once."""
    both, port = VARIANTS[variant]
    if model == "FV":
        port = [a for i, a in enumerate(port)
                if not {"--shear-rule", "--fuv-column"} & {a, port[i - 1] if i else ""}]

    def arguments(side, extra):
        return ["--side", side, "--model", model, *common, *both, *extra, "--tag", f"_porte1_{side}"]

    base_main = os.path.join(folder, base_name, "main")
    base_port = os.path.join(folder, base_name, "port")
    main_out, port_out = (os.path.join(folder, name, side) for side in ("main", "port"))
    jobs = {base_main: arguments("main", [])}
    links = [] if name == base_name else [(base_main, main_out)]
    if variant == "main-main":
        jobs[port_out] = arguments("main", [])
    elif variant == "port-port":
        jobs = {base_port: arguments("port", []), port_out: arguments("port", [])}
        links = [(base_port, main_out)]
    else:
        jobs[port_out] = arguments("port", port)
    return jobs, links


def _base_variant(variant):
    return "pp0" if variant.startswith("pp0") else "pp1"


def fixed_dt(case):
    """Half the smallest step of main's adaptive run of the same case."""
    name = case_name(case["model"], case["dim"], case["precision"], _base_variant(case["variant"]), case["start"],
                     "adaptive")
    path = os.path.join(ROOT, "runs", name, "main", "steps.json")
    if not os.path.exists(path):
        return None
    steps = [step["dt"] for step in json.load(open(path)) if step["dt"] > 0 and math.isfinite(step["dt"])]
    # a collapsed adaptive run (PP-WENO off: dt -> 0, NaN) gives no usable step
    return 0.5 * min(steps) if steps else None


def run(dims, pattern):
    selected = [c for c in cases(dims) if not pattern or pattern in c["name"]]
    for mode in ("adaptive", "fixed"):
        jobs, links = {}, []
        for case in (c for c in selected if c["mode"] == mode):
            common = ["--dim", str(case["dim"]), "--mode", mode, "--steps", str(steps_for(case["dim"])),
                      "--dumps", "1,10"]
            if case["precision"] == "f64":
                common.append("--x64")
            if case["start"] == "wind":
                common += ["--start", prep_file(case["model"], case["dim"])]
            if mode == "fixed":
                dt = fixed_dt(case)
                if dt is None:
                    print(f"{case['name']}: no usable adaptive main run for the fixed dt, skipped")
                    continue
                common += ["--dt", repr(dt)]
            base = case_name(case["model"], case["dim"], case["precision"], _base_variant(case["variant"]),
                             case["start"], mode)
            new_jobs, new_links = _pair_jobs(os.path.join(ROOT, "runs"), case["name"], base, case["variant"],
                                             case["model"], common)
            jobs.update(new_jobs)
            links += new_links
        _run_all(jobs)
        for target, name in links:
            _link(target, name)


def onset(pattern):
    """Main evaluates both limits on the IC of each case, then the pairs run through the onset."""
    selected = [n for n in ONSET_CASES if (pattern in n if pattern else n in ONSET_DEFAULT[DEVICE].split())]
    limits, jobs, links = {}, {}, []
    folder = os.path.join(ROOT, "onset")
    for name in selected:
        case = ONSET_CASES[name]
        settings = ["--dim", str(case["dim"]), "--backend", case.get("backend", "pallas")]
        settings += [x for item in case["env"] for x in ("--env", item)]
        ic = os.path.join(ROOT, "limits", name)
        limits[ic] = ["--side", "main", "--model", case["model"], *settings, "--mode", "limits",
                      "--times-myr", "5.0001,6,10", "--tag", "_porte1_limits"]
        common = [*settings, "--mode", "adaptive", "--steps", str(case["steps"]), "--dumps", "1"]
        if "start_time" in case:
            common += ["--start", os.path.join(ic, "driver_ic.npz"), "--start-time", str(case["start_time"])]
        for variant in ONSET_VARIANTS:
            new_jobs, new_links = _pair_jobs(folder, f"{name}_{variant}", f"{name}_pp1r", variant, case["model"],
                                             common)
            jobs.update(new_jobs)
            links += new_links
    _run_all(limits)
    _run_all(jobs)
    for target, name in links:
        _link(target, name)
    for path in limits:
        if os.path.exists(os.path.join(path, "limits.json")):
            for x in json.load(open(os.path.join(path, "limits.json")))["limits"]:
                print(f"{os.path.basename(path)}: IC at {x['time_myr']:g} Myr: CFL {x['cfl_dt']:.3e}, onset limit "
                      f"{x['wind_dt']:.3e} ({'binds' if x['wind_dt'] < x['cfl_dt'] else 'does not bind'})")


def loop(pattern):
    jobs = {}
    for devices in (1, 4) if DEVICE == "cpu" else (1,):
        for model in LOOP_MODELS:
            name = f"{model}_dev{devices}"
            if (pattern and pattern not in name) or (model not in MODELS):
                continue
            for side in ("main", "port"):
                arguments = ["--side", side, "--model", model, "--dim", "32", "--mode", "prep", "--x64",
                             "--tag", "_porte1loop"]
                for item in LOOP_ENV + (SHARD_ENV if devices == 4 else []):
                    arguments += ["--env", item]
                if side == "port" and model != "FV":
                    arguments += ["--shear-rule", "main-noshift", *MAIN_COLUMN]
                jobs[os.path.join(ROOT, "loop", name, side)] = arguments
    _run_all(jobs)
    for base in dict.fromkeys(os.path.dirname(out) for out in jobs):
        result = compare_module.compare_tree(os.path.join(base, "main"), os.path.join(base, "port"))
        print(f"{os.path.basename(base)}\n{compare_module.tree_summary(result)}")


def table(dims, pattern, json_path):
    results = {}
    for case in cases(dims):
        base = os.path.join(ROOT, "runs", case["name"])
        if (pattern and pattern not in case["name"]) or not os.path.isdir(os.path.join(base, "port")):
            continue
        result = compare_module.compare(os.path.join(base, "main"), os.path.join(base, "port"))
        results[case["name"]] = result
        print(case["name"])
        print(compare_module.summary(result))
    if json_path:
        with open(json_path, "w") as f:
            json.dump(results, f, indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prep", "run", "onset", "loop", "table"))
    parser.add_argument("--port-src", default=run_short.SIDES["port"], help="the port under test (or E1_PORT_SRC)")
    parser.add_argument("--main-src", default=run_short.SIDES["main"], help="an archive of our main (or E1_MAIN_SRC)")
    parser.add_argument("--expect-port", help="stop unless the port is at this commit, without changes")
    parser.add_argument("--expect-main", help="stop unless main is at this commit, without changes")
    parser.add_argument("--dims", type=int, nargs="+", default=[32])
    parser.add_argument("--filter", default="")
    parser.add_argument("--json")
    args = parser.parse_args()
    if args.action == "table":
        return table(args.dims, args.filter, args.json)
    run_short.SIDES.update(main=args.main_src, port=args.port_src)
    announce(dict(main=args.expect_main, port=args.expect_port))
    if args.action == "prep":
        prep(args.dims)
    elif args.action == "run":
        run(args.dims, args.filter)
    elif args.action == "onset":
        onset(args.filter)
    else:
        loop(args.filter)


if __name__ == "__main__":
    main()
