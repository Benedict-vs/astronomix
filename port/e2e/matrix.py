"""The E1 case matrix: start states, main/port pairs of run_short.py, comparison tables.

    python port/e2e/matrix.py prep  --dims 32 [64]           # main's driver to 6 Myr: the wind-on start states
    python port/e2e/matrix.py run   --dims 32 [--filter S]   # every case: adaptive pair, then fixed pair
    python port/e2e/matrix.py table --dims 32 [--md OUT.md]  # compare.py over every finished pair

Cases: model (A, B, C, Clocal: FD with the driver default CGOLS_PP_WENO=1 and with 0; FV: VL2) x precision (f32,
f64 = CGOLS_X64) x start (cold: the driver's t=0 IC; wind: main's state at 6 Myr, injected on both sides) x mode
(adaptive; fixed: dt = half the smallest dt of main's adaptive run of the same case). Each case is a directory
ROOT/runs/<case>/{main,port}. Existing directories are skipped (nothing is overwritten); a run is done when its
steps.json exists.

Environment: E1_ROOT (default /export/scratch/bschuber/port_tools/e1), E1_SLOTS (taskset core lists separated by
spaces; default "224-227 228-231 232-235 236-239"), E1_DEVICE (cpu or gpu), E1_STEPS_<D> (steps at grid D),
E1_MODELS (default "A B C Clocal FV"), E1_PRECISIONS (default "f32 f64"), E1_STARTS ("cold wind"),
E1_MODES ("adaptive fixed").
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

ROOT = os.environ.get("E1_ROOT", "/export/scratch/bschuber/port_tools/e1")
SLOTS = os.environ.get("E1_SLOTS", "224-227 228-231 232-235 236-239").split()
DEVICE = os.environ.get("E1_DEVICE", "cpu")
RUN_SHORT = os.path.join(HERE, "run_short.py")
DEFAULT_STEPS = {32: 60, 64: 40, 128: 30, 256: 20}
#: the start state of each model at 6 Myr (the local-box kernel starts from model C's state)
PREP_MODEL = {"A": "A", "B": "B", "C": "C", "Clocal": "C", "FV": "FV"}
_slot_lock = threading.Lock()
_free_slots = list(SLOTS)


def steps_for(dim):
    return int(os.environ.get(f"E1_STEPS_{dim}", DEFAULT_STEPS.get(dim, 20)))


def prep_file(model, dim):
    return os.path.join(ROOT, "prep", f"{PREP_MODEL[model]}{dim}", "prep_final.npz")


def cases(dims):
    models = os.environ.get("E1_MODELS", "A B C Clocal FV").split()
    for dim in dims:
        for model in models:
            # FD: PP-WENO on (driver default), off, and on with our main's shear rule patched into the port
            # process ("1m", see run_short.py --shear-rule), and "1r": every named upstream change reverted in the
            # port process (main's shear rule and limiter, plain clock)
            for pp in ((1,) if model == "FV" else tuple(os.environ.get("E1_PP", "1 0 1m 1r").split())):
                for precision in os.environ.get("E1_PRECISIONS", "f32 f64").split():
                    for start in os.environ.get("E1_STARTS", "cold wind").split():
                        for mode in os.environ.get("E1_MODES", "adaptive fixed").split():
                            name = f"{model}_d{dim}_{precision}" + ("" if model == "FV" else f"_pp{pp}")
                            yield dict(name=f"{name}_{start}_{mode}", model=model, dim=dim, pp=pp,
                                       precision=precision, start=start, mode=mode)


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


def prep(dims):
    jobs = []
    for dim in dims:
        for model in sorted(set(PREP_MODEL.values())):
            args = ["--side", "main", "--model", model, "--dim", str(dim), "--mode", "prep",
                    "--tag", f"_porte1prep_{model}{dim}"]
            jobs.append((args, os.path.dirname(prep_file(model, dim))))
    with ThreadPoolExecutor(len(SLOTS)) as pool:
        list(pool.map(lambda job: _run(*job), jobs))


def _case_arguments(case, side):
    pp = str(case["pp"])
    arguments = ["--side", side, "--model", case["model"], "--dim", str(case["dim"]), "--pp", pp[0],
                 "--mode", case["mode"], "--steps", str(steps_for(case["dim"])), "--dumps", "1,10",
                 "--tag", f"_porte1_{side}"]
    if pp == "1m" and side == "port":
        arguments += ["--shear-rule", "main"]
    if pp == "1r" and side == "port":
        # every named upstream change reverted in the port process: main's shear rule and limiter, plain clock
        arguments += ["--shear-rule", "main-noshift", "--clock", "plain"]
    if case["precision"] == "f64":
        arguments.append("--x64")
    if case["start"] == "wind":
        arguments += ["--start", prep_file(case["model"], case["dim"])]
    return arguments


def fixed_dt(case):
    """Half the smallest step of main's adaptive run of the same case."""
    adaptive = dict(case, mode="adaptive", name=case["name"].replace("_fixed", "_adaptive"))
    path = os.path.join(ROOT, "runs", adaptive["name"], "main", "steps.json")
    if not os.path.exists(path):
        return None
    steps = [step["dt"] for step in json.load(open(path)) if step["dt"] > 0 and math.isfinite(step["dt"])]
    # a collapsed adaptive run (PP-WENO off: dt -> 0, NaN) gives no usable step
    return 0.5 * min(steps) if steps else None


def run(dims, pattern):
    selected = [c for c in cases(dims) if not pattern or pattern in c["name"]]
    adaptive = [c for c in selected if c["mode"] == "adaptive"]
    fixed = [c for c in selected if c["mode"] == "fixed"]

    def pair(case):
        # the two sides of a case run in parallel slots (one after the other with a single slot, e.g. one GPU)
        with ThreadPoolExecutor(2 if len(SLOTS) > 1 else 1) as sides:
            if case["mode"] == "fixed":
                dt = fixed_dt(case)
                if dt is None:
                    print(f"{case['name']}: no adaptive main run for the fixed dt, skipped")
                    return
            for side in ("main", "port"):
                out = os.path.join(ROOT, "runs", case["name"], side)
                if case["pp"] in ("1m", "1r") and side == "main":
                    # main's side of the "1m" / "1r" variants is main's PP-on run: reuse it when it is there
                    pp1 = os.path.join(ROOT, "runs", case["name"].replace(f"_pp{case['pp']}_", "_pp1_"), "main")
                    if os.path.exists(os.path.join(pp1, "steps.json")) and not os.path.lexists(out):
                        os.makedirs(os.path.dirname(out), exist_ok=True)
                        os.symlink(pp1, out)
                        continue
                arguments = _case_arguments(case, side)
                if case["mode"] == "fixed":
                    arguments += ["--dt", repr(dt)]
                sides.submit(_run, arguments, out)

    with ThreadPoolExecutor(max(1, len(SLOTS) // 2)) as pool:
        list(pool.map(pair, adaptive))
    with ThreadPoolExecutor(max(1, len(SLOTS) // 2)) as pool:
        list(pool.map(pair, fixed))


def table(dims, pattern, md_path, json_path):
    rows, results = [], {}
    for case in cases(dims):
        if pattern and pattern not in case["name"]:
            continue
        base = os.path.join(ROOT, "runs", case["name"])
        if not os.path.exists(os.path.join(base, "port", "steps.json")):
            continue
        result = compare_module.compare(os.path.join(base, "main"), os.path.join(base, "port"))
        results[case["name"]] = result
        print(case["name"])
        print(compare_module.summary(result))
        if result.get("ok", True):
            rows.append(markdown_row(case["name"], result))
    if md_path:
        header = ("| case | step | rho max / med | P max / med | v max (x,y,z) / med | g max | dt: first diff (rel) |"
                  " largest dt rel | retries m/p | floor m/p |\n|---|---|---|---|---|---|---|---|---|---|\n")
        with open(md_path, "w") as f:
            f.write(header + "\n".join(rows) + "\n")
    if json_path:
        with open(json_path, "w") as f:
            json.dump(results, f, indent=1)


def markdown_row(name, result):
    lines = []
    for k, row in result["states"].items():
        if k == 0:
            continue
        v = row["variables"]

        def cell(key):
            x = v.get(key)
            if x is None:
                return "-"
            nan = " (NaN %d/%d)" % tuple(x["nan_cells"]) if any(x.get("nan_cells", (0, 0))) else ""
            return ("0" if x["max"] == 0 else f"{x['max']:.1e} / {x['med']:.0e}") + nan

        vmax = max(v[a]["max"] for a in ("vx", "vy", "vz"))
        vmed = max(v[a]["med"] for a in ("vx", "vy", "vz"))
        lines.append((k, cell("density"), cell("pressure"), "0" if vmax == 0 else f"{vmax:.1e} / {vmed:.0e}",
                      "-" if v.get("internal_energy") is None else f"{v['internal_energy']['max']:.1e}"))
    d = result["dt"]
    first = d["first_difference"]
    first_text = "none" if first is None else f"step {first['step']} ({first['rel']:.1e})"
    out = []
    for i, (k, rho, p, vel, g) in enumerate(lines):
        tail = (f"{first_text} | {d['largest_rel']:.1e} | {result['retries'][0]}/{result['retries'][1]} | "
                f"{result['floor_cells'][0]}/{result['floor_cells'][1]}") if i == 0 else " | | |"
        out.append(f"| {name if i == 0 else ''} | {k} | {rho} | {p} | {vel} | {g} | {tail} |")
    return "\n".join(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=("prep", "run", "table"))
    parser.add_argument("--dims", type=int, nargs="+", default=[32])
    parser.add_argument("--filter", default="")
    parser.add_argument("--md")
    parser.add_argument("--json")
    args = parser.parse_args()
    if args.action == "prep":
        prep(args.dims)
    elif args.action == "run":
        run(args.dims, args.filter)
    else:
        table(args.dims, args.filter, args.md, args.json)


if __name__ == "__main__":
    main()
