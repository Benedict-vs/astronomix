"""CGOLS run-cost calculator (command line) and table builder.

One data file, cgols_cost_table.json, feeds everything:

    python cgols_cost_calc.py estimate --scheme fv --model b --res 512 --runs 100 --nodes 8
    python cgols_cost_calc.py estimate -s fd -m a -r 1024 -n 10 -g 16 --platform compgpu12 --end 40
    python cgols_cost_calc.py table           # markdown table of all cells to stdout
    python cgols_cost_calc.py build           # write COST_TABLE.md + embed the JSON in the HTML

The HTML calculator (cgols_cost_calculator.html) carries a copy of the JSON between two
marker lines; `build` rewrites that copy, so the page and this script never disagree.
The estimate logic here and in the page's JS is the same (keep them in step).
"""

import argparse
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE = HERE / "cgols_cost_table.json"
HTML = HERE / "cgols_cost_calculator.html"
MD = HERE / "COST_TABLE.md"
RESOLUTIONS = (128, 256, 512, 1024, 2048)


def load():
    return json.loads(TABLE.read_text())


def step_fraction(data, scheme, model, end_myr):
    prof = data["meta"]["steps_profile"]
    key = f"{scheme}-{model}"
    key = prof["fallback"].get(key, key)
    xs, fs = prof["myr"], prof[key]["frac"]
    end_myr = min(max(end_myr, 0.0), xs[-1])
    for i in range(1, len(xs)):
        if end_myr <= xs[i]:
            w = (end_myr - xs[i - 1]) / (xs[i] - xs[i - 1])
            return fs[i - 1] + w * (fs[i] - fs[i - 1])
    return 1.0


def estimate(data, scheme, model, res, runs=1, gpus=4, platform="horeka", end_myr=75.0,
             gpus_per_run=None):
    """Return a dict with the answer, the provenance flags used, and warnings/errors."""
    scheme, model = scheme.upper(), model.upper()
    meta = data["meta"]
    out = {"errors": [], "warnings": [], "prov": {}}
    cell = data["cells"].get(f"{scheme}|{model}|{res}")
    if cell is None:
        out["errors"].append(f"no data for {scheme} model {model} at {res}^3")
        return out
    plat = meta["platforms"][platform]
    usable = meta["h200_usable_gib"]

    # layout: the requested GPUs per run, else the cheapest (GPU-h) layout that fits in `gpus`
    lays = sorted(cell["layouts"], key=lambda L: L["gpus"] * L["s_per_step"])
    if gpus_per_run:
        lay = next((L for L in lays if L["gpus"] == gpus_per_run), None)
        if lay is None:
            out["errors"].append(f"no data for {gpus_per_run} GPUs per run; known layouts: "
                                 + ", ".join(str(L["gpus"]) for L in lays))
            return out
    else:
        fitting = [L for L in lays if L["gpus"] <= gpus]
        lay = fitting[0] if fitting else min(lays, key=lambda L: L["gpus"])
    if lay["gpus"] > gpus:
        out["errors"].append(f"does not fit: one run needs {lay['gpus']} H200 "
                             f"({math.ceil(lay['gpus'] / plat['gpus_per_node'])} node(s), {lay['mem_gib']:.0f} GiB each), only {gpus} available")
    if lay["mem_gib"] > usable:
        out["errors"].append(f"does not fit in memory: {lay['mem_gib']:.0f} GiB per GPU > {usable} GiB")

    frac = step_fraction(data, scheme, model, end_myr)
    steps = cell["steps"] * frac
    wall_h = steps * lay["s_per_step"] / 3600.0
    gpu_h = wall_h * lay["gpus"]

    # how many runs at once
    slots = max(gpus // lay["gpus"], 0)
    pack = 1
    pf = meta["packing"]["factor"].get(str(res), {})
    eff, wall_h_packed = 1.0, wall_h
    if lay["gpus"] == 1 and runs > 1:
        # several small runs per GPU: the measured k with the best batch speed-up that fits
        fits = [(f, int(k)) for k, f in pf.items() if int(k) * lay["mem_gib"] <= 0.9 * usable]
        if fits:
            eff, pack = max(fits)
            slots *= pack
            wall_h_packed = wall_h * pack / eff  # each run is slower, the batch is faster
    run_wall = wall_h if pack == 1 else wall_h_packed
    batch_gpu_h = runs * gpu_h / eff

    # Every slot (GPU group) works through its share of the runs back to back.
    # HoreKa: that chain is cut into <= max_job_h jobs (a run longer than that is
    # split into restart legs); every new job waits in the queue again.
    per_slot = math.ceil(runs / max(slots, 1))
    gpn = plat["gpus_per_node"]
    slots_per_job = (gpn // lay["gpus"]) * pack if lay["gpus"] <= gpn else 1
    if plat["max_job_h"]:
        oh = plat["restart_overhead_h"]
        limit = plat["max_job_h"] - oh
        legs = max(1, math.ceil(run_wall / limit))
        if legs == 1:
            seq = min(max(int(limit // run_wall), 1), per_slot)  # runs one after another in a job
            waves = math.ceil(per_slot / seq)
            job_h = seq * run_wall + oh
            runs_per_job = min(slots_per_job * seq, runs)
            jobs = math.ceil(runs / runs_per_job)
            best_h = per_slot * run_wall + waves * oh
        else:
            waves = per_slot * legs
            job_h = run_wall / legs + oh
            runs_per_job = slots_per_job / legs  # fraction of a run per job
            jobs = runs * legs
            best_h = per_slot * (run_wall + legs * oh)
        wmin, wmax = plat["queue_wait_days"]
        queue_h = (best_h + waves * 24 * wmin, best_h + waves * 24 * wmax)
    else:
        legs, runs_per_job, jobs, job_h, waves = 1, None, None, None, None
        best_h = per_slot * run_wall
        queue_h = (best_h, best_h)

    out.update({
        "cell": cell, "layout": lay, "steps": steps, "step_fraction": frac,
        "run_wall_h": run_wall, "run_gpu_h": gpu_h, "gpus_per_run": lay["gpus"],
        "runs_at_once": slots, "runs_per_gpu": pack, "batch_gpu_h": batch_gpu_h,
        "best_wall_h": best_h, "queue_wall_h": queue_h, "legs_per_run": legs,
        "runs_per_job": runs_per_job, "jobs": jobs, "job_h": job_h, "job_waves": waves,
        "gpu_h_per_myr": gpu_h / max(end_myr, 1e-9),
        "frames_tb": runs * cell["frames_gb"] / 1000.0,
        "ckpts_tb": runs * 60 * cell["ckpt_gb"] / 1000.0,
    })
    out["prov"] = {"steps": cell["steps_prov"], "s/step": lay["prov"]}
    if abs(end_myr - 75.0) > 1e-6:
        out["prov"]["end-time scaling"] = "EXTRAPOLATED"
    if pack > 1:
        out["prov"]["runs per GPU"] = meta["packing"]["prov"]
    if lay.get("mem_approx"):
        out["warnings"].append("memory per GPU is approximate (scaled from another size)")
    status = cell.get("status")
    if status == "fails":
        out["errors"].append("NOT USABLE: this scheme/model combination crashed in testing - the numbers assume it worked")
    if status == "never_validated":
        out["warnings"].append("NEVER VALIDATED: this scheme/model combination has not been run to 75 Myr")
    elif status == "never_run":
        out["warnings"].append("NEVER RUN: no run of this combination exists; all numbers are extrapolated")
    elif status == "not_recommended":
        out["warnings"].append("NOT RECOMMENDED at this resolution")
    if cell.get("pending"):
        out["warnings"].append(f"measurement pending: {cell['pending']}")
    if cell.get("note"):
        out["warnings"].append(cell["note"])
    if model == "B" and end_myr < 75:
        out["warnings"].append(meta["steps_profile"]["caveat"])
    return out


def fmt_h(h):
    if h is None:
        return "-"
    if h < 1 / 60:
        return f"{h * 3600:.0f} s"
    if h < 1:
        return f"{h * 60:.0f} min"
    if h < 48:
        return f"{h:.1f} h"
    return f"{h / 24:.1f} d"


def print_estimate(r, a):
    nodes = f" = {a.nodes} node(s)" if a.nodes else ""
    head = f"{a.runs} x {a.scheme.upper()} model {a.model.upper()} {a.res}^3 to {a.end:g} Myr on {a.gpus} H200{nodes} ({a.platform})"
    print(head)
    for e in r["errors"]:
        print(f"  ERROR: {e}")
    if "run_wall_h" not in r:
        return
    L = r["layout"]
    if r["errors"]:
        print(f"  (a run needs {L['gpus']} GPU(s) and {fmt_h(r['run_wall_h'])}, {r['run_gpu_h']:.1f} GPU-h)")
        for w in r["warnings"]:
            print(f"  note: {w}")
        return
    print(f"  per run   : {L['gpus']} GPU(s) for one simulation, {r['steps']:,.0f} steps x {L['s_per_step']:g} s/step"
          f" = {fmt_h(r['run_wall_h'])} wall, {r['run_gpu_h']:.2f} GPU-h ({r['gpu_h_per_myr']:.3g} GPU-h/Myr)")
    print(f"  batch     : {r['batch_gpu_h']:,.1f} GPU-h; {r['runs_at_once']} run(s) at once"
          + (f" ({r['runs_per_gpu']} per GPU)" if r["runs_per_gpu"] > 1 else ""))
    print(f"  wall      : best case {fmt_h(r['best_wall_h'])}; with queue waits "
          f"{fmt_h(r['queue_wall_h'][0])} - {fmt_h(r['queue_wall_h'][1])}")
    if r["jobs"] is not None:
        rpj = r["runs_per_job"]
        rpj = f"{rpj:g} run(s) per job" if rpj >= 1 else f"1 run = {r['legs_per_run']} restart legs"
        print(f"  jobs      : {r['jobs']} x <=48 h jobs ({rpj}, ~{fmt_h(r['job_h'])} each), "
              f"{r['job_waves']} queue wait(s) in a row")
    print(f"  storage   : frames {r['frames_tb']:.3g} TB; +all 60 checkpoints {r['ckpts_tb']:.3g} TB")
    print("  provenance: " + ", ".join(f"{k} {v}" for k, v in r["prov"].items()))
    for w in r["warnings"]:
        print(f"  note: {w}")


def table_markdown(data):
    lines = [f"# {data['meta']['title']}", "",
             f"Generated from `cgols_cost_table.json` (updated {data['meta']['updated']}) by "
             "`python cgols_cost_calc.py build`; do not edit by hand.", "",
             "One run, box N²×2N, to 75 Myr, H200. M = measured full run, B = benchmarked, "
             "E = extrapolated (flag of steps / of s/step). Wall and GPU-h include compile and I/O.", "",
             "| scheme | model | N | GPUs | steps | s/step | wall | GPU-h | GPU-h/Myr | GiB/GPU | frames GB | ckpt GB | flags | status / note | source |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in data["cells"].items():
        s, m, n = key.split("|")
        for L in sorted(c["layouts"], key=lambda L: L["gpus"]):
            wall = c["steps"] * L["s_per_step"] / 3600
            flags = f"{c['steps_prov'][0]}/{L['prov'][0]}"
            st = c.get("status", "")
            note = "; ".join(x for x in (st.replace("_", " "), c.get("pending") and f"pending: {c['pending']}") if x)
            mem = f"{'~' if L.get('mem_approx') else ''}{L['mem_gib']:g}"
            lines.append(f"| {s} | {m} | {n} | {L['gpus']} | {c['steps']:,} | {L['s_per_step']:g} | {fmt_h(wall)} | "
                         f"{wall * L['gpus']:,.2f} | {wall * L['gpus'] / 75:.3g} | {mem} | {c['frames_gb']:g} | "
                         f"{c['ckpt_gb']:g} | {flags} | {note} | {L['source']} |")
    return "\n".join(lines) + "\n"


def build(data):
    MD.write_text(table_markdown(data))
    html = HTML.read_text()
    blob = json.dumps(data, separators=(",", ":"))
    new, n = re.subn(r"(/\*COST_DATA_BEGIN\*/).*?(/\*COST_DATA_END\*/)",
                     lambda m: m.group(1) + blob + m.group(2), html, flags=re.S)
    if n != 1:
        raise SystemExit("HTML markers /*COST_DATA_BEGIN*/ ... /*COST_DATA_END*/ not found exactly once")
    HTML.write_text(new)
    print(f"wrote {MD.name} and embedded {len(blob):,} bytes of JSON in {HTML.name}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate", help="cost of a batch of runs")
    e.add_argument("-s", "--scheme", required=True, choices=["fd", "fv", "FD", "FV"])
    e.add_argument("-m", "--model", required=True, choices=list("abcABC"))
    e.add_argument("-r", "--res", type=int, required=True, choices=RESOLUTIONS)
    e.add_argument("-n", "--runs", type=int, default=1)
    e.add_argument("-g", "--gpus", type=int, default=None, help="H200s available in total")
    e.add_argument("-N", "--nodes", type=int, default=None,
                   help="nodes available instead of --gpus (4 H200 each on HoreKa, 8 on compgpu12)")
    e.add_argument("--gpus-per-run", type=int, default=None,
                   help="H200s ONE simulation is split across (domain decomposition); default = the "
                        "cheapest measured layout that fits. Only measured layouts exist")
    e.add_argument("--platform", default="horeka", choices=["horeka", "compgpu12"])
    e.add_argument("--end", type=float, default=75.0, help="end time in Myr")
    e.add_argument("--json", action="store_true", help="machine-readable output")
    sub.add_parser("table", help="markdown table to stdout")
    sub.add_parser("build", help="write COST_TABLE.md and embed the JSON in the HTML")
    a = p.parse_args()
    data = load()
    if a.cmd == "table":
        print(table_markdown(data))
    elif a.cmd == "build":
        build(data)
    else:
        gpn = data["meta"]["platforms"][a.platform]["gpus_per_node"]
        a.gpus = a.nodes * gpn if a.nodes else (a.gpus or gpn)
        r = estimate(data, a.scheme, a.model, a.res, a.runs, a.gpus, a.platform, a.end, a.gpus_per_run)
        if a.json:
            r.pop("cell", None)
            print(json.dumps(r, indent=1, default=str))
        else:
            print_estimate(r, a)


if __name__ == "__main__":
    main()
