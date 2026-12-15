"""CGOLS run-cost calculator (command line) and table builder.

One data file, cgols_cost_table.json, feeds everything:

    python cgols_cost_calc.py estimate --scheme fv --model b --res 512 --runs 100 --nodes 8
    python cgols_cost_calc.py estimate -s fd -m a -r 1024 -n 10 -g 16 --platform compgpu12 --end 40
    python cgols_cost_calc.py compare -s fd fv -m b -r 256 512 --platform horeka horeka_b200 -n 100 -N 8
    python cgols_cost_calc.py estimate -s fd -m c --clusters 1000 -r 2048 --platform horeka_b200 -N 8
    python cgols_cost_calc.py table           # markdown table of all cells to stdout
    python cgols_cost_calc.py build           # write COST_TABLE.md + embed the JSON in the HTML
    python cgols_cost_calc.py record LOG... --tag _B2048 --model b --gpu-type H200 --env "CGOLS_..." --job 134333
    python cgols_cost_calc.py ingest [--apply]   # fold incoming/*.json into the table (dry run by default)

New measurements never go into cgols_cost_table.json by hand: `record` parses a run's own
logs into incoming/<date>_<tag>_<job>.json, `ingest` shows what would change and, with
--apply, updates the table, rebuilds the page and moves the record to incoming/ingested/.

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
ARTIFACT = HERE / "cgols_cost_artifact.html"  # the claude.ai artifact page (same data, simpler view)
MD = HERE / "COST_TABLE.md"
INCOMING = HERE / "incoming"
RESOLUTIONS = (128, 256, 512, 1024, 2048)
T_END_CODE = 7.670341  # 75 Myr in code units
PROV_RANK = {"MEASURED": 0, "BENCHMARKED": 1, "EXTRAPOLATED": 2}


def load():
    return json.loads(TABLE.read_text())


CHEM_SOLVERS = ("kernel", "hybrid", "emulator")  # CGOLS_CHEM_SOLVER; kernel = the per-cell KROME kernel (default)


def model_id(model, clusters=None, chem_solver=None):
    """Model C cells are split by cluster count: C / Ccool = 16 clusters, other counts get the suffix n<count>
    (Cn1000, Ccooln128). Chemistry cells are split by reaction solver: Bchem = kernel, Bchem_hybrid, Bchem_emulator."""
    if model.endswith("chem") and chem_solver and chem_solver != "kernel":
        return f"{model}_{chem_solver}"
    return model if not clusters or int(clusters) == 16 else f"{model}n{int(clusters)}"


def split_model(m):
    """'Ccooln128' -> ('Ccool', 128); 'C' -> ('C', 16); 'Bchem' -> ('Bchem', None)."""
    mm = re.fullmatch(r"(Ccool|C)(?:n(\d+))?", m)
    return (mm.group(1), int(mm.group(2) or 16)) if mm else (m, None)


def step_fraction(data, scheme, model, end_myr):
    prof = data["meta"]["steps_profile"]
    key = f"{scheme}-{split_model(model)[0].split('_')[0]}"  # cluster count / chemistry solver: same step profile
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
    scheme = scheme.upper()
    model = model[0].upper() + model[1:].lower()  # b -> B, bchem -> Bchem, ccooln128 -> Ccooln128, bchem_hybrid
    meta = data["meta"]
    out = {"errors": [], "warnings": [], "prov": {}}
    cell = data["cells"].get(f"{scheme}|{model}|{res}")
    if cell is None:
        out["errors"].append(f"no data for {scheme} model {model} at {res}^3")
        return out
    plat = meta["platforms"][platform]
    usable, gt = plat["usable_gib"], plat["gpu_type"]

    # layout: the requested GPUs per run, else the cheapest (GPU-h) layout that fits in `gpus`
    lays = sorted((L for L in cell["layouts"] if L.get("gpu_type", "H200") == gt),
                  key=lambda L: L["gpus"] * L["s_per_step"])
    if not lays:
        out["errors"].append(f"not measured on {gt} yet for {scheme} model {model} at {res}^3")
        return out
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
        out["errors"].append(f"does not fit: one run needs {lay['gpus']} {gt} "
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
    pf = meta["packing"]["factor"].get(str(res), {}) if meta["packing"].get("gpu_type", "H200") == gt else {}
    eff, wall_h_packed = 1.0, wall_h
    if lay["gpus"] == 1 and runs > slots and "chem" not in model:
        # more runs than GPUs: pack several small runs per GPU (the measured k with the best
        # batch speed-up that fits); hydro only - measured for hydro runs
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
    if h < 24:
        return f"{h:.1f} h"
    return f"{h:.0f} h ({h / 24:.1f} d)"


def print_estimate(r, a):
    nodes = f" = {a.nodes} node(s)" if a.nodes else ""
    gt = load()["meta"]["platforms"][a.platform]["gpu_type"]
    base, ncl = split_model(a.model[0].upper() + a.model[1:].lower())
    base, _, solver = base.partition("_")
    mod = {"bchem": f"B + chemistry (KROME network instead of the KI02 curve, {solver or 'kernel'} reaction solver)",
           "ccool": "C + KI02 cooling"}.get(base.lower(), base.upper()) + (f", {ncl} clusters" if ncl else "")
    head = f"{a.runs} x {a.scheme.upper()} model {mod} {a.res}^3 to {a.end:g} Myr on {a.gpus} {gt}{nodes} ({a.platform})"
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


def compare(data, a):
    """Every combination of the given schemes/models/resolutions/platforms, one row each."""
    import itertools
    rows = []
    ids = [model_id(m, a.clusters) if m.lower().startswith("c") else model_id("Bchem", chem_solver=a.chem_solver)
           if m.lower() == "bchem" else m for m in a.model]
    for s, m, r, pl in itertools.product(a.scheme, ids, a.res, a.platform):
        P = data["meta"]["platforms"][pl]
        g = a.nodes * P["gpus_per_node"] if a.nodes else (a.gpus or P["gpus_per_node"])
        x = estimate(data, s, m, r, a.runs, g, pl, a.end)
        base, ncl = split_model(m[0].upper() + m[1:].lower())
        base, _, solver = base.partition("_")
        mod = {"bchem": "B+chem", "ccool": "C+cool"}.get(base.lower(), base.upper()) + (f" ({ncl} cl.)" if ncl else "") + (f" ({solver})" if solver else "")
        head = f"| {s.upper()} {mod} {r}³ | {g} {P['gpu_type']} ({pl}) |"
        if x["errors"] or "run_wall_h" not in x:
            rows.append((float("inf"), head + f" {'; '.join(x['errors'])} | | | | | |"))
            continue
        q = x["queue_wall_h"]
        flag = max(x["prov"].values(), key=lambda v: PROV_RANK[v])
        rows.append((x["batch_gpu_h"], head + f" {x['gpus_per_run']} | {fmt_h(x['run_wall_h'])} · {x['run_gpu_h']:.3g} | "
                     f"{x['batch_gpu_h']:,.1f} | {fmt_h(x['best_wall_h'])} | {fmt_h(q[0])}–{fmt_h(q[1])} | {flag} |"))
    if a.sort:
        rows.sort(key=lambda t: t[0])
    print(f"{a.runs} run(s) each, to {a.end:g} Myr")
    print("| setup | hardware | GPUs/run | per run: wall · GPU-h | batch GPU-h | best wall | with queue | worst flag |")
    print("|---|---|---|---|---|---|---|---|")
    for _, row in rows:
        print(row)


def table_markdown(data):
    lines = [f"# {data['meta']['title']}", "",
             f"Generated from `cgols_cost_table.json` (updated {data['meta']['updated']}) by "
             "`python cgols_cost_calc.py build`; do not edit by hand.", "",
             "One run, box N²×2N, to 75 Myr. M = measured full run, B = benchmarked, "
             "E = extrapolated (flag of steps / of s/step). Wall and GPU-h include compile and I/O.", "",
             "| scheme | model | clusters | N | GPU | GPUs | steps | s/step | wall | GPU-h | GPU-h/Myr | GiB/GPU | frames GB | ckpt GB | flags | status / note | source |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for key, c in data["cells"].items():
        s, m, n = key.split("|")
        for L in sorted(c["layouts"], key=lambda L: (L.get("gpu_type", "H200"), L["gpus"])):
            wall = c["steps"] * L["s_per_step"] / 3600
            flags = f"{c['steps_prov'][0]}/{L['prov'][0]}"
            st = c.get("status", "")
            note = "; ".join(x for x in (st.replace("_", " "), c.get("pending") and f"pending: {c['pending']}") if x)
            mem = f"{'~' if L.get('mem_approx') else ''}{L['mem_gib']:g}"
            lines.append(f"| {s} | {split_model(m)[0]} | {c.get('clusters', '')} | {n} | {L.get('gpu_type', 'H200')} | {L['gpus']} | {c['steps']:,} | {L['s_per_step']:g} | {fmt_h(wall)} | "
                         f"{wall * L['gpus']:,.2f} | {wall * L['gpus'] / 75:.3g} | {mem} | {c['frames_gb']:g} | "
                         f"{c['ckpt_gb']:g} | {flags} | {note} | {L['source']} |")
    return "\n".join(lines) + "\n"


def check_monotone(data, quiet=False):
    """Warn when more GPUs give a LONGER wall time within one cell and GPU type: that means two layouts come
    from different configurations (e.g. old vs Pallas cooling) and must not sit in the same cell."""
    bad = []
    for key, c in data["cells"].items():
        by = {}
        for L in c["layouts"]:
            by.setdefault(L.get("gpu_type", "H200"), []).append(L)
        for g, lays in by.items():
            lays = sorted(lays, key=lambda L: L["gpus"])
            for a, b in zip(lays, lays[1:]):
                if b["gpus"] > a["gpus"] and b["s_per_step"] > a["s_per_step"] * 1.02:
                    bad.append(f"{key} {g}: {a['gpus']} GPU {a['s_per_step']:g} s/step [{a['prov']}] but "
                               f"{b['gpus']} GPU {b['s_per_step']:g} s/step [{b['prov']}]")
    if not quiet:
        for line in bad:
            print("WARNING more GPUs but slower:", line)
    return bad


def held_records(data):
    """incoming/ records that are NOT in the table, with the reason, for the page's 'Waiting for review' list."""
    import copy
    out = []
    for f in sorted(INCOMING.glob("*.json")):
        rec = json.loads(f.read_text())
        rec["_file"] = f"incoming/{f.name}"
        text, _ = _ingest_one(copy.deepcopy(data), rec)
        if rec["status"] in ("crashed", "partial"):
            why = f"{rec['status']} run: stopped at {rec.get('t_end_myr')} Myr"
        elif rec["status"] == "bench":
            why = "short benchmark" + ("; s/step includes compilation" if rec.get("s_per_step_includes_compile", True) else "")
        elif text.startswith("SKIP"):
            why = text.split(": ", 1)[-1]
        elif text.startswith("KEEP"):
            why = "differs from the table's value: " + text.split("layout (", 1)[-1].rstrip(")")
        else:
            why = "waiting for review"
        env = rec.get("env", {})
        ncl = int(env.get("CGOLS_NUM_CLUSTERS", "16")) if rec["model"] == "C" else None
        model = rec["model"] + ("chem" if rec["config"].get("chemistry") else "cool" if ncl and env.get("CGOLS_COOLING") == "1" else "")
        out.append({"tag": rec["tag"], "scheme": rec["scheme"], "model": model_id(model, ncl, env.get("CGOLS_CHEM_SOLVER")), "clusters": ncl,
                    "res": rec["res"], "gpu_type": rec["gpu_type"], "gpus": rec["gpus"], "status": rec["status"],
                    "s_per_step": rec["s_per_step"], "steps": rec["steps"], "t_end_myr": rec.get("t_end_myr"),
                    "jobs": rec.get("job_ids") or [], "why": why, "notes": (rec.get("notes") or "")[:300]})
    return out


def derive_ccool(data):
    """Recompute the EXTRAPOLATED C + cooling layouts from the CURRENT model C cells of the same cluster count, so they
    follow when a model C value becomes measured. C x the C+cooling / C ratios measured at 512^3:
    - per step: a cooled and an uncooled 512^3 run on the same GPU type and count, both MEASURED (any cluster counts:
      with the local kernel the count does not change the cost);
    - steps: the pair with the same cluster count if both step counts are measured, else the 16-cluster pair.
    Measured/benchmarked layouts stay; a missing C + cooling cell is created where the uncooled cell's steps are measured."""
    C = data["cells"]
    gt = lambda L: L.get("gpu_type", "H200")

    def at_res(base, res):  # {clusters: (key, cell)} of the FD cells of one base model at one resolution
        out = {}
        for k, c in C.items():
            s, m, r = k.split("|")
            b, n = split_model(m)
            if s == "FD" and b == base and r == str(res):
                out[n] = (k, c)
        return out

    cool5, hot5 = at_res("Ccool", 512), at_res("C", 512)
    rp = None
    for n_c, (_, cc) in sorted(cool5.items()):
        for n_h, (_, hc) in sorted(hot5.items()):
            for L in cc["layouts"]:
                M = next((H for H in hc["layouts"] if L["prov"] == H["prov"] == "MEASURED"
                          and gt(H) == gt(L) and H["gpus"] == L["gpus"]), None)
                if M and rp is None:
                    rp = (L["s_per_step"] / M["s_per_step"], f"{n_c} vs {n_h} clusters, {L['gpus']} x {gt(L)}")
    if rp is None:
        return
    rp, rp_src = rp

    def steps_ratio(n):
        for nn in (n, 16):
            if nn in cool5 and nn in hot5 and cool5[nn][1]["steps_prov"] == hot5[nn][1]["steps_prov"] == "MEASURED":
                return cool5[nn][1]["steps"] / hot5[nn][1]["steps"], nn
        return None, None

    for res in RESOLUTIONS:
        for n, (_, hc) in sorted(at_res("C", res).items()):
            k = f"FD|{model_id('Ccool', n)}|{res}"
            cell = C.get(k)
            if cell is None:
                if hc["steps_prov"] != "MEASURED":
                    continue
                cell = C[k] = {"steps": hc["steps"], "steps_prov": "EXTRAPOLATED", "frames_gb": hc["frames_gb"],
                               "ckpt_gb": hc["ckpt_gb"], "clusters": n, "cluster_kernel": hc.get("cluster_kernel"),
                               "layouts": []}
            keep = [L for L in cell["layouts"] if L["prov"] != "EXTRAPOLATED"]
            have = {(L["gpus"], gt(L)) for L in keep}
            cell["layouts"] = keep + [
                {"gpus": L["gpus"], "gpu_type": gt(L), "s_per_step": round(L["s_per_step"] * rp, 4),
                 "mem_gib": L["mem_gib"], "mem_approx": True, "prov": "EXTRAPOLATED",
                 "source": f"model C ({n} clusters) at {res}^3 ({L['prov'].lower()}, {L['gpus']} x {gt(L)}, "
                           f"{L['s_per_step']} s/step) x the C+cooling / C per-step ratio measured at 512^3 ({rp:.3f}; {rp_src})"}
                for L in hc["layouts"] if (L["gpus"], gt(L)) not in have]
            if cell["steps_prov"] != "MEASURED":
                rs, nn = steps_ratio(n)
                if rs:
                    cell["steps"] = round(hc["steps"] * rs)
                cell["note"] = (f"{n} clusters; no C + cooling run at {res}^3: model C with {n} clusters at this resolution x "
                                f"the C+cooling / C ratios measured at 512^3 (steps {rs:.3f} from the {nn}-cluster runs, "
                                f"per step {rp:.3f}: Pallas cooling costs ~nothing)")


# H200 time per step / B200 time per step, used to fill the GPU type a setup was not run on (EXTRAPOLATED).
# Hydro: measured 1.53 (B256, 1 GPU), 1.63-1.68 (C1024 / B2048 / C2048); 1.5 = the pessimistic round value (Benedict,
# 2026-12-15). Chemistry: the KROME kernel is fp64-compute bound, measured 1.2 (H200 frames 56->58 of _chem256fuv_v3,
# 4.89 s/step, vs B200 test leg _hyb_K56, ~4.08 s/step without compile, same 296 steps 70 -> 72.5 Myr); used for every
# chemistry solver (hybrid / emulator not measured on H200).
GPU_RATIO = {"hydro": 1.5, "chem": 1.2}


def derive_gpu_types(data):
    """Give every setup both an H200 and a B200 value: each H200 layout without a B200 layout of the same GPU count gets
    one (s/step / ratio) and vice versa (s/step x ratio), flagged EXTRAPOLATED and marked derived="gpu" so the next
    build recomputes them. Layouts whose memory does not fit the other GPU are not converted."""
    plat = {p["gpu_type"]: p["usable_gib"] for p in data["meta"]["platforms"].values()}
    pair = {"H200": "B200", "B200": "H200"}
    for key, cell in data["cells"].items():
        cell["layouts"] = [L for L in cell["layouts"] if L.get("derived") != "gpu"]
        kind = "chem" if "chem" in key.split("|")[1] else "hydro"
        r = GPU_RATIO[kind]
        have = {(L["gpus"], L.get("gpu_type", "H200")) for L in cell["layouts"]}
        new = []
        for L in cell["layouts"]:
            src = L.get("gpu_type", "H200")
            dst = pair.get(src)
            if not dst or (L["gpus"], dst) in have or L["mem_gib"] > plat.get(dst, 0):
                continue
            sps = L["s_per_step"] / r if dst == "B200" else L["s_per_step"] * r
            why = ("hydro: measured 1.53-1.68, 1.5 taken as the pessimistic value" if kind == "hydro" else
                   "chemistry: measured for the KROME kernel at 70-72.5 Myr at 256^3 (fp64-bound, gains less than hydro)")
            new.append({"gpus": L["gpus"], "gpu_type": dst, "s_per_step": round(sps, 5), "mem_gib": L["mem_gib"],
                        "mem_approx": True, "prov": "EXTRAPOLATED", "derived": "gpu",
                        "source": f"{src} {L['prov'].lower()} ({L['gpus']} x {src}, {L['s_per_step']} s/step) "
                                  f"{'/' if dst == 'B200' else 'x'} {r} = the H200/B200 time-per-step ratio ({why})"})
            have.add((L["gpus"], dst))
        cell["layouts"] += new


def build(data):
    for cell in data["cells"].values():  # derived GPU layouts are rebuilt below; C + cooling derives from real ones
        cell["layouts"] = [L for L in cell["layouts"] if L.get("derived") != "gpu"]
    derive_ccool(data)
    derive_gpu_types(data)
    check_monotone(data)
    TABLE.write_text(json.dumps(data, indent=1) + "\n")
    MD.write_text(table_markdown(data))
    blob = json.dumps(dict(data, held=held_records(data)), separators=(",", ":"))
    for page in (HTML, ARTIFACT):
        html = page.read_text()
        new, n = re.subn(r"(/\*COST_DATA_BEGIN\*/).*?(/\*COST_DATA_END\*/)",
                         lambda m: m.group(1) + blob + m.group(2), html, flags=re.S)
        if n != 1:
            raise SystemExit(f"markers /*COST_DATA_BEGIN*/ ... /*COST_DATA_END*/ not found exactly once in {page.name}")
        page.write_text(new)
    print(f"wrote {MD.name} and embedded {len(blob):,} bytes of JSON in {HTML.name} and {ARTIFACT.name}"
          " (republish the artifact page to update https://claude.ai/... - see the cgols-cost-record skill)")


def _parse_env(env):
    kv = dict(re.findall(r"(CGOLS_[A-Z0-9_]+)=(\S+)", env or ""))
    return {k: v.strip("'\"") for k, v in kv.items()}


def record(a):
    """Parse a finished run's console/job logs (+ diag log) into incoming/<date>_<tag>_<job>.json."""
    env = _parse_env(a.env)
    ti = 0.0
    gpus = split = res = crash_t = None
    mem = []
    fv = cooling = False
    nodes, parts, rank_elapsed = set(), set(), []
    for path in a.logs:
        for line in open(path, errors="replace"):
            if m := re.search(r"time_integration wall time: ([0-9.]+) s .*on (\d+) GPU\(s\), split (\([^)]*\))", line):
                ti += float(m.group(1)); gpus = int(m.group(2)); split = m.group(3)
            elif m := re.search(r"Rendering in (\d+) x \d+ x \d+ dimensions", line):
                res = int(m.group(1))
            elif m := re.search(r"^Total size: ([0-9.]+) MB", line):
                mem.append(float(m.group(1)))  # the printer says MB but means MiB
            elif "VL2 scheme" in line:
                fv = True
            elif line.startswith("Radiative cooling ON"):
                cooling = True
            elif m := re.search(r"stopped at t = ([0-9.eE+-]+), before t_end", line):
                crash_t = float(m.group(1))
            elif m := re.search(r"Running on node: (\S+) \(([^)]+)\)", line):
                nodes.add(m.group(1)); parts.add(m.group(2))
            elif m := re.search(r"Time elapsed: ([0-9.]+) seconds", line):
                rank_elapsed.append(float(m.group(1)))  # one line per process (rank)
    if gpus is None:
        raise SystemExit("no 'time_integration wall time' line in the logs - is the run finished?")
    ti += a.extra_ti_s
    scheme = "FV" if fv else "FD"
    if env.get("CGOLS_SOLVER", scheme.lower()).upper() != scheme:
        raise SystemExit(f"--env says CGOLS_SOLVER={env['CGOLS_SOLVER']} but the log shows {scheme}")
    model = a.model.upper()
    # A chemistry run is model B with the KROME network in place of the KI02 curve: no cooling-curve line.
    if env.get("CGOLS_CHEMISTRY") == "1":
        if model != "B" and not a.force:
            raise SystemExit(f"a chemistry run (CGOLS_CHEMISTRY=1) is model B with the KROME network, not {model} (--force to override)")
    elif cooling != (model == "B") and not a.force:
        raise SystemExit(f"model {model} but the log says radiative cooling {'ON' if cooling else 'OFF'} (--force to override)")

    bench = int(env.get("CGOLS_BENCH_STEPS", "0") or 0)
    ts = []
    diag = Path(a.diag) if a.diag else Path(a.logs[0]).resolve().parents[0] / f"cgols_diag_{a.tag.lstrip('_')}.log"
    if not bench and diag.exists():
        last = -1.0
        for line in open(diag, errors="replace"):
            if m := re.search(r"\[diag\] t=([0-9.eE+-]+)", line):
                t = float(m.group(1))
                if t > last:  # drop steps repeated after a restart
                    ts.append(t); last = t
    steps = bench or len(ts)
    if not steps:
        raise SystemExit(f"no step count: give --diag (looked for {diag}) or CGOLS_BENCH_STEPS in --env")
    t_end = (ts[-1] if ts else None)
    if a.status:
        status = a.status
    elif bench:
        status = "bench"
    elif crash_t is not None:
        status = "crashed"
    else:
        status = "complete" if t_end and abs(t_end - T_END_CODE) < 1e-3 else "partial"
    gpn = {"H200": 4, "B200": 4, "H100": 4}.get(a.gpu_type, 4) if a.platform != "compgpu12" else 8
    rec = {
        "tag": a.tag, "scheme": scheme, "model": model, "res": res, "status": status,
        "gpu_type": a.gpu_type, "platform": a.platform,
        "partition": a.partition or (sorted(parts)[0] if parts else None),
        "job_ids": a.job or [], "code_commit": a.commit,
        "gpus": gpus, "nodes": len(nodes) if nodes else math.ceil(gpus / gpn), "split": split,
        "env": env, "config": {
            "precision": "fp64" if env.get("CGOLS_X64") == "1" else "fp32",
            "cooling_pallas": env.get("CGOLS_COOLING_PALLAS") == "1" if model == "B" else None,
            "feedback": env.get("CGOLS_FEEDBACK", "clusters" if model == "C" else "central"),
            "riemann": env.get("CGOLS_RIEMANN"), "fv_fofc": env.get("CGOLS_FV_FOFC"),
            # non-equilibrium chemistry (KROME network; the hydro is the model's): the network file and the
            # radiation field (CGOLS_CHEM_FUV=1: a field per cell, the default of the chemistry runs)
            "chemistry": ({"network": Path(env.get("CGOLS_CHEM_NETWORK", "?")).name,
                           "field_per_cell": env.get("CGOLS_CHEM_FUV", "1") == "1",
                           "solver": env.get("CGOLS_CHEM_SOLVER", "kernel")}
                          if env.get("CGOLS_CHEMISTRY") == "1" else None)},
        "t_end_myr": round(t_end * 75 / T_END_CODE, 3) if t_end else None,
        "steps": steps, "time_integration_s": round(ti, 1),
        "time_integration_s_estimated_part": a.extra_ti_s or None,
        # a fixed-step benchmark is too short to amortise compilation: use the steady per-step time
        "s_per_step": round(max(rank_elapsed) / steps, 5) if bench and rank_elapsed else round(ti / steps, 5),
        # bench: the slowest rank's own timer = elapsed stepping time WITHOUT compilation (ranks run in lockstep)
        "bench_elapsed_s": round(max(rank_elapsed), 2) if bench and rank_elapsed else None,
        "s_per_step_includes_compile": not (bench and rank_elapsed),
        "mem_compiled_mib_per_gpu": max(mem) if mem else None,
        "mem_nvidia_smi_gib_peak": a.smi_gib,
        "ckpt_gb_each": a.ckpt_gb, "frames_gb_total": a.frames_gb,
        "sources": {"logs": [str(Path(p).resolve()) for p in a.logs],
                    "diag_log": str(diag.resolve()) if ts else None},
        "recorded": __import__("datetime").datetime.now().isoformat(timespec="seconds"),
        "notes": a.notes,
    }
    INCOMING.mkdir(exist_ok=True)
    jid = f"_job{a.job[0]}" if a.job else ""
    out = INCOMING / f"{rec['recorded'][:10]}_{a.tag.lstrip('_')}{jid}.json"
    if out.exists() and not a.force:
        raise SystemExit(f"{out} exists (--force to overwrite)")
    out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"wrote {out}")
    print(f"  {scheme} model {model} {res}^3, {status}, {gpus} x {a.gpu_type}, {steps:,} steps, "
          f"{rec['s_per_step']:g} s/step, {ti / 3600:.2f} h, mem {rec['mem_compiled_mib_per_gpu']} MiB/GPU")


def _ingest_one(data, rec):
    """Return (action text, function applying it or None)."""
    chem = rec["config"].get("chemistry")
    # chemistry runs (KROME network, float64) are their own model: "<model>chem", e.g. Bchem = model B with the
    # KROME network in place of the KI02 cooling curve
    # model C with radiative cooling is its own model "Ccool" (KI02 + Pallas cooling, as model B)
    # model C cells are split by cluster count (C = 16; Cn1000, Ccooln128, ...)
    env = rec.get("env", {})
    ccool = rec["model"] == "C" and env.get("CGOLS_COOLING") == "1"
    ncl = int(env.get("CGOLS_NUM_CLUSTERS", "16")) if rec["model"] == "C" else None
    chem_solver = env.get("CGOLS_CHEM_SOLVER", "kernel") if chem else None  # chemistry cells are split by reaction solver
    if chem and chem_solver not in CHEM_SOLVERS:
        return f"SKIP {rec['tag']}: unknown chemistry solver {chem_solver}", None
    key = f"{rec['scheme']}|{model_id(rec['model'] + ('chem' if chem else 'cool' if ccool else ''), ncl, chem_solver)}|{rec['res']}"
    cell = data["cells"].get(key)
    tag = f"{rec['tag']} ({rec['status']}, {rec['gpus']} x {rec['gpu_type']}, jobs {rec['job_ids'] or '-'})"
    if rec["model"] == "C" and env.get("CGOLS_CLUSTER_PRESET", "default") not in ("default", "physical"):
        return f"SKIP {tag}: cluster preset {env['CGOLS_CLUSTER_PRESET']} (the table holds the physical model C)", None
    if ccool and (env.get("CGOLS_COOLING_CURVE", "ki02gf12") != "ki02gf12" or env.get("CGOLS_COOLING_PALLAS") != "1"):
        return (f"SKIP {tag}: model C with cooling but not KI02 + Pallas cooling (the table's convention, "
                "as for model B)"), None
    new_cell = None
    if cell is None and rec["model"] == "C" and rec["status"] == "complete":  # a new cluster count or C + cooling
        kern = env.get("CGOLS_CLUSTER_KERNEL", "full")
        new_cell = cell = {
            "steps": rec["steps"], "steps_prov": "MEASURED",
            "frames_gb": rec.get("frames_gb_total") or 0.0, "ckpt_gb": rec.get("ckpt_gb_each") or 0.0,
            "clusters": ncl, "cluster_kernel": kern,
            "note": f"{ncl} clusters, {kern} kernel" + (
                f", KI02 cooling + FUV heating (Pallas cooling, FUV source {env.get('CGOLS_FUV_CLUSTERS', 'default')})"
                if ccool else ""),
            "layouts": []}
    if cell is None and chem and rec["status"] == "complete":
        new_cell = cell = {
            "steps": rec["steps"], "steps_prov": "MEASURED",
            "frames_gb": rec.get("frames_gb_total") or 0.0, "ckpt_gb": rec.get("ckpt_gb_each") or 0.0,
            "chem_solver": chem_solver,
            "note": (f"model {rec['model']} with the KROME network in place of the KI02 curve ({chem.get('network')}, "
                     f"{'radiation field per cell' if chem.get('field_per_cell') else 'one radiation field'}), "
                     f"{chem_solver} reaction solver, {rec['config'].get('precision')}"),
            "layouts": []}
    if cell is None:
        return f"SKIP {tag}: no cell {key} in the table", None
    if rec["status"] in ("crashed", "partial"):
        return (f"REPORT ONLY {tag}: {rec['status']} at {rec['t_end_myr']} Myr after {rec['steps']:,} steps - "
                "decide by hand (e.g. status 'fails' or a note)"), None
    if rec["model"] == "B" and not chem and rec["config"].get("cooling_pallas") is False:
        return f"SKIP {tag}: model B without Pallas cooling (the table assumes CGOLS_COOLING_PALLAS=1)", None
    if rec["config"].get("precision") == "fp64" and not chem:
        return f"SKIP {tag}: fp64 run (the table is fp32)", None
    prov = "MEASURED" if rec["status"] == "complete" else "BENCHMARKED"
    mem = rec["mem_compiled_mib_per_gpu"] / 1024 if rec["mem_compiled_mib_per_gpu"] else rec["mem_nvidia_smi_gib_peak"]
    gt = rec["gpu_type"]
    new = {"gpus": rec["gpus"], "gpu_type": gt, "s_per_step": rec["s_per_step"],
           "mem_gib": round(mem, 1) if mem else None, "mem_approx": mem is None, "prov": prov,
           "source": f"{rec['tag']} {rec['platform']} jobs {rec['job_ids'] or '-'} ({rec['code_commit'] or '?'}), "
                     f"{rec['time_integration_s']:,} s / {rec['steps']:,} steps"
                     + (f" ({rec['time_integration_s_estimated_part']:,.0f} s of it ESTIMATED: legs that ended at the job time"
                        " limit print no wall time)" if rec.get("time_integration_s_estimated_part") else "")
                     + f"; record {rec['_file']}"}
    old = next((L for L in cell["layouts"] if L["gpus"] == rec["gpus"] and L.get("gpu_type", "H200") == gt), None)
    msgs = []
    if old is None:
        msgs.append(f"ADD layout {rec['gpus']} x {gt}: {rec['s_per_step']:g} s/step [{prov}]")
    elif PROV_RANK[prov] < PROV_RANK[old["prov"]]:
        msgs.append(f"REPLACE {rec['gpus']} x {gt}: {old['s_per_step']:g} [{old['prov']}] -> {rec['s_per_step']:g} [{prov}]")
    else:
        d = (rec["s_per_step"] / old["s_per_step"] - 1) * 100
        return (f"KEEP {tag}: {key} already has a {old['prov']} {rec['gpus']} x {gt} layout "
                f"({old['s_per_step']:g} s/step; this one {rec['s_per_step']:g}, {d:+.0f}%)"), None
    set_steps = prov == "MEASURED" and cell["steps_prov"] != "MEASURED"
    if set_steps:
        msgs.append(f"steps {cell['steps']:,} [{cell['steps_prov']}] -> {rec['steps']:,} [MEASURED]")
    if new["mem_gib"] is None:
        msgs.append("memory unknown - kept from the old layout" if old else "WARNING memory unknown")

    if new_cell is not None:
        msgs.insert(0, f"NEW CELL {key}")

    def apply():
        if new_cell is not None:
            data["cells"][key] = new_cell
        if old is not None:
            cell["layouts"].remove(old)
            if new["mem_gib"] is None:
                new["mem_gib"], new["mem_approx"] = old["mem_gib"], True
        if new["mem_gib"] is None:  # not recorded: same GPU count on another GPU type, else unknown (0)
            same = next((L for L in cell["layouts"] if L["gpus"] == new["gpus"] and L is not new), None)
            new["mem_gib"], new["mem_approx"] = (same["mem_gib"] if same else 0.0), True
        cell["layouts"].append(new)
        if old is not None and old.get("derived") != "gpu":
            cell["note"] = (cell.get("note", "") + f" | {rec['gpus']} x {gt} s/step now {prov} from "
                            f"{rec['tag']} ({rec['recorded'][:10]})").lstrip(" |")
        if set_steps:
            cell["steps"], cell["steps_prov"] = rec["steps"], "MEASURED"
        if rec.get("frames_gb_total"):
            cell["frames_gb"] = rec["frames_gb_total"]
        if rec.get("ckpt_gb_each"):
            cell["ckpt_gb"] = rec["ckpt_gb_each"]
        if prov == "MEASURED" and cell.get("status") in ("never_validated", "never_run"):
            cell.pop("status")
    return f"{key} <- {tag}: " + "; ".join(msgs), apply


def ingest_auto(files):
    """Apply only the records that need no judgement: a complete run (75 Myr) with an action (ADD / REPLACE /
    new chemistry or C+cooling cell), or a benchmark with the steady s/step (no compilation) that fills a GPU type
    the setup has no data for at all (BENCHMARKED) - and in both cases no 'more GPUs but slower' conflict.
    Everything else is held in incoming/ and listed on the page; a KEEP within 10 % is archived."""
    import copy
    data = load()
    base_bad = len(check_monotone(data, quiet=True))
    applied, held, kept = [], [], []
    for f in files:
        rec = json.loads(f.read_text())
        rec["_file"] = f"incoming/ingested/{f.name}"
        trial = copy.deepcopy(data)
        text, fn = _ingest_one(trial, rec)
        if fn is None:
            m = re.search(r"([+-]\d+)%\)$", text)
            if text.startswith("KEEP") and m and abs(int(m.group(1))) <= 10:
                kept.append((f, text))
            else:
                held.append((f, text + (" [held: differs by more than 10 % from the table's value]" if text.startswith("KEEP") else "")))
            continue
        gap_bench = False
        if rec["status"] == "bench" and rec.get("s_per_step_includes_compile") is False and "ADD layout" in text:
            cell = data["cells"].get(text.split(" <- ")[0])  # a benchmark may fill a GPU type with no data at all
            gap_bench = cell is not None and not any(L.get("gpu_type", "H200") == rec["gpu_type"] and L.get("derived") != "gpu"
                                                     for L in cell["layouts"])  # a GPU-type conversion is no data
        if rec["status"] != "complete" and not gap_bench:
            if rec["status"] != "bench":
                why = "not a complete 75 Myr run"
            elif rec.get("s_per_step_includes_compile") is not False:
                why = "benchmark whose s/step includes compilation (re-record it with the current parser)"
            elif "ADD layout" not in text:
                why = "benchmark that would replace existing data"
            else:
                why = "benchmark, and the setup already has data on this GPU type"
            held.append((f, text + f" [held: {why}]"))
            continue
        fn()
        if len(check_monotone(trial, quiet=True)) > base_bad:
            held.append((f, text + " [held: would make more GPUs slower than fewer - likely a different configuration]"))
            continue
        text, fn = _ingest_one(data, rec)
        fn()
        applied.append((f, text))
    for f, t in applied:
        print("  APPLIED", t)
    for f, t in kept:
        print("  NO CHANGE", t)
    for f, t in held:
        print("  HELD (needs Benedict)", t)
    before = ARTIFACT.read_text()
    if applied:
        data["meta"]["updated"] = __import__("datetime").date.today().isoformat()
        TABLE.write_text(json.dumps(data, indent=1) + "\n")
    (INCOMING / "ingested").mkdir(exist_ok=True)
    for f, _ in applied + kept:
        f.rename(INCOMING / "ingested" / f.name)
    build(data)  # always: the page also lists the held records
    changed = ARTIFACT.read_text() != before
    print(f"auto-ingest: {len(applied)} applied, {len(kept)} no change, {len(held)} held in incoming/ - "
          + ("ARTIFACT PAGE CHANGED: republish it (see the cgols-cost-record skill)" if changed else "artifact page unchanged"))


def ingest(a):
    files = sorted(INCOMING.glob("*.json"))
    if a.only:
        files = [f for f in files if json.loads(f.read_text())["tag"] in a.only]
    if not files:
        print("incoming/ is empty - nothing to ingest")
        return
    if a.auto:
        return ingest_auto(files)
    data = load()
    todo = []
    for f in files:
        rec = json.loads(f.read_text())
        rec["_file"] = f"incoming/ingested/{f.name}"
        text, fn = _ingest_one(data, rec)
        print(("  " if fn else "  ! ") + text)
        todo.append((f, fn))
    if not a.apply:
        print("dry run - re-run with --apply to update the table, rebuild the page and archive the records")
        return
    for f, fn in todo:
        if fn:
            fn()
    data["meta"]["updated"] = __import__("datetime").date.today().isoformat()
    TABLE.write_text(json.dumps(data, indent=1) + "\n")
    build(data)
    (INCOMING / "ingested").mkdir(exist_ok=True)
    for f, fn in todo:
        if fn or a.archive_all:
            f.rename(INCOMING / "ingested" / f.name)
    left = [f.name for f, fn in todo if not fn and not a.archive_all]
    if left:
        print("left in incoming/ (not applied; --archive-all to move them anyway):", ", ".join(left))


def rename_model(a):
    """Rename every cell <scheme>|OLD|<res> to <scheme>|NEW|<res> and the step-profile fallback <scheme>-OLD (to
    <scheme>-<NEW without "chem">). The measurements are not touched; the rename is logged in each cell's note."""
    data = load()
    keys = [k for k in data["cells"] if k.split("|")[1] == a.old]
    fallback = data["meta"].get("steps_profile", {}).get("fallback", {})
    fkeys = [k for k in fallback if k.split("-", 1)[1] == a.old]
    for k in keys:
        s, _, r = k.split("|")
        print(f"  cell {k} -> {s}|{a.new}|{r}")
    for k in fkeys:
        s = k.split("-", 1)[0]
        print(f"  step-profile fallback {k}: {fallback[k]} -> {s}-{a.new}: {s}-{a.new.replace('chem', '')}")
    if not keys and not fkeys:
        print(f"no cells of model {a.old}")
        return
    if not a.apply:
        print("dry run - re-run with --apply")
        return
    today = __import__("datetime").date.today().isoformat()
    for k in keys:
        s, _, r = k.split("|")
        cell = data["cells"].pop(k)
        if a.note_old:
            cell["note"] = cell.get("note", "").replace(a.note_old, a.note_new)
        cell["note"] = (cell.get("note", "") + f" | model renamed {a.old} -> {a.new} ({today})").lstrip(" |")
        data["cells"][f"{s}|{a.new}|{r}"] = cell
    for k in fkeys:
        s = k.split("-", 1)[0]
        fallback.pop(k)
        fallback[f"{s}-{a.new}"] = f"{s}-{a.new.replace('chem', '')}"
    data["meta"]["updated"] = today
    TABLE.write_text(json.dumps(data, indent=1) + "\n")
    build(data)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("estimate", help="cost of a batch of runs")
    e.add_argument("-s", "--scheme", required=True, choices=["fd", "fv", "FD", "FV"])
    e.add_argument("-m", "--model", required=True, choices=list("abcABC") + ["bchem", "Bchem", "ccool", "Ccool"],
                   help="A, B, C, Bchem (model B with the KROME network instead of the KI02 curve, fp64) or Ccool (model C + KI02 cooling)")
    e.add_argument("-r", "--res", type=int, required=True, choices=RESOLUTIONS)
    e.add_argument("--clusters", type=int, default=16, help="model C / Ccool: number of cluster complexes (16, 128, 1000, 8000 where measured)")
    e.add_argument("--chem-solver", default="kernel", choices=CHEM_SOLVERS, help="Bchem: reaction solver (CGOLS_CHEM_SOLVER)")
    e.add_argument("-n", "--runs", type=int, default=1)
    e.add_argument("-g", "--gpus", type=int, default=None, help="H200s available in total")
    e.add_argument("-N", "--nodes", type=int, default=None,
                   help="nodes available instead of --gpus (4 H200 each on HoreKa, 8 on compgpu12)")
    e.add_argument("--gpus-per-run", type=int, default=None,
                   help="H200s ONE simulation is split across (domain decomposition); default = the "
                        "cheapest measured layout that fits. Only measured layouts exist")
    e.add_argument("--platform", default="horeka", choices=["horeka", "horeka_b200", "horeka_h100", "compgpu12"])
    e.add_argument("--end", type=float, default=75.0, help="end time in Myr")
    e.add_argument("--json", action="store_true", help="machine-readable output")
    c = sub.add_parser("compare", help="side-by-side table of several setups (all combinations)")
    c.add_argument("-s", "--scheme", nargs="+", default=["fd"], choices=["fd", "fv", "FD", "FV"])
    c.add_argument("-m", "--model", nargs="+", default=["a"], choices=list("abcABC") + ["bchem", "Bchem", "ccool", "Ccool"])
    c.add_argument("-r", "--res", type=int, nargs="+", default=[512], choices=RESOLUTIONS)
    c.add_argument("--clusters", type=int, default=16, help="model C / Ccool: number of cluster complexes")
    c.add_argument("--chem-solver", default="kernel", choices=CHEM_SOLVERS, help="Bchem: reaction solver")
    c.add_argument("--platform", nargs="+", default=["horeka"], choices=["horeka", "horeka_b200", "horeka_h100", "compgpu12"])
    c.add_argument("-n", "--runs", type=int, default=1)
    c.add_argument("-g", "--gpus", type=int, default=None)
    c.add_argument("-N", "--nodes", type=int, default=None)
    c.add_argument("--end", type=float, default=75.0)
    c.add_argument("--sort", action="store_true", help="cheapest batch first")
    sub.add_parser("table", help="markdown table to stdout")
    sub.add_parser("build", help="write COST_TABLE.md and embed the JSON in the HTML")
    rc = sub.add_parser("record", help="parse a finished run's logs into incoming/*.json")
    rc.add_argument("logs", nargs="+", help="console log / Slurm .out of every leg, in order")
    rc.add_argument("--tag", required=True, help="CGOLS_RUN_TAG, e.g. _B2048")
    rc.add_argument("-m", "--model", required=True, choices=list("abcABC"))
    rc.add_argument("--gpu-type", required=True, choices=["H200", "B200", "H100"])
    rc.add_argument("--platform", required=True, choices=["horeka", "horeka_b200", "horeka_h100", "compgpu12"])
    rc.add_argument("--env", default="", help="the CGOLS_* settings of the run, as one string")
    rc.add_argument("--diag", help="cgols_diag_<tag>.log (default: next to the first log)")
    rc.add_argument("--job", type=int, nargs="*", help="Slurm job id(s), one per leg")
    rc.add_argument("--commit", help="code commit the run used")
    rc.add_argument("--partition")
    rc.add_argument("--status", choices=["complete", "crashed", "partial", "bench"], help="override the detected status")
    rc.add_argument("--smi-gib", type=float, help="peak nvidia-smi memory per GPU, GiB")
    rc.add_argument("--ckpt-gb", type=float, help="one checkpoint, decimal GB")
    rc.add_argument("--frames-gb", type=float, help="all frames of the run, decimal GB")
    rc.add_argument("--extra-ti-s", type=float, default=0.0,
                    help="time_integration seconds of legs whose log has no wall-time line (e.g. a leg killed at its\n"
                         "time limit), measured elsewhere (GPU-utilisation window); added to the sum, flagged in the record")
    rc.add_argument("--notes")
    rc.add_argument("--force", action="store_true")
    ig = sub.add_parser("ingest", help="fold incoming/*.json into the table (dry run unless --apply)")
    ig.add_argument("--apply", action="store_true")
    ig.add_argument("--auto", action="store_true",
                    help="apply only complete runs with a clean action (no judgement needed); hold the rest")
    ig.add_argument("--archive-all", action="store_true", help="also archive records that were only reported")
    ig.add_argument("--only", nargs="+", metavar="TAG", help="ingest only the records of these run tags (e.g. _chem512)")
    rn = sub.add_parser("rename-model", help="rename a model's cells, e.g. Achem -> Bchem (dry run unless --apply)")
    rn.add_argument("old")
    rn.add_argument("new")
    rn.add_argument("--note-old", default="", help="text in the cells' notes to replace")
    rn.add_argument("--note-new", default="", help="its replacement")
    rn.add_argument("--apply", action="store_true")
    a = p.parse_args()
    if a.cmd == "record":
        return record(a)
    if a.cmd == "ingest":
        return ingest(a)
    if a.cmd == "rename-model":
        return rename_model(a)
    data = load()
    if a.cmd == "compare":
        return compare(data, a)
    if a.cmd == "table":
        print(table_markdown(data))
    elif a.cmd == "build":
        build(data)
    else:
        gpn = data["meta"]["platforms"][a.platform]["gpus_per_node"]
        a.gpus = a.nodes * gpn if a.nodes else (a.gpus or gpn)
        if a.model.lower().startswith("c"):
            a.model = model_id(a.model, a.clusters)
        elif a.model.lower() == "bchem":
            a.model = model_id("Bchem", chem_solver=a.chem_solver)
        r = estimate(data, a.scheme, a.model, a.res, a.runs, a.gpus, a.platform, a.end, a.gpus_per_run)
        if a.json:
            r.pop("cell", None)
            print(json.dumps(r, indent=1, default=str))
        else:
            print_estimate(r, a)


if __name__ == "__main__":
    main()
