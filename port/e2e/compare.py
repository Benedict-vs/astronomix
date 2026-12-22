"""Strict comparison of two run_short.py output directories (main and port).

    python port/e2e/compare.py MAIN_DIR PORT_DIR [--json OUT.json]
    python port/e2e/compare.py --tree MAIN_DIR PORT_DIR          # runs of the driver's own loop (matrix.py loop)

"Bit-identical" is decided on the bytes of every array, never on a difference of zero. The verdict is one of

  bit-identical  every dumped state byte for byte, the same dumps, the same number of steps (the requested one), the
                 same clock, dt, evolve attempts and floor cells at every step, and states that hold something
  differs        both runs are complete and comparable, and something above differs
  empty          equal, but a compared state is non-finite in every cell or a whole variable is zero in every cell:
                 no evidence of agreement
  incomplete     the pair cannot be compared as a whole: a run stopped early or has other steps or dumps, a variable
                 is missing, or a dtype or a shape differs

Per dumped step k and per variable:
  max   = max |a - b| / max |a| over the cells that are finite on both sides
  med   = median |a - b| / max(|a|, 1e-6 max |a|) over the same cells
  nonfinite = cells that are NaN or infinite on (main, port); one_sided = cells where the two sides are not
              non-finite in the same way
Step records: the first step at which the clock, dt, attempts or floor cells differ, the largest relative dt
difference, step retries (evolve attempts - 1; "sound": before the first step whose dt is not positive and finite).

Exit code: 0 bit-identical, 1 differs, 2 empty or incomplete.
"""

import argparse
import glob
import json
import math
import os
import re
import sys

import numpy as np

EXIT_CODES = {"bit-identical": 0, "differs": 1, "empty": 2, "incomplete": 2}
#: The fields of a step record that both sides must have equal (cfl_dt / wind_dt are recorded by newer runs only).
STEP_FIELDS = ("step", "t", "dt", "attempts", "floor_cells")


def _states(directory):
    files = glob.glob(os.path.join(directory, "state_*.npz"))
    return {int(re.search(r"state_(\d+)\.npz$", f).group(1)): f for f in files}


def _finite_class(x):
    """0 finite, 1 NaN, 2 +inf, 3 -inf, per cell."""
    return np.where(np.isnan(x), 1, np.where(np.isposinf(x), 2, np.where(np.isneginf(x), 3, 0)))


def compare_array(a, b):
    """One variable: ``problem`` (dtype or shape) or the numbers of the module docstring."""
    if a.dtype != b.dtype:
        return dict(problem=f"dtype {a.dtype}/{b.dtype}", identical=False)
    if a.shape != b.shape:
        return dict(problem=f"shape {a.shape}/{b.shape}", identical=False)
    x, y = a.astype(np.float64), b.astype(np.float64)
    kind_a, kind_b = _finite_class(x), _finite_class(y)
    finite = (kind_a == 0) & (kind_b == 0)
    row = dict(
        identical=a.tobytes() == b.tobytes(),
        cells=int(a.size),
        nonfinite=(int(np.sum(kind_a > 0)), int(np.sum(kind_b > 0))),
        one_sided=int(np.sum(kind_a != kind_b)),
        all_zero=(not np.any(a), not np.any(b)),
        max=None,
        med=None,
        same=float(np.mean((a == b) | ((kind_a == kind_b) & (kind_a > 0)))) if a.size else 1.0,
    )
    if np.any(finite):
        diff = np.where(finite, np.abs(np.where(finite, x, 0.0) - np.where(finite, y, 0.0)), 0.0)
        scale = np.max(np.abs(x[finite])) or np.max(np.abs(y[finite])) or 1.0
        row["max"] = float(np.max(diff) / scale)
        row["med"] = float(np.median(diff[finite] / np.maximum(np.abs(x[finite]), 1e-6 * scale)))
        row["argmax"] = [int(i) for i in np.unravel_index(np.argmax(diff), diff.shape)]
    return row


def compare_state(path_a, path_b):
    a, b = np.load(path_a), np.load(path_b)
    names_a = [n for n in a.files if n not in ("time", "dtype")]
    names_b = [n for n in b.files if n not in ("time", "dtype")]
    variables, nonfinite_a, nonfinite_b, one_sided = {}, None, None, None
    for name in names_a + [n for n in names_b if n not in names_a]:
        if name not in names_a or name not in names_b:
            variables[name] = dict(problem=f"missing on {'port' if name in names_a else 'main'}", identical=False)
            continue
        variables[name] = compare_array(a[name], b[name])
        if "problem" in variables[name]:
            continue
        # cells with a non-finite value in any variable
        kind_a, kind_b = _finite_class(a[name].astype(np.float64)), _finite_class(b[name].astype(np.float64))
        if nonfinite_a is None or nonfinite_a.shape == kind_a.shape:
            nonfinite_a = (kind_a > 0) | (False if nonfinite_a is None else nonfinite_a)
            nonfinite_b = (kind_b > 0) | (False if nonfinite_b is None else nonfinite_b)
            one_sided = (kind_a != kind_b) | (False if one_sided is None else one_sided)
    comparable = [v for v in variables.values() if "problem" not in v]
    count = (lambda mask: 0 if mask is None else int(np.sum(mask)))
    return dict(
        time=(float(a["time"]), float(b["time"])),
        variables=variables,
        problems=[f"{n} {v['problem']}" for n, v in variables.items() if "problem" in v],
        nonfinite_cells=(count(nonfinite_a), count(nonfinite_b)),
        one_sided_cells=count(one_sided),
        all_nonfinite=tuple(
            bool(comparable) and all(v["nonfinite"][side] == v["cells"] for v in comparable) for side in (0, 1)
        ),
        all_zero=tuple([n for n, v in variables.items() if "problem" not in v and v["all_zero"][side]]
                       for side in (0, 1)),
        identical=bool(variables) and all(v["identical"] for v in variables.values())
        and a["time"].tobytes() == b["time"].tobytes(),
        max=max((v["max"] for v in comparable if v["max"] is not None), default=None),
    )


def state_text(row):
    """One dumped state in words: "0" only for a state that is byte for byte equal, finite and not empty."""
    if row["problems"]:
        return "NOT COMPARABLE (" + ", ".join(row["problems"]) + ")"
    if all(row["all_nonfinite"]):
        return "all cells NaN on both sides"
    if any(row["all_nonfinite"]):
        return f"ALL CELLS NaN on {'main' if row['all_nonfinite'][0] else 'port'} only"
    comparable = [n for n, v in row["variables"].items() if "problem" not in v]
    if list(row["all_zero"][0]) == list(row["all_zero"][1]) == comparable:
        return "all variables zero on both sides"
    notes = []
    if row["all_zero"][0] or row["all_zero"][1]:
        zero = [", ".join(z) or "none" for z in row["all_zero"]]
        notes.append(f"all-zero variables: {zero[0]}" if zero[0] == zero[1] else f"ALL-ZERO variables: main {zero[0]}, "
                                                                                 f"port {zero[1]}")
    if row["one_sided_cells"]:
        notes.append(f"NaN CELLS DIFFER: {row['nonfinite_cells'][0]} main, {row['nonfinite_cells'][1]} port, "
                     f"{row['one_sided_cells']} on one side only")
    elif any(row["nonfinite_cells"]):
        notes.append(f"the same {row['nonfinite_cells'][0]} cells NaN")
    if row["identical"]:
        text = "0"
    elif row["max"]:
        text = f"{row['max']:.0e}"
    else:
        text = "values equal, bytes differ"
        if row["time"][0] != row["time"][1]:
            text = "clock differs, fields 0" if all(v["identical"] for v in row["variables"].values()) else text
        elif row["one_sided_cells"]:
            text = "the other cells equal"
    return text + (f" ({'; '.join(notes)})" if notes else "")


def _equal(x, y):
    return x == y or (isinstance(x, float) and isinstance(y, float) and math.isnan(x) and math.isnan(y))


def compare_steps(steps_a, steps_b, requested=None):
    first = {}
    largest = 0.0
    for a, b in zip(steps_a, steps_b):
        for field in STEP_FIELDS:
            if field not in first and not _equal(a[field], b[field]):
                first[field] = dict(step=a["step"], main=a[field], port=b[field])
        if not _equal(a["dt"], b["dt"]):
            rel = abs(a["dt"] - b["dt"]) / abs(a["dt"]) if a["dt"] else math.inf
            rel = math.inf if math.isnan(rel) else rel
            largest = max(largest, rel)
            if "rel" not in first["dt"]:
                first["dt"]["rel"] = rel

    def usable(steps):
        """The number of steps before the first whose dt is not positive and finite (a dead run)."""
        return next((i for i, s in enumerate(steps) if not (s["dt"] > 0 and math.isfinite(s["dt"]))), len(steps))

    def binding(steps):
        """The steps whose dt estimate is the wind's onset limit (None: not recorded; [] if there is no limit)."""
        if not steps or "cfl_dt" not in steps[0]:
            return None
        return [s["step"] for s in steps if s["wind_dt"] is not None and s["wind_dt"] < s["cfl_dt"]]

    sides = (steps_a, steps_b)
    return dict(
        steps=tuple(len(s) for s in sides),
        requested=requested,
        complete=len(steps_a) == len(steps_b) > 0 and all(requested in (None, len(s)) for s in sides),
        identical=len(steps_a) == len(steps_b) and not first,
        first_difference=first,
        largest_rel=largest,
        usable=tuple(usable(s) for s in sides),
        advanced=tuple(s[-1]["t"] + s[-1]["dt"] - s[0]["t"] if s else 0.0 for s in sides),
        dt_range=tuple((min(x["dt"] for x in s), max(x["dt"] for x in s)) if s else None for s in sides),
        retries=tuple(sum(x["attempts"] - 1 for x in s) for s in sides),
        sound_retries=tuple(sum(x["attempts"] - 1 for x in s[: usable(s)]) for s in sides),
        floor_cells=tuple(sum(x["floor_cells"] for x in s) for s in sides),
        onset_limit_binds=tuple(binding(s) for s in sides),
    )


def steps_text(steps):
    """The step records in words: the number of steps, and "=" only if every clock, dt, attempt and floor count of
    the whole sequence is equal."""
    if steps["complete"]:
        text = f"{steps['steps'][0]} steps"
    else:
        text = f"STEPS {steps['steps'][0]} main / {steps['steps'][1]} port of {steps['requested'] or '?'}"
    first = steps["first_difference"]
    if not first:
        text += ", dt =" if steps["complete"] else ", dt = as far as both go"
    elif "dt" in first:
        text += f", dt s{first['dt']['step']} {first['dt']['rel']:.0e}"
    else:
        text += ", dt = but " + ", ".join(f"{k} from s{v['step']}" for k, v in first.items())
    if any(steps["retries"]):
        text += f"; retries {steps['retries'][0]}/{steps['retries'][1]}"
        if steps["sound_retries"] != steps["retries"]:
            text += f" ({steps['sound_retries'][0]}/{steps['sound_retries'][1]} before dt fails)"
    if any(steps["floor_cells"]):
        text += f"; floor {steps['floor_cells'][0]}/{steps['floor_cells'][1]}"
    return text


def _diag_lines(directory):
    logs = sorted(glob.glob(os.path.join(directory, "run", "cgols_logs", "cgols_diag*.log")))
    return [line.rstrip("\n") for log in logs for line in open(log) if line.startswith("[diag]")]


def compare_diag(dir_a, dir_b):
    da, db = _diag_lines(dir_a), _diag_lines(dir_b)
    first = next((i for i, (x, y) in enumerate(zip(da, db)) if x != y), None)
    return dict(lines=(len(da), len(db)), identical=da == db, first_difference=first,
                main=da[first] if first is not None else None, port=db[first] if first is not None else None)


def _source(directory):
    path = os.path.join(directory, "meta.json")
    if not os.path.exists(path):
        return dict(side=None, repo=None, commit=None, steps=None)
    meta = json.load(open(path))
    return {key: meta.get(key) for key in ("side", "repo", "commit", "steps")}


def compare(dir_a, dir_b):
    """The strict comparison of one pair (see the module docstring); ``verdict`` is always set."""
    result = dict(main=dir_a, port=dir_b, states={}, sources=(_source(dir_a), _source(dir_b)))
    for side, directory in (("main", dir_a), ("port", dir_b)):
        if not os.path.exists(os.path.join(directory, "steps.json")):
            error = f"{side}: no steps.json (run failed? see {directory}/run.log)"
            return dict(result, verdict="incomplete", error=error)
    sa, sb = _states(dir_a), _states(dir_b)
    result["dumps"] = (sorted(sa), sorted(sb))
    for k in sorted(set(sa) & set(sb)):
        result["states"][k] = compare_state(sa[k], sb[k])
    records = [json.load(open(os.path.join(d, "steps.json"))) for d in (dir_a, dir_b)]
    requested = {source["steps"] for source in result["sources"]} - {None}
    result["steps"] = compare_steps(*records, requested=max(requested) if requested else None)
    result["diag"] = compare_diag(dir_a, dir_b)

    states = result["states"].values()
    loop_states = [row for k, row in result["states"].items() if k > 0]
    if (
        not result["steps"]["complete"]
        or not loop_states
        or result["dumps"][0] != result["dumps"][1]
        or any(row["problems"] for row in states)
    ):
        result["verdict"] = "incomplete"
    elif not (all(row["identical"] for row in states) and result["steps"]["identical"]):
        result["verdict"] = "differs"
    elif any(any(row["all_nonfinite"]) or any(row["all_zero"]) for row in loop_states):
        result["verdict"] = "empty"
    else:
        result["verdict"] = "bit-identical"
    return result


def cell_text(result):
    """The pair in one table cell: verdict, the states after the dumped steps, the step records."""
    if result.get("error"):
        return "FAILED: " + result["error"]
    states = " / ".join(state_text(row) for k, row in result["states"].items() if k > 0) or "no state"
    text = f"{states}; {steps_text(result['steps'])}"
    if result["dumps"][0] != result["dumps"][1]:
        text += f"; DUMPS {result['dumps'][0]} main, {result['dumps'][1]} port"
    start = result["states"].get(0)
    if start is not None and not start["identical"]:
        text += f"; START STATES DIFFER: {state_text(start)}"
    if result["verdict"] in ("incomplete", "empty"):
        text = f"{result['verdict'].upper()}: " + text
    return text


def summary(result):
    lines = [f"verdict: {result['verdict']}"]
    for side, source in zip(("main", "port"), result["sources"]):
        lines.append(f"  {side}: {source['repo']} at {source['commit'] or 'commit not recorded'}")
    if result["sources"][0]["repo"] and result["sources"][0]["repo"] == result["sources"][1]["repo"]:
        lines.append("  CONTROL PAIR: both sides ran the same source")
    if result.get("error"):
        return "\n".join(lines + ["  " + result["error"]])
    for k, row in result["states"].items():
        parts = []
        for name, v in row["variables"].items():
            if "problem" in v:
                parts.append(f"{name} {v['problem']}")
            elif v["identical"]:
                parts.append(f"{name} =")
            elif v["max"] is None:
                parts.append(f"{name} no finite cell")
            else:
                parts.append(f"{name} {v['max']:.1e}/{v['med']:.0e}")
            if any(v.get("nonfinite", (0, 0))):
                parts[-1] += f" NaN {v['nonfinite'][0]}/{v['nonfinite'][1]} ({v['one_sided']} one-sided)"
        lines.append(f"  step {k:4d}: {state_text(row)} | " + "  ".join(parts))
    if result["dumps"][0] != result["dumps"][1]:
        lines.append(f"  DUMPS DIFFER: {result['dumps']}")
    s = result["steps"]
    lines.append(f"  {steps_text(s)}; largest dt rel {s['largest_rel']:.1e}; advanced {s['advanced'][0]:.3e} / "
                 f"{s['advanced'][1]:.3e}; onset limit binds at steps {s['onset_limit_binds'][0]} / "
                 f"{s['onset_limit_binds'][1]}; diag lines {result['diag']['lines']}"
                 + (" =" if result["diag"]["identical"] else f", differ from {result['diag']['first_difference']}"))
    return "\n".join(lines)


# ----------------------------------------------------------------------------------------------------------------
# whole directories (the driver's own loop: final state, frames with emission maps, cluster schedule, diag lines)
# ----------------------------------------------------------------------------------------------------------------


def compare_tree(dir_a, dir_b):
    """Every .npy / .npz file below the two directories, array by array, and the diag lines."""
    listing = [
        sorted(os.path.relpath(f, d) for f in glob.glob(os.path.join(d, "**", "*.np[yz]"), recursive=True))
        for d in (dir_a, dir_b)
    ]
    files, problems, notes = {}, [], []
    for side, names, other in (("port", listing[0], listing[1]), ("main", listing[1], listing[0])):
        problems += [f"{name} missing on {side}" for name in names if name not in other]
    for name in sorted(set(listing[0]) & set(listing[1])):
        loaded = [np.load(os.path.join(d, name)) for d in (dir_a, dir_b)]
        a, b = [x if hasattr(x, "files") else {"array": x} for x in loaded]
        rows = {}
        for key in sorted(set(a) | set(b)):
            if key not in a or key not in b:
                rows[key] = dict(problem=f"missing on {'port' if key in a else 'main'}", identical=False)
            elif a[key].dtype.kind in "fc" and b[key].dtype.kind in "fc":
                rows[key] = compare_array(a[key], b[key])
            else:
                same = a[key].dtype == b[key].dtype and a[key].shape == b[key].shape
                rows[key] = dict(identical=same and a[key].tobytes() == b[key].tobytes(), max=None)
        files[name] = rows
        for key, row in rows.items():
            if "problem" in row:
                problems.append(f"{name}:{key} {row['problem']}")
            elif row.get("cells") and max(row["nonfinite"]) > 0:
                notes.append(f"{name}:{key} NaN {row['nonfinite'][0]}/{row['nonfinite'][1]} of {row['cells']}")
            elif row.get("cells", 0) > 1 and any(row["all_zero"]):
                notes.append(f"{name}:{key} all zero {row['all_zero']}")
    diag = compare_diag(dir_a, dir_b)
    identical = bool(files) and all(r["identical"] for rows in files.values() for r in rows.values())
    empty = not diag["lines"][0] or not any(
        r.get("cells") and max(r["nonfinite"]) < r["cells"] and not any(r["all_zero"])
        for rows in files.values() for r in rows.values()
    )
    if problems or not files or diag["lines"][0] != diag["lines"][1]:
        verdict = "incomplete"
    elif not (identical and diag["identical"]):
        verdict = "differs"
    else:
        verdict = "empty" if empty else "bit-identical"
    return dict(main=dir_a, port=dir_b, sources=(_source(dir_a), _source(dir_b)), files=files, problems=problems,
                notes=notes, diag=diag, verdict=verdict)


def tree_summary(result):
    arrays = [r for rows in result["files"].values() for r in rows.values()]
    lines = [f"verdict: {result['verdict']}"]
    for side, source in zip(("main", "port"), result["sources"]):
        lines.append(f"  {side}: {source['repo']} at {source['commit'] or 'commit not recorded'}")
    lines.append(f"  {len(result['files'])} files, {len(arrays)} arrays, {sum(r['identical'] for r in arrays)} "
                 f"byte for byte equal; diag lines (one per step) {result['diag']['lines']}"
                 + (" equal" if result["diag"]["identical"] else f", differ from {result['diag']['first_difference']}"))
    for name, rows in result["files"].items():
        worst = max((r["max"] for r in rows.values() if not r["identical"] and r.get("max") is not None), default=None)
        different = [k for k, r in rows.items() if not r["identical"]]
        lines.append(f"  {name}: " + ("=" if not different else f"{', '.join(different)} differ, largest "
                                      + (f"{worst:.1e}" if worst is not None else "not a float")))
    return "\n".join(lines + ["  PROBLEM " + p for p in result["problems"]] + ["  note: " + n for n in result["notes"]])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("main")
    parser.add_argument("port")
    parser.add_argument("--tree", action="store_true", help="compare every .npy / .npz file and the diag lines")
    parser.add_argument("--json")
    args = parser.parse_args()
    result = (compare_tree if args.tree else compare)(args.main, args.port)
    print((tree_summary if args.tree else summary)(result))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)
    return EXIT_CODES[result["verdict"]]


if __name__ == "__main__":
    sys.exit(main())
