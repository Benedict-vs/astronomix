"""Compare two run_short.py output directories (main and port).

    python port/e2e/compare.py MAIN_DIR PORT_DIR [--json OUT.json] [--quiet]

Per dumped step k (state_<k>.npz present on both sides) and per variable:
  max   = max |a - b| / max |a|              (the difference relative to the variable's largest value)
  med   = median |a - b| / max(|a|, 1e-6 max |a|)   (cell-wise relative difference, median over the grid)
  same  = fraction of cells that are bit-identical
The dt chain: the first step whose dt differs and its relative difference, the largest relative dt difference, the
clock after the last step on both sides; step retries (evolve attempts - 1) and hard-floor cells summed on both
sides; the number of [diag] lines and their first differing line.
"""

import argparse
import glob
import json
import os
import re

import numpy as np


def _states(directory):
    return {int(re.search(r"state_(\d+)\.npz$", f).group(1)): f for f in glob.glob(os.path.join(directory, "state_*.npz"))}


def compare_state(path_a, path_b):
    a, b = np.load(path_a), np.load(path_b)
    names = [n for n in a.files if n not in ("time", "dtype")]
    rows = {}
    for name in names:
        if name not in b.files:
            rows[name] = None
            continue
        x = a[name].astype(np.float64)
        y = b[name].astype(np.float64)
        both_nan = np.isnan(x) & np.isnan(y)
        scale = np.max(np.abs(np.where(np.isfinite(x), x, 0.0)))
        diff = np.where(both_nan, 0.0, np.abs(x - y))
        rows[name] = dict(
            nan_cells=(int(np.sum(~np.isfinite(x))), int(np.sum(~np.isfinite(y)))),
            max=float(np.max(diff) / scale) if scale > 0 else float(np.max(diff)),
            med=float(np.median(diff / np.maximum(np.abs(x), 1e-6 * scale))) if scale > 0 else 0.0,
            same=float(np.mean((a[name] == b[name]) | both_nan)),
            argmax=[int(i) for i in np.unravel_index(np.argmax(diff), diff.shape)],
        )
    return dict(time_a=float(a["time"]), time_b=float(b["time"]), variables=rows)


def _diag_lines(directory):
    logs = glob.glob(os.path.join(directory, "run", "cgols_logs", "cgols_diag*.log"))
    if not logs:
        return []
    return [line.rstrip("\n") for line in open(logs[0]) if line.startswith("[diag]")]


def compare(dir_a, dir_b):
    result = dict(main=dir_a, port=dir_b, states={}, ok=True)
    for side, directory in (("main", dir_a), ("port", dir_b)):
        if not os.path.exists(os.path.join(directory, "steps.json")):
            result["ok"] = False
            result["error"] = f"{side}: no steps.json (run failed? see {directory}/run.log)"
            return result
    sa, sb = _states(dir_a), _states(dir_b)
    for k in sorted(set(sa) & set(sb)):
        result["states"][k] = compare_state(sa[k], sb[k])
    steps_a = json.load(open(os.path.join(dir_a, "steps.json")))
    steps_b = json.load(open(os.path.join(dir_b, "steps.json")))
    first, largest = None, 0.0
    for x, y in zip(steps_a, steps_b):
        rel = abs(x["dt"] - y["dt"]) / abs(x["dt"]) if x["dt"] else abs(y["dt"])
        if np.isnan(x["dt"]) and np.isnan(y["dt"]):
            rel = 0.0
        largest = max(largest, rel) if not np.isnan(rel) else float("nan")
        if first is None and x["dt"] != y["dt"] and not (np.isnan(x["dt"]) and np.isnan(y["dt"])):
            first = dict(step=x["step"], dt_main=x["dt"], dt_port=y["dt"], rel=rel)
    result["dt"] = dict(
        steps=(len(steps_a), len(steps_b)),
        first_difference=first,
        largest_rel=largest,
        t_end=(json.load(open(os.path.join(dir_a, "info.json"))).get("t_final"),
               json.load(open(os.path.join(dir_b, "info.json"))).get("t_final")),
        dt_min=(min(s["dt"] for s in steps_a), min(s["dt"] for s in steps_b)),
        dt_max=(max(s["dt"] for s in steps_a), max(s["dt"] for s in steps_b)),
    )
    result["retries"] = (sum(s["attempts"] - 1 for s in steps_a), sum(s["attempts"] - 1 for s in steps_b))
    result["floor_cells"] = (sum(s["floor_cells"] for s in steps_a), sum(s["floor_cells"] for s in steps_b))
    da, db = _diag_lines(dir_a), _diag_lines(dir_b)
    first_diag = next((i for i, (x, y) in enumerate(zip(da, db)) if x != y), None)
    result["diag"] = dict(lines=(len(da), len(db)), first_difference=first_diag,
                          main=da[first_diag] if first_diag is not None else None,
                          port=db[first_diag] if first_diag is not None else None)
    return result


def summary(result):
    if not result.get("ok", True):
        return result["error"]
    lines = []
    for k, row in result["states"].items():
        parts = []
        for name, v in row["variables"].items():
            if v is None:
                parts.append(f"{name}: missing")
            else:
                nan = v.get("nan_cells", (0, 0))
                parts.append(f"{name} {v['max']:.1e}/{v['med']:.0e}" + ("" if v["same"] < 1 else " =")
                             + (f" nan{nan}" if any(nan) else ""))
        lines.append(f"  step {k:4d}: " + "  ".join(parts))
    d = result["dt"]
    f = d["first_difference"]
    lines.append(
        "  dt: "
        + (f"first differs at step {f['step']} (rel {f['rel']:.1e}), largest rel {d['largest_rel']:.1e}"
           if f else "identical")
        + f"; t_end main {d['t_end'][0]} port {d['t_end'][1]}; retries {result['retries']}; floor cells "
        + f"{result['floor_cells']}; diag lines {result['diag']['lines']}"
    )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("main")
    parser.add_argument("port")
    parser.add_argument("--json")
    args = parser.parse_args()
    result = compare(args.main, args.port)
    print(summary(result))
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
