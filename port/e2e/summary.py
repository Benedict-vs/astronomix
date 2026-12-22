"""Side-by-side summary of the E1 variants of every case (the tables of RESULTS.md).

    python port/e2e/summary.py --dims 32 [64] [--root ROOT] > table.md

One row per case (model, grid, precision, start, mode); per variant (PP-WENO on = driver default "pp1", off "pp0",
on with our main's shear rule "pp1m", everything named reverted "pp1r"; FV: one variant) the largest over the
variables of max |a - b| / max |a| after step 1 / 10 / N ("0" = bit-identical), and the dt chain: the first step
whose dt differs (and its relative difference). NaN marks a state that is non-finite on both sides (equal NaN
cells count as equal).
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare  # noqa: E402

VARIANTS = ("pp1", "pp0", "pp1m", "pp1r")


def cell(result):
    if result is None:
        return "not run"
    if not result.get("ok", True):
        return "failed"
    parts = []
    nan = False
    for k, row in sorted(result["states"].items()):
        if k == 0:
            continue
        values = [v for v in row["variables"].values() if v is not None]
        worst = max(v["max"] for v in values)
        nan = nan or any(any(v.get("nan_cells", (0, 0))) for v in values)
        parts.append("0" if worst == 0 else f"{worst:.0e}")
    first = result["dt"]["first_difference"]
    dt = "=" if first is None else f"s{first['step']} {first['rel']:.0e}"
    retries = result["retries"]
    text = " / ".join(parts) + f"; dt {dt}"
    if any(retries):
        text += f"; retries {retries[0]}/{retries[1]}"
    if nan:
        text += "; NaN both"
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dims", type=int, nargs="+", default=[32])
    parser.add_argument("--root", default=os.environ.get("E1_ROOT", "/export/scratch/bschuber/port_tools/e1"))
    args = parser.parse_args()
    runs = os.path.join(args.root, "runs")
    names = sorted(os.listdir(runs)) if os.path.isdir(runs) else []
    print("| case | PP on (driver default) | PP off | PP on, main's shear rule | all named changes reverted |")
    print("|---|---|---|---|---|")
    order = {"A": 0, "B": 1, "C": 2, "Clocal": 3, "FV": 4}
    bases = set()
    for name in names:
        parts = name.split("_")
        if int(parts[1][1:]) not in args.dims:
            continue
        model, dim, precision = parts[0], parts[1], parts[2]
        start, mode = parts[-2], parts[-1]
        bases.add((order.get(model, 9), model, dim, precision, start, mode))
    for _, model, dim, precision, start, mode in sorted(bases, key=lambda b: (b[2], b[0], b[3], b[4], b[5])):
        cells = []
        for variant in (("",) if model == "FV" else VARIANTS):
            name = f"{model}_{dim}_{precision}" + (f"_{variant}" if variant else "") + f"_{start}_{mode}"
            base = os.path.join(runs, name)
            if not os.path.exists(os.path.join(base, "port", "steps.json")):
                # the D=64 pp1r runs: bisect/<name>/{main -> runs/..._pp1_..., port}
                base = os.path.join(args.root, "bisect", name)
            done = all(os.path.exists(os.path.join(base, side, "steps.json")) for side in ("main", "port"))
            cells.append(cell(compare.compare(os.path.join(base, "main"), os.path.join(base, "port")) if done else None))
        if model == "FV":
            cells += ["(no PP-WENO)", "", ""]
        print(f"| {model} {dim} {precision} {start} {mode} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
