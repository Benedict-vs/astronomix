"""The tables of RESULTS.md from the raw data, with the strict comparison of compare.py.

    python port/e2e/summary.py --root ROOT --dims 32 [64] [--variants pp1 pp0 ...]   # ROOT/runs: the case matrix
    python port/e2e/summary.py --pairs DIR                                           # DIR/<name>/{main,port}

Matrix: one row per case (model, grid, precision, start, mode), one column per variant (matrix.py VARIANTS). A cell
says "bit-identical" only for the verdict of that name (every byte of the dumped states, the whole step record). Else
it gives, after step 1 / 10 / N, the largest max |a - b| / max |a| over the variables ("0": that state is
bit-identical), then the first step whose dt differs (and its relative difference); cells that are not finite, states
that are empty and runs that are incomplete are named. "tiny steps": main advanced less than 1e-2 code units
(0.1 Myr) in the whole run, so the row says little about the evolution. "-": not run.
"""

import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare  # noqa: E402

VARIANT_TITLES = {
    "pp1": "pp1 (driver default)",
    "pp0": "pp0 (PP off)",
    "pp0plain": "pp0, plain clock",
    "pp1m": "pp1m (main's shear rule)",
    "own": "own (CGOLS_PP_SHEAR=own)",
    "pp1r": "pp1r (U1-U4 reverted; FV: plain clock)",
    "u4": "u4 (U1-U3 reverted, box-only FUV column)",
    "nolimit": "pp1r, onset limit off on the port (negative control)",
    "main-main": "main against main (control)",
    "port-port": "port against port (control)",
}
MODEL_ORDER = {"A": 0, "B": 1, "C": 2, "Clocal": 3, "Ccool": 4, "FV": 5}
TINY_ADVANCE = 1e-2


def cell(result):
    if result is None:
        return "-"
    if result["verdict"] == "bit-identical":
        text = f"bit-identical ({result['steps']['steps'][0]} steps)"
        if any(result["steps"]["retries"]):
            text += "; retries {}/{}".format(*result["steps"]["retries"])
        nonfinite = {row["nonfinite_cells"][0] for row in result["states"].values()} - {0}
        if nonfinite:
            text += f"; the same {max(nonfinite)} cells NaN"
    else:
        text = compare.cell_text(result)
    steps = result.get("steps")
    if steps and steps["advanced"][0] < TINY_ADVANCE:
        text += f"; tiny steps: {steps['advanced'][0]:.0e} in all"
    return text


def pair(directory):
    """The comparison of DIR/main and DIR/port, None if that pair was not run (a started pair is compared, so a
    crashed or unfinished side shows as FAILED)."""
    sides = [os.path.join(directory, side) for side in ("main", "port")]
    if not all(os.path.isdir(side) for side in sides):
        return None
    return compare.compare(*sides)


def matrix_table(root, dims, variants):
    cases = {}
    for folder in ("runs", "bisect"):
        base = os.path.join(root, folder)
        for name in sorted(os.listdir(base)) if os.path.isdir(base) else []:
            parts = name.split("_")
            if len(parts) < 5 or parts[1][:1] != "d" or parts[-1] not in ("adaptive", "fixed"):
                continue
            model, dim, precision, start, mode = parts[0], int(parts[1][1:]), parts[2], parts[-2], parts[-1]
            variant = "_".join(parts[3:-2]) or "pp1"
            if dim not in dims or (variants and variant not in variants):
                continue
            result = pair(os.path.join(base, name))
            if result is not None:
                key = (dim, MODEL_ORDER.get(model, 9), model, precision, start, mode)
                if variant not in cases.setdefault(key, {}) or cases[key][variant].get("error"):
                    cases[key][variant] = result
    found = [v for v in VARIANT_TITLES if any(v in row for row in cases.values())]
    lines = ["| case | " + " | ".join(VARIANT_TITLES[v] for v in found) + " |", "|---" * (len(found) + 1) + "|"]
    for (dim, _, model, precision, start, mode), row in sorted(cases.items()):
        cells = [cell(row.get(v)) for v in found]
        lines.append(f"| {model} d{dim} {precision} {start} {mode} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def pairs_table(directory):
    lines = ["| pair | result | onset limit binds at steps (main; port) |", "|---|---|---|"]
    for name in sorted(os.listdir(directory)):
        result = pair(os.path.join(directory, name))
        if result is None:
            continue
        binds = result.get("steps", {}).get("onset_limit_binds", (None, None))
        text = "; ".join("not recorded" if b is None else (", ".join(map(str, b)) or "none") for b in binds)
        lines.append(f"| {name} | {cell(result)} | {text} |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dims", type=int, nargs="+", default=[32])
    parser.add_argument("--root", default=os.environ.get("E1_ROOT", "/export/scratch/bschuber/port_tools/e1"))
    parser.add_argument("--variants", nargs="+", choices=sorted(VARIANT_TITLES))
    parser.add_argument("--pairs", help="a directory of pairs with any names (e.g. ROOT/onset, ROOT/bisect)")
    args = parser.parse_args()
    print(pairs_table(args.pairs) if args.pairs else matrix_table(args.root, args.dims, args.variants))


if __name__ == "__main__":
    main()
