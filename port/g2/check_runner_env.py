"""Dry check of the CGOLS runner scripts against the ported driver (task G2).

For every runner (``*.sh`` given on the command line) this parses each ``CGOLS_*`` / ``ASTRONOMIX_*`` assignment the
script makes (``export X=v``, inline ``X=v cmd``, ``env X=v``, bash arrays of ``X=v``, ``sbatch --export=ALL,X=v,...``,
``X=${X:-default}``; comment lines are checked too and marked) and asks the driver:

* is the name a switch ``cgols.py`` reads (``os.environ`` reads in its source, plus the ``CGOLS_CLUSTER_<knob>``
  names of ``_cluster_knob``)? Otherwise: a variable of the runner itself (it reads ``$NAME``), a switch of another
  script in the cgols folder, an ``ASTRONOMIX_*`` variable the library reads, or UNKNOWN;
* is the value accepted? A fresh CPU process imports a copy of ``cgols.py`` with the value set (plus the literal
  assignments of the same command line and the runner's earlier ``export`` lines, so companions such as
  ``CGOLS_SOLVER=fv`` for ``CGOLS_FV_RECON`` are present) and calls ``build_config()``: the driver parses and
  validates every switch at import, which is where an unported value (``CGOLS_FV_RECON=ppm``,
  ``CGOLS_RIEMANN=hllce``, ``CGOLS_FV_FOFC``, ``CGOLS_CHEMISTRY=1``) fails loudly. No run starts and no IC is built.
  Multi-process settings are checked in one process (``CGOLS_DISTRIBUTED=0``, no ``SLURM_NTASKS``); the CPU device
  count is the product of a literal ``CGOLS_SHARD_SPLIT``. Values with other shell expansions are DYNAMIC (only the
  name is checked).

    JAX_PLATFORMS=cpu PYTHONPATH=<worktree>/pytests/self_gravity/cgols/gpuq/autocvd_shim:<worktree> \\
        python port/g2/check_runner_env.py --work /scratch/dir pytests/self_gravity/cgols/run_*.sh

``--work`` (created, must not exist) holds the driver copy the checks import (its import creates nothing, but any file
it might write lands there). Exit code 1 if a non-comment assignment is UNKNOWN or REJECTED, unless the runner carries
a ``# port-note: NAME=VALUE <why>`` line for a value on that command line (a refusal it knows about and documents).
"""

import argparse
import concurrent.futures
import glob
import json
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORKTREE = os.path.dirname(os.path.dirname(HERE))
CGOLS_DIR = os.path.join(WORKTREE, "pytests", "self_gravity", "cgols")

ASSIGNMENT = re.compile(
    r"(?<![A-Za-z0-9_$])((?:CGOLS|ASTRONOMIX)_[A-Z0-9_]+)="
    r"(\"(?:[^\"\\]|\\.)*\"|'[^']*'|[^\s;),\"']*)"
)
READ = re.compile(r"""environ(?:\.get)?\s*[\(\[]\s*f?["']((?:CGOLS|ASTRONOMIX)_[A-Z0-9_]+)["']""")
READ_IN = re.compile(r"""["']((?:CGOLS|ASTRONOMIX)_[A-Z0-9_]+)["']\s+(?:not\s+)?in\s+os\.environ""")
GETENV = re.compile(r"""getenv\(\s*["']((?:CGOLS|ASTRONOMIX)_[A-Z0-9_]+)["']""")
CLUSTER_KNOB = re.compile(r"""_cluster_knob\(\s*["']([A-Z0-9_]+)["']""")
DEFAULT_EXPANSION = re.compile(r"^\$\{[A-Za-z0-9_]+:?[-=]([^}$]*)\}$")
#: A whole assignment inside quotes ("CGOLS_SHARD_SPLIT=(1, 2, 2, 1)" in a bash array or a variable).
QUOTED_ASSIGNMENT = re.compile(r"""(["'])((?:CGOLS|ASTRONOMIX)_[A-Z0-9_]+)=([^"']*)\1""")


def _unwrap_quoted(line):
    """Rewrite "NAME=value with spaces" as NAME="value with spaces" (a quoted list of several assignments stays)."""

    def rewrite(match):
        if ASSIGNMENT.search(match.group(3)):
            return match.group(0)
        return f'{match.group(2)}="{match.group(3)}"'

    return QUOTED_ASSIGNMENT.sub(rewrite, line)

CHILD = r"""
import json, os, sys
sys.path.insert(0, sys.argv[1])
try:
    import cgols
    cgols.build_config()
except BaseException as exc:  # SystemExit included: the driver exits with a message on unported values
    print("CHECK_RESULT " + json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"[:400]}))
else:
    print("CHECK_RESULT " + json.dumps({"ok": True}))
"""


def reads_in(paths):
    """The CGOLS_* / ASTRONOMIX_* names read through os.environ / getenv in the given files."""
    names = {}
    for path in paths:
        text = open(path, errors="replace").read()
        for pattern in (READ, READ_IN, GETENV):
            for name in pattern.findall(text):
                names.setdefault(name, set()).add(os.path.basename(path))
        if os.path.basename(path) == "cgols.py":
            for knob in CLUSTER_KNOB.findall(text):
                names.setdefault(f"CGOLS_CLUSTER_{knob}", set()).add("cgols.py")
    return names


def logical_lines(text):
    """(first line number, joined text, is_comment) of every logical line (backslash continuations joined)."""
    out, buffer, start = [], "", None
    for number, line in enumerate(text.splitlines(), 1):
        if start is None:
            start = number
        if line.rstrip().endswith("\\"):
            buffer += line.rstrip()[:-1] + " "
            continue
        buffer += line
        out.append((start, buffer, buffer.lstrip().startswith("#")))
        buffer, start = "", None
    if buffer:
        out.append((start, buffer, buffer.lstrip().startswith("#")))
    return out


def unquote(value):
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def literal(value):
    """The literal value, the default of ``${X:-d}``, or None when it needs the shell."""
    value = unquote(value)
    match = DEFAULT_EXPANSION.match(value)
    if match:
        return match.group(1)
    if "$" in value or "`" in value:
        return None
    return value


def shell_reads(paths):
    """{name: files} of the CGOLS_* / ASTRONOMIX_* variables the shell scripts expand ($NAME, ${NAME...})."""
    names = {}
    for path in paths:
        for name in re.findall(r"\$\{?((?:CGOLS|ASTRONOMIX)_[A-Z0-9_]+)", open(path, errors="replace").read()):
            names.setdefault(name, set()).add(os.path.basename(path))
    return names


def parse_runner(path):
    """Assignments of a runner: dicts with line, name, raw value, literal value, comment flag and context."""
    text = open(path, errors="replace").read()
    runner_reads = set(re.findall(r"\$\{?((?:CGOLS|ASTRONOMIX)_[A-Z0-9_]+)", text))
    # "# port-note: NAME=VALUE <why>": the runner knows the value is refused by the driver and says why.
    noted = set(re.findall(r"#\s*port-note:\s*((?:CGOLS|ASTRONOMIX)_[A-Z0-9_]+=[^\s]+)", text))
    exported = {}
    found = []
    for number, line, comment in logical_lines(text):
        pairs = [(name, raw) for name, raw in ASSIGNMENT.findall(_unwrap_quoted(line))]
        if not pairs:
            continue
        line_literals = {name: literal(raw) for name, raw in pairs if literal(raw) is not None}
        line_noted = any(f"{name}={value}" in noted for name, value in line_literals.items())
        for name, raw in pairs:
            context = dict(exported)
            context.update({k: v for k, v in line_literals.items() if k != name})
            found.append(
                {"line": number, "name": name, "raw": raw, "value": literal(raw), "comment": comment,
                 "context": context, "noted": line_noted and not comment}
            )
        if not comment and re.match(r"\s*export\s", line):
            exported.update(line_literals)
    return found, runner_reads


def check_value(work, name, value, context):
    """Import the driver copy with the value set; returns (ok, message)."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CGOLS_", "SLURM_"))}
    env.update(context)
    env[name] = value
    env.update({"JAX_PLATFORMS": "cpu", "CUDA_VISIBLE_DEVICES": "", "CGOLS_PALLAS_INTERPRET": "1",
                "CGOLS_DISTRIBUTED": "0", "PYTHONDONTWRITEBYTECODE": "1"})
    split = env.get("CGOLS_SHARD_SPLIT")
    devices = 1
    if split:
        try:
            devices = 1
            for entry in split.strip("()").split(","):
                devices *= int(entry)
        except ValueError:
            devices = 1
    env["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={devices}"
    result = subprocess.run([sys.executable, "-c", CHILD, work], env=env, cwd=work, capture_output=True, text=True,
                            timeout=600)
    for line in result.stdout.splitlines():
        if line.startswith("CHECK_RESULT "):
            outcome = json.loads(line[len("CHECK_RESULT "):])
            return outcome["ok"], outcome.get("error", "")
    return False, f"child exit {result.returncode}: {result.stderr.strip().splitlines()[-1:]}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runners", nargs="+")
    parser.add_argument("--work", required=True, help="scratch folder for the driver copy (must not exist)")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--json", help="write the full result table here")
    parser.add_argument("--also-scan", action="append", default=[],
                        help="further folders whose *.py count as 'other scripts' (e.g. main's cgols folder)")
    args = parser.parse_args()
    if os.path.exists(args.work):
        raise SystemExit(f"{args.work} exists")
    os.makedirs(args.work)
    shutil.copy(os.path.join(CGOLS_DIR, "cgols.py"), args.work)

    driver = reads_in([os.path.join(CGOLS_DIR, "cgols.py")])
    scripts = set(
        glob.glob(os.path.join(CGOLS_DIR, "*.py"))
        + glob.glob(os.path.join(CGOLS_DIR, "*", "*.py"))
        + glob.glob(os.path.join(WORKTREE, "pytests", "*.py"))
    )
    for folder in args.also_scan:
        scripts.update(glob.glob(os.path.join(folder, "**", "*.py"), recursive=True))
    others = reads_in(sorted(scripts - {os.path.join(CGOLS_DIR, "cgols.py")}))
    library = reads_in(glob.glob(os.path.join(WORKTREE, "astronomix", "**", "*.py"), recursive=True))

    shell = shell_reads(glob.glob(os.path.join(CGOLS_DIR, "*.sh")))
    rows, cases = [], {}
    for runner in args.runners:
        found, runner_reads = parse_runner(runner)
        for item in found:
            name = item["name"]
            if name in driver:
                kind = "driver"
            elif name in library:
                kind = "library"
            elif name in others:
                kind = "script:" + ",".join(sorted(others[name]))
            elif name in runner_reads:
                kind = "runner"
            elif name in shell:
                kind = "shell:" + ",".join(sorted(shell[name]))
            else:
                kind = "UNKNOWN"
            item.update(runner=os.path.basename(runner), kind=kind)
            if kind == "driver" and item["value"] is not None:
                key = (name, item["value"], tuple(sorted(item["context"].items())))
                cases.setdefault(key, []).append(item)
            rows.append(item)

    with concurrent.futures.ThreadPoolExecutor(args.jobs) as pool:
        futures = {pool.submit(check_value, args.work, name, value, dict(context)): key
                   for key in cases for name, value, context in [key]}
        for future in concurrent.futures.as_completed(futures):
            ok, message = future.result()
            for item in cases[futures[future]]:
                item["status"] = "OK" if ok else "REJECTED"
                item["message"] = message

    bad = 0
    for runner in args.runners:
        base = os.path.basename(runner)
        mine = [row for row in rows if row["runner"] == base]
        print(f"== {base}: {len(mine)} assignments")
        for row in mine:
            status = row.get("status")
            if status is None:
                if row["kind"] == "UNKNOWN":
                    status = "UNKNOWN"
                else:
                    status = "DYNAMIC" if row["value"] is None else "not checked"
            if row["kind"] != "driver" and status != "UNKNOWN":
                status = f"{status} ({row['kind']})"
            flag = status.startswith(("UNKNOWN", "REJECTED"))
            if flag and row.get("noted"):
                status = status.replace("REJECTED", "REJECTED (noted in the runner: port-note)")
            bad += flag and not row["comment"] and not row.get("noted")
            if flag or status.startswith("DYNAMIC") or row["kind"] != "driver":
                note = f"  -> {row.get('message', '')}" if status.startswith("REJECTED") else ""
                mark = "#" if row["comment"] else " "
                print(f"  {mark} l.{row['line']:<4d} {row['name']}={row['raw']}  {status}{note}")
        ok = sum(1 for row in mine if row.get("status") == "OK")
        print(f"   {ok} accepted by the driver")
    if args.json:
        with open(args.json, "w") as handle:
            json.dump(rows, handle, indent=1, default=str)
    print(f"{bad} UNKNOWN/REJECTED outside comments" if bad else "no UNKNOWN or REJECTED switch outside comments")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
