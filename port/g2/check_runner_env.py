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
  validates every switch at import, which is where an unported value (``CGOLS_RIEMANN=hllce``,
  ``CGOLS_FV_FOFC=stepstart``) fails loudly. No run starts and no IC is built.
  The checks of a chemistry runner (``CGOLS_CHEMISTRY=1``) build the network and its kernel: run this script with the
  chemistry environment (diffrax, gradsolve, warp-lang) for them. The network file and the KROME data, which the
  runners set through shell expansions, are taken from ``CHEM_NETWORK`` / ``CHEM_KROME_DATA`` (default: the files of
  compgpu12 that ``run_chemistry_local.sh`` names).
  Multi-process settings are checked in one process (``CGOLS_DISTRIBUTED=0``, no ``SLURM_NTASKS``); the CPU device
  count is the product of a literal ``CGOLS_SHARD_SPLIT``. Values with other shell expansions are DYNAMIC (only the
  name is checked).

    JAX_PLATFORMS=cpu PYTHONPATH=<worktree>/pytests/self_gravity/cgols/gpuq/autocvd_shim:<worktree> \\
        python port/g2/check_runner_env.py --work /scratch/dir pytests/self_gravity/cgols/run_*.sh

``--work`` (created, must not exist) holds the driver copy the checks import (its import creates nothing, but any file
it might write lands there). Exit code 1 if a non-comment assignment is UNKNOWN or REJECTED, unless the runner carries
a ``# port-note: NAME=VALUE <why>`` line for a value on that command line (a refusal it knows about and documents).

Also asserted (exit 1 otherwise):

* every file a runner or a Python script of the cgols folder names (Python scripts and shell files it runs or
  sources, sibling modules it imports) is tracked on the branch, except ``KNOWN_ABSENT`` (with the reason);
* ``--tag-dry-run PREFIX`` (``--tag-runners ...``): each runner runs on a copy of the cgols folder under ``--work``
  with stub ``python``/``srun``/``timeout``/``ssh``/``nvidia-smi``/Slurm commands (nothing starts, no remote access)
  and ``CGOLS_TAG_PREFIX=PREFIX``; every cgols.py call must carry an explicit ``CGOLS_RUN_TAG`` starting with PREFIX,
  every resume folder and every tag handed to a comparison script must carry it too.
  Name the runners with ``--tag-runners``: ``ckpt1024_test.sh`` waits for ever for its IC file here.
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

#: The files of a chemistry run that are not part of the repository (the runners set them through shell expansions).
CHEMISTRY_FILES = {
    "CGOLS_CHEM_NETWORK": os.environ.get(
        "CHEM_NETWORK", "/export/scratch/bschuber/krome_networks/react_galaxy_ism_plus_cr_fuv_savin"
    ),
    "CGOLS_CHEM_KROME_DATA": os.environ.get("CHEM_KROME_DATA", "/export/scratch/lbranca/krome/data"),
}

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
    if env.get("CGOLS_CHEMISTRY") == "1":
        for switch, path in CHEMISTRY_FILES.items():
            env.setdefault(switch, path)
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


# ----------------------------------------------------------------------------------------------------------------
# Files the scripts name (review G2, M1): every script, sourced file or sibling module must be on the branch.
# ----------------------------------------------------------------------------------------------------------------

#: Named files that may be absent, with the reason (checked: the name is only reached where the reason says).
KNOWN_ABSENT = {}
FILE_TOKEN = re.compile(r"(?<![A-Za-z0-9_./${}-])(?:\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?/)?"
                        r"((?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.(py|sh|yaml|yml|json|csv|tsv|txt|toml))\b")
# in Python only quoted names count (a path in code, not a mention in prose)
QUOTED_FILE_TOKEN = re.compile(r"[\"']()((?:[A-Za-z0-9_.-]+/)*[A-Za-z0-9_][A-Za-z0-9_.-]*\.(py|sh|yaml|yml|json|csv|tsv|txt|toml))[\"']")
SCRIPT_DIR_VARIABLES = {"HERE", "SLURM_SUBMIT_DIR", "CGOLS_DIR", "C"}
IMPORT = re.compile(r"^\s*(?:import|from)\s+([A-Za-z_][\w.]*)", re.M)
SIBLING_PREFIX = re.compile(r"(?:cgols|merge|hlo)_?\w*")


def tracked_files(ref=None):
    """Files of the checked-out commit (or of ``ref``, e.g. ``origin/main``), relative to the worktree."""
    command = ["git", "-C", WORKTREE, "ls-files"] if ref is None else ["git", "-C", WORKTREE, "ls-tree", "-r",
                                                                       "--name-only", ref]
    listing = subprocess.run(command, capture_output=True, text=True, check=True)
    return set(listing.stdout.split())


def missing_references(paths, main_files=()):
    """[(file, line, name, why)] of every file a script names that is not tracked on the branch.

    Python and shell files a runner names (runs, sources, hands to ``python``) must be tracked; so must the sibling
    modules a Python script imports. Data/config files (yaml, json, csv, txt, ...) are mostly outputs, so they count
    only when ``main_files`` (main's tracked files) has them: a file main ships and the branch lacks.
    """
    tracked = tracked_files()
    main_files = set(main_files)
    missing = []
    for path in paths:
        relative_dir = os.path.relpath(os.path.dirname(os.path.abspath(path)), WORKTREE)
        default_roots = [relative_dir, os.path.relpath(CGOLS_DIR, WORKTREE), "."]
        text = open(path, errors="replace").read()
        if path.endswith(".sh"):
            pieces = [(number, line.split(" #", 1)[0]) for number, line, comment in logical_lines(text) if not comment]
        else:
            pieces = [(number + 1, line) for number, line in enumerate(text.splitlines())
                      if not line.lstrip().startswith("#")]
            for module in sorted(set(IMPORT.findall(text))):
                # a sibling module or package (``cgols_x``, ``paper_exports.export``): module path or package path
                stem = module.replace(".", "/")
                names = [stem + ".py", stem + "/__init__.py"]
                where = {os.path.normpath(os.path.join(root, n)) for root in default_roots for n in names}
                if where & tracked or os.path.basename(names[0]) in KNOWN_ABSENT:
                    continue
                if where & main_files or SIBLING_PREFIX.fullmatch(module.split(".")[0]):
                    missing.append((path, 0, names[0], "imported, not on the branch"))
        token = FILE_TOKEN if path.endswith(".sh") else QUOTED_FILE_TOKEN
        for number, code in pieces:
            for variable, name, extension in token.findall(code):
                if variable == "REPO":
                    roots = ["."]
                elif variable in SCRIPT_DIR_VARIABLES:
                    roots = [relative_dir]
                elif variable:
                    continue  # another variable (the runner's own output folder, a queue folder): run time only
                else:
                    roots = default_roots
                if os.path.basename(name) == os.path.basename(path) or os.path.basename(name) in KNOWN_ABSENT:
                    continue
                candidates = {os.path.normpath(os.path.join(root, name)) for root in roots}
                if candidates & tracked:
                    continue
                if extension in ("py", "sh") and path.endswith(".sh"):
                    missing.append((path, number, name, "named by the runner, not on the branch"))
                elif candidates & main_files:
                    missing.append((path, number, name, "main ships it, the branch does not"))
    return missing


# ----------------------------------------------------------------------------------------------------------------
# Run-tag dry run (review G2, O2): run the runners with stub commands and record every tag they would use.
# ----------------------------------------------------------------------------------------------------------------

STUB_PYTHON = r'''#!/bin/bash
# Stub python: records the call (argv, cwd, CGOLS_* env), consumes heredoc input, starts nothing.
if [ "${1:-}" = "-" ]; then cat > /dev/null 2>&1 || true; exit 0; fi
if [ "${1:-}" = "-c" ]; then exit 0; fi
"$REAL_PYTHON" - "$@" <<'EOF'
import json, os, subprocess, sys
import numpy as np
argv = sys.argv[1:]
env = {k: v for k, v in os.environ.items() if k.startswith("CGOLS_") or k in ("PROBE_OUT",)}
record = {"argv": argv, "cwd": os.getcwd(), "env": env}
script = os.path.basename(argv[0]) if argv else ""
if script in ("cgols.py", "cgols_vl2_probe.py") or "cgols.py" in argv:
    tag = os.environ.get("CGOLS_RUN_TAG")
    if tag is not None:  # leave what a run leaves (tiny), so the runner's restart and compare branches are reached
        for step in (1, 2, 3, 4):
            os.makedirs(os.path.join("data", f"cgols_checkpoints{tag}", str(step)), exist_ok=True)
        os.makedirs(os.path.join("data", "final"), exist_ok=True)
        # a different state per tag, so a runner's "do two launches differ?" branch runs its comparison too
        value = 1 + sum(map(ord, tag)) % 97
        np.save(os.path.join("data", "final", f"cgols_final_state{tag}.npy"), np.full((6, 2, 2, 2), value, np.float32))
        os.makedirs(f"cgols_snapshots{tag}", exist_ok=True)
        np.savez(os.path.join(f"cgols_snapshots{tag}", "frame_0000.npz"), time_myr=0.0, rho=np.ones(2))
elif script == "compare.py":  # the runner's own comparison: run it for real on what the stub runs left
    done = subprocess.run([os.environ["REAL_PYTHON"], *argv], capture_output=True, text=True)
    record["output"] = done.stdout + done.stderr
    record["returncode"] = done.returncode
with open(os.environ["DRY_LOG"], "a") as log:
    log.write(json.dumps(record) + "\n")
EOF
'''
STUB_PASS = "#!/bin/bash\nexit 0\n"
STUB_SRUN = r'''#!/bin/bash
# Stub srun: drop the options, run the command here.
while [ $# -gt 0 ]; do case "$1" in --*) shift ;; -*) shift 2 ;; *) break ;; esac; done
exec "$@"
'''
STUB_TIMEOUT = r'''#!/bin/bash
# Stub timeout: drop the options and the limit, run the command.
while [ $# -gt 0 ]; do case "$1" in -s|-k) shift 2 ;; --*) shift ;; *) break ;; esac; done
shift
exec "$@"
'''
STUB_SSH = "#!/bin/bash\necho 'stub ssh: no remote access in the dry run' >&2\nexit 255\n"


#: Runners that take their run tag from the caller: arguments and environment of the dry run.
TAG_RUNNER_ARGUMENTS = {"run_chemistry_local.sh": ["0", "256", "1", "60", "_chem256"]}
TAG_RUNNER_ENVIRONMENT = {"run_horeka_chemistry.sh": {"CGOLS_RUN_TAG": "_chem256"}}


def tag_dry_run(runners, prefix, work, extra_env=None):
    """Run each runner on a copy of the cgols folder with stub commands; return [(runner, problem)] and the calls."""
    import tempfile

    stubs = os.path.join(work, "stubs")
    os.makedirs(stubs)
    for name, body in (("python", STUB_PYTHON), ("python3", STUB_PYTHON), ("srun", STUB_SRUN),
                       ("timeout", STUB_TIMEOUT), ("ssh", STUB_SSH), ("nvidia-smi", STUB_PASS),
                       ("scontrol", STUB_PASS), ("squeue", STUB_PASS), ("sacct", STUB_PASS), ("sbatch", STUB_PASS),
                       ("module", STUB_PASS), ("ws_find", STUB_PASS), ("sleep", STUB_PASS)):
        with open(os.path.join(stubs, name), "w") as handle:
            handle.write(body)
        os.chmod(os.path.join(stubs, name), 0o755)
    problems, calls_by_runner = [], {}
    for runner in runners:
        base = os.path.basename(runner)
        root = tempfile.mkdtemp(prefix=f"{base}_", dir=work)
        copy = os.path.join(root, "pytests", "self_gravity", "cgols")
        shutil.copytree(CGOLS_DIR, copy, symlinks=True,
                        ignore=shutil.ignore_patterns("data", "cgols_logs", "cgols_snapshots*", "figures", "__pycache__"))
        os.makedirs(os.path.join(root, "data"))
        os.symlink(os.path.join(root, "data"), os.path.join(copy, "data"))
        log = os.path.join(root, "calls.jsonl")
        env = {
            "PATH": stubs + ":/usr/bin:/bin", "HOME": os.path.join(root, "home"), "REAL_PYTHON": sys.executable,
            "DRY_LOG": log, "CGOLS_SITE": "local", "CGOLS_TAG_PREFIX": prefix, "SLURM_JOB_ID": "dry",
            "SLURM_SUBMIT_DIR": copy, "SLURM_JOB_NODELIST": "dry-node", "SLURM_JOB_PARTITION": "dry",
            "SLURM_NNODES": "1", "SLURM_NTASKS": "4", "CGOLS_DIM": "256", "CGOLS_RUN_TAG": "",
            "JAX_PLATFORMS": "cpu",
            "CHEM_PYTHON": os.path.join(stubs, "python"),  # run_chemistry_local.sh names its interpreter
        }
        env.pop("CGOLS_RUN_TAG")
        env.update(TAG_RUNNER_ENVIRONMENT.get(base, {}))
        env.update(extra_env or {})
        os.makedirs(env["HOME"])
        result = subprocess.run(["bash", os.path.join(copy, base), *TAG_RUNNER_ARGUMENTS.get(base, [])], cwd=copy, env=env, capture_output=True, text=True, stdin=subprocess.DEVNULL,
                                timeout=600)
        calls = [json.loads(line) for line in open(log)] if os.path.exists(log) else []
        calls_by_runner[base] = calls
        driver_calls = [c for c in calls if any(os.path.basename(a) == "cgols.py" for a in c["argv"][:2])]
        if not calls:
            problems.append((base, f"no python call recorded (exit {result.returncode}): "
                                   f"{result.stderr.strip().splitlines()[-1:]}"))
        for call in calls:
            script = os.path.basename(call["argv"][0]) if call["argv"] else "?"
            tag = call["env"].get("CGOLS_RUN_TAG")
            if call in driver_calls:
                if tag is None:
                    if prefix:  # with no prefix a runner may keep the driver's default tag (run_dev.sh does)
                        problems.append((base, f"{script} runs with the driver's default tag (CGOLS_RUN_TAG unset)"))
                elif not tag.startswith(prefix):
                    problems.append((base, f"{script} runs with CGOLS_RUN_TAG={tag!r}"))
                restart = call["env"].get("CGOLS_RESTART_FROM", "")
                if restart and restart != "latest" and prefix not in os.path.basename(restart.rstrip("/")):
                    problems.append((base, f"resumes from {restart!r}, a folder without the prefix"))
            else:
                for argument in call["argv"][1:]:
                    if re.fullmatch(r"_[A-Za-z0-9_]+", argument) and not argument.startswith(prefix):
                        problems.append((base, f"{script} is given the tag {argument!r}"))
            if script == "compare.py":
                output = call.get("output", "")
                if call.get("returncode") or re.search(r"missing|Traceback|No such file", output):
                    problems.append((base, f"compare.py does not find the runs it compares: {output.strip()[-300:]}"))
            probe_out = call["env"].get("PROBE_OUT")
            if probe_out and script == "_dist_callback_probe.py" and prefix not in os.path.basename(probe_out):
                problems.append((base, f"the probe clears {probe_out!r}"))
    return problems, calls_by_runner


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runners", nargs="+")
    parser.add_argument("--work", required=True, help="scratch folder for the driver copy (must not exist)")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--json", help="write the full result table here")
    parser.add_argument("--also-scan", action="append", default=[],
                        help="further folders whose *.py count as 'other scripts' (e.g. main's cgols folder)")
    parser.add_argument("--main-ref", default="origin/main",
                        help="git ref of main whose tracked data/config files must be on the branch when named "
                        "('' to skip)")
    parser.add_argument("--tag-dry-run", metavar="PREFIX",
                        help="also run the runners with stub commands and CGOLS_TAG_PREFIX=PREFIX, and require every "
                        "run tag and every tag-derived path to carry it")
    parser.add_argument("--tag-runners", nargs="*", default=None,
                        help="the runners for --tag-dry-run (default: all runners given)")
    args = parser.parse_args()
    if os.path.exists(args.work):
        raise SystemExit(f"{args.work} exists")
    os.makedirs(args.work)
    for name in ("cgols.py", "cgols_chemistry.py"):  # the driver and its chemistry set-up (CGOLS_CHEMISTRY=1)
        shutil.copy(os.path.join(CGOLS_DIR, name), args.work)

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

    # Every file the scripts name is on the branch (the runners given and every Python script of the cgols folder).
    named = list(args.runners) + sorted(glob.glob(os.path.join(CGOLS_DIR, "*.py"))
                                        + glob.glob(os.path.join(CGOLS_DIR, "*", "*.py")))
    missing = missing_references(named, tracked_files(args.main_ref) if args.main_ref else ())
    for path, number, name, why in missing:
        print(f"MISSING FILE {os.path.relpath(path, WORKTREE)}:{number}: {name} ({why})")
    print(f"{len(missing)} named files missing" if missing else
          f"every file named by the {len(named)} scripts is on the branch "
          f"(known absent: {', '.join(sorted(KNOWN_ABSENT)) or 'none'})")
    bad += len(missing)

    if args.tag_dry_run is not None:
        runners = args.tag_runners if args.tag_runners is not None else args.runners
        problems, calls = tag_dry_run(runners, args.tag_dry_run, os.path.join(args.work, "tag_dry_run"))
        for runner in runners:
            base = os.path.basename(runner)
            tags = sorted({c["env"].get("CGOLS_RUN_TAG", "<default>") for c in calls.get(base, [])
                           if any(os.path.basename(a) == "cgols.py" for a in c["argv"][:2])})
            print(f"TAGS {base} (prefix {args.tag_dry_run!r}): {len(calls.get(base, []))} python calls; "
                  f"driver tags {' '.join(tags) if tags else '-'}")
        for base, problem in problems:
            print(f"TAG PROBLEM {base}: {problem}")
        print(f"{len(problems)} tag problems" if problems else
              f"with CGOLS_TAG_PREFIX={args.tag_dry_run!r} every run tag and tag-derived path carries the prefix")
        bad += len(problems)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
