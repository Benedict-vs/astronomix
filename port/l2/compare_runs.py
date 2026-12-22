"""
L2 of the port (PORT_SPEC section 5): every full CGOLS run on our main next to the same run on the port.

Reads what the runs left on disk (frames, logs, clusters.npz, checkpoints or the caches of the analysis scripts) and
writes, to ``--out``:

    RESULTS.md     a summary line and a table per run: reference, port, difference, run-to-run scatter
    results.json   every number, and the outflow series
    figures/       per run: outflow rate vs time, z-axis profiles, edge-on slices (reference, port, ratio)

    JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python port/l2/compare_runs.py --out <dir>

Definitions, inputs and options: ``port/l2/README.md``. CPU only; no solver runs. A number that one side does not
have is written as missing with the reason, never left out.
"""

# ruff: noqa: E402

# general
import argparse
import glob
import json
import math
import multiprocessing
import os
import re
import sys
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field

# The GPUs of the node belong to other users, and the imports below reach JAX.
os.environ["JAX_PLATFORMS"] = "cpu"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPOSITORY = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CGOLS = os.path.join(REPOSITORY, "pytests", "self_gravity", "cgols")
sys.path[:0] = [REPOSITORY, CGOLS]

# numerics
import numpy as np

# plotting
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# the plane-outflow definition of the CGOLS analysis (numpy + matplotlib only)
from cgols_fv_riemann import net_outflow

MAIN_CGOLS = "/export/home/bschuber/astronomix/pytests/self_gravity/cgols"
PORT_CGOLS = "/export/scratch/bschuber/worktrees/port_l2/pytests/self_gravity/cgols"
KI02_CACHES = "/export/scratch/bschuber/diagnostics/ki02_keep"

# -------------------------------------------------------------
# =============== ↓ Constants of the runs ↓ ===================
# -------------------------------------------------------------

NUM_FRAMES = 61
END_MYR = 75.0
LATE_START_MYR = 40.0
#: Frames of a run without checkpoints come at the first step past the frame time (cgols_seed_scatter.window).
TIME_MARGIN_MYR = 0.2
PLANE_KPC = 5.0
BOX_XY_KPC, BOX_Z_KPC = 10.0, 20.0
#: kpc / (100 km/s) in Myr (cgols_fv_vs_fd.CODE_TIME_MYR); the code mass is 1e6 Msun, the code length 1 kpc.
CODE_TIME_MYR = 9.7779222
KPC_CM = 3.0856775814913673e21
HYDROGEN_MASS_MSUN = 1.6735328e-24 / 1.988409870698051e33
#: Mean molecular weight behind the temperature of the frames (cgols.physical_temperature).
FRAME_MU = 0.6
DENSITY_FLOOR, PRESSURE_FLOOR = 1e-4, 1e-5  # cgols.py: minimum_density, minimum_pressure (code units)

#: Feedback schedule (cgols.build_cgols_wind_params; paper_exports/paper1_numbers.py): Myr, Msun/yr.
SCHEDULE_MYR = np.array([0.0, 5.0, 5.0, 10.0, 40.0, 45.0])
SCHEDULE_MDOT = np.array([0.0, 0.0, 1.5, 12.0, 12.0, 1.5])

#: |z| of the plane fluxes in the convergence3d records (cgols_convergence_3d.HEIGHTS_KPC).
RECORD_HEIGHTS_KPC = np.array([0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0])

LOOK_PERCENT = 10.0
ELEMENT_ERROR_LIMIT = 1e-6  # above this the driver prints "the composition of some cells is WRONG"


@dataclass(frozen=True)
class RunSpec:
    """One comparison run: where the reference lives and what applies to it."""

    ref_tag: str
    model: str
    title: str
    ref_console: str = ""
    caches: dict = field(default_factory=dict)
    #: (label, frame directory or None, diag log or None) of repeats of the reference, relative to the CGOLS folder
    repeats: tuple = ()
    repeats_text: str = ""
    note: str = ""


def _diagnostics(tag):
    return tag, f"cgols_snapshots_diagnostics/{tag}", f"cgols_logs/diagnostics/cgols_diag_{tag}.log"


def _nsweep(tag):
    return tag, f"cgols_snapshots_Nsweep/{tag}", f"cgols_logs/modelC_Nsweep/cgols_diag_{tag}.log"


def _studies(tag, shells=True):
    caches = {"planes": f"data/studies/convergence3d_v3_{tag}.npz"}
    if shells:
        caches["shells"] = f"data/studies/shells_v2_{tag}.npz"
    return caches


RUNS = {
    "A256": RunSpec(
        "_A256", "A", "model A (no cooling), 256 x 256 x 512, finite differences", caches=_studies("A256"),
        repeats=tuple(_diagnostics(f"A256s{seed}") for seed in (1, 2, 3)),
        repeats_text="4 runs: the reference and three with 0.1 % noise in the initial conditions",
    ),
    "B256": RunSpec(
        "_B256", "B", "model B (KI02 cooling + FUV heating), 256 x 256 x 512, finite differences",
        caches={"wind": f"{KI02_CACHES}/wind_measure_B256.npz"},
        repeats=(("B256cost", None, "cgols_logs/cgols_diag_B256cost.log"),),
        repeats_text="2 runs: the reference and its repeat _B256cost with the Pallas cooling (log only, no frames)",
        note="The 16.4 h of the reference are the old cooling kernel. On the current one main needs 0.116 s/step "
             "(_B256cost: 8,534 steps, 987 s, no checkpoints; cost/COST_TABLE.md).",
    ),
    "C256": RunSpec(
        "_C256", "C", "model C (16 star clusters, no cooling), 256 x 256 x 512, finite differences",
        caches=_studies("C256", shells=False),
        repeats=(_nsweep("C256s2"), _nsweep("C256s3")),
        repeats_text="3 runs with different random cluster positions; larger than the scatter at fixed positions, "
                     "which is what the port should be held to and which is not measured",
        note="No console log of the reference exists. cost/COST_TABLE.md quotes 34 min (0.179 s/step, one H200) "
             "from a session note.",
    ),
    "A512": RunSpec(
        "_A512", "A", "model A (no cooling), 512 x 512 x 1024, finite differences", caches=_studies("A512"),
        repeats=(("A512s1", "cgols_snapshots_A512s1", "cgols_logs/cgols_diag_A512s1.log"),),
        repeats_text="2 runs: the reference and one with 0.1 % noise in the initial conditions",
    ),
    "B512": RunSpec(
        "_B512", "B", "model B (KI02 cooling + FUV heating), 512 x 512 x 1024, finite differences",
        caches={"wind": f"{KI02_CACHES}/wind_measure_B512.npz"},
        note="The frames and logs of the reference are on JARVIS: pass --ref-frames, --ref-diag and --ref-console.",
    ),
    "A512fv": RunSpec(
        "_A512fvf32", "A", "model A (no cooling), 512 x 512 x 1024, finite volumes",
        caches=_studies("A512fvf32", shells=False),
        repeats=(
            ("A512fvf64", "cgols_snapshots_A512fvf64", "cgols_logs/cgols_diag_A512fvf64.log"),
            _diagnostics("A512fv"),
        ),
        repeats_text="3 runs: the reference, the same in float64, and an earlier float32 run without checkpoints",
    ),
    "chem256fuv": RunSpec(
        "_chem256fuv_v3", "chem", "model B with the chemical network in place of the cooling curve, "
        "256 x 256 x 512, finite differences, float64", ref_console="cgols_logs/run_chem256fuv_v3.out",
    ),
}  # fmt: skip


# -------------------------------------------------------------
# =============== ↓ One side of a comparison ↓ ================
# -------------------------------------------------------------


class Missing(Exception):
    """A number that cannot be computed, with the reason (also stored in place of the number)."""

    def __str__(self):
        return self.args[0]


@dataclass
class Side:
    """The files of one run, and what has been read from them."""

    name: str
    frames_dir: str
    diag: str
    console: str
    caches: dict = field(default_factory=dict)
    checkpoints: str = ""
    model: str = "A"

    def __post_init__(self):
        self.files, self.times, self.unreadable = [], np.array([]), []
        self.arrays_of_frame = {}
        self.log = None
        self.records = {}
        self.unmeasured = 0  # checkpoints that could not be read
        self.scan_frames()

    def scan_frames(self):
        """Frame files sorted by their time; a file that cannot be opened (still being written) is set aside."""
        found = []
        for path in sorted(glob.glob(os.path.join(self.frames_dir, "frame_*.npz"))):
            try:
                with np.load(path) as frame:
                    self.arrays_of_frame[path] = set(frame.files)
                    if "time_myr" not in frame.files:
                        self.unreadable.append(f"{os.path.basename(path)} (no time_myr)")
                        continue
                    found.append((float(frame["time_myr"]), path))
            except (OSError, ValueError, EOFError, zipfile.BadZipFile) as error:
                self.unreadable.append(f"{os.path.basename(path)} ({type(error).__name__})")
        found.sort()
        self.times = np.array([time for time, _ in found])
        self.files = [path for _, path in found]

    @property
    def last_myr(self):
        return float(self.times[-1]) if len(self.times) else float("nan")

    @property
    def complete(self):
        return len(self.files) >= NUM_FRAMES and self.last_myr >= END_MYR - TIME_MARGIN_MYR

    def frame_index(self, time_myr):
        if not self.files:
            raise Missing("no frames")
        return int(np.argmin(np.abs(self.times - time_myr)))

    def array(self, index, key):
        """One array of one frame, float64."""
        path = self.files[index]
        if key not in self.arrays_of_frame[path]:
            raise Missing(f"array {key} missing in {os.path.basename(path)}")
        with np.load(path) as frame:
            return np.asarray(frame[key], dtype=np.float64)

    def series(self, key):
        """One array of every frame, stacked in time order."""
        if not self.files:
            raise Missing("no frames")
        lacking = [os.path.basename(path) for path in self.files if key not in self.arrays_of_frame[path]]
        if lacking:
            raise Missing(f"array {key} missing in {len(lacking)} of {len(self.files)} frames (first: {lacking[0]})")
        return np.stack([self.array(index, key) for index in range(len(self.files))])

    def outflow(self, key="mdot_z", height_kpc=PLANE_KPC):
        """Net outflow [Msun/yr] through both planes |z| = height, per frame (cgols_fv_riemann.net_outflow)."""
        return net_outflow([{"mdot_z": profile} for profile in self.series(key)], height_kpc)


# -------------------------------------------------------------
# ======================= ↓ Logs ↓ ============================
# -------------------------------------------------------------

DIAG_LINE = re.compile(
    r"\[diag\] t=(\S+)\s+min_rho=(\S+)\s+min_P=(\S+)\s+max\|v\|=(\S+)\s+max_T\(code\)=(\S+)"
    r"(?:\s+max_rho=([^@\s]+)(?:@\([^)]*\))?)?(?:\s+mass=(\S+) dM=\S+)?"
)


def read_diag(path):
    """
    The per-step log of a run: arrays ``t_myr``, ``min_rho``, ``min_p``, ``mass``, and ``nan_lines``, ``restarts``.

    The line format is the same on main and on the port. The steps that a restarted leg took again replace the
    ones of the leg before it.
    """
    if not path or not os.path.exists(path):
        raise Missing(f"no diag log ({path or 'none given'})")
    rows, nan_lines, restarts = [], 0, 0
    with open(path) as handle:
        for line in handle:
            match = DIAG_LINE.search(line)
            if not match:
                continue
            nan_lines += "NaN/inf" in line
            values = [float(v) if v is not None else math.nan for v in match.groups()]
            if rows and values[0] <= rows[-1][0]:
                restarts += 1
                while rows and rows[-1][0] >= values[0]:
                    rows.pop()
            rows.append(values)
    if not rows:
        raise Missing(f"no [diag] line in {path}")
    table = np.array(rows)
    return dict(
        t_myr=table[:, 0] * CODE_TIME_MYR, min_rho=table[:, 1], min_p=table[:, 2], mass=table[:, 6],
        nan_lines=nan_lines, restarts=restarts,
    )  # fmt: skip


def read_console(path):
    """Wall time [s] (summed over the legs in the file), GPU type, configuration lines and chemistry warnings."""
    if not path or not os.path.exists(path):
        raise Missing(f"no console log ({path or 'none given'})")
    with open(path, errors="replace") as handle:
        text = handle.read().replace("\r", "\n")
    walls = [(float(s), int(n)) for s, n in re.findall(r"time_integration wall time: ([\d.]+) s .*? on (\d+) GPU", text)]
    gpu = re.search(r"NVIDIA [A-Z]+\d+\w*|\b[HB]200\b", text)
    return dict(
        wall_s=sum(s for s, _ in walls) if walls else None,
        legs=len(walls),
        num_gpus=walls[-1][1] if walls else None,
        gpu=gpu.group(0) if gpu else None,
        step_retry=(re.search(r"step retry (on|off)", text) or [None, None])[1],
        composition_warnings=len(re.findall(r"some cells is WRONG", text)),
        unfinished_lines=len(re.findall(r"did not reach the end", text)),
        nan_lines=len(re.findall(r"NaN/inf", text)),
    )


def halved_steps(t_myr, frame_times):
    """
    Steps at most 0.55 of both neighbours and not cut short by a frame time: the trace a step retry would leave.

    The step retry (port only) halves the step until the state is admissible and prints nothing.
    """
    dt = np.diff(t_myr)
    if len(dt) < 3:
        return 0
    short = (dt[1:-1] < 0.55 * dt[:-2]) & (dt[1:-1] < 0.55 * dt[2:])
    ends = t_myr[2:-1]
    grid = np.arange(NUM_FRAMES) * END_MYR / (NUM_FRAMES - 1)
    if len(frame_times):
        grid = np.concatenate([grid, frame_times])
    at_frame = np.min(np.abs(ends[:, None] - grid[None, :]), axis=1) < 2e-3 if short.any() else np.zeros_like(short)
    return int(np.sum(short & ~at_frame))


# -------------------------------------------------------------
# ============ ↓ Numbers from the full 3D states ↓ ============
# -------------------------------------------------------------

#: What each kind of 3D record is, for the reasons in the table.
RECORD_KINDS = {
    "planes": "plane fluxes (cgols_convergence_3d.py)",
    "shells": "fluxes through the box faces (cgols_shell_fluxes.py)",
    "wind": "outflow by temperature (cgols_b_wind.py)",
}


def kinds_of_model(model):
    return ("planes", "shells", "wind") if model == "B" else ("planes", "shells")


def read_cache(kind, path):
    """``{time [Myr]: record}`` of a cache written by one of the analysis scripts."""
    with np.load(path, allow_pickle=True) as data:
        if kind == "wind":
            times, mdot = data["t"], data["mdot"]
            below = data["below"] if "below" in data.files else None
            return {
                round(float(t), 2): dict(cold=float(mdot[i, 1, 0]), total=float(mdot[i, 1].sum()),
                                         below_2e4=None if below is None else float(below[i, 1, 3]))
                for i, t in enumerate(times)
            }  # fmt: skip
        records = data["records"].item()
    return {round(float(r["time_myr"]), 2): reduce_record(kind, r) for r in records.values()}


def reduce_record(kind, record):
    """The few numbers used here of one convergence3d / shells record."""
    if kind == "planes":
        plane = int(np.argmin(np.abs(RECORD_HEIGHTS_KPC - PLANE_KPC)))
        return dict(edot=float(np.sum(record["edot_net"][plane])), mdot=float(np.sum(record["mdot_net"][plane])))
    return dict(leaving=float(np.sum(record["side_mdot_net_z"]) + np.sum(record["cap_mdot_net"])))


def checkpoint_steps(directory):
    """``{step: (path, mtime)}`` of the finished checkpoints below ``directory``."""
    steps = {}
    for path in glob.glob(os.path.join(directory, "[0-9]*")):
        marker = os.path.join(path, "_CHECKPOINT_METADATA")
        if os.path.basename(path).isdigit() and os.path.exists(marker):
            steps[int(os.path.basename(path))] = (os.path.abspath(path), os.path.getmtime(marker))
    return steps


def measure_step(job):
    """Measure one checkpoint with the functions of the analysis scripts (runs in a worker process)."""
    path, kinds = job
    import cgols_convergence_3d

    out = {}
    time = float(cgols_convergence_3d._open(path, "time").read().result()) * cgols_convergence_3d.CODE_TIME_MYR
    for kind in kinds:
        if kind == "planes":
            out[kind] = reduce_record(kind, cgols_convergence_3d.measure_checkpoint(path))
        elif kind == "shells":
            import cgols_shell_fluxes

            out[kind] = reduce_record(kind, cgols_shell_fluxes.measure_checkpoint(path))
        else:
            import cgols_b_wind

            mdot, _, below, _, _ = cgols_b_wind.measure((path, 0, 1))
            out[kind] = dict(cold=float(mdot[1, 0]), total=float(mdot[1].sum()), below_2e4=float(below[1, 3]))
    return round(time, 2), out


def measure_checkpoints(side, cache_file, workers):
    """
    ``{kind: {time: record}}`` of every checkpoint of a run; measured ones are kept in ``cache_file``.

    An entry is used again only for the same checkpoint (path and time of writing).
    """
    kinds = kinds_of_model(side.model)
    cache = {}
    if os.path.exists(cache_file):
        with open(cache_file) as handle:
            cache = json.load(handle)
    steps = checkpoint_steps(side.checkpoints)
    wanted = {f"{path}@{mtime}": path for path, mtime in steps.values()}
    todo = {key: path for key, path in wanted.items() if key not in cache or set(kinds) - set(cache[key]["records"])}
    if todo:
        print(f"  {side.name}: measuring {len(todo)} checkpoints in {side.checkpoints}", flush=True)
        os.makedirs(os.path.dirname(cache_file), exist_ok=True)
        # spawn: the imports of the analysis scripts start JAX threads
        with ProcessPoolExecutor(min(workers, len(todo)), mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = {pool.submit(measure_step, (path, kinds)): key for key, path in todo.items()}
            for future in as_completed(futures):
                try:
                    time, records = future.result()
                except Exception as error:  # a checkpoint pruned or still being written while it is read
                    side.unmeasured += 1
                    print(f"  WARNING: {todo[futures[future]]} not measured: {error}", flush=True)
                    continue
                cache[futures[future]] = dict(time=time, records=records)
                with open(cache_file + ".tmp", "w") as handle:
                    json.dump(cache, handle)
                os.replace(cache_file + ".tmp", cache_file)
    entries = [cache[key] for key in wanted if key in cache]
    return {kind: {entry["time"]: entry["records"][kind] for entry in entries} for kind in kinds} if entries else {}


def load_records(side, cache_file, workers):
    """Fill ``side.records`` from the caches of the analysis scripts, else from the checkpoints."""
    if side.checkpoints and os.path.isdir(side.checkpoints):
        side.records = measure_checkpoints(side, cache_file, workers)
    for kind, path in side.caches.items():
        if kind not in side.records and os.path.exists(path):
            side.records[kind] = read_cache(kind, path)


def records_of(side, kind):
    if kind in side.records and side.records[kind]:
        return side.records[kind]
    if side.unmeasured:
        raise Missing(f"{side.unmeasured} checkpoints could not be read (see the output of the script)")
    raise Missing(f"no checkpoints and no cache with the {RECORD_KINDS[kind]}")


# -------------------------------------------------------------
# ===================== ↓ Definitions ↓ =======================
# -------------------------------------------------------------


@dataclass(frozen=True)
class Span:
    """The time range of a comparison: up to ``end``, means over (``start``, ``end``]."""

    start: float
    end: float

    def in_window(self, t):
        t = np.asarray(t, dtype=float)
        return (t > self.start + TIME_MARGIN_MYR) & (t <= self.end + TIME_MARGIN_MYR)

    def until_end(self, t):
        return np.asarray(t, dtype=float) <= self.end + TIME_MARGIN_MYR

    @property
    def label(self):
        return f"{self.start:.0f}-{self.end:.0f} Myr"


def comparison_span(reference, port):
    """(40, 75] Myr for two finished runs; the common time range otherwise (from t = 0 if it ends before 45 Myr)."""
    end = min(reference.last_myr, port.last_myr, END_MYR)
    if end > END_MYR - TIME_MARGIN_MYR:
        end = END_MYR
    return Span(LATE_START_MYR if end >= LATE_START_MYR + 5.0 else 0.0, end)


def injected_mass(end_myr):
    """Mass [1e6 Msun] the feedback schedule injects from 0 to ``end_myr`` (paper1_numbers.injected_total_mass)."""
    t = np.linspace(0.0, end_myr, 750001)
    return float(np.trapezoid(np.interp(t, SCHEDULE_MYR, SCHEDULE_MDOT), t))


def physical_temperature(temperature, model):
    """Temperature [K] of a frame slice; model B carries T / mu(T) taken at mu = 0.6 (cgols.physical_temperature)."""
    if model != "B":
        return temperature
    from astronomix._modules._cooling._cooling_tables import ki02_gf12_temperature

    return np.asarray(ki02_gf12_temperature(temperature / FRAME_MU), dtype=np.float64)


def edge_on_slices(side, index):
    """``(n [cm^-3], T [K])`` of the x-z plane of one frame."""
    return side.array(index, "n_xz"), physical_temperature(side.array(index, "T_xz"), side.model)


def axis_profiles(side, index):
    """
    ``z [kpc]`` and n, T, v_z along the z axis from one frame.

    The strip of cgols_fv_riemann.pinch: the 2 w central columns of the x-z plane (|x| < w dx, w = max(1, nx // 128),
    i.e. 78 pc), arithmetic mean of n; T and v_z weighted with n. On the axis v_z = sign(z) v_r.
    """
    density, temperature = edge_on_slices(side, index)
    radial_velocity = side.array(index, "vr_xz")
    nx, nz = density.shape
    half = max(1, nx // 128)
    strip = slice(nx // 2 - half, nx // 2 + half)
    z = (np.arange(nz) + 0.5) * BOX_Z_KPC / nz - BOX_Z_KPC / 2
    weight = density[strip] / density[strip].sum(axis=0)
    return dict(
        z=z,
        n=density[strip].mean(axis=0),
        T=(weight * temperature[strip]).sum(axis=0),
        v=(weight * radial_velocity[strip]).sum(axis=0) * np.sign(z),
    )


def coarsen(values, shape):
    """Block average onto a coarser grid (integer factors), as cgols_fv_vs_fd._coarsen."""
    if values.shape == tuple(shape):
        return values
    factors = [a // b for a, b in zip(values.shape, shape, strict=True)]
    split = [n for pair in zip(shape, factors, strict=True) for n in pair]
    return values.reshape(split).mean(axis=tuple(range(1, 2 * len(factors), 2)))


def profile_differences(reference, port):
    """
    Largest and median relative difference [%] of the axis profiles.

    n and T: |port - ref| / ref. v_z changes sign: |port - ref| / max |v_z,ref|, without |z| < 0.25 kpc where the
    radial velocity of the frames is no measure of v_z.
    """
    size = min(len(reference["z"]), len(port["z"]))
    out = {}
    for key in ("n", "T", "v"):
        a, b = coarsen(reference[key], (size,)), coarsen(port[key], (size,))
        if key == "v":
            keep = np.abs(coarsen(reference["z"], (size,))) >= 0.25
            relative = np.abs(b - a)[keep] / np.max(np.abs(a[keep]))
        else:
            relative = np.abs(b - a) / np.abs(a)
        out[key] = (100 * float(np.max(relative)), 100 * float(np.median(relative)))
    return out


# -------------------------------------------------------------
# =================== ↓ Numbers of one side ↓ =================
# -------------------------------------------------------------


class Numbers(dict):
    """``key -> value`` or ``key -> Missing``; ``compute`` turns a Missing raised on the way into the entry."""

    def compute(self, keys, function):
        keys = (keys,) if isinstance(keys, str) else keys
        try:
            values = function()
            values = values if isinstance(values, tuple) else (values,)
        except Missing as missing:
            values = (missing,) * len(keys)
        self.update(zip(keys, values, strict=True))


def side_numbers(side, span, common_times=None):
    """
    Every number of the table for one run.

    Args:
        side: The run.
        span: The time range (see :func:`comparison_span`).
        common_times: ``{kind: set of times}`` of the 3D records both runs have; ``None`` takes all of this run.
    """
    out = Numbers()

    def rate():
        series, use, window = side.outflow(), span.until_end(side.times), span.in_window(side.times)
        peak = int(np.argmax(np.where(use, series, -np.inf)))
        return float(np.mean(series[window])), float(series[peak]), float(side.times[peak])

    out.compute(("mdot_mean", "mdot_peak", "mdot_peak_time"), rate)

    def records(kind):
        all_records = records_of(side, kind)
        times = sorted(t for t in all_records if common_times is None or t in common_times.get(kind, ()))
        times = [t for t in times if span.until_end(t)]
        if not times:
            raise Missing(f"no snapshot in common for the {RECORD_KINDS[kind]}")
        return np.array(times), [all_records[t] for t in times]

    def energy():
        times, recs = records("planes")
        edot, window = np.array([r["edot"] for r in recs]), span.in_window(times)
        if not window.any():
            raise Missing(f"no 3D snapshot in {span.label}")
        peak = int(np.argmax(edot))
        return float(edot[window].mean()), float(edot[peak]), float(times[peak]), int(window.sum()), len(times)

    out.compute(("edot_mean", "edot_peak", "edot_peak_time", "edot_window_snapshots", "edot_snapshots"), energy)

    # ---- logs
    try:
        side.log = side.log or read_diag(side.diag)
        log_error = None
    except Missing as missing:
        log_error = missing

    def log():
        if log_error:
            raise log_error
        use = side.log["t_myr"] <= span.end + 1e-2
        if not use.any():
            raise Missing("the diag log does not reach the comparison")
        return side.log, use

    def masses():
        data, use = log()
        first, last = float(data["mass"][0]), float(data["mass"][use][-1])
        if math.isnan(first):
            raise Missing("no mass in the diag log")
        return first, last, first + injected_mass(span.end) - last

    out["mass_injected"] = injected_mass(span.end)
    out.compute(("mass_start", "mass_end", "mass_left"), masses)

    def through_ends():
        flux, use = side.series("mdot_z"), span.until_end(side.times)
        return float(np.trapezoid((flux[:, -1] - flux[:, 0])[use], side.times[use]))

    out.compute("mass_left_ends", through_ends)

    def closure():
        times, recs = records("shells")
        if times[-1] < span.end - TIME_MARGIN_MYR:
            raise Missing(f"the 3D snapshots end at {times[-1]:.1f} Myr")
        rate = np.r_[0.0, [r["leaving"] for r in recs]]
        leaving = float(np.trapezoid(rate, np.r_[0.0, times]))
        if isinstance(out["mass_left"], Missing):
            raise out["mass_left"]
        return leaving, 100.0 * (out["mass_left"] - leaving) / out["mass_injected"], len(times)

    out.compute(("mass_left_measured", "mass_closure_percent", "mass_snapshots"), closure)

    def activity():
        data, use = log()
        t, rho, pressure = data["t_myr"][use], data["min_rho"][use], data["min_p"][use]
        return (
            int(use.sum()), float(np.nanmin(rho)), float(np.nanmin(pressure)),
            int(np.sum(rho <= DENSITY_FLOOR * (1 + 5e-4))), int(np.sum(pressure <= PRESSURE_FLOOR * (1 + 5e-4))),
            int(data["nan_lines"]), halved_steps(t, side.times), int(data["restarts"]),
        )  # fmt: skip

    out.compute(
        ("steps", "min_rho", "min_p", "steps_at_rho_floor", "steps_at_p_floor", "nan_lines", "halved_steps", "restarts"),
        activity,
    )

    def console():
        data = read_console(side.console)
        if data["wall_s"] is None:
            raise Missing("no wall time in the console log (run not finished?)")
        # the wall time is that of the whole log, also when the comparison ends earlier
        return data["wall_s"], log_error or data["wall_s"] / len(side.log["t_myr"])

    out.compute(("wall_s", "s_per_step"), console)

    def console_text(key, absent):
        value = read_console(side.console)[key]
        if value is None:
            raise Missing(absent)
        return value

    out.compute("gpu", lambda: console_text("gpu", "type not in the log"))
    out.compute("step_retry", lambda: console_text("step_retry", "no such switch in the log"))
    out["retries"] = Missing("not logged")
    out["floored_cells"] = Missing("not logged")

    # ---- model B and chemistry
    if side.model == "B":

        def cool(key):
            times, recs = records("wind")
            window = span.in_window(times)
            values = [r[key] for r, keep in zip(recs, window, strict=True) if keep]
            if not values:
                raise Missing(f"no 3D snapshot in {span.label}")
            if any(v is None for v in values):
                raise Missing("this cut is not in the cache of the reference analysis")
            return float(np.mean(values))

        out.compute("cool_outflow", lambda: cool("cold"))
        out.compute("cool_outflow_2e4", lambda: cool("below_2e4"))

    if side.model == "chem":

        def cool_net():
            return float(np.mean(side.outflow("mdot_cool_z")[span.in_window(side.times)]))

        out.compute("cool_outflow_net", cool_net)

        def element_error():
            errors = side.series("element_error")[span.until_end(side.times)]
            return float(np.max(errors))

        out.compute("element_error", element_error)
        for form, atoms in (("HI", 1), ("HII", 1), ("H2", 2)):

            def hydrogen(form=form, atoms=atoms):
                column = side.array(side.frame_index(span.end), f"N_{form}_xz")
                cell_area = (BOX_XY_KPC / column.shape[0] * KPC_CM) ** 2
                return float(column.sum() * cell_area * atoms * HYDROGEN_MASS_MSUN / 1e6)

            out.compute(f"mass_{form}", hydrogen)

        def carbon():
            last = side.frame_index(span.end)
            hydrogen_density = side.array(last, "n_H_xz")
            return float(np.sum(side.array(last, "x_Cp_xz") * hydrogen_density) / np.sum(hydrogen_density))

        out.compute("cplus_plane", carbon)
        out["mass_CO"] = Missing("CO is not in the network")
        out.compute("composition_warnings", lambda: read_console(side.console)["composition_warnings"])
        out.compute("unfinished_lines", lambda: read_console(side.console)["unfinished_lines"])
    return out


# -------------------------------------------------------------
# ===================== ↓ Comparison ↓ ========================
# -------------------------------------------------------------


@dataclass(frozen=True)
class Row:
    """
    One line of a table.

    mode: "percent" (relative difference), "absolute" (difference in the unit of the row), "none" (no difference).
    headline: the short name of a main number; a difference above 10 % makes the verdict LOOK.
    """

    key: str
    label: str
    mode: str = "percent"
    headline: str = ""


def rows_of(model, span):
    w, end = span.label, f"{span.end:.0f} Myr"
    rows = [
        Row("mdot_mean", f"Mass outflow rate through \\|z\\| = 5 kpc, mean {w} [M_sun/yr]", headline="mean mass outflow"),
        Row("mdot_peak", "Mass outflow rate through \\|z\\| = 5 kpc, peak [M_sun/yr]", headline="peak mass outflow"),
        Row("mdot_peak_time", "Time of that peak [Myr]", "absolute"),
        Row("edot_mean", f"Energy outflow rate through \\|z\\| = 5 kpc, mean {w} [erg/s]", headline="mean energy outflow"),
        Row("edot_peak", "Energy outflow rate through \\|z\\| = 5 kpc, peak [erg/s]", headline="peak energy outflow"),
        Row("edot_peak_time", "Time of that peak [Myr]", "absolute"),
        Row("mass_start", "Gas mass in the box after the first step [10^6 M_sun]"),
        Row("mass_injected", f"Mass injected by the wind until {end} (schedule) [10^6 M_sun]", "none"),
        Row("mass_end", f"Gas mass in the box at {end} [10^6 M_sun]", headline="gas mass in the box"),
        Row("mass_left", "Mass that left the box (start + injected - end) [10^6 M_sun]", headline="mass that left the box"),
        Row("mass_left_ends", "of it through the top and bottom faces, from the frames [10^6 M_sun]"),
        Row("mass_left_measured", "Mass that left, summed from the flux through all six faces [10^6 M_sun]"),
        Row("mass_closure_percent", "Mass budget error (left minus measured flux) [% of the injected mass]", "absolute"),
        Row("steps", "Number of steps"),
        Row("wall_s", "Wall time of the whole run, with compilation and output [s]"),
        Row("s_per_step", "Time per step, with compilation and output [s]"),
        Row("gpu", "GPU", "none"),
        Row("min_rho", "Lowest density over the run [code units; floor 1e-4]"),
        Row("min_p", "Lowest pressure over the run [code units; floor 1e-5]"),
        Row("steps_at_rho_floor", "Steps whose lowest density is at or below the floor", "absolute"),
        Row("steps_at_p_floor", "Steps whose lowest pressure is at or below the floor", "absolute"),
        Row("nan_lines", "Steps with NaN or infinity", "absolute"),
        Row("step_retry", "Step retry (repeat a failed step at half the size)", "none"),
        Row("retries", "Number of step retries", "none"),
        Row("halved_steps", "Isolated steps of half the size (a retry would look like this)", "absolute"),
        Row("floored_cells", "Number of cells set to the floor", "none"),
        Row("restarts", "Restarts in the log", "absolute"),
    ]
    if model == "B":
        rows[6:6] = [
            Row("cool_outflow", f"Outflow of cool gas (T < 3e4 K) through \\|z\\| = 5 kpc, mean {w} [M_sun/yr]",
                headline="outflow of cool gas"),
            Row("cool_outflow_2e4", f"Outflow of gas below 2e4 K through \\|z\\| = 5 kpc, mean {w} [M_sun/yr]"),
        ]  # fmt: skip
    if model == "chem":
        rows[6:6] = [
            Row("cool_outflow_net", f"Net outflow of cool gas (T < 2e4 K) through \\|z\\| = 5 kpc, mean {w} [M_sun/yr]",
                headline="outflow of cool gas"),
            Row("element_error", "Largest error of the element content of a cell over the run (relative)", "none"),
            Row("composition_warnings", "Frames with a wrong composition (error above 1e-6)", "absolute"),
            Row("unfinished_lines", "Log lines about cells whose reactions did not finish", "absolute"),
            Row("mass_HI", f"Atomic hydrogen in the box at {end} [10^6 M_sun]", headline="atomic hydrogen"),
            Row("mass_HII", f"Ionised hydrogen in the box at {end} [10^6 M_sun]", headline="ionised hydrogen"),
            Row("mass_H2", f"Molecular hydrogen in the box at {end} [10^6 M_sun]", headline="molecular hydrogen"),
            Row("cplus_plane", f"C+ per hydrogen nucleus in the edge-on plane at {end}, weighted with density"),
            Row("mass_CO", f"CO in the box at {end} [10^6 M_sun]", "none"),
        ]  # fmt: skip
    return rows


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def difference(row, reference, port):
    """The difference in the mode of the row, or ``None`` where there is none."""
    if row.mode == "none" or not (is_number(reference) and is_number(port)):
        return None
    if row.mode == "absolute":
        return float(port - reference)
    if port == reference:
        return 0.0
    return 100.0 * (port - reference) / abs(reference) if reference else math.inf


def compare_clusters(reference, port):
    """``(same, text)`` for the cluster tables of two model-C runs."""
    paths = [os.path.join(side.frames_dir, "clusters.npz") for side in (reference, port)]
    for name, path in zip(("reference", "port"), paths, strict=True):
        if not os.path.exists(path):
            return False, f"not compared: no clusters.npz on the {name} side"
    tables = []
    for path in paths:
        with np.load(path, allow_pickle=True) as data:
            tables.append({key: data[key] for key in data.files})
    if set(tables[0]) != set(tables[1]):
        return False, f"DIFFERENT entries: {sorted(set(tables[0]) ^ set(tables[1]))} on one side only"
    worst = 0.0
    for key in tables[0]:
        a, b = tables[0][key], tables[1][key]
        if a.shape != b.shape:
            return False, f"DIFFERENT: {key} has shape {a.shape} against {b.shape}"
        if a.dtype.kind in "fiu":
            scale = np.max(np.abs(a)) or 1.0
            worst = max(worst, float(np.max(np.abs(b.astype(float) - a.astype(float))) / scale))
        elif not np.array_equal(a, b):
            return False, f"DIFFERENT: {key} is {a} against {b}"
    number = tables[0]["birth_times"].shape if "birth_times" in tables[0] else ""
    if worst == 0.0:
        return True, f"identical (tables of {number} births x clusters)"
    if worst < 1e-5:
        return True, f"the same up to rounding (largest relative difference {worst:.1e})"
    return False, f"DIFFERENT: relative difference up to {worst:.2g}"


def frame_format(reference, port, span):
    """Differences of the frame files of the two runs at the end of the comparison, as sentences."""
    paths = [side.files[side.frame_index(span.end)] for side in (reference, port)]
    contents = []
    for path in paths:
        with np.load(path) as frame:
            contents.append({key: (frame[key].shape, str(frame[key].dtype)) for key in frame.files})
    notes = []
    for name, own, other in (("reference", *contents), ("port", *contents[::-1])):
        only = sorted(set(own) - set(other))
        if only:
            notes.append(f"arrays only in the frames of the {name}: {', '.join(only)}")
    both = sorted(set(contents[0]) & set(contents[1]))
    shapes = {(contents[0][key][0], contents[1][key][0]) for key in both if contents[0][key][0] != contents[1][key][0]}
    if shapes:
        notes.append("arrays of another shape (reference, port): " + ", ".join(f"{a} and {b}" for a, b in sorted(shapes)))
    types = [f"{key} {contents[0][key][1]} and {contents[1][key][1]}" for key in both
             if contents[0][key][1] != contents[1][key][1]]  # fmt: skip
    if types:
        notes.append("arrays of another type (reference, port): " + ", ".join(types))
    return notes


def slice_differences(reference, port):
    """Median and mean |log10 port / ref| of a slice (on the coarser grid), as cgols_fv_vs_fd.slice_metrics."""
    shape = tuple(min(a, b) for a, b in zip(reference.shape, port.shape, strict=True))
    distance = np.abs(coarsen(np.log10(port), shape) - coarsen(np.log10(reference), shape))
    return float(np.median(distance)), float(np.mean(distance))


def field_comparison(reference, port, span):
    """Axis profiles and slices at the end of the comparison: numbers and what the figures need."""
    sides = (reference, port)
    indices = [side.frame_index(span.end) for side in sides]
    out = dict(times=[float(side.times[i]) for side, i in zip(sides, indices, strict=True)])
    try:
        out["slices"] = [edge_on_slices(side, i) for side, i in zip(sides, indices, strict=True)]
        (n_ref, t_ref), (n_port, t_port) = out["slices"]
        out["slice_n"], out["slice_T"] = slice_differences(n_ref, n_port), slice_differences(t_ref, t_port)
    except Missing as missing:
        out["slice_missing"] = str(missing)
    try:
        out["profiles"] = [axis_profiles(side, i) for side, i in zip(sides, indices, strict=True)]
        out["profile_differences"] = profile_differences(*out["profiles"])
    except Missing as missing:
        out["profile_missing"] = str(missing)
    return out


def repeats_scatter(spec, reference, span, reference_numbers, root):
    """
    The run-to-run scatter among repeats of the reference.

    Returns ``{key: value}``, (max - min) / |mean| in percent (paper1_numbers.seed_range) or max - min for a row whose
    difference is absolute; ``{profile key: (largest, median)}`` of the repeats against the reference; and their
    outflow series.
    """
    absolute = {row.key for row in rows_of(spec.model, span) if row.mode == "absolute"}
    members, scatter, profiles, series = [reference_numbers], {}, {}, []
    for label, frames, diag in spec.repeats:
        side = Side(label, os.path.join(root, frames) if frames else "", os.path.join(root, diag) if diag else "", "",
                    model=spec.model)  # fmt: skip
        if side.files and side.last_myr < span.end - TIME_MARGIN_MYR:
            continue
        members.append(side_numbers(side, span))
        if side.files:
            series.append((side.times, side.outflow()))
            compared = field_comparison(reference, side, span)
            for key, values in compared.get("profile_differences", {}).items():
                profiles[key] = tuple(np.maximum(profiles.get(key, (0.0, 0.0)), values))
            for key in ("slice_n", "slice_T"):
                if key in compared:
                    scatter[key] = max(scatter.get(key, 0.0), compared[key][0])
    for key in reference_numbers:
        values = [m[key] for m in members if is_number(m.get(key))]
        if len(values) > 1 and key not in ("mass_injected", "wall_s", "s_per_step", "nan_lines", "restarts"):
            spread, mean = max(values) - min(values), abs(float(np.mean(values)))
            scatter[key] = spread if key in absolute else 100.0 * spread / mean if mean else 0.0
    return scatter, profiles, series


def compare_run(name, spec, reference, port, root):
    """Everything about one run, ready for the table, the JSON file and the figures."""
    result = dict(name=name, title=spec.title, note=spec.note, model=spec.model)
    result["frames"] = dict(reference=len(reference.files), port=len(port.files),
                            reference_last_myr=reference.last_myr, port_last_myr=port.last_myr,
                            reference_unreadable=reference.unreadable, port_unreadable=port.unreadable)  # fmt: skip
    result["unmeasured"] = dict(reference=reference.unmeasured, port=port.unmeasured)
    result["paths"] = {
        side_name: dict(frames=side.frames_dir, diag=side.diag, console=side.console, caches=side.caches,
                        checkpoints=side.checkpoints)
        for side_name, side in (("reference", reference), ("port", port))
    }  # fmt: skip
    if not reference.files or not port.files:
        absent = [text for text, side in (("reference", reference), ("port", port)) if not side.files]
        result["status"] = f"pending: no frames of the {' and the '.join(absent)}"
        only = reference if reference.files else port if port.files else None
        span = Span(LATE_START_MYR, END_MYR) if only is None else comparison_span(only, only)
        result["span"] = span
        result["rows"] = rows_of(spec.model, span)
        result["reference"] = side_numbers(reference, span)
        result["port"] = side_numbers(port, span)
        result["scatter"], result["profile_scatter"], result["repeat_series"] = {}, {}, []
        result["verdict"], result["look"], result["not_compared"] = "pending", [], []
        return result

    span = comparison_span(reference, port)
    result["span"] = span
    if port.complete and reference.complete:
        result["status"] = "complete"
    else:
        partial = [f"{text} {len(side.files)} frames, to t = {side.last_myr:.1f} Myr"
                   for text, side in (("reference", reference), ("port", port)) if not side.complete]  # fmt: skip
        result["status"] = "partial: " + "; ".join(partial)
    common = {
        kind: set(reference.records[kind]) & set(port.records[kind])
        for kind in RECORD_KINDS
        if reference.records.get(kind) and port.records.get(kind)
    }
    # A side whose partner has no 3D records is still shown, on its own snapshots.
    for kind in RECORD_KINDS:
        common.setdefault(kind, set(reference.records.get(kind, ())) | set(port.records.get(kind, ())))
    numbers = [side_numbers(side, span, common) for side in (reference, port)]
    result["reference"], result["port"] = numbers
    result["rows"] = rows_of(spec.model, span)
    result["scatter"], result["profile_scatter"], result["repeat_series"] = repeats_scatter(
        spec, reference, span, numbers[0], root
    )
    result["fields"] = field_comparison(reference, port, span)
    result["format"] = frame_format(reference, port, span)
    result["series"] = [(side.times, side.outflow()) if not isinstance(n["mdot_mean"], Missing) else None
                        for side, n in zip((reference, port), numbers, strict=True)]  # fmt: skip
    if spec.model == "C":
        result["clusters"] = compare_clusters(reference, port)

    # ---- the plane flux measured on the 3D states must be the one the frames carry
    result["checks"] = []
    for text, side in (("reference", reference), ("port", port)):
        planes = side.records.get("planes", {})
        if planes and not isinstance(rate := _outflow_or_missing(side), Missing):
            index = [(t, side.frame_index(t)) for t in planes if np.min(np.abs(side.times - t)) < 0.1]
            scale = np.max(np.abs(rate))
            worst = max((abs(planes[t]["mdot"] - rate[i]) / scale for t, i in index), default=0.0)
            if worst > 1e-3:
                result["checks"].append(f"{text}: the outflow measured on the 3D states differs from the one in the "
                                        f"frames by up to {100 * worst:.2g} % of the peak")  # fmt: skip

    # ---- verdict
    look, not_compared = [], []
    for row in result["rows"]:
        if not row.headline:
            continue
        change = difference(row, numbers[0][row.key], numbers[1][row.key])
        if change is None:
            not_compared.append(row.headline)
        elif not math.isfinite(change) or abs(change) > LOOK_PERCENT:
            look.append(f"{row.headline} {format_difference(row, change)}")
    port_numbers = numbers[1]
    if is_number(port_numbers["nan_lines"]) and port_numbers["nan_lines"]:
        look.append(f"{port_numbers['nan_lines']} steps with NaN or infinity on the port")
    if spec.model == "C" and not result["clusters"][0]:
        look.append(f"cluster tables: {result['clusters'][1]}")
    error = port_numbers.get("element_error")
    if spec.model == "chem" and is_number(error) and not error < ELEMENT_ERROR_LIMIT:
        look.append(f"element content wrong by {error:.1e}")
    result["look"], result["not_compared"] = look, not_compared
    result["verdict"] = "LOOK" if look else "within 10 %"
    return result


def _outflow_or_missing(side):
    try:
        return side.outflow()
    except Missing as missing:
        return missing


# -------------------------------------------------------------
# ======================= ↓ Figures ↓ =========================
# -------------------------------------------------------------

REFERENCE_COLOR, PORT_COLOR, REPEAT_COLOR = "#1f1f1f", "#d95f02", "#b5b5b5"


def figure_series(result, path):
    """Mass outflow rate through |z| = 5 kpc against time."""
    figure, axis = plt.subplots(figsize=(8, 4))
    t = np.linspace(0, END_MYR, 1501)
    axis.plot(t, np.interp(t, SCHEDULE_MYR, SCHEDULE_MDOT), color="0.6", lw=1, ls=":", label="injected by the wind")
    for index, (times, rate) in enumerate(result["repeat_series"]):
        axis.plot(times, rate, color=REPEAT_COLOR, lw=1, label="repeats of the reference" if index == 0 else None)
    for data, color, style, label in zip(
        result["series"], (REFERENCE_COLOR, PORT_COLOR), ("-", "--"), ("reference (our main)", result["port_label"]), strict=True
    ):
        if data is not None:
            axis.plot(*data, color=color, ls=style, lw=1.8, label=label)
    axis.set(xlabel="t [Myr]", ylabel=r"net outflow through $|z|$ = 5 kpc [M$_\odot$ yr$^{-1}$]", xlim=(0, END_MYR))
    axis.set_title(f"{result['name']}: mass outflow rate", loc="left", fontsize=11)
    axis.grid(alpha=0.25, lw=0.5)
    axis.legend(frameon=False, fontsize=9)
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def figure_profiles(result, path):
    """n, T and v_z along the z axis."""
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    panels = (("n", r"n [cm$^{-3}$]", "log"), ("T", "T [K]", "log"), ("v", r"v$_z$ [km s$^{-1}$]", "linear"))
    for axis, (key, label, scale) in zip(axes, panels, strict=True):
        for profile, color, style, name in zip(
            result["fields"]["profiles"], (REFERENCE_COLOR, PORT_COLOR), ("-", "--"), ("reference", result["port_label"]), strict=True
        ):
            axis.plot(profile["z"], profile[key], color=color, ls=style, lw=1.3, label=name)
        axis.set(xlabel="z [kpc]", ylabel=label, yscale=scale, xlim=(-BOX_Z_KPC / 2, BOX_Z_KPC / 2))
        axis.grid(alpha=0.25, lw=0.5)
    axes[0].legend(frameon=False)
    figure.suptitle(f"{result['name']}: profiles along the z axis (|x| < 78 pc) at {result['fields']['times'][1]:.1f} Myr")
    figure.tight_layout()
    figure.savefig(path, dpi=130)
    plt.close(figure)


def figure_slices(result, path):
    """Edge-on density and temperature: reference, port, port / reference."""
    figure, axes = plt.subplots(2, 3, figsize=(10.5, 11.5), sharex=True, sharey=True, layout="constrained")
    extent = (-BOX_XY_KPC / 2, BOX_XY_KPC / 2, -BOX_Z_KPC / 2, BOX_Z_KPC / 2)
    (n_ref, t_ref), (n_port, t_port) = result["fields"]["slices"]
    for row, (reference, port, norm, cmap, label) in enumerate((
        (n_ref, n_port, LogNorm(1e-4, 1e2), "viridis", r"n [cm$^{-3}$]"),
        (t_ref, t_port, LogNorm(1e3, 10**7.5), "inferno", "T [K]"),
    )):  # fmt: skip
        shape = tuple(min(a, b) for a, b in zip(reference.shape, port.shape, strict=True))
        ratio = 10 ** (coarsen(np.log10(port), shape) - coarsen(np.log10(reference), shape))
        for axis, values, title in zip(axes[row, :2], (reference, port), ("reference", result["port_label"]), strict=True):
            image = axis.imshow(values.T, origin="lower", extent=extent, norm=norm, cmap=cmap)
            axis.set_title(title)
        figure.colorbar(image, ax=axes[row, :2], shrink=0.8, label=label)
        image = axes[row, 2].imshow(ratio.T, origin="lower", extent=extent, norm=LogNorm(0.1, 10), cmap="RdBu_r")
        axes[row, 2].set_title(f"{result['port_label']} / reference")
        figure.colorbar(image, ax=axes[row, 2], shrink=0.8, label="ratio")
        axes[row, 0].set_ylabel("z [kpc]")
    for axis in axes[1]:
        axis.set_xlabel("x [kpc]")
    figure.suptitle(f"{result['name']}: plane y = 0 at {result['fields']['times'][1]:.1f} Myr")
    figure.savefig(path, dpi=110)
    plt.close(figure)


def write_figures(result, directory):
    """The figures of one run that its data allow; returns ``{kind: file name}``."""
    os.makedirs(directory, exist_ok=True)
    written = {}
    for kind, function, possible in (
        ("outflow", figure_series, any(s is not None for s in result.get("series", ()))),
        ("profiles", figure_profiles, "profiles" in result.get("fields", {})),
        ("slices", figure_slices, "slices" in result.get("fields", {})),
    ):
        path = os.path.join(directory, f"{result['name']}_{kind}.png")
        if possible:
            function(result, path)
            written[kind] = os.path.basename(path)
        elif os.path.exists(path):
            os.remove(path)  # of an earlier call with other data
    return written


# -------------------------------------------------------------
# ======================== ↓ Report ↓ =========================
# -------------------------------------------------------------


def format_number(value, reasons=None):
    """Three significant digits; integers in full; a missing number with its reason, or its place in ``reasons``."""
    if isinstance(value, Missing):
        if reasons is None:
            return f"missing ({value})"
        if str(value) not in reasons:
            reasons.append(str(value))
        return f"missing ({reasons.index(str(value)) + 1})"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    if isinstance(value, float):
        if not math.isfinite(value):
            return "NOT FINITE"
        if value == 0:
            return "0"
        if 1e-2 <= abs(value) < 1e5:
            digits = max(0, 2 - math.floor(math.log10(abs(value))))
            return f"{round(value, 2 - math.floor(math.log10(abs(value)))):,.{digits}f}"
        return f"{value:.2e}"
    return str(value)


def format_difference(row, change):
    if change is None:
        return "-"
    if row is not None and row.mode == "absolute":
        return "0" if change == 0 else ("+" if change > 0 else "-") + format_number(
            int(abs(change)) if float(change).is_integer() else abs(change))
    if not math.isfinite(change):
        return "NOT FINITE (or reference 0)"
    return "0 %" if change == 0 else f"{change:+.1f} %" if abs(change) >= 0.1 else f"{change:+.1g} %"


def summary_line(result):
    row = Row("mdot_mean", "")
    reference, port = result["reference"]["mdot_mean"], result["port"]["mdot_mean"]
    cells = [format_number(v) if is_number(v) else "-" for v in (reference, port)]
    change = difference(row, reference, port)
    scatter = result["scatter"].get("mdot_mean")
    if result["verdict"] == "pending":
        verdict = f"{result['status']} ({result['frames']['port']} port frames found)"
    else:
        verdict = f"**{result['verdict']}**" if result["look"] else result["verdict"]
        if result["look"]:
            verdict += ": " + "; ".join(result["look"])
        if result["not_compared"]:
            verdict += f". Not compared: {', '.join(result['not_compared'])}"
        if result["status"] != "complete":
            verdict = f"{result['status']}. {verdict}"
    window = result["span"].label
    return (f"| {result['name']} | {window} | {cells[0]} | {cells[1]} | {format_difference(row, change)} | "
            f"{'none measured' if scatter is None else f'{scatter:.2g} %'} | {verdict} |")


def run_section(result, repeats_text):
    """The Markdown section of one run."""
    lines = [f"## {result['name']}: {result['title']}", ""]
    frames = result["frames"]
    lines.append(f"Status: {result['status']}. Frames: reference {frames['reference']} of {NUM_FRAMES}, "
                 f"port {frames['port']} of {NUM_FRAMES}.")
    if result["span"].end < END_MYR and result["verdict"] != "pending":
        lines.append(f"**Not the full run: everything below is compared over the common time, up to "
                     f"{result['span'].end:.1f} Myr, and the means are over {result['span'].label}.**")
    if result["note"]:
        lines.append(result["note"])
    for text in ("reference", "port"):
        if frames[f"{text}_unreadable"]:
            lines.append(f"Unreadable frame files of the {text}: {', '.join(frames[f'{text}_unreadable'])}.")
    lines += ["", "| quantity | reference | port | difference | run-to-run scatter |", "|---|---|---|---|---|"]
    reasons = []
    for row in result["rows"]:
        reference, port = result["reference"][row.key], result["port"][row.key]
        scatter = result["scatter"].get(row.key)
        if row.mode == "none":
            scatter_text = "-"
        elif scatter is None:
            scatter_text = "none measured"
        else:
            scatter_text = format_number(scatter) if row.mode == "absolute" else f"{scatter:.2g} %"
        lines.append(f"| {row.label} | {format_number(reference, reasons)} | {format_number(port, reasons)} | "
                     f"{format_difference(row, difference(row, reference, port))} | {scatter_text} |")
    if reasons:
        lines += ["", "Missing: " + "; ".join(f"({i}) {reason}" for i, reason in enumerate(reasons, 1)) + "."]
    fields = result.get("fields")
    if fields is not None:
        lines += ["", f"Fields at {fields['times'][0]:.2f} Myr (reference) and {fields['times'][1]:.2f} Myr (port):", "",
                  "| z-axis profile (\\|x\\| < 78 pc) | largest difference | median difference | "
                  "repeats against the reference: largest, median |", "|---|---|---|---|"]
        for key, label in (("n", "density n"), ("T", "temperature T"), ("v", "v_z (relative to the largest \\|v_z\\|)")):
            if "profile_differences" in fields:
                largest, median = fields["profile_differences"][key]
                scatter = result["profile_scatter"].get(key)
                text = "none measured" if scatter is None else f"{scatter[0]:.2g} %, {scatter[1]:.2g} %"
                lines.append(f"| {label} | {largest:.3g} % | {median:.3g} % | {text} |")
            else:
                lines.append(f"| {label} | missing ({fields['profile_missing']}) | missing | - |")
        lines += ["", "| edge-on plane y = 0 | median \\|log10(port / reference)\\| | mean | "
                  "median, repeats against the reference |", "|---|---|---|---|"]
        for key, label in (("slice_n", "density"), ("slice_T", "temperature")):
            if key in fields:
                scatter = result["scatter"].get(key)
                lines.append(f"| {label} | {fields[key][0]:.3g} | {fields[key][1]:.3g} | "
                             f"{'none measured' if scatter is None else f'{scatter:.2g}'} |")
            else:
                lines.append(f"| {label} | missing ({fields['slice_missing']}) | missing | - |")
    lines.append("")
    if result["scatter"]:
        lines.append(f"Run-to-run scatter: (largest - smallest) / mean, or largest - smallest where the difference is not in "
                     f"percent, of {repeats_text}.")
    else:
        lines.append("Run-to-run scatter: none measured.")
    for text in ("reference", "port"):
        count, window = result[text]["edot_snapshots"], result[text]["edot_window_snapshots"]
        if is_number(count):
            lines.append(f"Energy outflow of the {text}: {count} snapshots, {window} of them in {result['span'].label}.")
        if is_number(result[text]["mass_snapshots"]):
            lines.append(f"Flux through the six faces of the {text}: {result[text]['mass_snapshots']} snapshots.")
        if result["unmeasured"][text]:
            lines.append(f"**{result['unmeasured'][text]} checkpoints of the {text} could not be read.**")
    if "clusters" in result:
        lines.append(f"Cluster tables (clusters.npz): {result['clusters'][1]}.")
    for note in result.get("format", []) + result.get("checks", []):
        lines.append(f"Note: {note}.")
    for kind, name in result.get("figures", {}).items():
        lines += ["", f"![{result['name']} {kind}](figures/{name})"]
    return lines + [""]


def write_report(results, out, stand_ins):
    """RESULTS.md."""
    lines = [
        "# Full comparison runs (L2): our main against the port",
        "",
        "Written by port/l2/compare_runs.py; the definitions are in port/l2/README.md. Relative differences are "
        "(port - reference) / reference. LOOK means that a main number differs by more than 10 % (PORT_SPEC "
        "section 5): the difference is to be explained, it is not a failed test.",
        "",
    ]
    if stand_ins:
        lines += ["**TEST OUTPUT, not the port: the port column holds "
                  + ", ".join(f"the reference run {b} in place of {a}" for a, b in stand_ins.items()) + ".**", ""]
    lines += [
        "| run | mean over | mass outflow rate at 5 kpc, reference [M_sun/yr] | port [M_sun/yr] | difference | "
        "run-to-run scatter | verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [summary_line(result) for result in results] + [""]
    for result in results:
        lines += run_section(result, RUNS[result["name"]].repeats_text)
    with open(os.path.join(out, "RESULTS.md"), "w") as handle:
        handle.write("\n".join(lines))


def jsonable(value):
    """Missing -> {"missing": reason}, numpy -> Python, non-finite -> text."""
    if isinstance(value, Missing):
        return {"missing": str(value)}
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return jsonable(value.tolist())
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def as_json(result):
    """The JSON entry of one run."""
    out = {k: result[k] for k in ("title", "status", "verdict", "look", "not_compared", "frames", "paths", "unmeasured")}
    out["mean_over_myr"] = [result["span"].start, result["span"].end]
    out["numbers"] = {
        row.key: dict(label=row.label.replace("\\", ""), reference=result["reference"][row.key],
                      port=result["port"][row.key], mode=row.mode,
                      difference=difference(row, result["reference"][row.key], result["port"][row.key]),
                      run_to_run=result["scatter"].get(row.key))
        for row in result["rows"]
    }  # fmt: skip
    if "fields" in result:
        keep = ("times", "profile_differences", "profile_missing", "slice_n", "slice_T", "slice_missing")
        out["fields"] = {k: v for k, v in result["fields"].items() if k in keep}
        out["fields"]["repeats"] = dict(profiles=result["profile_scatter"],
                                        **{k: v for k, v in result["scatter"].items() if k.startswith("slice_")})
    if "series" in result:
        out["outflow_series"] = {
            name: None if data is None else dict(t_myr=data[0], msun_per_yr=data[1])
            for name, data in zip(("reference", "port"), result["series"], strict=True)
        }
    for key in ("clusters", "format", "checks", "figures"):
        if key in result:
            out[key] = result[key]
    return jsonable(out)


# -------------------------------------------------------------
# ===================== ↓ Command line ↓ ======================
# -------------------------------------------------------------


def named_paths(entries, option, parser):
    """``NAME=PATH`` arguments as a dictionary; an unknown run name is an error."""
    out = {}
    for entry in entries or ():
        name, separator, path = entry.partition("=")
        if not separator or name.split(":")[0] not in RUNS:
            parser.error(f"{option} {entry}: expected NAME=PATH with NAME one of {', '.join(RUNS)}")
        out[name] = path
    return out


def reference_side(name, root, override):
    """The reference run ``name``; ``override[kind]`` holds the NAME=PATH options of the reference side."""
    spec = RUNS[name]
    tag = spec.ref_tag
    caches = {kind: os.path.join(root, path) for kind, path in spec.caches.items()}
    caches.update({kind: override["cache"][f"{name}:{kind}"] for kind in RECORD_KINDS
                   if f"{name}:{kind}" in override["cache"]})  # fmt: skip
    return Side(
        name,
        override["frames"].get(name, os.path.join(root, f"cgols_snapshots{tag}")),
        override["diag"].get(name, os.path.join(root, f"cgols_logs/cgols_diag{tag}.log")),
        override["console"].get(name, os.path.join(root, spec.ref_console or f"cgols_logs/run{tag}_console.log")),
        caches,
        override["checkpoints"].get(name, ""),
        spec.model,
    )


def port_side(name, root, override):
    """The port run ``name``, same options."""
    tag = f"_port_{name}"
    console = f"cgols_logs/run{tag}{'.out' if name.startswith('chem') else '_console.log'}"
    return Side(
        name,
        override["frames"].get(name, os.path.join(root, f"cgols_snapshots{tag}")),
        override["diag"].get(name, os.path.join(root, f"cgols_logs/cgols_diag{tag}.log")),
        override["console"].get(name, os.path.join(root, console)),
        {kind: override["cache"][f"{name}:{kind}"] for kind in RECORD_KINDS if f"{name}:{kind}" in override["cache"]},
        override["checkpoints"].get(name, os.path.join(root, "data", f"cgols_checkpoints{tag}")),
        RUNS[name].model,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", nargs="+", choices=list(RUNS), default=list(RUNS), metavar="NAME")
    parser.add_argument("--ref-root", default=MAIN_CGOLS, help="CGOLS folder of the reference runs")
    parser.add_argument("--port-root", default=PORT_CGOLS, help="CGOLS folder of the port runs")
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=4,
                        help="processes that read checkpoints (about 14 GB each at 512^2 x 1024)")  # fmt: skip
    parser.add_argument("--no-checkpoints", action="store_true", help="do not read checkpoints (no energy outflow)")
    parser.add_argument("--stand-in", nargs="+", default=[], metavar="NAME=OTHER",
                        help="test: the reference run OTHER takes the place of the port run NAME")  # fmt: skip
    for side in ("ref", "port"):
        for kind in ("frames", "diag", "console", "checkpoints"):
            parser.add_argument(f"--{side}-{kind}", nargs="+", metavar="NAME=PATH")
        parser.add_argument(f"--{side}-cache", nargs="+", metavar="NAME:KIND=FILE",
                            help=f"output of an analysis script; KIND one of {', '.join(RECORD_KINDS)}")  # fmt: skip
    arguments = parser.parse_args(argv)

    overrides = {
        side: {kind: named_paths(getattr(arguments, f"{side}_{kind}"), f"--{side}-{kind}", parser)
               for kind in ("frames", "diag", "console", "checkpoints", "cache")}
        for side in ("ref", "port")
    }  # fmt: skip
    stand_ins = named_paths(arguments.stand_in, "--stand-in", parser)
    if set(stand_ins.values()) - set(RUNS):
        parser.error("--stand-in: OTHER must be one of the runs")

    os.makedirs(arguments.out, exist_ok=True)
    results = []
    for name in arguments.runs:
        print(f"{name} ...", flush=True)
        reference = reference_side(name, arguments.ref_root, overrides["ref"])
        if name in stand_ins:
            port = reference_side(stand_ins[name], arguments.ref_root, overrides["ref"])
        else:
            port = port_side(name, arguments.port_root, overrides["port"])
        for text, side in (("reference", reference), ("port", port)):
            if arguments.no_checkpoints:
                side.checkpoints = ""
            load_records(side, os.path.join(arguments.out, "cache", f"{name}_{text}.json"), arguments.workers)
        result = compare_run(name, RUNS[name], reference, port, arguments.ref_root)
        result["port_label"] = f"{stand_ins[name]} as a stand-in" if name in stand_ins else "port"
        result["figures"] = write_figures(result, os.path.join(arguments.out, "figures"))
        results.append(result)
        print(f"  {result['status']}; {result['verdict']}", flush=True)
        # after every run, so that a failure in a later one loses nothing
        write_report(results, arguments.out, {a: b for a, b in stand_ins.items() if a in arguments.runs})
        with open(os.path.join(arguments.out, "results.json"), "w") as handle:
            json.dump({r["name"]: as_json(r) for r in results}, handle, indent=1)
    print(f"wrote {os.path.join(arguments.out, 'RESULTS.md')}")
    return results


if __name__ == "__main__":
    main()
