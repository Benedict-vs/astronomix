"""Checks of the cgols.py smoke runs (port_smoke.sh); prints PASS / FAIL lines.

    python _port_smoke_check.py run RUNDIR TAG NUM_FRAMES [--checkpoints 2,4] [--emission 0|y|xy] [--no-final]
        the frames (count, keys, the emission maps of CGOLS_EMISSION_FRAMES, finite), the
        checkpoint step directories, the [diag] lines of the diag log, the final state (finite)
    python _port_smoke_check.py same A.npy B.npy [--rtol R]
        two final states: bit for bit (default) or within a relative tolerance
        of the largest value of each variable
    python _port_smoke_check.py differs A.npy B.npy --rtol R
        two final states differ by more than R relative to the largest value of
        some variable (e.g. a PPM run is not the PLM run under another tag)
    python _port_smoke_check.py frames DIR_A DIR_B [--emission-rtol R]
        the frames of DIR_B equal the frames of DIR_A at the same times (same keys, bit for bit;
        with R > 0 the emission maps, and only they, may differ by R times the largest value
        of the map, which one INFO line then reports)
    python _port_smoke_check.py ranks LOG_RANK0 LOG_RANK1
        only rank 0 prints the [diag] lines
"""

import glob
import os
import re
import sys

import numpy as np

#: The per-step line of the diagnostics monitor, as on main (parsed by
#: cgols_fv_vs_fd.py, cgols_fv_precision.py, cgols_diag_analyse.py).
DIAG_LINE = re.compile(
    r"^\[diag\] t=\S+  min_rho=\S+  min_P=\S+  max\|v\|=\S+  max_T\(code\)=\S+  "
    r"max_rho=\S+@\(\d+,\d+,\d+\)  mass=\S+ dM=\S+"
)
FRAME_KEYS = {"time_myr", "n_xz", "T_xz", "n_xy", "mdot_z", "vr_xz"}
#: The emission maps of a frame (analysis_helpers/emission.py, MAP_UNITS), per line of sight: _xz (along y,
#: CGOLS_EMISSION_FRAMES=y or xy) and _yz (along x, xy only).
EMISSION_MAPS = (
    "emission_emission_measure",
    "emission_halpha",
    "emission_xray_atomdb_hhe",
    "emission_xray_atomdb_lopez",
    "emission_xray_atomdb_metals",
    "emission_xray_cgols",
)


def expected_frame_keys(emission):
    planes = {"0": (), "y": ("_xz",), "xy": ("_xz", "_yz")}[emission]
    return FRAME_KEYS | {name + plane for name in EMISSION_MAPS for plane in planes}

failures = []


def check(ok, message):
    print(("PASS " if ok else "FAIL ") + message)
    if not ok:
        failures.append(message)


def _frames(directory):
    files = sorted(glob.glob(os.path.join(directory, "frame_[0-9][0-9][0-9][0-9].npz")))
    return {float(np.load(f)["time_myr"]): f for f in files}


def run(rundir, tag, num_frames, checkpoints=None, final=True, emission="0"):
    frames = sorted(glob.glob(os.path.join(rundir, f"cgols_snapshots{tag}", "frame_*.npz")))
    check(len(frames) == num_frames, f"{tag}: {len(frames)} frames (expected {num_frames})")
    times = []
    for f in frames:
        data = np.load(f)
        expected = expected_frame_keys(emission)
        missing, extra = expected - set(data.files), set(data.files) - expected
        check(
            not missing and not extra,
            f"{tag}: {os.path.basename(f)} has the frame keys of emission '{emission}' "
            f"(missing {sorted(missing)}, unexpected {sorted(extra)})",
        )
        check(
            all(np.all(np.isfinite(data[k])) for k in data.files),
            f"{tag}: {os.path.basename(f)} finite",
        )
        times.append(float(data["time_myr"]))
    check(len(set(times)) == len(times), f"{tag}: frame times distinct {times}")
    ckpt_dir = os.path.join(rundir, "data", f"cgols_checkpoints{tag}")
    steps = sorted(int(d) for d in os.listdir(ckpt_dir) if d.isdigit()) if os.path.isdir(ckpt_dir) else []
    if checkpoints is not None:
        check(steps == checkpoints, f"{tag}: checkpoint steps {steps} (expected {checkpoints})")
    else:
        check(bool(steps), f"{tag}: checkpoint steps {steps}")
    log = os.path.join(rundir, "cgols_logs", f"cgols_diag{tag}.log")
    lines = open(log).read().splitlines() if os.path.exists(log) else []
    diag = [line for line in lines if line.startswith("[diag]")]
    check(bool(diag), f"{tag}: {len(diag)} [diag] lines in {log}")
    bad = [line for line in diag if not DIAG_LINE.match(line)]
    check(not bad, f"{tag}: every [diag] line has main's format" + (f" (first bad: {bad[0]!r})" if bad else ""))
    if final:
        path = os.path.join(rundir, "data", "final", f"cgols_final_state{tag}.npy")
        state = np.load(path) if os.path.exists(path) else None
        check(state is not None and np.all(np.isfinite(state)), f"{tag}: final state {path} finite")


def same(path_a, path_b, rtol=None):
    a, b = np.load(path_a), np.load(path_b)
    if a.shape != b.shape:
        check(False, f"{path_b} shape {b.shape} != {a.shape}")
        return
    if rtol is None:
        equal = np.array_equal(a, b)
        diff = np.max(np.abs(a.astype(np.float64) - b))
        check(equal, f"{os.path.basename(path_b)} == {os.path.basename(path_a)} bit for bit (max |diff| {diff:.3e})")
        return
    scale = np.max(np.abs(a.reshape(a.shape[0], -1)), axis=1).astype(np.float64)
    diff = np.max(np.abs(a.astype(np.float64) - b).reshape(a.shape[0], -1), axis=1) / np.maximum(scale, 1e-30)
    check(
        np.all(diff <= rtol),
        f"{os.path.basename(path_b)} ~ {os.path.basename(path_a)}: max |diff| / max |value| per variable "
        f"{np.array2string(diff, precision=2)} (rtol {rtol:g}; bit for bit: {np.array_equal(a, b)})",
    )


def differs(path_a, path_b, rtol):
    a, b = np.load(path_a).astype(np.float64), np.load(path_b).astype(np.float64)
    if a.shape != b.shape:
        check(True, f"{os.path.basename(path_b)} differs from {os.path.basename(path_a)} (shapes {b.shape}, {a.shape})")
        return
    scale = np.max(np.abs(a.reshape(a.shape[0], -1)), axis=1)
    diff = np.max(np.abs(a - b).reshape(a.shape[0], -1), axis=1) / np.maximum(scale, 1e-30)
    check(
        np.any(diff > rtol),
        f"{os.path.basename(path_b)} differs from {os.path.basename(path_a)}: max |diff| / max |value| per variable "
        f"{np.array2string(diff, precision=2)} (more than {rtol:g} somewhere)",
    )


def _map_difference(a, b):
    """max |b - a| / max |a| of two maps (inf where it is undefined: shapes, NaN)."""
    if a.shape != b.shape:
        return np.inf
    diff = np.max(np.abs(a.astype(np.float64) - b))
    scale = np.max(np.abs(a.astype(np.float64)))
    return diff / scale if scale > 0 and np.isfinite(diff) else np.inf


def frames(dir_a, dir_b, emission_rtol=0.0):
    fa, fb = _frames(dir_a), _frames(dir_b)
    check(bool(fb) and set(fb) <= set(fa), f"frame times of {dir_b} {sorted(fb)} within {sorted(fa)}")
    rounding = {}  # "time key": relative difference of the emission maps accepted within emission_rtol
    for t, f in sorted(fb.items()):
        if t not in fa:
            continue
        da, db = np.load(fa[t]), np.load(f)
        check(
            set(da.files) == set(db.files),
            f"frame at {t:g} Myr: same keys (only in A: {sorted(set(da.files) - set(db.files))}, "
            f"only in B: {sorted(set(db.files) - set(da.files))})",
        )
        keys = sorted(set(da.files) & set(db.files))
        unequal = [k for k in keys if not np.array_equal(da[k], db[k])]
        accepted = {}
        if emission_rtol > 0:
            differences = {k: _map_difference(da[k], db[k]) for k in unequal if k.startswith("emission_")}
            accepted = {k: d for k, d in differences.items() if d <= emission_rtol}
        rounding.update({f"{t:g} Myr {k}": d for k, d in accepted.items()})
        unequal = [k for k in unequal if k not in accepted]
        check(
            not unequal,
            f"frame at {t!r} Myr: {len(keys) - len(accepted)} keys bit for bit"
            + (f", {len(accepted)} emission maps within {emission_rtol:g}" if accepted else "")
            + (f" (differ: {unequal})" if unequal else ""),
        )
    if rounding:
        worst = max(rounding, key=rounding.get)
        print(
            f"INFO {os.path.basename(os.path.normpath(dir_b))}: {len(rounding)} emission maps differ at rounding level "
            f"(max |diff| / max |map| {rounding[worst]:.2e} at {worst}; allowed {emission_rtol:g})"
        )


def ranks(log0, log1):
    n0 = sum(line.startswith("[diag]") for line in open(log0))
    n1 = sum(line.startswith("[diag]") for line in open(log1))
    check(n0 > 0 and n1 == 0, f"[diag] lines: rank 0 {n0}, rank 1 {n1} (only rank 0 prints)")


def _parse(args, valued=("--checkpoints", "--rtol", "--emission", "--emission-rtol")):
    positional, options = [], {}
    it = iter(args)
    for arg in it:
        if arg in valued:
            options[arg] = next(it)
        elif arg.startswith("--"):
            options[arg] = True
        else:
            positional.append(arg)
    return positional, options


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    positional, options = _parse(sys.argv[2:])
    if command == "run":
        ckpts = options.get("--checkpoints")
        run(
            positional[0],
            positional[1],
            int(positional[2]),
            checkpoints=[int(s) for s in ckpts.split(",")] if ckpts else None,
            final="--no-final" not in options,
            emission=options.get("--emission", "0"),
        )
    elif command == "same":
        same(positional[0], positional[1], float(options["--rtol"]) if "--rtol" in options else None)
    elif command == "differs":
        differs(positional[0], positional[1], float(options["--rtol"]))
    elif command == "frames":
        frames(positional[0], positional[1], emission_rtol=float(options.get("--emission-rtol", 0)))
    elif command == "ranks":
        ranks(positional[0], positional[1])
    else:
        raise SystemExit(__doc__)
    sys.exit(1 if failures else 0)
