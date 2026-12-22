"""Checks of the cgols.py smoke runs (port_smoke.sh); prints PASS / FAIL lines.

    python _port_smoke_check.py run RUNDIR TAG NUM_FRAMES [--checkpoints 2,4] [--emission 0|y|xy] [--chemistry] [--no-final]
        the frames (count, keys, the emission maps of CGOLS_EMISSION_FRAMES, finite), the
        checkpoint step directories, the [diag] lines of the diag log, the final state (finite)
    python _port_smoke_check.py same A.npy B.npy [--rtol R [--hydro-rtol H]]
        two final states: bit for bit (default) or within a relative tolerance
        of the largest value of each variable; H is the tolerance of the hydro
        rows (HYDRO_ROWS) of a chemistry run, R then that of its species
    python _port_smoke_check.py differs A.npy B.npy --rtol R
        two final states differ by more than R relative to the largest value of
        some variable (e.g. a PPM run is not the PLM run under another tag)
    python _port_smoke_check.py frames DIR_A DIR_B [--emission-rtol R]
        the frames of DIR_B equal the frames of DIR_A at the same times (same keys, bit for bit;
        with R > 0 the emission maps, and only they, may differ by R times the largest value
        of the map, which one INFO line then reports)
    python _port_smoke_check.py chemistry RUNDIR TAG LOG
        a chemistry run (CGOLS_CHEMISTRY=1): every frame's element_error is round-off, no cell left its reaction
        unfinished, and in the final state every cell has the element abundances of the run and no net charge
    python _port_smoke_check.py ranks LOG_RANK0 LOG_RANK1
        only rank 0 prints the [diag] lines
    python _port_smoke_check.py record RUNDIR TAG LEGS [SWITCH=VALUE|""] [LOG]
        the record of the switches beside the checkpoints of TAG: its legs start at the steps LEGS (1,3), the last one
        ran with SWITCH=VALUE (JSON), and the restart from it that wrote LOG found nothing missing or changed
"""

import glob
import json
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


#: The first rows of the state of a finite-difference run without MHD: density, velocity (3), pressure, dual energy.
HYDRO_ROWS = 6
#: The atoms and the charge of every species of the CGOLS networks (KROME's react_galaxy_ism_plus and its variants).
SPECIES = {
    "H": ({"H": 1}, 0), "E": ({}, -1), "H+": ({"H": 1}, 1), "H-": ({"H": 1}, -1), "H2": ({"H": 2}, 0),
    "H2+": ({"H": 2}, 1), "He": ({"He": 1}, 0), "He+": ({"He": 1}, 1), "He++": ({"He": 1}, 2),
    "C": ({"C": 1}, 0), "C+": ({"C": 1}, 1), "O": ({"O": 1}, 0), "O+": ({"O": 1}, 1),
    "Si": ({"Si": 1}, 0), "Si+": ({"Si": 1}, 1), "Si++": ({"Si": 1}, 2),
}  # fmt: skip
#: What a chemistry run adds to a frame (cgols_chemistry.frame_products, frame_products_3d, element_errors; fuv_xz with
#: CGOLS_CHEM_FUV=1, the default).
CHEMISTRY_KEYS = (
    {"n_H_xz", "element_error", "fuv_xz", "n_H_xy", "T_xy", "x_H2_xy", "x_Hp_xy"}
    | {f"x_{name.replace('+', 'p').replace('-', 'm')}_xz" for name in SPECIES}
    | {f"N_{form}_{plane}" for form in ("HI", "H2", "HII") for plane in ("xz", "xy")}
    | {f"mdot_{part}_z" for part in ("HI", "H2", "HII", "cool", "warm", "hot")}
)
#: The largest relative deviation of the atoms per unit mass from the composition of the run. The driver itself flags
#: 1e-6; the default (one composition, scaled onto it every step) keeps it at round-off.
ELEMENT_RTOL = 1e-12


def expected_frame_keys(emission, chemistry=False):
    planes = {"0": (), "y": ("_xz",), "xy": ("_xz", "_yz")}[emission]
    keys = FRAME_KEYS | {name + plane for name in EMISSION_MAPS for plane in planes}
    return keys | CHEMISTRY_KEYS if chemistry else keys

failures = []


def check(ok, message):
    print(("PASS " if ok else "FAIL ") + message)
    if not ok:
        failures.append(message)


def _frames(directory):
    files = sorted(glob.glob(os.path.join(directory, "frame_[0-9][0-9][0-9][0-9].npz")))
    return {float(np.load(f)["time_myr"]): f for f in files}


def run(rundir, tag, num_frames, checkpoints=None, final=True, emission="0", chemistry=False):
    frames = sorted(glob.glob(os.path.join(rundir, f"cgols_snapshots{tag}", "frame_*.npz")))
    check(len(frames) == num_frames, f"{tag}: {len(frames)} frames (expected {num_frames})")
    times = []
    for f in frames:
        data = np.load(f)
        expected = expected_frame_keys(emission, chemistry)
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


def same(path_a, path_b, rtol=None, hydro_rtol=None):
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
    tolerance = np.full(a.shape[0], rtol)
    if hydro_rtol is not None:
        tolerance[:HYDRO_ROWS] = hydro_rtol
    check(
        np.all(diff <= tolerance),
        f"{os.path.basename(path_b)} ~ {os.path.basename(path_a)}: max |diff| / max |value| per variable "
        f"{np.array2string(diff, precision=2)} (rtol {rtol:g}"
        + (f", the {HYDRO_ROWS} hydro rows {hydro_rtol:g}" if hydro_rtol is not None else "")
        + f"; bit for bit: {np.array_equal(a, b)})",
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


def chemistry(rundir, tag, log):
    files = sorted(glob.glob(os.path.join(rundir, f"cgols_snapshots{tag}", "frame_*.npz")))
    # np.max, not max(): a NaN in any frame must come out as NaN, which fails the comparison
    worst = float(np.max([np.max(np.load(f)["element_error"]) for f in files])) if files else np.inf
    check(worst <= ELEMENT_RTOL, f"{tag}: element_error of {len(files)} frames at most {worst:.1e} (<= {ELEMENT_RTOL:g})")
    text = open(log).read()
    unfinished = [line for line in text.splitlines() if "did not reach the end of their reaction step" in line]
    check(not unfinished, f"{tag}: no reaction left cells unfinished" + (f" ({unfinished[0]})" if unfinished else ""))
    # the order of the species in the state, as the driver prints it
    match = re.search(r"\(\d+ species: ([^)]+)\)", text)
    names = match.group(1).split() if match else []
    check(bool(names) and set(names) <= set(SPECIES), f"{tag}: species of the network in the log: {' '.join(names)}")
    if not names or not set(names) <= set(SPECIES):
        return
    # independent of cgols_chemistry.element_errors: the species are the last rows of the state, density the first
    state = np.load(os.path.join(rundir, "data", "final", f"cgols_final_state{tag}.npy"))
    species = dict(zip(names, state[-len(names):]))
    check(all(np.min(n) >= 0.0 for n in species.values()), f"{tag}: final state: no negative species")
    for element in ("H", "He", "C", "O", "Si"):
        atoms = sum(SPECIES[name][0].get(element, 0) * n for name, n in species.items()) / state[0]
        spread = float(np.max(atoms) / np.min(atoms) - 1.0)
        check(spread <= ELEMENT_RTOL, f"{tag}: final state: {element} per unit mass the same in every cell to {spread:.1e}")
    charge = np.abs(sum(SPECIES[name][1] * n for name, n in species.items()))
    scale = sum(abs(SPECIES[name][1]) * n for name, n in species.items())
    charge = float(np.max(charge / scale))
    check(charge <= 1e-9, f"{tag}: final state: net charge per charged particle at most {charge:.1e}")


def ranks(log0, log1):
    n0 = sum(line.startswith("[diag]") for line in open(log0))
    n1 = sum(line.startswith("[diag]") for line in open(log1))
    check(n0 > 0 and n1 == 0, f"[diag] lines: rank 0 {n0}, rank 1 {n1} (only rank 0 prints)")


def record(rundir, tag, legs, switch="", log=None):
    path = os.path.join(rundir, "data", f"cgols_checkpoints{tag}.numerics.json")
    recorded = json.load(open(path)) if os.path.exists(path) else {}
    check(list(recorded) == legs.split(","), f"{tag}: {path} holds the legs from step {list(recorded)} (expected {legs})")
    if switch and recorded:
        name, value = switch.split("=")
        last = list(recorded.values())[-1].get(name)
        check(last == json.loads(value), f"{tag}: the last leg is recorded with {name}={last!r} (expected {value})")
    if log is not None:
        text = open(log).read()
        said = re.findall(r"WARNING: (?:no record of|continuing checkpoint|\S+ does not hold).*", text)
        check("Restarting from" in text and not said, f"{tag}: restarted from its record without a warning {said}")


def _parse(args, valued=("--checkpoints", "--rtol", "--hydro-rtol", "--emission", "--emission-rtol")):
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
            chemistry="--chemistry" in options,
        )
    elif command == "same":
        same(
            positional[0],
            positional[1],
            float(options["--rtol"]) if "--rtol" in options else None,
            float(options["--hydro-rtol"]) if "--hydro-rtol" in options else None,
        )
    elif command == "differs":
        differs(positional[0], positional[1], float(options["--rtol"]))
    elif command == "frames":
        frames(positional[0], positional[1], emission_rtol=float(options.get("--emission-rtol", 0)))
    elif command == "chemistry":
        chemistry(positional[0], positional[1], positional[2])
    elif command == "ranks":
        ranks(positional[0], positional[1])
    elif command == "record":
        record(*positional)
    else:
        raise SystemExit(__doc__)
    sys.exit(1 if failures else 0)
