"""
The table of the full comparison runs (``port/l2/compare_runs.py``) says what its definitions say.

Small synthetic runs (frames, diag log, console log, cluster table; 8 x 8 x 16 cells) are written to ``tmp_path`` in
the layout of the CGOLS folder and compared through the command line of the script. No simulation runs.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_l2_compare.py
"""

# general
import importlib.util
import json
import os
import sys

# testing
import pytest

# numerics
import numpy as np

_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "port", "l2", "compare_runs.py")
_environment = dict(os.environ)
_spec = importlib.util.spec_from_file_location("l2_compare_runs", _SCRIPT)
compare_runs = importlib.util.module_from_spec(_spec)
sys.modules["l2_compare_runs"] = compare_runs  # the dataclasses look their module up
_spec.loader.exec_module(compare_runs)
os.environ.clear()  # the script hides the GPUs; the other tests of the session keep their settings
os.environ.update(_environment)

NX, NZ = 8, 16
TIMES_MYR = np.arange(61) * 1.25
CODE_TIME_MYR = 9.7779222
START_MASS = 1978.0
Z = (np.arange(NZ) + 0.5) * 20.0 / NZ - 10.0


def write_run(root, tag, rate=lambda t: 3.0, frames=61, drop=None, edit=None, extra=None, mass_end=1800.0,
              diag_edit=None, console="run{}_console.log", clusters=None):  # fmt: skip
    """
    One synthetic run below ``root``: ``rate(t)`` leaves through each pair of planes, half up and half down.

    drop: ``(array, frame index)`` to leave out; edit: changes the dictionary of a frame; extra: more arrays of a frame.
    """
    folder = root / f"cgols_snapshots{tag}"
    folder.mkdir(parents=True)
    logs = root / "cgols_logs"
    logs.mkdir(exist_ok=True)
    for index, t in enumerate(TIMES_MYR[:frames]):
        frame = dict(
            time_myr=np.float32(t),
            n_xz=np.full((NX, NZ), 0.5, "f4"),
            T_xz=np.full((NX, NZ), 1e6, "f4"),
            n_xy=np.full((NX, NX), 0.5, "f4"),
            mdot_z=(0.5 * rate(t) * np.sign(Z)).astype("f4"),
            vr_xz=np.full((NX, NZ), 700.0, "f4"),
        )
        frame.update(extra(t) if extra else {})
        if edit:
            edit(index, frame)
        if drop and drop[1] == index:
            del frame[drop[0]]
        np.savez(folder / f"frame_{index:04d}.npz", **frame)
    lines = []
    steps = np.linspace(0.0, TIMES_MYR[frames - 1], 10 * frames)[1:]
    for k, t in enumerate(steps):
        mass = START_MASS + (mass_end - START_MASS) * (t - steps[0]) / (75.0 - steps[0])
        lines.append(f"[diag] t={t / CODE_TIME_MYR:.9e}  min_rho=2.000e-04  min_P=3.000e-05  max|v|=1.000e+01  "
                     f"max_T(code)=6.000e+01  max_rho=4.000e+02@(1,2,3)  mass={mass:.7e} dM=-1.000e-03")
    if diag_edit:
        lines = diag_edit(lines)
    (logs / f"cgols_diag{tag}.log").write_text("\n".join(lines) + "\n")
    (logs / console.format(tag)).write_text(
        "time_integration wall time: 1218.0 s (20.3 min, 0.34 h) on 1 GPU(s), split (1, 1, 1, 1)\n"
    )
    if clusters is not None:
        np.savez(folder / "clusters.npz", placement=np.str_("random"), birth_times=clusters)


@pytest.fixture
def compare(tmp_path):
    """``compare(name, reference, port) -> (entry of results.json, RESULTS.md)``; the arguments go to write_run."""

    def run(name="A256", reference=None, port=None, options=()):
        spec = compare_runs.RUNS[name]
        chem = dict(console="run{}.out") if name.startswith("chem") else {}
        if reference is not False:
            write_run(tmp_path / "main", spec.ref_tag, **chem, **(reference or {}))
        if port is not False:
            write_run(tmp_path / "port", f"_port_{name}", **chem, **(port or {}))
        out = tmp_path / "out"
        compare_runs.main(["--runs", name, "--ref-root", str(tmp_path / "main"), "--port-root", str(tmp_path / "port"),
                           "--out", str(out), "--workers", "1", *options])  # fmt: skip
        return json.loads((out / "results.json").read_text())[name], (out / "RESULTS.md").read_text()

    return run


def test_constant_outflow_gives_its_rate_and_equal_runs_give_zero(compare):
    result, text = compare()
    numbers = result["numbers"]
    assert numbers["mdot_mean"]["reference"] == pytest.approx(3.0, rel=1e-6)
    assert numbers["mdot_peak"]["port"] == pytest.approx(3.0, rel=1e-6)
    assert result["mean_over_myr"] == [40.0, 75.0]
    assert all(entry["difference"] in (0.0, None) for entry in numbers.values())
    assert result["fields"]["profile_differences"] == {"n": [0.0, 0.0], "T": [0.0, 0.0], "v": [0.0, 0.0]}
    assert result["fields"]["slice_n"] == result["fields"]["slice_T"] == [0.0, 0.0]
    assert result["verdict"] == "within 10 %" and result["status"] == "complete"
    assert "| A256 | 40-75 Myr | 3.00 | 3.00 | 0 % |" in text


def test_the_mean_is_over_the_frames_after_40_until_75_myr(compare):
    # 1.25 Myr cadence: 28 frames in (40, 75]; a rate of t averages to 58.125, the frame at 40 Myr would lower it
    result, _ = compare(port=dict(rate=lambda t: t))
    numbers = result["numbers"]
    assert numbers["mdot_mean"]["port"] == pytest.approx(TIMES_MYR[33:].mean(), rel=1e-6)
    assert numbers["mdot_peak"]["port"] == pytest.approx(75.0)
    assert numbers["mdot_peak_time"]["port"] == pytest.approx(75.0)


def test_mass_budget(compare):
    numbers = compare()[0]["numbers"]
    injected = 0.5 * (1.5 + 12.0) * 5.0 * 2 + 12.0 * 30.0 + 1.5 * 30.0  # the feedback schedule, 1e6 Msun
    assert numbers["mass_injected"]["reference"] == pytest.approx(injected, rel=1e-4)
    assert numbers["mass_start"]["reference"] == pytest.approx(START_MASS)
    assert numbers["mass_end"]["reference"] == pytest.approx(1800.0)
    assert numbers["mass_left"]["reference"] == pytest.approx(START_MASS + injected - 1800.0, rel=1e-4)
    assert numbers["mass_left_ends"]["reference"] == pytest.approx(3.0 * 75.0, rel=1e-6)
    assert "missing" in numbers["mass_closure_percent"]["reference"]


def test_energy_outflow_and_budget_error_from_the_3d_records(compare, tmp_path):
    """Records of the analysis scripts: the 5 kpc plane summed over phases, on the snapshots both runs have."""

    def record(t, edot):
        plane = np.zeros((8, 3))
        plane[5] = [0.0, 0.25 * edot, 0.75 * edot]
        return dict(time_myr=t, edot_net=plane, mdot_net=np.zeros((8, 3)))

    left = START_MASS + compare_runs.injected_mass(75.0) - 1800.0
    options = []
    for side, steps, factor in (("ref", range(1, 61), 1.0), ("port", range(4, 61, 4), 1.2)):
        planes = {k: record(1.25 * k, factor * (1e42 if k % 4 == 0 else 9e42)) for k in steps}
        # a constant flux through the faces after t = 0, trapezoid from zero over the common snapshots
        shells = {k: dict(time_myr=1.25 * k, side_mdot_net_z=np.full((4, 2), left / 72.5 / 16), cap_mdot_net=np.full(4, left / 72.5 / 8))
                  for k in steps}  # fmt: skip
        for kind, records in (("planes", planes), ("shells", shells)):
            path = tmp_path / f"{side}_{kind}.npz"
            np.savez(path, records=np.array(records, dtype=object))
            options += [f"--{side}-cache", f"A256:{kind}={path}"] if kind == "planes" else [f"A256:{kind}={path}"]
    result, _ = compare(options=options)
    numbers = result["numbers"]
    assert numbers["edot_mean"]["reference"] == pytest.approx(1e42)  # the 9e42 snapshots are not on the port side
    assert numbers["edot_mean"]["difference"] == pytest.approx(20.0)
    assert numbers["mass_left_measured"]["reference"] == pytest.approx(left)
    assert numbers["mass_closure_percent"]["reference"] == pytest.approx(0.0, abs=1e-3)
    assert result["verdict"] == "LOOK" and any("mean energy outflow +20.0 %" in line for line in result["look"])


def test_thirty_frames_are_partial_and_compared_over_the_common_time(compare):
    result, text = compare(port=dict(frames=30, rate=lambda t: 3.0))
    assert result["status"] == "partial: port 30 frames, to t = 36.2 Myr"
    assert result["mean_over_myr"] == [0.0, 36.25]
    assert result["numbers"]["mdot_mean"]["difference"] == 0.0
    # the mass of the reference at the common time, not at 75 Myr
    assert result["numbers"]["mass_end"]["reference"] == pytest.approx(START_MASS - 178.0 * 36.25 / 75.0, rel=1e-3)
    assert "Not the full run" in text and "partial: port 30 frames" in text.split("## A256")[0]


@pytest.mark.parametrize("name", list(compare_runs.RUNS))
def test_no_port_frames_are_pending(compare, name):
    result, text = compare(name, port=False)
    assert result["verdict"] == "pending"
    assert "pending: no frames of the port (0 port frames found)" in text
    assert result["numbers"]["mdot_mean"]["reference"] == pytest.approx(3.0, rel=1e-6)


@pytest.mark.parametrize("factor, verdict", [(1.12, "LOOK"), (0.88, "LOOK"), (1.09, "within 10 %")])
def test_ten_percent_criterion(compare, factor, verdict):
    result, text = compare(port=dict(rate=lambda t: 3.0 * factor))
    assert result["numbers"]["mdot_mean"]["difference"] == pytest.approx(100 * (factor - 1), rel=1e-4)
    assert result["verdict"] == verdict
    assert ("**LOOK**" in text) == (verdict == "LOOK")


def test_a_missing_array_is_reported(compare):
    result, text = compare(port=dict(drop=("mdot_z", 7)))
    reason = "array mdot_z missing in 1 of 61 frames (first: frame_0007.npz)"
    assert result["numbers"]["mdot_mean"]["port"] == {"missing": reason}
    assert "mean mass outflow" in result["not_compared"]
    assert reason in text and "Not compared: mean mass outflow" in text


def test_a_missing_slice_and_an_additional_array_are_reported(compare):
    result, text = compare(port=dict(drop=("T_xz", 60), extra=lambda t: dict(new_map=np.zeros(3))))
    assert "array T_xz missing in frame_0060.npz" in result["fields"]["slice_missing"]
    assert "arrays only in the frames of the reference: T_xz" in text
    assert "arrays only in the frames of the port: new_map" in text


def test_an_unreadable_frame_is_reported(compare, tmp_path):
    write_run(tmp_path / "port", "_port_A256")
    (tmp_path / "port" / "cgols_snapshots_port_A256" / "frame_0060.npz").write_bytes(b"PK\x03\x04 half written")
    result, text = compare(port=False)
    assert result["status"].startswith("partial: port 60 frames")
    assert "Unreadable frame files of the port: frame_0060.npz" in text


def test_axis_profiles(compare):
    """The central columns: arithmetic mean of n, T and v_z weighted with n, v_z = sign(z) v_r."""

    def edit(index, frame):
        frame["n_xz"][NX // 2 - 1], frame["n_xz"][NX // 2] = 1.0, 3.0
        frame["T_xz"][NX // 2 - 1], frame["T_xz"][NX // 2] = 1e6, 2e6
        frame["vr_xz"][NX // 2 - 1], frame["vr_xz"][NX // 2] = 100.0, 200.0

    result, _ = compare(port=dict(edit=edit))
    # n: 2 against 0.5; T: 1.75e6 against 1e6; v: 175 against 700 km/s
    assert result["fields"]["profile_differences"]["n"] == pytest.approx([300.0, 300.0])
    assert result["fields"]["profile_differences"]["T"] == pytest.approx([75.0, 75.0])
    assert result["fields"]["profile_differences"]["v"] == pytest.approx([75.0, 75.0])


def test_log_activity(compare):
    """Steps, wall time per step, floors, NaN lines, the steps repeated after a restart, and an isolated short step."""

    def edit(lines):
        lines[100] = lines[100].replace("min_rho=2.000e-04", "min_rho=1.000e-04").replace("min_P=3.000e-05", "min_P=9.0e-06")
        lines[200] += "  <-- NaN/inf!"
        t = [float(line.split("t=")[1].split()[0]) for line in lines]
        lines.insert(301, lines[300].replace(f"t={t[300]:.9e}", f"t={t[300] + 0.3 * (t[301] - t[300]):.9e}"))
        return lines[:400] + lines[390:]  # a restart took steps 390-399 again

    result, _ = compare(port=dict(diag_edit=edit))
    port = {key: entry["port"] for key, entry in result["numbers"].items()}
    assert port["steps"] == 610 and result["numbers"]["steps"]["reference"] == 609
    assert port["s_per_step"] == pytest.approx(1218.0 / 610)
    assert port["restarts"] == 1 and port["nan_lines"] == 1 and port["halved_steps"] == 1
    assert port["steps_at_rho_floor"] == 1 and port["steps_at_p_floor"] == 1
    assert port["min_rho"] == 1e-4 and port["min_p"] == 9e-6
    assert port["retries"] == {"missing": "not logged"}
    assert result["verdict"] == "LOOK" and any("NaN" in line for line in result["look"])


@pytest.mark.parametrize("change, verdict", [(0.0, "within 10 %"), (0.5, "LOOK")])
def test_cluster_tables(compare, change, verdict):
    table = np.arange(6.0).reshape(3, 2)
    result, _ = compare("C256", dict(clusters=table), dict(clusters=table + change))
    assert result["verdict"] == verdict
    assert result["clusters"][0] == (change == 0.0)


def test_chemistry_numbers(compare):
    column = 1e20

    def extra(t):
        species = {f"N_{form}_xz": np.full((NX, NZ), column, "f4") for form in ("HI", "HII", "H2")}
        return dict(species, element_error=np.array([1e-15, 3e-15 if t == 30.0 else 2e-15]), n_H_xz=np.ones((NX, NZ)),
                    x_Cp_xz=np.full((NX, NZ), 1.4e-4), mdot_cool_z=0.1 * np.sign(Z))  # fmt: skip

    result, _ = compare("chem256fuv", dict(extra=extra), dict(extra=extra))
    reference = {key: entry["reference"] for key, entry in result["numbers"].items()}
    # 1e20 atoms per cm^2 over the 10 x 20 kpc plane
    expected = column * 200.0 * (3.0856776e21) ** 2 * 1.6735328e-24 / 1.98841e33 / 1e6
    assert reference["mass_HI"] == pytest.approx(expected, rel=1e-4)
    assert reference["mass_H2"] == pytest.approx(2 * expected, rel=1e-4)
    assert reference["element_error"] == pytest.approx(3e-15)
    assert reference["cool_outflow_net"] == pytest.approx(0.2)
    assert reference["cplus_plane"] == pytest.approx(1.4e-4)
    assert reference["mass_CO"] == {"missing": "CO is not in the network"}


def test_run_to_run_scatter_of_repeats(compare, tmp_path):
    for seed, rate in ((1, 3.1), (2, 2.9), (3, 3.0)):
        write_run(tmp_path / "main" / "x", f"{seed}", rate=lambda t, rate=rate: rate)
        target = tmp_path / "main" / "cgols_snapshots_diagnostics"
        target.mkdir(exist_ok=True)
        (tmp_path / "main" / "x" / f"cgols_snapshots{seed}").rename(target / f"A256s{seed}")
    result, text = compare()
    assert result["numbers"]["mdot_mean"]["run_to_run"] == pytest.approx(100 * 0.2 / 3.0, rel=1e-4)
    assert "| 6.7 % | within 10 %" in text


def test_unknown_run_name_is_an_error():
    with pytest.raises(SystemExit):
        compare_runs.main(["--out", "unused", "--port-frames", "A265=/nowhere"])
