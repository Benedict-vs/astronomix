"""
The comparison of the end-to-end wiring test (``port/e2e/compare.py``, ``summary.py``) cannot call a broken pair equal.

The evidence of ``port/e2e/RESULTS.md`` is a table of "bit-identical" entries, so every way in which a pair of runs can
be broken must show as what it is. Each case writes two small synthetic run directories (the files of
``run_short.py``: ``state_<k>.npz``, ``steps.json``, ``meta.json``), breaks the second one in one way and checks the
verdict and the words of the table cell. No simulation runs; JAX is not used.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_e2e_compare.py
"""

# general
import json
import os
import sys

# testing
import pytest

# numerics
import numpy as np

_E2E = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "port", "e2e")
sys.path.insert(0, _E2E)

import compare  # noqa: E402
import summary  # noqa: E402

VARIABLES = ("density", "pressure", "internal_energy", "vx", "vy", "vz")
STEPS = 5
DUMPS = (0, 1, 5)


def write_run(directory, edit=None, edit_dump=5, steps=STEPS, dumps=DUMPS, dt=None, clock=None, record=None):
    """One synthetic run directory; ``edit(state)`` changes the arrays of the dump ``edit_dump``."""
    os.makedirs(directory)
    rng = np.random.default_rng(1)
    dt = dt or (lambda k: 0.1)
    for k in dumps:
        state = {name: (1 + rng.random((4, 4, 4))).astype("f4") for name in VARIABLES}
        if edit is not None and k == edit_dump:
            state = edit(state) or state
        np.savez(os.path.join(directory, f"state_{k:04d}.npz"), time=np.float64(0.1 * k), dtype="float32", **state)
    records = [
        dict(step=k + 1, t=clock(k) if clock else 0.1 * k, dt=dt(k), attempts=1, floor_cells=0) for k in range(steps)
    ]
    for step, values in (record or {}).items():
        records[step - 1].update(values)
    with open(os.path.join(directory, "steps.json"), "w") as f:
        json.dump(records, f)
    with open(os.path.join(directory, "meta.json"), "w") as f:
        json.dump(dict(side="main", repo=str(directory), commit="c", steps=STEPS), f)
    return str(directory)


@pytest.fixture
def pair(tmp_path):
    """``pair(main_arguments, port_arguments) -> (result, table cell)``."""

    def make(main=None, port=None):
        sides = (("main", main), ("port", port))
        directories = [write_run(tmp_path / side, **(arguments or {})) for side, arguments in sides]
        result = compare.compare(*directories)
        json.dumps(result)  # the result must stay serializable
        compare.summary(result)
        return result, summary.cell(result)

    return make


def set_cells(name, value, cells=1):
    def edit(state):
        state[name].flat[:cells] = value

    return edit


def fill(value):
    def edit(state):
        for array in state.values():
            array[...] = value

    return edit


def assert_no_agreement(result, cell, verdict):
    assert result["verdict"] == verdict
    assert "bit-identical" not in cell
    if 5 in result["states"] and not result["states"][5]["identical"]:
        assert not compare.state_text(result["states"][5]).startswith("0")


def test_equal_runs_are_bit_identical(pair):
    result, cell = pair()
    assert result["verdict"] == "bit-identical"
    assert cell == "bit-identical (5 steps)"


@pytest.mark.parametrize("name", VARIABLES)
@pytest.mark.parametrize("side", ("main", "port"))
def test_nan_on_one_side_only(pair, name, side):
    result, cell = pair(**{side: dict(edit=set_cells(name, np.nan))})
    assert_no_agreement(result, cell, "differs")
    assert "NaN CELLS DIFFER" in cell and "1 on one side only" in cell
    assert result["states"][5]["nonfinite_cells"] == ((1, 0) if side == "main" else (0, 1))


def test_different_nan_cells(pair):
    result, cell = pair(dict(edit=set_cells("vx", np.nan, 3)), dict(edit=set_cells("vx", np.nan, 2)))
    assert_no_agreement(result, cell, "differs")
    assert "NaN CELLS DIFFER: 3 main, 2 port, 1 on one side only" in cell


def test_infinity_is_not_nan(pair):
    result, cell = pair(dict(edit=set_cells("vx", np.inf)), dict(edit=set_cells("vx", np.nan)))
    assert_no_agreement(result, cell, "differs")
    assert "1 on one side only" in cell


def test_same_nan_cells_are_named(pair):
    edit = set_cells("pressure", np.nan, 2)
    result, cell = pair(dict(edit=edit), dict(edit=edit))
    assert result["verdict"] == "bit-identical"
    assert "the same 2 cells NaN" in cell


def test_all_nan_on_both_sides_is_no_evidence(pair):
    result, cell = pair(dict(edit=fill(np.nan)), dict(edit=fill(np.nan)))
    assert_no_agreement(result, cell, "empty")
    assert cell.startswith("EMPTY") and "all cells NaN on both sides" in cell


def test_all_nan_on_one_side(pair):
    result, cell = pair(None, dict(edit=fill(np.nan)))
    assert_no_agreement(result, cell, "differs")
    assert "ALL CELLS NaN on port only" in cell


def test_all_zero_on_both_sides_is_no_evidence(pair):
    result, cell = pair(dict(edit=fill(0.0)), dict(edit=fill(0.0)))
    assert_no_agreement(result, cell, "empty")
    assert cell.startswith("EMPTY") and "all variables zero on both sides" in cell


def test_one_variable_zero_on_both_sides_is_no_evidence(pair):
    edit = set_cells("vz", 0.0, 64)
    result, cell = pair(dict(edit=edit), dict(edit=edit))
    assert_no_agreement(result, cell, "empty")
    assert cell.startswith("EMPTY") and "all-zero variables: vz" in cell


def test_one_variable_zero_on_one_side(pair):
    result, cell = pair(None, dict(edit=set_cells("vz", 0.0, 64)))
    assert_no_agreement(result, cell, "differs")
    assert "ALL-ZERO variables: main none, port vz" in cell


def test_port_stopped_early(pair):
    result, cell = pair(None, dict(steps=3, dumps=(0, 1)))
    assert_no_agreement(result, cell, "incomplete")
    assert cell.startswith("INCOMPLETE") and "STEPS 5 main / 3 port of 5" in cell and "DUMPS" in cell


def test_both_stopped_early(pair):
    result, cell = pair(dict(steps=3, dumps=(0, 1)), dict(steps=3, dumps=(0, 1)))
    assert_no_agreement(result, cell, "incomplete")
    assert "STEPS 3 main / 3 port of 5" in cell


def test_missing_dump(pair):
    result, cell = pair(None, dict(dumps=(0, 1)))
    assert_no_agreement(result, cell, "incomplete")
    assert "DUMPS [0, 1, 5] main, [0, 1] port" in cell


@pytest.mark.parametrize("side", ("main", "port"))
def test_missing_variable(pair, side):
    result, cell = pair(**{side: dict(edit=lambda state: {k: v for k, v in state.items() if k != "vz"})})
    assert_no_agreement(result, cell, "incomplete")
    assert f"vz missing on {side}" in cell


def test_other_dtype_with_equal_values(pair):
    result, cell = pair(None, dict(edit=lambda state: {k: v.astype("f8") for k, v in state.items()}))
    assert_no_agreement(result, cell, "incomplete")
    assert "density dtype float32/float64" in cell


def test_other_shape(pair):
    result, cell = pair(None, dict(edit=lambda state: {k: v[:1] for k, v in state.items()}))
    assert_no_agreement(result, cell, "incomplete")
    assert "density shape (4, 4, 4)/(1, 4, 4)" in cell


def test_equal_values_with_other_bytes(pair):
    """-0.0 == 0.0, but the bytes differ: not bit-identical."""
    result, cell = pair(dict(edit=set_cells("vx", 0.0)), dict(edit=set_cells("vx", -0.0)))
    assert_no_agreement(result, cell, "differs")
    assert "values equal, bytes differ" in cell


def test_one_unit_in_the_last_place(pair):
    def edit(state):
        state["density"].flat[0] = np.nextafter(state["density"].flat[0], np.float32(9))

    result, cell = pair(None, dict(edit=edit))
    assert_no_agreement(result, cell, "differs")


def test_time_step_differs_after_the_last_dump_before_the_end(pair):
    """The whole dt sequence counts, also where the dumped states are equal."""
    result, cell = pair(None, dict(dt=lambda k: 0.1 if k != 3 else 0.1001))
    assert_no_agreement(result, cell, "differs")
    assert "dt s4 1e-03" in cell


def test_nan_time_step_on_one_side(pair):
    result, cell = pair(None, dict(dt=lambda k: 0.1 if k != 3 else float("nan")))
    assert_no_agreement(result, cell, "differs")
    assert "dt s4 inf" in cell


def test_clock_differs(pair):
    result, cell = pair(None, dict(clock=lambda k: 0.1 * k + (1e-8 if k == 2 else 0.0)))
    assert_no_agreement(result, cell, "differs")
    assert "dt = but t from s3" in cell


def test_step_retries_differ(pair):
    result, cell = pair(None, dict(record={2: dict(attempts=3)}))
    assert_no_agreement(result, cell, "differs")
    assert "attempts from s2" in cell and "retries 0/2" in cell


def test_retries_of_a_dead_run_are_separated(pair):
    """Retries from the first step on whose dt is not positive (a state that is already NaN) are not evidence."""
    dead = dict(dt=lambda k: 0.1 if k < 3 else 0.0, record={2: dict(attempts=2), 4: dict(attempts=9)})
    result, _ = pair(dead, dead)
    assert result["steps"]["retries"] == (9, 9)
    assert result["steps"]["sound_retries"] == (1, 1)


def test_different_start_states(pair):
    result, cell = pair(None, dict(edit=set_cells("vx", 7.0), edit_dump=0))
    assert_no_agreement(result, cell, "differs")
    assert "START STATES DIFFER" in cell


def test_failed_run(tmp_path):
    write_run(tmp_path / "main")
    os.makedirs(tmp_path / "port")
    result = compare.compare(str(tmp_path / "main"), str(tmp_path / "port"))
    assert_no_agreement(result, summary.cell(result), "incomplete")
    assert "FAILED: port: no steps.json" in summary.cell(result)


# ----------------------------------------------------------------------------------------------------------------
# whole directories (matrix.py loop)
# ----------------------------------------------------------------------------------------------------------------


def write_tree(directory, frame=None, lines=3):
    """A run directory of the driver's own loop: the final state, one frame, the diag log."""
    os.makedirs(os.path.join(directory, "run", "cgols_logs"))
    np.savez(os.path.join(directory, "prep_final.npz"), density=np.arange(1.0, 9.0), dtype="float64")
    if frame is not None:
        np.savez(os.path.join(directory, "run", "frame_0000.npz"), **frame)
    with open(os.path.join(directory, "run", "cgols_logs", "cgols_diag_port.log"), "w") as f:
        f.writelines(f"[diag] t={k}\n" for k in range(lines))
    return str(directory)


@pytest.mark.parametrize(
    "port, verdict, words",
    [
        (dict(frame=dict(sigma=np.ones(4))), "bit-identical", "2 files, 3 arrays, 3 byte for byte equal"),
        (dict(frame=dict(sigma=np.full(4, 1.5))), "differs", "sigma differ"),
        (dict(frame=dict(sigma=np.full(4, np.nan))), "differs", "NaN 0/4 of 4"),
        (dict(frame=dict(sigma=np.ones(4, "f4"))), "incomplete", "dtype float64/float32"),
        (dict(frame=dict(other=np.ones(4))), "incomplete", "sigma missing on port"),
        (dict(frame=None), "incomplete", "frame_0000.npz missing on port"),
        (dict(frame=dict(sigma=np.ones(4)), lines=2), "incomplete", "(3, 2)"),
    ],
)
def test_tree(tmp_path, port, verdict, words):
    main = write_tree(tmp_path / "main", frame=dict(sigma=np.ones(4)))
    result = compare.compare_tree(main, write_tree(tmp_path / "port", **port))
    assert result["verdict"] == verdict
    assert words in compare.tree_summary(result)


def test_two_empty_trees_are_no_evidence(tmp_path):
    for side in ("main", "port"):
        os.makedirs(tmp_path / side)
    assert compare.compare_tree(str(tmp_path / "main"), str(tmp_path / "port"))["verdict"] == "incomplete"


def test_exit_codes():
    assert [compare.EXIT_CODES[v] for v in ("bit-identical", "differs", "empty", "incomplete")] == [0, 1, 2, 2]
