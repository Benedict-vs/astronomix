"""
The rank helpers (``astronomix.parallel.rank``), the multi-process ``latest_step`` scan, the rank-0-only progress
output and the restore guard of ``load_loop_checkpoint``.

In the default suite (one process): the helpers are identities, ``latest_step`` scans as before, a restore without a
sharding raises once more than one process is reported, the progress callback prints nothing on a rank other than 0,
the rank helpers and the progress module resolve the rank lazily (``jax.distributed.initialize`` still works after
loading them), and ``import astronomix`` works without Orbax. Marked ``slow``: the same on two JAX processes
(``_rank_helpers_2proc.py``, gloo collectives).
"""

# general
import os
import subprocess
import sys
import textwrap
from pathlib import Path

# testing
import pytest

# jax
import jax

# astronomix
from astronomix import SimulationParams, restart_from_latest_checkpoint
from astronomix._snapshotting import _orbax_storage
from astronomix._snapshotting._orbax_storage import latest_step, load_loop_checkpoint
from astronomix.parallel import barrier, broadcast_from_primary, is_primary, process_count, process_index
from astronomix.time_stepping import _progress_bar

HERE = Path(__file__).resolve().parent
REPOSITORY = HERE.parents[1]
sys.path.insert(0, str(HERE))
import _rank_helpers_2proc  # noqa: E402


def run_python(code, timeout=120):
    """Run ``code`` in a fresh CPU-only Python process that imports the astronomix of this checkout."""
    environment = dict(os.environ)
    environment.update(JAX_PLATFORMS="cpu", CUDA_VISIBLE_DEVICES="")
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(REPOSITORY)] + [p for p in environment.get("PYTHONPATH", "").split(os.pathsep) if p]
    )
    return subprocess.run(
        [sys.executable, "-c", textwrap.dedent(code)],
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def test_rank_helpers_in_one_process():
    assert process_index() == 0
    assert process_count() == 1
    assert is_primary()
    assert barrier("test_rank_helpers:one_process") is None
    value = {"a": [1, 2]}
    assert broadcast_from_primary(value) is value


def test_latest_step_in_one_process(tmp_path):
    assert latest_step(tmp_path / "missing") is None
    assert latest_step(tmp_path) is None
    for name in ("2", "17", "5", "not_a_step"):
        (tmp_path / name).mkdir()
    (tmp_path / "40").write_text("a file, not a step directory")
    assert latest_step(tmp_path) == 17
    assert latest_step(str(tmp_path)) == 17


def test_restore_without_sharding_raises_with_several_processes(monkeypatch, tmp_path):
    # the guard comes before any collective and before the directory is looked at
    monkeypatch.setattr(jax, "process_count", lambda: 2)
    with pytest.raises(ValueError, match="a sharding must be passed"):
        load_loop_checkpoint(tmp_path / "missing")
    with pytest.raises(ValueError, match="a sharding must be passed"):
        load_loop_checkpoint(tmp_path / "missing", 3)
    with pytest.raises(ValueError, match="a sharding must be passed"):
        restart_from_latest_checkpoint(tmp_path / "missing", SimulationParams())


def test_restore_without_sharding_in_one_process_is_unchanged(tmp_path):
    # one process: no ValueError, the usual "no checkpoint" error
    with pytest.raises(FileNotFoundError):
        load_loop_checkpoint(tmp_path)


class _TerminalStdout:
    """Wraps a stream and claims to be a terminal."""

    def __init__(self, stream):
        self._stream = stream

    def isatty(self):
        return True

    def __getattr__(self, name):
        return getattr(self._stream, name)


@pytest.mark.parametrize("primary", [True, False], ids=["rank-0", "other-rank"])
def test_progress_output_on_rank_0_only(monkeypatch, capsys, primary):
    monkeypatch.setattr(_progress_bar, "_is_primary_cache", [primary])
    _progress_bar._reset_progress_log()
    _progress_bar._show_progress(0.25, 1.0)  # plain-text log (captured stdout is not a terminal)
    plain = capsys.readouterr().out
    captured_stdout = sys.stdout
    sys.stdout = _TerminalStdout(captured_stdout)
    try:
        _progress_bar._show_progress(0.5, 1.0)  # terminal bar
    finally:
        sys.stdout = captured_stdout
    terminal = capsys.readouterr().out
    _progress_bar._reset_progress_log()
    if primary:
        assert "progress  25.0%" in plain
        assert "50.0%" in terminal and "|" in terminal
    else:
        assert plain == "" and terminal == ""


def test_rank_is_resolved_lazily():
    # rank.py and _progress_bar.py loaded on their own (importing the astronomix package creates the JAX backend,
    # see the next test): neither creates the backend, and jax.distributed.initialize still works afterwards
    result = run_python(f"""
        import importlib.util, socket
        def load(name, path):
            spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
        rank = load("rank_alone", {str(REPOSITORY / "astronomix/parallel/rank.py")!r})
        progress = load("progress_alone", {str(REPOSITORY / "astronomix/time_stepping/_progress_bar.py")!r})
        from jax._src import xla_bridge
        assert not xla_bridge.backends_are_initialized(), "backend created by loading the modules"
        assert progress._is_primary_cache == []
        import jax
        with socket.socket() as probe:
            probe.bind(("localhost", 0))
            port = probe.getsockname()[1]
        jax.distributed.initialize(f"localhost:{{port}}", num_processes=1, process_id=0)
        assert rank.process_count() == 1 and rank.is_primary()
        assert progress._is_primary() and progress._is_primary_cache == [True]
        jax.distributed.shutdown()
        print("OK")
    """)
    assert result.returncode == 0 and "OK" in result.stdout, result.stdout[-3000:] + result.stderr[-3000:]


@pytest.mark.xfail(
    strict=True,
    reason="importing astronomix creates the JAX backend (jnp defaults of option NamedTuples, first "
    "cooling_options.PiecewisePowerLawParams, also upstream 4e18d3a): call jax.distributed.initialize first",
)
def test_import_astronomix_creates_no_jax_backend():
    result = run_python("""
        import astronomix
        from jax._src import xla_bridge
        print("BACKEND" if xla_bridge.backends_are_initialized() else "NO BACKEND")
    """)
    assert result.returncode == 0, result.stderr[-3000:]
    assert "NO BACKEND" in result.stdout


@pytest.mark.parametrize("failure", ["ModuleNotFoundError", "AttributeError"])
def test_import_astronomix_without_orbax(failure):
    # Orbax missing (ModuleNotFoundError) or incompatible with the installed JAX (an AttributeError raised inside
    # orbax at import): astronomix imports, and the restart raises at the point of use
    result = run_python(f"""
        import sys, importlib.abc
        class HideOrbax(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path, target=None):
                if name == "orbax" or name.startswith("orbax."):
                    raise {failure}("orbax hidden by the test")
                return None
        sys.meta_path.insert(0, HideOrbax())
        import astronomix
        from astronomix._snapshotting import _orbax_storage
        assert _orbax_storage.ocp is None
        assert not [name for name in sys.modules if name.startswith("orbax")]
        try:
            astronomix.restart_from_latest_checkpoint("/nonexistent", astronomix.SimulationParams())
        except ModuleNotFoundError as error:
            assert "orbax-checkpoint is required" in str(error)
            print("OK")
    """)
    assert result.returncode == 0 and "OK" in result.stdout, result.stdout[-3000:] + result.stderr[-3000:]


def test_orbax_is_available_here():
    # the in-process tests above use the real Orbax
    assert _orbax_storage.ocp is not None


@pytest.mark.slow
def test_two_processes(tmp_path):
    codes, logs, timed_out = _rank_helpers_2proc.launch(tmp_path / "work", timeout=300)
    details = "\n".join(f"--- process {i} (exit {c}) ---\n{log[-4000:]}" for i, (c, log) in enumerate(zip(codes, logs)))
    assert not timed_out, details
    assert codes == [0, 0], details
    first, second = (_rank_helpers_2proc.results(log) for log in logs)

    assert first["process_index"] == 0 and second["process_index"] == 1
    assert first["process_count"] == second["process_count"] == 2
    assert first["is_primary"] is True and second["is_primary"] is False
    assert first["marker_seen_after_barrier"] and second["marker_seen_after_barrier"]

    # rank 0's value everywhere
    expected = {
        "broadcast_int": 7,
        "broadcast_tree": {"a": [0, 1, 2], "b": 0.5},
        "latest_missing": None,
        "latest_empty": None,
        "latest_steps": 10,
        "latest_different_listings": 5,
        "latest_only_process_1_has_steps": None,
        "latest_after_copy": 3,
        "restored_step": 3,
        "restored_equal": True,
        "restored_sharding": True,
        "unsharded_load": "ValueError",
        "unsharded_restart": "ValueError",
        "final_finite": True,
    }
    for name, value in expected.items():
        assert first[name] == value and second[name] == value, (name, first.get(name), second.get(name))

    # progress output on rank 0 only; the direct call resolved the rank on both processes
    assert first["progress_rank_cache"] == [True] and second["progress_rank_cache"] == [False]
    for section in ("progress_direct", "progress_plain", "progress_terminal"):
        text_0 = _rank_helpers_2proc.between(logs[0], section)
        text_1 = _rank_helpers_2proc.between(logs[1], section)
        assert "%" in text_0, (section, text_0)
        assert text_1.strip() == "", (section, text_1)
    assert _rank_helpers_2proc.between(logs[0], "progress_plain").count("progress ") >= 3
    assert "|" in _rank_helpers_2proc.between(logs[0], "progress_terminal")
