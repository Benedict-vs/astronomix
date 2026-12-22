"""
The chemistry module on the port (``port/PORT_SPEC.md`` D2, D3, D8, D9; task M3), finite-difference solver only.

* ``test_registry_equals_main`` (golden c): the species are the last block of the state, behind the dual-energy row
  and the passive scalars, at the indices of the fork (``make_golden_chemistry.py``, main checkout in a separate
  process) for hydro and MHD layouts.
* ``test_reaction_equals_main`` (golden a): the once-per-step update with the chemistry gives bit for bit the
  fork's result (``_iteration_level_updates`` of main) for every reaction solver of the runs (vmapped Kvaerno5, the
  per-cell kernel, the emulator, the stiff-core hybrid), with a radiation field per cell at the middle of the step
  (a FUV luminosity that rises 100-fold over the step), with sub-cycling (a reaction that is due, one that is
  skipped, the density gate), with the dual-energy ``g`` resynced.
* ``test_transport_equals_main``, ``test_step_equals_main`` (golden b): the species transport (advected abundances
  per unit mass with and without the restoration of the element totals, a run of one composition, a CGOLS wind
  whose gas has a composition of its own) and one whole LSRK4 step of ``_evolve_state_fd`` bit for bit.
* ``test_clock_*``: the chemistry sub-cycling reacts at the times of the fork's run (golden), over the whole time of
  the run and on its last step; a retried step reacts over the step it takes and advances the clock once; a
  TO_DISK run in two segments equals two integration calls (every segment end is a reaction time) and a restart
  from the middle checkpoint equals the uninterrupted run; every loop backend starts each call with an empty clock
  and returns it flushed; the flush of the last step holds in single precision.
* ``test_density_floor_scales_the_species``: the hard floor gives added mass the composition of its cell.
* ``test_sharded_equals_one_device``: on four devices (``chemistry_multidevice.py --solver fd`` of the fork) the
  run equals the one-device run, and the atoms of every element per unit mass stay what they were.
* ``test_element_totals_with_the_wind``: element totals in a short run with the CGOLS wind and reactions.

The golden tests need the reaction solvers of the case (diffrax; the kernel also gradsolve and warp-lang) and skip
without them; the transport, the registry and the emulator need none.

    JAX_PLATFORMS=cpu python -m pytest pytests/port/test_chemistry_port.py
"""

# general
import os
import shutil
import sys

# testing
import pytest

# jax
import jax
import jax.numpy as jnp
from jax.sharding import AxisType, NamedSharding, PartitionSpec

# numerics
import numpy as np

# astronomix
from astronomix import (
    SimulationParams,
    construct_primitive_state,
    finalize_config,
    get_registered_variables,
    time_integration,
)
from astronomix._modules._chemistry.chemistry_options import SOURCE_COMPOSITION_FIXED
from astronomix._modules._per_step_updates import _apply_density_floor
from astronomix.option_classes.simulation_config import (
    BACKWARDS,
    OPEN_BOUNDARY,
    POSITIVITY_HARD_FLOOR,
    TO_DISK,
    BoundarySettings,
    BoundarySettings1D,
    PositivityConfig,
)
from astronomix.time_stepping._chemistry_clock import chemistry_schedule

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import _chemistry_cases as cases  # noqa: E402

pytestmark = pytest.mark.x64

GOLDEN = os.path.join(_HERE, "golden", "chemistry_main.npz")

#: The golden results are bit for bit those of the fork at the same number of CPU threads (checked at 8, 16 and 32:
#: the fork at 16 threads equals the port at 16 threads bit for bit). XLA:CPU splits its loops by the number of
#: threads, and a cell at the edge of a split can round differently: the golden (32 threads) and a run on 16 threads
#: differ by up to 3 units in the last place in a few cells of the transport. The comparisons allow this many.
ULPS = 8


def _assert_equal_to_rounding(actual, desired, ulps=ULPS):
    """``actual`` equals ``desired`` to ``ulps`` units in the last place in every element (bit for bit at 0)."""
    actual, desired = np.asarray(actual), np.asarray(desired)
    assert actual.shape == desired.shape, (actual.shape, desired.shape)
    assert actual.dtype == desired.dtype, (actual.dtype, desired.dtype)
    spacing = np.spacing(np.maximum(np.abs(actual), np.abs(desired)))
    distance = np.abs(actual - desired) / spacing
    worst = np.unravel_index(np.argmax(distance), distance.shape) if distance.size else ()
    assert distance.max(initial=0.0) <= ulps, (
        f"{distance.max():.3g} ulp at {worst}: {actual[worst]!r} against {desired[worst]!r}, "
        f"{int((distance > 0).sum())} of {distance.size} elements differ"
    )


@pytest.fixture(scope="module")
def golden():
    return dict(np.load(GOLDEN))


@pytest.fixture(scope="module")
def scratch(tmp_path_factory):
    return str(tmp_path_factory.mktemp("chemistry_port"))


def _needs(*modules):
    for module in modules:
        pytest.importorskip(module)


def _solver_modules(case):
    solver = cases.REACTION_CASES[case]["solver"]
    if solver == "emulator":
        return ()
    if solver == "kernel":
        return ("diffrax", "gradsolve", "warp")
    return ("diffrax",)


def test_golden_comes_from_a_clean_main(golden):
    assert bool(golden["meta/library_clean"])
    assert str(golden["meta/library"]).startswith("/export/home/bschuber/astronomix")
    assert len(str(golden["meta/commit"])) == 40


# -------------------------------------------------------------
# ======================= (c) the registry ====================
# -------------------------------------------------------------


@pytest.mark.parametrize("case", list(cases.REGISTRY_CASES))
def test_registry_equals_main(golden, case):
    assert tuple(golden["registry/fields"]) == cases.REGISTRY_FIELDS
    layout = cases.registry_layout(case)
    np.testing.assert_array_equal(layout, golden[f"registry/{case}"])
    fields = dict(zip(cases.REGISTRY_FIELDS, layout))
    # the last block: behind everything else
    assert fields["chemistry_species_index"] + fields["num_chemical_species"] == fields["num_vars"]
    assert fields["chemistry_species_index"] > max(fields["internal_energy_index"], fields["passive_scalar_index"])


def test_registry_without_chemistry_is_upstream():
    """Without the chemistry the registry has no species block (the fields keep their defaults)."""
    registered_variables = get_registered_variables(cases.simulation_config(num_passive_scalars=2))
    assert not registered_variables.chemistry_species_active
    assert registered_variables.chemistry_species_index == -1 and registered_variables.num_chemical_species == 0
    assert registered_variables.num_vars == 7


# -------------------------------------------------------------
# ======================= (a) the reaction ====================
# -------------------------------------------------------------


@pytest.mark.parametrize("case", list(cases.REACTION_CASES))
def test_reaction_equals_main(golden, scratch, case):
    _needs(*_solver_modules(case))
    state = cases.reaction_case(scratch, case)[3]
    np.testing.assert_array_equal(np.asarray(state), golden[f"reaction/{case}/input"])
    reacted = np.asarray(cases.per_step_reaction(scratch, case))
    _assert_equal_to_rounding(reacted, golden[f"reaction/{case}/output"])
    if case != "kvaerno5_subcycle_skip":
        assert np.abs(reacted - np.asarray(state)).max() > 0.0


def test_radiation_at_the_middle_of_the_step(scratch):
    """The radiation field of every cell is the field of the sources at the middle of the step: the per-step update
    equals ``update_chemistry`` with ``fuv_radiation_field`` at ``t + dt / 2``, and not at the end of the step."""
    _needs("diffrax")
    from astronomix._modules._chemistry._chemistry import update_chemistry
    from astronomix._modules._cooling._cooling import fuv_radiation_field
    from astronomix._modules._per_step_updates import per_step_updates

    config, params, registered_variables, state, helper_data, dt, current_time, _ = cases.reaction_case(
        scratch, "kvaerno5_radiation"
    )
    reacted = per_step_updates(state, dt, config, params, helper_data, registered_variables, current_time)

    def at(time):
        field = fuv_radiation_field(
            state[registered_variables.density_index], state[registered_variables.pressure_index],
            params.chemistry_params.fuv_source_params, config.chemistry_config.radiation_attenuation,
            config.chemistry_config.radiation_disk_source, helper_data, time,
        )  # fmt: skip
        return update_chemistry(state, registered_variables, config.chemistry_config, params, dt, None, field)

    np.testing.assert_array_equal(np.asarray(reacted), np.asarray(at(current_time - 0.5 * dt)))
    assert np.abs(np.asarray(reacted) - np.asarray(at(current_time))).max() > 1e-3 * np.abs(np.asarray(reacted)).max()


# -------------------------------------------------------------
# ======================= (b) the transport ===================
# -------------------------------------------------------------


@pytest.mark.parametrize("case", list(cases.TRANSPORT_CASES))
def test_transport_equals_main(golden, case):
    abundances, source_density, reattached = cases.transport_pieces(case)
    _assert_equal_to_rounding(abundances, golden[f"transport/{case}/abundances"])
    key = f"transport/{case}/source_density"
    assert (source_density is None) == (key not in golden)
    if source_density is not None:
        _assert_equal_to_rounding(source_density, golden[key])
        assert float(jnp.sum(source_density)) > 0.0
    _assert_equal_to_rounding(reattached, golden[f"transport/{case}/reattached"])


@pytest.mark.parametrize("case", list(cases.TRANSPORT_CASES))
def test_step_equals_main(golden, case):
    """One LSRK4 step of ``_evolve_state_fd`` with the species: the hydro of the port and of the fork agree bit for
    bit on this problem (at the same number of threads), so the whole state does."""
    _assert_equal_to_rounding(cases.evolve_one_step(case), golden[f"evolve/{case}"])


def test_species_reattached_last():
    """The species leave the step as the last block, as number densities with the density at the end of the step."""
    from astronomix._finite_difference._evolve_state import _evolve_state_fd

    config, params, registered_variables, state, helper_data = cases.transport_case("restored")
    stepped = _evolve_state_fd(state, jnp.asarray(cases.TRANSPORT_DT), cases.GAMMA, config, params, helper_data,
                               registered_variables)  # fmt: skip
    assert stepped.shape == state.shape
    abundances, _, _ = cases.transport_pieces("restored")
    start = registered_variables.chemistry_species_index
    # to rounding: the jitted step fuses the restoration and the product differently (the smallest species of a
    # cell carry the rounding of its totals)
    expected = np.asarray(abundances * stepped[registered_variables.density_index][None])
    np.testing.assert_allclose(np.asarray(stepped[start:]), expected, rtol=1e-12, atol=1e-15 * np.abs(expected).max())


# -------------------------------------------------------------
# ======================= the chemistry clock =================
# -------------------------------------------------------------


def test_clock_equals_main(golden, monkeypatch):
    """A run with sub-cycling reacts at the times of the fork's run, and ends in its state, bit for bit."""
    _needs("diffrax")
    calls = cases.record_reactions(monkeypatch)
    state, config, params, registered_variables = cases.clock_problem()
    final = np.asarray(time_integration(state, config, params, registered_variables))
    jax.effects_barrier()
    _assert_equal_to_rounding(np.asarray(calls), golden["clock/reaction_steps"])
    _assert_equal_to_rounding(final, golden["clock/final"])


def _counter_growth(final, initial, registered_variables):
    """The time the ``Counter`` network reacted for: the growth of its species per cell over its rate (the gas at
    rest: no transport)."""
    start = registered_variables.chemistry_species_index
    return (final[start] - initial[start]) / cases.COUNTER_RATE


def _gas_at_rest(problem, dt_max=0.004):
    """Uniform gas at rest (nothing moves, so the species of a cell change only by the reactions), with steps of at
    most ``dt_max`` (several steps per reaction)."""
    state, config, params, registered_variables = problem
    for index in (registered_variables.velocity_index.x, registered_variables.velocity_index.y):
        state = state.at[index].set(0.0)
    start = registered_variables.chemistry_species_index
    state = state.at[registered_variables.density_index].set(1.0).at[start].set(0.5).at[start + 1].set(0.5)
    return state, config, params._replace(dt_max=dt_max), registered_variables


def test_clock_reacts_over_the_whole_run(monkeypatch):
    """Sub-cycled or not, the reactions add up to the time of the run, the last one on the last step."""
    _needs("diffrax")
    for target, expected_calls in ((cases.CLOCK_STEP_TARGET, None), (0.0, None)):
        calls = cases.record_reactions(monkeypatch)
        state, config, params, registered_variables = _gas_at_rest(cases.clock_problem(step_target=target))
        final = np.asarray(time_integration(state, config, params, registered_variables))
        jax.effects_barrier()
        assert sum(calls) == pytest.approx(cases.CLOCK_END_TIME, rel=1e-13)
        np.testing.assert_allclose(_counter_growth(final, np.asarray(state), registered_variables),
                                   cases.CLOCK_END_TIME, rtol=1e-11)  # fmt: skip
        if target > 0.0:
            assert len(calls) >= 2 and all(call >= target for call in calls[:-1])
        else:
            assert max(calls) < cases.CLOCK_STEP_TARGET  # every step


def test_clock_is_retry_safe(monkeypatch):
    """With the step retry a rejected attempt is redone at half the step: its reaction is discarded with it, the
    accepted attempt reacts over the step it takes, and the clock advances once with that step. The reactions of the
    accepted attempts add up to the time of the run; with an attempt rejected on every step the run equals the run
    whose steps are half as long from the start."""
    _needs("diffrax")
    rejected = []

    def reject_long_steps(primitive_state, dt, current_time, config, params, helper_data, registered_variables):
        # a non-finite density for every attempt longer than the threshold: the retry halves it
        too_long = dt > 2.0e-3
        jax.debug.callback(lambda value: rejected.append(bool(value)), too_long)
        density = primitive_state[registered_variables.density_index]
        return primitive_state.at[registered_variables.density_index].set(
            jnp.where(too_long, jnp.nan, density)
        )

    calls = cases.record_reactions(monkeypatch)
    state, config, params, registered_variables = _gas_at_rest(cases.clock_problem(step_target=0.005, t_end=0.02))
    config = config._replace(
        positivity_config=PositivityConfig(step_retry=True), per_step_update=reject_long_steps
    )
    final = np.asarray(time_integration(state, config, params, registered_variables))
    jax.effects_barrier()
    assert any(rejected) and not all(rejected)
    # the growth of the species: the reactions of the accepted attempts, the whole run once
    np.testing.assert_allclose(_counter_growth(final, np.asarray(state), registered_variables), 0.02, rtol=1e-11)
    assert len(calls) > 0


@pytest.mark.parametrize(
    "options",
    [
        dict(),
        dict(positivity_config=PositivityConfig(step_retry=True)),
        dict(fixed_timestep=True, num_timesteps=12),
        dict(differentiation_mode=BACKWARDS, num_checkpoints=4),
    ],
    ids=["adaptive_while", "step_retry", "fixed_step", "checkpointed"],
)
def test_clock_in_every_loop_backend(options):
    """``_integrate_core`` starts with an empty clock whatever the carry holds, carries it through every loop backend
    and returns it flushed (0): the reactions add up to the time of the call."""
    _needs("diffrax")
    import importlib

    time_integration_module = importlib.import_module("astronomix.time_stepping.time_integration")

    state, config, params, registered_variables = _gas_at_rest(cases.clock_problem(step_target=0.01, t_end=0.03))
    config = config._replace(**options)
    padded = time_integration_module._prepare_padded_state(state, config, params, registered_variables)
    # a stale clock handed in is not used
    loop_state = time_integration_module.LoopState(padded, None, jnp.asarray(0.25))

    @jax.jit
    def run(loop_state, params):
        return time_integration_module._integrate_core(
            config, params, registered_variables, None, None, loop_state, state.shape
        )

    _, final_loop_state, _, num_iterations = run(loop_state, params)
    assert int(num_iterations) >= 6
    assert float(final_loop_state.chemistry_clock) == 0.0
    final = np.asarray(final_loop_state.primitive_state)
    np.testing.assert_allclose(_counter_growth(final, np.asarray(padded), registered_variables), 0.03, rtol=1e-11)


@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_clock_schedule_flushes_the_last_step(dtype):
    """The last step of a call (the step clipped to ``t_end - t``) reacts over the whole clock, also where
    ``t + (t_end - t)`` rounds below ``t_end`` (single precision); an earlier step below the target does not react;
    without sub-cycling there is no clock."""
    chemistry_config, _ = cases.toy_chemistry(("A", "B"), cases.Frozen(), composition=False, chemistry_step_target=1.0)
    config = cases.simulation_config(chemistry_config=chemistry_config)
    # find a time and an end time whose difference added back rounds below the end time
    rng = np.random.default_rng(0)
    for _ in range(10000):
        time, end = np.sort(rng.uniform(0.0, 1.0, 2).astype(np.dtype(dtype)))
        if time + (end - time) < end:
            break
    else:
        assert dtype == jnp.float64, "no rounding case found"
        time, end = np.asarray(0.1, dtype), np.asarray(0.3, dtype)
    time, end = jnp.asarray(time, dtype), jnp.asarray(end, dtype)
    clock = jnp.asarray(0.25, dtype)
    react, new_clock = chemistry_schedule(clock, time, end - time, end, config)
    assert float(new_clock) == 0.0 and float(react) == float(clock + (end - time))
    react, new_clock = chemistry_schedule(clock, time, 0.5 * (end - time), end, config)
    assert float(react) == 0.0 and float(new_clock) == float(clock + 0.5 * (end - time))
    assert chemistry_schedule(None, time, end - time, end, config) == (None, None)


def test_clock_to_disk_segments(tmp_path, monkeypatch):
    """TO_DISK in two segments: every segment end is a reaction time (the clock is flushed and not saved), so the run
    equals two integration calls over the two halves, and a restart from the middle checkpoint ends in the state of
    the uninterrupted run."""
    _needs("diffrax", "orbax.checkpoint")
    from astronomix.setup_helpers import restart_from_latest_checkpoint

    t_end = cases.CLOCK_END_TIME
    calls = cases.record_reactions(monkeypatch)
    state, config, params, registered_variables = cases.clock_problem()
    directory = tmp_path / "A"
    disk_config = config._replace(snapshot_storage_mode=TO_DISK, snapshot_storage_path=str(directory), num_snapshots=2)
    on_disk = np.asarray(time_integration(state, disk_config, params, registered_variables))
    jax.effects_barrier()
    disk_calls = list(calls)
    # a reaction ends on each segment end
    np.testing.assert_allclose(np.cumsum(disk_calls)[-1], t_end, rtol=1e-13)
    assert np.min(np.abs(np.cumsum(disk_calls) - 0.5 * t_end)) < 1e-13 * t_end

    calls.clear()
    first = time_integration(state, config, params._replace(t_end=0.5 * t_end), registered_variables)
    second = np.asarray(time_integration(first, config, params._replace(t_start=0.5 * t_end), registered_variables))
    jax.effects_barrier()
    np.testing.assert_array_equal(on_disk, second)
    assert list(calls) == disk_calls

    # one call over the whole run does not stop at the middle: not the same reactions
    calls.clear()
    np.asarray(time_integration(state, config, params, registered_variables))
    jax.effects_barrier()
    assert list(calls) != disk_calls

    restart_directory = tmp_path / "B"
    restart_directory.mkdir()
    shutil.copytree(directory / "1", restart_directory / "1")
    restart_state_array, restart_params, restart_state = restart_from_latest_checkpoint(restart_directory, params)
    assert restart_state.chemistry_clock is None
    restarted = time_integration(
        restart_state_array, disk_config._replace(snapshot_storage_path=str(restart_directory), num_snapshots=1),
        restart_params, registered_variables, restart_state=restart_state,
    )  # fmt: skip
    np.testing.assert_array_equal(np.asarray(restarted), on_disk)


# -------------------------------------------------------------
# ======================= the density floor ===================
# -------------------------------------------------------------


def test_density_floor_scales_the_species():
    """The hard floor (per step and at the end of the step) adds mass with the composition of its cell; cells above
    the floor keep their species bit for bit."""
    chemistry_config, _ = cases.toy_chemistry(("He", "He+", "He++", "E"), cases.Frozen())
    config = cases.simulation_config(dimensionality=1, num_cells=4, chemistry_config=chemistry_config)
    registered_variables = get_registered_variables(config)
    density = jnp.asarray([1.0, 0.01, 0.5, 0.002])
    state = jnp.ones((registered_variables.num_vars, 4))
    state = state.at[registered_variables.density_index].set(density)
    start = registered_variables.chemistry_species_index
    composition = jnp.asarray([0.02, 0.05, 0.03, 0.11])
    state = state.at[start : start + 4].set(composition[:, None] * density[None, :])
    floored = _apply_density_floor(state, 0.1, cases.GAMMA, config, registered_variables)
    np.testing.assert_allclose(floored[registered_variables.density_index], [1.0, 0.1, 0.5, 0.1])
    per_mass = floored[start : start + 4] / floored[registered_variables.density_index][None, :]
    np.testing.assert_allclose(per_mass, composition[:, None] * np.ones((1, 4)), rtol=1e-14)
    assert bool((floored[:, [0, 2]] == state[:, [0, 2]]).all())


def test_density_floor_in_a_run_keeps_the_composition():
    """A run with ``POSITIVITY_HARD_FLOOR`` whose floor lifts the gas: the species per unit mass stay those of the
    start (transport alone; the reaction is never due)."""
    _needs("diffrax")
    state, config, params, registered_variables = cases.clock_problem(step_target=1.0e30, t_end=0.01)
    config = config._replace(positivity_config=PositivityConfig(per_step_mode=POSITIVITY_HARD_FLOOR))
    params = params._replace(minimum_density=1.5)
    final = np.asarray(time_integration(state, config, params, registered_variables))
    density = final[registered_variables.density_index]
    assert density.min() >= 1.5 and np.asarray(state)[registered_variables.density_index].min() < 1.1
    start = registered_variables.chemistry_species_index
    # Counter adds to A over the run at the flush; B is the plain composition of the start
    np.testing.assert_allclose(final[start + 1] / density, 0.5, rtol=1e-12)


# -------------------------------------------------------------
# ======================= several devices =====================
# -------------------------------------------------------------

MULTIDEVICE_CELLS = 8


def _multidevice_problem(scratch, kernel, fixed_steps, t_end):
    """``chemistry_multidevice.py --solver fd`` of the fork on the KROME test network: a periodic 8^3 box, an
    over-dense moving blob off the centre (the devices hold different gas), thermochemistry."""
    from astronomix._modules._cooling._cooling import get_pressure_from_temperature

    chemistry_config, chemistry_params, species = cases.krome_chemistry(scratch)
    if kernel:
        from astronomix.setup_helpers import attach_per_cell_kernel

        chemistry_config = attach_per_cell_kernel(chemistry_config, chemistry_params, cases.GAMMA,
                                                  cache_key=("chemistry-port-multidevice",))  # fmt: skip
    cells = MULTIDEVICE_CELLS
    options = dict(fixed_timestep=True, num_timesteps=fixed_steps) if fixed_steps else {}
    config = cases.simulation_config(
        num_cells=cells, box_size=1.0, boundary_settings=cases.periodic_boundaries(), chemistry_config=chemistry_config,
        lsrk4=True, **options,
    )  # fmt: skip
    params = SimulationParams(t_end=t_end, gamma=cases.GAMMA, chemistry_params=chemistry_params)
    registered_variables = get_registered_variables(config)
    x = (np.arange(cells) + 0.5) / cells
    gx, gy, gz = np.meshgrid(x, x, x, indexing="ij")
    hydrogen = jnp.asarray(30.0 * (1.0 + 99.0 * np.exp(-((gx - 0.3) ** 2 + (gy - 0.5) ** 2 + (gz - 0.5) ** 2) / 0.02)))
    density = hydrogen / chemistry_params.hydrogen_mass_fraction
    temperature = 300.0
    state = construct_primitive_state(
        config=config, registered_variables=registered_variables, density=density,
        velocity_x=jnp.full(density.shape, 2.0), velocity_y=jnp.asarray(np.sin(2 * np.pi * gx)),
        velocity_z=jnp.zeros(density.shape),
        gas_pressure=get_pressure_from_temperature(density, jnp.full(density.shape, temperature),
                                                   chemistry_params.hydrogen_mass_fraction,
                                                   chemistry_params.metal_mass_fraction),
    )  # fmt: skip
    start = registered_variables.chemistry_species_index
    fractions = dict(cases.FRACTIONS)
    fractions["E"] = fractions["H+"] + fractions["H2+"] + fractions["C+"]
    for index, name in enumerate(species):
        state = state.at[start + index].set(fractions[name] * hydrogen)
    # the temperature from the species: the pressure of the particles at 300 K
    particles = sum(state[start + index] for index in range(len(species)))
    state = state.at[registered_variables.pressure_index].set(particles * temperature)
    config = finalize_config(config, state.shape)
    return state, config, params, registered_variables, species


def _element_ratios(final, registered_variables, chemistry_config):
    """Hydrogen and carbon atoms per unit mass, and the charge over the electrons, per cell."""
    from astronomix._modules._chemistry._species_transport import conserved_totals

    start = registered_variables.chemistry_species_index
    species = jnp.asarray(final[start : start + chemistry_config.number_of_chemical_species])
    totals, charge = conserved_totals(species / final[registered_variables.density_index][None], chemistry_config)
    return np.asarray(totals), np.asarray(charge)


@pytest.mark.devices(4)
@pytest.mark.parametrize("kernel", [False, True], ids=["kvaerno5", "kernel"])
@pytest.mark.parametrize("fixed_steps,t_end", [(1, 0.004), (0, 0.012)], ids=["one_step", "short_run"])
def test_sharded_equals_one_device(scratch, kernel, fixed_steps, t_end):
    _needs("diffrax", *(("gradsolve", "warp") if kernel else ()))
    state, config, params, registered_variables, species = _multidevice_problem(scratch, kernel, fixed_steps, t_end)
    one = np.asarray(time_integration(jax.device_put(state, jax.devices()[0]), config, params, registered_variables))
    names = ("variable", "x", "y", "z")
    mesh = jax.make_mesh((1, 2, 2, 1), names, axis_types=(AxisType.Auto,) * 4, devices=jax.devices()[:4])
    sharding = NamedSharding(mesh, PartitionSpec(*names))
    four = time_integration(jax.device_put(state, sharding), config, params, registered_variables, sharding=sharding)
    assert four.sharding.is_equivalent_to(sharding, 4)
    four = np.asarray(four)
    assert np.isfinite(one).all() and np.isfinite(four).all()
    start = registered_variables.chemistry_species_index
    # the chemistry acted: H2 and the pressure changed
    assert np.abs(one[start + species.index("H2")] / np.asarray(state)[start + species.index("H2")] - 1.0).max() > 1e-3
    # one device against four: the species (above 1e-10 of the hydrogen), the density and the pressure
    hydrogen = one[registered_variables.density_index] * params.chemistry_params.hydrogen_mass_fraction
    significant = one[start:] > 1e-10 * hydrogen[None]
    dex = np.abs(np.log10(np.maximum(four[start:], 1e-300)) - np.log10(np.maximum(one[start:], 1e-300)))
    tolerance = 1e-12 if (kernel or fixed_steps) else 1e-7
    assert dex[significant].max() < tolerance, dex[significant].max()
    for index in (registered_variables.density_index, registered_variables.pressure_index):
        np.testing.assert_allclose(four[index], one[index], rtol=10 * tolerance)
    # the atoms of every element per unit mass and the charge: those of the start, in every cell
    chemistry_config = config.chemistry_config
    before, _ = _element_ratios(np.asarray(state), registered_variables, chemistry_config)
    for final in (one, four):
        after, charge = _element_ratios(final, registered_variables, chemistry_config)
        np.testing.assert_allclose(after, before, rtol=1e-10)
        assert np.abs(charge).max() < 1e-10 * after.max()


# -------------------------------------------------------------
# ============ element totals with the wind and reactions =====
# -------------------------------------------------------------


@pytest.mark.slow
def test_element_totals_with_the_wind(scratch):
    """A short run with the CGOLS wind (its gas has the composition of the box, ``SOURCE_COMPOSITION_FIXED``), open
    boundaries and the reacting KROME network: the atoms of every element per unit mass stay those of the gas in
    every cell, the gas stays neutral, and the atoms in the box are the gas mass times that composition."""
    _needs("diffrax")
    from astronomix._modules._cgols_wind.cgols_wind_options import CGOLSWindConfig, CGOLSWindParams

    state, config, params, registered_variables, species = _multidevice_problem(scratch, False, 0, 0.006)
    start = registered_variables.chemistry_species_index
    composition = np.asarray(state)[start:, 0, 0, 0] / float(np.asarray(state)[registered_variables.density_index, 0, 0, 0])
    edge = BoundarySettings1D(OPEN_BOUNDARY, OPEN_BOUNDARY)
    config = config._replace(
        boundary_settings=BoundarySettings(edge, edge, edge),
        cgols_wind_config=CGOLSWindConfig(cgols_wind=True),
        chemistry_config=config.chemistry_config._replace(source_composition=SOURCE_COMPOSITION_FIXED),
    )
    config = finalize_config(config, state.shape)
    params = params._replace(
        chemistry_params=params.chemistry_params._replace(source_abundances=jnp.asarray(composition)),
        cgols_wind_params=CGOLSWindParams(
            injection_radius=0.2, schedule_times=jnp.asarray([0.0, 1.0]),
            schedule_mass_rates=jnp.asarray([2.0e3, 2.0e3]), schedule_energy_rates=jnp.asarray([1.0e5, 1.0e5]),
        ),
    )  # fmt: skip
    final = np.asarray(time_integration(state, config, params, registered_variables))
    assert np.isfinite(final).all()
    density = final[registered_variables.density_index]
    assert density.sum() > 1.001 * np.asarray(state)[registered_variables.density_index].sum()  # the wind added gas
    before, _ = _element_ratios(np.asarray(state), registered_variables, config.chemistry_config)
    after, charge = _element_ratios(final, registered_variables, config.chemistry_config)
    np.testing.assert_allclose(after, before, rtol=1e-10)
    assert np.abs(charge).max() < 1e-10 * after.max()
    totals = (after * density[None]).sum(axis=(1, 2, 3))
    np.testing.assert_allclose(totals, before[:, 0, 0, 0] * density.sum(), rtol=1e-10)
